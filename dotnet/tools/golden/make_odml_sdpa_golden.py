#!/usr/bin/env python3
"""Goldens for XNNPACK's native lowering of odml.scaled_dot_product_attention (xnnpack_delegate.cc:
VisitScaledDotAttentionCompositeNode / VisitDotAttentionNode) and for the genai reference kernel
(tflite/experimental/genai/sdpa.cc, Register_SDPA).

Usage: make_odml_sdpa_golden.py <golden_dir>   (venv with ai-edge-litert, numpy, flatbuffers)

Writes
  <golden_dir>/xnn_f32_odml_sdpa_<case>.tflite / .npz: STABLEHLO_COMPOSITE odml.scaled_dot_product_attention with a real
      decomposition (MUL, TRANSPOSE, RESHAPE, BATCH_MATMUL, [DIV, TANH, MUL], ADD, SOFTMAX), input_<i>, output_0
      (builtin kernels: the decomposition) and output_xnnpack_0 (OpResolverType.AUTO: XNNPACK lowers the composite);
  <golden_dir>/odml_composites/sdpa_<case>.tflite / .npz: upstream's odml_sdpa_test.cc models (the three
      odml_sdpa_composite_*.tflite.bin files and ODMLSDPATester's custom-op models) and a few more, input_<i>,
      output_xnnpack_0 (AUTO) and, for the custom op, output_0 (the genai reference kernel, GenAIOpsRegisterer).
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from flatbuffers import flexbuffers
from ai_edge_litert import interpreter as litert
from ai_edge_litert import pywrap_genai_ops
from ai_edge_litert import schema_py_generated as fb

from hand_model import HandModel

rng = np.random.default_rng(20261225)
UPSTREAM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../tflite/delegates/xnnpack")
MASK_MIN = np.float32(-0.7 * np.finfo(np.float32).max)


def f32_map(d):
    """A FlexBuffers map whose floats are stored as 32-bit floats (as the C++ builder's fbb.Float does)."""
    b = flexbuffers.Builder()
    with b.Map():
        for k, v in d.items():
            b.Key(k)
            b.Float(float(np.float32(v)))
    return bytes(b.Finish())


def reshape(d, x, shape, name):
    y = d.tensor(name, shape, np.float32)
    o = fb.ReshapeOptionsT()
    o.newShape = list(shape)
    d.op("RESHAPE", [x, d.const(name + "_shape", np.array(shape, np.int32))], [y], "ReshapeOptions", o)
    return y


def transpose(d, x, shape, perm, name):
    y = d.tensor(name, [shape[p] for p in perm], np.float32)
    d.op("TRANSPOSE", [x, d.const(name + "_perm", np.array(perm, np.int32))], [y], "TransposeOptions",
         fb.TransposeOptionsT())
    return y


def bmm(d, a, b, shape, adj_y, name):
    y = d.tensor(name, shape, np.float32)
    o = fb.BatchMatMulOptionsT()
    o.adjX, o.adjY = False, adj_y
    d.op("BATCH_MATMUL", [a, b], [y], "BatchMatMulOptions", o)
    return y


def sdpa_model(b, t, n, g, h, s, mask_shape, scale=None, cap=None, raw_attrs=None):
    """q [b, t, n, h], k / v [b, s, g, h], mask (broadcast to [b, n, t, s]) -> [b, t, n, h]."""
    m = HandModel()
    q = m.input("q", [b, t, n, h], np.float32)
    k = m.input("k", [b, s, g, h], np.float32)
    v = m.input("v", [b, s, g, h], np.float32)
    ins = [q, k, v]
    if mask_shape is not None:
        ins.append(m.input("mask", mask_shape, np.float32))
    y = m.tensor("y", [b, t, n, h], np.float32)
    di, d = m.sub()
    dq = d.input("dq", [b, t, n, h], np.float32)
    dk = d.input("dk", [b, s, g, h], np.float32)
    dv = d.input("dv", [b, s, g, h], np.float32)
    dm = d.input("dmask", mask_shape, np.float32) if mask_shape is not None else None
    hpq = n // g
    sc = np.float32(scale if scale is not None else 1.0 / np.sqrt(h))
    qs = d.tensor("qs", [b, t, n, h], np.float32)
    d.op("MUL", [dq, d.const("scale", np.array(sc, np.float32))], [qs], "MulOptions", fb.MulOptionsT())
    qt = transpose(d, qs, [b, t, n, h], [0, 2, 1, 3], "qt")
    qr = reshape(d, qt, [b, g, hpq, t, h], "qr")
    kt = transpose(d, dk, [b, s, g, h], [0, 2, 1, 3], "kt")
    kr = reshape(d, kt, [b, g, 1, s, h], "kr")
    lg = bmm(d, qr, kr, [b, g, hpq, t, s], True, "logits5")
    logits = reshape(d, lg, [b, n, t, s], "logits")
    if cap is not None:
        cv = d.const("cap", np.array(np.float32(cap), np.float32))
        dv_ = d.tensor("capdiv", [b, n, t, s], np.float32)
        d.op("DIV", [logits, cv], [dv_], "DivOptions", fb.DivOptionsT())
        th = d.tensor("captanh", [b, n, t, s], np.float32)
        d.op("TANH", [dv_], [th])
        logits = d.tensor("capped", [b, n, t, s], np.float32)
        d.op("MUL", [th, cv], [logits], "MulOptions", fb.MulOptionsT())
    if dm is not None:
        padded = d.tensor("padded", [b, n, t, s], np.float32)
        d.op("ADD", [dm, logits], [padded], "AddOptions", fb.AddOptionsT())
        logits = padded
    probs = d.tensor("probs", [b, n, t, s], np.float32)
    so = fb.SoftmaxOptionsT()
    so.beta = 1.0
    d.op("SOFTMAX", [logits], [probs], "SoftmaxOptions", so)
    pr = reshape(d, probs, [b, g, hpq, t, s], "pr")
    vt = transpose(d, dv, [b, s, g, h], [0, 2, 1, 3], "vt")
    vr = reshape(d, vt, [b, g, 1, s, h], "vr")
    o5 = bmm(d, pr, vr, [b, g, hpq, t, h], False, "o5")
    o4 = reshape(d, o5, [b, n, t, h], "o4")
    dy = transpose(d, o4, [b, n, t, h], [0, 2, 1, 3], "dy")
    d.output(dy)
    attrs = {}
    if scale is not None:
        attrs["scale"] = scale
    if cap is not None:
        attrs["logit_cap"] = cap
    c = fb.StableHLOCompositeOptionsT()
    c.name, c.decompositionSubgraphIndex, c.version = "odml.scaled_dot_product_attention", di, 1
    c.compositeAttributes = list(raw_attrs if raw_attrs is not None else f32_map(attrs))
    c.compositeAttributesFormat = fb.CustomOptionsFormat.FLEXBUFFERS
    m.op("STABLEHLO_COMPOSITE", ins, [y], options2_type="StableHLOCompositeOptions", options2=c)
    m.output(y)
    inputs = [rng.standard_normal([b, t, n, h]).astype(np.float32),
              rng.standard_normal([b, s, g, h]).astype(np.float32),
              rng.standard_normal([b, s, g, h]).astype(np.float32)]
    if mask_shape is not None:
        mask = np.zeros(mask_shape, np.float32)
        # Causal over the last t positions of s (prefill at the end of the cache), broadcast over the leading dims.
        tt, ss = mask_shape[-2], mask_shape[-1]
        for i in range(tt):
            mask[..., i, ss - tt + i + 1:] = MASK_MIN
        inputs.append(mask)
    return m.build(), inputs


GOLDEN = {
    "mha_1x1x8x16_s32": lambda: sdpa_model(1, 1, 8, 8, 16, 32, [1, 1, 1, 32], scale=0.25),
    "gqa_prefill_1x7x8x32_g2_s40": lambda: sdpa_model(1, 7, 8, 2, 32, 40, [1, 1, 7, 40], scale=1 / np.sqrt(32)),
    "mqa_1x3x4x64_s24": lambda: sdpa_model(1, 3, 4, 1, 64, 24, [1, 1, 3, 24], scale=0.125),
    "gqa_logit_cap_1x4x6x16_g3_s33": lambda: sdpa_model(1, 4, 6, 3, 16, 33, [1, 1, 4, 33], scale=1.0, cap=5.0),
    "default_scale_1x2x4x128_g1_s17": lambda: sdpa_model(1, 2, 4, 1, 128, 17, [1, 1, 2, 17]),
    "no_mask_2x5x2x8_s5": lambda: sdpa_model(2, 5, 2, 2, 8, 5, None, scale=0.5),
    "gqa_batch2_2x3x4x24_g2_s9": lambda: sdpa_model(2, 3, 4, 2, 24, 9, [2, 1, 3, 9], scale=0.2),
    "full_mask_1x2x4x20_s70": lambda: sdpa_model(1, 2, 4, 4, 20, 70, [1, 4, 2, 70], scale=0.3),
    "decode_1x1x16x64_g4_s256": lambda: sdpa_model(1, 1, 16, 4, 64, 256, [1, 1, 1, 256], scale=0.125),
}


def run(model, inputs, resolver, registerers=None):
    if registerers:
        it = litert.InterpreterWithCustomOps(model_content=model, experimental_op_resolver_type=resolver,
                                             custom_op_registerers=registerers)
    else:
        it = litert.Interpreter(model_content=model, experimental_op_resolver_type=resolver)
    it.allocate_tensors()
    for d, x in zip(it.get_input_details(), inputs):
        it.set_tensor(d["index"], x)
    it.invoke()
    return it.get_tensor(it.get_output_details()[0]["index"])


def custom_model(qs, ks, vs, ms, attrs):
    """ODMLSDPATester::CreateTfLiteModel's custom-op model (q, k, v, mask -> output)."""
    m = HandModel()
    ins = [m.input("q", qs, np.float32), m.input("k", ks, np.float32), m.input("v", vs, np.float32),
           m.input("mask", ms, np.float32)]
    y = m.tensor("y", qs, np.float32)
    m.custom_op("odml.scaled_dot_product_attention", ins, [y], bytes(attrs))
    m.output(y)
    return m.build()


def tester_inputs(model):
    """ODMLSDPATester::Test: uniform [0, 1) inputs (here from a fixed seed)."""
    it = litert.Interpreter(model_content=model, experimental_op_resolver_type=litert.OpResolverType.AUTO)
    return [rng.uniform(0.0, 1.0, d["shape"]).astype(np.float32) for d in it.get_input_details()]


def custom_case(b, isl, msl, qh, kvh, hd, attrs=None):
    if attrs is None:
        attrs = f32_map({"scale": 1 / np.sqrt(hd)})
    return custom_model([b, isl, qh, hd], [b, msl, kvh, hd], [b, msl, kvh, hd], [b, 1, isl, msl], attrs)


def f64_scale_attrs():
    b = flexbuffers.Builder()
    with b.Map():
        b.Key("scale")
        b.Float(0.1)  # not a float32 value: stored as a 64-bit double
    return bytes(b.Finish())


UPSTREAM = {
    # odml_sdpa_test.cc: the three composite models and the three custom-op cases.
    "sdpa_odml_sdpa_composite_mqa": lambda: open(os.path.join(UPSTREAM_DIR, "odml_sdpa_composite_mqa.tflite.bin"), "rb").read(),
    "sdpa_odml_sdpa_composite_mha": lambda: open(os.path.join(UPSTREAM_DIR, "odml_sdpa_composite_mha.tflite.bin"), "rb").read(),
    "sdpa_odml_sdpa_composite_gqa": lambda: open(os.path.join(UPSTREAM_DIR, "odml_sdpa_composite_gqa.tflite.bin"), "rb").read(),
    "sdpa_CustomOpMQA": lambda: custom_case(1, 1, 64, 32, 1, 4),
    "sdpa_CustomOpMHA": lambda: custom_case(1, 1, 64, 32, 32, 4),
    "sdpa_CustomOpGQA": lambda: custom_case(1, 1, 64, 32, 4, 4),
    # More: a prefill custom op, a custom op without scale (1 / sqrt(h)), and a 64-bit scale, which XNNPACK reads
    # through a float pointer (FloatPointer: the low half of the double).
    "sdpa_CustomOpGQAPrefill": lambda: custom_case(1, 5, 16, 8, 2, 16),
    "sdpa_CustomOpNoScale": lambda: custom_case(1, 2, 8, 4, 4, 9, attrs=f32_map({})),
    "sdpa_CustomOpDoubleScale": lambda: custom_case(1, 2, 8, 4, 4, 9, attrs=f64_scale_attrs()),
}


def main():
    out = sys.argv[1]
    for name, build in GOLDEN.items():
        model, inputs = build()
        builtin = run(model, inputs, litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        xnn = run(model, inputs, litert.OpResolverType.AUTO)
        base = os.path.join(out, f"xnn_f32_odml_sdpa_{name}")
        with open(base + ".tflite", "wb") as f:
            f.write(model)
        arrays = {f"input_{i}": x for i, x in enumerate(inputs)}
        np.savez(base + ".npz", **arrays, output_0=builtin, output_xnnpack_0=xnn)
        print(name, "max |xnnpack - builtin|:", float(np.max(np.abs(xnn.astype(np.float64) - builtin))))
    sub = os.path.join(out, "odml_composites")
    os.makedirs(sub, exist_ok=True)
    for name, build in UPSTREAM.items():
        model = build()
        inputs = tester_inputs(model)
        arrays = {f"input_{i}": x for i, x in enumerate(inputs)}
        arrays["output_xnnpack_0"] = run(model, inputs, litert.OpResolverType.AUTO)
        if "CustomOp" in name:
            arrays["output_0"] = run(model, inputs, litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
                                     [pywrap_genai_ops.GenAIOpsRegisterer])
        else:
            arrays["output_0"] = run(model, inputs, litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        with open(os.path.join(sub, name + ".tflite"), "wb") as f:
            f.write(model)
        np.savez(os.path.join(sub, name + ".npz"), **arrays)
        x, r = arrays["output_xnnpack_0"], arrays["output_0"]
        print(name, "max |xnnpack - reference|:", float(np.max(np.abs(x.astype(np.float64) - r))))


if __name__ == "__main__":
    main()
