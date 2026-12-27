#!/usr/bin/env python3
"""Dynamically quantized TRANSPOSE_CONV goldens (float input, constant int8 weights) with XNNPACK outputs.

Usage: make_xnn_qd8_tconv_golden.py <golden_dir>   (venv with ai-edge-litert, numpy)

Writes xnn_qd8_tconv_<cfg>.tflite / .npz with input_0, output_0 (builtin kernels: transpose_conv.cc EvalHybrid) and
output_xnnpack_0 (OpResolverType.AUTO, upstream's default CPU path: the delegate's VisitTransposeConvNode quantizes each
batch image (qdint8, num_nonbatch_dims = 3) and runs a qd8-f32-qc8w deconvolution). Each case is checked to be
delegated, except the *_builtin ones, which check that it is not (there output_xnnpack_0 is the builtin kernel's).
The integer sums are exact, so the XNNPACK outputs do not depend on the ISA's micro-kernels (only on FMA in the
epilogue).
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ai_edge_litert import interpreter as litert
from ai_edge_litert import schema_py_generated as fb
from hand_model import HandModel

rng = np.random.default_rng(20261229)

# (name, input shape, output channels, kernel, stride, padding, per-channel, bias, activation)
CASES = [
    ("s2_same_c8_oc12", (1, 5, 6, 8), 12, 3, 2, "SAME", True, True, None),
    ("s1_valid_b2_c6_oc5_relu", (2, 4, 4, 6), 5, 3, 1, "VALID", True, True, "RELU"),
    ("s2_same_k4_c16_oc6_nobias", (1, 6, 6, 16), 6, 4, 2, "SAME", True, False, None),
    ("s2_valid_pertensor_c4_oc8_relu6", (1, 7, 5, 4), 8, 2, 2, "VALID", False, True, "RELU6"),
    ("s3_same_k3_c20_oc16", (2, 3, 4, 20), 16, 3, 3, "SAME", True, True, "RELU_N1_TO_1"),
    # Not delegated (SAME with strides larger than the kernel): upstream runs the builtin hybrid kernel.
    ("s3_same_k2_c20_oc16_builtin", (2, 3, 4, 20), 16, 2, 3, "SAME", True, True, None),
]


def build(shape, oc, k, stride, pad, per_channel, bias, act):
    m = HandModel()
    x = m.input("x", list(shape), np.float32)
    ic = shape[3]
    if pad == "SAME":
        oh, ow = shape[1] * stride, shape[2] * stride
    else:
        oh, ow = (shape[1] - 1) * stride + k, (shape[2] - 1) * stride + k
    os_ = m.const("oshape", np.array([shape[0], oh, ow, oc], np.int32))
    sc = (rng.random(oc) * 0.01 + 0.001).astype(np.float32) if per_channel else np.array([0.004], np.float32)
    w = m.const("w", rng.integers(-127, 128, (oc, k, k, ic)).astype(np.int8), quant=(sc, np.zeros(len(sc), np.int64), 0))
    ins = [os_, w, x]
    if bias:
        ins.append(m.const("b", rng.standard_normal(oc).astype(np.float32)))
    o = m.tensor("o", [shape[0], oh, ow, oc], np.float32)
    opt = fb.TransposeConvOptionsT()
    opt.padding = getattr(fb.Padding, pad)
    opt.strideH = opt.strideW = stride
    if act is not None:
        opt.fusedActivationFunction = getattr(fb.ActivationFunctionType, act)
    m.op("TRANSPOSE_CONV", ins, [o], "TransposeConvOptions", opt)
    m.output(o)
    return m.build()


def run(model, x, resolver):
    it = litert.Interpreter(model_content=model, experimental_op_resolver_type=resolver)
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    delegated = any(o["op_name"] == "DELEGATE" for o in it._get_ops_details())
    return it.get_tensor(it.get_output_details()[0]["index"]), delegated


def main():
    out = sys.argv[1]
    for name, *cfg in CASES:
        model = build(*cfg)
        x = (rng.standard_normal(cfg[0]) * 2 + 0.3).astype(np.float32)
        builtin, _ = run(model, x, litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        xnn, delegated = run(model, x, litert.OpResolverType.AUTO)
        if delegated == name.endswith("_builtin"):
            print(name, "delegated" if delegated else "NOT delegated", "unexpectedly: skipped")
            continue
        base = os.path.join(out, f"xnn_qd8_tconv_{name}")
        with open(base + ".tflite", "wb") as fh:
            fh.write(model)
        np.savez(base + ".npz", input_0=x, output_0=builtin, output_xnnpack_0=xnn)
        print(name, "delegated" if delegated else "not delegated", "max |xnnpack - builtin| =", float(np.max(np.abs(builtin - xnn))))


if __name__ == "__main__":
    main()
