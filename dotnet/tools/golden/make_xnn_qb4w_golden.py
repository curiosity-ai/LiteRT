#!/usr/bin/env python3
"""Blockwise int4 FULLY_CONNECTED goldens with XNNPACK outputs, for the port's default (qd8 / qdu8-f32-qb4w) path.

Usage: make_xnn_qb4w_golden.py <golden_dir>   (venv with ai-edge-litert, numpy)

Writes xnn_qb4w_<cfg>.tflite / .npz with input_0, output_0 (builtin kernels) and output_xnnpack_0
(OpResolverType.AUTO, upstream's default CPU path). The filters are constant int4 tensors with fp16 block scales in
BlockwiseQuantization (block_size) or BlockwiseQuantizationV2 (block_shape [1, B]) form, which the XNNPACK delegate
runs as qbint4 weights with dynamically quantized activations. XNNPACK's x86 micro-kernel families (avx512vnni with
unsigned activations, avx2, sse / avx) round differently: the outputs recorded here are those of the recording
host's ISA (AVX512-VNNI for the committed files).
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ai_edge_litert import interpreter as litert
from ai_edge_litert import schema_py_generated as fb
from hand_model import HandModel

rng = np.random.default_rng(20261225)

# (name, input shape, units, block size, V2 form, activation, bias, keep_num_dims)
CASES = [
    ("m1_k64_n16_b32", (1, 64), 16, 32, False, None, False, False),
    ("m1_k256_n40_b64_v2", (1, 256), 40, 64, True, None, True, False),
    ("m3_k128_n33_b32_relu", (3, 128), 33, 32, False, "RELU", True, False),
    ("m5_k512_n24_b128_v2", (5, 512), 24, 128, True, None, False, False),
    ("m8_k256_n17_b256_relu6", (8, 256), 17, 256, False, "RELU6", True, False),
    ("m13_k96_n64_b32_v2", (13, 96), 64, 32, True, "RELU_N1_TO_1", True, False),
    ("keepdims_2x3_k64_n20", (2, 3, 64), 20, 32, False, None, True, True),
    ("zero_rows_scales_k128_n12", (4, 128), 12, 64, True, None, True, False),
    ("m2_k2048_n96_b128", (2, 2048), 96, 128, False, None, True, False),
    # Non-negative rows that are mostly tiny (zero point -128, q - zp near 0): the output is a small difference of the
    # block sums and the zero point term, so the kernels' rounding of each (x86 qd8 / qdu8, aarch64 KleidiAI) shows.
    ("cancel_m4_k1024_n64_b32", (4, 1024), 64, 32, False, None, True, False),
]


def fc_opts(act, keep):
    o = fb.FullyConnectedOptionsT()
    if act is not None:
        o.fusedActivationFunction = getattr(fb.ActivationFunctionType, act)
    o.keepNumDims = keep
    return o


def build(shape, units, bs, v2, act, bias, keep, zero_scales):
    k = shape[-1]
    m = HandModel()
    x = m.input("x", list(shape), np.float32)
    sc = (rng.random((units, k // bs)) * 0.05 + 0.005).astype(np.float16)
    if zero_scales:
        sc[1, 0] = 0  # an all-zero block (XNNPACK allows zero scales)
        sc[5, :] = 0
    s = m.const("s", sc)
    q = m.blockwise(s, block_shape=[1, bs]) if v2 else m.blockwise(s, block_size=bs)
    w = m.packed_const("w", rng.integers(-8, 8, (units, k)), "INT4", quant=q)
    b = m.const("b", rng.standard_normal(units).astype(np.float32)) if bias else -1
    rows = int(np.prod(shape[:-1]))
    o = m.tensor("o", list(shape[:-1]) + [units] if keep else [rows, units], np.float32)
    m.op("FULLY_CONNECTED", [x, w, b], [o], "FullyConnectedOptions", fc_opts(act, keep))
    m.output(o)
    return m.build()


def run(model, x, resolver):
    it = litert.Interpreter(model_content=model, experimental_op_resolver_type=resolver)
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    return it.get_tensor(it.get_output_details()[0]["index"])


def main():
    out = sys.argv[1]
    for name, shape, units, bs, v2, act, bias, keep in CASES:
        zero = name.startswith("zero_")
        model = build(shape, units, bs, v2, act, bias, keep, zero)
        if name.startswith("cancel_"):
            k = shape[-1]
            x = np.zeros(shape, np.float32)
            x[0] = np.abs(rng.standard_normal(k)) * 0.01
            x[0, 7] = 3
            x[1] = rng.random(k) * 0.02 + 0.001
            x[2, ::97] = rng.random(len(range(0, k, 97))) * 0.5
            x[2, k // 2] = 4
            x[3] = rng.random(k)
            flat = x.reshape(-1, k)
        else:
            x = (rng.standard_normal(shape) * 2).astype(np.float32)
            flat = x.reshape(-1, shape[-1])
            flat[-1] += 3.0  # an all-positive-ish row: zero point near the low end
        if zero:
            flat[0] = 0  # an all-zero row (scale 1, zero point 0)
        builtin = run(model, x, litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        xnn = run(model, x, litert.OpResolverType.AUTO)
        base = os.path.join(out, f"xnn_qb4w_{name}")
        with open(base + ".tflite", "wb") as fh:
            fh.write(model)
        np.savez(base + ".npz", input_0=x, output_0=builtin, output_xnnpack_0=xnn)
        print(name, "max |xnnpack - builtin| =", float(np.max(np.abs(builtin - xnn))))


if __name__ == "__main__":
    main()
