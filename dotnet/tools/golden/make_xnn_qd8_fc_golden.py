#!/usr/bin/env python3
"""Dynamically quantized FULLY_CONNECTED goldens (float input, constant int8 / int4 per-channel weights) with XNNPACK
outputs, for the port's default (qd8-f32-qc8w / qc4w, and on AArch64 KleidiAI's qp8) path.

Usage: make_xnn_qd8_fc_golden.py <golden_dir>   (venv with ai-edge-litert, numpy)

Writes xnn_qd8_fc_<cfg>.tflite / .npz with input_0, output_0 (builtin hybrid kernels) and output_xnnpack_0
(OpResolverType.AUTO, upstream's default CPU path). The XNNPACK delegate quantizes each row (qdint8) and runs a
qd8-f32-qc8w / qc4w fully connected operator on x86; its aarch64 build gives the node a packed qp8 input there
(xnn_subgraph_optimize_packed_lhs), i.e. KleidiAI's kai_lhs_quant_pack_qai8dxp_f32 (round half away from zero) and
qai8dxp x qsi8cxp / qsi4cxp matmuls (unfused epilogue for every batch size). The `ties_` rows span [-128, 127] (scale 1,
zero point 0) and hold half-integers, where XNNPACK's lrintf and KleidiAI's vcvta round differently; batch-1 cases show
the epilogue (x86 and XNNPACK's NEON qd8 1x16c4 kernels fuse it, KleidiAI does not).
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ai_edge_litert import interpreter as litert
from ai_edge_litert import schema_py_generated as fb
from hand_model import HandModel

rng = np.random.default_rng(20261227)

# (name, input shape, units, weight bits, activation)
CASES = [
    ("m1_k64_n24", (1, 64), 24, 8, None),
    ("ties_m1_k64_n24", (1, 64), 24, 8, None),
    ("ties_m3_k96_n40_relu", (3, 96), 40, 8, "RELU"),
    ("m5_k256_n36", (5, 256), 36, 8, None),
    ("int4_m1_k128_n20", (1, 128), 20, 4, None),
    ("int4_ties_m4_k64_n33", (4, 64), 33, 4, "RELU6"),
]


def build(shape, units, bits, act):
    k = shape[-1]
    m = HandModel()
    x = m.input("x", list(shape), np.float32)
    sc = (rng.random(units) * 0.01 + 0.001).astype(np.float32)
    zp = np.zeros(units, np.int64)
    if bits == 8:
        w = m.const("w", rng.integers(-127, 128, (units, k)).astype(np.int8), quant=(sc, zp, 0))
    else:
        w = m.packed_const("w", rng.integers(-8, 8, (units, k)), "INT4", quant=(sc, zp, 0))
    b = m.const("b", rng.standard_normal(units).astype(np.float32))
    o = m.tensor("o", [shape[0], units], np.float32)
    opt = fb.FullyConnectedOptionsT()
    if act is not None:
        opt.fusedActivationFunction = getattr(fb.ActivationFunctionType, act)
    opt.asymmetricQuantizeInputs = True
    m.op("FULLY_CONNECTED", [x, w, b], [o], "FullyConnectedOptions", opt)
    m.output(o)
    return m.build()


def inputs(name, shape):
    x = (rng.standard_normal(shape) * 2 + 0.3).astype(np.float32)
    if "ties" in name:
        k = shape[-1]
        for r in range(shape[0]):
            # min -128, max 127: scale 1, zero point 0, so x · scale is x; half-integers are ties.
            x[r] = rng.integers(-127, 127, k) + rng.choice([0.0, 0.5, 0.25], k)
            x[r, 0], x[r, 1] = -128, 127
    return x


def run(model, x, resolver):
    it = litert.Interpreter(model_content=model, experimental_op_resolver_type=resolver)
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    return it.get_tensor(it.get_output_details()[0]["index"])


def main():
    out = sys.argv[1]
    for name, *cfg in CASES:
        model = build(*cfg)
        x = inputs(name, cfg[0])
        builtin = run(model, x, litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        xnn = run(model, x, litert.OpResolverType.AUTO)
        base = os.path.join(out, f"xnn_qd8_fc_{name}")
        with open(base + ".tflite", "wb") as fh:
            fh.write(model)
        np.savez(base + ".npz", input_0=x, output_0=builtin, output_xnnpack_0=xnn)
        print(name, "max |xnnpack - builtin| =", float(np.max(np.abs(builtin - xnn))))


if __name__ == "__main__":
    main()
