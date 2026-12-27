#!/usr/bin/env python3
"""Dynamically quantized BATCH_MATMUL goldens (float lhs, constant int8 rhs, per-tensor or per-channel) with XNNPACK
outputs, for the port's default (qd8-f32-qc8w, and on AArch64 KleidiAI's qp8) path.

Usage: make_xnn_qd8_bmm_golden.py <golden_dir>   (venv with ai-edge-litert, numpy)

Writes xnn_qd8_bmm_<cfg>.tflite / .npz with input_0, output_0 (builtin hybrid kernel, BUILTIN_WITHOUT_DEFAULT_DELEGATES)
and output_xnnpack_0 (OpResolverType.AUTO, upstream's default CPU path). The XNNPACK delegate (VisitBatchMatMulNode)
takes a float32 x int8 BATCH_MATMUL whose rhs zero points are 0: it transposes the lhs first for adj_x, quantizes every
lhs row (qdint8, one scale / zero point per row of K values), defines the rhs as a static qcint8 tensor (a per-tensor
scale expanded to every output channel and rhs batch) with the channels on the N axis, and runs
batch_matrix_multiply_nc_qd8_f32_qc8w (x86: the qd8 / qdu8 qc8w GEMMs of fully connected layers, no bias, clamp to
+-infinity); its aarch64 build gives the node a packed qp8 input (xnn_subgraph_optimize_packed_lhs) and runs
KleidiAI's qai8dxp x qsi8cxp kernels there. The `ties_` rows span [-128, 127] (scale 1, zero point 0) and hold
half-integers, where XNNPACK's lrintf and KleidiAI's vcvta round differently; m = 1 cases show the epilogue (fused on
x86 with AVX2 and in XNNPACK's NEON 1x16c4 kernels, unfused in KleidiAI's).
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ai_edge_litert import interpreter as litert
from ai_edge_litert import schema_py_generated as fb
from hand_model import HandModel

rng = np.random.default_rng(20261228)

# (name, lhs shape as stored, rhs shape as stored, adj_x, adj_y, per_channel, asymmetric_quantize_inputs)
CASES = [
    ("pt_b2_m5_k64_n24", (2, 5, 64), (64, 24), False, False, False, True),
    ("pc_b2_m3_k40_n17_rhsbatch", (2, 3, 40), (2, 40, 17), False, False, True, False),
    ("pc_adjy_b3_m4_k48_n20", (3, 4, 48), (20, 48), False, True, True, True),
    ("pc_adjx_b2_k43_m3_n9", (2, 43, 3), (43, 9), True, False, True, True),
    ("pt_adjx_adjy_b2_k36_m6_n10", (2, 36, 6), (2, 10, 36), True, True, False, False),
    ("pc_lhs_bcast_m4_k32_n12", (1, 4, 32), (3, 32, 12), False, False, True, True),
    ("pt_4d_bcast_m3_k32_n8", (2, 1, 3, 32), (3, 32, 8), False, False, False, True),
    ("ties_pc_m1_k64_n24", (1, 1, 64), (64, 24), False, False, True, True),
    ("ties_pt_adjy_m3_k96_n40", (1, 3, 96), (40, 96), False, True, False, False),
    ("ties_pc_rhsbatch_m1_b4_k64_n16", (4, 1, 64), (4, 64, 16), False, False, True, True),
    ("pc_m128_k256_n96", (1, 128, 256), (256, 96), False, False, True, True),
]


def build(lhs_shape, rhs_shape, adj_x, adj_y, per_channel, asym):
    m = HandModel()
    x = m.input("x", list(lhs_shape), np.float32)
    rr = len(rhs_shape)
    n = rhs_shape[-2] if adj_y else rhs_shape[-1]
    qd = rr - 2 if adj_y else rr - 1
    if per_channel:
        sc = (rng.random(n) * 0.01 + 0.001).astype(np.float32)
        zp = np.zeros(n, np.int64)
    else:
        sc = np.array([rng.random() * 0.01 + 0.002], np.float32)
        zp = np.zeros(1, np.int64)
        qd = 0
    w = m.const("w", rng.integers(-127, 128, rhs_shape).astype(np.int8), quant=(sc, zp, qd))
    rows = lhs_shape[-1] if adj_x else lhs_shape[-2]
    lb = list(lhs_shape[:-2])
    rb = list(rhs_shape[:-2])
    nb = max(len(lb), len(rb))
    lb = [1] * (nb - len(lb)) + lb
    rb = [1] * (nb - len(rb)) + rb
    out_shape = [max(a, b) for a, b in zip(lb, rb)] + [rows, n]
    o = m.tensor("o", out_shape, np.float32)
    opt = fb.BatchMatMulOptionsT()
    opt.adjX, opt.adjY, opt.asymmetricQuantizeInputs = adj_x, adj_y, asym
    m.op("BATCH_MATMUL", [x, w], [o], "BatchMatMulOptions", opt)
    m.output(o)
    return m.build()


def inputs(name, lhs_shape, adj_x):
    x = (rng.standard_normal(lhs_shape) * 2 + 0.3).astype(np.float32)
    if "ties" in name:
        # Logical rows (of K values; for adj_x the columns as stored): min -128, max 127, so the row's scale is 1 and its
        # zero point 0, and x · scale is x; half-integers are ties.
        logical = np.swapaxes(x, -1, -2).copy() if adj_x else x
        flat = logical.reshape(-1, logical.shape[-1])
        k = flat.shape[1]
        for r in range(flat.shape[0]):
            flat[r] = rng.integers(-127, 127, k) + rng.choice([0.0, 0.5, 0.25, -0.5], k)
            flat[r, 0], flat[r, 1] = -128, 127
        logical = flat.reshape(logical.shape)
        x = np.ascontiguousarray(np.swapaxes(logical, -1, -2) if adj_x else logical, dtype=np.float32)
    return x


def run(model, x, resolver):
    it = litert.Interpreter(model_content=model, experimental_op_resolver_type=resolver)
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    return it.get_tensor(it.get_output_details()[0]["index"])


def main():
    out = sys.argv[1]
    for name, lhs_shape, rhs_shape, adj_x, adj_y, per_channel, asym in CASES:
        model = build(lhs_shape, rhs_shape, adj_x, adj_y, per_channel, asym)
        x = inputs(name, lhs_shape, adj_x)
        builtin = run(model, x, litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        xnn = run(model, x, litert.OpResolverType.AUTO)
        base = os.path.join(out, f"xnn_qd8_bmm_{name}")
        with open(base + ".tflite", "wb") as fh:
            fh.write(model)
        np.savez(base + ".npz", input_0=x, output_0=builtin, output_xnnpack_0=xnn)
        print(name, builtin.shape, "max |xnnpack - builtin| =", float(np.max(np.abs(builtin - xnn))))


if __name__ == "__main__":
    main()
