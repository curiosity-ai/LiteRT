#!/usr/bin/env python3
"""Quantized (int8 / uint8) goldens with XNNPACK outputs for ops whose default-mode arithmetic is XNNPACK's qs8 / qu8
kernels: MEAN / SUM (reduce-nd: raw sums, fp32 scale, nearbyint), LEAKY_RELU (qs8 / qu8-vlrelu Q8 multipliers) and
TRANSPOSE_CONV (qs8 / qu8 deconvolution with fp32 requantization).

Usage: make_xnn_q8_golden.py <golden_dir>   (venv with ai-edge-litert, numpy)

Writes xnn_q8_<cfg>.tflite / .npz with input_0, output_0 (builtin kernels) and output_xnnpack_0 (OpResolverType.AUTO,
upstream's default CPU path). The integer kernels give the same results on every x86 ISA.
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


def q_input(m, shape, dt, scale, zp):
    return m.input("x", list(shape), dt, quant=(scale, zp))


def reduce_case(op, shape, axes, keep, dt, sin, zin, sout, zout):
    def build():
        m = HandModel()
        x = q_input(m, shape, dt, sin, zin)
        ax = m.const("axes", np.array(axes, np.int32))
        oshape = [1 if i in axes else d for i, d in enumerate(shape)] if keep else [d for i, d in enumerate(shape) if i not in axes]
        o = m.tensor("o", oshape, dt, quant=(sout, zout))
        opt = fb.ReducerOptionsT()
        opt.keepDims = keep
        m.op(op, [x, ax], [o], "ReducerOptions", opt)
        m.output(o)
        return m.build(), shape, dt
    return build


def leaky_case(shape, dt, alpha, sin, zin, sout, zout):
    def build():
        m = HandModel()
        x = q_input(m, shape, dt, sin, zin)
        o = m.tensor("o", list(shape), dt, quant=(sout, zout))
        opt = fb.LeakyReluOptionsT()
        opt.alpha = alpha
        m.op("LEAKY_RELU", [x], [o], "LeakyReluOptions", opt)
        m.output(o)
        return m.build(), shape, dt
    return build


def tconv_case(shape, oc, k, stride, pad, per_channel, bias, act):
    def build():
        m = HandModel()
        x = q_input(m, shape, np.int8, 0.05, -5)
        ic = shape[3]
        oh, ow = (shape[1] * stride, shape[2] * stride) if pad == "SAME" else ((shape[1] - 1) * stride + k, (shape[2] - 1) * stride + k)
        os_ = m.const("oshape", np.array([shape[0], oh, ow, oc], np.int32))
        sw = (rng.random(oc) * 0.02 + 0.002).astype(np.float32) if per_channel else np.array([0.01], np.float32)
        w = m.const("w", rng.integers(-127, 128, (oc, k, k, ic)).astype(np.int8), quant=(sw, np.zeros(len(sw), np.int64), 0))
        ins = [os_, w, x]
        if bias:
            bsc = (0.05 * np.broadcast_to(sw, (oc,))).astype(np.float32)
            ins.append(m.const("b", rng.integers(-2000, 2000, oc).astype(np.int32), quant=(bsc, np.zeros(oc, np.int64), 0)))
        o = m.tensor("o", [shape[0], oh, ow, oc], np.int8, quant=(0.08, 3))
        opt = fb.TransposeConvOptionsT()
        opt.padding = getattr(fb.Padding, pad)
        opt.strideH = opt.strideW = stride
        if act is not None:
            opt.fusedActivationFunction = getattr(fb.ActivationFunctionType, act)
        m.op("TRANSPOSE_CONV", ins, [o], "TransposeConvOptions", opt)
        m.output(o)
        return m.build(), shape, np.int8
    return build


CASES = {
    "tconv_same_s2_i8": tconv_case((1, 5, 6, 8), 12, 3, 2, "SAME", True, True, None),
    "tconv_valid_s1_b2_i8": tconv_case((2, 4, 4, 6), 5, 3, 1, "VALID", True, True, "RELU"),
    "tconv_same_s2_nobias_i8": tconv_case((1, 6, 6, 16), 6, 4, 2, "SAME", True, False, None),
    "mean_hw_keep_i8": reduce_case("MEAN", (1, 7, 7, 8), [1, 2], True, np.int8, 0.05, -3, 0.02, 5),
    "mean_hw_b2_i8": reduce_case("MEAN", (2, 5, 6, 24), [1, 2], False, np.int8, 0.1, 10, 0.1, 10),
    "mean_last_i8": reduce_case("MEAN", (3, 4, 50), [2], False, np.int8, 0.03, 7, 0.01, -20),
    "mean_all_i8": reduce_case("MEAN", (2, 3, 17), [0, 1, 2], False, np.int8, 0.07, -100, 0.005, 3),
    "mean_mid_u8": reduce_case("MEAN", (2, 9, 13), [1], True, np.uint8, 0.05, 120, 0.03, 100),
    "sum_last_i8": reduce_case("SUM", (4, 12), [1], False, np.int8, 0.01, 2, 0.08, -1),
    "sum_hw_u8": reduce_case("SUM", (1, 4, 4, 8), [1, 2], True, np.uint8, 0.004, 128, 0.05, 90),
    "leaky_i8": leaky_case((2, 9, 11), np.int8, 0.2, 0.05, -10, 0.04, -60),
    "leaky_neg_alpha_i8": leaky_case((300,), np.int8, -0.5, 0.1, 20, 0.06, 0),
    "leaky_big_alpha_i8": leaky_case((257,), np.int8, 3.0, 0.02, 0, 0.05, 2),
    "leaky_u8": leaky_case((4, 70), np.uint8, 0.1, 0.03, 128, 0.02, 64),
}


def run(model, x, resolver):
    it = litert.Interpreter(model_content=model, experimental_op_resolver_type=resolver)
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    delegated = any(o["op_name"] == "DELEGATE" for o in it._get_ops_details())
    return it.get_tensor(it.get_output_details()[0]["index"]), delegated


def main():
    out = sys.argv[1]
    for name, build in CASES.items():
        model, shape, dt = build()
        info = np.iinfo(dt)
        x = rng.integers(info.min, info.max + 1, shape).astype(dt)
        builtin, _ = run(model, x, litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        xnn, delegated = run(model, x, litert.OpResolverType.AUTO)
        base = os.path.join(out, f"xnn_q8_{name}")
        with open(base + ".tflite", "wb") as fh:
            fh.write(model)
        np.savez(base + ".npz", input_0=x, output_0=builtin, output_xnnpack_0=xnn)
        diff = int(np.max(np.abs(builtin.astype(np.int32) - xnn.astype(np.int32))))
        print(name, "delegated" if delegated else "NOT delegated", "max |xnnpack - builtin| =", diff)


if __name__ == "__main__":
    main()
