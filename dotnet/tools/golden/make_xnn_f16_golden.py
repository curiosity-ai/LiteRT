#!/usr/bin/env python3
"""FLOAT16 SUB / DIV / RELU through XNNPACK (OpResolverType.AUTO), whose builtin kernels have no 16-bit path.

Usage: make_xnn_f16_golden.py <golden_dir>   (venv with ai-edge-litert, numpy, flatbuffers)

Writes <golden_dir>/xnn_f16/binary_unary.tflite / .npz: inputs x, y (FLOAT16, with zeros of both signs, infinities, NaN,
subnormals and values whose difference / quotient overflows) and output_xnnpack_<i> for SUB(x, y), DIV(x, y), RELU(x),
SUB(x, y) with a fused RELU6 and DIV(x, broadcast y).
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ai_edge_litert import interpreter as litert
from ai_edge_litert import schema_py_generated as fb

from hand_model import HandModel


def main():
    out = os.path.join(sys.argv[1], "xnn_f16")
    os.makedirs(out, exist_ok=True)
    shape = [5, 41]
    m = HandModel()
    x = m.input("x", shape, np.float16)
    y = m.input("y", shape, np.float16)
    yb = m.input("y_row", [1, shape[1]], np.float16)
    outs = []
    for name, op, opts_type, opts, inputs in [
        ("sub", "SUB", "SubOptions", fb.SubOptionsT(), [x, y]),
        ("div", "DIV", "DivOptions", fb.DivOptionsT(), [x, y]),
        ("relu", "RELU", None, None, [x]),
        ("sub_relu6", "SUB", "SubOptions", None, [x, y]),
        ("div_broadcast", "DIV", "DivOptions", fb.DivOptionsT(), [x, yb]),
    ]:
        if name == "sub_relu6":
            opts = fb.SubOptionsT()
            opts.fusedActivationFunction = fb.ActivationFunctionType.RELU6
        t = m.tensor(name, shape, np.float16)
        m.op(op, inputs, [t], opts_type, opts)
        outs.append(t)
    m.output(*outs)
    model = m.build()
    rng = np.random.default_rng(20261224)
    xs = (rng.standard_normal(shape) * 50).astype(np.float16)
    ys = (rng.standard_normal(shape) * 3).astype(np.float16)
    special = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 6e-8, -6e-8, 65504, -65504, 1e-4, 60000, -60000], np.float16)
    xs[0, :len(special)] = special
    ys[1, :len(special)] = special
    # Overflowing differences and quotients, and subnormal results.
    xs[2, :4] = [65504, -65504, 60000, 1e-4]
    ys[2, :4] = [-65504, 65504, 1e-3, 6e4]
    yr = (rng.standard_normal([1, shape[1]]) * 2).astype(np.float16)
    yr[0, :3] = [0.0, -0.0, np.inf]
    it = litert.Interpreter(model_content=model, experimental_op_resolver_type=litert.OpResolverType.AUTO)
    it.allocate_tensors()
    for d, v in zip(it.get_input_details(), [xs, ys, yr]):
        it.set_tensor(d["index"], v)
    it.invoke()
    arrays = {"input_0": xs, "input_1": ys, "input_2": yr}
    for i, d in enumerate(it.get_output_details()):
        arrays[f"output_xnnpack_{i}"] = it.get_tensor(d["index"])
    with open(os.path.join(out, "binary_unary.tflite"), "wb") as f:
        f.write(model)
    np.savez(os.path.join(out, "binary_unary.npz"), **arrays)
    print("binary_unary", [a.dtype for a in arrays.values()])


if __name__ == "__main__":
    main()
