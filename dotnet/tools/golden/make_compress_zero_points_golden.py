#!/usr/bin/env python3
"""Goldens for InterpreterOptions::SetCompressQuantizationZeroPoints (interpreter_builder.cc ParseQuantization).

Usage: make_compress_zero_points_golden.py <golden_dir>   (venv with ai-edge-litert, numpy, flatbuffers)

Writes compress_zp_<name>.tflite / .npz: hand-built models with per-channel quantization whose zero points are all
identical (non-zero for QUANTIZE / DEQUANTIZE, zero for the CONV_2D filter and bias) or not. The .npz holds input_<i>,
output_<i> (builtin kernels, BUILTIN_WITHOUT_DEFAULT_DELEGATES), output_compressed_<i> (the same with
experimental_compress_quantization_zero_points=True), output_xnnpack_<i> (OpResolverType.AUTO, compressed), and
zero_point_sizes / zero_point_sizes_compressed: per tensor index, the number of zero points the interpreter holds
(get_tensor_details' quantization_parameters).
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
from ai_edge_litert import interpreter as litert
from ai_edge_litert import schema_py_generated as fb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hand_model import HandModel  # noqa: E402

rng = np.random.default_rng(20261227)


def dequantize(zps):
    m = HandModel()
    x = m.input("x", [3, 4], np.int8, quant=([0.1, 0.2, 0.25, 0.5], zps, 1))
    y = m.tensor("y", [3, 4], np.float32)
    m.op("DEQUANTIZE", [x], [y])
    m.output(y)
    return m.build(), [rng.integers(-128, 128, (3, 4)).astype(np.int8)]


def quantize():
    m = HandModel()
    x = m.input("x", [3, 4], np.float32)
    y = m.tensor("y", [3, 4], np.int8, quant=([0.05, 0.1, 0.2, 0.4], [7] * 4, 1))
    m.op("QUANTIZE", [x], [y])
    m.output(y)
    return m.build(), [(rng.standard_normal((3, 4)) * 10).astype(np.float32)]


def conv_and_dequantize():
    """A per-channel int8 CONV_2D (filter / bias zero points all 0) next to a DEQUANTIZE with distinct zero points."""
    m = HandModel()
    x = m.input("x", [1, 5, 5, 3], np.int8, quant=(0.05, -3))
    oc = 4
    wscale = [0.01, 0.02, 0.015, 0.03]
    w = m.const("w", rng.integers(-127, 128, (oc, 3, 3, 3)).astype(np.int8), quant=(wscale, [0] * oc, 0))
    b = m.const("b", rng.integers(-500, 500, oc).astype(np.int32), quant=([0.05 * s for s in wscale], [0] * oc, 0))
    y = m.tensor("y", [1, 3, 3, oc], np.int8, quant=(0.1, 2))
    opts = fb.Conv2DOptionsT()
    opts.padding, opts.strideW, opts.strideH = fb.Padding.VALID, 1, 1
    opts.dilationWFactor = opts.dilationHFactor = 1
    m.op("CONV_2D", [x, w, b], [y], "Conv2DOptions", opts)
    d = m.input("d", [2, 4], np.int8, quant=([0.1, 0.2, 0.3, 0.4], [1, 2, 3, 4], 1))
    e = m.tensor("e", [2, 4], np.float32)
    m.op("DEQUANTIZE", [d], [e])
    m.output(y, e)
    return m.build(), [rng.integers(-128, 128, (1, 5, 5, 3)).astype(np.int8),
                       rng.integers(-128, 128, (2, 4)).astype(np.int8)]


CASES = {
    "dequantize": lambda: dequantize([-5] * 4),
    "quantize": quantize,
    "conv_and_dequantize": conv_and_dequantize,
}


def run(path, inputs, resolver, compress):
    interp = litert.Interpreter(model_path=path, experimental_op_resolver_type=resolver,
                                experimental_compress_quantization_zero_points=compress)
    interp.allocate_tensors()
    for d, x in zip(interp.get_input_details(), inputs):
        interp.set_tensor(d["index"], x)
    interp.invoke()
    sizes = np.zeros(len(interp.get_tensor_details()), np.int32)
    for d in interp.get_tensor_details():
        sizes[d["index"]] = len(d["quantization_parameters"]["zero_points"])
    return [interp.get_tensor(d["index"]) for d in interp.get_output_details()], sizes


def main():
    out_dir = sys.argv[1]
    builtin = litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    for name, make in CASES.items():
        data, inputs = make()
        path = os.path.join(out_dir, f"compress_zp_{name}.tflite")
        with open(path, "wb") as f:
            f.write(data)
        arrays = {f"input_{i}": x for i, x in enumerate(inputs)}
        ys, sizes = run(path, inputs, builtin, False)
        yc, sizes_c = run(path, inputs, builtin, True)
        yx, _ = run(path, inputs, litert.OpResolverType.AUTO, True)
        for i, y in enumerate(ys):
            arrays[f"output_{i}"] = y
            arrays[f"output_compressed_{i}"] = yc[i]
            arrays[f"output_xnnpack_{i}"] = yx[i]
        arrays["zero_point_sizes"], arrays["zero_point_sizes_compressed"] = sizes, sizes_c
        np.savez(os.path.join(out_dir, f"compress_zp_{name}.npz"), **arrays)
        same = [np.array_equal(a, b) for a, b in zip(ys, yc)]
        print(f"compress_zp_{name}: zero points {sizes.tolist()} -> {sizes_c.tolist()}; compressed == builtin: {same}; "
              f"xnnpack == builtin: {[np.array_equal(a, b) for a, b in zip(ys, yx)]}")


if __name__ == "__main__":
    main()
