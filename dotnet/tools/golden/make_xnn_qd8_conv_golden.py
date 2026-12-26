#!/usr/bin/env python3
"""Dynamically quantized CONV_2D goldens (float input, constant int8 weights) with XNNPACK outputs, for the port's
default (qd8-f32-qc8w) path.

Usage: make_xnn_qd8_conv_golden.py <golden_dir>   (venv with ai-edge-litert, numpy)

Writes xnn_qd8_conv_<cfg>.tflite / .npz with input_0, output_0 (builtin hybrid kernels) and output_xnnpack_0
(OpResolverType.AUTO, upstream's default CPU path). The XNNPACK delegate quantizes each batch image with one set of
parameters (num_nonbatch_dims = 3) and runs a qd8-f32-qc8w convolution; 1x1 / stride 1 / ungrouped convolutions become
fully connected nodes quantized per pixel. The integer sums are exact, so the outputs do not depend on the ISA's
micro-kernels (only on FMA in the epilogue).
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ai_edge_litert import interpreter as litert
from ai_edge_litert import schema_py_generated as fb
from hand_model import HandModel

rng = np.random.default_rng(20261226)

# (name, input shape, output channels, kh, kw, stride, padding, dilation, filter input channels, per-channel, act)
CASES = [
    ("3x3_same_c16_oc24", (1, 8, 8, 16), 24, 3, 3, 1, "SAME", 1, 16, True, None),
    ("3x3_valid_s2_b2_pertensor", (2, 9, 9, 8), 16, 3, 3, 2, "VALID", 1, 8, False, "RELU"),
    ("1x1_fc_c32_oc40", (1, 6, 6, 32), 40, 1, 1, 1, "VALID", 1, 32, True, None),
    ("1x1_fc_b2_c12_oc20_relu6", (2, 5, 7, 12), 20, 1, 1, 1, "SAME", 1, 12, True, "RELU6"),
    ("1x1_s2_c16_oc24", (1, 9, 9, 16), 24, 1, 1, 2, "VALID", 1, 16, True, None),
    ("1x1_c1_oc1", (1, 7, 7, 1), 1, 1, 1, 1, "VALID", 1, 1, True, None),
    ("grouped_g2_3x3_c16_oc24_relu6", (1, 8, 8, 16), 24, 3, 3, 1, "SAME", 1, 8, True, "RELU6"),
    ("3x3_dil2_same_c8_oc16", (1, 11, 11, 8), 16, 3, 3, 1, "SAME", 2, 8, True, "RELU_N1_TO_1"),
    ("5x5_same_s2_stem_c3_oc32", (2, 16, 16, 3), 32, 5, 5, 2, "SAME", 1, 3, True, None),
]


def build(shape, oc, kh, kw, stride, pad, dil, fic, per_channel, act):
    m = HandModel()
    x = m.input("x", list(shape), np.float32)
    w = rng.integers(-127, 128, (oc, kh, kw, fic)).astype(np.int8)
    sc = (rng.random(oc) * 0.01 + 0.001).astype(np.float32) if per_channel else np.array([0.004], np.float32)
    wt = m.const("w", w, quant=(sc, np.zeros(len(sc), np.int64), 0))
    b = m.const("b", rng.standard_normal(oc).astype(np.float32))
    ekh, ekw = (kh - 1) * dil + 1, (kw - 1) * dil + 1
    if pad == "VALID":
        oh, ow = (shape[1] - ekh) // stride + 1, (shape[2] - ekw) // stride + 1
    else:
        oh, ow = -(-shape[1] // stride), -(-shape[2] // stride)
    o = m.tensor("o", [shape[0], oh, ow, oc], np.float32)
    opt = fb.Conv2DOptionsT()
    opt.padding = getattr(fb.Padding, pad)
    opt.strideH = opt.strideW = stride
    opt.dilationHFactor = opt.dilationWFactor = dil
    if act is not None:
        opt.fusedActivationFunction = getattr(fb.ActivationFunctionType, act)
    m.op("CONV_2D", [x, wt, b], [o], "Conv2DOptions", opt)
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
    for name, *cfg in CASES:
        model = build(*cfg)
        x = (rng.standard_normal(cfg[0]) * 2 + 0.3).astype(np.float32)
        builtin = run(model, x, litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        xnn = run(model, x, litert.OpResolverType.AUTO)
        base = os.path.join(out, f"xnn_qd8_conv_{name}")
        with open(base + ".tflite", "wb") as fh:
            fh.write(model)
        np.savez(base + ".npz", input_0=x, output_0=builtin, output_xnnpack_0=xnn)
        print(name, "max |xnnpack - builtin| =", float(np.max(np.abs(builtin - xnn))))


if __name__ == "__main__":
    main()
