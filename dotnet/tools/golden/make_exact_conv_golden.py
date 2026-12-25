#!/usr/bin/env python3
"""Float CONV_2D / DEPTHWISE_CONV_2D goldens recorded with one thread, checked bit for bit in exact mode
(GoldenTests.ExactModeFloatKernelsAreBitExact: every exact_f32_* case).

Usage: make_exact_conv_golden.py <golden_dir>   (venv with ai-edge-litert, numpy)

With one thread (recommended_num_threads == 1) upstream's conv.cc runs kGenericOptimized: optimized_ops::Conv, im2col
over the whole batch and cpu_backend_gemm, which x86 builds run on Eigen (GEMM order: EigenGemm); grouped convolutions
run kReference. Depthwise runs optimized_ops::DepthwiseConv (bias first, taps in filter order, mul + add). With more
threads upstream's conv uses Eigen's multithreaded tensor contraction instead (thread- and cost-model-dependent),
which the port does not reproduce, so these are recorded with num_threads=1.
Shapes cover gebp's row groups (output channels 8k, +4, +1..3), column groups (pixels), the coefficient-based product
(k + m + n < 20), batches > 1 (one GEMM over the batch), dilation (dilated im2col), groups (the reference kernel) and
depthwise multipliers; depths stay below gebp's depth block (680 with a 32 KiB L1) so the outputs do not depend on
the host's cache sizes.

Writes exact_f32_conv.tflite / .npz and exact_f32_depthwise.tflite / .npz (input_<i>, output_<i> from
BUILTIN_WITHOUT_DEFAULT_DELEGATES, one thread).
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


def randn(*shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def act(name):
    return getattr(fb.ActivationFunctionType, name)


def out_size(n, k, s, d, pad):
    ek = (k - 1) * d + 1
    return (n + s - 1) // s if pad == "SAME" else (n - ek + s) // s


def conv_model():
    m, xs, outs = HandModel(), [], []
    # (batch, h, w, ic, oc, kh, kw, stride, dilation, padding, groups, bias, activation)
    for i, (b, h, w, ic, oc, kh, kw, s, d, pad, g, with_bias, a) in enumerate([
            (1, 9, 11, 16, 21, 1, 1, 1, 1, "VALID", 1, True, "NONE"),      # 1x1: no im2col
            (2, 8, 7, 5, 13, 3, 3, 1, 1, "SAME", 1, True, "RELU"),         # batches, padding
            (1, 12, 10, 8, 17, 3, 3, 2, 1, "SAME", 1, True, "RELU6"),      # stride 2
            (1, 9, 9, 6, 11, 3, 3, 1, 2, "SAME", 1, True, "NONE"),         # dilated im2col
            (1, 7, 7, 3, 16, 5, 5, 2, 1, "VALID", 1, True, "RELU_N1_TO_1"),
            (1, 6, 6, 8, 12, 3, 3, 1, 1, "SAME", 4, True, "NONE"),         # grouped: kReference
            (1, 2, 2, 2, 3, 1, 1, 1, 1, "VALID", 1, True, "NONE"),         # coefficient-based product
            (1, 10, 10, 64, 40, 3, 3, 1, 1, "SAME", 1, True, "RELU")]):    # k = 576
        x = m.input(f"x{i}", [b, h, w, ic], np.float32)
        wt = m.const(f"w{i}", randn(oc, kh, kw, ic // g, scale=0.3))
        bias = m.const(f"b{i}", randn(oc, scale=0.5)) if with_bias else -1
        o = m.tensor(f"o{i}", [b, out_size(h, kh, s, d, pad), out_size(w, kw, s, d, pad), oc], np.float32)
        opt = fb.Conv2DOptionsT()
        opt.padding, opt.strideH, opt.strideW = getattr(fb.Padding, pad), s, s
        opt.dilationHFactor, opt.dilationWFactor, opt.fusedActivationFunction = d, d, act(a)
        m.op("CONV_2D", [x, wt, bias], [o], "Conv2DOptions", opt)
        xs.append(randn(b, h, w, ic))
        outs.append(o)
    m.output(*outs)
    return m.build(), xs


def depthwise_model():
    m, xs, outs = HandModel(), [], []
    # (batch, h, w, ic, multiplier, k, stride, dilation, padding, activation)
    for i, (b, h, w, ic, mult, k, s, d, pad, a) in enumerate([
            (1, 9, 9, 24, 1, 3, 1, 1, "SAME", "RELU6"), (2, 8, 7, 7, 1, 3, 2, 1, "SAME", "NONE"),
            (1, 10, 10, 5, 2, 3, 1, 1, "VALID", "NONE"), (1, 9, 9, 12, 1, 5, 1, 2, "SAME", "RELU"),
            (1, 11, 11, 33, 1, 7, 2, 1, "SAME", "NONE"), (1, 6, 6, 3, 4, 3, 1, 1, "SAME", "RELU_N1_TO_1")]):
        oc = ic * mult
        x = m.input(f"x{i}", [b, h, w, ic], np.float32)
        wt = m.const(f"w{i}", randn(1, k, k, oc, scale=0.3))
        o = m.tensor(f"o{i}", [b, out_size(h, k, s, d, pad), out_size(w, k, s, d, pad), oc], np.float32)
        opt = fb.DepthwiseConv2DOptionsT()
        opt.padding, opt.strideH, opt.strideW, opt.depthMultiplier = getattr(fb.Padding, pad), s, s, mult
        opt.dilationHFactor, opt.dilationWFactor, opt.fusedActivationFunction = d, d, act(a)
        m.op("DEPTHWISE_CONV_2D", [x, wt, m.const(f"b{i}", randn(oc, scale=0.5))], [o], "DepthwiseConv2DOptions", opt)
        xs.append(randn(b, h, w, ic))
        outs.append(o)
    m.output(*outs)
    return m.build(), xs


CASES = [("exact_f32_conv", conv_model), ("exact_f32_depthwise", depthwise_model)]


def main():
    out = sys.argv[1]
    for name, build in CASES:
        model, xs = build()
        it = litert.Interpreter(model_content=model, num_threads=1,
                                experimental_op_resolver_type=litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        it.allocate_tensors()
        for d, x in zip(it.get_input_details(), xs):
            assert list(d["shape"]) == list(x.shape), (d["name"], d["shape"], x.shape)
            it.set_tensor(d["index"], x)
        it.invoke()
        ys = [it.get_tensor(d["index"]) for d in it.get_output_details()]
        arrays = {f"input_{i}": x for i, x in enumerate(xs)}
        arrays.update({f"output_{i}": y for i, y in enumerate(ys)})
        with open(os.path.join(out, name + ".tflite"), "wb") as fh:
            fh.write(model)
        np.savez(os.path.join(out, name + ".npz"), **arrays)
        print(name, len(xs), "inputs,", len(ys), "outputs")


if __name__ == "__main__":
    main()
