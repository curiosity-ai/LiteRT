#!/usr/bin/env python3
"""Goldens for XNNPACK's FORCE_FP16 flag (TFLITE_XNNPACK_DELEGATE_FLAG_FORCE_FP16 through CpuOptions::SetXNNPackFlags).

Usage: make_xnn_fp16_golden.py <golden_dir>                 (venv with ai-edge-litert, numpy, flatbuffers; x86-64, gdb)
       make_xnn_fp16_golden.py --tier <name> <golden_dir>   (run by the first form under gdb, see TIERS)

Writes <golden_dir>/xnn_fp16/<name>.tflite / .npz: input_<i>, output_<i> (builtin kernels), output_xnnpack_<i>
(CompiledModel, default flags QS8 | QU8) and, for every tier this CPU can show, output_xnnpack_fp16_<tier>_<i>
(CompiledModel with QS8 | QU8 | FORCE_FP16). XNNPACK picks its f16 micro-kernels from the CPU features cpuinfo reports;
xnn_arch_mask.gdb runs the wheel with those features ANDed with a mask (before XNNPACK initialises its configs), so the
lower tiers' kernels run natively on this CPU. That is exact where an emulator is not: qemu 8.2's F16C conversions
honour MXCSR FTZ / DAZ (the hardware ignores them, and XNNPACK runs with both set) and its RCPPS / RSQRTPS are exact
instead of the hardware's 12-bit approximations (XNNPACK's f16 sigmoid / sqrt / rsqrt use them).
Tiers (TIERS): amx (AMX-FP16 + AVX512-FP16, e.g. this CPU: CPUID.(7,1):EAX[21]), avx512fp16 (AVX512-FP16 without
AMX-FP16, e.g. Sapphire Rapids), avx512skx (AVX-512 without FP16), avx2 (AVX2 + FMA3 + F16C), avx (no F16C: the f16 nodes
fall back to fp32, src/subgraph/rewrites/cvt_to_fp32.cc) and sse (SSE4.1).
"""
import os
import subprocess
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
from ai_edge_litert import interpreter as litert
from ai_edge_litert import schema_py_generated as fb
from ai_edge_litert.compiled_model import CompiledModel
from ai_edge_litert.hardware_accelerator import HardwareAccelerator
from ai_edge_litert.options import CpuOptions, Options

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hand_model import HandModel  # noqa: E402

DEFAULT_FLAGS = 0x1 | 0x2
FP16_FLAGS = DEFAULT_FLAGS | 0x4
# XNNPACK arch_flags masks (src/xnnpack/hardware-config.h): bit 12 avx512fp16, 21 avx512amxfp16; 0xFF keeps sse .. avx2.
TIERS = {"amx": None, "avx512fp16": ~(1 << 21), "avx512skx": ~((1 << 12) | (1 << 21)), "avx2": 0xFF, "avx": 0x1F, "sse": 0x0F}
A = fb.ActivationFunctionType
P = fb.Padding


def rng(seed):
    return np.random.default_rng(20261227 + seed)


def conv_opts(stride=1, pad=P.SAME, act=A.NONE, dil=1):
    o = fb.Conv2DOptionsT()
    o.padding, o.strideW, o.strideH, o.fusedActivationFunction = pad, stride, stride, act
    o.dilationWFactor = o.dilationHFactor = dil
    return o


def dw_opts(stride=1, pad=P.SAME, act=A.NONE, mult=1, dil=1):
    o = fb.DepthwiseConv2DOptionsT()
    o.padding, o.strideW, o.strideH, o.depthMultiplier, o.fusedActivationFunction = pad, stride, stride, mult, act
    o.dilationWFactor = o.dilationHFactor = dil
    return o


def pool_opts(k, stride, pad=P.SAME, act=A.NONE, kw=None):
    o = fb.Pool2DOptionsT()
    o.padding, o.strideW, o.strideH, o.filterHeight, o.filterWidth = pad, stride, stride, k, kw or k
    o.fusedActivationFunction = act
    return o


def out_hw(h, k, s, pad, dil=1):
    ke = (k - 1) * dil + 1
    return (h + s - 1) // s if pad == P.SAME else (h - ke) // s + 1


def conv(h, x, shape, cout, k, r, stride=1, pad=P.SAME, act=A.NONE, dil=1, groups=1, name="conv", bias=True):
    n, hh, ww, cin = shape
    w = h.const(f"{name}_w", (r.standard_normal((cout, k, k, cin // groups)) / np.sqrt(k * k * cin / groups)).astype(np.float32))
    ins = [x, w]
    if bias:
        ins.append(h.const(f"{name}_b", (0.1 * r.standard_normal(cout)).astype(np.float32)))
    oshape = [n, out_hw(hh, k, stride, pad, dil), out_hw(ww, k, stride, pad, dil), cout]
    y = h.tensor(name, oshape, np.float32)
    h.op("CONV_2D", ins, [y], "Conv2DOptions", conv_opts(stride, pad, act, dil))
    return y, oshape


def dwconv(h, x, shape, k, r, stride=1, pad=P.SAME, act=A.NONE, mult=1, dil=1, name="dw", kw=None):
    n, hh, ww, c = shape
    kw = kw or k
    w = h.const(f"{name}_w", (r.standard_normal((1, k, kw, c * mult)) / np.sqrt(k * kw)).astype(np.float32))
    b = h.const(f"{name}_b", (0.1 * r.standard_normal(c * mult)).astype(np.float32))
    oshape = [n, out_hw(hh, k, stride, pad, dil), out_hw(ww, kw, stride, pad, dil), c * mult]
    y = h.tensor(name, oshape, np.float32)
    h.op("DEPTHWISE_CONV_2D", [x, w, b], [y], "DepthwiseConv2DOptions", dw_opts(stride, pad, act, mult, dil))
    return y, oshape


def fc_opts(act=A.NONE, keep=False):
    o = fb.FullyConnectedOptionsT()
    o.fusedActivationFunction, o.keepNumDims = act, keep
    return o


def case_conv():
    r = rng(1)
    h = HandModel()
    s = [1, 13, 11, 8]
    x = h.input("x", s, np.float32)
    outs = [conv(h, x, s, 40, 3, r, act=A.RELU6, name="c3x3_relu6")[0],
            conv(h, x, s, 24, 1, r, name="c1x1")[0],
            conv(h, x, s, 33, 3, r, stride=2, pad=P.VALID, name="c3x3_s2_valid")[0],
            conv(h, x, s, 16, 3, r, groups=2, name="c3x3_groups2")[0],
            conv(h, x, s, 12, 3, r, dil=2, name="c3x3_dil2")[0],
            conv(h, x, s, 20, 5, r, act=A.RELU, name="c5x5_relu")[0]]
    s2 = [2, 17, 15, 3]
    x2 = h.input("x2", s2, np.float32)
    outs.append(conv(h, x2, s2, 16, 3, r, stride=2, act=A.RELU6, name="stem_s2")[0])
    h.output(*outs)
    return h.build(), [r.standard_normal(s).astype(np.float32), r.standard_normal(s2).astype(np.float32)]


def case_depthwise():
    r = rng(2)
    h = HandModel()
    s = [1, 10, 9, 40]
    x = h.input("x", s, np.float32)
    outs = [dwconv(h, x, s, 3, r, act=A.RELU6, name="dw3x3_relu6")[0],
            dwconv(h, x, s, 3, r, stride=2, pad=P.VALID, name="dw3x3_s2")[0],
            dwconv(h, x, s, 5, r, name="dw5x5")[0],
            dwconv(h, x, s, 2, r, pad=P.VALID, name="dw2x2")[0],
            dwconv(h, x, s, 1, r, act=A.RELU, name="dw1x1")[0],
            dwconv(h, x, s, 7, r, name="dw7x7")[0],
            dwconv(h, x, s, 1, r, kw=3, name="dw1x3")[0],
            dwconv(h, x, s, 3, r, dil=2, name="dw3x3_dil2")[0]]
    s2 = [2, 9, 8, 20]
    x2 = h.input("x2", s2, np.float32)
    outs.append(dwconv(h, x2, s2, 3, r, mult=2, act=A.RELU, name="dw3x3_mult2")[0])
    h.output(*outs)
    return h.build(), [r.standard_normal(s).astype(np.float32), r.standard_normal(s2).astype(np.float32)]


def case_fully_connected():
    r = rng(3)
    h = HandModel()
    outs, inputs = [], []
    for i, (m, k, n, act, bias, keep) in enumerate([(1, 200, 33, A.NONE, True, False), (5, 64, 40, A.RELU, True, False),
                                                    (17, 128, 70, A.NONE, False, False), (6, 48, 20, A.RELU6, True, True)]):
        shape = [2, 3, k] if keep else [m, k]
        x = h.input(f"x{i}", shape, np.float32)
        w = h.const(f"w{i}", (r.standard_normal((n, k)) / np.sqrt(k)).astype(np.float32))
        ins = [x, w, h.const(f"b{i}", (0.1 * r.standard_normal(n)).astype(np.float32)) if bias else -1]
        y = h.tensor(f"y{i}", shape[:-1] + [n], np.float32)
        h.op("FULLY_CONNECTED", ins, [y], "FullyConnectedOptions", fc_opts(act, keep))
        outs.append(y)
        inputs.append(r.standard_normal(shape).astype(np.float32))
    h.output(*outs)
    return h.build(), inputs


def case_batch_matmul():
    r = rng(4)
    h = HandModel()
    a = h.input("a", [2, 5, 24], np.float32)
    b = h.input("b", [2, 24, 17], np.float32)
    bt = h.input("bt", [2, 40, 24], np.float32)
    y0 = h.tensor("y0", [2, 5, 17], np.float32)
    h.op("BATCH_MATMUL", [a, b], [y0], "BatchMatMulOptions", fb.BatchMatMulOptionsT())
    o = fb.BatchMatMulOptionsT()
    o.adjY = True
    y1 = h.tensor("y1", [2, 5, 40], np.float32)
    h.op("BATCH_MATMUL", [a, bt], [y1], "BatchMatMulOptions", o)
    h.output(y0, y1)
    return h.build(), [r.standard_normal((2, 5, 24)).astype(np.float32), r.standard_normal((2, 24, 17)).astype(np.float32),
                       r.standard_normal((2, 40, 24)).astype(np.float32)]


def case_batch_matmul_const_rhs():
    """Refused upstream: with FORCE_FP16 the delegate defines the constant right-hand side as an FP32 static value
    marked PACK_TO_FP16, and xnn_define_batch_matrix_multiply's validate_datatypes (raw datatypes, src/subgraph/
    batch-matrix-multiply.c) rejects fp16 x fp32, so the delegate's subgraph fails and so does the CompiledModel."""
    r = rng(13)
    h = HandModel()
    a = h.input("a", [2, 5, 24], np.float32)
    c = h.const("c", (r.standard_normal((24, 40)) / np.sqrt(24)).astype(np.float32))
    y = h.tensor("y", [2, 5, 40], np.float32)
    h.op("BATCH_MATMUL", [a, c], [y], "BatchMatMulOptions", fb.BatchMatMulOptionsT())
    h.output(y)
    return h.build(), [r.standard_normal((2, 5, 24)).astype(np.float32)]


def case_binary():
    r = rng(5)
    h = HandModel()
    s = [2, 7, 37]
    a = h.input("a", s, np.float32)
    b = h.input("b", s, np.float32)
    outs = []
    for name, opt in [("ADD", "AddOptions"), ("SUB", "SubOptions"), ("MUL", "MulOptions"), ("DIV", "DivOptions"),
                      ("MAXIMUM", None), ("MINIMUM", None), ("SQUARED_DIFFERENCE", None)]:
        y = h.tensor(name.lower(), s, np.float32)
        o = getattr(fb, opt + "T")() if opt else None
        h.op(name, [a, b], [y], opt, o)
        outs.append(y)
    c = h.const("c", r.standard_normal(37).astype(np.float32))
    y = h.tensor("add_bcast_relu6", s, np.float32)
    o = fb.AddOptionsT()
    o.fusedActivationFunction = A.RELU6
    h.op("ADD", [a, c], [y], "AddOptions", o)
    outs.append(y)
    k = h.const("k", np.array([0.3713], np.float32))
    y = h.tensor("mul_scalar", s, np.float32)
    h.op("MUL", [a, k], [y], "MulOptions", fb.MulOptionsT())
    outs.append(y)
    alpha = h.const("alpha", (0.25 * r.standard_normal(37)).astype(np.float32))
    y = h.tensor("prelu", s, np.float32)
    h.op("PRELU", [a, alpha], [y])
    outs.append(y)
    y = h.tensor("sub_rev_bcast", s, np.float32)
    h.op("SUB", [c, a], [y], "SubOptions", fb.SubOptionsT())
    outs.append(y)
    y = h.tensor("div_rev_bcast", s, np.float32)
    h.op("DIV", [c, b], [y], "DivOptions", fb.DivOptionsT())
    outs.append(y)
    h.output(*outs)
    return h.build(), [r.standard_normal(s).astype(np.float32), r.standard_normal(s).astype(np.float32)]


def case_pooling():
    r = rng(6)
    h = HandModel()
    s = [1, 15, 13, 24]
    x = h.input("x", s, np.float32)
    outs = []
    for i, (op, k, st, pad, act, kw) in enumerate([("AVERAGE_POOL_2D", 3, 2, P.SAME, A.NONE, None),
                                                   ("AVERAGE_POOL_2D", 2, 2, P.VALID, A.NONE, None),
                                                   ("AVERAGE_POOL_2D", 15, 1, P.VALID, A.NONE, 13),
                                                   ("AVERAGE_POOL_2D", 3, 1, P.SAME, A.RELU6, None),
                                                   ("MAX_POOL_2D", 3, 2, P.SAME, A.NONE, None),
                                                   ("MAX_POOL_2D", 2, 2, P.VALID, A.RELU, None)]):
        oshape = [1, out_hw(15, k, st, pad), out_hw(13, kw or k, st, pad), 24]
        y = h.tensor(f"p{i}", oshape, np.float32)
        h.op(op, [x], [y], "Pool2DOptions", pool_opts(k, st, pad, act, kw))
        outs.append(y)
    h.output(*outs)
    return h.build(), [(3 * r.standard_normal(s)).astype(np.float32)]


def case_softmax():
    r = rng(7)
    h = HandModel()
    x0 = h.input("x0", [5, 1003], np.float32)
    x1 = h.input("x1", [4, 3, 77], np.float32)
    y0 = h.tensor("y0", [5, 1003], np.float32)
    o = fb.SoftmaxOptionsT()
    o.beta = 1.0
    h.op("SOFTMAX", [x0], [y0], "SoftmaxOptions", o)
    y1 = h.tensor("y1", [4, 3, 77], np.float32)
    o = fb.SoftmaxOptionsT()
    o.beta = 1.0
    h.op("SOFTMAX", [x1], [y1], "SoftmaxOptions", o)
    h.output(y0, y1)
    return h.build(), [(4 * r.standard_normal((5, 1003))).astype(np.float32), (2 * r.standard_normal((4, 3, 77))).astype(np.float32)]


def case_reduce():
    r = rng(8)
    h = HandModel()
    s = [2, 9, 7, 40]
    x = h.input("x", s, np.float32)
    outs = []
    for i, (op, axes, keep, oshape) in enumerate([("MEAN", [1, 2], True, [2, 1, 1, 40]), ("MEAN", [3], False, [2, 9, 7]),
                                                  ("SUM", [1, 2], False, [2, 40]), ("MEAN", [0], False, [9, 7, 40]),
                                                  ("REDUCE_MAX", [3], False, [2, 9, 7]), ("REDUCE_MIN", [1, 2], True, [2, 1, 1, 40])]):
        ax = h.const(f"axes{i}", np.array(axes, np.int32))
        y = h.tensor(f"r{i}", oshape, np.float32)
        o = fb.ReducerOptionsT()
        o.keepDims = keep
        h.op(op, [x, ax], [y], "ReducerOptions", o)
        outs.append(y)
    h.output(*outs)
    return h.build(), [r.standard_normal(s).astype(np.float32)]


def case_resize():
    r = rng(9)
    h = HandModel()
    x = h.input("x", [1, 7, 9, 24], np.float32)
    size = h.const("size", np.array([13, 17], np.int32))
    outs = []
    for i, (align, half) in enumerate([(False, True), (True, False), (False, False)]):
        y = h.tensor(f"y{i}", [1, 13, 17, 24], np.float32)
        o = fb.ResizeBilinearOptionsT()
        o.alignCorners, o.halfPixelCenters = align, half
        h.op("RESIZE_BILINEAR", [x, size], [y], "ResizeBilinearOptions", o)
        outs.append(y)
    h.output(*outs)
    return h.build(), [r.standard_normal((1, 7, 9, 24)).astype(np.float32)]


UNARY = ["LOGISTIC", "TANH", "HARD_SWISH", "ELU", "LEAKY_RELU", "EXP", "LOG", "SQRT", "RSQRT", "ABS", "NEG", "SQUARE",
         "SIN", "COS", "GELU", "GELU_APPROX", "FLOOR", "CEIL", "ROUND", "RELU", "RELU6", "RELU_N1_TO_1"]


def case_unary():
    r = rng(10)
    h = HandModel()
    s = [3, 337]
    x = h.input("x", s, np.float32)
    xp = h.input("xp", s, np.float32)
    outs = []
    for name in UNARY:
        src = xp if name in ("LOG", "SQRT", "RSQRT") else x
        y = h.tensor(name.lower(), s, np.float32)
        if name == "LEAKY_RELU":
            o = fb.LeakyReluOptionsT()
            o.alpha = 0.2
            h.op(name, [src], [y], "LeakyReluOptions", o)
        elif name.startswith("GELU"):
            o = fb.GeluOptionsT()
            o.approximate = name == "GELU_APPROX"
            h.op("GELU", [src], [y], "GeluOptions", o)
        else:
            h.op(name, [src], [y])
        outs.append(y)
    h.output(*outs)
    xv = (3 * r.standard_normal(s)).astype(np.float32)
    xv[0, :8] = [0.0, -0.0, 0.5, -0.5, 1.5, -2.5, 6.0, -6.0]
    return h.build(), [xv, (np.abs(4 * r.standard_normal(s)) + 1e-3).astype(np.float32)]


def case_shape_ops():
    """Data movement nodes (f16 in, f16 out) between arithmetic ones, a constant PAD value that is not
    f16-representable, and a partition boundary: SQUEEZE is no XNNPACK node, so the FULLY_CONNECTED after it starts a
    second delegate partition whose input arrives through a convert."""
    r = rng(11)
    h = HandModel()
    x = h.input("x", [1, 6, 8, 16], np.float32)
    y = h.input("y", [1, 6, 8, 16], np.float32)
    a = h.tensor("a", [1, 6, 8, 16], np.float32)
    h.op("ADD", [x, y], [a], "AddOptions", fb.AddOptionsT())
    perm = h.const("perm", np.array([0, 2, 1, 3], np.int32))
    t = h.tensor("t", [1, 8, 6, 16], np.float32)
    h.op("TRANSPOSE", [a, perm], [t], "TransposeOptions", fb.TransposeOptionsT())
    cat = h.tensor("cat", [1, 8, 6, 32], np.float32)
    o = fb.ConcatenationOptionsT()
    o.axis = 3
    t2 = h.tensor("t2", [1, 8, 6, 16], np.float32)
    h.op("TRANSPOSE", [x, perm], [t2], "TransposeOptions", fb.TransposeOptionsT())
    h.op("CONCATENATION", [t, t2], [cat], "ConcatenationOptions", o)
    pads = h.const("pads", np.array([[0, 0], [1, 1], [2, 0], [0, 0]], np.int32))
    pv = h.tensor("pad", [1, 10, 8, 32], np.float32)
    h.op("PAD", [cat, pads], [pv], "PadOptions", fb.PadOptionsT())
    begin, size = h.const("begin", np.array([0, 1, 1, 4], np.int32)), h.const("size", np.array([1, 8, 6, 24], np.int32))
    sl = h.tensor("slice", [1, 8, 6, 24], np.float32)
    h.op("SLICE", [pv, begin, size], [sl], "SliceOptions", fb.SliceOptionsT())
    shape = h.const("shape", np.array([1, 48, 24], np.int32))
    rs = h.tensor("reshape", [1, 48, 24], np.float32)
    h.op("RESHAPE", [sl, shape], [rs], "ReshapeOptions", fb.ReshapeOptionsT())
    k = h.const("k", np.array([1.0 / 3.0], np.float32))
    m = h.tensor("mul", [1, 48, 24], np.float32)
    h.op("MUL", [rs, k], [m], "MulOptions", fb.MulOptionsT())
    sq = h.tensor("squeeze", [48, 24], np.float32)
    o = fb.SqueezeOptionsT()
    o.squeezeDims = [0]
    h.op("SQUEEZE", [m], [sq], "SqueezeOptions", o)
    w = h.const("w", (r.standard_normal((10, 24)) / np.sqrt(24)).astype(np.float32))
    fc = h.tensor("fc", [48, 10], np.float32)
    h.op("FULLY_CONNECTED", [sq, w, -1], [fc], "FullyConnectedOptions", fc_opts())
    d2s = h.tensor("d2s", [1, 12, 16, 4], np.float32)
    o = fb.DepthToSpaceOptionsT()
    o.blockSize = 2
    h.op("DEPTH_TO_SPACE", [a, ], [d2s], "DepthToSpaceOptions", o)
    h.output(m, fc, d2s)
    return h.build(), [r.standard_normal((1, 6, 8, 16)).astype(np.float32), r.standard_normal((1, 6, 8, 16)).astype(np.float32)]


def case_inverted_residual_cnn():
    """A small inverted-residual network: stem conv, inverted residual blocks (1x1 expand + RELU6, 3x3 depthwise +
    RELU6, 1x1 project, residual ADD), 1x1 head conv, global AVERAGE_POOL_2D, 1x1 classifier conv, RESHAPE, SOFTMAX."""
    r = rng(12)
    h = HandModel()
    s = [1, 48, 48, 3]
    x = h.input("x", s, np.float32)
    y, s1 = conv(h, x, s, 16, 3, r, stride=2, act=A.RELU6, name="stem")
    y, s1 = dwconv(h, y, s1, 3, r, act=A.RELU6, name="b0_dw")
    y, s1 = conv(h, y, s1, 8, 1, r, name="b0_project")
    for i, (cout, stride, expand) in enumerate([(12, 2, 6), (12, 1, 6), (20, 2, 6), (20, 1, 6), (32, 2, 4)]):
        inp, sin = y, s1
        e, se = conv(h, y, s1, sin[3] * expand, 1, r, act=A.RELU6, name=f"b{i + 1}_expand")
        d, sd = dwconv(h, e, se, 3, r, stride=stride, act=A.RELU6, name=f"b{i + 1}_dw")
        y, s1 = conv(h, d, sd, cout, 1, r, name=f"b{i + 1}_project")
        if stride == 1 and sin[3] == cout:
            a = h.tensor(f"b{i + 1}_add", s1, np.float32)
            h.op("ADD", [inp, y], [a], "AddOptions", fb.AddOptionsT())
            y = a
    y, s1 = conv(h, y, s1, 96, 1, r, act=A.RELU6, name="head")
    p = h.tensor("pool", [1, 1, 1, 96], np.float32)
    h.op("AVERAGE_POOL_2D", [y], [p], "Pool2DOptions", pool_opts(s1[1], 1, P.VALID, kw=s1[2]))
    c, _ = conv(h, p, [1, 1, 1, 96], 10, 1, r, name="classifier")
    shape = h.const("shape", np.array([1, 10], np.int32))
    rs = h.tensor("logits", [1, 10], np.float32)
    h.op("RESHAPE", [c, shape], [rs], "ReshapeOptions", fb.ReshapeOptionsT())
    sm = h.tensor("probs", [1, 10], np.float32)
    o = fb.SoftmaxOptionsT()
    o.beta = 1.0
    h.op("SOFTMAX", [rs], [sm], "SoftmaxOptions", o)
    h.output(rs, sm)
    return h.build(), [r.random(s, dtype=np.float32)]


CASES = {
    "conv": case_conv, "depthwise": case_depthwise, "fully_connected": case_fully_connected,
    "batch_matmul": case_batch_matmul, "binary": case_binary, "pooling": case_pooling, "softmax": case_softmax,
    "reduce": case_reduce, "resize_bilinear": case_resize, "unary": case_unary, "shape_ops": case_shape_ops,
    "inverted_residual_cnn": case_inverted_residual_cnn,
}
# Models the wheel's CompiledModel cannot run with FORCE_FP16 (the npz holds fp16_refused = 1 instead of fp16 arrays).
REFUSED = {"batch_matmul_const_rhs": case_batch_matmul_const_rhs}


def run_interpreter(path, inputs):
    it = litert.Interpreter(model_path=path, experimental_op_resolver_type=litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    for d, x in zip(it.get_input_details(), inputs):
        it.set_tensor(d["index"], x)
    it.invoke()
    return [it.get_tensor(d["index"]) for d in it.get_output_details()]


def run_compiled(path, inputs, flags, like):
    cm = CompiledModel.from_file(path, options=Options(HardwareAccelerator.CPU, cpu_options=CpuOptions(xnnpack_flags=flags)))
    ins, outs = cm.create_input_buffers(0), cm.create_output_buffers(0)
    for b, x in zip(ins, inputs):
        b.write(x)
    cm.run_by_index(0, ins, outs)
    return [b.read(y.size, y.dtype).reshape(y.shape) for b, y in zip(outs, like)]


def load(npz):
    with np.load(npz) as z:
        arrays = {k: z[k] for k in z.files}
    count = lambda p: sum(1 for k in arrays if k.startswith(p) and k[len(p):].isdigit())  # noqa: E731
    return arrays, [arrays[f"input_{i}"] for i in range(count("input_"))], [arrays[f"output_{i}"] for i in range(count("output_"))]


def host_has_amx_fp16():
    """CPUID.(EAX=7, ECX=1):EAX[21] (Linux may not list amx_fp16 in /proc/cpuinfo): read through a tiny cpuid probe."""
    import ctypes
    import mmap
    # mov eax, 7; mov ecx, 1; cpuid; mov eax, eax; ret  (returns EAX of leaf 7, subleaf 1; rbx is saved)
    code = bytes([0x53, 0xB8, 7, 0, 0, 0, 0xB9, 1, 0, 0, 0, 0x0F, 0xA2, 0x5B, 0xC3])
    buf = mmap.mmap(-1, len(code), prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
    buf.write(code)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    eax = ctypes.CFUNCTYPE(ctypes.c_uint32)(addr)()
    return bool(eax >> 21 & 1)


def record_tier(tier, out_dir):
    """--tier (under xnn_arch_mask.gdb): adds output_xnnpack_fp16_<tier>_<i> to every case."""
    for name in list(CASES) + list(REFUSED):
        npz = os.path.join(out_dir, f"{name}.npz")
        arrays, inputs, like = load(npz)
        if name in REFUSED:
            try:
                run_compiled(npz[:-4] + ".tflite", inputs, FP16_FLAGS, like)
                sys.exit(f"{name} ({tier}): expected the FORCE_FP16 run to fail")
            except RuntimeError:
                print(f"{name} ({tier}): refused", flush=True)
            continue
        got = run_compiled(npz[:-4] + ".tflite", inputs, FP16_FLAGS, like)
        for i, y in enumerate(got):
            arrays[f"output_xnnpack_fp16_{tier}_{i}"] = y
        np.savez_compressed(npz, **arrays)
        ref = next((t for t in TIERS if f"output_xnnpack_fp16_{t}_0" in arrays and t != tier), None)
        same = [np.array_equal(a.view(np.uint32), arrays[f"output_xnnpack_fp16_{ref}_{i}"].view(np.uint32)) for i, a in enumerate(got)] if ref else []
        print(f"{name} ({tier}): == {ref} {same}", flush=True)


def main():
    if sys.argv[1] == "--tier":
        record_tier(sys.argv[2], os.path.join(sys.argv[3], "xnn_fp16"))
        return
    with open("/proc/cpuinfo") as f:
        if "avx512_fp16" not in f.read():
            sys.exit("the recording needs an AVX512-FP16 CPU (XNNPACK's native f16 kernels; the lower tiers are masks of it)")
    out_dir = os.path.join(sys.argv[1], "xnn_fp16")
    os.makedirs(out_dir, exist_ok=True)
    for name, make in list(CASES.items()) + list(REFUSED.items()):
        data, inputs = make()
        path = os.path.join(out_dir, f"{name}.tflite")
        with open(path, "wb") as f:
            f.write(data)
        builtin = run_interpreter(path, inputs)
        default = run_compiled(path, inputs, DEFAULT_FLAGS, builtin)
        arrays = {f"input_{i}": x for i, x in enumerate(inputs)}
        if name in REFUSED:
            try:
                run_compiled(path, inputs, FP16_FLAGS, builtin)
                sys.exit(f"{name}: expected the FORCE_FP16 run to fail")
            except RuntimeError:
                pass
            for i in range(len(builtin)):
                arrays[f"output_{i}"], arrays[f"output_xnnpack_{i}"] = builtin[i], default[i]
            arrays["fp16_refused"] = np.array(1, np.int32)
            np.savez_compressed(os.path.join(out_dir, f"{name}.npz"), **arrays)
            print(f"{name}: FORCE_FP16 refused", flush=True)
            continue
        fp16 = run_compiled(path, inputs, FP16_FLAGS, builtin)
        for i in range(len(builtin)):
            arrays[f"output_{i}"], arrays[f"output_xnnpack_{i}"] = builtin[i], default[i]
        np.savez_compressed(os.path.join(out_dir, f"{name}.npz"), **arrays)
    script = os.path.abspath(__file__)
    mask_gdb = os.path.join(os.path.dirname(script), "xnn_arch_mask.gdb")
    for tier, mask in TIERS.items():
        if tier == "amx" and not host_has_amx_fp16():
            continue
        env = dict(os.environ, XNN_ARCH_MASK=str(mask & 0xFFFFFFFFFFFFFFFF if mask is not None else 0xFFFFFFFFFFFFFFFF))
        subprocess.run(["gdb", "-q", "-batch", "-x", mask_gdb, "-ex", "run", "--args", sys.executable, "-I", script, "--tier", tier,
                        sys.argv[1]], check=True, env=env)


if __name__ == "__main__":
    main()
