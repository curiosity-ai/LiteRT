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


def case_cast():
    """Float CASTs between f16 arithmetic (the f32 -> f16 and f16 -> f32 converts XNNPACK elides: the f32 tensors are f16
    values), a FLOAT16 graph output, and int32 <-> f32 casts (not delegated: TFLite truncates, XNNPACK rounds)."""
    r = rng(14)
    h = HandModel()
    s = [3, 40]
    x, y, ii = h.input("x", s, np.float32), h.input("y", s, np.float32), h.input("i", s, np.int32)
    a = h.tensor("a", s, np.float32)
    h.op("ADD", [x, y], [a], "AddOptions", fb.AddOptionsT())
    c16 = h.tensor("c16", s, np.float16)
    h.op("CAST", [a], [c16])
    c32 = h.tensor("c32", s, np.float32)
    h.op("CAST", [c16], [c32])
    m = h.tensor("m", s, np.float32)
    h.op("MUL", [c32, y], [m], "MulOptions", fb.MulOptionsT())
    fi = h.tensor("fi", s, np.float32)
    h.op("CAST", [ii], [fi])
    m2 = h.tensor("m2", s, np.float32)
    h.op("MUL", [fi, a], [m2], "MulOptions", fb.MulOptionsT())
    ti = h.tensor("ti", s, np.int32)
    h.op("CAST", [m2], [ti])
    xh = h.tensor("xh", s, np.float16)
    h.op("CAST", [x], [xh])
    h.output(m, m2, ti, c16, xh)
    return h.build(), [(3 * r.standard_normal(s)).astype(np.float32), r.standard_normal(s).astype(np.float32),
                       r.integers(-5, 5, s).astype(np.int32)]


def case_quantize():
    """QUANTIZE of f16 values (int8 and uint8: XNNPACK's f16 -> qs8 kernel or the reference), an int8 ADD, DEQUANTIZE
    to f16 (int8: the AVX2 qs8 -> f16 kernel with the f16 scale; uint8: the reference), a DEQUANTIZE of an int8
    constant (unpacked statically), and a QUANTIZE of an external input."""
    r = rng(15)
    h = HandModel()
    s = [2, 61]
    x, y = h.input("x", s, np.float32), h.input("y", s, np.float32)
    a = h.tensor("a", s, np.float32)
    h.op("ADD", [x, y], [a], "AddOptions", fb.AddOptionsT())
    q = h._tensor("q", s, np.int8, quant=(0.0173, 3))
    h.op("QUANTIZE", [a], [q])
    q2 = h._tensor("q2", s, np.int8, quant=(0.0213, -2))
    h.op("ADD", [q, q], [q2], "AddOptions", fb.AddOptionsT())
    d = h.tensor("d", s, np.float32)
    h.op("DEQUANTIZE", [q2], [d])
    m = h.tensor("m", s, np.float32)
    h.op("MUL", [d, y], [m], "MulOptions", fb.MulOptionsT())
    qu = h._tensor("qu", s, np.uint8, quant=(0.0191, 128))
    h.op("QUANTIZE", [m], [qu])
    du = h.tensor("du", s, np.float32)
    h.op("DEQUANTIZE", [qu], [du])
    cq = h.const("cq", r.integers(-127, 127, s).astype(np.int8), quant=(0.0071, 0))
    cd = h.tensor("cd", s, np.float32)
    h.op("DEQUANTIZE", [cq], [cd])
    m3 = h.tensor("m3", s, np.float32)
    h.op("ADD", [du, cd], [m3], "AddOptions", fb.AddOptionsT())
    qx = h._tensor("qx", s, np.int8, quant=(0.0109, -7))
    h.op("QUANTIZE", [x], [qx])
    h.output(m3, q, d, qx)
    return h.build(), [(1.5 * r.standard_normal(s)).astype(np.float32), r.standard_normal(s).astype(np.float32)]


def case_dynamic_fc():
    """FULLY_CONNECTED with runtime weights and bias under DYNAMIC_FULLY_CONNECTED (XNNPACK's dynamic f16 fully connected:
    weights packed every run): graph-input weights, weights from an f16 node with a constant bias, one row."""
    r = rng(16)
    h = HandModel()
    x, w, b = h.input("x", [5, 24], np.float32), h.input("w", [17, 24], np.float32), h.input("b", [17], np.float32)
    y = h.tensor("y", [5, 17], np.float32)
    h.op("FULLY_CONNECTED", [x, w, b], [y], "FullyConnectedOptions", fc_opts())
    w2 = h.tensor("w2", [17, 24], np.float32)
    h.op("MUL", [w, w], [w2], "MulOptions", fb.MulOptionsT())
    y2 = h.tensor("y2", [5, 17], np.float32)
    h.op("FULLY_CONNECTED", [x, w2, h.const("cb", r.standard_normal(17).astype(np.float32))], [y2], "FullyConnectedOptions", fc_opts(A.RELU))
    x1 = h.input("x1", [1, 24], np.float32)
    y3 = h.tensor("y3", [1, 17], np.float32)
    h.op("FULLY_CONNECTED", [x1, w, -1], [y3], "FullyConnectedOptions", fc_opts())
    h.output(y, y2, y3)
    return h.build(), [r.standard_normal((5, 24)).astype(np.float32), r.standard_normal((17, 24)).astype(np.float32),
                       r.standard_normal(17).astype(np.float32), r.standard_normal((1, 24)).astype(np.float32)]


def case_transpose_conv():
    """TRANSPOSE_CONV: sub-convolutions (stride 2, kernel 3 / 2 / 4), stride 1, a stride above the kernel (no
    sub-convolutions), with and without bias, fused activations, two images."""
    r = rng(17)
    h = HandModel()
    outs = []
    s = [1, 5, 6, 8]
    x = h.input("x", s, np.float32)
    for i, (k, st, pad, oh, ow, bias, act) in enumerate([(3, 2, P.SAME, 10, 12, True, A.NONE), (2, 2, P.VALID, 10, 12, True, A.RELU),
                                                          (3, 1, P.SAME, 5, 6, False, A.NONE), (2, 3, P.VALID, 15, 18, True, A.NONE),
                                                          (4, 2, P.SAME, 10, 12, True, A.RELU6)]):
        w = h.const(f"w{i}", (r.standard_normal((7, k, k, 8)) / 3).astype(np.float32))
        shp = h.const(f"s{i}", np.array([1, oh, ow, 7], np.int32))
        y = h.tensor(f"y{i}", [1, oh, ow, 7], np.float32)
        o = fb.TransposeConvOptionsT()
        o.padding, o.strideH, o.strideW, o.fusedActivationFunction = pad, st, st, act
        ins = [shp, w, x] + ([h.const(f"b{i}", r.standard_normal(7).astype(np.float32))] if bias else [])
        h.op("TRANSPOSE_CONV", ins, [y], "TransposeConvOptions", o)
        outs.append(y)
    s2 = [2, 4, 3, 5]
    x2 = h.input("x2", s2, np.float32)
    w = h.const("w5", (r.standard_normal((70, 3, 3, 5)) / 3).astype(np.float32))
    y = h.tensor("y5", [2, 8, 6, 70], np.float32)
    o = fb.TransposeConvOptionsT()
    o.padding, o.strideH, o.strideW = P.SAME, 2, 2
    h.op("TRANSPOSE_CONV", [h.const("s5", np.array([2, 8, 6, 70], np.int32)), w, x2, h.const("b5", r.standard_normal(70).astype(np.float32))],
         [y], "TransposeConvOptions", o)
    outs.append(y)
    h.output(*outs)
    return h.build(), [r.standard_normal(s).astype(np.float32), r.standard_normal(s2).astype(np.float32)]


def case_fallback_consumers():
    """Nodes reading an fp32 fallback's output (RESIZE_BILINEAR has no f16 kernel on x86) in the same partition:
    FULLY_CONNECTED and BATCH_MATMUL (kNeedsXF16Inputs: the input converted back to f16, the node stays f16), a
    TRANSPOSE_CONV (kTransparent: fp32), QUANTIZE (the f32 -> qs8 convert) and CAST (the f32 -> f16 convert)."""
    r = rng(18)
    h = HandModel()
    x = h.input("x", [1, 3, 4, 8], np.float32)
    rs = h.tensor("rs", [1, 6, 8, 8], np.float32)
    o = fb.ResizeBilinearOptionsT()
    o.halfPixelCenters = True
    h.op("RESIZE_BILINEAR", [x, h.const("size", np.array([6, 8], np.int32))], [rs], "ResizeBilinearOptions", o)
    fc = h.tensor("fc", [48, 12], np.float32)
    h.op("FULLY_CONNECTED", [rs, h.const("w", (r.standard_normal((12, 8)) / 3).astype(np.float32)), h.const("b", r.standard_normal(12).astype(np.float32))],
         [fc], "FullyConnectedOptions", fc_opts())
    rhs = h.input("rhs", [1, 6, 8, 5], np.float32)
    bm = h.tensor("bm", [1, 6, 8, 5], np.float32)
    h.op("BATCH_MATMUL", [rs, rhs], [bm], "BatchMatMulOptions", fb.BatchMatMulOptionsT())
    tc = h.tensor("tc", [1, 12, 16, 3], np.float32)
    o = fb.TransposeConvOptionsT()
    o.padding, o.strideH, o.strideW = P.SAME, 2, 2
    h.op("TRANSPOSE_CONV", [h.const("ts", np.array([1, 12, 16, 3], np.int32)), h.const("tw", (r.standard_normal((3, 3, 3, 8)) / 3).astype(np.float32)), rs],
         [tc], "TransposeConvOptions", o)
    q = h._tensor("q", [1, 6, 8, 8], np.int8, quant=(0.013, 1))
    h.op("QUANTIZE", [rs], [q])
    c16 = h.tensor("c16", [1, 6, 8, 8], np.float16)
    h.op("CAST", [rs], [c16])
    h.output(fc, bm, tc, q, c16)
    return h.build(), [r.standard_normal((1, 3, 4, 8)).astype(np.float32), r.standard_normal((1, 6, 8, 5)).astype(np.float32)]


CASES = {
    "conv": case_conv, "depthwise": case_depthwise, "fully_connected": case_fully_connected,
    "batch_matmul": case_batch_matmul, "binary": case_binary, "pooling": case_pooling, "softmax": case_softmax,
    "reduce": case_reduce, "resize_bilinear": case_resize, "unary": case_unary, "shape_ops": case_shape_ops,
    "inverted_residual_cnn": case_inverted_residual_cnn, "cast": case_cast, "quantize": case_quantize, "dynamic_fc": case_dynamic_fc,
    "transpose_conv": case_transpose_conv, "fallback_consumers": case_fallback_consumers,
}
# Cases recorded with further XNNPACK flags (the npz holds xnn_flags = the flags of the FORCE_FP16 run).
EXTRA_FLAGS = {"dynamic_fc": 0x8}
# Models of other golden sets run here as they are (MediaPipe's deconvolution, the odml composites the delegate lowers
# and one it rejects, which runs its decomposition): <name>: <path under the golden directory, without extension>.
COPIES = {
    "mp_deconv_same": "mp_deconv_same", "mp_deconv_same_k3": "mp_deconv_same_k3", "mp_deconv_valid": "mp_deconv_valid",
    "rms_norm_weight_1x64": "xnn_f32_odml_rms_norm_2x8x64_weight_1x64", "rms_norm_no_weight": "xnn_f32_odml_rms_norm_4x32_no_weight",
    "rms_norm_3x1003": "xnn_f32_odml_rms_norm_3x1003", "rms_norm_weight_4d": "odml_composites/rms_norm_FP32WithWeight4D",
    "rms_norm_rejected": "odml_composites/rms_norm_HigherRankWeightNotDelegated",
    "swiglu_silu": "xnn_f32_odml_swiglu_silu_2x3x48", "swiglu_gelu": "xnn_f32_odml_swiglu_gelu_1x4x32",
    "swiglu_gelu_tanh": "xnn_f32_odml_swiglu_gelu_tanh_5x96", "swiglu_silu_two": "xnn_f32_odml_swiglu_silu_two_4x101",
    "swiglu_gelu_pytorch_tanh_two": "xnn_f32_odml_swiglu_gelu_pytorch_tanh_two_3x77",
}
# Copies the wheel's CompiledModel cannot run with FORCE_FP16 (the delegate fails on them).
COPIES_REFUSED = {"sdpa_composite_refused": "xnn_f32_odml_sdpa_mha_1x1x8x16_s32", "sdpa_custom_refused": "odml_composites/sdpa_CustomOpMHA",
                  "mp_argmax_refused": "mp_argmax_same"}


def with_metadata(data, name, value):
    """The model with a metadata entry (a buffer holding value)."""
    import flatbuffers
    m = fb.ModelT.InitFromObj(fb.Model.GetRootAs(data, 0))
    buf = fb.BufferT()
    buf.data = list(value)
    m.buffers.append(buf)
    md = fb.MetadataT()
    md.name, md.buffer = name, len(m.buffers) - 1
    m.metadata = (m.metadata or []) + [md]
    b = flatbuffers.Builder(1024)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def case_reduced_precision():
    """inverted_residual_cnn with "reduced_precision_support" = "fp16accfp16" metadata: without FORCE_FP16 the delegate
    runs the f16 subgraph on CPUs with native f16 arithmetic (Arm64 FEAT_FP16), so its output_xnnpack_fp16_arm64_<i>
    come from the default flags; x86 ignores the metadata (output_xnnpack_<i>)."""
    data, inputs = case_inverted_residual_cnn()
    return with_metadata(data, "reduced_precision_support", b"fp16accfp16"), inputs


def case_hybrid_fc():
    """Refused by the port (not upstream): a dynamically quantized FULLY_CONNECTED (XNNPACK converts the f16 input to qd8)."""
    r = rng(19)
    h = HandModel()
    x = h.input("x", [4, 32], np.float32)
    w = h.const("wq", r.integers(-127, 127, (12, 32)).astype(np.int8), quant=(0.01, 0))
    y = h.tensor("y", [4, 12], np.float32)
    h.op("FULLY_CONNECTED", [x, w, h.const("bq", r.standard_normal(12).astype(np.float32))], [y], "FullyConnectedOptions", fc_opts())
    z = h.tensor("z", [4, 12], np.float32)
    h.op("MUL", [y, y], [z], "MulOptions", fb.MulOptionsT())
    h.output(z)
    return h.build(), [r.standard_normal((4, 32)).astype(np.float32)]


# Recorded with the default flags only (the model's metadata selects f16 on Arm64): output_xnnpack_fp16_arm64_<i>.
METADATA_CASES = {"reduced_precision": case_reduced_precision}
# Models the port refuses with FORCE_FP16 (the npz holds fp16_port_refused = 1 and no fp16 arrays).
PORT_REFUSED = {"hybrid_fc_port_refused": case_hybrid_fc}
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


def all_refused():
    return list(REFUSED) + list(COPIES_REFUSED)


def record_tier(tier, out_dir, only=()):
    """--tier (under xnn_arch_mask.gdb) / --arm64: adds output_xnnpack_fp16_<tier>_<i> to every case."""
    for name in list(CASES) + list(COPIES) + all_refused():
        if only and name not in only:
            continue
        npz = os.path.join(out_dir, f"{name}.npz")
        arrays, inputs, like = load(npz)
        flags = FP16_FLAGS | int(arrays.get("xnn_flags_extra", 0))
        if name in all_refused():
            try:
                run_compiled(npz[:-4] + ".tflite", inputs, flags, like)
                sys.exit(f"{name} ({tier}): expected the FORCE_FP16 run to fail")
            except RuntimeError:
                print(f"{name} ({tier}): refused", flush=True)
            continue
        got = run_compiled(npz[:-4] + ".tflite", inputs, flags, like)
        for i, y in enumerate(got):
            arrays[f"output_xnnpack_fp16_{tier}_{i}"] = y
        np.savez_compressed(npz, **arrays)
        ref = next((t for t in TIERS if f"output_xnnpack_fp16_{t}_0" in arrays and t != tier), None)
        same = [np.array_equal(a.view(np.uint8), arrays[f"output_xnnpack_fp16_{ref}_{i}"].view(np.uint8)) for i, a in enumerate(got)] if ref else []
        print(f"{name} ({tier}): == {ref} {same}", flush=True)


def copy_case(golden_dir, src):
    """A model of another golden set and its inputs."""
    with open(os.path.join(golden_dir, src + ".tflite"), "rb") as f:
        data = f.read()
    with np.load(os.path.join(golden_dir, src + ".npz")) as z:
        inputs = [z[f"input_{i}"] for i in range(sum(1 for k in z.files if k.startswith("input_") and k[6:].isdigit()))]
    return data, inputs


def main():
    if sys.argv[1] == "--tier":
        record_tier(sys.argv[2], os.path.join(sys.argv[3], "xnn_fp16"))
        return
    if sys.argv[1] == "--metadata":
        # x86: the metadata cases' inputs, builtin and default-flag outputs.
        out_dir = os.path.join(sys.argv[2], "xnn_fp16")
        for name, make in METADATA_CASES.items():
            data, inputs = make()
            path = os.path.join(out_dir, f"{name}.tflite")
            with open(path, "wb") as f:
                f.write(data)
            builtin = run_interpreter(path, inputs)
            default = run_compiled(path, inputs, DEFAULT_FLAGS, builtin)
            arrays = {f"input_{i}": x for i, x in enumerate(inputs)}
            for i in range(len(builtin)):
                arrays[f"output_{i}"], arrays[f"output_xnnpack_{i}"] = builtin[i], default[i]
            arrays["fp16_metadata"] = np.array(1, np.int32)
            np.savez_compressed(os.path.join(out_dir, f"{name}.npz"), **arrays)
        return
    if sys.argv[1] == "--arm64-metadata":
        out_dir = os.path.join(sys.argv[2], "xnn_fp16")
        for name in METADATA_CASES:
            npz = os.path.join(out_dir, f"{name}.npz")
            arrays, inputs, like = load(npz)
            got = run_compiled(npz[:-4] + ".tflite", inputs, DEFAULT_FLAGS, like)
            forced = run_compiled(npz[:-4] + ".tflite", inputs, FP16_FLAGS, like)
            for i, y in enumerate(got):
                arrays[f"output_xnnpack_fp16_arm64_{i}"] = y
            np.savez_compressed(npz, **arrays)
            print(name, "default == FORCE_FP16:", [np.array_equal(a, b) for a, b in zip(got, forced)],
                  "== fp32:", [np.array_equal(a, b) for a, b in zip(got, like)], flush=True)
        return
    if sys.argv[1] == "--arm64":
        # The aarch64 wheel (under qemu-aarch64 with QEMU_CPU=neoverse-n1: FEAT_FP16, so XNNPACK's neonfp16arith
        # kernels): output_xnnpack_fp16_arm64_<i> for every case already recorded on x86.
        record_tier("arm64", os.path.join(sys.argv[2], "xnn_fp16"), only=sys.argv[3:])
        return
    with open("/proc/cpuinfo") as f:
        if "avx512_fp16" not in f.read():
            sys.exit("the recording needs an AVX512-FP16 CPU (XNNPACK's native f16 kernels; the lower tiers are masks of it)")
    out_dir = os.path.join(sys.argv[1], "xnn_fp16")
    os.makedirs(out_dir, exist_ok=True)
    makers = [(n, m) for n, m in list(CASES.items()) + list(REFUSED.items()) + list(PORT_REFUSED.items())]
    makers += [(n, (lambda src=src: copy_case(sys.argv[1], src))) for n, src in list(COPIES.items()) + list(COPIES_REFUSED.items())]
    for name, make in makers:
        data, inputs = make()
        path = os.path.join(out_dir, f"{name}.tflite")
        with open(path, "wb") as f:
            f.write(data)
        extra = EXTRA_FLAGS.get(name, 0)
        try:
            builtin = run_interpreter(path, inputs)
        except RuntimeError:
            builtin = None  # MediaPipe's custom ops: no builtin kernel (XNNPACK runs them)
        if builtin is None:
            # The source golden's outputs (recorded through XNNPACK, the only upstream kernel for these ops).
            with np.load(os.path.join(sys.argv[1], COPIES.get(name, COPIES_REFUSED.get(name, name)) + ".npz")) as z:
                key = "output_" if "output_0" in z.files else "output_xnnpack_"
                builtin = [z[f"{key}{i}"] for i in range(sum(1 for k in z.files if k.startswith(key) and k[len(key):].isdigit()))]
        default = run_compiled(path, inputs, DEFAULT_FLAGS | extra, builtin)
        arrays = {f"input_{i}": x for i, x in enumerate(inputs)}
        for i in range(len(builtin)):
            arrays[f"output_{i}"], arrays[f"output_xnnpack_{i}"] = builtin[i], default[i]
        if extra:
            arrays["xnn_flags_extra"] = np.array(extra, np.int32)
        if name in PORT_REFUSED:
            arrays["fp16_port_refused"] = np.array(1, np.int32)
        elif name in REFUSED or name in COPIES_REFUSED:
            try:
                run_compiled(path, inputs, FP16_FLAGS | extra, builtin)
                sys.exit(f"{name}: expected the FORCE_FP16 run to fail")
            except RuntimeError:
                pass
            arrays["fp16_refused"] = np.array(1, np.int32)
            print(f"{name}: FORCE_FP16 refused", flush=True)
        else:
            run_compiled(path, inputs, FP16_FLAGS | extra, builtin)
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
