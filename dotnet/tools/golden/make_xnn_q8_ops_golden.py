#!/usr/bin/env python3
"""Quantized goldens with XNNPACK outputs for the uint8 convolution / fully connected / elementwise ops and the int8 /
uint8 lookup-table activations, which the port's default mode computes with XNNPACK's arithmetic:

- uint8 CONV_2D / DEPTHWISE_CONV_2D / FULLY_CONNECTED: qu8 "minmax-fp32" GEMM / IGEMM / DWCONV (exact int32 sums,
  (float)acc * (s_in * s_w / s_out), round half to even, output range from xnn_qu8_quantize);
- uint8 ADD / SUB (qu8-vadd: the qs8 integer scheme) and MUL (qu8-vmul fp32);
- int8 / uint8 LOGISTIC, TANH and int8 ELU: 256-entry tables from XNNPACK's reference unary kernels (dequantize,
  the float function, x * (1 / s_out) + zp, nearbyint);
- int8 -> int8 / uint8 -> uint8 QUANTIZE (requantization): the qs8 / qu8 vcvt micro-kernels (cases marked _nodel are
  not delegated and record the builtin kernels);
- int8 BATCH_MATMUL with a zero rhs zero point: batch_matrix_multiply_nc_qs8 (exact int32 sums, (float)acc *
  (s_a * s_b / s_out), round half to even); _nodel: a non-zero rhs zero point (builtin optimized kernel);
- not delegated: int8 DEPTHWISE_CONV_2D / CONV_2D with int4 filters (builtin optimized kernels).

Usage: make_xnn_q8_ops_golden.py <golden_dir> [name_filter]   (venv with ai-edge-litert, numpy)

Writes xnn_q8_<cfg>.tflite / .npz with input_<i>, output_0 (reference kernels, OpResolverType.BUILTIN_REF: the exact-mode
target, as in make_golden.py), output_opt_0 (optimized builtin kernels) and output_xnnpack_0 (OpResolverType.AUTO,
upstream's default CPU path). Each case is checked to be delegated.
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
A = fb.ActivationFunctionType


def u8(m, name, shape, scale, zp):
    return m.const(name, rng.integers(0, 256, size=shape).astype(np.uint8), quant=(scale, zp))


def conv_case(shape, oc, k, stride, pad, act, sin, zin, sw, zw, sout, zout, dw=False, mult=1):
    def build():
        m = HandModel()
        x = m.input("x", list(shape), np.uint8, quant=(sin, zin))
        ic = shape[3]
        if pad == "SAME":
            oh, ow = -(-shape[1] // stride), -(-shape[2] // stride)
        else:
            oh, ow = (shape[1] - k) // stride + 1, (shape[2] - k) // stride + 1
        if dw:
            oc_ = ic * mult
            w = u8(m, "w", [1, k, k, oc_], sw, zw)
        else:
            oc_ = oc
            w = u8(m, "w", [oc_, k, k, ic], sw, zw)
        b = m.const("b", rng.integers(-3000, 3000, size=oc_).astype(np.int32), quant=(sin * sw, 0))
        o = m.tensor("o", [shape[0], oh, ow, oc_], np.uint8, quant=(sout, zout))
        if dw:
            opt = fb.DepthwiseConv2DOptionsT()
            opt.depthMultiplier = mult
            kind, otype = "DEPTHWISE_CONV_2D", "DepthwiseConv2DOptions"
        else:
            opt = fb.Conv2DOptionsT()
            kind, otype = "CONV_2D", "Conv2DOptions"
        opt.padding = getattr(fb.Padding, pad)
        opt.strideH = opt.strideW = stride
        opt.dilationHFactor = opt.dilationWFactor = 1
        opt.fusedActivationFunction = getattr(A, act)
        m.op(kind, [x, w, b], [o], otype, opt)
        m.output(o)
        return m.build(), [(shape, np.uint8)]
    return build


def fc_case(batch, k, units, act, sin, zin, sw, zw, sout, zout):
    def build():
        m = HandModel()
        x = m.input("x", [batch, k], np.uint8, quant=(sin, zin))
        w = u8(m, "w", [units, k], sw, zw)
        b = m.const("b", rng.integers(-5000, 5000, size=units).astype(np.int32), quant=(sin * sw, 0))
        o = m.tensor("o", [batch, units], np.uint8, quant=(sout, zout))
        opt = fb.FullyConnectedOptionsT()
        opt.fusedActivationFunction = getattr(A, act)
        m.op("FULLY_CONNECTED", [x, w, b], [o], "FullyConnectedOptions", opt)
        m.output(o)
        return m.build(), [((batch, k), np.uint8)]
    return build


def binary_case(op, s1, s2, dt, act, q1, q2, qo):
    def build():
        m = HandModel()
        x = m.input("x", list(s1), dt, quant=q1)
        y = m.input("y", list(s2), dt, quant=q2)
        oshape = list(np.broadcast_shapes(tuple(s1), tuple(s2)))
        o = m.tensor("o", oshape, dt, quant=qo)
        cls = {"ADD": fb.AddOptionsT, "SUB": fb.SubOptionsT, "MUL": fb.MulOptionsT}[op]
        opt = cls()
        opt.fusedActivationFunction = getattr(A, act)
        m.op(op, [x, y], [o], op.capitalize() + "Options", opt)
        m.output(o)
        return m.build(), [(s1, dt), (s2, dt)]
    return build


def int4_dw_case(shape, k, stride, pad, act, sin, zin, sout, zout, mult=1):
    # int8 DEPTHWISE_CONV_2D with an int4 per-channel filter: the delegate rejects it (mixed input / filter types), so
    # upstream's default path is the builtin optimized kernel (optimized_ops::Quantize's NEON rounding on x86).
    def build():
        m = HandModel()
        x = m.input("x", list(shape), np.int8, quant=(sin, zin))
        oc = shape[3] * mult
        ws = (rng.random(oc) * 0.1 + 0.02).astype(np.float32)
        w = m.packed_const("w", rng.integers(-8, 8, (1, k, k, oc)), "INT4", quant=(ws, [0] * oc, 3))
        b = m.const("b", rng.integers(-500, 500, oc).astype(np.int32), quant=(sin * ws, [0] * oc, 0))
        oh = -(-shape[1] // stride) if pad == "SAME" else (shape[1] - k) // stride + 1
        ow = -(-shape[2] // stride) if pad == "SAME" else (shape[2] - k) // stride + 1
        o = m.tensor("o", [shape[0], oh, ow, oc], np.int8, quant=(sout, zout))
        opt = fb.DepthwiseConv2DOptionsT()
        opt.padding = getattr(fb.Padding, pad)
        opt.strideH = opt.strideW = stride
        opt.depthMultiplier = mult
        opt.dilationHFactor = opt.dilationWFactor = 1
        opt.fusedActivationFunction = getattr(A, act)
        m.op("DEPTHWISE_CONV_2D", [x, w, b], [o], "DepthwiseConv2DOptions", opt)
        m.output(o)
        return m.build(), [(shape, np.int8)]
    return build


def int4_conv_case(shape, oc, k, stride, pad, act, sin, zin, sout, zout, groups=1, ws=None, bias=500):
    # int8 CONV_2D with an int4 per-channel filter: the delegate rejects it, so upstream's default path is the builtin
    # optimized kernel (optimized_integer_ops::ConvPerChannel: cpu_backend_gemm, i.e. ruy's requantization on x86;
    # grouped convolutions run the reference kernel). Power-of-two scales make rounding ties common.
    def build():
        m = HandModel()
        x = m.input("x", list(shape), np.int8, quant=(sin, zin))
        wsc = (rng.random(oc) * 0.1 + 0.02).astype(np.float32) if ws is None else np.full(oc, ws, np.float32)
        w = m.packed_const("w", rng.integers(-8, 8, (oc, k, k, shape[3] // groups)), "INT4", quant=(wsc, [0] * oc, 0))
        b = m.const("b", rng.integers(-bias, bias + 1, oc).astype(np.int32), quant=(sin * wsc, [0] * oc, 0))
        oh = -(-shape[1] // stride) if pad == "SAME" else (shape[1] - k) // stride + 1
        ow = -(-shape[2] // stride) if pad == "SAME" else (shape[2] - k) // stride + 1
        o = m.tensor("o", [shape[0], oh, ow, oc], np.int8, quant=(sout, zout))
        opt = fb.Conv2DOptionsT()
        opt.padding = getattr(fb.Padding, pad)
        opt.strideH = opt.strideW = stride
        opt.dilationHFactor = opt.dilationWFactor = 1
        opt.fusedActivationFunction = getattr(A, act)
        m.op("CONV_2D", [x, w, b], [o], "Conv2DOptions", opt)
        m.output(o)
        return m.build(), [(shape, np.int8)]
    return build


def bmm_case(sa, sb, qa, qb, qo, adj_x=False, adj_y=False, const_b=False):
    # int8 x int8 -> int8 BATCH_MATMUL: delegated when the rhs zero point is 0 (batch_matrix_multiply_nc_qs8: exact
    # int32 sums, (float)acc * (s_a * s_b / s_out), round half to even); otherwise the builtin optimized kernel.
    def build():
        m = HandModel()
        a = m.input("a", list(sa), np.int8, quant=qa)
        ins = [(sa, np.int8)]
        if const_b:
            b = m.const("b", rng.integers(-128, 128, size=sb).astype(np.int8), quant=qb)
        else:
            b = m.input("b", list(sb), np.int8, quant=qb)
            ins.append((sb, np.int8))
        rows = sa[-1] if adj_x else sa[-2]
        cols = sb[-2] if adj_y else sb[-1]
        batch = list(np.broadcast_shapes(tuple(sa[:-2]), tuple(sb[:-2])))
        o = m.tensor("o", batch + [rows, cols], np.int8, quant=qo)
        opt = fb.BatchMatMulOptionsT()
        opt.adjX, opt.adjY = adj_x, adj_y
        m.op("BATCH_MATMUL", [a, b], [o], "BatchMatMulOptions", opt)
        m.output(o)
        return m.build(), ins
    return build


def unary_case(op, shape, dt, qin, qout):
    def build():
        m = HandModel()
        x = m.input("x", list(shape), dt, quant=qin)
        o = m.tensor("o", list(shape), dt, quant=qout)
        m.op(op, [x], [o])
        m.output(o)
        return m.build(), [(shape, dt)]
    return build


def requant_case(shape, din, dout, qin, qout, chain=None):
    def build():
        m = HandModel()
        x = m.input("x", list(shape), din, quant=qin)
        o = m.tensor("o", list(shape), dout, quant=qout)
        m.op("QUANTIZE", [x], [o])
        if chain is not None:  # a second QUANTIZE consuming the first
            o2 = m.tensor("o2", list(shape), dout, quant=chain)
            m.op("QUANTIZE", [o], [o2])
            o = o2
        m.output(o)
        return m.build(), [(shape, din)]
    return build


I8, U8 = np.int8, np.uint8
CASES = {
    # uint8 convolutions (qu8 IGEMM / GEMM, qu8 DWCONV)
    "u8_conv_3x3_relu6": conv_case((1, 9, 9, 6), 8, 3, 1, "SAME", "RELU6", 0.05, 120, 0.02, 130, 0.1, 100),
    "u8_conv_1x1": conv_case((1, 9, 9, 8), 16, 1, 1, "SAME", "NONE", 0.1, 100, 0.015, 117, 0.08, 128),
    "u8_conv_s2_valid_b2_relu": conv_case((2, 10, 11, 5), 7, 3, 2, "VALID", "RELU", 0.03, 90, 0.03, 90, 0.12, 140),
    "u8_conv_5x5_c40": conv_case((1, 8, 8, 40), 24, 5, 1, "SAME", "RELU_N1_TO_1", 0.02, 128, 0.004, 125, 0.01, 128),
    "u8_dw_3x3_c32_relu6": conv_case((1, 10, 10, 32), 0, 3, 1, "SAME", "RELU6", 0.08, 128, 0.05, 125, 0.2, 110, dw=True),
    "u8_dw_3x3_s2_c20": conv_case((1, 9, 9, 20), 0, 3, 2, "SAME", "NONE", 0.1, 3, 0.04, 140, 0.15, 90, dw=True),
    "u8_dw_3x3_dm2_c6": conv_case((1, 7, 7, 6), 0, 3, 1, "VALID", "RELU", 0.1, 120, 0.04, 140, 0.15, 90, dw=True, mult=2),
    "u8_dw_5x5_c48": conv_case((2, 8, 8, 48), 0, 5, 1, "SAME", "NONE", 0.05, 100, 0.03, 128, 0.2, 128, dw=True),
    # uint8 fully connected (qu8 GEMM)
    "u8_fc_b1": fc_case(1, 400, 10, "NONE", 0.2, 110, 0.01, 128, 0.3, 125),
    "u8_fc_b5_relu": fc_case(5, 96, 33, "RELU", 0.05, 128, 0.02, 120, 0.4, 20),
    # uint8 elementwise (qu8-vadd / vaddc, qu8-vmul / vmulc)
    "u8_add": binary_case("ADD", (2, 7, 9), (2, 7, 9), U8, "NONE", (0.05, 120), (0.03, 128), (0.06, 100)),
    "u8_add_relu6_bcast": binary_case("ADD", (1, 5, 5, 24), (1, 1, 1, 24), U8, "RELU6", (0.05, 120), (0.08, 128), (0.04, 10)),
    "u8_add_scalar": binary_case("ADD", (300,), (1,), U8, "RELU", (0.02, 100), (0.03, 50), (0.05, 128)),
    "u8_add_rows": binary_case("ADD", (4, 1, 20), (1, 6, 20), U8, "NONE", (0.02, 100), (0.03, 50), (0.05, 128)),
    "u8_sub": binary_case("SUB", (3, 40), (3, 40), U8, "NONE", (0.05, 120), (0.03, 128), (0.06, 100)),
    "u8_sub_bcast": binary_case("SUB", (1, 1, 40), (3, 2, 40), U8, "RELU", (0.05, 120), (0.03, 128), (0.06, 100)),
    "u8_mul": binary_case("MUL", (2, 3, 50), (2, 3, 50), U8, "NONE", (0.05, 120), (0.03, 128), (0.06, 100)),
    "u8_mul_bcast_relu6": binary_case("MUL", (1, 4, 4, 32), (1, 1, 1, 32), U8, "RELU6", (0.05, 120), (0.01, 0), (0.03, 0)),
    "u8_mul_scalar": binary_case("MUL", (1,), (257,), U8, "NONE", (0.1, 128), (0.02, 128), (0.01, 128)),
    "u8_mul_rows": binary_case("MUL", (3, 1, 33), (1, 5, 33), U8, "NONE", (0.05, 120), (0.03, 128), (0.06, 100)),
    # int8 / uint8 activations (reference unary kernels as 256-entry tables)
    "i8_logistic": unary_case("LOGISTIC", (2, 300), I8, (0.05, -3), (1 / 256, -128)),
    "i8_logistic_wide": unary_case("LOGISTIC", (256,), I8, (0.2, 10), (1 / 256, -128)),
    "u8_logistic": unary_case("LOGISTIC", (3, 100), U8, (0.04, 128), (1 / 256, 0)),
    "i8_tanh": unary_case("TANH", (2, 300), I8, (0.03, 5), (1 / 128, 0)),
    "i8_tanh_wide": unary_case("TANH", (256,), I8, (0.1, -20), (1 / 128, 0)),
    "u8_tanh": unary_case("TANH", (3, 100), U8, (0.02, 120), (1 / 128, 128)),
    "i8_elu": unary_case("ELU", (2, 300), I8, (0.05, 20), (0.04, -30)),
    "i8_elu_wide": unary_case("ELU", (256,), I8, (0.1, 60), (0.07, -100)),
    # scales where XNNPACK's table (expm1f, ties to even) differs from the builtin one (exp - 1, ties away)
    "i8_elu_ties": unary_case("ELU", (256,), I8, (1 / 198, 86), (1 / 99, -107)),
    "i8_elu_ties2": unary_case("ELU", (256,), I8, (1 / 22, -42), (1 / 33, 65)),
    "i8_elu_ties3": unary_case("ELU", (256,), I8, (1 / 6, -65), (1 / 59, -80)),
    # not delegated: builtin optimized kernels (recorded so the default mode is checked against upstream's default path)
    "i8_dw_int4_c20": int4_dw_case((1, 9, 9, 20), 3, 1, "SAME", "NONE", 0.05, -2, 0.2, 3),
    "i8_dw_int4_c40_s2": int4_dw_case((2, 8, 8, 40), 3, 2, "SAME", "RELU", 0.03, 5, 0.1, -10),
    "i8_dw_int4_dm2_c6": int4_dw_case((1, 6, 6, 6), 3, 1, "VALID", "NONE", 0.05, -2, 0.2, 3, mult=2),
    # requantizing QUANTIZE (qs8 / qu8 vcvt: 16-bit multiplier with a pre-shift, asr 15); (256,) = every input value
    "i8_requant_half": requant_case((3, 1000), I8, I8, (0.05, -3), (0.1, 5)),
    "i8_requant_half_all": requant_case((256,), I8, I8, (0.05, -3), (0.1, 5)),
    "i8_requant_third_all": requant_case((256,), I8, I8, (0.03, 7), (0.09, -11)),
    "i8_requant_up_all": requant_case((256,), I8, I8, (0.1, 0), (0.04, -100)),
    "i8_requant_100_all": requant_case((256,), I8, I8, (1.0, 1), (0.01, 2)),
    "i8_requant_min_all": requant_case((256,), I8, I8, (2.0 ** -4, 9), (2.0 ** 4, -128)),
    "i8_requant_max_all": requant_case((256,), I8, I8, (2.0, 0), (2.0 ** -6, 3)),
    "i8_requant_same_scale_all": requant_case((256,), I8, I8, (0.05, 10), (0.05, -20)),
    "i8_requant_odd_all": requant_case((256,), I8, I8, (0.0123, -77), (0.0711, 33)),
    "u8_requant_half": requant_case((2, 517), U8, U8, (0.05, 128), (0.1, 100)),
    "u8_requant_half_all": requant_case((256,), U8, U8, (0.05, 128), (0.1, 100)),
    "u8_requant_up_all": requant_case((256,), U8, U8, (0.02, 0), (0.007, 255)),
    "u8_requant_odd_all": requant_case((256,), U8, U8, (0.0123, 177), (0.0711, 33)),
    "u8_requant_64_all": requant_case((256,), U8, U8, (0.75, 120), (0.01, 128)),
    # two QUANTIZE in a row: XNNPACK fuses the chain into one lookup table (xnn_subgraph_fuse_unary_quantized_into_lut)
    "i8_requant_chain_all": requant_case((256,), I8, I8, (0.05, -3), (0.1, 5), chain=(0.03, 1)),
    # not delegated (mixed types, scale ratio above 128): builtin optimized kernels
    "i8_u8_requant_nodel_all": requant_case((256,), I8, U8, (0.05, 0), (0.05, 128)),
    "u8_i8_requant_nodel_all": requant_case((256,), U8, I8, (0.05, 128), (0.07, -5)),
    "i8_requant_200_nodel_all": requant_case((256,), I8, I8, (2.0, 0), (0.01, 0)),
    # not delegated with rounding ties: optimized_ops::Requantize (NEON loop, half up, for the first size / 16 * 16 values)
    "i8_u8_requant_half_nodel": requant_case((3, 101), I8, U8, (0.05, 0), (0.1, 128)),
    "u8_i8_requant_half_nodel_all": requant_case((256,), U8, I8, (0.05, 128), (0.1, -5)),
    "i8_u8_requant_third_nodel_all": requant_case((256,), I8, U8, (0.03, 7), (0.09, 120)),
    # int8 CONV_2D with int4 filters (not delegated: ruy's requantization), incl. power-of-two scales (rounding ties)
    "i8_conv_int4_3x3_c24": int4_conv_case((1, 10, 10, 24), 20, 3, 1, "SAME", "NONE", 0.05, -2, 0.2, 3),
    "i8_conv_int4_1x1_c40_relu": int4_conv_case((2, 7, 7, 40), 33, 1, 1, "SAME", "RELU", 0.03, 5, 0.1, -10),
    "i8_conv_int4_s2_valid_relu6": int4_conv_case((1, 11, 11, 8), 16, 3, 2, "VALID", "RELU6", 0.04, 1, 0.05, -128),
    "i8_conv_int4_pow2_ties": int4_conv_case((1, 9, 9, 16), 24, 3, 1, "SAME", "NONE", 2.0 ** -4, 3, 2.0 ** 2, -1,
                                             ws=2.0 ** -3, bias=3000),
    "i8_conv_int4_pow2_ties_1x1": int4_conv_case((1, 12, 12, 32), 17, 1, 1, "SAME", "NONE", 2.0 ** -3, -7, 2.0 ** 1, 2,
                                                 ws=2.0 ** -2, bias=3000),
    "i8_conv_int4_pow2_ties_up": int4_conv_case((1, 8, 8, 4), 8, 3, 1, "SAME", "NONE", 2.0 ** -1, 0, 2.0 ** -4, 0,
                                                ws=2.0 ** -1, bias=10),
    "i8_conv_int4_grouped_ties": int4_conv_case((1, 8, 8, 16), 8, 3, 1, "SAME", "NONE", 2.0 ** -4, 3, 2.0 ** 2, -1,
                                                groups=2, ws=2.0 ** -3, bias=3000),
    # int8 BATCH_MATMUL (qs8 batch matrix multiply), incl. power-of-two scales (rounding ties). New cases go last:
    # the shared generator would otherwise change the data of the cases after them.
    "i8_bmm": bmm_case((2, 3, 17, 37), (2, 3, 37, 21), (0.04, -9), (0.03, 0), (0.25, -5)),
    "i8_bmm_adj_y_bcast": bmm_case((2, 3, 17, 37), (1, 3, 21, 37), (0.035, 4), (0.04, 0), (0.3, 2), adj_y=True),
    "i8_bmm_adj_x": bmm_case((2, 1, 37, 17), (2, 3, 37, 21), (0.05, -2), (0.03, 0), (0.4, 0), adj_x=True),
    "i8_bmm_const_rhs": bmm_case((2, 3, 17, 37), (37, 70), (0.04, 5), (0.02, 0), (0.3, 2), const_b=True),
    "i8_bmm_pow2_ties": bmm_case((1, 4, 32, 40), (1, 4, 40, 48), (2.0 ** -4, 3), (2.0 ** -3, 0), (2.0 ** 2, -1)),
    "i8_bmm_pow2_ties_nodel": bmm_case((1, 4, 32, 40), (1, 4, 40, 48), (2.0 ** -4, 3), (2.0 ** -3, 2), (2.0 ** 2, -1)),
}


def run(model, xs, resolver):
    it = litert.Interpreter(model_content=model, experimental_op_resolver_type=resolver)
    it.allocate_tensors()
    for d, x in zip(it.get_input_details(), xs):
        it.set_tensor(d["index"], x)
    it.invoke()
    delegated = any(o["op_name"] == "DELEGATE" for o in it._get_ops_details())
    return it.get_tensor(it.get_output_details()[0]["index"]), delegated


def main():
    out = sys.argv[1]
    filt = sys.argv[2] if len(sys.argv) > 2 else ""
    for name, build in CASES.items():
        model, ins = build()
        xs = []
        for shape, dt in ins:
            info = np.iinfo(dt)
            x = rng.integers(info.min, info.max + 1, shape).astype(dt)
            if len(shape) == 1 and shape[0] == 256 and dt in (np.int8, np.uint8):
                x = np.arange(info.min, info.max + 1).astype(dt)  # every table entry
            xs.append(x)
        if filt not in name:
            continue
        builtin, _ = run(model, xs, litert.OpResolverType.BUILTIN_REF)
        opt, _ = run(model, xs, litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        xnn, delegated = run(model, xs, litert.OpResolverType.AUTO)
        if not delegated and "_int4_" not in name and "_nodel" not in name:
            print(name, "NOT delegated: skipped")
            continue
        base = os.path.join(out, f"xnn_q8_{name}")
        with open(base + ".tflite", "wb") as fh:
            fh.write(model)
        arrays = {f"input_{i}": x for i, x in enumerate(xs)}
        np.savez(base + ".npz", **arrays, output_0=builtin, output_opt_0=opt, output_xnnpack_0=xnn)
        diff = int(np.max(np.abs(builtin.astype(np.int32) - xnn.astype(np.int32))))
        print(name, "delegated" if delegated else "not delegated", "max |xnnpack - reference| =", diff, "differing:", int(np.sum(builtin != xnn)))


if __name__ == "__main__":
    main()
