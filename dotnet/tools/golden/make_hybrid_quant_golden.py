#!/usr/bin/env python3
"""Hybrid (float input, constant int8 weights) goldens whose inputs expose how upstream quantizes them.

Usage: make_hybrid_quant_golden.py <golden_dir>   (venv with ai-edge-litert, numpy)

x86 builds of upstream define USE_NEON (neon_check.h: SSE4.1 with NEON_2_SSE), so tensor_utils::SymmetricQuantizeFloats /
AsymmetricQuantizeFloats (BatchQuantizeFloats) are NeonSymmetricQuantizeFloats / NeonAsymmetricQuantizeFloats, not the
portable functions: the first size / 8 * 8 values round as trunc(v * inv +- 0.5) in float (so v * inv = +-0.49999997
rounds to +-1) and the asymmetric one adds the zero point after rounding (ties with a negative result round towards
+inf) and takes the range rmax - rmin in float. The inputs here hold such values: per quantized row (or batch image),
one of
  * scale exactly 2^-6 (range [-100, 155] * 2^-6, zero point -28) and values (k + 0.5) * 2^-6: ties;
  * max |x| = 127 * 2^-6 (symmetric inv = 2^6) and values +-0.49999997 * 2^-6 and (k + 0.5) * 2^-6;
  * random values (ranges whose float and double differences differ).
Rows are 40 or 43 values long (a vectorized part and a 3-value tail).

Writes exact_f32_hybrid_<op>.tflite / .npz (input_<i>, output_<i> from the builtin kernels,
BUILTIN_WITHOUT_DEFAULT_DELEGATES; output_xnnpack_<i> from OpResolverType.AUTO; `invokes` for stateful cases), checked
bit for bit in exact mode by GoldenTests.ExactModeFloatKernelsAreBitExact, and hybrid_quant_lstm (LSTM: its sigmoid /
tanh are not bit-exact in the port, so it has the usual tolerance).
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ai_edge_litert import interpreter as litert
from ai_edge_litert import schema_py_generated as fb
from hand_model import HandModel

rng = np.random.default_rng(20261231)
U = np.float32(2.0 ** -6)
BELOW_HALF = np.nextafter(np.float32(0.5), np.float32(0))


def design_row(n, kind):
    if kind == 0:  # asymmetric ties: scale exactly U, zero point -28
        k = np.where(rng.random(n) < 0.5, rng.integers(0, 28, n), rng.integers(-100, 155, n))
        row = (k + 0.5).astype(np.float32) * U
        row[0], row[1] = -100 * U, 155 * U
    elif kind == 1:  # symmetric: inv = 1 / U, +-0.49999997 and ties
        sel = rng.integers(0, 3, n)
        ties = (rng.integers(-120, 120, n) + 0.5).astype(np.float32)
        row = np.where(sel == 0, BELOW_HALF, np.where(sel == 1, -BELOW_HALF, ties)).astype(np.float32) * U
        row[0] = 127 * U
        row[1] = -64 * U
    else:
        row = (rng.standard_normal(n) * rng.choice([0.05, 0.7, 3.0]) + rng.choice([0.0, 0.4, -0.2])).astype(np.float32)
    return row


def design(shape, unit):
    """Float input of `shape` whose rows of `unit` values (the quantization unit) cycle through the three kinds."""
    flat = np.concatenate([design_row(unit, (r + rng.integers(0, 3)) % 3 if r >= 3 else r)
                           for r in range(int(np.prod(shape)) // unit)])
    return flat.reshape(shape).astype(np.float32)


def q8(m, name, shape, per_channel_dim=None):
    w = rng.integers(-127, 128, shape).astype(np.int8)
    if per_channel_dim is None:
        return m.const(name, w, quant=(np.float32(0.003 + rng.random() * 0.01), 0))
    n = shape[per_channel_dim]
    return m.const(name, w, quant=((rng.random(n) * 0.01 + 0.001).astype(np.float32), np.zeros(n, np.int64), per_channel_dim))


def bias(m, name, n):
    return m.const(name, (rng.standard_normal(n) * 0.3).astype(np.float32))


def act(name):
    return getattr(fb.ActivationFunctionType, name)


def fc_model():
    m, xs, outs = HandModel(), [], []
    for i, (batch, depth, units, asym, per_channel, with_bias, a, keep) in enumerate([
            (6, 43, 9, False, False, True, "NONE", False),
            (6, 40, 12, True, False, True, "NONE", False),
            (6, 43, 10, True, True, True, "RELU", False),
            (5, 43, 7, False, True, False, "NONE", False),
            (6, 19, 5, True, False, True, "RELU6", True)]):
        shape = [2, 3, depth] if keep else [batch, depth]
        x = m.input(f"x{i}", shape, np.float32)
        ins = [x, q8(m, f"w{i}", (units, depth), 0 if per_channel else None), bias(m, f"b{i}", units) if with_bias else -1]
        o = m.tensor(f"o{i}", shape[:-1] + [units], np.float32)
        opt = fb.FullyConnectedOptionsT()
        opt.fusedActivationFunction, opt.asymmetricQuantizeInputs, opt.keepNumDims = act(a), asym, keep
        m.op("FULLY_CONNECTED", ins, [o], "FullyConnectedOptions", opt)
        xs.append(design(shape, depth))
        outs.append(o)
    m.output(*outs)
    return m.build(), xs


def conv_model():
    m, xs, outs = HandModel(), [], []
    # (input shape, oc, kernel, stride, padding, input channels per group, per-channel scales, activation)
    for i, (shape, oc, k, s, pad, fic, per_channel, a) in enumerate([
            ((3, 6, 7, 5), 6, 3, 1, "SAME", 5, False, "NONE"),     # EvalHybrid: SymmetricQuantizeFloats per image
            ((3, 6, 7, 5), 8, 3, 2, "VALID", 5, True, "RELU"),     # EvalHybridPerChannel: AsymmetricQuantizeFloats
            ((3, 5, 5, 8), 6, 1, 1, "VALID", 8, True, "NONE"),
            ((3, 6, 5, 6), 6, 3, 1, "SAME", 2, True, "NONE")]):  # grouped (3 groups): HybridConvPerChannel
        x = m.input(f"x{i}", list(shape), np.float32)
        w = q8(m, f"w{i}", (oc, k, k, fic), 0 if per_channel else None)
        oh, ow = ((-(-shape[1] // s), -(-shape[2] // s)) if pad == "SAME"
                  else ((shape[1] - k) // s + 1, (shape[2] - k) // s + 1))
        o = m.tensor(f"o{i}", [shape[0], oh, ow, oc], np.float32)
        opt = fb.Conv2DOptionsT()
        opt.padding, opt.strideH, opt.strideW, opt.fusedActivationFunction = getattr(fb.Padding, pad), s, s, act(a)
        m.op("CONV_2D", [x, w, bias(m, f"b{i}", oc)], [o], "Conv2DOptions", opt)
        xs.append(design(shape, int(np.prod(shape[1:]))))
        outs.append(o)
    m.output(*outs)
    return m.build(), xs


def depthwise_model():
    m, xs, outs = HandModel(), [], []
    for i, (shape, mult, k, s, pad, a) in enumerate([
            ((3, 6, 7, 7), 1, 3, 1, "SAME", "NONE"),
            ((3, 7, 6, 3), 2, 3, 2, "SAME", "RELU"),
            ((3, 5, 5, 9), 1, 3, 1, "VALID", "NONE")]):
        oc = shape[3] * mult
        x = m.input(f"x{i}", list(shape), np.float32)
        w = q8(m, f"w{i}", (1, k, k, oc), 3)
        oh, ow = ((-(-shape[1] // s), -(-shape[2] // s)) if pad == "SAME"
                  else ((shape[1] - k) // s + 1, (shape[2] - k) // s + 1))
        o = m.tensor(f"o{i}", [shape[0], oh, ow, oc], np.float32)
        opt = fb.DepthwiseConv2DOptionsT()
        opt.padding, opt.strideH, opt.strideW, opt.depthMultiplier = getattr(fb.Padding, pad), s, s, mult
        opt.fusedActivationFunction = act(a)
        m.op("DEPTHWISE_CONV_2D", [x, w, bias(m, f"b{i}", oc)], [o], "DepthwiseConv2DOptions", opt)
        xs.append(design(shape, int(np.prod(shape[1:]))))
        outs.append(o)
    m.output(*outs)
    return m.build(), xs


def batch_matmul_model():
    m, xs, outs = HandModel(), [], []
    for i, (lhs, rhs, per_channel_dim, adj_x, adj_y, asym) in enumerate([
            ((3, 4, 43), (43, 9), None, False, False, False),
            ((3, 4, 43), (43, 9), None, False, False, True),
            ((2, 3, 40), (2, 40, 7), 2, False, False, True),
            ((3, 4, 43), (9, 43), 0, False, True, True),
            ((2, 43, 3), (43, 6), None, True, False, False)]):
        x = m.input(f"x{i}", list(lhs), np.float32)
        w = q8(m, f"w{i}", rhs, per_channel_dim)
        rows = lhs[-1] if adj_x else lhs[-2]
        cols = rhs[-2] if adj_y else rhs[-1]
        o = m.tensor(f"o{i}", list(lhs[:-2]) + [rows, cols], np.float32)
        opt = fb.BatchMatMulOptionsT()
        opt.adjX, opt.adjY, opt.asymmetricQuantizeInputs = adj_x, adj_y, asym
        m.op("BATCH_MATMUL", [x, w], [o], "BatchMatMulOptions", opt)
        if adj_x:  # rows are gathered along the second-to-last axis
            xs.append(np.ascontiguousarray(np.swapaxes(design((lhs[0], lhs[2], lhs[1]), lhs[1]), 1, 2)))
        else:
            xs.append(design(lhs, lhs[-1]))
        outs.append(o)
    m.output(*outs)
    return m.build(), xs


def rnn_model():
    """RNN, UNIDIRECTIONAL_SEQUENCE_RNN, BIDIRECTIONAL_SEQUENCE_RNN and SVDF with int8 weights, ReLU (their tanh /
    sigmoid differ from the port's in the last bits; ReLU keeps the outputs bit-exact), three invokes."""
    m, xs, outs = HandModel(), [], []
    n_in = 43
    for i, asym in enumerate([False, True]):
        x = m.input(f"rx{i}", [3, n_in], np.float32)
        h = m.tensor(f"rh{i}", [3, 6], np.float32, variable=True)
        o = m.tensor(f"ro{i}", [3, 6], np.float32)
        opt = fb.RNNOptionsT()
        opt.fusedActivationFunction, opt.asymmetricQuantizeInputs = act("RELU"), asym
        m.op("RNN", [x, q8(m, f"rw{i}", (6, n_in)), q8(m, f"rr{i}", (6, 6)), bias(m, f"rb{i}", 6), h], [o], "RNNOptions", opt)
        xs.append(design((3, n_in), n_in))
        outs.append(o)
    for i, (tm, asym) in enumerate([(True, False), (False, True)]):
        shape = [3, 2, n_in] if tm else [2, 3, n_in]
        x = m.input(f"sx{i}", shape, np.float32)
        h = m.tensor(f"sh{i}", [shape[1] if tm else shape[0], 5], np.float32, variable=True)
        o = m.tensor(f"so{i}", shape[:2] + [5], np.float32)
        opt = fb.SequenceRNNOptionsT()
        opt.timeMajor, opt.asymmetricQuantizeInputs, opt.fusedActivationFunction = tm, asym, act("RELU")
        m.op("UNIDIRECTIONAL_SEQUENCE_RNN", [x, q8(m, f"sw{i}", (5, n_in)), q8(m, f"sr{i}", (5, 5)), bias(m, f"sb{i}", 5), h],
             [o], "SequenceRNNOptions", opt)
        xs.append(design(shape, n_in))
        outs.append(o)
    # Bidirectional: batch major (upstream segfaults on time-major symmetric hybrid), merged / separate outputs.
    for i, (merge, asym) in enumerate([(True, True), (False, False)]):
        x = m.input(f"bx{i}", [2, 3, n_in], np.float32)
        fw = [q8(m, f"bfw{i}", (3, n_in)), q8(m, f"bfr{i}", (3, 3)), bias(m, f"bfb{i}", 3)]
        bw = [q8(m, f"bbw{i}", (4, n_in)), q8(m, f"bbr{i}", (4, 4)), bias(m, f"bbb{i}", 4)]
        fh = m.tensor(f"bfh{i}", [2, 3], np.float32, variable=True)
        bh = m.tensor(f"bbh{i}", [2, 4], np.float32, variable=True)
        res = [m.tensor(f"bfo{i}", [2, 3, 7 if merge else 3], np.float32)]
        if not merge:
            res.append(m.tensor(f"bbo{i}", [2, 3, 4], np.float32))
        opt = fb.BidirectionalSequenceRNNOptionsT()
        opt.timeMajor, opt.mergeOutputs, opt.asymmetricQuantizeInputs = False, merge, asym
        opt.fusedActivationFunction = act("RELU")
        m.op("BIDIRECTIONAL_SEQUENCE_RNN", [x, *fw, fh, *bw, bh, -1, -1, -1], res, "BidirectionalSequenceRNNOptions", opt)
        xs.append(design((2, 3, n_in), n_in))
        outs.extend(res)
    for i, (rank, units, memory, asym) in enumerate([(1, 4, 5, False), (2, 3, 4, True)]):
        filters = rank * units
        x = m.input(f"vx{i}", [3, n_in], np.float32)
        st = m.tensor(f"vst{i}", [3, memory * filters], np.float32, variable=True)
        o = m.tensor(f"vo{i}", [3, units], np.float32)
        opt = fb.SVDFOptionsT()
        opt.rank, opt.asymmetricQuantizeInputs, opt.fusedActivationFunction = rank, asym, act("RELU")
        m.op("SVDF", [x, q8(m, f"vwf{i}", (filters, n_in)), q8(m, f"vwt{i}", (filters, memory)), bias(m, f"vb{i}", units), st],
             [o], "SVDFOptions", opt)
        xs.append(design((3, n_in), n_in))
        outs.append(o)
    m.output(*outs)
    return m.build(), xs


def lstm_model():
    """LSTM (single step, three invokes) with int8 weights, symmetric and asymmetric input quantization."""
    m, xs, outs = HandModel(), [], []
    n_in, n_cell, n_out, batch = 43, 6, 6, 3
    for i, asym in enumerate([False, True]):
        x = m.input(f"x{i}", [batch, n_in], np.float32)
        w = lambda name, *shape: q8(m, f"l{i}{name}", shape)
        c = lambda name, n: m.const(f"l{i}{name}", (rng.standard_normal(n) * 0.1).astype(np.float32))
        ins = [x, w("i2i", n_cell, n_in), w("i2f", n_cell, n_in), w("i2c", n_cell, n_in), w("i2o", n_cell, n_in),
               w("r2i", n_cell, n_out), w("r2f", n_cell, n_out), w("r2c", n_cell, n_out), w("r2o", n_cell, n_out),
               -1, -1, -1, c("ib", n_cell), c("fb", n_cell), c("cb", n_cell), c("ob", n_cell), -1, -1,
               m.tensor(f"l{i}os", [batch, n_out], np.float32, variable=True),
               m.tensor(f"l{i}cs", [batch, n_cell], np.float32, variable=True)]
        o = m.tensor(f"o{i}", [batch, n_out], np.float32)
        opt = fb.LSTMOptionsT()
        opt.fusedActivationFunction, opt.asymmetricQuantizeInputs = act("TANH"), asym
        m.op("LSTM", ins, [o], "LSTMOptions", opt)
        xs.append(design((batch, n_in), n_in))
        outs.append(o)
    m.output(*outs)
    return m.build(), xs


CASES = [
    ("exact_f32_hybrid_fully_connected", fc_model, 1),
    ("exact_f32_hybrid_conv", conv_model, 1),
    ("exact_f32_hybrid_depthwise", depthwise_model, 1),
    ("exact_f32_hybrid_batch_matmul", batch_matmul_model, 1),
    ("exact_f32_hybrid_rnn_svdf", rnn_model, 3),
    ("hybrid_quant_lstm", lstm_model, 3),
]


def run(model, xs, resolver, invokes):
    it = litert.Interpreter(model_content=model, experimental_op_resolver_type=resolver)
    it.allocate_tensors()
    for d, x in zip(it.get_input_details(), xs):
        it.set_tensor(d["index"], x)
    for _ in range(invokes):
        it.invoke()
    return [it.get_tensor(d["index"]) for d in it.get_output_details()]


def main():
    out = sys.argv[1]
    for name, build, invokes in CASES:
        model, xs = build()
        builtin = run(model, xs, litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES, invokes)
        xnn = run(model, xs, litert.OpResolverType.AUTO, invokes)
        arrays = {f"input_{i}": x for i, x in enumerate(xs)}
        arrays.update({f"output_{i}": y for i, y in enumerate(builtin)})
        arrays.update({f"output_xnnpack_{i}": y for i, y in enumerate(xnn)})
        if invokes != 1:
            arrays["invokes"] = np.array(invokes, np.int32)
        with open(os.path.join(out, name + ".tflite"), "wb") as fh:
            fh.write(model)
        np.savez(os.path.join(out, name + ".npz"), **arrays)
        print(name, "max |xnnpack - builtin| =", max(float(np.max(np.abs(a - b))) for a, b in zip(builtin, xnn)))


if __name__ == "__main__":
    main()
