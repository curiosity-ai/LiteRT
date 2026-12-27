#!/usr/bin/env python3
"""Float and hybrid RNN / LSTM goldens with tanh activations (and sigmoid gates: the schema has no sigmoid fused
activation), plus float FULLY_CONNECTED / TANH, checked
bit for bit in exact mode (GoldenTests.ExactModeFloatKernelsAreBitExact: every exact_f32_* case).

Usage: make_exact_rnn_lstm_golden.py <golden_dir>   (venv with ai-edge-litert, numpy)

What upstream's x86 builds run (SSE, no FMA, USE_NEON through NEON_2_SSE, TFLITE_WITH_RUY undefined):
  * tensor_utils::ApplyTanhToVector / ApplySigmoidToVector: Eigen's ptanh_float ([9/8] rational) and logistic
    (packetOp on the 16-byte aligned packets of the destination, the scalar operator elsewhere);
  * RNN family (kernel_utils::RnnBatchStep): NeonMatrixBatchVectorMultiplyAccumulate (float) / the hybrid products;
  * LSTM family and FULLY_CONNECTED (float): optimized_ops::FullyConnected -> cpu_backend_gemm -> Eigen (GEMV for one
    batch, gebp / the coefficient-based product otherwise); the basic LSTM kernel's Eigen gate expressions.
Shapes cover GEMV tails (k % 4 != 0), gebp's row groups (8, 4, single) and column groups (4, single), depth peeling
(k >= 8), the coefficient-based product (k + m + n < 20) and gate scratch rows at every alignment. Depths stay below
gebp's depth block (680 with a 32 KiB L1) so the outputs do not depend on the host's cache sizes.

Writes exact_f32_{tanh,fully_connected,rnn_act,hybrid_rnn_act,lstm_act,hybrid_lstm_act}.tflite / .npz (input_<i>,
output_<i> from BUILTIN_WITHOUT_DEFAULT_DELEGATES, `invokes` for stateful cases).
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ai_edge_litert import interpreter as litert
from ai_edge_litert import schema_py_generated as fb
from hand_model import HandModel

rng = np.random.default_rng(20261225)


def randn(*shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def act(name):
    return getattr(fb.ActivationFunctionType, name)


def q8(m, name, *shape, scale=0.4):
    w = randn(*shape, scale=scale)
    s = float(np.abs(w).max() / 127)
    return m.const(name, np.clip(np.round(w / s), -127, 127).astype(np.int8), quant=(s, 0))


def weights(m, hybrid):
    if hybrid:
        return lambda name, *shape, scale=0.4: q8(m, name, *shape, scale=scale)
    return lambda name, *shape, scale=0.4: m.const(name, randn(*shape, scale=scale))


def tanh_model():
    m = HandModel()
    x = m.input("x", [3, 1037], np.float32)
    y = m.tensor("y", [3, 1037], np.float32)
    m.op("TANH", [x], [y])
    m.output(y)
    v = np.concatenate([rng.uniform(-10, 10, 1037), rng.normal(0, 1, 1037), rng.uniform(-1e-3, 1e-3, 1037)]).astype(np.float32)
    v[:6] = [0.0, -0.0, 7.9073896, -7.9073896, 8.5, 1e-30]
    return m.build(), [v.reshape(3, 1037)], 1


def fc_model():
    m, xs, outs = HandModel(), [], []
    # (batch, depth, units, bias, activation): GEMV (one batch), gebp row / column groups, the coefficient-based
    # product, a one-unit layer (transposed GEMV) and a 1x1 dot product, a deep layer.
    for i, (batch, depth, units, with_bias, a) in enumerate([
            (1, 43, 15, True, "NONE"), (6, 43, 15, True, "RELU"), (3, 5, 6, True, "NONE"), (5, 21, 1, False, "NONE"),
            (1, 13, 1, True, "RELU_N1_TO_1"), (9, 600, 21, True, "RELU6"), (7, 8, 12, False, "RELU"), (2, 3, 13, True, "NONE")]):
        x = m.input(f"x{i}", [batch, depth], np.float32)
        w = m.const(f"w{i}", randn(units, depth, scale=0.3))
        b = m.const(f"b{i}", randn(units, scale=0.5)) if with_bias else -1
        o = m.tensor(f"o{i}", [batch, units], np.float32)
        opt = fb.FullyConnectedOptionsT()
        opt.fusedActivationFunction = act(a)
        m.op("FULLY_CONNECTED", [x, w, b], [o], "FullyConnectedOptions", opt)
        xs.append(randn(batch, depth))
        outs.append(o)
    m.output(*outs)
    return m.build(), xs, 1


def rnn_model(hybrid):
    m, xs, outs = HandModel(), [], []
    w = weights(m, hybrid)
    for i, (batch, n_in, units, a, asym) in enumerate([(3, 43, 7, "TANH", False), (2, 9, 5, "RELU_N1_TO_1", True),
                                                       (1, 6, 9, "TANH", False)]):
        x = m.input(f"rx{i}", [batch, n_in], np.float32)
        h = m.tensor(f"rh{i}", [batch, units], np.float32, variable=True)
        o = m.tensor(f"ro{i}", [batch, units], np.float32)
        opt = fb.RNNOptionsT()
        opt.fusedActivationFunction, opt.asymmetricQuantizeInputs = act(a), asym
        m.op("RNN", [x, w(f"rw{i}", units, n_in), w(f"rr{i}", units, units, scale=0.3), m.const(f"rb{i}", randn(units, scale=0.2)), h],
             [o], "RNNOptions", opt)
        xs.append(randn(batch, n_in))
        outs.append(o)
    for i, (tm, a, asym) in enumerate([(True, "NONE", True), (False, "TANH", False), (False, "TANH", True)]):
        shape = [4, 3, 11] if tm else [3, 4, 11]
        batch = shape[1] if tm else shape[0]
        x = m.input(f"sx{i}", shape, np.float32)
        h = m.tensor(f"sh{i}", [batch, 6], np.float32, variable=True)
        o = m.tensor(f"so{i}", shape[:2] + [6], np.float32)
        opt = fb.SequenceRNNOptionsT()
        opt.timeMajor, opt.asymmetricQuantizeInputs, opt.fusedActivationFunction = tm, asym, act(a)
        m.op("UNIDIRECTIONAL_SEQUENCE_RNN", [x, w(f"sw{i}", 6, 11), w(f"sr{i}", 6, 6, scale=0.3), m.const(f"sb{i}", randn(6, scale=0.2)), h],
             [o], "SequenceRNNOptions", opt)
        xs.append(randn(*shape))
        outs.append(o)
    # Bidirectional: merged / separate outputs, aux input with and without aux weights. (Upstream's hybrid kernel
    # segfaults on time-major input with symmetric quantization: those use asymmetric inputs.)
    for i, (tm, merge, use_aux, aux_w, a, asym) in enumerate([(True, True, False, False, "RELU_N1_TO_1", True),
                                                             (False, False, True, True, "TANH", False),
                                                             (False, True, True, False, "TANH", True),
                                                             (True, False, True, True, "TANH", True)]):
        shape = [5, 2, 7] if tm else [2, 5, 7]
        batch = 2
        x = m.input(f"bx{i}", shape, np.float32)
        aux = m.input(f"ba{i}", shape, np.float32) if use_aux else -1
        fw = [w(f"bfw{i}", 5, 7), w(f"bfr{i}", 5, 5, scale=0.3), m.const(f"bfb{i}", randn(5, scale=0.2))]
        bw = [w(f"bbw{i}", 6, 7), w(f"bbr{i}", 6, 6, scale=0.3), m.const(f"bbb{i}", randn(6, scale=0.2))]
        fh = m.tensor(f"bfh{i}", [batch, 5], np.float32, variable=True)
        bh = m.tensor(f"bbh{i}", [batch, 6], np.float32, variable=True)
        fa = w(f"bfa{i}", 5, 7, scale=0.3) if aux_w else -1
        bA = w(f"bba{i}", 6, 7, scale=0.3) if aux_w else -1
        res = [m.tensor(f"bfo{i}", shape[:2] + [11 if merge else 5], np.float32)]
        if not merge:
            res.append(m.tensor(f"bbo{i}", shape[:2] + [6], np.float32))
        opt = fb.BidirectionalSequenceRNNOptionsT()
        opt.timeMajor, opt.mergeOutputs, opt.asymmetricQuantizeInputs = tm, merge, asym
        opt.fusedActivationFunction = act(a)
        m.op("BIDIRECTIONAL_SEQUENCE_RNN", [x, *fw, fh, *bw, bh, aux, fa, bA], res, "BidirectionalSequenceRNNOptions", opt)
        xs.append(randn(*shape))
        if use_aux:
            xs.append(randn(*shape))
        outs.extend(res)
    m.output(*outs)
    return m.build(), xs, 3


def lstm_inputs(m, prefix, n_in, n_cell, n_out, batch, hybrid, cifg=False, peephole=False, proj=False, proj_bias=False,
                ln=False):
    """The inputs after the input tensor in lstm_shared.h order (20, or 24 with layer norm)."""
    w = weights(m, hybrid)
    c = lambda name, *shape, scale=0.1: m.const(prefix + name, randn(*shape, scale=scale))
    ins = [-1 if cifg else w(prefix + "i2i", n_cell, n_in), w(prefix + "i2f", n_cell, n_in), w(prefix + "i2c", n_cell, n_in),
           w(prefix + "i2o", n_cell, n_in),
           -1 if cifg else w(prefix + "r2i", n_cell, n_out, scale=0.3), w(prefix + "r2f", n_cell, n_out, scale=0.3),
           w(prefix + "r2c", n_cell, n_out, scale=0.3), w(prefix + "r2o", n_cell, n_out, scale=0.3),
           w(prefix + "c2i", n_cell, scale=0.3) if peephole and not cifg else -1,
           w(prefix + "c2f", n_cell, scale=0.3) if peephole else -1, w(prefix + "c2o", n_cell, scale=0.3) if peephole else -1,
           -1 if cifg else c("ib", n_cell), c("fb", n_cell), c("cb", n_cell), c("ob", n_cell),
           w(prefix + "pw", n_out, n_cell, scale=0.3) if proj else -1, c("pb", n_out) if proj and proj_bias else -1,
           m.tensor(prefix + "os", [batch, n_out], np.float32, variable=True),
           m.tensor(prefix + "cs", [batch, n_cell], np.float32, variable=True)]
    if ln:
        ins += [-1 if cifg else m.const(prefix + "iln", 1 + randn(n_cell, scale=0.1)), m.const(prefix + "fln", 1 + randn(n_cell, scale=0.1)),
                m.const(prefix + "cln", 1 + randn(n_cell, scale=0.1)), m.const(prefix + "oln", 1 + randn(n_cell, scale=0.1))]
    return ins


def lstm_model(hybrid):
    m, xs, outs = HandModel(), [], []
    # LSTM op (one step): (batch, n_in, n_cell, n_out, activation, options). One batch: GEMV; more: gebp / the
    # coefficient-based product; n_cell 7 / 9 / 13 puts the gate scratch rows at every 16-byte alignment.
    for i, (batch, n_in, n_cell, n_out, a, kw) in enumerate([
            (1, 13, 7, 7, "NONE", dict()),
            (3, 43, 13, 6, "TANH", dict(peephole=True, proj=True, proj_bias=True)),
            (5, 10, 9, 9, "TANH", dict(cifg=True, ln=True)),
            (2, 6, 7, 4, "TANH", dict(peephole=True, ln=True, proj=True))]):
        x = m.input(f"x{i}", [batch, n_in], np.float32)
        o = m.tensor(f"o{i}", [batch, n_out], np.float32)
        opt = fb.LSTMOptionsT()
        opt.fusedActivationFunction, opt.asymmetricQuantizeInputs = act(a), i % 2 == 1
        opt.cellClip = 2.5 if i == 1 else 0.0
        opt.projClip = 0.9 if i == 1 else 0.0
        m.op("LSTM", [x] + lstm_inputs(m, f"l{i}", n_in, n_cell, n_out, batch, hybrid, **kw), [o], "LSTMOptions", opt)
        xs.append(randn(batch, n_in))
        outs.append(o)
    # UNIDIRECTIONAL_SEQUENCE_LSTM: time-major and batch-major (per-batch gate rows), sigmoid and tanh.
    for i, (tm, a, kw) in enumerate([(True, "RELU_N1_TO_1", dict(peephole=True)), (False, "TANH", dict(cifg=True, proj=True)),
                                     (False, "TANH", dict(ln=True)), (True, "TANH", dict(cifg=True, peephole=True, ln=True))]):
        shape = [4, 3, 11] if tm else [3, 4, 11]
        batch = shape[1] if tm else shape[0]
        n_cell, n_out = 7, 5 if kw.get("proj") else 7
        x = m.input(f"ux{i}", shape, np.float32)
        o = m.tensor(f"uo{i}", shape[:2] + [n_out], np.float32)
        opt = fb.UnidirectionalSequenceLSTMOptionsT()
        opt.fusedActivationFunction, opt.timeMajor, opt.asymmetricQuantizeInputs = act(a), tm, i % 2 == 0
        m.op("UNIDIRECTIONAL_SEQUENCE_LSTM", [x] + lstm_inputs(m, f"u{i}", 11, n_cell, n_out, batch, hybrid, **kw), [o],
             "UnidirectionalSequenceLSTMOptions", opt)
        xs.append(randn(*shape))
        outs.append(o)
    # BIDIRECTIONAL_SEQUENCE_LSTM (not batch-major + merged in hybrid: upstream offsets the states by the merged width).
    for i, (tm, merge, use_aux, aux_w, a, kw) in enumerate([
            (True, True, False, False, "NONE", dict(peephole=True)),
            (False, False, True, True, "TANH", dict(cifg=True, proj=True, proj_bias=True)),
            (True, False, True, False, "TANH", dict())]):
        shape = [4, 2, 9] if tm else [2, 4, 9]
        batch = 2
        n_cell = 6
        fo = 5 if kw.get("proj") else 6
        x = m.input(f"bx{i}", shape, np.float32)
        aux = m.input(f"bax{i}", shape, np.float32) if use_aux else -1
        fw = lstm_inputs(m, f"bf{i}", 9, n_cell, fo, batch, hybrid, **kw)
        bw = lstm_inputs(m, f"bb{i}", 9, n_cell, fo, batch, hybrid, **kw)
        states = [fw[17], fw[18], bw[17], bw[18]]
        w = weights(m, hybrid)

        def aux_ws(prefix):
            if not aux_w:
                return [-1] * 4
            return [-1 if kw.get("cifg") else w(prefix + "a0", n_cell, 9, scale=0.3)] + \
                   [w(prefix + f"a{j}", n_cell, 9, scale=0.3) for j in (1, 2, 3)]
        ins = [x] + fw[:17] + bw[:17] + states + [aux] + aux_ws(f"bfa{i}") + aux_ws(f"bba{i}")
        res = [m.tensor(f"bfo{i}", shape[:2] + [2 * fo if merge else fo], np.float32)]
        if not merge:
            res.append(m.tensor(f"bbo{i}", shape[:2] + [fo], np.float32))
        opt = fb.BidirectionalSequenceLSTMOptionsT()
        opt.timeMajor, opt.mergeOutputs, opt.asymmetricQuantizeInputs = tm, merge, True
        opt.fusedActivationFunction = act(a)
        opt.cellClip = 3.0
        m.op("BIDIRECTIONAL_SEQUENCE_LSTM", ins, res, "BidirectionalSequenceLSTMOptions", opt)
        xs.append(randn(*shape))
        if use_aux:
            xs.append(randn(*shape))
        outs.extend(res)
    if not hybrid:
        # The basic LSTM kernel (optimized_ops::LstmCell): depths 5 and 7 (logistic packets from each column's first
        # 16-byte boundary).
        for i, (batch, n_in, depth) in enumerate([(3, 6, 5), (2, 9, 7)]):
            x = m.input(f"kx{i}", [batch, n_in], np.float32)
            pa = m.input(f"kpa{i}", [batch, depth], np.float32)
            ps = m.input(f"kps{i}", [batch, depth], np.float32)
            oa, os_ = m.tensor(f"koa{i}", [batch, depth], np.float32), m.tensor(f"kos{i}", [batch, depth], np.float32)
            ct = m.tensor(f"kct{i}", [batch, n_in + depth], np.float32)
            at = m.tensor(f"kat{i}", [batch, 4 * depth], np.float32)
            opt = fb.LSTMOptionsT()
            opt.kernelType = fb.LSTMKernelType.BASIC
            opt.fusedActivationFunction = act("TANH")
            m.op("LSTM", [x, pa, m.const(f"kw{i}", randn(4 * depth, n_in + depth, scale=0.4)), m.const(f"kb{i}", randn(4 * depth, scale=0.2)),
                          ps], [oa, os_, ct, at], "LSTMOptions", opt)
            xs += [randn(batch, n_in), randn(batch, depth, scale=0.5), randn(batch, depth, scale=0.5)]
            outs += [oa, os_]
    m.output(*outs)
    return m.build(), xs, 3


CASES = [
    ("exact_f32_tanh", tanh_model),
    ("exact_f32_fully_connected", fc_model),
    ("exact_f32_rnn_act", lambda: rnn_model(False)),
    ("exact_f32_hybrid_rnn_act", lambda: rnn_model(True)),
    ("exact_f32_lstm_act", lambda: lstm_model(False)),
    ("exact_f32_hybrid_lstm_act", lambda: lstm_model(True)),
]


def run(model, xs, invokes):
    it = litert.Interpreter(model_content=model,
                            experimental_op_resolver_type=litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    details = it.get_input_details()
    assert len(details) == len(xs), (len(details), len(xs))
    for d, x in zip(details, xs):
        assert list(d["shape"]) == list(x.shape), (d["name"], d["shape"], x.shape)
        it.set_tensor(d["index"], x)
    for _ in range(invokes):
        it.invoke()
    return [it.get_tensor(d["index"]) for d in it.get_output_details()]


def main():
    out = sys.argv[1]
    for name, build in CASES:
        model, xs, invokes = build()
        ys = run(model, xs, invokes)
        arrays = {f"input_{i}": x for i, x in enumerate(xs)}
        arrays.update({f"output_{i}": y for i, y in enumerate(ys)})
        if invokes != 1:
            arrays["invokes"] = np.array(invokes, np.int32)
        with open(os.path.join(out, name + ".tflite"), "wb") as fh:
            fh.write(model)
        np.savez(os.path.join(out, name + ".npz"), **arrays)
        print(name, len(xs), "inputs,", len(ys), "outputs")


if __name__ == "__main__":
    main()
