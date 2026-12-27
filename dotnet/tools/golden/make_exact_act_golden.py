#!/usr/bin/env python3
"""Float HARD_SWISH and exact (erfc-form) GELU goldens, checked bit for bit in exact mode
(GoldenTests.ExactModeFloatKernelsAreBitExact: every exact_f32_* case).

Usage: make_exact_act_golden.py <golden_dir>   (venv with ai-edge-litert, numpy)

HARD_SWISH: optimized_ops::HardSwish, whose NEON loop (x86 builds define USE_NEON through NEON_2_SSE) computes
(in * 1/6) * min(6, max(0, in + 3)) on whole 4-lane packets and the scalar tail in * min(..) * 1/6 (a different
rounding) on the last size mod 4 elements. GELU (approximate = false): reference_ops::Gelu, Eigen's
0.5 * x * (x * -M_SQRT1_2).erfc(): generic_fast_erfc on SSE packets (pexp_float, no FMA) for the aligned packets and
the same function with std::exp for the scalar tail. Inputs cover both erfc branches (|x| <= 1 / > 1 after the
scaling, the early return when a whole packet is small), the clamp at +-11, tails of 1-3 elements and sizes below one
packet.

LAYER_NORM: the MEAN / SQUARED_DIFFERENCE (or SUB + SQUARE) / ADD / RSQRT / MUL / SUB chain a Keras layer norm
converts to, over last axes of 96, 37, 768 and 3.

Writes exact_f32_{hard_swish,gelu,layer_norm}.tflite / .npz (input_<i>, output_<i> from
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

rng = np.random.default_rng(20261227)


def unary_model(op, options_type, make_options, inputs):
    m, outs = HandModel(), []
    for i, x in enumerate(inputs):
        t = m.input(f"x{i}", list(x.shape), np.float32)
        o = m.tensor(f"o{i}", list(x.shape), np.float32)
        m.op(op, [t], [o], options_type, make_options() if make_options else None)
        outs.append(o)
    m.output(*outs)
    return m.build(), inputs


def hard_swish_model():
    xs = [np.linspace(-8, 8, 16387, dtype=np.float32),                         # every rounding case, tail of 3
          rng.uniform(-4, 4, (2, 3, 7)).astype(np.float32),                     # tail of 2
          (rng.standard_normal(1025) * 3).astype(np.float32),                   # tail of 1
          np.array([-3.0, 3.0, -0.0], np.float32)]                              # below one packet
    return unary_model("HARD_SWISH", None, None, xs)


def gelu_model():
    def opts():
        o = fb.GeluOptionsT()
        o.approximate = False
        return o
    dense = rng.uniform(-18, 18, 16387).astype(np.float32)                      # both branches, clamp, tail of 3
    small = rng.uniform(-1.41, 1.41, 4098).astype(np.float32)                   # whole packets in the |x| <= 1 branch
    xs = [dense, small, (rng.standard_normal((3, 341)) * 2).astype(np.float32),  # tail of 3
          np.linspace(-6, 6, 1001, dtype=np.float32),                           # tail of 1
          np.array([-1.5, 0.25], np.float32)]                                   # below one packet
    return unary_model("GELU", "GeluOptions", opts, xs)


def layer_norm_model():
    # Keras LayerNormalization as the converter emits it: MEAN, SQUARED_DIFFERENCE (or SUB + SQUARE), MEAN, ADD eps,
    # RSQRT, then the broadcast MUL / SUB / ADD of the normalization; last-axis MEAN is Eigen's 4-lane redux.
    m, xs, outs = HandModel(), [], []
    for i, (shape, axis, square) in enumerate([((1, 16, 16, 96), 3, False), ((3, 7, 37), -1, False),
                                                ((2, 5, 768), 2, True), ((4, 3), -1, False)]):
        c = shape[-1]
        x = m.input(f"x{i}", list(shape), np.float32)
        ax = m.const(f"axis{i}", np.array([axis], np.int32))
        red = list(shape[:-1]) + [1]

        def t(name, shp=red):
            return m.tensor(f"{name}{i}", shp, np.float32)

        def reducer():
            o = fb.ReducerOptionsT()
            o.keepDims = True
            return o
        mu, var, v, r, inv, xc, y, out = t("mu"), t("var"), t("v"), t("r"), t("inv"), t("xc", shape), t("y", shape), t("out", shape)
        m.op("MEAN", [x, ax], [mu], "ReducerOptions", reducer())
        if square:
            d, sq = t("d", shape), t("sq", shape)
            m.op("SUB", [x, mu], [d], "SubOptions", fb.SubOptionsT())
            m.op("SQUARE", [d], [sq], "SquareOptions", fb.SquareOptionsT())
        else:
            sq = t("sq", shape)
            m.op("SQUARED_DIFFERENCE", [x, mu], [sq], "SquaredDifferenceOptions", fb.SquaredDifferenceOptionsT())
        m.op("MEAN", [sq, ax], [var], "ReducerOptions", reducer())
        m.op("ADD", [var, m.const(f"eps{i}", np.array(1e-6 if square else 1e-3, np.float32))], [v], "AddOptions", fb.AddOptionsT())
        m.op("RSQRT", [v], [r])
        gamma = m.const(f"gamma{i}", (1 + 0.1 * rng.standard_normal(c)).astype(np.float32))
        beta = m.const(f"beta{i}", (0.1 * rng.standard_normal(c)).astype(np.float32))
        m.op("MUL", [r, gamma], [inv], "MulOptions", fb.MulOptionsT())
        m.op("SUB", [x, mu], [xc], "SubOptions", fb.SubOptionsT())
        m.op("MUL", [xc, inv], [y], "MulOptions", fb.MulOptionsT())
        m.op("ADD", [y, beta], [out], "AddOptions", fb.AddOptionsT())
        xs.append((rng.standard_normal(shape) * 2 + 0.5).astype(np.float32))
        outs.append(out)
    m.output(*outs)
    return m.build(), xs


CASES = [("exact_f32_hard_swish", hard_swish_model), ("exact_f32_gelu", gelu_model),
         ("exact_f32_layer_norm", layer_norm_model)]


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
