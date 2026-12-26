#!/usr/bin/env python3
"""Goldens for XNNPACK's native lowering of the odml.rms_norm / odml.swiglu STABLEHLO_COMPOSITE ops
(xnnpack_delegate.cc: VisitRmsNormCompositeNode, VisitSwigluCompositeNode).

Usage: make_odml_composite_golden.py <golden_dir>   (venv with ai-edge-litert, numpy, flatbuffers)

Writes
  <golden_dir>/xnn_f32_odml_<case>.tflite / .npz: composites with a real decomposition subgraph (the ops the
      converter emits), input_<i>, output_0 (builtin kernels: the decomposition) and output_xnnpack_0
      (OpResolverType.AUTO: XNNPACK lowers the composite itself and never runs the decomposition);
  <golden_dir>/odml_composites/<case>.tflite / .npz: the models of upstream's odml_rms_norm_test.cc /
      odml_swiglu_test.cc (dummy decompositions: an empty subgraph), input_<i> and, where the wheel runs them,
      output_xnnpack_0. Composites XNNPACK rejects fall back to the (dummy) decomposition.
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from flatbuffers import flexbuffers
from ai_edge_litert import interpreter as litert
from ai_edge_litert import schema_py_generated as fb

from hand_model import HandModel

rng = np.random.default_rng(20261224)


def attrs(d):
    return list(flexbuffers.Dumps(d)) if isinstance(d, dict) else list(d)


def composite(m, name, decomposition, inputs, outputs, attributes):
    c = fb.StableHLOCompositeOptionsT()
    c.name, c.decompositionSubgraphIndex, c.version = name, decomposition, 1
    c.compositeAttributes = attributes
    c.compositeAttributesFormat = fb.CustomOptionsFormat.FLEXBUFFERS
    m.op("STABLEHLO_COMPOSITE", inputs, outputs, options2_type="StableHLOCompositeOptions", options2=c)


# ------------------------------------------------------------------ models with real decompositions
def rms_norm_model(shape, weight_shape, eps, optional_slot=False):
    """x * rsqrt(mean(x * x, -1, keepdims) + eps) [* w], the decomposition ai-edge-torch emits."""
    m = HandModel()
    x = m.input("x", shape, np.float32)
    ins = [x]
    if weight_shape is not None:
        ins.append(m.input("w", weight_shape, np.float32))
    elif optional_slot:
        ins.append(-1)
    y = m.tensor("y", shape, np.float32)
    di, d = m.sub()
    dx = d.input("dx", shape, np.float32)
    if weight_shape is not None:
        dw = d.input("dw", weight_shape, np.float32)
    elif optional_slot:
        d.inputs.append(-1)
    red = list(shape[:-1]) + [1]
    sq = d.tensor("sq", shape, np.float32)
    d.op("MUL", [dx, dx], [sq], "MulOptions", fb.MulOptionsT())
    ms = d.tensor("ms", red, np.float32)
    mo = fb.ReducerOptionsT()
    mo.keepDims = True
    d.op("MEAN", [sq, d.const("axis", np.array([-1], np.int32))], [ms], "ReducerOptions", mo)
    me = d.tensor("me", red, np.float32)
    d.op("ADD", [ms, d.const("eps", np.array(eps, np.float32))], [me], "AddOptions", fb.AddOptionsT())
    r = d.tensor("r", red, np.float32)
    d.op("RSQRT", [me], [r])
    if weight_shape is not None:
        n = d.tensor("n", shape, np.float32)
        d.op("MUL", [dx, r], [n], "MulOptions", fb.MulOptionsT())
        dy = d.tensor("dy", shape, np.float32)
        d.op("MUL", [n, dw], [dy], "MulOptions", fb.MulOptionsT())
    else:
        dy = d.tensor("dy", shape, np.float32)
        d.op("MUL", [dx, r], [dy], "MulOptions", fb.MulOptionsT())
    d.output(dy)
    composite(m, "odml.rms_norm", di, ins, [y], attrs({"epsilon": float(eps)}))
    m.output(y)
    inputs = [(rng.standard_normal(shape) * 1.5).astype(np.float32)]
    if weight_shape is not None:
        inputs.append((rng.standard_normal(weight_shape) * 0.5 + 1.0).astype(np.float32))
    return m.build(), inputs


def swiglu_model(shape, activation, two_inputs, gate_size=None):
    m = HandModel()
    out_shape = list(shape) if two_inputs else list(shape[:-1]) + [shape[-1] // 2]
    x = m.input("x", shape, np.float32)
    ins = [x]
    if two_inputs:
        ins.append(m.input("u", shape, np.float32))
    y = m.tensor("y", out_shape, np.float32)
    di, d = m.sub()
    dx = d.input("dx", shape, np.float32)
    if two_inputs:
        gate, up = dx, d.input("du", shape, np.float32)
    else:
        gate, up = d.tensor("gate", out_shape, np.float32), d.tensor("up", out_shape, np.float32)
        so = fb.SplitOptionsT()
        so.numSplits = 2
        d.op("SPLIT", [d.const("dim", np.array(len(shape) - 1, np.int32)), dx], [gate, up], "SplitOptions", so)
    act = d.tensor("act", out_shape, np.float32)
    if activation == "silu":
        sig = d.tensor("sig", out_shape, np.float32)
        d.op("LOGISTIC", [gate], [sig])
        d.op("MUL", [gate, sig], [act], "MulOptions", fb.MulOptionsT())
    else:
        go = fb.GeluOptionsT()
        go.approximate = activation != "gelu"
        d.op("GELU", [gate], [act], "GeluOptions", go)
    dy = d.tensor("dy", out_shape, np.float32)
    d.op("MUL", [act, up], [dy], "MulOptions", fb.MulOptionsT())
    d.output(dy)
    a = {"activation": activation}
    if gate_size is not None:
        a["gate_size"] = gate_size
    composite(m, "odml.swiglu", di, ins, [y], attrs(a))
    m.output(y)
    inputs = [(rng.standard_normal(shape) * 2.0).astype(np.float32) for _ in ins]
    return m.build(), inputs


GOLDEN = {
    "rms_norm_1x8x64": lambda: rms_norm_model([1, 8, 64], [64], 1e-6),
    "rms_norm_4x32_no_weight": lambda: rms_norm_model([4, 32], None, 1e-5),
    "rms_norm_2x3x5x16": lambda: rms_norm_model([2, 3, 5, 16], [16], 1e-6),
    "rms_norm_4x32_optional_weight": lambda: rms_norm_model([4, 32], None, 1e-5, optional_slot=True),
    "rms_norm_2x8x64_weight_1x64": lambda: rms_norm_model([2, 8, 64], [1, 64], 1e-6),
    "rms_norm_2x8x64_weight_8x1": lambda: rms_norm_model([2, 8, 64], [8, 1], 1e-6),
    "rms_norm_7x1024": lambda: rms_norm_model([7, 1024], [1024], 1e-6),
    "rms_norm_3x1003": lambda: rms_norm_model([3, 1003], [1003], 1e-6),
    "rms_norm_1x12x896": lambda: rms_norm_model([1, 12, 896], [896], 1e-6),
    "swiglu_silu_2x3x48": lambda: swiglu_model([2, 3, 48], "silu", False, 24),
    "swiglu_silu_two_4x101": lambda: swiglu_model([4, 101], "silu", True),
    "swiglu_silu_3x3072": lambda: swiglu_model([3, 3072], "silu", False),
    "swiglu_gelu_tanh_5x96": lambda: swiglu_model([5, 96], "gelu_tanh", False),
    "swiglu_gelu_pytorch_tanh_two_3x77": lambda: swiglu_model([3, 77], "gelu_pytorch_tanh", True),
    "swiglu_gelu_1x4x32": lambda: swiglu_model([1, 4, 32], "gelu", False, 16),
}


# ------------------------------------------------------------------ upstream's unit-test models
def upstream_rms_norm(input_shape, weight_shape=None, output_shape=None, dtype=np.float32, optional_slot=False,
                      eps=1e-6, raw=None):
    """CreateRmsNormModel of odml_rms_norm_test.cc."""
    out_shape = output_shape or input_shape
    m = HandModel()
    x = m.input("x", input_shape, dtype)
    ins = [x]
    if weight_shape is not None:
        ins.append(m.input("w", weight_shape, dtype))
    elif optional_slot:
        ins.append(-1)
    y = m.tensor("y", out_shape, dtype)
    di, d = m.sub()
    dx = d.input("dx", input_shape, dtype)
    if weight_shape is not None:
        d.input("dw", weight_shape, dtype)
    elif optional_slot:
        d.inputs.append(-1)
    d.output(d.tensor("dy", out_shape, dtype) if output_shape else dx)
    composite(m, "odml.rms_norm", di, ins, [y], attrs(raw if raw is not None else {"epsilon": float(eps)}))
    m.output(y)
    return m.build()


def upstream_swiglu(input0_shape, input1_shape=None, output_shape=None, gate_size=None, activation=None, raw=None):
    """CreateSwigluModel of odml_swiglu_test.cc."""
    if output_shape is None:
        output_shape = list(input0_shape) if input1_shape else list(input0_shape[:-1]) + [input0_shape[-1] // 2]
    m = HandModel()
    ins = [m.input("x", input0_shape, np.float32)]
    if input1_shape:
        ins.append(m.input("u", input1_shape, np.float32))
    y = m.tensor("y", output_shape, np.float32)
    di, d = m.sub()
    d.input("dx", input0_shape, np.float32)
    if input1_shape:
        d.input("du", input1_shape, np.float32)
    d.output(d.tensor("dy", output_shape, np.float32))
    a = {}
    if gate_size is not None:
        a["gate_size"] = gate_size
    if activation is not None:
        a["activation"] = activation
    composite(m, "odml.swiglu", di, ins, [y], attrs(raw if raw is not None else a))
    m.output(y)
    return m.build()


def unknown_attr():
    b = flexbuffers.Builder()
    with b.Map():
        b.Key("gate_size")
        b.Int(8)
        b.Key("alpha")
        b.Float(1.5)
    return list(b.Finish())


UPSTREAM = {
    # odml_rms_norm_test.cc
    "rms_norm_FP32WithWeight3D": lambda: upstream_rms_norm([1, 8, 64], [64]),
    "rms_norm_FP32WithoutWeight2D": lambda: upstream_rms_norm([4, 32], eps=1e-5),
    "rms_norm_FP32WithWeight4D": lambda: upstream_rms_norm([2, 3, 5, 16], [16]),
    "rms_norm_OptionalWeightTensorTreatedAsUnweighted": lambda: upstream_rms_norm([4, 32], eps=1e-5,
                                                                                  optional_slot=True),
    "rms_norm_BroadcastWeightWithLeadingOne": lambda: upstream_rms_norm([2, 8, 64], [1, 64]),
    "rms_norm_MismatchedOutputShapeNotDelegated": lambda: upstream_rms_norm([1, 8, 64], output_shape=[1, 8, 32]),
    "rms_norm_IncompatibleWeightShapeNotDelegated": lambda: upstream_rms_norm([1, 8, 64], [32]),
    "rms_norm_HigherRankWeightNotDelegated": lambda: upstream_rms_norm([4, 32], [1, 4, 32]),
    "rms_norm_MalformedFlexbufferAttributesNotDelegated": lambda: upstream_rms_norm([4, 32], raw=[0xFF, 0xFF, 0xFF]),
    "rms_norm_NativeFP16SmallEpsilonNoOverflow": lambda: upstream_rms_norm([2, 4], dtype=np.float16, eps=1e-12),
    "rms_norm_NativeFP16WithWeight": lambda: upstream_rms_norm([3, 40], [40], dtype=np.float16, eps=1e-6),
    "rms_norm_NativeFP16SmallEpsilonWithWeight": lambda: upstream_rms_norm([3, 40], [40], dtype=np.float16,
                                                                           eps=1e-12),
    # odml_swiglu_test.cc
    "swiglu_SingleInputSiluDefault": lambda: upstream_swiglu([1, 4, 32], gate_size=16),
    "swiglu_SingleInputSiluNoAttributes": lambda: upstream_swiglu([2, 3, 24]),
    "swiglu_SingleInputGeluTanh": lambda: upstream_swiglu([1, 4, 32], gate_size=16, activation="gelu_tanh"),
    "swiglu_SingleInputGeluPytorchTanh": lambda: upstream_swiglu([1, 4, 32], gate_size=16,
                                                                 activation="gelu_pytorch_tanh"),
    "swiglu_SingleInputExactGelu": lambda: upstream_swiglu([1, 4, 32], gate_size=16, activation="gelu"),
    "swiglu_TwoInputSilu": lambda: upstream_swiglu([1, 4, 16], [1, 4, 16]),
    "swiglu_TwoInputGeluTanh": lambda: upstream_swiglu([1, 4, 16], [1, 4, 16], activation="gelu_tanh"),
    "swiglu_DynamicReshape": lambda: upstream_swiglu([1, 2, 16], gate_size=8),
    "swiglu_Rejects_OddSplit": lambda: upstream_swiglu([1, 2, 15], output_shape=[1, 2, 7]),
    "swiglu_Rejects_GateSize": lambda: upstream_swiglu([1, 2, 16], gate_size=6),
    "swiglu_Rejects_Activation": lambda: upstream_swiglu([1, 2, 16], activation="relu"),
    "swiglu_Rejects_Malformed": lambda: upstream_swiglu([1, 2, 16], raw=[0xFF, 0xFF, 0xFF]),
    "swiglu_Rejects_TwoInputShapes": lambda: upstream_swiglu([1, 2, 8], [1, 2, 16], output_shape=[1, 2, 8]),
    "swiglu_Rejects_TwoInputGateSize": lambda: upstream_swiglu([1, 2, 8], [1, 2, 8], output_shape=[1, 2, 8],
                                                               gate_size=4),
    "swiglu_Rejects_UnknownAttribute": lambda: upstream_swiglu([1, 2, 16], raw=unknown_attr()),
}


def run(model, inputs, resolver):
    it = litert.Interpreter(model_content=model, experimental_op_resolver_type=resolver)
    it.allocate_tensors()
    for d, x in zip(it.get_input_details(), inputs):
        it.set_tensor(d["index"], x)
    it.invoke()
    return it.get_tensor(it.get_output_details()[0]["index"])


def upstream_inputs(model):
    it = litert.Interpreter(model_content=model, experimental_op_resolver_type=litert.OpResolverType.AUTO)
    ins = []
    for d in it.get_input_details():
        x = rng.uniform(-2.0, 2.0, d["shape"])
        if d["dtype"] == np.float16 and len(d["shape"]) == 2 and list(d["shape"]) == [2, 4]:
            # NativeFP16SmallEpsilonNoOverflow: a zero row and a row of 2^-17 (0x0080).
            x = np.array([[0, 0, 0, 0], [2.0 ** -17] * 4])
        ins.append(x.astype(d["dtype"]))
    return ins


def main():
    out = sys.argv[1]
    for name, build in GOLDEN.items():
        model, inputs = build()
        builtin = run(model, inputs, litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        xnn = run(model, inputs, litert.OpResolverType.AUTO)
        base = os.path.join(out, f"xnn_f32_odml_{name}")
        with open(base + ".tflite", "wb") as f:
            f.write(model)
        arrays = {f"input_{i}": x for i, x in enumerate(inputs)}
        np.savez(base + ".npz", **arrays, output_0=builtin, output_xnnpack_0=xnn)
        print(name, "max |xnnpack - builtin|:", float(np.max(np.abs(xnn.astype(np.float64) - builtin))))
    sub = os.path.join(out, "odml_composites")
    os.makedirs(sub, exist_ok=True)
    for name, build in UPSTREAM.items():
        model = build()
        inputs = upstream_inputs(model)
        arrays = {f"input_{i}": x for i, x in enumerate(inputs)}
        try:
            arrays["output_xnnpack_0"] = run(model, inputs, litert.OpResolverType.AUTO)
        except Exception as e:  # noqa: BLE001 - rejected composites whose dummy decomposition cannot run
            print(name, "not run:", str(e).splitlines()[0][:120])
        with open(os.path.join(sub, name + ".tflite"), "wb") as f:
            f.write(model)
        np.savez(os.path.join(sub, name + ".npz"), **arrays)
        print(name, "ok", "output" if "output_xnnpack_0" in arrays else "")


if __name__ == "__main__":
    main()
