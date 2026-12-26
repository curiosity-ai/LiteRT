#!/usr/bin/env python3
"""Goldens for XNNPACK's FP16 lowering of odml.swiglu (xnnpack_delegate.cc VisitSwigluCompositeNode with FLOAT16
tensors: even_split, f16 sigmoid / approxgelu / gelu, f16 multiplies).

Usage: make_odml_swiglu_f16_golden.py <golden_dir>   (venv with ai-edge-litert, numpy, flatbuffers)

Writes <golden_dir>/odml_composites/swiglu_fp16_<case>.tflite / .npz: FLOAT16 composites with a dummy decomposition
(an empty subgraph, as in odml_swiglu_test.cc), input_<i> and output_xnnpack_0 (OpResolverType.AUTO). The builtin
kernels have no FLOAT16 LOGISTIC / GELU, so there is no builtin output.
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from flatbuffers import flexbuffers
from ai_edge_litert import interpreter as litert

from hand_model import HandModel
from make_odml_composite_golden import composite

rng = np.random.default_rng(20261226)


def swiglu_f16(input0_shape, two_inputs, activation, gate_size=None):
    out_shape = list(input0_shape) if two_inputs else list(input0_shape[:-1]) + [input0_shape[-1] // 2]
    m = HandModel()
    ins = [m.input("x", input0_shape, np.float16)]
    if two_inputs:
        ins.append(m.input("u", input0_shape, np.float16))
    y = m.tensor("y", out_shape, np.float16)
    di, d = m.sub()
    d.input("dx", input0_shape, np.float16)
    if two_inputs:
        d.input("du", input0_shape, np.float16)
    d.output(d.tensor("dy", out_shape, np.float16))
    a = {"activation": activation}
    if gate_size is not None:
        a["gate_size"] = gate_size
    composite(m, "odml.swiglu", di, ins, [y], list(flexbuffers.Dumps(a)))
    m.output(y)
    return m.build()


def inputs_for(model):
    it = litert.Interpreter(model_content=model, experimental_op_resolver_type=litert.OpResolverType.AUTO)
    ins = []
    for d in it.get_input_details():
        n = int(np.prod(d["shape"]))
        # Normal values, the interpolations' clamp ranges (|x| around 3.27 .. 3.5), large values and special values.
        x = np.concatenate([rng.standard_normal(n) * 3.0, rng.uniform(3.2, 3.6, n) * rng.choice([-1, 1], n),
                            rng.uniform(-12.0, 12.0, n)])
        x = rng.permutation(x)[:n]
        special = [0.0, -0.0, 6e-8, -6e-8, 1e-5, 65504.0, -65504.0, 3.2890625, 3.26367188, 3.26953125, 3.5, -3.5,
                   9.703125, -9.703125, -9.71875, -10.0]
        x[:min(len(special), n)] = special[:n]
        ins.append(x.reshape(d["shape"]).astype(np.float16))
    return ins


CASES = {
    "swiglu_fp16_silu_2x4x96": lambda: swiglu_f16([2, 4, 96], False, "silu", 48),
    "swiglu_fp16_silu_two_3x37": lambda: swiglu_f16([3, 37], True, "silu"),
    "swiglu_fp16_gelu_tanh_4x80": lambda: swiglu_f16([4, 80], False, "gelu_tanh"),
    "swiglu_fp16_gelu_pytorch_tanh_two_5x23": lambda: swiglu_f16([5, 23], True, "gelu_pytorch_tanh"),
    "swiglu_fp16_gelu_3x70": lambda: swiglu_f16([3, 70], False, "gelu"),
    "swiglu_fp16_gelu_two_2x41": lambda: swiglu_f16([2, 41], True, "gelu"),
}


def main():
    sub = os.path.join(sys.argv[1], "odml_composites")
    os.makedirs(sub, exist_ok=True)
    for name, build in CASES.items():
        model = build()
        inputs = inputs_for(model)
        it = litert.Interpreter(model_content=model, experimental_op_resolver_type=litert.OpResolverType.AUTO)
        it.allocate_tensors()
        for d, x in zip(it.get_input_details(), inputs):
            it.set_tensor(d["index"], x)
        it.invoke()
        out = it.get_tensor(it.get_output_details()[0]["index"])
        with open(os.path.join(sub, name + ".tflite"), "wb") as f:
            f.write(model)
        np.savez(os.path.join(sub, name + ".npz"), **{f"input_{i}": x for i, x in enumerate(inputs)},
                 output_xnnpack_0=out)
        print(name, out.dtype, out.shape, "nonfinite:", int(np.sum(~np.isfinite(out.astype(np.float32)))))


if __name__ == "__main__":
    main()
