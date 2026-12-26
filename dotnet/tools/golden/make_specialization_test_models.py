#!/usr/bin/env python3
"""Small models for the ports of tflite/core/interpreter_builder_specialization_test.cc and of the in-memory
ComputeMagicNumberOverrides cases of litert/runtime/magic_number_utils_test.cc, which build their models with the
FlatBuffers object API or as LiteRtModelT graphs in memory.

Usage: make_specialization_test_models.py <out dir>   (venv with ai-edge-litert, numpy, flatbuffers)
"""
import os
import sys

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as fb

K_MAGIC = 131
K_OTHER_MAGIC = 257


class Builder:
    def __init__(self):
        self.model = fb.ModelT()
        self.model.version = 3
        self.model.buffers = [fb.BufferT()]
        self.model.operatorCodes = []
        self.model.subgraphs = []

    def subgraph(self):
        sg = fb.SubGraphT()
        sg.tensors, sg.inputs, sg.outputs, sg.operators = [], [], [], []
        self.model.subgraphs.append(sg)
        return sg

    def tensor(self, sg, name, ttype, shape, data=None, signature=None):
        t = fb.TensorT()
        t.name, t.type, t.shape = name, ttype, list(shape)
        if signature is not None:
            t.shapeSignature, t.hasRank = list(signature), True
        t.buffer = 0
        if data is not None:
            b = fb.BufferT()
            b.data = np.ascontiguousarray(data).tobytes()
            self.model.buffers.append(b)
            t.buffer = len(self.model.buffers) - 1
        sg.tensors.append(t)
        return len(sg.tensors) - 1

    def code(self, builtin):
        for i, c in enumerate(self.model.operatorCodes):
            if c.builtinCode == builtin:
                return i
        c = fb.OperatorCodeT()
        c.builtinCode, c.deprecatedBuiltinCode, c.version = builtin, min(builtin, 127), 1
        self.model.operatorCodes.append(c)
        return len(self.model.operatorCodes) - 1

    def op(self, sg, builtin, inputs, outputs, options_type=None, options=None, options2_type=None, options2=None):
        o = fb.OperatorT()
        o.opcodeIndex = self.code(builtin)
        o.inputs, o.outputs = list(inputs), list(outputs)
        if options_type is not None:
            o.builtinOptionsType, o.builtinOptions = options_type, options
        if options2_type is not None:
            o.builtinOptions2Type, o.builtinOptions2 = options2_type, options2
        sg.operators.append(o)

    def reshape(self, sg, shape_tensor):
        """AddReshape: a RESHAPE of a new [2, 2] tensor to the shape given by `shape_tensor`."""
        x = self.tensor(sg, f"in{len(sg.tensors)}", fb.TensorType.FLOAT32, [2, 2])
        y = self.tensor(sg, f"out{len(sg.tensors)}", fb.TensorType.FLOAT32, [4])
        self.op(sg, fb.BuiltinOperator.RESHAPE, [x, shape_tensor], [y])

    def composite(self, sg, name, decomposition):
        c = fb.StableHLOCompositeOptionsT()
        c.name, c.decompositionSubgraphIndex, c.version = name, decomposition, 1
        self.op(sg, fb.BuiltinOperator.STABLEHLO_COMPOSITE, [], [], options2_type=fb.BuiltinOptions2.StableHLOCompositeOptions,
                options2=c)

    def build(self):
        b = flatbuffers.Builder(1024)
        b.Finish(self.model.Pack(b), file_identifier=b"TFL3")
        return bytes(b.Output())


def external_constant_add():
    """BuildExternalConstantModel: y = x + c, with c (tensor 1, [2]) in external buffer 1."""
    m = Builder()
    sg = m.subgraph()
    x = m.tensor(sg, "x", fb.TensorType.FLOAT32, [2])
    c = m.tensor(sg, "c", fb.TensorType.FLOAT32, [2])
    sg.tensors[c].externalBuffer = 1
    y = m.tensor(sg, "y", fb.TensorType.FLOAT32, [2])
    sg.inputs, sg.outputs = [x], [y]
    m.op(sg, fb.BuiltinOperator.ADD, [x, c], [y], fb.BuiltinOptions.AddOptions, fb.AddOptionsT())
    return m.build()


def shared_shape_parameter():
    m = Builder()
    sg = m.subgraph()
    shape = m.tensor(sg, "shape", fb.TensorType.INT32, [3], np.array([1, K_MAGIC, K_OTHER_MAGIC], np.int32))
    m.reshape(sg, shape)
    m.reshape(sg, shape)
    return m.build()


def int_shape(values, dtype):
    m = Builder()
    sg = m.subgraph()
    ttype = fb.TensorType.INT64 if dtype == np.int64 else fb.TensorType.INT32
    shape = m.tensor(sg, "shape", ttype, [len(values)], np.array(values, dtype))
    m.reshape(sg, shape)
    return m.build()


def dynamic_dimension():
    m = Builder()
    sg = m.subgraph()
    m.tensor(sg, "dynamic", fb.TensorType.FLOAT32, [1, K_MAGIC], signature=[-1, K_MAGIC])
    m.tensor(sg, "fixed", fb.TensorType.FLOAT32, [1, K_MAGIC])
    return m.build()


def unloaded_external_constant():
    m = Builder()
    sg = m.subgraph()
    c = m.tensor(sg, "constant", fb.TensorType.FLOAT32, [K_MAGIC])
    sg.tensors[c].externalBuffer = 1
    return m.build()


def single_tensor():
    m = Builder()
    sg = m.subgraph()
    m.tensor(sg, "t", fb.TensorType.FLOAT32, [131])
    return m.build()


def decomposition(kind):
    """DecompositionTest: subgraph 0 has an odml.rms_norm composite whose decomposition is subgraph 1."""
    m = Builder()
    main = m.subgraph()
    dec = m.subgraph()
    m.composite(main, "odml.rms_norm", 1)
    if kind == "activation":
        m.tensor(dec, "activation", fb.TensorType.FLOAT32, [1, K_MAGIC])
    elif kind == "constant":
        m.tensor(dec, "constant", fb.TensorType.FLOAT32, [K_MAGIC], np.zeros(K_MAGIC, np.float32))
    else:
        shape = m.tensor(dec, "shape", fb.TensorType.INT32, [2], np.array([1, K_MAGIC], np.int32))
        m.reshape(dec, shape)
    return m.build()


MODELS = {
    "external_constant_add": external_constant_add,
    "overrides_shared_shape_parameter": shared_shape_parameter,
    "overrides_negative_multiples": lambda: int_shape([-1, -K_MAGIC, -3 * K_MAGIC], np.int64),
    "overrides_int64_pos": lambda: int_shape([2 * K_MAGIC], np.int64),
    "overrides_int64_neg": lambda: int_shape([-2 * K_MAGIC], np.int64),
    "overrides_int32_pos": lambda: int_shape([2 * K_MAGIC], np.int32),
    "overrides_int32_neg": lambda: int_shape([-2 * K_MAGIC], np.int32),
    "overrides_dynamic_dimension": dynamic_dimension,
    "overrides_unloaded_external_constant": unloaded_external_constant,
    "overrides_no_replacements": single_tensor,
    "decomposition_activation": lambda: decomposition("activation"),
    "decomposition_constant": lambda: decomposition("constant"),
    "decomposition_shape_parameter": lambda: decomposition("shape"),
}


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for name, build in MODELS.items():
        with open(os.path.join(out, name + ".tflite"), "wb") as f:
            f.write(build())
        print(name)


if __name__ == "__main__":
    main()
