#!/usr/bin/env python3
"""Edited copies of upstream's test models for the ports of litert/core/model/model_file_test.cc's signature cases
(ReverseSignature, RejectsInvalidSignatureTensorIndex, ...), which edit the unpacked flatbuffer in memory, and of
the dynamic-shape layouts of model_load.cc (a shape signature without has_rank).

Usage: make_signature_test_models.py <repo root> <out dir>   (venv with ai-edge-litert, flatbuffers)
"""
import os
import sys

import flatbuffers
from ai_edge_litert import schema_py_generated as fb


def load(path):
    with open(path, "rb") as f:
        buf = f.read()
    return fb.ModelT.InitFromPackedBuf(buf, 0)


def save(model, path):
    b = flatbuffers.Builder(1024)
    b.Finish(model.Pack(b), file_identifier=b"TFL3")
    with open(path, "wb") as f:
        f.write(b.Output())


def main():
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    testdata = os.path.join(root, "litert", "test", "testdata")
    reverse = os.path.join(testdata, "reverse_signature_model.tflite")

    # RejectsInvalidSignatureTensorIndex: inputs[0].tensor_index = number of tensors.
    m = load(reverse)
    m.signatureDefs[0].inputs[0].tensorIndex = len(m.subgraphs[0].tensors)
    save(m, os.path.join(out, "invalid_signature_tensor_index.tflite"))

    # A signature naming a subgraph that does not exist.
    m = load(reverse)
    m.signatureDefs[0].subgraphIndex = len(m.subgraphs)
    save(m, os.path.join(out, "invalid_signature_subgraph_index.tflite"))

    # A signature with more inputs than its subgraph.
    m = load(reverse)
    extra = fb.TensorMapT()
    extra.name, extra.tensorIndex = b"z", 2
    m.signatureDefs[0].inputs.append(extra)
    save(m, os.path.join(out, "signature_more_inputs_than_subgraph.tflite"))

    # A signature listing only "x" and "prod" (and "prod" with an empty name): the other subgraph inputs / outputs
    # are named by their tensors.
    m = load(reverse)
    sd = m.signatureDefs[0]
    sd.inputs = [i for i in sd.inputs if i.name == b"x"]
    sd.outputs = [o for o in sd.outputs if o.name == b"prod"]
    sd.outputs[0].name = b""
    save(m, os.path.join(out, "partial_signature.tflite"))

    # The dynamic-shape add model with has_rank cleared: its layouts then are the shapes (1 for the dynamic dimension).
    m = load(os.path.join(testdata, "simple_add_dynamic_shape_signature.tflite"))
    for t in m.subgraphs[0].tensors:
        t.hasRank = False
    save(m, os.path.join(out, "dynamic_shape_without_rank.tflite"))


if __name__ == "__main__":
    main()
