#!/usr/bin/env python3
"""Model metadata goldens: hand-built models whose metadata entries exercise model_load.cc's metadata unpacking.

Usage: make_metadata_golden.py <golden_dir>   (venv with ai-edge-litert, numpy, flatbuffers)

Writes <golden_dir>/metadata/<name>.tflite and metadata/metadata.json: for each model, what upstream's LiteRT model
(the wheel's litert_model, the same LiteRtModelT that litert::Model wraps) reports: the sorted metadata keys and the
hex of each key's value, or the load error. Cases: entries in the flatbuffer and appended after it (Buffer.offset /
size), a duplicate key (PushMetadata keeps the first), an entry without a name (key ""), an empty buffer, a non-ASCII
key; a buffer index out of range and an appended range beyond the file (both refuse the model); and a few
converter-made goldens.
"""
import json
import os
import sys

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as fb
from ai_edge_litert.litert_model import litert_model as lm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hand_model import HandModel  # noqa: E402


def model_with(entries, appended=b"", appended_offset_fixup=None):
    """entries: list of (name or None, ("data", bytes) | ("append", offset_in_appended, size) | ("index", i))."""
    m = HandModel()
    x = m.input("x", [2, 3], np.float32)
    y = m.tensor("y", [2, 3], np.float32)
    m.op("RELU", [x], [y])
    m.output(y)
    model = fb.ModelT.InitFromPackedBuf(m.build(), 0)
    metas = []
    appended_bufs = []
    for name, src in entries:
        md = fb.MetadataT()
        md.name = name
        if src[0] == "index":
            md.buffer = src[1]
        else:
            buf = fb.BufferT()
            if src[0] == "data":
                buf.data = list(src[1]) if src[1] else None
            else:
                appended_bufs.append((buf, src[1], src[2]))
                buf.offset, buf.size = 1, src[2]  # placeholder, fixed below once the flatbuffer size is known
            md.buffer = len(model.buffers)
            model.buffers.append(buf)
        metas.append(md)
    model.metadata = metas

    def pack():
        b = flatbuffers.Builder(1024)
        b.Finish(model.Pack(b), file_identifier=b"TFL3")
        return bytes(b.Output())

    data = pack()
    if appended_bufs:
        # The offsets change the flatbuffer's size only if their encoding grows; iterate to a fixed point.
        for _ in range(4):
            base = (len(data) + 15) // 16 * 16
            for buf, off, _size in appended_bufs:
                buf.offset = base + off
            new = pack()
            if len(new) == len(data):
                data = new
                break
            data = new
        base = (len(data) + 15) // 16 * 16
        assert all(buf.offset == base + off for buf, off, _ in appended_bufs)
        data = data + b"\0" * (base - len(data)) + appended
    return data


def describe(data):
    try:
        model = lm.Model.load_from_bytes(data)
    except Exception as e:  # noqa: BLE001 - the load error is the expected outcome for the invalid cases
        return {"error": type(e).__name__, "status": getattr(e, "status", None)}
    keys = model.metadata_keys()
    return {"keys": keys, "values": {k: model.metadata(k).hex() for k in keys}}


CASES = {
    "metadata_entries": dict(entries=[
        ("min_runtime_version", ("data", b"1.5.0\0\0\0\0\0\0\0\0\0\0\0")),
        ("binary", ("data", bytes(range(256)))),
        ("dup", ("data", b"first")),
        ("dup", ("data", b"second")),
        (None, ("data", b"nameless")),
        ("empty", ("data", b"")),
        ("ключ", ("data", "значение".encode())),
        ("appended", ("append", 0, 11)),
        ("appended_tail", ("append", 16, 5)),
    ], appended=b"hello world" + b"\0" * 5 + b"tail!"),
    "metadata_bad_buffer_index": dict(entries=[("k", ("index", 1000))]),
    "metadata_bad_appended_range": dict(entries=[("k", ("append", 0, 4096))], appended=b"short"),
}

EXISTING = ["add", "conv2d_1x1", "q_batch_matmul_int8", "while_keras_lstm_seq"]


def main():
    out = os.path.join(sys.argv[1], "metadata")
    os.makedirs(out, exist_ok=True)
    results = {}
    for name, c in CASES.items():
        data = model_with(c["entries"], c.get("appended", b""))
        with open(os.path.join(out, name + ".tflite"), "wb") as f:
            f.write(data)
        results[name] = describe(data)
        print(name, results[name])
    # Converter-made goldens (the TF converter adds min_runtime_version and CONVERSION_METADATA).
    for name in EXISTING:
        with open(os.path.join(sys.argv[1], name + ".tflite"), "rb") as f:
            results["../" + name] = describe(f.read())
    with open(os.path.join(out, "metadata.json"), "w") as f:
        json.dump(results, f, indent=1, sort_keys=True, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    main()
