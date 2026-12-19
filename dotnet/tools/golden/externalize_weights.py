"""Rewrites a .tflite so that its constant buffers live in an external weight file (schema v3d ExternalBuffer).

    python dotnet/tools/golden/externalize_weights.py in.tflite out.tflite [min_bytes]

Every buffer with at least `min_bytes` of data (default 64) is appended to `<out>.weights` (64-byte aligned) and
replaced by an ExternalBuffer entry; tensors that used it get `external_buffer = id` and buffer 0 (empty). The
weights file is referenced by its file name, relative to the model's directory, like upstream's weight loader.
The model computes exactly what the input model computes, so the input model's golden outputs still apply.
"""
import os, sys
import flatbuffers
from ai_edge_litert import schema_py_generated as fb


def main(src, dst, min_bytes=64):
    m = fb.ModelT.InitFromObj(fb.Model.GetRootAsModel(open(src, "rb").read(), 0))
    weights_name = os.path.basename(dst) + ".weights"
    blob = bytearray()
    ext, remap = [], {}
    for bi, b in enumerate(m.buffers):
        data = bytes(b.data) if b.data is not None else b""
        if len(data) < min_bytes:
            continue
        blob.extend(b"\0" * (-len(blob) % 64))
        e = fb.ExternalBufferT()
        e.id, e.group, e.offset, e.length = len(ext) + 1, 0, len(blob), len(data)
        blob.extend(data)
        ext.append(e)
        remap[bi] = e.id
        b.data = None
    for sg in m.subgraphs:
        for t in sg.tensors:
            if t.buffer in remap:
                t.externalBuffer = remap[t.buffer]
                t.buffer = 0
    g = fb.ExternalBufferGroupT()
    g.name = weights_name
    m.externalBufferGroups, m.externalBuffers = [g], ext
    builder = flatbuffers.Builder(1024)
    builder.Finish(m.Pack(builder), file_identifier=b"TFL3")
    open(dst, "wb").write(builder.Output())
    open(os.path.join(os.path.dirname(dst) or ".", weights_name), "wb").write(blob)
    print(f"{len(ext)} external buffers, {len(blob)} bytes -> {weights_name}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(a) for a in sys.argv[3:4]))
