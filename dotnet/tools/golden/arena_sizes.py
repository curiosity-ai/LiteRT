"""Records the size of upstream's (builtin kernels) non-persistent arena for every golden model.

The arena is the first aligned allocation made by Interpreter.allocate_tensors (SimpleMemoryArena::Commit
reserves required_size + kDefaultTensorAlignment). Sizes are read with an LD_PRELOAD malloc shim:

    gcc -O2 -shared -fPIC -o /tmp/arena_shim.so dotnet/tools/golden/arena_shim.c -ldl
    python dotnet/tools/golden/arena_sizes.py /tmp/arena_shim.so dotnet/tests/golden

writes dotnet/tests/golden/arena_sizes.json (single-subgraph models only).
"""
import json, os, subprocess, sys

PROBE = r'''
import os, sys
from ai_edge_litert import interpreter as I
it = I.Interpreter(model_path=sys.argv[1], num_threads=1,
                   experimental_op_resolver_type=I.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
os.write(2, b"@@BEGIN\n"); it.allocate_tensors(); os.write(2, b"@@END\n")
'''


def main(shim, golden):
    from ai_edge_litert import schema_py_generated as fb
    out = {}
    for f in sorted(os.listdir(golden)):
        if not f.endswith(".tflite"):
            continue
        path = os.path.join(golden, f)
        m = fb.Model.GetRootAsModel(open(path, "rb").read(), 0)
        if m.SubgraphsLength() != 1:
            continue
        env = dict(os.environ, ARENA_LOG_MIN="1", LD_PRELOAD=shim)
        r = subprocess.run([sys.executable, "-c", PROBE, path], env=env, capture_output=True, text=True, timeout=120)
        lines = r.stderr.splitlines()
        if "@@BEGIN" not in lines or "@@END" not in lines:
            continue
        seg = lines[lines.index("@@BEGIN") + 1:lines.index("@@END")]
        sizes = [int(l.split()[1]) for l in seg if l.startswith(("@@aligned", "@@memalign"))]
        if sizes:
            out[f[:-len(".tflite")]] = sizes[0] - 64
    json.dump(out, open(os.path.join(golden, "arena_sizes.json"), "w"), indent=1, sort_keys=True)
    print(f"{len(out)} models")


if __name__ == "__main__":
    main(*sys.argv[1:3])
