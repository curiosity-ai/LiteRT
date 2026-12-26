#!/usr/bin/env python3
"""Records expected outputs for an extra (uncommitted) golden set, for LITERT_EXTRA_GOLDEN_DIR.

Usage: record_extra_golden.py <src_dir> <dst_dir> [name_filter]

<src_dir> holds <name>.tflite models and, optionally, <name>.npz files with input_<i> arrays (other arrays in
them are ignored; missing inputs are drawn from a fixed-seed generator). <dst_dir> (new or empty) receives a
symlink to every model and an .npz with the inputs and the outputs GoldenTests expects, recorded with the same
resolvers as make_golden.py / add_xnnpack_outputs.py:

  output_<i>          quantized models (prefix "q_" or suffix "_int8"): the reference kernels (BUILTIN_REF);
                      all others: the builtin kernels (BUILTIN_WITHOUT_DEFAULT_DELEGATES)
  output_opt_<i>      quantized models: the builtin optimized kernels
  output_xnnpack_<i>  quantized and dynamic-range ("h_") models: XNNPACK (OpResolverType.AUTO)

Do not record output_<i> with OpResolverType.AUTO: GoldenTests compares exact mode against output_<i> bit for bit
(integer outputs) or at float tolerance, so XNNPACK outputs there fail every quantized model whose XNNPACK result
differs from the builtin kernels. Each run is a child process, so a resolver that crashes on a model (BUILTIN_REF
does on some) only drops that resolver's arrays (output_<i> then falls back to the builtin kernels).
"""
import glob
import os
import subprocess
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np

CHILD = r"""
import os, sys, numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from ai_edge_litert import interpreter as litert
model, resolver, io = sys.argv[1], sys.argv[2], sys.argv[3]
interp = litert.Interpreter(model_path=model, num_threads=1,
                            experimental_op_resolver_type=getattr(litert.OpResolverType, resolver))
with np.load(io + ".in.npz") as z:
    inputs = [z[f"input_{i}"] for i in range(len(z.files))]
for d, x in zip(interp.get_input_details(), inputs):
    if list(d["shape"]) != list(x.shape):
        interp.resize_tensor_input(d["index"], x.shape)
interp.allocate_tensors()
for d, x in zip(interp.get_input_details(), inputs):
    interp.set_tensor(d["index"], x)
interp.invoke()
np.savez(io + ".out.npz", *[interp.get_tensor(d["index"]) for d in interp.get_output_details()])
"""


def run(model, inputs, resolver, tmp):
    np.savez(tmp + ".in.npz", **{f"input_{i}": x for i, x in enumerate(inputs)})
    r = subprocess.run([sys.executable, "-c", CHILD, model, resolver, tmp], capture_output=True)
    if r.returncode != 0:
        print(f"  {resolver} failed (exit {r.returncode})")
        return None
    with np.load(tmp + ".out.npz") as z:
        return [z[f"arr_{i}"] for i in range(len(z.files))]


def make_inputs(model):
    from ai_edge_litert import interpreter as litert
    interp = litert.Interpreter(model_path=model)
    rng = np.random.default_rng(1)
    inputs = []
    for d in interp.get_input_details():
        t = d["dtype"]
        if np.issubdtype(t, np.floating):
            inputs.append(rng.uniform(-1, 1, d["shape"]).astype(t))
        elif t in (np.int8, np.uint8):
            inputs.append(rng.integers(np.iinfo(t).min, np.iinfo(t).max + 1, d["shape"]).astype(t))
        else:
            inputs.append(rng.integers(0, 100, d["shape"]).astype(t))
    return inputs


def main():
    src, dst = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    filt = sys.argv[3] if len(sys.argv) > 3 else ""
    os.makedirs(dst, exist_ok=True)
    tmp = os.path.join(dst, ".record_tmp")
    for model in sorted(glob.glob(os.path.join(src, "*.tflite"))):
        name = os.path.basename(model)[:-7]
        if filt not in name:
            continue
        npz = os.path.join(src, name + ".npz")
        if os.path.exists(npz):
            with np.load(npz) as z:
                inputs = [z[f"input_{i}"] for i in range(sum(k.startswith("input_") for k in z.files))]
        else:
            inputs = make_inputs(model)
        arrays = {f"input_{i}": x for i, x in enumerate(inputs)}
        quantized = name.startswith("q_") or name.endswith("_int8")
        builtin = run(model, inputs, "BUILTIN_WITHOUT_DEFAULT_DELEGATES", tmp)
        reference = run(model, inputs, "BUILTIN_REF", tmp) if quantized else None
        if reference is not None:
            arrays.update({f"output_{i}": y for i, y in enumerate(reference)})
            arrays.update({f"output_opt_{i}": y for i, y in enumerate(builtin)})
        else:
            arrays.update({f"output_{i}": y for i, y in enumerate(builtin)})
        if quantized or name.startswith("h_"):
            xnn = run(model, inputs, "AUTO", tmp)
            if xnn is not None:
                arrays.update({f"output_xnnpack_{i}": y for i, y in enumerate(xnn)})
        np.savez(os.path.join(dst, name + ".npz"), **arrays)
        link = os.path.join(dst, name + ".tflite")
        if not os.path.lexists(link):
            os.symlink(model, link)
        print(name, sorted(k for k in arrays if k.startswith("output")), flush=True)
    for ext in (".in.npz", ".out.npz"):
        if os.path.exists(tmp + ext):
            os.remove(tmp + ext)


if __name__ == "__main__":
    main()
