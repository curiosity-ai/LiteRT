#!/usr/bin/env python3
"""Adds upstream XNNPACK outputs (OpResolverType.AUTO, the default CPU path) to quantized golden cases.

Usage: add_xnnpack_outputs.py <golden_dir> [name_filter]

For every quantized case (name prefix "q_"), dynamic-range case (XNNPACK runs their fully connected layers
dynamically quantized, which the port reproduces by default) and float BATCH_MATMUL case (PATTERNS below), runs the model with the
default delegates enabled and stores the outputs as output_xnnpack_<i> in its .npz (existing arrays are
kept unchanged). The C# port's default fp32 requantization uses XNNPACK's arithmetic, so its golden test
compares against these too.
"""
import glob
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
from ai_edge_litert import interpreter as litert


def run(model_path, inputs, invokes):
    interp = litert.Interpreter(model_path=model_path, experimental_op_resolver_type=litert.OpResolverType.AUTO)
    for d, x in zip(interp.get_input_details(), inputs):
        if list(d["shape"]) != list(x.shape):
            interp.resize_tensor_input(d["index"], x.shape)
    interp.allocate_tensors()
    for d, x in zip(interp.get_input_details(), inputs):
        interp.set_tensor(d["index"], x.astype(d["dtype"]))
    for _ in range(invokes):
        interp.invoke()
    return [interp.get_tensor(d["index"]) for d in interp.get_output_details()]


PATTERNS = ["q_*.npz", "hybrid_*.npz", "fc_int4_*.npz", "sparse_fc_hybrid.npz", "lstm_hybrid_*.npz",
            # Float BATCH_MATMUL, which the default mode runs in XNNPACK's batch matrix multiply order.
            "batch_matmul*.npz", "exact_f32_batch_matmul*.npz"]


def main():
    out_dir = sys.argv[1]
    filt = sys.argv[2] if len(sys.argv) > 2 else ""
    for npz_path in sorted(p for pattern in PATTERNS for p in glob.glob(os.path.join(out_dir, pattern))):
        name = os.path.basename(npz_path)[:-4]
        if filt not in name:
            continue
        with np.load(npz_path) as z:
            arrays = {k: z[k] for k in z.files}
        outs = sorted(k for k in arrays if k.startswith("output_") and k[7:].isdigit())
        if not outs or not all(arrays[k].dtype.kind in "iuf" for k in outs):
            continue
        inputs = [arrays[f"input_{i}"] for i in range(sum(1 for k in arrays if k.startswith("input_")))]
        invokes = int(arrays["invokes"]) if "invokes" in arrays else 1
        try:
            ys = run(os.path.join(out_dir, name + ".tflite"), inputs, invokes)
        except Exception as e:  # noqa: BLE001 - report and skip cases XNNPACK cannot run
            print(f"{name}: skipped ({e})")
            continue
        for i, y in enumerate(ys):
            arrays[f"output_xnnpack_{i}"] = y
        np.savez(npz_path, **arrays)
        diffs = [float(np.max(np.abs(y.astype(np.float64) - arrays[f"output_{i}"].astype(np.float64)))) if y.size else 0
                 for i, y in enumerate(ys)]
        print(f"{name}: max |xnnpack - reference| = {diffs}")


if __name__ == "__main__":
    main()
