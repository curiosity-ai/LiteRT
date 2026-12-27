#!/usr/bin/env python3
"""Adds upstream's Arm64 XNNPACK outputs (output_xnnpack_arm64_<i>) to the XNNPACK golden cases.

Usage (with an aarch64 Python that has ai-edge-litert and numpy, e.g. under qemu-user on x86-64):
    add_arm64_xnnpack_outputs.py <golden_dir> [name_filter]

For every case whose name starts with one of PREFIXES (or is one of NAMES), runs the model with OpResolverType.AUTO (the default CPU path:
the XNNPACK delegate with its aarch64 micro-kernels) on one thread and stores the outputs as output_xnnpack_arm64_<i>
in its .npz; the other arrays are kept unchanged. Refuses to run on anything but aarch64.

The committed arrays were recorded with the ai-edge-litert 2.5.0 manylinux aarch64 wheel (CPython 3.12) under
qemu-aarch64 8.2 with QEMU_CPU=neoverse-n1 (Armv8.2-A with dot product and fp16 arithmetic; XNNPACK picks its kernels
from those features). GoldenTests.XnnpackArm64OutputsAreBitExact compares the port with them on Arm64.
"""
import glob
import os
import platform
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
from ai_edge_litert import interpreter as litert

PREFIXES = ("xnn_f32_", "xnn_q8_", "xnn_qd8_", "xnn_qb4w_", "avg_pool_xnn_")
# Quantized cases whose default mode follows XNNPACK (GoldenTests.XnnQuantizedCases).
NAMES = ("q_mean_spatial", "q_add_mul_mean", "q_leaky_relu", "q_transpose_conv", "q_uint8_ops",
         # Hybrid BATCH_MATMULs, which the delegate runs dynamically quantized (KleidiAI's qp8 on aarch64).
         "exact_f32_hybrid_batch_matmul", "q_batch_matmul_mixed",
         # Float BATCH_MATMUL (XNNPACK's f32 batch matrix multiply).
         "batch_matmul", "batch_matmul_adj", "batch_matmul_adj_x", "batch_matmul_adj_y_small_m",
         "batch_matmul_adj_y_small_m_bcast", "batch_matmul_const_rhs", "batch_matmul_rank2", "exact_f32_batch_matmul",
         "exact_f32_batch_matmul_adj_y")


def run(model_path, inputs, invokes):
    interp = litert.Interpreter(model_path=model_path, experimental_op_resolver_type=litert.OpResolverType.AUTO,
                                num_threads=1)
    for d, x in zip(interp.get_input_details(), inputs):
        if list(d["shape"]) != list(x.shape):
            interp.resize_tensor_input(d["index"], x.shape)
    interp.allocate_tensors()
    for d, x in zip(interp.get_input_details(), inputs):
        interp.set_tensor(d["index"], x.astype(d["dtype"]))
    for _ in range(invokes):
        interp.invoke()
    return [interp.get_tensor(d["index"]) for d in interp.get_output_details()]


def main():
    if platform.machine() not in ("aarch64", "arm64"):
        sys.exit(f"needs an aarch64 Python (this is {platform.machine()})")
    out_dir = sys.argv[1]
    filt = sys.argv[2] if len(sys.argv) > 2 else ""
    for npz_path in sorted(glob.glob(os.path.join(out_dir, "*.npz"))):
        name = os.path.basename(npz_path)[:-4]
        if not (name.startswith(PREFIXES) or name in NAMES) or filt not in name:
            continue
        with np.load(npz_path) as z:
            arrays = {k: z[k] for k in z.files}
        inputs = [arrays[f"input_{i}"] for i in range(sum(1 for k in arrays if k.startswith("input_")))]
        invokes = int(arrays["invokes"]) if "invokes" in arrays else 1
        try:
            ys = run(os.path.join(out_dir, name + ".tflite"), inputs, invokes)
        except Exception as e:  # noqa: BLE001 - report and skip cases XNNPACK cannot run
            print(f"{name}: skipped ({e})")
            continue
        for i, y in enumerate(ys):
            arrays[f"output_xnnpack_arm64_{i}"] = y
        np.savez(npz_path, **arrays)
        same = [bool(f"output_xnnpack_{i}" in arrays and arrays[f"output_xnnpack_{i}"].tobytes() == y.tobytes())
                for i, y in enumerate(ys)]
        print(f"{name}: recorded; equal to the x86 recording: {same}")


if __name__ == "__main__":
    main()
