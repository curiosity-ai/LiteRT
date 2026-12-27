#!/usr/bin/env python3
"""Float AVERAGE_POOL_2D goldens covering XNNPACK's code paths (single-pass and multi-pass 9p microkernel, TF SAME
pixelwise divisors, the separable horizontal / vertical decomposition, fused activations).

Usage: make_xnn_avgpool_golden.py <golden_dir>   (venv with tensorflow-cpu, ai-edge-litert, numpy)

Writes avg_pool_xnn_<cfg>.tflite / .npz with input_0, output_0 (builtin kernels, as every golden case) and
output_xnnpack_0 (OpResolverType.AUTO = upstream's default CPU path). The C# port's default mode must match
output_xnnpack_0 bit for bit.
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf
from ai_edge_litert import interpreter as litert

# (name, kernel, stride, padding, input shape, activation)
CASES = [
    ("k2s2_valid", 2, 2, "VALID", (1, 8, 8, 16), None),
    ("k3s1_same", 3, 1, "SAME", (1, 7, 7, 8), None),
    ("k3s2_valid", 3, 2, "VALID", (1, 9, 9, 8), None),
    ("k4s1_same", 4, 1, "SAME", (1, 9, 9, 4), None),
    ("k4s4_valid", 4, 4, "VALID", (1, 8, 8, 8), None),
    ("k5s1_same_split", 5, 1, "SAME", (1, 9, 9, 20), None),
    ("k5s1_valid", 5, 1, "VALID", (1, 9, 9, 4), None),
    ("k5s1_valid_split", 5, 1, "VALID", (2, 20, 20, 3), None),
    ("k6s2_same_split", 6, 2, "SAME", (1, 11, 11, 4), None),
    ("k7s1_same_relu6", 7, 1, "SAME", (1, 9, 9, 33), "relu6"),
    ("k7s7_global", 7, 7, "VALID", (2, 7, 7, 32), None),
    ("k7s2_same_split", 7, 2, "SAME", (1, 15, 13, 4), "relu"),
    ("k12s12_global", 12, 12, "VALID", (1, 12, 12, 17), None),
]


def build(k, s, pad, shape, act):
    @tf.function(input_signature=[tf.TensorSpec(shape, tf.float32)])
    def f(x):
        y = tf.nn.avg_pool2d(x, k, s, pad)
        if act == "relu":
            y = tf.nn.relu(y)
        elif act == "relu6":
            y = tf.nn.relu6(y)
        return y
    return tf.lite.TFLiteConverter.from_concrete_functions([f.get_concrete_function()]).convert()


def run(model, x, resolver):
    it = litert.Interpreter(model_content=model, experimental_op_resolver_type=resolver)
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    return it.get_tensor(it.get_output_details()[0]["index"])


def main():
    out = sys.argv[1]
    rng = np.random.default_rng(20261223)
    for name, k, s, pad, shape, act in CASES:
        model = build(k, s, pad, shape, act)
        x = (rng.standard_normal(shape) * 3).astype(np.float32)
        builtin = run(model, x, litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        xnn = run(model, x, litert.OpResolverType.AUTO)
        base = os.path.join(out, f"avg_pool_xnn_{name}")
        with open(base + ".tflite", "wb") as fh:
            fh.write(model)
        np.savez(base + ".npz", input_0=x, output_0=builtin, output_xnnpack_0=xnn)
        print(name, "builtin==xnnpack:", np.array_equal(builtin, xnn))


if __name__ == "__main__":
    main()
