#!/usr/bin/env python3
"""Float FULLY_CONNECTED / CONV_2D / DEPTHWISE_CONV_2D goldens with XNNPACK outputs, for the port's default (XNNPACK-order) GEMM.

Usage: make_xnn_f32_gemm_golden.py <golden_dir>   (venv with tensorflow-cpu, ai-edge-litert, numpy)

Writes xnn_f32_<cfg>.tflite / .npz with input_0, output_0 (builtin kernels) and output_xnnpack_0
(OpResolverType.AUTO, upstream's default CPU path). XNNPACK's f32 GEMM / IGEMM micro-kernels run one FMA chain per
output over k in order, starting from the bias; the dwconv micro-kernels one chain over the taps (column-major) from
the bias, or grouped IGEMM (row-major taps) for depth multipliers > 1 and windows over 25 taps.
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf
from ai_edge_litert import interpreter as litert

rng = np.random.default_rng(20261224)


def fc(m, k, n, act=None):
    w = rng.standard_normal((k, n)).astype(np.float32) / np.sqrt(k)
    b = rng.standard_normal(n).astype(np.float32)

    @tf.function(input_signature=[tf.TensorSpec((m, k), tf.float32)])
    def f(x):
        y = tf.matmul(x, w) + b
        return tf.nn.relu(y) if act == "relu" else y
    return f, (m, k)


def conv(shape, kh, kw, oc, stride, pad, groups=1, act=None):
    ic = shape[3]
    w = rng.standard_normal((kh, kw, ic // groups, oc)).astype(np.float32) / np.sqrt(kh * kw * ic)
    b = rng.standard_normal(oc).astype(np.float32)

    @tf.function(input_signature=[tf.TensorSpec(shape, tf.float32)])
    def f(x):
        y = tf.nn.conv2d(x, w, stride, pad) + b
        return tf.nn.relu6(y) if act == "relu6" else y
    return f, shape


def dw(shape, kh, kw, stride, pad, mult=1, dilation=1, act=None):
    ic = shape[3]
    w = (rng.standard_normal((kh, kw, ic, mult)) / np.sqrt(kh * kw)).astype(np.float32)
    b = rng.standard_normal(ic * mult).astype(np.float32)

    @tf.function(input_signature=[tf.TensorSpec(shape, tf.float32)])
    def f(x):
        y = tf.nn.depthwise_conv2d(x, w, [1, stride, stride, 1], pad, dilations=[dilation, dilation]) + b
        return tf.nn.relu6(y) if act == "relu6" else y
    return f, shape


def unary(op, shape, scale):
    @tf.function(input_signature=[tf.TensorSpec(shape, tf.float32)])
    def f(x):
        return op(x)
    return f, shape, scale


CASES = {
    "fc_m1_k200_n33": fc(1, 200, 33),
    "fc_m3_k40_n24": fc(3, 40, 24),
    "fc_m5_k64_n40_relu": fc(5, 64, 40, "relu"),
    "fc_m9_k96_n8": fc(9, 96, 8),
    "fc_m17_k128_n70": fc(17, 128, 70),
    "fc_m40_k48_n16": fc(40, 48, 16),
    "conv1x1_c16_oc40": conv((1, 9, 9, 16), 1, 1, 40, 1, "VALID"),
    "conv3x3_same_c8_oc24": conv((1, 10, 10, 8), 3, 3, 24, 1, "SAME"),
    "conv3x3_s2_c12_oc33_relu6": conv((2, 11, 9, 12), 3, 3, 33, 2, "SAME", act="relu6"),
    "conv5x5_valid_c4_oc16": conv((1, 12, 12, 4), 5, 5, 16, 1, "VALID"),
    "dw3x3_same_c32_relu6": dw((1, 13, 11, 32), 3, 3, 1, "SAME", act="relu6"),
    "dw3x3_s2_c20": dw((2, 12, 12, 20), 3, 3, 2, "SAME"),
    "dw5x5_same_c24": dw((1, 10, 10, 24), 5, 5, 1, "SAME"),
    "dw7x7_same_c16_igemm": dw((1, 11, 11, 16), 7, 7, 1, "SAME"),
    "dw3x3_mult2_c8": dw((1, 9, 9, 8), 3, 3, 1, "SAME", mult=2),
    "dw1x1_c40": dw((1, 6, 6, 40), 1, 1, 1, "VALID"),
    "dw3x3_dil2_c12": dw((1, 12, 12, 12), 3, 3, 1, "SAME", dilation=2),
    "dw2x2_valid_c7": dw((1, 9, 9, 7), 2, 2, 1, "VALID"),
    "tanh_1003": unary(tf.math.tanh, (1, 1003), 4.0),
    "tanh_big_2x37": unary(tf.math.tanh, (2, 37), 12.0),
}


def run(model, x, resolver):
    it = litert.Interpreter(model_content=model, experimental_op_resolver_type=resolver)
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    return it.get_tensor(it.get_output_details()[0]["index"])


def main():
    out = sys.argv[1]
    for name, case in CASES.items():
        f, shape = case[0], case[1]
        scale = case[2] if len(case) > 2 else 1.0
        model = tf.lite.TFLiteConverter.from_concrete_functions([f.get_concrete_function()]).convert()
        x = (rng.standard_normal(shape) * scale).astype(np.float32)
        builtin = run(model, x, litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        xnn = run(model, x, litert.OpResolverType.AUTO)
        base = os.path.join(out, f"xnn_f32_{name}")
        with open(base + ".tflite", "wb") as fh:
            fh.write(model)
        np.savez(base + ".npz", input_0=x, output_0=builtin, output_xnnpack_0=xnn)
        print(name, "differs from builtin:", int((builtin != xnn).sum()), "of", xnn.size)


if __name__ == "__main__":
    main()
