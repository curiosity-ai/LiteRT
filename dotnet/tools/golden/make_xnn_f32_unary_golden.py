#!/usr/bin/env python3
"""Float unary / softmax goldens with XNNPACK outputs, for the port's default (XNNPACK-arithmetic) kernels.

Usage: make_xnn_f32_unary_golden.py <golden_dir>   (venv with tensorflow-cpu, ai-edge-litert, numpy)

Writes xnn_f32_<op>_<case>.tflite / .npz with input_0, output_0 (builtin kernels) and output_xnnpack_0
(OpResolverType.AUTO, upstream's default CPU path, which delegates these ops to XNNPACK's micro-kernels:
reduce_mean / reduce_sum of mul(x, x) as reduce_*_squared (rsum2), rational approximations for GELU / approximate GELU / EXP / LOG / SIN / COS, exp-based LOGISTIC / ELU, rsqrt +
Newton-Raphson RSQRT / SQRT, HARD_SWISH as x * clamp(x / 6 + 1/2, 0, 1), and softmax as rmax +
raddstoreexpminusmax + multiplication by 1 / sum). Sizes are odd so the SIMD tails are exercised.
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf
from ai_edge_litert import interpreter as litert

rng = np.random.default_rng(20261225)


def mix(n, scale, extra=(), lo=None, hi=None, positive=False):
    """n values: special points, a dense sweep over [lo, hi] and random normals * scale."""
    extra = np.asarray(extra, np.float32)
    lo = -4 * scale if lo is None else lo
    hi = 4 * scale if hi is None else hi
    sweep = np.linspace(lo, hi, (n - len(extra)) // 2, dtype=np.float32)
    rand = (rng.standard_normal(n - len(extra) - len(sweep)) * scale).astype(np.float32)
    x = np.concatenate([extra, sweep, rand]).astype(np.float32)
    if positive:
        x = np.abs(x)
    rng.shuffle(x)
    return x


def logspace_pos(n, lo_exp, hi_exp, extra=()):
    """Positive values spread over [10^lo_exp, 10^hi_exp] plus extras."""
    extra = np.asarray(extra, np.float32)
    x = np.concatenate([extra, (10.0 ** rng.uniform(lo_exp, hi_exp, n - len(extra))).astype(np.float32)])
    rng.shuffle(x)
    return x.astype(np.float32)


def unary(op, x, shape):
    @tf.function(input_signature=[tf.TensorSpec(shape, tf.float32)])
    def f(t):
        return op(t)
    return f, x.reshape(shape)


# Subnormals and values next to FLT_MIN: XNNPACK runs with FTZ / DAZ.
DEN = [1e-40, -1e-40, 1.4e-45, -1.4e-45, -3e-39, 1.5e-38, -1.5e-38, 2.3e-38, -2.3e-38]
GELU_EXTRA = DEN + [0.0, -0.0, 5.1638283730, -5.1638283730, 5.1158981323, -5.1158981323, 4.84974098, -4.84974098,
              4.86115026, -4.86115026, 6.0, -6.0, 10.0, -10.0, 100.0, -100.0, 1e-20, -1e-20, 1e-3, -1e-3]
EXP_EXTRA = DEN + [0.0, -0.0, 88.0, 88.7, 88.72, 89.0, 100.0, -87.0, -87.4, -88.0, -103.0, -104.0, -110.0, -200.0,
             1e-8, -1e-8, 0.5 * np.log(2.0), -0.5 * np.log(2.0), np.log(2.0), 1.0, -1.0]
SIG_EXTRA = DEN + [0.0, -0.0, 87.0, -87.0, -87.4, -88.0, -103.0, -104.0, 120.0, -120.0, 16.0, -16.0, 1e-8, -1e-8]
ELU_EXTRA = DEN + [0.0, -0.0, -17.328680, -17.33, -20.0, -100.0, 1e-8, -1e-8, -0.5 * np.log(2.0), 3.0, 50.0]
TRIG_EXTRA = DEN + [0.0, -0.0, np.pi, -np.pi, np.pi / 2, -np.pi / 2, 2 * np.pi, 100.0, -100.0, 1000.0, -1000.0, 12345.6,
              -12345.6, 1e5, 1e-8, -1e-8]
POS_EXTRA = [1e-40, 1.4e-45, 3e-39, 1.5e-38, 1.0, 2.0, 4.0, 0.5, 0.25, 1.4142135, 0.70710677, 1e-30, 1e30, 3.4e38, 1.17549435e-38]
HSWISH_EXTRA = DEN + [0.0, -0.0, 3.0, -3.0, 2.9999998, -2.9999998, 3.0000002, -3.0000002, 6.0, -6.0, 1e-8, -1e-8, 100.0,
                -100.0]


def softmax(shape, scale, extra_rows=0):
    x = (rng.standard_normal(shape) * scale).astype(np.float32)
    if extra_rows:
        x.reshape(-1, shape[-1])[0, :] = -100.0  # all-equal row
        x.reshape(-1, shape[-1])[0, 0] = 0.0
        # Row 1: exp(x - max) around the denormal cutoff (-87.34) and FLT_MIN, plus subnormal inputs.
        r = x.reshape(-1, shape[-1])[1]
        r[:] = np.linspace(-87.45, -87.2, r.size, dtype=np.float32)
        r[0] = 0.0
        r[1:7] = [1e-40, -1e-40, -3e-39, 1.5e-38, -87.3365, -87.33]
    return unary(tf.nn.softmax, x, shape)


def layer_norm(t):
    mu = tf.reduce_mean(t, axis=-1, keepdims=True)
    d = t - mu
    var = tf.reduce_mean(tf.math.squared_difference(t, mu), axis=-1, keepdims=True)
    return d * tf.math.rsqrt(var + 1e-5)


def leaky(alpha):
    return lambda t: tf.nn.leaky_relu(t, alpha)


CASES = {
    "gelu_1003": unary(lambda t: tf.nn.gelu(t, approximate=False), mix(1003, 2.0, GELU_EXTRA, -7, 7), (1, 1003)),
    "gelu_2x37": unary(lambda t: tf.nn.gelu(t, approximate=False), mix(74, 3.0, GELU_EXTRA), (2, 37)),
    "gelu_approx_1003": unary(lambda t: tf.nn.gelu(t, approximate=True), mix(1003, 2.0, GELU_EXTRA, -7, 7), (1, 1003)),
    "gelu_approx_2x37": unary(lambda t: tf.nn.gelu(t, approximate=True), mix(74, 3.0, GELU_EXTRA), (2, 37)),
    "logistic_1003": unary(tf.math.sigmoid, mix(1003, 6.0, SIG_EXTRA, -30, 30), (1, 1003)),
    "logistic_big_3x37": unary(tf.math.sigmoid, mix(111, 40.0, SIG_EXTRA, -110, 110), (3, 37)),
    "softmax_5x1003": softmax((5, 1003), 3.0, extra_rows=1),
    "softmax_7x37": softmax((7, 37), 8.0),
    "softmax_3x8": softmax((3, 8), 1.0),
    "softmax_4x3x77": softmax((4, 3, 77), 2.0),
    "exp_1003": unary(tf.math.exp, mix(1003, 10.0, EXP_EXTRA, -100, 95), (1, 1003)),
    "exp_2x37": unary(tf.math.exp, mix(74, 2.0, EXP_EXTRA), (2, 37)),
    "rsqrt_1003": unary(tf.math.rsqrt, logspace_pos(1003, -37, 38, POS_EXTRA), (1, 1003)),
    "rsqrt_2x37": unary(tf.math.rsqrt, mix(74, 3.0, POS_EXTRA, 0.01, 10, positive=True) + np.float32(1e-3), (2, 37)),
    "sqrt_1003": unary(tf.math.sqrt, logspace_pos(1003, -37, 38, POS_EXTRA + [0.0]), (1, 1003)),
    "sqrt_2x37": unary(tf.math.sqrt, mix(74, 3.0, POS_EXTRA + [0.0], 0, 10, positive=True), (2, 37)),
    "log_1003": unary(tf.math.log, logspace_pos(1003, -37, 38, POS_EXTRA), (1, 1003)),
    "log_2x37": unary(tf.math.log, mix(74, 1.0, POS_EXTRA, 0.01, 3, positive=True) + np.float32(1e-4), (2, 37)),
    "sin_1003": unary(tf.math.sin, mix(1003, 5.0, TRIG_EXTRA, -40, 40), (1, 1003)),
    "sin_2x37": unary(tf.math.sin, mix(74, 300.0, TRIG_EXTRA), (2, 37)),
    "cos_1003": unary(tf.math.cos, mix(1003, 5.0, TRIG_EXTRA, -40, 40), (1, 1003)),
    "cos_2x37": unary(tf.math.cos, mix(74, 300.0, TRIG_EXTRA), (2, 37)),
    "elu_1003": unary(tf.nn.elu, mix(1003, 4.0, ELU_EXTRA, -25, 10), (1, 1003)),
    "elu_2x37": unary(tf.nn.elu, mix(74, 1.0, ELU_EXTRA), (2, 37)),
    "hard_swish_1003": unary(lambda t: t * tf.nn.relu6(t + 3.0) * (1.0 / 6.0), mix(1003, 3.0, HSWISH_EXTRA, -8, 8),
                             (1, 1003)),
    "hard_swish_2x37": unary(lambda t: t * tf.nn.relu6(t + 3.0) * (1.0 / 6.0), mix(74, 3.0, HSWISH_EXTRA), (2, 37)),
    "leaky_relu_1003": unary(leaky(0.2), mix(1003, 3.0, DEN + [0.0, -0.0, 1e-30, -1e-30]), (1, 1003)),
    "leaky_relu_2x37": unary(leaky(0.01), mix(74, 3.0, [0.0, -0.0]), (2, 37)),
    # XNNPACK rewrites mul(x, x) -> sqr(x) and reduce_mean / reduce_sum(sqr(x)) -> reduce_*_squared(x) (f32 rsum2).
    "mean_squared_5x1003": unary(lambda t: tf.reduce_mean(t * t, axis=-1, keepdims=True), mix(5015, 3.0), (5, 1003)),
    "mean_squared_7x37": unary(lambda t: tf.reduce_mean(t * t, axis=-1), mix(259, 3.0), (7, 37)),
    "sum_squared_3x77": unary(lambda t: tf.reduce_sum(t * t, axis=-1), mix(231, 3.0), (3, 77)),
    "mean_squared_shared_4x96": unary(lambda t: tf.reduce_mean(t * t, axis=-1, keepdims=True) + t * t, mix(384, 2.0), (4, 96)),
    "rms_norm_6x512": unary(lambda t: t * tf.math.rsqrt(tf.reduce_mean(t * t, axis=-1, keepdims=True) + 1e-6),
                            mix(3072, 3.0), (6, 512)),
    "mean_7x1003": unary(lambda t: tf.reduce_mean(t, axis=-1, keepdims=True), mix(7021, 3.0), (7, 1003)),
    # reduce_mean(squared_difference(x, mu)) -> reduce_mean_squared(sub(x, mu)) when sub(x, mu) exists (layer norm).
    "layer_norm_5x768": unary(layer_norm, mix(3840, 3.0), (5, 768)),
    "variance_no_sub_4x101": unary(lambda t: tf.reduce_mean(tf.math.squared_difference(t, tf.reduce_mean(t, -1, keepdims=True)),
                                                              -1, keepdims=True), mix(404, 3.0), (4, 101)),
}


def run(model, x, resolver):
    it = litert.Interpreter(model_content=model, experimental_op_resolver_type=resolver)
    it.allocate_tensors()
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    return it.get_tensor(it.get_output_details()[0]["index"])


def main():
    out = sys.argv[1]
    only = set(sys.argv[2:])
    for name, (f, x) in CASES.items():
        if only and name not in only:
            continue
        model = tf.lite.TFLiteConverter.from_concrete_functions([f.get_concrete_function()]).convert()
        builtin = run(model, x, litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        xnn = run(model, x, litert.OpResolverType.AUTO)
        base = os.path.join(out, f"xnn_f32_{name}")
        with open(base + ".tflite", "wb") as fh:
            fh.write(model)
        np.savez(base + ".npz", input_0=x, output_0=builtin, output_xnnpack_0=xnn)
        diff = builtin.view(np.int32) != xnn.view(np.int32)
        print(name, "differs from builtin:", int(diff.sum()), "of", xnn.size)


if __name__ == "__main__":
    main()
