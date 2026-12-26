#!/usr/bin/env python3
"""Builds small .tflite models with TensorFlow and records reference outputs produced by the
upstream LiteRT runtime (ai-edge-litert), for the C# port's golden tests.

Usage: make_golden.py <output_dir> [case_name_filter]

Each case writes <name>.tflite and <name>.npz (input_<i> / output_<i> arrays, in subgraph
input/output order). Float cases record the builtin optimized kernels with default delegates
disabled (OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES), i.e. the kernels being ported,
not XNNPACK. Quantized cases (name prefix "q_") record the reference kernels
(OpResolverType.BUILTIN_REF) as output_<i> -- the bit-exact target -- and the optimized
kernels as output_opt_<i>.
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf
from ai_edge_litert import interpreter as litert

RNG = np.random.default_rng(1234)
CASES = {}


def case(name):
    def deco(fn):
        CASES[name] = fn
        return fn
    return deco


def spec(*shape, dtype=tf.float32):
    return tf.TensorSpec(shape, dtype)


LAST_ARG_NAMES = None


def convert(fn, specs, quantize=None):
    global LAST_ARG_NAMES
    import inspect
    LAST_ARG_NAMES = list(inspect.signature(fn).parameters)[:len(specs)] if len(specs) > 1 else None
    concrete = tf.function(fn).get_concrete_function(*specs)
    conv = tf.lite.TFLiteConverter.from_concrete_functions([concrete], tf.Module())
    if quantize is not None:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = quantize
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()


def convert_keras(model, quantize=None):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if quantize is not None:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = quantize
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()


def randn(*shape, scale=1.0):
    return (RNG.standard_normal(shape) * scale).astype(np.float32)


def order_inputs(model_bytes, inputs):
    """Reorders `inputs` (given in function-argument order) into subgraph input order, using
    the signature def (signature input names are the function argument names, in order)."""
    interp = litert.Interpreter(model_content=model_bytes)
    sigs = interp._get_full_signature_list()
    if len(inputs) <= 1 or not sigs:
        return inputs
    sig = next(iter(sigs.values()))
    names = list(sig["inputs"].keys())
    if len(names) != len(inputs):
        return inputs
    by_index = {}
    for arg_pos, name in enumerate(ARG_NAMES or names):
        by_index[sig["inputs"][name]] = inputs[arg_pos]
    order = [d["index"] for d in interp.get_input_details()]
    return [by_index[i] for i in order]


ARG_NAMES = None


INVOKES = {}
# Cases recorded with another resolver: the MediaPipe custom ops only run upstream through XNNPACK (AUTO).
RESOLVERS = {}


def run_reference(model_bytes, inputs, resolver=litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES, invokes=1):
    interp = litert.Interpreter(model_content=model_bytes, experimental_op_resolver_type=resolver)
    details = interp.get_input_details()
    for d, x in zip(details, inputs):
        if list(d["shape"]) != list(x.shape):
            interp.resize_tensor_input(d["index"], x.shape)
    interp.allocate_tensors()
    details = interp.get_input_details()
    assert len(details) == len(inputs), (len(details), len(inputs))
    for d, x in zip(details, inputs):
        interp.set_tensor(d["index"], x.astype(d["dtype"]))
    for _ in range(invokes):
        interp.invoke()
    return [interp.get_tensor(d["index"]) for d in interp.get_output_details()]


def emit(out_dir, name, model_bytes, inputs, arg_names=None):
    global ARG_NAMES
    ARG_NAMES = arg_names
    inputs = order_inputs(model_bytes, inputs)
    arrays = {f"input_{i}": x for i, x in enumerate(inputs)}
    if name.startswith("q_"):
        # Quantized cases: the bit-exact target is the reference kernels (build-flag independent);
        # the optimized kernels' outputs are kept for a +-1 LSB cross-check.
        outputs = run_reference(model_bytes, inputs, litert.OpResolverType.BUILTIN_REF, invokes=INVOKES.get(name, 1))
        optimized = run_reference(model_bytes, inputs, invokes=INVOKES.get(name, 1))
        arrays.update({f"output_opt_{i}": y for i, y in enumerate(optimized)})
    else:
        outputs = run_reference(model_bytes, inputs, RESOLVERS.get(name, litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES),
                                invokes=INVOKES.get(name, 1))
    if INVOKES.get(name, 1) != 1:
        arrays["invokes"] = np.array(INVOKES[name], np.int32)
    # String tensors come back as object arrays of bytes; store them as fixed-width bytes ('|S<n>') so the
    # archive needs no pickle (the C# reader strips the NUL padding, so test strings avoid trailing NULs).
    outputs = [y.astype("S") if y.dtype == object else y for y in outputs]
    arrays = {k: (v.astype("S") if v.dtype == object else v) for k, v in arrays.items()}
    with open(os.path.join(out_dir, name + ".tflite"), "wb") as f:
        f.write(model_bytes)
    arrays.update({f"output_{i}": y for i, y in enumerate(outputs)})
    np.savez(os.path.join(out_dir, name + ".npz"), **arrays)


# ---------------------------------------------------------------- binary ops
def binary(name, op, a_shape, b_shape, dtype=tf.float32, gen=None):
    @case(name)
    def _():
        g = gen or (lambda s: randn(*s))
        a, b = g(a_shape), g(b_shape)
        if dtype != tf.float32:
            a, b = a.astype(dtype.as_numpy_dtype), b.astype(dtype.as_numpy_dtype)
        return convert(op, [spec(*a_shape, dtype=dtype), spec(*b_shape, dtype=dtype)]), [a, b]


binary("add", tf.add, (2, 3, 4, 5), (2, 3, 4, 5))
binary("add_broadcast", tf.add, (2, 3, 4, 5), (1, 1, 4, 1))
binary("add_relu6", lambda a, b: tf.nn.relu6(a + b), (4, 37), (4, 37))
binary("add_int32", tf.add, (3, 5), (5,), tf.int32, lambda s: RNG.integers(-100, 100, s))
binary("sub_broadcast", tf.subtract, (3, 1, 7), (5, 1))
binary("mul", tf.multiply, (1, 8, 8, 16), (1, 8, 8, 16))
binary("mul_scalar", lambda a, b: a * b, (5, 9), (1,))
binary("mul_int64", tf.multiply, (4, 6), (4, 6), tf.int64, lambda s: RNG.integers(-1000, 1000, s))
binary("div", tf.divide, (6, 10), (6, 10), gen=lambda s: randn(*s) + np.sign(randn(*s)) * 2)
binary("maximum", tf.maximum, (2, 33), (2, 1))
binary("minimum", tf.minimum, (2, 33), (33,))
binary("squared_difference", tf.math.squared_difference, (4, 9), (4, 9))
binary("pow", tf.pow, (3, 7), (3, 7), gen=lambda s: np.abs(randn(*s)) + 0.1)
binary("floor_div", tf.math.floordiv, (5, 6), (5, 6), gen=lambda s: randn(*s) * 10 + 0.5)
binary("floor_mod", tf.math.floormod, (5, 6), (5, 6), gen=lambda s: randn(*s) * 10 + 0.5)
binary("floor_div_int32", tf.math.floordiv, (4, 6), (4, 6), tf.int32,
       lambda s: RNG.integers(1, 50, s) * RNG.choice([-1, 1], s))


# ---------------------------------------------------------------- unary ops
def unary(name, op, shape=(3, 17), gen=None):
    @case(name)
    def _():
        x = (gen or (lambda s: randn(*s, scale=3)))(shape)
        return convert(op, [spec(*shape)]), [x]


pos = lambda s: np.abs(randn(*s)) + 0.05
unary("relu", tf.nn.relu)
unary("relu6", tf.nn.relu6, (2, 50))
unary("relu_n1_to_1", lambda x: tf.clip_by_value(x, -1.0, 1.0))
unary("logistic", tf.sigmoid, (4, 64))
unary("tanh", tf.tanh, (4, 64))
unary("hard_swish", lambda x: x * tf.nn.relu6(x + 3) / 6, (3, 40))
unary("leaky_relu", lambda x: tf.nn.leaky_relu(x, 0.2))
unary("elu", tf.nn.elu)
unary("gelu", lambda x: tf.nn.gelu(x, approximate=False), (4, 32))
unary("gelu_approx", lambda x: tf.nn.gelu(x, approximate=True), (4, 32))
unary("softmax", tf.nn.softmax, (5, 100))
unary("softmax_3d", tf.nn.softmax, (2, 3, 11))
unary("log_softmax", tf.nn.log_softmax, (5, 20))
unary("abs", tf.abs)
unary("neg", tf.negative)
unary("exp", tf.exp, gen=lambda s: randn(*s))
unary("log", tf.math.log, gen=pos)
unary("sqrt", tf.sqrt, gen=pos)
unary("rsqrt", tf.math.rsqrt, gen=pos)
unary("square", tf.square)
unary("sin", tf.sin)
unary("cos", tf.cos)
unary("floor", tf.floor)
unary("ceil", tf.math.ceil)
unary("round", tf.round, gen=lambda s: np.round(randn(*s, scale=3) * 2) / 2)
unary("sign", tf.sign)


@case("prelu")
def _():
    m = tf.keras.Sequential([tf.keras.Input((6, 6, 8), batch_size=1),
                             tf.keras.layers.PReLU(alpha_initializer=tf.keras.initializers.RandomUniform(0.1, 0.5),
                                                   shared_axes=[1, 2])])
    return convert_keras(m), [randn(1, 6, 6, 8)]


# ---------------------------------------------------------------- nn ops
@case("fully_connected")
def _():
    m = tf.keras.Sequential([tf.keras.Input((64,), batch_size=3), tf.keras.layers.Dense(40, activation="relu")])
    return convert_keras(m), [randn(3, 64)]


@case("fully_connected_keep_dims")
def _():
    m = tf.keras.Sequential([tf.keras.Input((5, 24), batch_size=2), tf.keras.layers.Dense(17)])
    return convert_keras(m), [randn(2, 5, 24)]


def conv_case(name, in_shape, filters, kernel, strides=1, padding="same", dilation=1, groups=1, act=None):
    @case(name)
    def _():
        m = tf.keras.Sequential([tf.keras.Input(in_shape[1:], batch_size=in_shape[0]),
                                 tf.keras.layers.Conv2D(filters, kernel, strides=strides, padding=padding,
                                                        dilation_rate=dilation, groups=groups, activation=act,
                                                        bias_initializer="random_normal")])
        return convert_keras(m), [randn(*in_shape)]


conv_case("conv2d_same", (1, 9, 9, 3), 8, 3)
conv_case("conv2d_valid_stride2", (2, 11, 10, 4), 6, 3, strides=2, padding="valid", act="relu")
conv_case("conv2d_1x1", (1, 7, 7, 16), 24, 1, act="relu6")
conv_case("conv2d_dilated", (1, 12, 12, 3), 5, 3, dilation=2)
conv_case("conv2d_grouped", (1, 8, 8, 8), 12, 3, groups=4)
conv_case("conv2d_groups_dw", (1, 9, 9, 6), 12, 3, strides=2, groups=6, act="relu")
conv_case("conv2d_groups_dw_7x7", (2, 10, 10, 8), 8, 7, groups=8)
conv_case("conv2d_5x5_same_stride2", (1, 15, 13, 6), 7, 5, strides=2)
conv_case("conv2d_valid_stride2_c6to5", (1, 9, 9, 6), 5, 3, strides=2, padding="valid")
conv_case("conv2d_stem_c3to16", (1, 40, 37, 3), 16, 3, strides=2, act="relu6")
conv_case("conv2d_stem_c3to13", (2, 21, 30, 3), 13, 3, strides=2)


@case("pad_then_valid_conv")
def _():
    # Explicit ZeroPadding2D before VALID stride-2 conv / depthwise (Keras EfficientNet style): the GPU delegate merges
    # the PAD into the convolution's padding.
    inp = tf.keras.Input((15, 14, 8), batch_size=1)
    x = L.ZeroPadding2D(((1, 0), (2, 1)))(inp)
    x = L.Conv2D(12, 3, strides=2, padding="valid", bias_initializer="random_normal")(x)
    x = L.ZeroPadding2D(((0, 1), (1, 1)))(x)
    x = L.DepthwiseConv2D(3, strides=2, padding="valid", bias_initializer="random_normal")(x)
    return convert_keras(tf.keras.Model(inp, x)), [randn(1, 15, 14, 8)]


def dw_case(name, in_shape, kernel, strides=1, padding="same", mult=1, dilation=1):
    @case(name)
    def _():
        m = tf.keras.Sequential([tf.keras.Input(in_shape[1:], batch_size=in_shape[0]),
                                 tf.keras.layers.DepthwiseConv2D(kernel, strides=strides, padding=padding,
                                                                 depth_multiplier=mult, dilation_rate=dilation,
                                                                 bias_initializer="random_normal")])
        return convert_keras(m), [randn(*in_shape)]


dw_case("depthwise_conv2d", (1, 10, 10, 16), 3)
dw_case("depthwise_conv2d_stride2_valid", (2, 9, 9, 12), 3, strides=2, padding="valid")
dw_case("depthwise_conv2d_mult2", (1, 8, 8, 5), 3, mult=2)
dw_case("depthwise_conv2d_dilated", (1, 12, 12, 9), 3, dilation=2)
dw_case("depthwise_conv2d_stride2_same_odd", (1, 9, 9, 16), 3, strides=2)
dw_case("depthwise_conv2d_mult2_c8", (1, 9, 9, 8), 3, mult=2)


def pool_case(name, layer, in_shape):
    @case(name)
    def _():
        m = tf.keras.Sequential([tf.keras.Input(in_shape[1:], batch_size=in_shape[0]), layer])
        return convert_keras(m), [randn(*in_shape)]


pool_case("avg_pool_same", tf.keras.layers.AveragePooling2D(3, 2, padding="same"), (1, 9, 9, 10))
pool_case("avg_pool_valid", tf.keras.layers.AveragePooling2D(2, 2, padding="valid"), (2, 8, 8, 3))
pool_case("max_pool_same", tf.keras.layers.MaxPooling2D(3, 2, padding="same"), (1, 9, 9, 10))
pool_case("max_pool_valid", tf.keras.layers.MaxPooling2D(2, 2), (1, 10, 10, 17))


# ---------------------------------------------------------------- shape / data movement
unary("reshape", lambda x: tf.reshape(x, (4, -1, 2)), (2, 4, 6))
unary("squeeze", lambda x: tf.squeeze(x, axis=[1]), (3, 1, 5))
unary("expand_dims", lambda x: tf.expand_dims(x, 1) * 2.0, (3, 5))
unary("transpose", lambda x: tf.transpose(x, (0, 3, 1, 2)), (2, 3, 4, 5))
unary("transpose_2d", lambda x: tf.transpose(x), (7, 13))
unary("mean", lambda x: tf.reduce_mean(x, axis=[1, 2]), (2, 5, 6, 7))
unary("mean_keepdims", lambda x: tf.reduce_mean(x, axis=-1, keepdims=True), (3, 4, 9))
unary("sum", lambda x: tf.reduce_sum(x, axis=1), (4, 10, 3))
unary("reduce_max", lambda x: tf.reduce_max(x, axis=[0, 2]), (4, 5, 6))
unary("reduce_min", lambda x: tf.reduce_min(x, axis=-1), (4, 5, 6))
unary("reduce_prod", lambda x: tf.reduce_prod(x, axis=1), (3, 4), gen=lambda s: randn(*s) * 0.5 + 1)
unary("pad", lambda x: tf.pad(x, [[0, 0], [1, 2], [2, 1], [0, 0]]), (1, 4, 5, 3))
unary("padv2", lambda x: tf.pad(x, [[1, 1], [2, 0]], constant_values=3.5), (3, 4))
unary("mirror_pad", lambda x: tf.pad(x, [[1, 1], [2, 2]], mode="REFLECT"), (4, 5))
unary("strided_slice", lambda x: x[:, 1:5:2, ::-1, 1], (2, 6, 5, 3))
unary("strided_slice_shrink", lambda x: x[1, :, 2:], (3, 4, 5))
unary("slice", lambda x: tf.slice(x, [0, 1, 2], [2, 3, -1]), (3, 5, 6))
unary("tile", lambda x: tf.tile(x, [2, 1, 3]), (2, 3, 4))
unary("split", lambda x: tf.split(x, 3, axis=1)[1] + 1.0, (2, 9, 4))
unary("split_v", lambda x: tf.split(x, [2, 5, 1], axis=-1)[1] * 3.0, (3, 8))
unary("unpack", lambda x: tf.unstack(x, axis=1)[2], (3, 4, 5))
unary("l2_normalize", lambda x: tf.math.l2_normalize(x, axis=-1), (4, 16))
unary("resize_bilinear", lambda x: tf.image.resize(x, (9, 7), method="bilinear"), (1, 5, 4, 3))
unary("resize_bilinear_align", lambda x: tf.compat.v1.image.resize_bilinear(x, (9, 7), align_corners=True), (1, 5, 4, 3))
unary("resize_nearest", lambda x: tf.image.resize(x, (8, 10), method="nearest"), (1, 4, 5, 2))
unary("argmax", lambda x: tf.argmax(x, axis=-1), (4, 10))
unary("argmin", lambda x: tf.argmin(x, axis=1, output_type=tf.int32), (3, 7, 2))
unary("shape", lambda x: tf.shape(x), (2, 3, 4))
unary("cast_to_int", lambda x: tf.cast(x * 10, tf.int32), (3, 8))
unary("broadcast_to", lambda x: tf.broadcast_to(x, (3, 4, 5)), (4, 1))
unary("zeros_like_plus", lambda x: tf.zeros_like(x) + x * 2, (3, 3))


@case("concat")
def _():
    f = lambda a, b, c: tf.concat([a, b, c], axis=1)
    return convert(f, [spec(2, 3, 4), spec(2, 5, 4), spec(2, 1, 4)]), [randn(2, 3, 4), randn(2, 5, 4), randn(2, 1, 4)]


@case("concat_channels_large")
def _():
    # >= 32 KB with many rows: exercises the threaded row split.
    f = lambda a, b, c: tf.concat([a, b, c], axis=-1)
    shapes = [(1, 16, 16, 40), (1, 16, 16, 8), (1, 16, 16, 3)]
    return convert(f, [spec(*s) for s in shapes]), [randn(*s) for s in shapes]


@case("pack")
def _():
    f = lambda a, b: tf.stack([a, b], axis=1)
    return convert(f, [spec(3, 4), spec(3, 4)]), [randn(3, 4), randn(3, 4)]


@case("batch_matmul")
def _():
    f = lambda a, b: tf.matmul(a, b)
    return convert(f, [spec(2, 5, 8), spec(2, 8, 6)]), [randn(2, 5, 8), randn(2, 8, 6)]


@case("batch_matmul_adj")
def _():
    f = lambda a, b: tf.matmul(a, b, transpose_b=True)
    return convert(f, [spec(3, 1, 4, 7), spec(1, 2, 9, 7)]), [randn(3, 1, 4, 7), randn(1, 2, 9, 7)]


@case("batch_matmul_adj_x")
def _():
    # adj_x with enough batches (6) that the multi-threaded run splits batches across tasks.
    f = lambda a, b: tf.matmul(a, b, transpose_a=True)
    return convert(f, [spec(2, 3, 7, 5), spec(2, 3, 7, 6)]), [randn(2, 3, 7, 5), randn(2, 3, 7, 6)]


def mediapipe_case(name, build):
    """MediaPipe custom ops (raw TfLitePoolParams / TfLiteTransposeConvParams options): upstream's builtin resolver
    has no kernel for them, its default CPU path (XNNPACK) runs them, so these outputs come from XNNPACK."""
    RESOLVERS[name] = litert.OpResolverType.AUTO
    case(name)(build)


def _pool_params(padding, sh, sw, fh, fw):
    import struct
    return struct.pack("<10i", {"SAME": 1, "VALID": 2}[padding], sw, sh, fw, fh, 0, 0, 0, 0, 0)


def _mp_argmax(shape, pool, padding, unpool, idx_type=np.float32):
    def build():
        m = hand_model()
        x = m.input("x", list(shape), np.float32)
        if padding == "SAME":
            oh, ow = -(-shape[1] // pool[0]), -(-shape[2] // pool[1])
        else:
            oh, ow = shape[1] // pool[0], shape[2] // pool[1]
        out = [shape[0], oh, ow, shape[3]]
        o = m.tensor("o", out, np.float32)
        idx = m.tensor("idx", out, idx_type)
        params = _pool_params(padding, pool[0], pool[1], pool[0], pool[1])
        m.custom_op("MaxPoolingWithArgmax2D", [x], [o, idx], params)
        outs = [o, idx]
        if unpool:
            u = m.tensor("u", list(shape), np.float32)
            m.custom_op("MaxUnpooling2D", [o, idx], [u], params)
            outs.append(u)
        m.output(*outs)
        return m.build(), [randn(*shape)]
    return build


mediapipe_case("mp_argmax_unpool", _mp_argmax((1, 6, 8, 3), (2, 2), "VALID", True, np.float32))
mediapipe_case("mp_argmax_unpool_3x2", _mp_argmax((2, 6, 6, 5), (3, 2), "VALID", True, np.float32))
mediapipe_case("mp_argmax_same", _mp_argmax((1, 5, 7, 6), (2, 2), "SAME", False, np.float32))


def _mp_deconv(shape, oc, k, stride, padding):
    def build():
        import struct
        m = hand_model()
        x = m.input("x", list(shape), np.float32)
        w = m.const("w", (RNG.standard_normal((oc, k[0], k[1], shape[3])) * 0.5).astype(np.float32))
        b = m.const("b", RNG.standard_normal(oc).astype(np.float32))
        if padding == "SAME":
            oh, ow = shape[1] * stride[0], shape[2] * stride[1]
        else:
            oh, ow = (shape[1] - 1) * stride[0] + k[0], (shape[2] - 1) * stride[1] + k[1]
        o = m.tensor("o", [shape[0], oh, ow, oc], np.float32)
        params = struct.pack("<4i", {"SAME": 1, "VALID": 2}[padding], stride[1], stride[0], 0)
        m.custom_op("Convolution2DTransposeBias", [x, w, b], [o], params)
        m.output(o)
        return m.build(), [randn(*shape)]
    return build


mediapipe_case("mp_deconv_same", _mp_deconv((1, 4, 4, 3), 5, (4, 4), (2, 2), "SAME"))
mediapipe_case("mp_deconv_same_k3", _mp_deconv((2, 5, 5, 6), 3, (3, 3), (2, 2), "SAME"))
mediapipe_case("mp_deconv_valid", _mp_deconv((1, 3, 5, 2), 4, (3, 3), (2, 2), "VALID"))


@case("batch_matmul_const_rhs")
def _():
    # BATCH_MATMUL of a runtime [2, 6, 8] tensor and constant 2-D matrices ([8, 5], and [5, 8] with adj_y): the GPU
    # delegate turns these into 1x1 convolutions. Built by hand (the converter lowers them to FULLY_CONNECTED).
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    x = m.input("x", [2, 6, 8], np.float32)
    w0 = m.const("w0", RNG.standard_normal((8, 5)).astype(np.float32))
    w1 = m.const("w1", RNG.standard_normal((5, 8)).astype(np.float32))
    o0 = m.tensor("o0", [2, 6, 5], np.float32)
    o1 = m.tensor("o1", [2, 6, 5], np.float32)
    m.op("BATCH_MATMUL", [x, w0], [o0], "BatchMatMulOptions", fb.BatchMatMulOptionsT())
    opt = fb.BatchMatMulOptionsT()
    opt.adjY = True
    m.op("BATCH_MATMUL", [x, w1], [o1], "BatchMatMulOptions", opt)
    m.output(o0, o1)
    return m.build(), [randn(2, 6, 8)]


@case("batch_matmul_rank2")
def _():
    # BATCH_MATMUL of two runtime rank-2 operands, plain and with adj_x / adj_y. Built by hand (the converter lowers
    # tf.matmul of rank-2 tensors to FULLY_CONNECTED).
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    a = m.input("a", [6, 8], np.float32)
    b = m.input("b", [8, 5], np.float32)
    at = m.input("at", [8, 6], np.float32)
    bt = m.input("bt", [5, 8], np.float32)
    o0 = m.tensor("o0", [6, 5], np.float32)
    o1 = m.tensor("o1", [6, 5], np.float32)
    m.op("BATCH_MATMUL", [a, b], [o0], "BatchMatMulOptions", fb.BatchMatMulOptionsT())
    opt = fb.BatchMatMulOptionsT()
    opt.adjX = True
    opt.adjY = True
    m.op("BATCH_MATMUL", [at, bt], [o1], "BatchMatMulOptions", opt)
    m.output(o0, o1)
    return m.build(), [randn(6, 8), randn(8, 5), randn(8, 6), randn(5, 8)]


@case("two_gpu_regions")
def _():
    # Two GPU-friendly regions separated by REVERSE_V2 (not supported by the GPU delegate): with
    # max_delegated_partitions = 2 both become delegate kernels.
    w0 = RNG.standard_normal((3, 3, 4, 6)).astype(np.float32) * 0.3
    w1 = RNG.standard_normal((1, 1, 6, 5)).astype(np.float32) * 0.3
    def f(x):
        y = tf.nn.relu(tf.nn.conv2d(x, w0, 1, "SAME") + 0.1)
        y = tf.reverse(y, axis=[2])
        return tf.tanh(tf.nn.conv2d(y * 0.5, w1, 1, "SAME")) + y[..., :5]
    return convert(f, [spec(1, 8, 8, 4)]), [randn(1, 8, 8, 4)]


@case("gpu_noop_transforms")
def _():
    # remove_degenerate_upsampling / remove_identity_strided_slice / make_padding_from_concat targets: a same-size
    # RESIZE_BILINEAR, a full STRIDED_SLICE and CONCATs with constant zeros (channel and width axes).
    zc = np.zeros((1, 6, 6, 3), np.float32)
    zw = np.zeros((1, 6, 2, 7), np.float32)
    def f(x):
        y = tf.compat.v1.image.resize_bilinear(x, (6, 6)) * 1.5
        y = tf.strided_slice(y, [0, 0, 0, 0], [1, 6, 6, 4], [1, 1, 1, 1]) + 0.25
        y = tf.concat([tf.constant(zc), tf.tanh(y)], axis=-1)
        return tf.concat([tf.sigmoid(y), tf.constant(zw)], axis=2)
    return convert(f, [spec(1, 6, 6, 4)]), [randn(1, 6, 6, 4)]


@case("gpu_conv_fusions")
def _():
    # GPU fuse_mul_to_conv / fuse_add_to_conv targets, built by hand (the converter folds constant MUL / ADD into
    # convolutions itself): CONV -> MUL[c] -> ADD[c]; MUL[c] -> CONV; ADD[c] -> VALID CONV; DEPTHWISE -> MUL(scalar);
    # FULLY_CONNECTED -> ADD[c]. Each runtime value has one consumer.
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    x = m.input("x", [1, 8, 8, 6], np.float32)
    def conv(name, inp, out_c, k, cin, padding=fb.Padding.SAME):
        w = m.const(name + "_w", RNG.standard_normal((out_c, k, k, cin)).astype(np.float32) * 0.3)
        b = m.const(name + "_b", RNG.standard_normal(out_c).astype(np.float32) * 0.1)
        hw = 8 if padding == fb.Padding.SAME else 8 - k + 1
        o = m.tensor(name, [1, hw, hw, out_c], np.float32)
        opt = fb.Conv2DOptionsT(); opt.padding, opt.strideW, opt.strideH = padding, 1, 1
        opt.dilationWFactor = opt.dilationHFactor = 1
        m.op("CONV_2D", [inp, w, b], [o], "Conv2DOptions", opt)
        return o
    def eltwise(op, name, inp, shape, c):
        cst = m.const(name + "_c", (RNG.standard_normal(c).astype(np.float32) * 0.5 + (1.0 if op == "MUL" else 0.0)) if c > 1
                      else np.array([1.7], np.float32))
        o = m.tensor(name, shape, np.float32)
        m.op(op, [inp, cst], [o], "MulOptions" if op == "MUL" else "AddOptions", fb.MulOptionsT() if op == "MUL" else fb.AddOptionsT())
        return o
    c1 = conv("c1", x, 7, 3, 6)
    c1m = eltwise("MUL", "c1m", c1, [1, 8, 8, 7], 7)
    c1a = eltwise("ADD", "c1a", c1m, [1, 8, 8, 7], 7)
    xm = eltwise("MUL", "xm", x, [1, 8, 8, 6], 6)
    c2 = conv("c2", xm, 5, 3, 6)
    xa = eltwise("ADD", "xa", x, [1, 8, 8, 6], 6)
    c3 = conv("c3", xa, 4, 3, 6, padding=fb.Padding.VALID)
    dw_w = m.const("dw_w", RNG.standard_normal((1, 3, 3, 12)).astype(np.float32) * 0.3)
    dw_b = m.const("dw_b", RNG.standard_normal(12).astype(np.float32) * 0.1)
    d = m.tensor("d", [1, 8, 8, 12], np.float32)
    dopt = fb.DepthwiseConv2DOptionsT(); dopt.padding, dopt.strideW, dopt.strideH, dopt.depthMultiplier = fb.Padding.SAME, 1, 1, 2
    dopt.dilationWFactor = dopt.dilationHFactor = 1
    m.op("DEPTHWISE_CONV_2D", [x, dw_w, dw_b], [d], "DepthwiseConv2DOptions", dopt)
    dm = eltwise("MUL", "dm", d, [1, 8, 8, 12], 1)
    f = m.input("f", [3, 10], np.float32)
    fw = m.const("fw", RNG.standard_normal((6, 10)).astype(np.float32) * 0.3)
    fbias = m.const("fbias", RNG.standard_normal(6).astype(np.float32) * 0.1)
    fo = m.tensor("fo", [3, 6], np.float32)
    m.op("FULLY_CONNECTED", [f, fw, fbias], [fo], "FullyConnectedOptions", fb.FullyConnectedOptionsT())
    fa = eltwise("ADD", "fa", fo, [3, 6], 6)
    m.output(c1a, c2, c3, dm, fa)
    return m.build(), [randn(1, 8, 8, 6), randn(3, 10)]


@case("gather")
def _():
    f = lambda x, i: tf.gather(x, i, axis=1)
    return (convert(f, [spec(3, 6, 2), spec(4, dtype=tf.int32)]),
            [randn(3, 6, 2), np.array([5, 0, 2, 2], np.int32)])


@case("comparisons_select")
def _():
    f = lambda a, b: tf.where(tf.logical_or(a > b, tf.logical_and(a <= -1.0, b >= 0.0)), a, b * 2.0)
    return convert(f, [spec(4, 6), spec(4, 6)]), [randn(4, 6), randn(4, 6)]


@case("equal_not_equal")
def _():
    f = lambda a, b: tf.cast(tf.equal(a, b), tf.float32) + tf.cast(tf.not_equal(a, b + 1), tf.float32) * 2.0 + \
        tf.cast(tf.less(a, b), tf.float32) * 4.0
    return (convert(f, [spec(3, 5, dtype=tf.int32), spec(3, 5, dtype=tf.int32)]),
            [RNG.integers(0, 3, (3, 5)).astype(np.int32), RNG.integers(0, 3, (3, 5)).astype(np.int32)])


@case("fill_range")
def _():
    f = lambda n: tf.cast(tf.range(0, n[0], 2), tf.float32) + tf.fill([1], 0.5)
    return convert(f, [spec(1, dtype=tf.int32)]), [np.array([9], np.int32)]


# ---------------------------------------------------------------- small end-to-end models
@case("e2e_mlp")
def _():
    m = tf.keras.Sequential([tf.keras.Input((32,), batch_size=4), tf.keras.layers.Dense(64, activation="relu"),
                             tf.keras.layers.Dense(64, activation="tanh"), tf.keras.layers.Dense(10),
                             tf.keras.layers.Softmax()])
    return convert_keras(m), [randn(4, 32)]


@case("e2e_cnn")
def _():
    L = tf.keras.layers
    inp = tf.keras.Input((32, 32, 3), batch_size=1)
    x = L.Conv2D(16, 3, strides=2, padding="same", use_bias=False)(inp)
    x = L.BatchNormalization(beta_initializer="random_normal", gamma_initializer="random_uniform",
                             moving_mean_initializer="random_normal", moving_variance_initializer="ones")(x)
    x = L.ReLU(6.0)(x)
    y = L.DepthwiseConv2D(3, padding="same")(x)
    y = L.ReLU(6.0)(y)
    y = L.Conv2D(16, 1)(y)
    x = L.Add()([x, y])
    x = L.MaxPooling2D(2)(x)
    x = L.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dense(10)(x)
    out = L.Softmax()(x)
    return convert_keras(tf.keras.Model(inp, out)), [randn(1, 32, 32, 3)]


@case("e2e_attention")
def _():
    L = tf.keras.layers
    inp = tf.keras.Input((8, 32), batch_size=1)
    x = L.LayerNormalization()(inp)
    x = L.MultiHeadAttention(num_heads=4, key_dim=8)(x, x)
    x = L.Add()([inp, x])
    y = L.LayerNormalization()(x)
    y = L.Dense(64, activation="gelu")(y)
    y = L.Dense(32)(y)
    out = L.Add()([x, y])
    return convert_keras(tf.keras.Model(inp, out)), [randn(1, 8, 32)]


# ---------------------------------------------------------------- int8 (full-integer PTQ)
def rep_data(*shapes, n=16):
    def gen():
        for _ in range(n):
            yield [randn(*s) for s in shapes]
    return gen


def qkeras(name, build, in_shape, float_io=False, a16=False, random_weights=False):
    @case(name)
    def _():
        m = build()
        if a16 or random_weights:  # non-zero biases so the converter keeps them
            for w in m.weights:
                w.assign(RNG.standard_normal(w.shape).astype(np.float32) * 0.3)
        conv = tf.lite.TFLiteConverter.from_keras_model(m)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep_data(in_shape)
        conv.target_spec.supported_ops = [tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8
                                          if a16 else tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        if not float_io:
            conv.inference_input_type = tf.int8
            conv.inference_output_type = tf.int8
        model = conv.convert()
        x = randn(*in_shape)
        if not float_io:
            d = litert.Interpreter(model_content=model).get_input_details()[0]
            scale, zp = d["quantization"]
            x = np.clip(np.round(x / scale) + zp, -128, 127).astype(np.int8)
        return model, [x]


def _relu_family_model():
    inp = tf.keras.Input((3, 4, 8), batch_size=2)
    return tf.keras.Model(inp, [L.ReLU()(inp), L.ReLU(max_value=6.0)(inp), L.Activation(lambda x: tf.clip_by_value(x, -1.0, 1.0))(inp)])


def seq(in_shape, *layers):
    return lambda: tf.keras.Sequential([tf.keras.Input(in_shape[1:], batch_size=in_shape[0]), *layers])


L = tf.keras.layers
qkeras("q_conv2d", seq((1, 9, 9, 3), L.Conv2D(8, 3, padding="same", activation="relu")), (1, 9, 9, 3))
qkeras("q_conv2d_stride2_valid", seq((1, 12, 11, 4), L.Conv2D(6, 3, strides=2)), (1, 12, 11, 4))
qkeras("q_conv2d_1x1", seq((1, 8, 8, 16), L.Conv2D(24, 1, activation="relu6")), (1, 8, 8, 16))
qkeras("q_depthwise", seq((1, 10, 10, 16), L.DepthwiseConv2D(3, padding="same")), (1, 10, 10, 16))
qkeras("q_depthwise_mult2", seq((1, 8, 8, 5), L.DepthwiseConv2D(3, depth_multiplier=2, strides=2)), (1, 8, 8, 5))
qkeras("q_fully_connected", seq((2, 40), L.Dense(24, activation="relu")), (2, 40))
qkeras("q_avg_pool", seq((1, 9, 9, 8), L.AveragePooling2D(3, 2, padding="same")), (1, 9, 9, 8))
qkeras("q_max_pool", seq((1, 8, 8, 8), L.MaxPooling2D(2)), (1, 8, 8, 8))
qkeras("q_softmax", seq((3, 20), L.Dense(20), L.Softmax()), (3, 20))
qkeras("q_logistic", seq((3, 20), L.Dense(20, activation="sigmoid")), (3, 20))
qkeras("q_tanh", seq((3, 20), L.Dense(20, activation="tanh")), (3, 20))
qkeras("q_float_io", seq((2, 16), L.Dense(8)), (2, 16), float_io=True)
qkeras("q_fc_per_channel_bias", seq((4, 300), L.Dense(130, activation="relu"), L.Dense(70)), (4, 300), random_weights=True)
qkeras("q_transpose_conv", seq((1, 5, 6, 4), L.Conv2DTranspose(6, 3, strides=2, padding="same", activation="relu")),
       (1, 5, 6, 4), random_weights=True)
qkeras("q_conv_groups_dw", seq((1, 9, 9, 8), L.Conv2D(16, 3, padding="same", groups=8, activation="relu")), (1, 9, 9, 8),
       random_weights=True)
qkeras("q_pool_wide", seq((1, 9, 9, 80), L.AveragePooling2D(3, 2, padding="same"), L.MaxPooling2D(2, padding="same")),
       (1, 9, 9, 80))
qkeras("q_mean_spatial", seq((2, 5, 7, 40), L.GlobalAveragePooling2D()), (2, 5, 7, 40))
qkeras("q_depthwise_odd_channels", seq((1, 11, 11, 11), L.DepthwiseConv2D(5, strides=2, padding="same"), L.Conv2D(22, 1),
                                         L.DepthwiseConv2D(3, padding="same", activation="relu")), (1, 11, 11, 11), random_weights=True)
qkeras("q_relu_family", lambda: _relu_family_model(), (2, 3, 4, 8))
qkeras("q_hard_swish", seq((3, 40), L.Activation("hard_swish")), (3, 40))
qkeras("q_leaky_relu", seq((3, 40), L.LeakyReLU(negative_slope=0.2)), (3, 40))
qkeras("q_prelu", seq((2, 5, 5, 6), L.PReLU(shared_axes=[1, 2])), (2, 5, 5, 6), random_weights=True)
qkeras("q_elu", seq((3, 40), L.ELU()), (3, 40))
qkeras("q_gelu", seq((3, 40), L.Activation("gelu")), (3, 40))
qkeras("q_gelu_approx", seq((3, 40), L.Activation(lambda x: tf.nn.gelu(x, approximate=True))), (3, 40))
def _attention_block():
    inp = tf.keras.Input((8, 32), batch_size=1)
    x = L.LayerNormalization()(inp)
    x = L.MultiHeadAttention(num_heads=4, key_dim=8)(x, x)
    x = L.Add()([inp, x])
    y = L.LayerNormalization()(x)
    y = L.Dense(64, activation="gelu")(y)
    y = L.Dense(32)(y)
    return tf.keras.Model(inp, L.Add()([x, y]))


qkeras("q_e2e_attention", _attention_block, (1, 8, 32), float_io=True, random_weights=True)


def _mini_mobilenet_v2():
    # MobileNetV2 op mix at toy size: stem conv, inverted residual blocks (1x1 expand / 3x3 depthwise / 1x1 project,
    # ReLU6, residual adds), global pooling, classifier and softmax.
    def block(x, expand, out, stride):
        c = x.shape[-1]
        y = L.ReLU(6.0)(L.Conv2D(c * expand, 1, use_bias=True)(x))
        y = L.ReLU(6.0)(L.DepthwiseConv2D(3, strides=stride, padding="same")(y))
        y = L.Conv2D(out, 1)(y)
        return L.Add()([x, y]) if stride == 1 and c == out else y
    inp = tf.keras.Input((32, 32, 3), batch_size=1)
    x = L.ReLU(6.0)(L.Conv2D(16, 3, strides=2, padding="same")(inp))
    x = block(x, 4, 16, 1)
    x = block(x, 4, 24, 2)
    x = block(x, 4, 24, 1)
    x = block(x, 6, 32, 2)
    x = L.GlobalAveragePooling2D()(x)
    return tf.keras.Model(inp, L.Softmax()(L.Dense(10)(x)))


qkeras("q_e2e_mobilenet_v2", _mini_mobilenet_v2, (1, 32, 32, 3), random_weights=True)


def _decoder_block(vocab=64, seq=12, dim=32):
    # Decoder-only LLM block: token embedding + learned positions, pre-norm causal self-attention, GELU MLP,
    # final norm and vocabulary head with softmax.
    tok = tf.keras.Input((seq,), batch_size=1, dtype=tf.int32)
    x = L.Embedding(vocab, dim)(tok)
    pos = tf.constant(np.arange(seq, dtype=np.int32)[None, :])
    x = x + L.Embedding(seq, dim)(pos)
    for _ in range(2):
        y = L.LayerNormalization()(x)
        y = L.MultiHeadAttention(num_heads=4, key_dim=8)(y, y, use_causal_mask=True)
        x = L.Add()([x, y])
        y = L.LayerNormalization()(x)
        y = L.Dense(dim * 4, activation="gelu")(y)
        x = L.Add()([x, L.Dense(dim)(y)])
    x = L.LayerNormalization()(x)
    return tf.keras.Model(tok, L.Softmax()(L.Dense(vocab)(x)))


@case("e2e_decoder")
def _():
    m = _decoder_block()
    for w in m.weights:
        w.assign(RNG.standard_normal(w.shape).astype(np.float32) * 0.3)
    return convert_keras(m), [RNG.integers(0, 64, (1, 12)).astype(np.int32)]


@case("hybrid_e2e_decoder")
def _():
    return convert_keras_drq(_decoder_block()), [RNG.integers(0, 64, (1, 12)).astype(np.int32)]


def _lstm_model():
    # Sequence classifier: embedding -> stacked LSTMs (fused UNIDIRECTIONAL_SEQUENCE_LSTM) -> dense softmax.
    import tf_keras
    K = tf_keras.layers
    return tf_keras.Sequential([tf_keras.Input((10,), batch_size=2, dtype="int32"), K.Embedding(50, 16),
                                K.LSTM(24, return_sequences=True), K.LSTM(20), K.Dense(5, activation="softmax")])


@case("e2e_lstm")
def _():
    import tf_keras
    m = _lstm_model()
    for w in m.weights:
        w.assign(RNG.standard_normal(w.shape).astype(np.float32) * 0.4)
    return tf.lite.TFLiteConverter.from_keras_model(m).convert(), [RNG.integers(0, 50, (2, 10)).astype(np.int32)]


@case("hybrid_e2e_lstm")
def _():
    m = _lstm_model()
    for w in m.weights:
        w.assign(RNG.standard_normal(w.shape).astype(np.float32) * 0.4)
    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    return conv.convert(), [RNG.integers(0, 50, (2, 10)).astype(np.int32)]
@case("q_broadcast_binary")
def _():
    def f(a, b, c, d):
        return (a * b, a + c, a - d, tf.math.squared_difference(a, c), a * 0.75 + d, c * d)
    specs = [spec(2, 3, 4, 8), spec(1, 3, 1, 8), spec(8), spec(2, 1, 4, 1)]
    concrete = tf.function(f).get_concrete_function(*specs)
    conv = tf.lite.TFLiteConverter.from_concrete_functions([concrete], tf.Module())
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_data((2, 3, 4, 8), (1, 3, 1, 8), (8,), (2, 1, 4, 1))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    global LAST_ARG_NAMES
    LAST_ARG_NAMES = ["a", "b", "c", "d"]
    return conv.convert(), [randn(2, 3, 4, 8), randn(1, 3, 1, 8), randn(8), randn(2, 1, 4, 1)]


@case("q_broadcast_long_rows")
def _():
    f = lambda a, b: (a * b, a - b)
    concrete = tf.function(f).get_concrete_function(spec(3, 2500), spec(1, 2500))
    conv = tf.lite.TFLiteConverter.from_concrete_functions([concrete], tf.Module())
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_data((3, 2500), (1, 2500))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    global LAST_ARG_NAMES
    LAST_ARG_NAMES = ["a", "b"]
    return conv.convert(), [randn(3, 2500), randn(1, 2500)]


# 16x8 quantization (int16 activations, int8 weights); float I/O through QUANTIZE / DEQUANTIZE int16.
qkeras("q_i16_conv", seq((1, 9, 9, 3), L.Conv2D(8, 3, padding="same", activation="relu"), L.Conv2D(6, 3, strides=2)),
       (1, 9, 9, 3), float_io=True, a16=True)
qkeras("q_i16_depthwise", seq((1, 8, 8, 5), L.DepthwiseConv2D(3, depth_multiplier=2, padding="same")), (1, 8, 8, 5),
       float_io=True, a16=True)
qkeras("q_i16_pool", seq((1, 9, 9, 4), L.AveragePooling2D(3, 2, padding="same"), L.MaxPooling2D(2)), (1, 9, 9, 4),
       float_io=True, a16=True)
def _i16_arith_model():
    inp = tf.keras.Input((4, 6, 8), batch_size=2)
    a = L.Dense(8)(inp)
    b = L.Dense(8)(inp)
    s = L.Add()([a, b])
    d = L.Subtract()([a, b])
    m = L.Multiply()([a, b])
    bc = L.Lambda(lambda t: t[0] * t[1] + t[1] - t[0])([s, L.Lambda(lambda t: tf.reduce_mean(t, axis=[1, 2], keepdims=True))(d)])
    return tf.keras.Model(inp, [s, d, m, bc])


def _q_sum_prod_model():
    inp = tf.keras.Input((4, 5, 6), batch_size=2)
    x = L.Dense(6)(inp)
    s1 = L.Lambda(lambda t: tf.reduce_sum(t, axis=2))(x)
    s2 = L.Lambda(lambda t: tf.reduce_sum(t, axis=[1, 3], keepdims=True))(x)
    p1 = L.Lambda(lambda t: tf.reduce_prod(tf.sigmoid(t) + 0.5, axis=3))(x)
    return tf.keras.Model(inp, [s1, s2, p1])


qkeras("q_sum_prod", _q_sum_prod_model, (2, 4, 5, 6), float_io=True)
qkeras("q_i16_sum_prod", _q_sum_prod_model, (2, 4, 5, 6), float_io=True, a16=True)
qkeras("q_i16_arith", _i16_arith_model, (2, 4, 6, 8), float_io=True, a16=True)
qkeras("q_i16_fc", seq((3, 40), L.Dense(24, activation="relu"), L.Dense(10)), (3, 40), float_io=True, a16=True)
qkeras("q_i16_tanh", seq((3, 20), L.Dense(20, activation="tanh")), (3, 20), float_io=True, a16=True)
qkeras("q_i16_logistic", seq((3, 20), L.Dense(20, activation="sigmoid")), (3, 20), float_io=True, a16=True)
qkeras("q_i16_softmax", seq((3, 20), L.Dense(20), L.Softmax()), (3, 20), float_io=True, a16=True)


@case("q_add_mul_mean")
def _():
    inp = tf.keras.Input((6, 6, 8), batch_size=1)
    a = L.Conv2D(8, 1)(inp)
    b = L.Conv2D(8, 3, padding="same")(inp)
    x = L.Add()([a, b])
    x = L.Multiply()([x, a])
    x = L.GlobalAveragePooling2D()(x)
    m = tf.keras.Model(inp, x)
    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_data((1, 6, 6, 8))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    model = conv.convert()
    d = litert.Interpreter(model_content=model).get_input_details()[0]
    scale, zp = d["quantization"]
    x = np.clip(np.round(randn(1, 6, 6, 8) / scale) + zp, -128, 127).astype(np.int8)
    return model, [x]


@case("q_mul_swish_se")
def _():
    # int8 MUL as in EfficientNet: swish x * sigmoid(x) (same shape) and squeeze-excite x * gate (channel broadcast),
    # with int8 output so the fp32-requantized MUL is compared exactly (output_xnnpack_*).
    inp = tf.keras.Input((10, 10, 40), batch_size=1)
    x = L.Conv2D(40, 1)(inp)
    x = L.Multiply()([x, tf.keras.activations.sigmoid(x)])
    g = L.GlobalAveragePooling2D(keepdims=True)(x)
    g = L.Conv2D(40, 1, activation="sigmoid")(g)
    x = L.Multiply()([x, g])
    x = L.Conv2D(24, 1)(x)
    m = tf.keras.Model(inp, x)
    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_data((1, 10, 10, 40))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    model = conv.convert()
    d = litert.Interpreter(model_content=model).get_input_details()[0]
    scale, zp = d["quantization"]
    x = np.clip(np.round(randn(1, 10, 10, 40) / scale) + zp, -128, 127).astype(np.int8)
    return model, [x]


@case("q_add_sub_residual")
def _():
    # int8 ADD / SUB (residual, ReLU-fused and channel-broadcast) with int8 output, compared exactly with XNNPACK's
    # qs8-vadd arithmetic (output_xnnpack_*).
    inp = tf.keras.Input((10, 10, 24), batch_size=1)
    a = L.Conv2D(24, 1)(inp)
    b = L.Conv2D(24, 3, padding="same")(inp)
    x = L.Add()([a, b])
    x = L.ReLU()(L.Add()([x, inp]))
    x = L.Subtract()([x, a])
    g = L.Conv2D(24, 10)(x)  # [1, 1, 1, 24]: channel-broadcast ADD below
    x = L.Add()([x, g])
    x = L.Conv2D(16, 1)(x)
    m = tf.keras.Model(inp, x)
    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_data((1, 10, 10, 24))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    model = conv.convert()
    d = litert.Interpreter(model_content=model).get_input_details()[0]
    scale, zp = d["quantization"]
    x = np.clip(np.round(randn(1, 10, 10, 24) / scale) + zp, -128, 127).astype(np.int8)
    return model, [x]


@case("q_e2e_cnn")
def _():
    inp = tf.keras.Input((32, 32, 3), batch_size=1)
    x = L.Conv2D(16, 3, strides=2, padding="same", use_bias=False)(inp)
    x = L.BatchNormalization(beta_initializer="random_normal", gamma_initializer="random_uniform",
                             moving_mean_initializer="random_normal", moving_variance_initializer="ones")(x)
    x = L.ReLU(6.0)(x)
    y = L.DepthwiseConv2D(3, padding="same")(x)
    y = L.ReLU(6.0)(y)
    y = L.Conv2D(16, 1)(y)
    x = L.Add()([x, y])
    x = L.MaxPooling2D(2)(x)
    x = L.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = L.Concatenate()([x, L.Conv2D(8, 1)(x)])
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dense(10)(x)
    out = L.Softmax()(x)
    m = tf.keras.Model(inp, out)
    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_data((1, 32, 32, 3))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    return conv.convert(), [randn(1, 32, 32, 3)]


# ---------------------------------------------------------------- misc ops (batch 2)
@case("transpose_conv")
def _():
    m = tf.keras.Sequential([tf.keras.Input((5, 6, 3), batch_size=1),
                             tf.keras.layers.Conv2DTranspose(4, 3, strides=2, padding="same", activation="relu")])
    return convert_keras(m), [randn(1, 5, 6, 3)]


@case("transpose_conv_valid")
def _():
    m = tf.keras.Sequential([tf.keras.Input((4, 4, 2), batch_size=2),
                             tf.keras.layers.Conv2DTranspose(3, (2, 3), strides=(1, 2), padding="valid")])
    return convert_keras(m), [randn(2, 4, 4, 2)]


@case("space_depth")
def _():
    f = lambda x: tf.nn.depth_to_space(tf.nn.space_to_depth(x, 2) * 2.0, 2) + tf.nn.space_to_depth(x, 2)[:, :1, :1, :1]
    return convert(f, [spec(1, 4, 6, 3)]), [randn(1, 4, 6, 3)]


@case("space_batch_nd")
def _():
    def f(x):
        y = tf.space_to_batch_nd(x, [2, 2], [[1, 1], [0, 2]])
        return tf.batch_to_space(y * 3.0, [2, 2], [[1, 1], [0, 2]]), y
    return convert(f, [spec(2, 4, 6, 3)]), [randn(2, 4, 6, 3)]


@case("gather_nd")
def _():
    f = lambda x, i: tf.gather_nd(x, i)
    return (convert(f, [spec(3, 4, 5), spec(2, 2, dtype=tf.int32)]),
            [randn(3, 4, 5), np.array([[2, 1], [0, 3]], np.int32)])


@case("scatter_nd")
def _():
    f = lambda i, u: tf.scatter_nd(i, u, [5, 3])
    return (convert(f, [spec(4, 1, dtype=tf.int32), spec(4, 3)]),
            [np.array([[4], [0], [4], [2]], np.int32), randn(4, 3)])


@case("one_hot")
def _():
    f = lambda i: tf.one_hot(i, 5, on_value=2.0, off_value=-1.0, axis=0)
    return convert(f, [spec(2, 3, dtype=tf.int32)]), [np.array([[0, 4, 7], [-1, 2, 2]], np.int32)]


@case("cumsum")
def _():
    f = lambda x: (tf.math.cumsum(x, axis=1), tf.math.cumsum(x, axis=0, exclusive=True, reverse=True))
    return convert(f, [spec(3, 5)]), [randn(3, 5)]


@case("topk")
def _():
    def f(x):
        v, i = tf.math.top_k(x, 3)
        return v, i
    x = randn(4, 7)
    x[1, 2] = x[1, 5]
    return convert(f, [spec(4, 7)]), [x]


@case("where_indices")
def _():
    f = lambda x: tf.where(x > 0.0)
    return convert(f, [spec(3, 4)]), [randn(3, 4)]


@case("reverse")
def _():
    f = lambda x: tf.reverse(x, [1, 2])
    return convert(f, [spec(2, 3, 4)]), [randn(2, 3, 4)]


@case("reverse_sequence")
def _():
    f = lambda x, l: tf.reverse_sequence(x, l, seq_axis=1, batch_axis=0)
    return (convert(f, [spec(3, 5, 2), spec(3, dtype=tf.int32)]),
            [randn(3, 5, 2), np.array([5, 0, 3], np.int32)])


@case("dynamic_update_slice")
def _():
    from tensorflow.compiler.tf2xla.python import xla
    f = lambda x, u, s: xla.dynamic_update_slice(x, u, s)
    return (convert(f, [spec(4, 5), spec(2, 3), spec(2, dtype=tf.int32)]),
            [randn(4, 5), randn(2, 3), np.array([1, 4], np.int32)])


@case("add_n")
def _():
    f = lambda a, b, c: tf.math.add_n([a, b, c])
    return convert(f, [spec(3, 4), spec(3, 4), spec(3, 4)]), [randn(3, 4), randn(3, 4), randn(3, 4)]


@case("broadcast_args")
def _():
    f = lambda a, b: tf.raw_ops.BroadcastArgs(s0=a, s1=b)
    return (convert(f, [spec(3, dtype=tf.int32), spec(2, dtype=tf.int32)]),
            [np.array([4, 1, 3], np.int32), np.array([5, 1], np.int32)])


@case("lrn")
def _():
    f = lambda x: (tf.nn.local_response_normalization(x, depth_radius=2, bias=1.0, alpha=0.3, beta=0.75),
                   tf.nn.local_response_normalization(x, depth_radius=1, bias=2.0, alpha=0.5, beta=0.5))
    return convert(f, [spec(1, 3, 3, 7)]), [randn(1, 3, 3, 7)]


@case("atan2")
def _():
    f = lambda y, x: tf.math.atan2(y, x)
    return convert(f, [spec(3, 6), spec(3, 6)]), [randn(3, 6), randn(3, 6)]


@case("matrix_diag")
def _():
    f = lambda x, d: (tf.linalg.diag(d), tf.linalg.set_diag(x, d[:, :3]))
    return convert(f, [spec(2, 3, 4), spec(2, 4)]), [randn(2, 3, 4), randn(2, 4)]


@case("segment_sum")
def _():
    f = lambda x, s: tf.math.segment_sum(x, s)
    return (convert(f, [spec(5, 3), spec(5, dtype=tf.int32)]),
            [randn(5, 3), np.array([0, 0, 1, 2, 2], np.int32)])


@case("unsorted_segment")
def _():
    f = lambda x, s: (tf.math.unsorted_segment_sum(x, s, 4), tf.math.unsorted_segment_max(x, s, 4),
                      tf.math.unsorted_segment_min(x, s, 4), tf.math.unsorted_segment_prod(x, s, 4))
    return (convert(f, [spec(6, 2), spec(6, dtype=tf.int32)]),
            [randn(6, 2), np.array([3, 0, 3, 1, 0, 3], np.int32)])


@case("bucketize")
def _():
    f = lambda x: tf.raw_ops.Bucketize(input=x, boundaries=[-1.0, 0.0, 0.5, 2.0])
    return convert(f, [spec(4, 5)]), [randn(4, 5, scale=1.5)]



@case("unique")
def _():
    f = lambda x, y: (tf.unique(x), tf.unique(y, out_idx=tf.int64))
    def g(x, y):
        (u1, i1), (u2, i2) = f(x, y)
        return u1, i1, u2, i2
    return (convert(g, [spec(9, dtype=tf.int32), spec(7)]),
            [np.array([3, 1, 3, 7, 1, -2, 7, 0, 3], np.int32), np.array([0.5, -1, 0.5, 2, 2, -1, 3], np.float32)])


@case("sparse_to_dense")
def _():
    def f(v, s):
        a = tf.raw_ops.SparseToDense(sparse_indices=tf.constant([[0, 1], [2, 3], [1, 0]]), output_shape=[3, 4],
                                     sparse_values=v, default_value=-1.0)
        b = tf.raw_ops.SparseToDense(sparse_indices=tf.constant([4, 1, 6], tf.int64), output_shape=tf.constant([8], tf.int64),
                                     sparse_values=s, default_value=7)
        return a, b
    return convert(f, [spec(3), spec(dtype=tf.int32)]), [randn(3), np.array(5, np.int32)]


@case("bitwise_shift")
def _():
    f = lambda a, b, c, d: (tf.bitwise.bitwise_xor(a, b), tf.bitwise.right_shift(a, tf.abs(b) % 40),
                            tf.bitwise.bitwise_xor(c, d), tf.bitwise.right_shift(c, d))
    return (convert(f, [spec(2, 5, dtype=tf.int32), spec(5, dtype=tf.int32), spec(3, 4, dtype=tf.int8), spec(3, 4, dtype=tf.int8)]),
            [RNG.integers(-1000, 1000, (2, 5)).astype(np.int32), RNG.integers(-50, 50, 5).astype(np.int32),
             RNG.integers(-128, 128, (3, 4)).astype(np.int8), RNG.integers(0, 8, (3, 4)).astype(np.int8)])


@case("bitcast")
def _():
    f = lambda x, y: (tf.bitcast(x, tf.int32), tf.bitcast(y, tf.uint8), tf.bitcast(tf.bitcast(y, tf.int8), tf.int16))
    return convert(f, [spec(2, 3), spec(4, dtype=tf.int16)]), [randn(2, 3), np.array([1, -2, 300, -32768], np.int16)]

@case("rfft2d_complex")
def _():
    def f(x):
        y = tf.signal.rfft2d(x, fft_length=[8, 16])
        return tf.math.real(y), tf.math.imag(y), tf.math.abs(y)
    return convert(f, [spec(2, 6, 20)]), [randn(2, 6, 20)]

@case("nms")
def _():
    def f(boxes, scores):
        i4, n4 = tf.raw_ops.NonMaxSuppressionV4(boxes=boxes, scores=scores, max_output_size=6, iou_threshold=0.5,
                                                score_threshold=0.1, pad_to_max_output_size=True)
        i5, s5, n5 = tf.raw_ops.NonMaxSuppressionV5(boxes=boxes, scores=scores, max_output_size=7, iou_threshold=0.6,
                                                    score_threshold=0.05, soft_nms_sigma=0.4, pad_to_max_output_size=True)
        return i4, n4, i5, s5, n5
    rng = np.random.default_rng(7)
    c = rng.uniform(0, 1, (24, 2)).astype(np.float32)
    wh = rng.uniform(0.05, 0.4, (24, 2)).astype(np.float32)
    boxes = np.concatenate([c - wh / 2, c + wh / 2], axis=1)
    boxes[3] = boxes[3][[2, 3, 0, 1]]  # flipped corners
    scores = rng.uniform(0, 1, 24).astype(np.float32)
    scores[[2, 9, 15]] = scores[5]  # ties
    return convert(f, [spec(24, 4), spec(24)]), [boxes, scores]

@case("random_ops")
def _():
    INVOKES["random_ops"] = 2  # stateful: the second invoke continues the Philox stream
    def f(x, logits):
        u = tf.random.uniform([3, 7], seed=11)
        g = tf.random.normal([2, 5], seed=12)
        m = tf.random.categorical(logits, 9, seed=13)
        return x + u, g, m
    tf.random.set_seed(5)
    logits = np.log(np.array([[0.1, 0.6, 0.3], [0.5, 0.25, 0.25]], np.float32))
    logits[1, 2] = -np.inf
    return convert(f, [spec(3, 7), spec(2, 3)]), [randn(3, 7), logits]

@case("conv3d")
def _():
    inp = tf.keras.Input((5, 6, 7, 3), batch_size=2)
    a = tf.keras.layers.Conv3D(4, (2, 3, 3), padding="same", activation="relu")(inp)
    b = tf.keras.layers.Conv3D(5, 3, strides=(1, 2, 2), padding="valid", dilation_rate=1)(inp)
    c = tf.keras.layers.Conv3D(2, (1, 2, 2), strides=(2, 1, 3), padding="same", use_bias=False)(inp)
    m = tf.keras.Model(inp, [a, b, c])
    return convert_keras(m), [randn(2, 5, 6, 7, 3)]


@case("conv3d_dilated")
def _():
    w = randn(2, 2, 3, 3, 4)
    f = lambda x: tf.nn.conv3d(x, w, strides=[1, 1, 1, 1, 1], padding="SAME", dilations=[1, 2, 1, 2, 1])
    return convert(f, [spec(1, 5, 6, 7, 3)]), [randn(1, 5, 6, 7, 3)]


@case("conv3d_transpose")
def _():
    inp = tf.keras.Input((3, 4, 5, 3), batch_size=1)
    a = tf.keras.layers.Conv3DTranspose(4, 3, strides=2, padding="same", activation="relu6")(inp)
    b = tf.keras.layers.Conv3DTranspose(2, (2, 3, 2), strides=(1, 2, 1), padding="valid")(inp)
    m = tf.keras.Model(inp, [a, b])
    return convert_keras(m), [randn(1, 3, 4, 5, 3)]

# ---------------------------------------------------------------- hand-built models (ops the converter does not emit)
def hand_model():
    from hand_model import HandModel
    return HandModel()


@case("dilate")
def _():
    m = hand_model()
    x = m.input("x", [2, 3, 4], np.float32)
    y = m.input("y", [3, 5], np.int8)
    ox = m.tensor("ox", [3, 7, 4], np.float32)
    oy = m.tensor("oy", [7, 13], np.int8)
    m.op("DILATE", [x, m.const("d1", np.array([2, 3, 1], np.int32)), m.const("p1", np.array(-1.5, np.float32))], [ox])
    m.op("DILATE", [y, m.const("d2", np.array([3, 3], np.int32)), m.const("p2", np.array(7, np.int8))], [oy])
    m.output(ox, oy)
    return m.build(), [randn(2, 3, 4), RNG.integers(-100, 100, (3, 5)).astype(np.int8)]

@case("reduce_window")
def _():
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    x = m.input("x", [2, 7, 9, 3], np.float32)
    y = m.input("y", [5, 6], np.int32)
    outs = []
    for i, (fn, win, st, dil, src, shape) in enumerate([
            (fb.ReduceWindowFunction.ADD, [1, 3, 2, 1], [1, 2, 1, 1], [1, 1, 2, 1], x, [2, 3, 7, 3]),
            (fb.ReduceWindowFunction.MAXIMUM, [2, 2, 3, 2], [1, 1, 2, 1], [1, 2, 1, 1], x, [1, 5, 4, 2]),
            (fb.ReduceWindowFunction.MUL, [2, 3], [2, 1], [1, 1], y, [2, 4]),
            (fb.ReduceWindowFunction.MINIMUM, [3, 2], [1, 2], [2, 1], y, [1, 3])]):
        src_t = m.tensors[src]
        o = m.tensor(f"o{i}", shape, np.float32 if src == x else np.int32)
        opt = fb.ReduceWindowOptionsT()
        opt.reduceFunction = fn
        init = np.array(0 if fn == fb.ReduceWindowFunction.ADD else (1 if fn == fb.ReduceWindowFunction.MUL else
                        (-1e30 if fn == fb.ReduceWindowFunction.MAXIMUM else 2**31 - 1)), np.float32 if src == x else np.int32)
        m.op("REDUCE_WINDOW", [src, m.const(f"init{i}", init), m.const(f"w{i}", np.array(win, np.int64)),
                               m.const(f"s{i}", np.array(st, np.int64)), m.const(f"d{i}", np.array(dil, np.int64))], [o],
             options2_type="ReduceWindowOptions", options2=opt)
        outs.append(o)
    m.output(*outs)
    return m.build(), [randn(2, 7, 9, 3), RNG.integers(-4, 5, (5, 6)).astype(np.int32)]

@case("q_i16_pot_add_sub")
def _():
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    a = m.input("a", [2, 3, 8], np.int16, quant=(2.0 ** -12, 0))
    b = m.input("b", [2, 3, 8], np.int16, quant=(2.0 ** -10, 0))
    c = m.input("c", [1, 8], np.int16, quant=(2.0 ** -10, 0))
    o1 = m.tensor("add", [2, 3, 8], np.int16, quant=(2.0 ** -10, 0))
    o2 = m.tensor("sub", [2, 3, 8], np.int16, quant=(2.0 ** -10, 0))
    o3 = m.tensor("sub_bc", [2, 3, 8], np.int16, quant=(2.0 ** -10, 0))
    o4 = m.tensor("add_relu", [2, 3, 8], np.int16, quant=(2.0 ** -10, 0))
    def add_opt(act=fb.ActivationFunctionType.NONE):
        o = fb.AddOptionsT(); o.potScaleInt16 = True; o.fusedActivationFunction = act; return o
    def sub_opt():
        o = fb.SubOptionsT(); o.potScaleInt16 = True; return o
    m.op("ADD", [a, b], [o1], "AddOptions", add_opt())
    m.op("SUB", [b, a], [o2], "SubOptions", sub_opt())
    m.op("SUB", [a, c], [o3], "SubOptions", sub_opt())
    m.op("ADD", [b, a], [o4], "AddOptions", add_opt(fb.ActivationFunctionType.RELU))
    m.output(o1, o2, o3, o4)
    ri = lambda *sh: RNG.integers(-32768, 32768, sh).astype(np.int16)
    return m.build(), [ri(2, 3, 8), ri(2, 3, 8), ri(1, 8)]

@case("q_per_channel_quantize")
def _():
    m = hand_model()
    x = m.input("x", [2, 3, 4], np.float32)
    s1 = np.array([0.01, 0.02, 0.05], np.float32)
    q1 = m.tensor("q1", [2, 3, 4], np.int8, quant=(s1, np.array([0, 3, -5]), 1))
    s2 = np.array([0.004, 0.01, 0.03, 0.002], np.float32)
    q2 = m.tensor("q2", [2, 3, 4], np.int16, quant=(s2, np.zeros(4, np.int64), 2))
    d1 = m.tensor("d1", [2, 3, 4], np.float32)
    w = m.const("w", RNG.integers(-127, 128, (4, 3)).astype(np.int8),
                quant=(np.array([0.1, 0.2, 0.3, 0.05], np.float32), np.zeros(4, np.int64), 0))
    d2 = m.tensor("d2", [4, 3], np.float32)
    m.op("QUANTIZE", [x], [q1])
    m.op("QUANTIZE", [x], [q2])
    m.op("DEQUANTIZE", [q1], [d1])
    m.op("DEQUANTIZE", [w], [d2])
    m.output(q1, q2, d1, d2)
    return m.build(), [randn(2, 3, 4)]

def _rnn_weights(m, prefix, units, in_size):
    return (m.const(prefix + "w", randn(units, in_size, scale=0.4)), m.const(prefix + "r", randn(units, units, scale=0.3)),
            m.const(prefix + "b", randn(units, scale=0.2)))


@case("rnn")
def _():
    from ai_edge_litert import schema_py_generated as fb
    INVOKES["rnn"] = 3
    m = hand_model()
    x = m.input("x", [2, 5], np.float32)
    w, r, b = _rnn_weights(m, "", 4, 5)
    h = m.tensor("h", [2, 4], np.float32, variable=True)
    o = m.tensor("o", [2, 4], np.float32)
    opt = fb.RNNOptionsT(); opt.fusedActivationFunction = fb.ActivationFunctionType.TANH
    m.op("RNN", [x, w, r, b, h], [o], "RNNOptions", opt)
    m.output(o)
    return m.build(), [randn(2, 5)]


def _q8(m, name, *shape, scale=0.4):
    w = randn(*shape, scale=scale)
    s = float(np.abs(w).max() / 127)
    return m.const(name, np.clip(np.round(w / s), -127, 127).astype(np.int8), quant=(s, 0))


@case("hybrid_rnn")
def _():
    from ai_edge_litert import schema_py_generated as fb
    INVOKES["hybrid_rnn"] = 3
    m = hand_model()
    x = m.input("x", [2, 5], np.float32)
    xs = m.input("xs", [3, 2, 5], np.float32)
    outs = []
    for i, asym in enumerate([False, True]):
        h = m.tensor(f"h{i}", [2, 4], np.float32, variable=True)
        o = m.tensor(f"o{i}", [2, 4], np.float32)
        opt = fb.RNNOptionsT(); opt.fusedActivationFunction = fb.ActivationFunctionType.TANH; opt.asymmetricQuantizeInputs = asym
        m.op("RNN", [x, _q8(m, f"w{i}", 4, 5), _q8(m, f"r{i}", 4, 4, scale=0.3), m.const(f"b{i}", randn(4, scale=0.2)), h], [o],
             "RNNOptions", opt)
        outs.append(o)
    for i, tm in enumerate([True, False]):
        h = m.tensor(f"sh{i}", [2 if tm else 3, 4], np.float32, variable=True)
        o = m.tensor(f"so{i}", [3, 2, 4], np.float32)
        opt = fb.SequenceRNNOptionsT(); opt.timeMajor = tm; opt.asymmetricQuantizeInputs = not tm
        opt.fusedActivationFunction = fb.ActivationFunctionType.RELU
        m.op("UNIDIRECTIONAL_SEQUENCE_RNN", [xs, _q8(m, f"sw{i}", 4, 5), _q8(m, f"sr{i}", 4, 4, scale=0.3),
                                             m.const(f"sb{i}", randn(4, scale=0.2)), h], [o], "SequenceRNNOptions", opt)
        outs.append(o)
    m.output(*outs)
    return m.build(), [randn(2, 5), randn(3, 2, 5)]


@case("hybrid_bidirectional_rnn")
def _():
    # BIDIRECTIONAL_SEQUENCE_RNN with int8 weights (EvalHybrid): time / batch major, merge, aux input with
    # and without aux weights, symmetric / asymmetric input quantization. (Upstream segfaults on time-major
    # with symmetric quantization, so time-major cases use asymmetric inputs.)
    from ai_edge_litert import schema_py_generated as fb
    INVOKES["hybrid_bidirectional_rnn"] = 2
    m = hand_model()
    x = m.input("x", [4, 2, 5], np.float32)
    aux = m.input("aux", [4, 2, 5], np.float32)
    outs = []
    for i, (tm, merge, use_aux, aux_w, asym) in enumerate([(True, True, False, False, True), (False, False, False, False, True),
                                                           (True, False, True, True, True), (False, True, True, True, False),
                                                           (False, False, True, False, False)]):
        fw = [_q8(m, f"fw{i}", 3, 5), _q8(m, f"fr{i}", 3, 3, scale=0.3), m.const(f"fb{i}", randn(3, scale=0.2))]
        bw = [_q8(m, f"bw{i}", 4, 5), _q8(m, f"br{i}", 4, 4, scale=0.3), m.const(f"bb{i}", randn(4, scale=0.2))]
        batch = 2 if tm else 4
        fh = m.tensor(f"fh{i}", [batch, 3], np.float32, variable=True)
        bh = m.tensor(f"bh{i}", [batch, 4], np.float32, variable=True)
        fa = _q8(m, f"fa{i}", 3, 5, scale=0.3) if aux_w else -1
        ba = _q8(m, f"ba{i}", 4, 5, scale=0.3) if aux_w else -1
        ins = [x, *fw, fh, *bw, bh, aux if use_aux else -1, fa, ba]
        o1 = m.tensor(f"fo{i}", [4, 2, 7 if merge else 3], np.float32)
        res = [o1]
        if not merge:
            res.append(m.tensor(f"bo{i}", [4, 2, 4], np.float32))
        opt = fb.BidirectionalSequenceRNNOptionsT(); opt.timeMajor = tm; opt.mergeOutputs = merge
        opt.asymmetricQuantizeInputs = asym
        opt.fusedActivationFunction = fb.ActivationFunctionType.TANH
        m.op("BIDIRECTIONAL_SEQUENCE_RNN", ins, res, "BidirectionalSequenceRNNOptions", opt)
        outs.extend(res)
    m.output(*outs)
    return m.build(), [randn(4, 2, 5), randn(4, 2, 5)]


@case("hybrid_svdf")
def _():
    from ai_edge_litert import schema_py_generated as fb
    INVOKES["hybrid_svdf"] = 4
    m = hand_model()
    x = m.input("x", [2, 6], np.float32)
    outs = []
    for i, (rank, units, memory, asym) in enumerate([(1, 4, 5, False), (2, 3, 4, True)]):
        filters = rank * units
        st = m.tensor(f"st{i}", [2, memory * filters], np.float32, variable=True)
        o = m.tensor(f"o{i}", [2, units], np.float32)
        opt = fb.SVDFOptionsT(); opt.rank = rank; opt.asymmetricQuantizeInputs = asym
        opt.fusedActivationFunction = fb.ActivationFunctionType.RELU
        m.op("SVDF", [x, _q8(m, f"wf{i}", filters, 6), _q8(m, f"wt{i}", filters, memory), m.const(f"b{i}", randn(units, scale=0.2)), st],
             [o], "SVDFOptions", opt)
        outs.append(o)
    m.output(*outs)
    return m.build(), [randn(2, 6)]


@case("sequence_rnn")
def _():
    from ai_edge_litert import schema_py_generated as fb
    INVOKES["sequence_rnn"] = 2
    m = hand_model()
    x = m.input("x", [3, 2, 5], np.float32)
    outs = []
    for i, tm in enumerate([True, False]):
        w, r, b = _rnn_weights(m, f"s{i}", 4, 5)
        h = m.tensor(f"h{i}", [2 if tm else 3, 4], np.float32, variable=True)
        o = m.tensor(f"o{i}", [3, 2, 4], np.float32)
        opt = fb.SequenceRNNOptionsT(); opt.timeMajor = tm
        opt.fusedActivationFunction = fb.ActivationFunctionType.RELU if tm else fb.ActivationFunctionType.TANH
        m.op("UNIDIRECTIONAL_SEQUENCE_RNN", [x, w, r, b, h], [o], "SequenceRNNOptions", opt)
        outs.append(o)
    m.output(*outs)
    return m.build(), [randn(3, 2, 5)]


@case("bidirectional_rnn")
def _():
    from ai_edge_litert import schema_py_generated as fb
    INVOKES["bidirectional_rnn"] = 2
    m = hand_model()
    x = m.input("x", [4, 2, 5], np.float32)
    aux = m.input("aux", [4, 2, 5], np.float32)
    outs = []
    for i, (tm, merge, use_aux, aux_w) in enumerate([(True, True, False, False), (False, False, False, False),
                                                     (True, False, True, False), (False, True, True, True)]):
        fw = _rnn_weights(m, f"f{i}", 3, 5)
        bw = _rnn_weights(m, f"b{i}", 4, 5)
        batch, time = (2, 4) if tm else (4, 2)
        fh = m.tensor(f"fh{i}", [batch, 3], np.float32, variable=True)
        bh = m.tensor(f"bh{i}", [batch, 4], np.float32, variable=True)
        fa = m.const(f"fa{i}", randn(3, 5, scale=0.3)) if aux_w else -1
        ba = m.const(f"ba{i}", randn(4, 5, scale=0.3)) if aux_w else -1
        ins = [x, *fw, fh, *bw, bh, aux if use_aux else -1, fa, ba]
        o1 = m.tensor(f"fo{i}", [4, 2, 7 if merge else 3], np.float32)
        res = [o1]
        if not merge:
            res.append(m.tensor(f"bo{i}", [4, 2, 4], np.float32))
        opt = fb.BidirectionalSequenceRNNOptionsT(); opt.timeMajor = tm; opt.mergeOutputs = merge
        opt.fusedActivationFunction = fb.ActivationFunctionType.TANH
        m.op("BIDIRECTIONAL_SEQUENCE_RNN", ins, res, "BidirectionalSequenceRNNOptions", opt)
        outs.extend(res)
    m.output(*outs)
    return m.build(), [randn(4, 2, 5), randn(4, 2, 5)]

@case("svdf")
def _():
    from ai_edge_litert import schema_py_generated as fb
    INVOKES["svdf"] = 4
    m = hand_model()
    x = m.input("x", [2, 6], np.float32)
    outs = []
    for i, (rank, units, memory, bias) in enumerate([(1, 4, 5, True), (2, 3, 4, False)]):
        filters = rank * units
        wf = m.const(f"wf{i}", randn(filters, 6, scale=0.4))
        wt = m.const(f"wt{i}", randn(filters, memory, scale=0.4))
        b = m.const(f"b{i}", randn(units, scale=0.2)) if bias else -1
        st = m.tensor(f"st{i}", [2, memory * filters], np.float32, variable=True)
        o = m.tensor(f"o{i}", [2, units], np.float32)
        opt = fb.SVDFOptionsT(); opt.rank = rank
        opt.fusedActivationFunction = fb.ActivationFunctionType.RELU if bias else fb.ActivationFunctionType.NONE
        m.op("SVDF", [x, wf, wt, b, st], [o], "SVDFOptions", opt)
        outs.append(o)
    m.output(*outs)
    return m.build(), [randn(2, 6)]

@case("q_svdf_int8")
def _():
    # Full-integer SVDF (EvalIntegerSVDF): int8 input / weights_feature, int16 weights_time / state, int32 bias.
    from ai_edge_litert import schema_py_generated as fb
    INVOKES["q_svdf_int8"] = 4
    m = hand_model()
    x = m.input("x", [2, 6], np.int8, quant=(0.05, 3))
    outs = []
    for i, (rank, units, memory, bias) in enumerate([(1, 4, 5, True), (2, 3, 4, False)]):
        filters = rank * units
        wf = m.const(f"wf{i}", RNG.integers(-127, 128, (filters, 6)).astype(np.int8), quant=(0.01, 0))
        wt = m.const(f"wt{i}", RNG.integers(-20000, 20000, (filters, memory)).astype(np.int16), quant=(0.00005, 0))
        b = m.const(f"b{i}", RNG.integers(-5000, 5000, units).astype(np.int32), quant=(0.00001, 0)) if bias else -1
        st = m.tensor(f"st{i}", [2, memory * filters], np.int16, quant=(0.0002, 0), variable=True)
        o = m.tensor(f"o{i}", [2, units], np.int8, quant=(0.02, -5))
        opt = fb.SVDFOptionsT(); opt.rank = rank
        opt.fusedActivationFunction = fb.ActivationFunctionType.RELU
        m.op("SVDF", [x, wf, wt, b, st], [o], "SVDFOptions", opt)
        outs.append(o)
    m.output(*outs)
    return m.build(), [RNG.integers(-128, 128, (2, 6)).astype(np.int8)]

def _lstm_inputs(m, prefix, n_in, n_cell, n_out, batch, cifg=False, peephole=False, proj=False, proj_bias=False, ln=False,
                 q8=False):
    """The 20 (or 24 with layer norm) LSTM inputs after the input tensor (lstm_shared.h order). With `q8` the
    weight matrices and peephole vectors are int8 (dynamic-range / hybrid LSTM)."""
    c = lambda name, *shape, scale=0.3: m.const(prefix + name, randn(*shape, scale=scale))
    w = (lambda name, *shape, scale=0.3: _q8(m, prefix + name, *shape, scale=scale)) if q8 else c
    ins = [-1 if cifg else w("i2i", n_cell, n_in), w("i2f", n_cell, n_in), w("i2c", n_cell, n_in), w("i2o", n_cell, n_in),
           -1 if cifg else w("r2i", n_cell, n_out), w("r2f", n_cell, n_out), w("r2c", n_cell, n_out), w("r2o", n_cell, n_out),
           w("c2i", n_cell) if peephole and not cifg else -1, w("c2f", n_cell) if peephole else -1,
           w("c2o", n_cell) if peephole else -1,
           -1 if cifg else c("ib", n_cell, scale=0.1), c("fb", n_cell, scale=0.1), c("cb", n_cell, scale=0.1),
           c("ob", n_cell, scale=0.1),
           w("pw", n_out, n_cell) if proj else -1, c("pb", n_out, scale=0.1) if proj and proj_bias else -1,
           m.tensor(prefix + "os", [batch, n_out], np.float32, variable=True),
           m.tensor(prefix + "cs", [batch, n_cell], np.float32, variable=True)]
    if ln:
        ins += [-1 if cifg else m.const(prefix + "iln", 1 + randn(n_cell, scale=0.1)), m.const(prefix + "fln", 1 + randn(n_cell, scale=0.1)),
                m.const(prefix + "cln", 1 + randn(n_cell, scale=0.1)), m.const(prefix + "oln", 1 + randn(n_cell, scale=0.1))]
    return ins


@case("lstm_batch1")
def _():
    # Single-step LSTM ops with batch 1 (the GPU delegate's limit), run three times so the variable state carries:
    # peephole + projection with bias and clipping; CIFG + layer norm; plain.
    from ai_edge_litert import schema_py_generated as fb
    INVOKES["lstm_batch1"] = 3
    m = hand_model()
    x = m.input("x", [1, 5], np.float32)
    outs = []
    for i, (kw, n_cell, n_out, act, cc, pc) in enumerate([
            (dict(peephole=True, proj=True, proj_bias=True), 8, 4, "TANH", 1.5, 0.8),
            (dict(cifg=True, ln=True), 8, 8, "TANH", 0.0, 0.0),
            (dict(), 6, 6, "TANH", 0.0, 0.0)]):
        o = m.tensor(f"o{i}", [1, n_out], np.float32)
        opt = fb.LSTMOptionsT(); opt.fusedActivationFunction = getattr(fb.ActivationFunctionType, act)
        opt.cellClip = cc; opt.projClip = pc
        m.op("LSTM", [x] + _lstm_inputs(m, "l%d" % i, 5, n_cell, n_out, 1, **kw), [o], "LSTMOptions", opt)
        outs.append(o)
    m.output(*outs)
    return m.build(), [randn(1, 5)]


@case("lstm_hybrid_batch1")
def _():
    # Batch-1 LSTM ops with int8 weights (dynamic-range / hybrid kernel on the CPU), three stateful invokes: peephole +
    # projection, and CIFG + layer norm. The GPU delegate runs them in float (FULLY_CONNECTED_INT8 weights).
    from ai_edge_litert import schema_py_generated as fb
    INVOKES["lstm_hybrid_batch1"] = 3
    m = hand_model()
    x = m.input("x", [1, 5], np.float32)
    outs = []
    for i, (kw, n_cell, n_out) in enumerate([(dict(peephole=True, proj=True), 8, 4), (dict(cifg=True, ln=True), 8, 8)]):
        o = m.tensor(f"o{i}", [1, n_out], np.float32)
        opt = fb.LSTMOptionsT(); opt.fusedActivationFunction = fb.ActivationFunctionType.TANH
        m.op("LSTM", [x] + _lstm_inputs(m, "h%d" % i, 5, n_cell, n_out, 1, q8=True, **kw), [o], "LSTMOptions", opt)
        outs.append(o)
    m.output(*outs)
    return m.build(), [randn(1, 5)]


@case("lstm_variants")
def _():
    from ai_edge_litert import schema_py_generated as fb
    INVOKES["lstm_variants"] = 3
    m = hand_model()
    x2 = m.input("x2", [2, 5], np.float32)
    x3 = m.input("x3", [3, 2, 5], np.float32)
    outs = []
    # LSTM op (single step): peephole + projection with bias, clipping.
    o = m.tensor("o0", [2, 3], np.float32)
    opt = fb.LSTMOptionsT(); opt.fusedActivationFunction = fb.ActivationFunctionType.TANH; opt.cellClip = 1.5; opt.projClip = 0.8
    m.op("LSTM", [x2] + _lstm_inputs(m, "a", 5, 4, 3, 2, peephole=True, proj=True, proj_bias=True), [o], "LSTMOptions", opt)
    outs.append(o)
    # LSTM op: CIFG + layer norm (24 inputs).
    o = m.tensor("o1", [2, 4], np.float32)
    opt = fb.LSTMOptionsT(); opt.fusedActivationFunction = fb.ActivationFunctionType.TANH
    m.op("LSTM", [x2] + _lstm_inputs(m, "b", 5, 4, 4, 2, cifg=True, ln=True), [o], "LSTMOptions", opt)
    outs.append(o)
    # Sequence LSTM, batch-major: CIFG + peephole + projection (no bias) + layer norm.
    o = m.tensor("o2", [3, 2, 3], np.float32)
    opt = fb.UnidirectionalSequenceLSTMOptionsT(); opt.fusedActivationFunction = fb.ActivationFunctionType.TANH
    opt.timeMajor = False; opt.cellClip = 2.0
    m.op("UNIDIRECTIONAL_SEQUENCE_LSTM", [x3] + _lstm_inputs(m, "c", 5, 6, 3, 3, cifg=True, peephole=True, proj=True, ln=True), [o],
         "UnidirectionalSequenceLSTMOptions", opt)
    outs.append(o)
    # Sequence LSTM, time-major, full gates + layer norm, sigmoid-free relu activation.
    o = m.tensor("o3", [3, 2, 4], np.float32)
    opt = fb.UnidirectionalSequenceLSTMOptionsT(); opt.fusedActivationFunction = fb.ActivationFunctionType.RELU6
    opt.timeMajor = True
    m.op("UNIDIRECTIONAL_SEQUENCE_LSTM", [x3] + _lstm_inputs(m, "d", 5, 4, 4, 2, peephole=True, ln=True), [o],
         "UnidirectionalSequenceLSTMOptions", opt)
    outs.append(o)
    m.output(*outs)
    return m.build(), [randn(2, 5), randn(3, 2, 5)]

@case("bidirectional_lstm")
def _():
    from ai_edge_litert import schema_py_generated as fb
    INVOKES["bidirectional_lstm"] = 2
    m = hand_model()
    x = m.input("x", [3, 2, 5], np.float32)
    aux = m.input("aux", [3, 2, 5], np.float32)
    outs = []
    for i, (tm, merge, use_aux, aux_w, kw) in enumerate([
            (True, True, False, False, dict(peephole=True)),
            (False, False, False, False, dict(cifg=True, proj=True, proj_bias=True)),
            (True, False, True, True, dict()),
            (False, True, True, False, dict(cifg=True, peephole=True))]):
        batch = 2 if tm else 3
        fw = _lstm_inputs(m, f"f{i}", 5, 4, 3 if kw.get("proj") else 4, batch, **kw)
        bw_in = 5
        fo = 3 if kw.get("proj") else 4
        bw = _lstm_inputs(m, f"b{i}", bw_in, 4, fo, batch, **kw)
        states = [fw[17], fw[18], bw[17], bw[18]]
        def aux_ws(prefix, n_cell):
            if not aux_w:
                return [-1] * 4
            return [-1 if kw.get("cifg") else m.const(prefix + "a0", randn(n_cell, 5, scale=0.3))] + \
                   [m.const(prefix + f"a{j}", randn(n_cell, 5, scale=0.3)) for j in (1, 2, 3)]
        ins = [x] + fw[:17] + bw[:17] + states + [aux if use_aux else -1] + aux_ws(f"fa{i}", 4) + aux_ws(f"ba{i}", 4)
        o1 = m.tensor(f"fo{i}", [3, 2, 2 * fo if merge else fo], np.float32)
        res = [o1] if merge else [o1, m.tensor(f"bo{i}", [3, 2, fo], np.float32)]
        opt = fb.BidirectionalSequenceLSTMOptionsT(); opt.timeMajor = tm; opt.mergeOutputs = merge
        opt.fusedActivationFunction = fb.ActivationFunctionType.TANH; opt.cellClip = 3.0
        m.op("BIDIRECTIONAL_SEQUENCE_LSTM", ins, res, "BidirectionalSequenceLSTMOptions", opt)
        outs.extend(res)
    m.output(*outs)
    return m.build(), [randn(3, 2, 5), randn(3, 2, 5)]

@case("hybrid_bidirectional_lstm")
def _():
    # BIDIRECTIONAL_SEQUENCE_LSTM with int8 weights (lstm_eval::EvalHybrid in both directions).
    from ai_edge_litert import schema_py_generated as fb
    INVOKES["hybrid_bidirectional_lstm"] = 2
    m = hand_model()
    x = m.input("x", [3, 2, 5], np.float32)
    aux = m.input("aux", [3, 2, 5], np.float32)
    outs = []
    for i, (tm, merge, use_aux, aux_w, asym, kw) in enumerate([
            (True, True, False, False, False, dict(peephole=True)),
            (False, False, False, False, True, dict(cifg=True, proj=True, proj_bias=True)),
            (True, False, True, True, True, dict()),
            # Not batch-major + merge_outputs: upstream's batch-major hybrid loop offsets the states by the output
            # width (2 * n_output when merged), which runs past the state tensors.
            (False, False, True, False, False, dict(cifg=True, peephole=True))]):
        batch = 2 if tm else 3
        fo = 3 if kw.get("proj") else 4
        fw = _lstm_inputs(m, f"f{i}", 5, 4, fo, batch, q8=True, **kw)
        bw = _lstm_inputs(m, f"b{i}", 5, 4, fo, batch, q8=True, **kw)
        states = [fw[17], fw[18], bw[17], bw[18]]
        def aux_ws(prefix, n_cell):
            if not aux_w:
                return [-1] * 4
            return [-1 if kw.get("cifg") else _q8(m, prefix + "a0", n_cell, 5, scale=0.3)] + \
                   [_q8(m, prefix + f"a{j}", n_cell, 5, scale=0.3) for j in (1, 2, 3)]
        ins = [x] + fw[:17] + bw[:17] + states + [aux if use_aux else -1] + aux_ws(f"fa{i}", 4) + aux_ws(f"ba{i}", 4)
        o1 = m.tensor(f"fo{i}", [3, 2, 2 * fo if merge else fo], np.float32)
        res = [o1] if merge else [o1, m.tensor(f"bo{i}", [3, 2, fo], np.float32)]
        opt = fb.BidirectionalSequenceLSTMOptionsT(); opt.timeMajor = tm; opt.mergeOutputs = merge
        opt.asymmetricQuantizeInputs = asym
        opt.fusedActivationFunction = fb.ActivationFunctionType.TANH; opt.cellClip = 3.0
        m.op("BIDIRECTIONAL_SEQUENCE_LSTM", ins, res, "BidirectionalSequenceLSTMOptions", opt)
        outs.extend(res)
    m.output(*outs)
    return m.build(), [randn(3, 2, 5), randn(3, 2, 5)]

def _int_lstm(m, prefix, x, n_in, n_cell, n_out, batch, cifg=False, peephole=False, proj=False, ln=False, cell_clip=0.0,
              proj_clip=0.0, seq=True, tm=False, out_shape=None, x8=False):
    """A full-integer LSTM op with hand-picked quantization: 8x8 -> 16 (5 intermediates) or, with x8,
    8x8 -> 8 (12 intermediates, cell state scale 2^-15)."""
    from ai_edge_litert import schema_py_generated as fb
    q8 = lambda name, *shape, s=0.02: m.const(prefix + name, RNG.integers(-127, 128, shape).astype(np.int8), quant=(s, 0))
    q16 = lambda name, *shape, s=2.0 ** -10: m.const(prefix + name, RNG.integers(-20000, 20000, shape).astype(np.int16), quant=(s, 0))
    b32 = lambda name, *shape: m.const(prefix + name, RNG.integers(-30000, 30000, shape).astype(np.int32), quant=(1e-5, 0))
    ins = [x, -1 if cifg else q8("i2i", n_cell, n_in), q8("i2f", n_cell, n_in), q8("i2c", n_cell, n_in), q8("i2o", n_cell, n_in),
           -1 if cifg else q8("r2i", n_cell, n_out), q8("r2f", n_cell, n_out), q8("r2c", n_cell, n_out), q8("r2o", n_cell, n_out),
           q16("c2i", n_cell) if peephole and not cifg else -1, q16("c2f", n_cell) if peephole else -1,
           q16("c2o", n_cell) if peephole else -1,
           -1 if cifg else b32("ib", n_cell), b32("fb", n_cell), b32("cb", n_cell), b32("ob", n_cell),
           q8("pw", n_out, n_cell) if proj else -1, b32("pb", n_out) if proj else -1,
           m.tensor(prefix + "os", [batch, n_out], np.int8, quant=(0.03, 2), variable=True),
           m.tensor(prefix + "cs", [batch, n_cell], np.int16, quant=(2.0 ** (-15 if x8 else -11), 0), variable=True)]
    if ln:
        ins += [-1 if cifg else q16("lni", n_cell, s=2.0 ** -12), q16("lnf", n_cell, s=2.0 ** -12),
                q16("lnc", n_cell, s=2.0 ** -12), q16("lno", n_cell, s=2.0 ** -12)]
    if x8:
        inter = [m.tensor(prefix + f"inter{k}", [0], np.int16, quant=(2.0 ** -12, 0)) if k % 3 == 0 else
                 m.tensor(prefix + f"inter{k}", [0], np.int8, quant=(0.04 + 0.005 * k, k % 5 - 2)) for k in range(12)]
    else:
        inter = [m.tensor(prefix + f"inter{k}", [0], np.int16, quant=(0.0007 + 0.0001 * k, 0)) for k in range(4)]
        inter.append(m.tensor(prefix + "hidden", [0], np.int8, quant=(0.006, -3)))
    o = m.tensor(prefix + "out", out_shape, np.int8, quant=(0.03, 2))
    if seq:
        opt = fb.UnidirectionalSequenceLSTMOptionsT(); opt.timeMajor = tm
        opt.fusedActivationFunction = fb.ActivationFunctionType.TANH; opt.cellClip = cell_clip; opt.projClip = proj_clip
        m.op("UNIDIRECTIONAL_SEQUENCE_LSTM", ins, [o], "UnidirectionalSequenceLSTMOptions", opt, intermediates=inter)
    else:
        opt = fb.LSTMOptionsT(); opt.fusedActivationFunction = fb.ActivationFunctionType.TANH
        opt.cellClip = cell_clip; opt.projClip = proj_clip
        m.op("LSTM", ins, [o], "LSTMOptions", opt, intermediates=inter)
    return o


@case("q_lstm_int8")
def _():
    # Full-integer UNIDIRECTIONAL_SEQUENCE_LSTM / LSTM (8x8 -> 16): plain, layer norm, CIFG, peephole, projection, clips.
    INVOKES["q_lstm_int8"] = 2
    m = hand_model()
    xs = m.input("xs", [2, 3, 6], np.int8, quant=(0.04, -1))
    x1 = m.input("x1", [2, 6], np.int8, quant=(0.04, -1))
    outs = [
        _int_lstm(m, "a", xs, 6, 8, 8, 2, out_shape=[2, 3, 8]),
        _int_lstm(m, "b", xs, 6, 8, 8, 3, tm=True, ln=True, peephole=True, cell_clip=2.0, out_shape=[2, 3, 8]),
        _int_lstm(m, "c", xs, 6, 8, 4, 2, cifg=True, ln=True, peephole=True, proj=True, proj_clip=1.5, out_shape=[2, 3, 4]),
        _int_lstm(m, "d", x1, 6, 8, 8, 2, ln=True, seq=False, out_shape=[2, 8]),
    ]
    m.output(*outs)
    return m.build(), [RNG.integers(-128, 128, (2, 3, 6)).astype(np.int8), RNG.integers(-128, 128, (2, 6)).astype(np.int8)]


@case("q_lstm_int8x8_8")
def _():
    # Full-integer LSTM op, 8x8 -> 8 (12 intermediates): CIFG and non-CIFG (input gate ignored upstream), clips.
    INVOKES["q_lstm_int8x8_8"] = 3
    m = hand_model()
    x1 = m.input("x1", [2, 6], np.int8, quant=(0.04, -1))
    outs = [
        _int_lstm(m, "a", x1, 6, 8, 4, 2, cifg=True, ln=True, proj=True, seq=False, out_shape=[2, 4], x8=True),
        _int_lstm(m, "b", x1, 6, 8, 8, 2, ln=True, proj=True, seq=False, cell_clip=0.5, proj_clip=1.0, out_shape=[2, 8], x8=True),
    ]
    m.output(*outs)
    return m.build(), [RNG.integers(-128, 128, (2, 6)).astype(np.int8)]


@case("lstm_basic")
def _():
    # LSTM with kernel_type BASIC (lstm.cc basic::Eval -> optimized_ops::LstmCell): float and quantized
    # (uint8 activations, int16 state with 4 integer bits).
    from ai_edge_litert import schema_py_generated as fb
    INVOKES["lstm_basic"] = 3
    m = hand_model()
    batch, n_in, depth = 2, 5, 4
    x = m.input("x", [batch, n_in], np.float32)
    pa = m.input("pa", [batch, depth], np.float32)
    ps = m.input("ps", [batch, depth], np.float32)
    xq = m.input("xq", [batch, n_in], np.uint8, quant=(1.0 / 128, 128))
    paq = m.input("paq", [batch, depth], np.uint8, quant=(1.0 / 128, 128))
    psq = m.input("psq", [batch, depth], np.int16, quant=(2.0 ** -11, 0))
    outs = []
    for i, (xi, ai, si, q) in enumerate([(x, pa, ps, False), (xq, paq, psq, True)]):
        if q:
            w = m.const(f"w{i}", RNG.integers(0, 256, (4 * depth, n_in + depth)).astype(np.uint8), quant=(0.01, 120))
            b = m.const(f"b{i}", RNG.integers(-2000, 2000, 4 * depth).astype(np.int32), quant=(0.01 / 128, 0))
            oa = m.tensor(f"oa{i}", [batch, depth], np.uint8, quant=(1.0 / 128, 128))
            os_ = m.tensor(f"os{i}", [batch, depth], np.int16, quant=(2.0 ** -11, 0))
            ct = m.tensor(f"ct{i}", [batch, n_in + depth], np.uint8, quant=(1.0 / 128, 128))
            at = m.tensor(f"at{i}", [batch, 4 * depth], np.int16, quant=(2.0 ** -12, 0))
        else:
            w = m.const(f"w{i}", randn(4 * depth, n_in + depth, scale=0.4))
            b = m.const(f"b{i}", randn(4 * depth, scale=0.2))
            oa, os_ = m.tensor(f"oa{i}", [batch, depth], np.float32), m.tensor(f"os{i}", [batch, depth], np.float32)
            ct = m.tensor(f"ct{i}", [batch, n_in + depth], np.float32)
            at = m.tensor(f"at{i}", [batch, 4 * depth], np.float32)
        opt = fb.LSTMOptionsT(); opt.kernelType = fb.LSTMKernelType.BASIC
        opt.fusedActivationFunction = fb.ActivationFunctionType.TANH
        m.op("LSTM", [xi, ai, w, b, si], [oa, os_, ct, at], "LSTMOptions", opt)
        outs += [oa, os_]
    m.output(*outs)
    return m.build(), [randn(batch, n_in), randn(batch, depth, scale=0.5), randn(batch, depth, scale=0.5),
                       RNG.integers(0, 256, (batch, n_in)).astype(np.uint8), RNG.integers(0, 256, (batch, depth)).astype(np.uint8),
                       RNG.integers(-8000, 8000, (batch, depth)).astype(np.int16)]


# ---------------------------------------------------------------- control flow & resource variables
@case("while_static")
def _():
    INVOKES["while_static"] = 2
    def f(x, n):
        i0 = tf.constant(0)
        _, y = tf.while_loop(lambda i, y: i < n[0], lambda i, y: (i + 1, y * 0.75 + 1.0), [i0, x])
        return y
    return convert(f, [spec(2, 3), spec(1, dtype=tf.int32)]), [randn(2, 3), np.array([5], np.int32)]


@case("while_dynamic")
def _():
    INVOKES["while_dynamic"] = 2
    def f(x):
        i0 = tf.constant(0)
        _, y = tf.while_loop(lambda i, y: i < 3, lambda i, y: (i + 1, tf.concat([y, y * 2.0], 0)), [i0, x],
                             shape_invariants=[i0.shape, tf.TensorShape([None, 2])])
        return y
    return convert(f, [spec(1, 2)]), [randn(1, 2)]


@case("if_static")
def _():
    INVOKES["if_static"] = 2
    f = lambda p, a, b: tf.cond(p[0] > 0.0, lambda: a * 2.0 + b, lambda: a - b)
    return convert(f, [spec(1), spec(2, 3), spec(2, 3)]), [np.array([-1.0], np.float32), randn(2, 3), randn(2, 3)]


@case("if_static_then")
def _():
    INVOKES["if_static_then"] = 2
    f = lambda p, a, b: tf.cond(p[0] > 0.0, lambda: a * 2.0 + b, lambda: a - b)
    return convert(f, [spec(1), spec(2, 3), spec(2, 3)]), [np.array([1.0], np.float32), randn(2, 3), randn(2, 3)]


@case("if_dynamic")
def _():
    INVOKES["if_dynamic"] = 2
    f = lambda p, a: tf.cond(p[0] > 0.0, lambda: tf.concat([a, a], 0), lambda: a * 3.0)
    return convert(f, [spec(1), spec(2, 3)]), [np.array([1.0], np.float32), randn(2, 3)]


def _resource_model():
    class M(tf.Module):
        def __init__(self):
            super().__init__()
            self.v = tf.Variable(tf.ones([2, 3]) * 0.5)

        @tf.function(input_signature=[tf.TensorSpec([2, 3], tf.float32)])
        def __call__(self, x):
            self.v.assign(self.v * 0.5 + x)
            return self.v.read_value() + 1.0
    m = M()
    conv = tf.lite.TFLiteConverter.from_concrete_functions([m.__call__.get_concrete_function()], m)
    conv.experimental_enable_resource_variables = True
    return conv.convert()


@case("resource_variable")
def _():
    INVOKES["resource_variable"] = 3
    return _resource_model(), [randn(2, 3)]


# ---------------------------------------------------------------- string tensors and hashtables
def strs(*words):
    return np.array([w.encode() for w in words], dtype="S")


def sspec(*shape):
    return tf.TensorSpec(shape, tf.string)


@case("string_gather")
def _():
    return convert(lambda s, i: tf.gather(s, i), [sspec(6), spec(4, dtype=tf.int32)]), \
        [strs("a", "", "hello", "world", "\u00e9t\u00e9", "zz"), np.array([4, 0, 2, 1], np.int32)]


@case("string_reshape")
def _():
    return convert(lambda s: tf.expand_dims(tf.reshape(s, [2, 3]), 0), [sspec(6)]), \
        [strs("one", "two", "three", "four", "five", "six")]


@case("string_compare")
def _():
    def f(a, b):
        return tf.equal(a, b), tf.not_equal(a, b), tf.equal(a, tf.constant("same"))
    return convert(f, [sspec(5), sspec(5)]), [strs("same", "x", "", "abc", "ab"), strs("same", "y", "", "abd", "abc")]


@case("string_tile_slice")
def _():
    def f(s):
        t = tf.tile(s, [2, 2])
        return t, tf.slice(t, [1, 1], [2, 3]), t[::2, 1:]
    return convert(f, [sspec(2, 3)]), [np.array([[b"a", b"bb", b"ccc"], [b"dddd", b"", b"f"]], dtype="S")]


@case("string_gather_nd")
def _():
    return convert(lambda s, i: tf.gather_nd(s, i), [sspec(3, 2), spec(4, 2, dtype=tf.int32)]), \
        [np.array([[b"r0c0", b"r0c1"], [b"r1c0", b"r1c1"], [b"r2c0", b""]], dtype="S"),
         np.array([[2, 1], [0, 0], [1, 1], [2, 0]], np.int32)]


@case("string_fill")
def _():
    return convert(lambda d, v: tf.fill(d, v), [spec(2, dtype=tf.int32), sspec()]), \
        [np.array([2, 3], np.int32), np.array(b"fill me", dtype="S")]


class _TableModule(tf.Module):
    def __init__(self):
        super().__init__()
        self.s2i = tf.lookup.StaticHashTable(tf.lookup.KeyValueTensorInitializer(
            tf.constant(["cat", "dog", "", "bird"]), tf.constant([1, 2, 3, 4], tf.int64)), -1)
        self.i2s = tf.lookup.StaticHashTable(tf.lookup.KeyValueTensorInitializer(
            tf.constant([10, 20, 30], tf.int64), tf.constant(["ten", "twenty", "thirty"])), "none")

    @tf.function(input_signature=[sspec(5), tf.TensorSpec([4], tf.int64)])
    def f(self, words, ids):
        return self.s2i.lookup(words), self.i2s.lookup(ids), self.s2i.size()


@case("hashtable")
def _():
    global LAST_ARG_NAMES
    m = _TableModule()
    LAST_ARG_NAMES = ["words", "ids"]
    conv = tf.lite.TFLiteConverter.from_concrete_functions([m.f.get_concrete_function()], m)
    return conv.convert(), [strs("dog", "fish", "", "cat", "bird"), np.array([20, 5, 10, 30], np.int64)]


@case("hashtable_lookup")
def _():
    from hand_model import STRING
    m = hand_model()
    lookup = m.input("lookup", [6], np.int32)
    keys = m.const("keys", np.array([-3, 2, 7, 11], np.int32))
    svals = m.const("svals", [b"minus three", b"two", b"", b"eleven"], STRING)
    fvals = m.const("fvals", randn(4, 3))
    out_s, hits_s = m.tensor("out_s", [6], STRING), m.tensor("hits_s", [6], np.uint8)
    out_f, hits_f = m.tensor("out_f", [6, 3], np.float32), m.tensor("hits_f", [6], np.uint8)
    m.op("HASHTABLE_LOOKUP", [lookup, keys, svals], [out_s, hits_s])
    m.op("HASHTABLE_LOOKUP", [lookup, keys, fvals], [out_f, hits_f])
    m.output(out_s, hits_s, out_f, hits_f)
    return m.build(), [np.array([2, 5, 11, -3, 7, 100], np.int32)]


@case("skip_gram")
def _():
    from ai_edge_litert import schema_py_generated as fb
    from hand_model import STRING
    m = hand_model()
    x = m.input("x", [1], STRING)
    outs = []
    for i, (ngram, skip, all_) in enumerate([(3, 1, True), (2, 2, False), (4, 0, True)]):
        o = m.tensor(f"o{i}", [1], STRING)
        opt = fb.SkipGramOptionsT()
        opt.ngramSize, opt.maxSkipSize, opt.includeAllNgrams = ngram, skip, all_
        m.op("SKIP_GRAM", [x], [o], "SkipGramOptions", opt)
        outs.append(o)
    m.output(*outs)
    return m.build(), [strs("the quick  brown\tfox jumps over")]


@case("lsh_projection")
def _():
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    x = m.input("x", [5, 3], np.float32)
    w = m.input("w", [5], np.float32)
    hsh = m.const("hash", randn(4, 6))
    outs = []
    for i, (kind, weighted) in enumerate([(fb.LSHProjectionType.SPARSE, True), (fb.LSHProjectionType.DENSE, True),
                                          (fb.LSHProjectionType.SPARSE, False), (fb.LSHProjectionType.DENSE, False)]):
        o = m.tensor(f"o{i}", [4 if kind == fb.LSHProjectionType.SPARSE else 24], np.int32)
        opt = fb.LSHProjectionOptionsT()
        opt.type = kind
        m.op("LSH_PROJECTION", [hsh, x, w] if weighted else [hsh, x], [o], "LSHProjectionOptions", opt)
        outs.append(o)
    m.output(*outs)
    return m.build(), [randn(5, 3), np.abs(randn(5)) + 0.1]


@case("embedding_lookup_sparse")
def _():
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    ids = m.input("ids", [6], np.int32)
    weights = m.input("weights", [6], np.float32)
    indices = m.const("indices", np.array([[0, 0], [0, 1], [1, 0], [2, 0], [2, 1], [2, 2]], np.int32))
    shape = m.const("shape", np.array([3, 3], np.int32))
    value = m.const("value", randn(5, 2, 2))
    outs = []
    for i, comb in enumerate([fb.CombinerType.SUM, fb.CombinerType.MEAN, fb.CombinerType.SQRTN]):
        o = m.tensor(f"o{i}", [3, 2, 2], np.float32)
        opt = fb.EmbeddingLookupSparseOptionsT()
        opt.combiner = comb
        m.op("EMBEDDING_LOOKUP_SPARSE", [ids, indices, shape, weights, value], [o], "EmbeddingLookupSparseOptions", opt)
        outs.append(o)
    m.output(*outs)
    return m.build(), [np.array([4, 0, 2, 1, 1, 3], np.int32), np.abs(randn(6)) + 0.2]


def _u8(m, name, shape, scale, zp):
    return m.const(name, RNG.integers(0, 256, size=shape).astype(np.uint8), quant=(scale, zp))


@case("q_uint8_ops")
def _():
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    sx, zx = 0.05, 120
    x = m.input("x", [1, 9, 9, 6], np.uint8, quant=(sx, zx))

    def conv(name, inp, s_in, out_c, k, s_w, z_w, s_out, z_out, out_hw, stride=1, padding=fb.Padding.SAME, act=fb.ActivationFunctionType.NONE):
        in_c = m.tensors[inp].shape[3]
        w = _u8(m, name + "_w", [out_c, k, k, in_c], s_w, z_w)
        b = m.const(name + "_b", RNG.integers(-3000, 3000, size=out_c).astype(np.int32), quant=(s_in * s_w, 0))
        o = m.tensor(name, [1, out_hw, out_hw, out_c], np.uint8, quant=(s_out, z_out))
        opt = fb.Conv2DOptionsT()
        opt.padding, opt.strideW, opt.strideH, opt.fusedActivationFunction = padding, stride, stride, act
        opt.dilationWFactor = opt.dilationHFactor = 1
        m.op("CONV_2D", [inp, w, b], [o], "Conv2DOptions", opt)
        return o

    def dw(name, inp, s_in, mult, s_w, z_w, s_out, z_out, out_hw, stride):
        in_c = m.tensors[inp].shape[3]
        w = _u8(m, name + "_w", [1, 3, 3, in_c * mult], s_w, z_w)
        b = m.const(name + "_b", RNG.integers(-2000, 2000, size=in_c * mult).astype(np.int32), quant=(s_in * s_w, 0))
        o = m.tensor(name, [1, out_hw, out_hw, in_c * mult], np.uint8, quant=(s_out, z_out))
        opt = fb.DepthwiseConv2DOptionsT()
        opt.padding, opt.strideW, opt.strideH, opt.depthMultiplier = fb.Padding.SAME, stride, stride, mult
        opt.dilationWFactor = opt.dilationHFactor = 1
        m.op("DEPTHWISE_CONV_2D", [inp, w, b], [o], "DepthwiseConv2DOptions", opt)
        return o

    c1 = conv("c1", x, sx, 8, 3, 0.02, 130, 0.1, 100, 9, act=fb.ActivationFunctionType.RELU6)
    c2 = conv("c2", c1, 0.1, 16, 1, 0.015, 117, 0.08, 128, 9)
    c3 = conv("c3", x, sx, 5, 3, 0.03, 90, 0.12, 140, 4, stride=2, padding=fb.Padding.VALID)
    d1 = dw("d1", c2, 0.08, 1, 0.05, 125, 0.2, 110, 5, 2)
    d2 = dw("d2", c1, 0.1, 2, 0.04, 140, 0.15, 90, 9, 1)
    cat = m.tensor("cat", [1, 9, 9, 32], np.uint8, quant=(0.11, 105))
    copt = fb.ConcatenationOptionsT()
    copt.axis = 3
    m.op("CONCATENATION", [c2, d2], [cat], "ConcatenationOptions", copt)
    flat = m.tensor("flat", [1, 400], np.uint8, quant=(0.2, 110))
    ropt = fb.ReshapeOptionsT()
    ropt.newShape = [1, 400]
    m.op("RESHAPE", [d1, m.const("shape", np.array([1, 400], np.int32))], [flat], "ReshapeOptions", ropt)
    fw = _u8(m, "fc_w", [10, 400], 0.01, 128)
    fb_ = m.const("fc_b", RNG.integers(-5000, 5000, size=10).astype(np.int32), quant=(0.2 * 0.01, 0))
    f8 = m.tensor("f8", [1, 10], np.uint8, quant=(0.3, 125))
    f16 = m.tensor("f16", [1, 10], np.int16, quant=(0.002, 0))
    fopt = fb.FullyConnectedOptionsT()
    m.op("FULLY_CONNECTED", [flat, fw, fb_], [f8], "FullyConnectedOptions", fopt)
    m.op("FULLY_CONNECTED", [flat, fw, fb_], [f16], "FullyConnectedOptions", fb.FullyConnectedOptionsT())
    m.output(c1, c3, d1, cat, f8, f16)
    return m.build(), [RNG.integers(0, 256, size=(1, 9, 9, 6)).astype(np.uint8)]


def _ssd_inputs(num_boxes, num_classes_bg):
    # Centers on a coarse grid with jitter so boxes overlap; scores quantized to 1/16 to create ties.
    enc = (RNG.standard_normal((1, num_boxes, 4)) * 0.5).astype(np.float32)
    cls = (np.round(RNG.uniform(0, 1, (1, num_boxes, num_classes_bg)) * 16) / 16).astype(np.float32)
    yc = RNG.uniform(0.2, 0.8, num_boxes)
    xc = RNG.uniform(0.2, 0.8, num_boxes)
    hw = RNG.uniform(0.1, 0.4, (num_boxes, 2))
    anchors = np.stack([yc, xc, hw[:, 0], hw[:, 1]], 1).astype(np.float32)
    return enc, cls, anchors


@case("detection_postprocess")
def _():
    m = hand_model()
    nb, nc = 24, 4
    enc, cls, anchors = _ssd_inputs(nb, nc + 1)
    b = m.input("boxes", [1, nb, 4], np.float32)
    s = m.input("scores", [1, nb, nc + 1], np.float32)
    a = m.const("anchors", anchors)
    outs = []
    for i, (regular, per_det) in enumerate([(False, 1), (False, 3), (True, 1)]):
        md = 6
        o = [m.tensor(f"boxes{i}", [1, md * per_det, 4], np.float32), m.tensor(f"classes{i}", [1, md * per_det], np.float32),
             m.tensor(f"scores{i}", [1, md * per_det], np.float32), m.tensor(f"num{i}", [1], np.float32)]
        m.custom_op("TFLite_Detection_PostProcess", [b, s, a], o, {
            "max_detections": md, "max_classes_per_detection": per_det, "detections_per_class": 4,
            "use_regular_nms": regular, "nms_score_threshold": 0.3, "nms_iou_threshold": 0.45, "num_classes": nc,
            "y_scale": 10.0, "x_scale": 10.0, "h_scale": 5.0, "w_scale": 5.0})
        outs += o
    m.output(*outs)
    return m.build(), [enc, cls]


@case("detection_postprocess_uint8")
def _():
    m = hand_model()
    nb, nc = 20, 3
    enc, cls, anchors = _ssd_inputs(nb, nc + 1)
    qb = np.clip(np.round(enc / 0.02) + 128, 0, 255).astype(np.uint8)
    qs = np.clip(np.round(cls / (1 / 255)), 0, 255).astype(np.uint8)
    qa = np.clip(np.round(anchors / 0.005), 0, 255).astype(np.uint8)
    b = m.input("boxes", [1, nb, 4], np.uint8, quant=(0.02, 128))
    s = m.input("scores", [1, nb, nc + 1], np.uint8, quant=(1 / 255, 0))
    a = m.const("anchors", qa, quant=(0.005, 0))
    o = [m.tensor("boxes", [1, 5, 4], np.float32), m.tensor("classes", [1, 5], np.float32),
         m.tensor("scores_o", [1, 5], np.float32), m.tensor("num", [1], np.float32)]
    m.custom_op("TFLite_Detection_PostProcess", [b, s, a], o, {
        "max_detections": 5, "max_classes_per_detection": 1, "nms_score_threshold": 0.2, "nms_iou_threshold": 0.5,
        "num_classes": nc, "y_scale": 10.0, "x_scale": 10.0, "h_scale": 5.0, "w_scale": 5.0})
    m.output(*o)
    return m.build(), [qb, qs]


@case("densify_fc")
def _():
    m = tf.keras.Sequential([tf.keras.Input((16,), batch_size=2), tf.keras.layers.Dense(32, activation="relu"),
                             tf.keras.layers.Dense(8)])
    for layer in m.layers:
        w, b = layer.get_weights()
        layer.set_weights([w * (RNG.uniform(size=w.shape) < 0.15), b])
    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    conv.optimizations = [tf.lite.Optimize.EXPERIMENTAL_SPARSITY]
    return conv.convert(), [randn(2, 16)]


@case("fake_quant")
def _():
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    x = m.input("x", [3, 50], np.float32)
    outs = []
    for i, (lo, hi, bits) in enumerate([(-1.0, 2.5, 8), (-0.3, 0.7, 4), (0.0, 6.0, 8)]):
        o = m.tensor(f"o{i}", [3, 50], np.float32)
        opt = fb.FakeQuantOptionsT()
        opt.min, opt.max, opt.numBits = lo, hi, bits
        m.op("FAKE_QUANT", [x], [o], "FakeQuantOptions", opt)
        outs.append(o)
    m.output(*outs)
    return m.build(), [randn(3, 50, scale=2.0)]


# ---------------------------------------------------------------- StableHLO builtins (hand-built)
def _binary_body(m, op, dtype, shape=()):
    """A one-op body subgraph (x, y) -> op(x, y) for scatter / reduce_window."""
    idx, b = m.sub()
    x = b.input("x", list(shape), dtype)
    y = b.input("y", list(shape), dtype)
    z = b.tensor("z", list(shape), dtype)
    b.op(op, [x, y], [z])
    b.output(z)
    return idx


@case("stablehlo_elementwise")
def _():
    m = hand_model()
    a = m.input("a", [3, 4], np.float32)
    b = m.input("b", [3, 4], np.float32)
    ia = m.input("ia", [3, 4], np.int32)
    ib = m.input("ib", [3, 4], np.int32)
    outs = []
    for op in ["STABLEHLO_ADD", "STABLEHLO_MULTIPLY", "STABLEHLO_MAXIMUM", "STABLEHLO_MINIMUM"]:
        o = m.tensor(op.lower(), [3, 4], np.float32)
        m.op(op, [a, b], [o])
        outs.append(o)
    for op in ["STABLEHLO_AND", "STABLEHLO_SHIFT_LEFT", "STABLEHLO_ADD", "STABLEHLO_MAXIMUM"]:
        o = m.tensor(op.lower() + "_i", [3, 4], np.int32)
        m.op(op, [ia, ib], [o])
        outs.append(o)
    m.output(*outs)
    return m.build(), [randn(3, 4), randn(3, 4), RNG.integers(-50, 50, (3, 4)).astype(np.int32),
                       RNG.integers(0, 6, (3, 4)).astype(np.int32)]


@case("stablehlo_pad_gather")
def _():
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    x = m.input("x", [2, 3], np.float32)
    pv = m.const("pv", np.array(-7.5, np.float32))
    o1 = m.tensor("pad", [4, 4], np.float32)
    po = fb.StablehloPadOptionsT()
    po.edgePaddingLow, po.edgePaddingHigh, po.interiorPadding = [1, -1], [0, 2], [1, 0]
    m.op("STABLEHLO_PAD", [x, pv], [o1], options2_type="StablehloPadOptions", options2=po)
    operand = m.input("operand", [3, 4, 2], np.float32)
    idx = m.input("idx", [2, 3, 2], np.int32)
    o2 = m.tensor("gather", [2, 3, 2, 2], np.float32)
    go = fb.StablehloGatherOptionsT()
    go.offsetDims, go.collapsedSliceDims, go.startIndexMap = [2, 3], [0], [1, 0]
    go.indexVectorDim, go.sliceSizes = 2, [1, 2, 2]
    m.op("STABLEHLO_GATHER", [operand, idx], [o2], options2_type="StablehloGatherOptions", options2=go)
    m.output(o1, o2)
    return m.build(), [randn(2, 3), randn(3, 4, 2), RNG.integers(-1, 4, (2, 3, 2)).astype(np.int32)]


@case("stablehlo_scatter_reduce_window")
def _():
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    operand = m.input("operand", [3, 4, 2], np.float32)
    idx = m.input("idx", [2, 3, 2], np.int32)
    upd = m.input("upd", [2, 3, 2, 2], np.float32)
    outs = []
    for i, op in enumerate(["STABLEHLO_ADD", "STABLEHLO_MAXIMUM"]):
        body = _binary_body(m, op, np.float32)
        o = m.tensor(f"scatter{i}", [3, 4, 2], np.float32)
        so = fb.StablehloScatterOptionsT()
        so.updateWindowDims, so.insertedWindowDims, so.scatterDimsToOperandDims = [2, 3], [0], [1, 0]
        so.indexVectorDim, so.updateComputationSubgraphIndex = 2, body
        m.op("STABLEHLO_SCATTER", [operand, idx, upd], [o], options2_type="StablehloScatterOptions", options2=so)
        outs.append(o)
    x = m.input("x", [1, 5, 6, 2], np.float32)
    init = m.const("init", np.array(0.0, np.float32))
    for i, op in enumerate(["STABLEHLO_ADD", "STABLEHLO_MAXIMUM"]):
        body = _binary_body(m, op, np.float32)
        # padded H = (5-1)*2+1+1 = 10, window 2 stride 2 -> 5; padded W = 6+2 = 8, dilated window 5 -> 4
        o = m.tensor(f"rw{i}", [1, 5, 4, 2], np.float32)
        ro = fb.StablehloReduceWindowOptionsT()
        ro.windowDimensions, ro.windowStrides = [1, 2, 3, 1], [1, 2, 1, 1]
        ro.baseDilations, ro.windowDilations = [1, 2, 1, 1], [1, 1, 2, 1]
        ro.padding, ro.bodySubgraphIndex = [0, 0, 1, 0, 0, 2, 0, 0], body
        m.op("STABLEHLO_REDUCE_WINDOW", [x, init], [o], options2_type="StablehloReduceWindowOptions", options2=ro)
        outs.append(o)
    m.output(*outs)
    return m.build(), [randn(3, 4, 2), RNG.integers(-1, 4, (2, 3, 2)).astype(np.int32), randn(2, 3, 2, 2),
                       randn(1, 5, 6, 2)]


@case("stablehlo_rng_bit_generator")
def _():
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    state = m.input("state", [2], np.uint64)
    outs = []
    for i, (alg, dtype) in enumerate([(fb.RngAlgorithm.THREEFRY, np.uint32), (fb.RngAlgorithm.PHILOX, np.int64),
                                      (fb.RngAlgorithm.DEFAULT, np.uint32)]):
        key = m.tensor(f"key{i}", [2], np.uint64)
        o = m.tensor(f"bits{i}", [3, 5], dtype)
        ro = fb.StablehloRngBitGeneratorOptionsT()
        ro.algorithm = alg
        m.op("STABLEHLO_RNG_BIT_GENERATOR", [state], [key, o], options2_type="StablehloRngBitGeneratorOptions", options2=ro)
        outs += [key, o]
    m.output(*outs)
    return m.build(), [np.array([0x0123456789ABCDEF, 0xFFFFFFFFFFFFFFFE], np.uint64)]


@case("stablehlo_case_composite")
def _():
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    index = m.input("index", [], np.int32)
    x = m.input("x", [2, 3], np.float32)
    y = m.input("y", [2, 3], np.float32)
    branches = []
    for op in ["STABLEHLO_ADD", "STABLEHLO_MULTIPLY", "STABLEHLO_MAXIMUM"]:
        bi, b = m.sub()
        bx, by = b.input("bx", [2, 3], np.float32), b.input("by", [2, 3], np.float32)
        bz = b.tensor("bz", [2, 3], np.float32)
        b.op(op, [bx, by], [bz])
        b.output(bz)
        branches.append(bi)
    outs = []
    for i, sel in enumerate([index, m.const("seven", np.array(7, np.int32))]):
        o = m.tensor(f"case{i}", [2, 3], np.float32)
        co = fb.StablehloCaseOptionsT()
        co.branchSubgraphIndices = branches
        m.op("STABLEHLO_CASE", [sel, x, y], [o], options2_type="StablehloCaseOptions", options2=co)
        outs.append(o)
    di, d = m.sub()
    da, db = d.input("da", [2, 3], np.float32), d.input("db", [2, 3], np.float32)
    dp, dq = d.tensor("dp", [2, 3], np.float32), d.tensor("dq", [2, 3], np.float32)
    d.op("STABLEHLO_MULTIPLY", [da, db], [dp])
    d.op("STABLEHLO_ADD", [dp, da], [dq])
    d.output(dq)
    oc = m.tensor("composite", [2, 3], np.float32)
    cmp = fb.StableHLOCompositeOptionsT()
    from flatbuffers import flexbuffers
    cmp.name, cmp.decompositionSubgraphIndex, cmp.version = "test.mul_add", di, 1
    cmp.compositeAttributes = list(flexbuffers.Dumps({"alpha": 1.5}))
    cmp.compositeAttributesFormat = fb.CustomOptionsFormat.FLEXBUFFERS
    m.op("STABLEHLO_COMPOSITE", [x, y], [oc], options2_type="StableHLOCompositeOptions", options2=cmp)
    m.output(*outs, oc)
    return m.build(), [np.array(1, np.int32), randn(2, 3), randn(2, 3)]


# ---------------------------------------------------------------- recurrent
@case("while_keras_lstm_seq")
def _():
    INVOKES["while_keras_lstm_seq"] = 2
    m = tf.keras.Sequential([tf.keras.Input((6, 5), batch_size=3), tf.keras.layers.LSTM(8, return_sequences=True)])
    return convert_keras(m), [randn(3, 6, 5)]


@case("while_keras_lstm_last")
def _():
    m = tf.keras.Sequential([tf.keras.Input((4, 7), batch_size=1), tf.keras.layers.LSTM(16, activation="relu"),
                             tf.keras.layers.Dense(3)])
    return convert_keras(m), [randn(1, 4, 7)]


def _tf_keras_lstm(batch, time, feat, units, dynamic_range=False, **kw):
    import tf_keras
    m = tf_keras.Sequential([tf_keras.Input((time, feat), batch_size=batch), tf_keras.layers.LSTM(units, **kw)])
    for w in m.weights:  # non-trivial biases / recurrent weights
        w.assign(RNG.standard_normal(w.shape).astype(np.float32) * 0.4)
    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    if dynamic_range:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    return conv.convert()


@case("hybrid_lstm_seq")
def _():
    INVOKES["hybrid_lstm_seq"] = 2
    return _tf_keras_lstm(3, 6, 40, 36, dynamic_range=True, return_sequences=True), [randn(3, 6, 40)]


@case("hybrid_lstm_last")
def _():
    return _tf_keras_lstm(2, 4, 48, 40, dynamic_range=True), [randn(2, 4, 48)]


@case("lstm_seq")
def _():
    INVOKES["lstm_seq"] = 2
    return _tf_keras_lstm(3, 6, 5, 8, return_sequences=True), [randn(3, 6, 5)]


@case("lstm_last")
def _():
    return _tf_keras_lstm(1, 4, 7, 16), [randn(1, 4, 7)]


@case("while_keras_lstm_relu")
def _():
    return _tf_keras_lstm(2, 5, 3, 6, activation="relu", return_sequences=True), [randn(2, 5, 3)]


# ---------------------------------------------------------------- dynamic-range ("hybrid") and fp16 weights
def convert_keras_drq(model, fp16=False):
    for w in model.weights:  # non-zero biases so the converter keeps them
        w.assign(RNG.standard_normal(w.shape).astype(np.float32) * 0.2)
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    if fp16:
        conv.target_spec.supported_types = [tf.float16]
    return conv.convert()


@case("hybrid_fc")
def _():
    m = tf.keras.Sequential([tf.keras.Input((300,), batch_size=3), tf.keras.layers.Dense(64, activation="relu"),
                             tf.keras.layers.Dense(40)])
    return convert_keras_drq(m), [randn(3, 300)]


@case("hybrid_fc_zero_row")
def _():
    m = tf.keras.Sequential([tf.keras.Input((256,), batch_size=2), tf.keras.layers.Dense(33)])
    x = randn(2, 256)
    x[1] = 0
    return convert_keras_drq(m), [x]


@case("hybrid_conv")
def _():
    m = tf.keras.Sequential([tf.keras.Input((9, 9, 32), batch_size=2),
                             tf.keras.layers.Conv2D(48, 3, padding="same", activation="relu"),
                             tf.keras.layers.Conv2D(40, 3, strides=2, padding="valid"),
                             tf.keras.layers.DepthwiseConv2D(3, depth_multiplier=32, padding="same", activation="relu6"),
                             tf.keras.layers.Conv2D(36, 1)])
    return convert_keras_drq(m), [randn(2, 9, 9, 32)]


@case("hybrid_depthwise_odd_channels")
def _():
    m = tf.keras.Sequential([tf.keras.Input((12, 12, 37), batch_size=1),
                             tf.keras.layers.DepthwiseConv2D(5, strides=2, padding="same", activation="relu"),
                             tf.keras.layers.DepthwiseConv2D(7, padding="same")])
    return convert_keras_drq(m), [randn(1, 12, 12, 37)]


@case("fp16_weights_cnn")
def _():
    m = tf.keras.Sequential([tf.keras.Input((8, 8, 3), batch_size=1),
                             tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
                             tf.keras.layers.Flatten(), tf.keras.layers.Dense(10)])
    return convert_keras_drq(m, fp16=True), [randn(1, 8, 8, 3)]



def _fc_opts(act=None, asym=False, keep=False):
    from ai_edge_litert import schema_py_generated as fb
    o = fb.FullyConnectedOptionsT()
    if act is not None:
        o.fusedActivationFunction = getattr(fb.ActivationFunctionType, act)
    o.asymmetricQuantizeInputs, o.keepNumDims = asym, keep
    return o


@case("q_dequantize_subbyte")
def _():
    # DEQUANTIZE of constant int4 / uint4 / int2 tensors: per-tensor, per-channel, odd element counts.
    m = hand_model()
    outs = []
    specs = [("INT4", (-8, 8), (5, 7), (0.05, 0)), ("INT4", (-8, 8), (6, 9), (RNG.random(6) * 0.1 + 0.01, [0] * 6, 0)),
             ("UINT4", (0, 16), (3, 5), (0.1, 7)), ("INT2", (-2, 2), (4, 7), (RNG.random(7) * 0.2 + 0.05, [0] * 7, 1)),
             ("INT2", (-2, 2), (3, 3), (0.25, 1))]
    for i, (tt, (lo, hi), shape, q) in enumerate(specs):
        w = m.packed_const(f"w{i}", RNG.integers(lo, hi, shape), tt, quant=q)
        o = m.tensor(f"o{i}", shape, np.float32)
        m.op("DEQUANTIZE", [w], [o])
        outs.append(o)
    m.output(*outs)
    return m.build(), []


@case("q_dequantize_blockwise")
def _():
    # N-D BlockwiseQuantization (block_shape): int4 / uint4 / int2 / int8 / int16 values, float / fp16 / bf16
    # scales, broadcast extents, int8 / float (fractional) zero points, partial trailing blocks.
    m = hand_model()
    outs = []
    def blocks(shape, bs):
        return tuple(-(-a // b) for a, b in zip(shape, bs))
    shape = (6, 40)
    for i, (tt, rng, bs, sdt, zp) in enumerate([
            ("INT4", (-8, 8), (1, 16), np.float32, None),
            ("UINT4", (0, 16), (2, 32), np.float16, "int8"),
            ("INT2", (-2, 2), (3, 8), np.float32, "float"),
            (np.int8, (-128, 128), (6, 10), np.float32, "bcast"),
            (np.int16, (-3000, 3000), (1, 40), np.float32, None)]):
        nb = blocks(shape, bs)
        sc = m.const(f"s{i}", (RNG.random(nb) * 0.1 + 0.01).astype(sdt))
        zpi = -1
        if zp == "int8":
            zpi = m.const(f"z{i}", RNG.integers(0, 9, nb).astype(np.int8))
        elif zp == "float":
            zpi = m.const(f"z{i}", np.full(nb, -0.5, np.float32))
        elif zp == "bcast":
            zpi = m.const(f"z{i}", RNG.integers(-5, 5, (nb[0], 1)).astype(np.int8))
        q = m.blockwise(sc, zpi, block_shape=bs)
        vals = RNG.integers(*rng, shape)
        if isinstance(tt, str):
            w = m.packed_const(f"w{i}", vals, tt, quant=q)
        else:
            w = m.const(f"w{i}", vals.astype(tt))
            m.tensors[w].quantization = q
        o = m.tensor(f"o{i}", shape, np.float32)
        m.op("DEQUANTIZE", [w], [o])
        outs.append(o)
    m.output(*outs)
    return m.build(), []


@case("fc_int4_hybrid")
def _():
    # Hybrid FULLY_CONNECTED with int4 / int2 weights: the optimized 4-bit kernel (EvalHybridDense4Bit,
    # per-tensor and per-channel scales) and the unpack-to-int8 EvalHybrid path (odd input size, int2).
    m = hand_model()
    outs = []
    x64 = m.input("x64", [3, 64], np.float32)
    x33 = m.input("x33", [2, 33], np.float32)
    for i, (x, k, tt, per_channel, act, asym, bias) in enumerate([
            (x64, 64, "INT4", False, None, False, False), (x64, 64, "INT4", True, "RELU", False, True),
            (x33, 33, "INT4", True, None, True, True), (x64, 64, "INT2", True, "RELU6", False, True)]):
        units = 10
        lo, hi = (-8, 8) if tt == "INT4" else (-2, 2)
        q = (RNG.random(units) * 0.05 + 0.01, [0] * units, 0) if per_channel else (0.03, 0)
        w = m.packed_const(f"w{i}", RNG.integers(lo, hi, (units, k)), tt, quant=q)
        b = m.const(f"b{i}", randn(units)) if bias else -1
        o = m.tensor(f"o{i}", [x == x64 and 3 or 2, units], np.float32)
        m.op("FULLY_CONNECTED", [x, w, b], [o], "FullyConnectedOptions", _fc_opts(act, asym))
        outs.append(o)
    m.output(*outs)
    return m.build(), [randn(3, 64), randn(2, 33)]


@case("fc_int4_blockwise")
def _():
    # Int4 filter with BlockwiseQuantization (block_size, fp16 scales): EvalBlockwise4Bit.
    m = hand_model()
    x = m.input("x", [4, 128], np.float32)
    outs = []
    for i, (bsz, act, bias) in enumerate([(32, None, False), (64, "RELU", True)]):
        units = 12
        sc = m.const(f"s{i}", (RNG.random((units, 128 // bsz)) * 0.05 + 0.005).astype(np.float16))
        w = m.packed_const(f"w{i}", RNG.integers(-8, 8, (units, 128)), "INT4", quant=m.blockwise(sc, block_size=bsz))
        b = m.const(f"b{i}", randn(units)) if bias else -1
        o = m.tensor(f"o{i}", [4, units], np.float32)
        m.op("FULLY_CONNECTED", [x, w, b], [o], "FullyConnectedOptions", _fc_opts(act))
        outs.append(o)
    m.output(*outs)
    return m.build(), [randn(4, 128)]


@case("fc_blockwise_v2_drq")
def _():
    # N-D blockwise filters with dynamic-range (float32 / float16) input: symmetric and asymmetric input
    # quantization, int4 / uint4 / int2 / int8 / int16 weights, unit blocks, partial depth blocks.
    m = hand_model()
    x = m.input("x", [3, 50], np.float32)
    xh = m.input("xh", [2, 50], np.float16)
    outs = []
    units = 9
    for i, (inp, tt, rng, bs, zp, asym, act, bias) in enumerate([
            (x, "INT4", (-8, 8), (1, 16), None, False, None, False),
            (x, "UINT4", (0, 16), (3, 25), "int8", True, "RELU", True),
            (x, "INT2", (-2, 2), (9, 8), "float", False, "RELU6", True),
            (x, np.int8, (-127, 128), (1, 50), None, True, None, True),
            (x, np.int16, (-500, 500), (2, 7), None, False, "RELU_N1_TO_1", False),
            (xh, "INT4", (-8, 8), (1, 32), None, False, None, True)]):
        nb = (-(-units // bs[0]), -(-50 // bs[1]))
        sc = m.const(f"s{i}", (RNG.random(nb) * 0.05 + 0.005).astype(np.float32))
        zpi = -1
        if zp == "int8":
            zpi = m.const(f"z{i}", RNG.integers(0, 15, nb).astype(np.int8))
        elif zp == "float":
            zpi = m.const(f"z{i}", np.full(nb, -0.5, np.float32))
        q = m.blockwise(sc, zpi, block_shape=bs)
        vals = RNG.integers(*rng, (units, 50))
        if isinstance(tt, str):
            w = m.packed_const(f"w{i}", vals, tt, quant=q)
        else:
            w = m.const(f"w{i}", vals.astype(tt))
            m.tensors[w].quantization = q
        half = inp == xh
        b = m.const(f"b{i}", randn(units).astype(np.float16 if half else np.float32)) if bias else -1
        o = m.tensor(f"o{i}", [2 if half else 3, units], np.float16 if half else np.float32)
        m.op("FULLY_CONNECTED", [inp, w, b], [o], "FullyConnectedOptions", _fc_opts(act, asym))
        outs.append(o)
    m.output(*outs)
    return m.build(), [randn(3, 50), randn(2, 50).astype(np.float16)]


@case("q_fc_blockwise_v2_srq")
def _():
    # N-D blockwise filters with static-range int8 input: int8 output (int32 bias, per-tensor / per-channel
    # bias scales) and float32 / float16 output.
    m = hand_model()
    sx, zx = 0.04, -3
    x = m.input("x", [4, 40], np.int8, quant=(sx, zx))
    outs = []
    units = 7
    for i, (tt, rng, bs, zp, out, act, bias) in enumerate([
            ("INT4", (-8, 8), (1, 8), None, "int8", None, "pt"),
            ("INT2", (-2, 2), (7, 16), "float", "int8", "RELU", "pc"),
            (np.int8, (-127, 128), (1, 40), "int8", "int8", "RELU6", None),
            ("UINT4", (0, 16), (2, 20), "int8", "float32", None, "f"),
            ("INT4", (-8, 8), (1, 10), None, "float16", "RELU", "f32")]):
        nb = (-(-units // bs[0]), -(-40 // bs[1]))
        sc = m.const(f"s{i}", (RNG.random(nb) * 0.02 + 0.005).astype(np.float32))
        zpi = -1
        if zp == "int8":
            zpi = m.const(f"z{i}", RNG.integers(0, 4, nb).astype(np.int8))
        elif zp == "float":
            zpi = m.const(f"z{i}", np.full(nb, -0.5, np.float32))
        q = m.blockwise(sc, zpi, block_shape=bs)
        vals = RNG.integers(*rng, (units, 40))
        if isinstance(tt, str):
            w = m.packed_const(f"w{i}", vals, tt, quant=q)
        else:
            w = m.const(f"w{i}", vals.astype(tt))
            m.tensors[w].quantization = q
        if bias == "pt":
            b = m.const(f"b{i}", RNG.integers(-2000, 2000, units).astype(np.int32), quant=(0.0007, 0))
        elif bias == "pc":
            b = m.const(f"b{i}", RNG.integers(-2000, 2000, units).astype(np.int32),
                        quant=(RNG.random(units) * 0.001 + 0.0002, [0] * units, 0))
        elif bias == "f":
            b = m.const(f"b{i}", randn(units))
        elif bias == "f32":
            b = m.const(f"b{i}", randn(units))
        else:
            b = -1
        if out == "int8":
            o = m.tensor(f"o{i}", [4, units], np.int8, quant=(0.08, 2))
        else:
            o = m.tensor(f"o{i}", [4, units], np.float32 if out == "float32" else np.float16)
        m.op("FULLY_CONNECTED", [x, w, b], [o], "FullyConnectedOptions", _fc_opts(act))
        outs.append(o)
    m.output(*outs)
    return m.build(), [RNG.integers(-128, 128, (4, 40)).astype(np.int8)]


@case("q_fc_int4_int8")
def _():
    # int8 FULLY_CONNECTED with int4 / int2 weights (unpacked to int8, then the integer kernel).
    m = hand_model()
    x = m.input("x", [3, 24], np.int8, quant=(0.05, 4))
    outs = []
    for i, (tt, lo, hi, per_channel) in enumerate([("INT4", -8, 8, False), ("INT4", -8, 8, True), ("INT2", -2, 2, True)]):
        units = 6
        q = (RNG.random(units) * 0.1 + 0.02, [0] * units, 0) if per_channel else (0.07, 0)
        w = m.packed_const(f"w{i}", RNG.integers(lo, hi, (units, 24)), tt, quant=q)
        bs = (0.05 * np.asarray(q[0])).astype(np.float32)
        b = m.const(f"b{i}", RNG.integers(-300, 300, units).astype(np.int32),
                    quant=(bs, [0] * units, 0) if per_channel else (float(bs), 0))
        o = m.tensor(f"o{i}", [3, units], np.int8, quant=(0.2, -5))
        m.op("FULLY_CONNECTED", [x, w, b], [o], "FullyConnectedOptions", _fc_opts("RELU" if i == 1 else None))
        outs.append(o)
    m.output(*outs)
    return m.build(), [RNG.integers(-128, 128, (3, 24)).astype(np.int8)]



def _sparse_mask(n, k, block, density):
    keep = RNG.uniform(size=(n, k // block)) < density
    keep[1, :] = False  # an all-zero row
    return np.repeat(keep, block, axis=1)


@case("sparse_fc_float")
def _():
    # FULLY_CONNECTED with sparse float weights: random sparse (CSR) and 1x4 block sparse.
    m = hand_model()
    x = m.input("x", [5, 32], np.float32)
    w0 = m.sparse_const("w0", randn(12, 32) * _sparse_mask(12, 32, 1, 0.3), 1, np.float32)
    b0 = m.const("b0", randn(12), np.float32)
    o0 = m.tensor("o0", [5, 12], np.float32)
    m.op("FULLY_CONNECTED", [x, w0, b0], [o0], "FullyConnectedOptions", _fc_opts("RELU"))
    w1 = m.sparse_const("w1", randn(10, 32) * _sparse_mask(10, 32, 4, 0.4), 4, np.float32)
    o1 = m.tensor("o1", [5, 10], np.float32)
    m.op("FULLY_CONNECTED", [x, w1, -1], [o1], "FullyConnectedOptions", _fc_opts())
    m.output(o0, o1)
    return m.build(), [randn(5, 32)]


@case("sparse_fc_int8")
def _():
    # int8 FULLY_CONNECTED with 1x16 block sparse weights, per-tensor and per-channel.
    m = hand_model()
    x = m.input("x", [3, 64], np.int8, quant=(0.05, 3))
    outs = []
    for i, per_channel in enumerate([False, True]):
        units = 8
        q = (RNG.random(units) * 0.01 + 0.004, [0] * units, 0) if per_channel else (0.008, 0)
        w = RNG.integers(-127, 128, (units, 64)) * _sparse_mask(units, 64, 16, 0.5)
        wt = m.sparse_const(f"w{i}", w, 16, np.int8, quant=q)
        bs = (0.05 * np.asarray(q[0])).astype(np.float32)
        b = m.const(f"b{i}", RNG.integers(-2000, 2000, units).astype(np.int32),
                    quant=(bs, [0] * units, 0) if per_channel else (float(bs), 0))
        o = m.tensor(f"o{i}", [3, units], np.int8, quant=(0.1, -4))
        m.op("FULLY_CONNECTED", [x, wt, b], [o], "FullyConnectedOptions", _fc_opts("RELU" if per_channel else None))
        outs.append(o)
    m.output(*outs)
    return m.build(), [RNG.integers(-128, 128, (3, 64)).astype(np.int8)]


@case("sparse_fc_hybrid")
def _():
    # Hybrid FULLY_CONNECTED (float input) with 1x16 block sparse int8 weights.
    m = hand_model()
    x = m.input("x", [4, 48], np.float32)
    outs = []
    for i, (per_channel, asym) in enumerate([(False, False), (True, False), (False, True), (True, True)]):
        units = 6
        q = (RNG.random(units) * 0.01 + 0.004, [0] * units, 0) if per_channel else (0.008, 0)
        w = RNG.integers(-127, 128, (units, 48)) * _sparse_mask(units, 48, 16, 0.6)
        wt = m.sparse_const(f"w{i}", w, 16, np.int8, quant=q)
        b = m.const(f"b{i}", randn(units), np.float32)
        o = m.tensor(f"o{i}", [4, units], np.float32)
        m.op("FULLY_CONNECTED", [x, wt, b], [o], "FullyConnectedOptions", _fc_opts("RELU" if i == 3 else None, asym=asym))
        outs.append(o)
    m.output(*outs)
    xv = randn(4, 48)
    xv[2] = 0
    return m.build(), [xv]


@case("q_fc_shuffled")
def _():
    # uint8 FULLY_CONNECTED with SHUFFLED4x16INT8 weights and int16 output (1 and 4 batches).
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    outs, ins = [], []
    for i, batches in enumerate([1, 4]):
        x = m.input(f"x{i}", [batches, 32], np.uint8, quant=(0.04, 128))
        w = RNG.integers(0, 256, (8, 32)).astype(np.uint8)
        sh = w.reshape(2, 4, 2, 16).transpose(0, 2, 1, 3).reshape(-1) ^ 0x80
        wt = m.const(f"w{i}", sh.reshape(8, 32).astype(np.uint8), quant=(0.01, 128))
        b = m.const(f"b{i}", RNG.integers(-3000, 3000, 8).astype(np.int32), quant=(0.0004, 0))
        o = m.tensor(f"o{i}", [batches, 8], np.int16, quant=(1 / 4096, 0))
        ws = m.tensor(f"ws{i}", [batches, 32], np.uint8)
        opt = _fc_opts()
        opt.weightsFormat = fb.FullyConnectedOptionsWeightsFormat.SHUFFLED4x16INT8
        m.op("FULLY_CONNECTED", [x, wt, b], [o, ws], "FullyConnectedOptions", opt)
        outs.append(o)
        ins.append(RNG.integers(0, 256, (batches, 32)).astype(np.uint8))
    m.output(*outs)
    return m.build(), ins


@case("q_fc_nonconst_weights")
def _():
    # int8 / uint8 FULLY_CONNECTED whose weights and bias are graph inputs (not constant).
    m = hand_model()
    x = m.input("x", [3, 20], np.int8, quant=(0.05, 2))
    w = m.input("w", [6, 20], np.int8, quant=(0.02, 0))
    b = m.input("b", [6], np.int32, quant=(0.001, 0))
    o = m.tensor("o", [3, 6], np.int8, quant=(0.15, -3))
    m.op("FULLY_CONNECTED", [x, w, b], [o], "FullyConnectedOptions", _fc_opts("RELU"))
    xu = m.input("xu", [2, 20], np.uint8, quant=(0.05, 120))
    wu = m.input("wu", [5, 20], np.uint8, quant=(0.02, 131))
    ou = m.tensor("ou", [2, 5], np.uint8, quant=(0.2, 125))
    m.op("FULLY_CONNECTED", [xu, wu, -1], [ou], "FullyConnectedOptions", _fc_opts())
    m.output(o, ou)
    return m.build(), [RNG.integers(-128, 128, (3, 20)).astype(np.int8), RNG.integers(-127, 128, (6, 20)).astype(np.int8),
                       RNG.integers(-500, 500, 6).astype(np.int32), RNG.integers(0, 256, (2, 20)).astype(np.uint8),
                       RNG.integers(0, 256, (5, 20)).astype(np.uint8)]


@case("q_unary_quant")
def _():
    # int8 / int16 ABS (with and without rescale, int16 unquantized), LOG, SQRT, RSQRT (int16 LUT).
    m = hand_model()
    x8 = m.input("x8", [4, 16], np.int8, quant=(0.05, -3))
    p8 = m.input("p8", [4, 16], np.int8, quant=(0.03, -128))
    x16 = m.input("x16", [4, 16], np.int16, quant=(0.001, 0))
    p16 = m.input("p16", [4, 16], np.int16, quant=(0.0004, 0))
    r16 = m.input("r16", [4, 16], np.int16)
    outs = []

    def un(op, x, dtype, q):
        o = m.tensor(f"o{len(outs)}", [4, 16], dtype, quant=q)
        m.op(op, [x], [o])
        outs.append(o)
    un("ABS", x8, np.int8, (0.05, -3))
    un("ABS", x8, np.int8, (0.04, -100))
    un("ABS", x16, np.int16, (0.001, 0))
    un("ABS", x16, np.int16, (0.0013, 0))
    un("ABS", r16, np.int16, None)
    un("LOG", p8, np.int8, (0.05, 60))
    un("LOG", p16, np.int16, (0.0003, 0))
    un("SQRT", p8, np.int8, (0.015, -128))
    un("SQRT", p16, np.int16, (0.0002, 0))
    un("RSQRT", p8, np.int8, (0.1, -128))
    un("RSQRT", p16, np.int16, (0.002, 0))
    m.output(*outs)
    r = lambda lo, hi, dt: RNG.integers(lo, hi, (4, 16)).astype(dt)
    return m.build(), [r(-128, 128, np.int8), r(-128, 128, np.int8), r(-32768, 32768, np.int16), r(0, 32768, np.int16),
                       r(-32768, 32768, np.int16)]


def _half_model(dt, ops):
    """f32 inputs -> CAST to `dt` (FLOAT16 / BFLOAT16) -> op -> CAST back to f32 outputs."""
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    xa = m.input("xa", [3, 8], np.float32)
    xb = m.input("xb", [3, 8], np.float32)

    def to(t, name, shape):
        h = m.tensor(name, shape, np.float16)
        m.tensors[h].type = getattr(fb.TensorType, dt)
        m.op("CAST", [t], [h])
        return h
    ha, hb = to(xa, "ha", [3, 8]), to(xb, "hb", [3, 8])
    outs = []
    for k, (op, ins, shape, extra) in enumerate(ops(m, ha, hb)):
        o = m.tensor(f"h{k}", shape, np.float16)
        m.tensors[o].type = getattr(fb.TensorType, dt) if extra.get("out", dt) == dt else extra["out"]
        if "quant" in extra:
            m.tensors[o].quantization = extra["quant"]
        m.op(op, ins, [o], *extra.get("opts", ()))
        if m.tensors[o].type != getattr(fb.TensorType, dt):
            outs.append(o)
            continue
        f = m.tensor(f"f{k}", shape, np.float32)
        m.op("CAST", [o], [f])
        outs.append(f)
    m.output(*outs)
    return m.build(), [randn(3, 8, scale=2.0), randn(3, 8, scale=2.0)]


def _half_common(m, a, b):
    from ai_edge_litert import schema_py_generated as fb
    ax = m.const("ax", np.array([1], np.int32))
    pads = m.const("pads", np.array([[1, 0], [0, 2]], np.int32))
    idx = m.const("idx", np.array([2, 0], np.int32))
    idx_nd = m.const("idx_nd", np.array([[1, 3], [0, 0]], np.int32))
    cat = fb.ConcatenationOptionsT(); cat.axis = 0
    g = fb.GatherOptionsT(); g.axis = 0
    up = fb.UnpackOptionsT(); up.num, up.axis = 3, 0
    B = fb.TensorType.BOOL
    return [
        ("TANH", [a], [3, 8], {}), ("LOGISTIC", [a], [3, 8], {}), ("ATAN2", [a, b], [3, 8], {}),
        ("FLOOR", [a], [3, 8], {}), ("ROUND", [a], [3, 8], {}), ("NEG", [a], [3, 8], {}),
        ("MAXIMUM", [a, b], [3, 8], {}), ("MINIMUM", [a, b], [3, 8], {}),
        ("LESS", [a, b], [3, 8], {"out": B}),
        ("CONCATENATION", [a, b], [6, 8], {"opts": ("ConcatenationOptions", cat)}),
        ("GATHER", [a, idx], [2, 8], {"opts": ("GatherOptions", g)}), ("GATHER_ND", [a, idx_nd], [2], {}),
        ("PAD", [a, pads], [4, 10], {}), ("REVERSE_V2", [a, ax], [3, 8], {}),
    ]


@case("half_ops")
def _():
    # FLOAT16 kernels (computed in float, rounded to half like Eigen::half).
    from ai_edge_litert import schema_py_generated as fb
    def ops(m, a, b):
        sm = fb.SoftmaxOptionsT(); sm.beta = 1.0
        ge = fb.GeluOptionsT(); ge.approximate = False
        ad = fb.AddOptionsT()
        mu = fb.MulOptionsT()
        rd = fb.ReducerOptionsT(); rd.keepDims = False
        qp = fb.QuantizationParametersT(); qp.scale, qp.zeroPoint = [0.03], [3]
        B = fb.TensorType.BOOL
        return _half_common(m, a, b) + [
            ("SOFTMAX", [a], [3, 8], {"opts": ("SoftmaxOptions", sm)}), ("GELU", [a], [3, 8], {"opts": ("GeluOptions", ge)}),
            ("ADD", [a, b], [3, 8], {"opts": ("AddOptions", ad)}), ("MUL", [a, b], [3, 8], {"opts": ("MulOptions", mu)}),
            ("SIN", [a], [3, 8], {}), ("COS", [a], [3, 8], {}),
            ("NOT_EQUAL", [a, b], [3, 8], {"out": B}), ("LESS_EQUAL", [a, b], [3, 8], {"out": B}),
            ("SUM", [a, m.const("sax", np.array([1], np.int32))], [3], {"opts": ("ReducerOptions", rd)}),
            ("QUANTIZE", [a], [3, 8], {"out": fb.TensorType.INT8, "quant": qp}),
        ]
    return _half_model("FLOAT16", ops)


@case("bf16_ops")
def _():
    # BFLOAT16 kernels.
    return _half_model("BFLOAT16", _half_common)


@case("q_fc_int8_float")
def _():
    # int8 FULLY_CONNECTED with float32 / float16 output (double rescale), per-tensor and per-channel, int4 weights.
    m = hand_model()
    x = m.input("x", [3, 20], np.int8, quant=(0.05, 4))
    outs = []
    for i, (per_channel, out_dt, bias_dt, act, int4) in enumerate([(False, np.float32, np.float32, None, False),
                                                                   (True, np.float16, np.float16, "RELU", False),
                                                                   (True, np.float32, None, "RELU6", True),
                                                                   (False, np.float16, np.float32, None, False)]):
        units = 6
        q = (RNG.random(units) * 0.02 + 0.005, [0] * units, 0) if per_channel else (0.013, 0 if int4 else -2)
        if int4:
            w = m.packed_const(f"w{i}", RNG.integers(-8, 8, (units, 20)), "INT4", quant=q)
        else:
            w = m.const(f"w{i}", RNG.integers(-127, 128, (units, 20)).astype(np.int8), quant=q)
        b = m.const(f"b{i}", randn(units).astype(bias_dt), np.dtype(bias_dt).type) if bias_dt is not None else -1
        o = m.tensor(f"o{i}", [3, units], out_dt)
        m.op("FULLY_CONNECTED", [x, w, b], [o], "FullyConnectedOptions", _fc_opts(act))
        outs.append(o)
    m.output(*outs)
    return m.build(), [RNG.integers(-128, 128, (3, 20)).astype(np.int8)]


@case("q_int4_data_ops")
def _():
    # Non-constant int4 / uint4 tensors (QUANTIZE outputs) through the element-moving kernels and CAST.
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    x = m.input("x", [4, 6], np.float32)
    idx = m.input("idx", [3], np.int32)
    q4 = m.tensor("q4", [4, 6], np.float32)
    m.tensors[q4].type = fb.TensorType.INT4
    qp = fb.QuantizationParametersT(); qp.scale, qp.zeroPoint = [0.25], [1]
    m.tensors[q4].quantization = qp
    m.op("QUANTIZE", [x], [q4])
    qu = m.tensor("qu", [4, 6], np.float32)
    m.tensors[qu].type = fb.TensorType.UINT4
    qpu = fb.QuantizationParametersT(); qpu.scale, qpu.zeroPoint = [0.3], [7]
    m.tensors[qu].quantization = qpu
    m.op("QUANTIZE", [x], [qu])

    def i4(name, shape, like=q4):
        t = m.tensor(name, shape, np.float32)
        m.tensors[t].type = m.tensors[like].type
        m.tensors[t].quantization = m.tensors[like].quantization
        return t

    outs = []

    def out8(t, shape):
        o = m.tensor(f"o{len(outs)}", shape, np.int8)
        m.op("CAST", [t], [o])
        outs.append(o)

    out8(q4, [4, 6])
    out8(qu, [4, 6])
    # Gather along axis 0 (upstream's int4 gather copies inner_size / 2 bytes, so it needs an even inner size).
    g = i4("gathered", [3, 6])
    go = fb.GatherOptionsT(); go.axis = 0
    m.op("GATHER", [q4, idx], [g], "GatherOptions", go)
    out8(g, [3, 6])
    sl = i4("sliced", [2, 3])
    m.op("SLICE", [q4, m.const("begin", np.array([1, 2], np.int32)), m.const("size", np.array([2, 3], np.int32))], [sl])
    out8(sl, [2, 3])
    for like, nm in [(q4, "tr"), (qu, "tru")]:
        tr = i4(nm, [6, 4], like)
        m.op("TRANSPOSE", [like, m.const(nm + "_perm", np.array([1, 0], np.int32))], [tr])
        out8(tr, [6, 4])
    cc = i4("concat", [7, 6])
    co = fb.ConcatenationOptionsT(); co.axis = 0
    m.op("CONCATENATION", [q4, g], [cc], "ConcatenationOptions", co)
    out8(cc, [7, 6])
    du = i4("dus", [4, 6])
    m.op("DYNAMIC_UPDATE_SLICE", [q4, sl, m.const("start", np.array([2, 1], np.int32))], [du])
    out8(du, [4, 6])
    # CAST packed -> float / int32 and float -> packed (then back).
    f = m.tensor("q4f", [4, 6], np.float32)
    m.op("CAST", [q4], [f])
    outs.append(f)
    i32 = m.tensor("qui32", [4, 6], np.int32)
    m.op("CAST", [qu], [i32])
    outs.append(i32)
    for tt in ["INT4", "UINT4", "INT2"]:
        c4 = m.tensor("c_" + tt, [4, 6], np.float32)
        m.tensors[c4].type = getattr(fb.TensorType, tt)
        m.op("CAST", [x], [c4])
        out8(c4, [4, 6])
    m.output(*outs)
    xv = (RNG.standard_normal((4, 6)) * 4).astype(np.float32)
    xv[0, :3] = [np.nan, 100.0, -100.0]
    return m.build(), [xv, np.array([3, 0, 2], np.int32)]


@case("embedding_lookup_quant")
def _():
    # EMBEDDING_LOOKUP on quantized tables: hybrid int8 / uint8 / int4 / int2 (per-tensor and per-row scales,
    # float32 / float16 outputs), BlockwiseQuantization int4 / int2 (fp16 block scales) and N-D blockwise.
    m = hand_model()
    ids = m.input("ids", [4], np.int32)
    outs = []
    rows, cols = 6, 10
    specs = [(np.int8, (-128, 128), (0.02, 0), np.float32), (np.uint8, (0, 256), (0.01, 0), np.float32),
             ("INT4", (-8, 8), (RNG.random(rows) * 0.1 + 0.01, [0] * rows, 0), np.float32),
             ("INT2", (-2, 2), (0.3, 0), np.float16),
             (np.int8, (-128, 128), (RNG.random(rows) * 0.05, [0] * rows, 0), np.float16)]
    for i, (tt, rng, q, odt) in enumerate(specs):
        vals = RNG.integers(*rng, (rows, cols))
        w = m.packed_const(f"t{i}", vals, tt, quant=q) if isinstance(tt, str) else m.const(f"t{i}", vals.astype(tt), quant=q)
        o = m.tensor(f"o{i}", [4, cols], odt)
        m.op("EMBEDDING_LOOKUP", [ids, w], [o])
        outs.append(o)
    for i, (tt, rng) in enumerate([("INT4", (-8, 8)), ("INT2", (-2, 2))]):
        bs = 4 if tt == "INT4" else 8
        sc = m.const(f"bs{i}", (RNG.random((rows, 16 // bs)) * 0.1 + 0.01).astype(np.float16))
        w = m.packed_const(f"bt{i}", RNG.integers(*rng, (rows, 16)), tt, quant=m.blockwise(sc, block_size=bs))
        o = m.tensor(f"bo{i}", [4, 16], np.float32 if i == 0 else np.float16)
        m.op("EMBEDDING_LOOKUP", [ids, w], [o])
        outs.append(o)
    # N-D blockwise: [6, 3, 10] table, block_shape [2, 2, 4] with partial blocks, zero points.
    sc = m.const("v2s", (RNG.random((3, 2, 3)) * 0.1 + 0.01).astype(np.float32))
    zp = m.const("v2z", RNG.integers(0, 4, (3, 1, 3)).astype(np.int8))
    w = m.packed_const("v2t", RNG.integers(0, 16, (rows, 3, 10)), "UINT4", quant=m.blockwise(sc, zp, block_shape=[2, 2, 4]))
    o = m.tensor("v2o", [4, 3, 10], np.float32)
    m.op("EMBEDDING_LOOKUP", [ids, w], [o])
    outs.append(o)
    m.output(*outs)
    return m.build(), [np.array([5, 0, 2, 5], np.int32)]



@case("q_conv_int4")
def _():
    # CONV_2D / DEPTHWISE_CONV_2D with int4 filters (unpacked to int8): int8 per-channel and hybrid conv.
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    x = m.input("x", [1, 6, 6, 4], np.int8, quant=(0.05, -2))
    xf = m.input("xf", [1, 6, 6, 4], np.float32)
    outs = []
    co = fb.Conv2DOptionsT(); co.padding, co.strideH, co.strideW = fb.Padding.SAME, 1, 1
    co.fusedActivationFunction = fb.ActivationFunctionType.RELU
    oc = 5
    ws = RNG.random(oc) * 0.1 + 0.02
    w = m.packed_const("w", RNG.integers(-8, 8, (oc, 3, 3, 4)), "INT4", quant=(ws, [0] * oc, 0))
    b = m.const("b", RNG.integers(-500, 500, oc).astype(np.int32), quant=(0.05 * ws, [0] * oc, 0))
    o = m.tensor("conv", [1, 6, 6, oc], np.int8, quant=(0.3, -10))
    m.op("CONV_2D", [x, w, b], [o], "Conv2DOptions", co)
    outs.append(o)
    wh = m.packed_const("wh", RNG.integers(-8, 8, (oc, 3, 3, 4)), "INT4", quant=(ws, [0] * oc, 0))
    bh = m.const("bh", randn(oc))
    oh = m.tensor("hconv", [1, 6, 6, oc], np.float32)
    m.op("CONV_2D", [xf, wh, bh], [oh], "Conv2DOptions", co)
    outs.append(oh)
    do = fb.DepthwiseConv2DOptionsT(); do.padding, do.strideH, do.strideW, do.depthMultiplier = fb.Padding.VALID, 1, 1, 2
    dws = RNG.random(8) * 0.1 + 0.02
    dw = m.packed_const("dw", RNG.integers(-8, 8, (1, 3, 3, 8)), "INT4", quant=(dws, [0] * 8, 3))
    db = m.const("db", RNG.integers(-500, 500, 8).astype(np.int32), quant=(0.05 * dws, [0] * 8, 0))
    od = m.tensor("dconv", [1, 4, 4, 8], np.int8, quant=(0.2, 3))
    m.op("DEPTHWISE_CONV_2D", [x, dw, db], [od], "DepthwiseConv2DOptions", do)
    outs.append(od)
    m.output(*outs)
    return m.build(), [RNG.integers(-128, 128, (1, 6, 6, 4)).astype(np.int8), randn(1, 6, 6, 4)]



@case("q_batch_matmul_blockwise")
def _():
    # BATCH_MATMUL with int8 lhs and an N-D blockwise quantized constant rhs (EvalInt8BlockwiseRhs):
    # broadcast batches, adj_x / adj_y, int8 / float32 / float16 outputs.
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    x = m.input("x", [2, 3, 40], np.int8, quant=(0.05, 3))
    xt = m.input("xt", [2, 40, 3], np.int8, quant=(0.04, -1))
    outs = []
    for i, (lhs, adj_x, rshape, adj_y, tt, rng, bs, zp, out) in enumerate([
            (x, False, (40, 6), False, "INT4", (-8, 8), (16, 1), None, "int8"),
            (x, False, (2, 6, 40), True, "UINT4", (0, 16), (1, 2, 10), "int8", "float32"),
            (xt, True, (1, 40, 6), False, np.int8, (-127, 128), (1, 40, 3), "float", "float16"),
            (x, False, (40, 6), False, "INT2", (-2, 2), (8, 6), None, "int8")]):
        nb = tuple(-(-a // b) for a, b in zip(rshape, bs))
        sc = m.const(f"s{i}", (RNG.random(nb) * 0.05 + 0.01).astype(np.float32))
        zpi = -1
        if zp == "int8":
            zpi = m.const(f"z{i}", RNG.integers(5, 10, nb).astype(np.int8))
        elif zp == "float":
            zpi = m.const(f"z{i}", np.full(nb, 0.5, np.float32))
        q = m.blockwise(sc, zpi, block_shape=bs)
        vals = RNG.integers(*rng, rshape)
        if isinstance(tt, str):
            w = m.packed_const(f"w{i}", vals, tt, quant=q)
        else:
            w = m.const(f"w{i}", vals.astype(tt))
            m.tensors[w].quantization = q
        if out == "int8":
            o = m.tensor(f"o{i}", [2, 3, 6], np.int8, quant=(0.5, -4))
        else:
            o = m.tensor(f"o{i}", [2, 3, 6], np.float32 if out == "float32" else np.float16)
        bo = fb.BatchMatMulOptionsT(); bo.adjX, bo.adjY = adj_x, adj_y
        m.op("BATCH_MATMUL", [lhs, w], [o], "BatchMatMulOptions", bo)
        outs.append(o)
    m.output(*outs)
    return m.build(), [RNG.integers(-128, 128, (2, 3, 40)).astype(np.int8), RNG.integers(-128, 128, (2, 40, 3)).astype(np.int8)]



@case("q_batch_matmul_mixed")
def _():
    # BATCH_MATMUL: hybrid float x int8 (per-tensor / per-channel, symmetric / asymmetric inputs, adj flags,
    # broadcast), int8 x int8 -> float32 / float16 / int32, int16 x int8 -> int16.
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    xf = m.input("xf", [2, 3, 12], np.float32)
    x8 = m.input("x8", [2, 3, 12], np.int8, quant=(0.05, 2))
    x0 = m.input("x0", [2, 3, 12], np.int8, quant=(0.05, 0))
    x16 = m.input("x16", [2, 3, 12], np.int16, quant=(0.001, 0))
    outs = []

    def bmm(lhs, rhs, out, adj_x=False, adj_y=False, asym=False):
        bo = fb.BatchMatMulOptionsT(); bo.adjX, bo.adjY, bo.asymmetricQuantizeInputs = adj_x, adj_y, asym
        m.op("BATCH_MATMUL", [lhs, rhs], [out], "BatchMatMulOptions", bo)
        outs.append(out)

    w = m.const("w", RNG.integers(-127, 128, (12, 5)).astype(np.int8), quant=(0.02, 0))
    bmm(xf, w, m.tensor("h0", [2, 3, 5], np.float32))
    wc = m.const("wc", RNG.integers(-127, 128, (2, 12, 5)).astype(np.int8), quant=(RNG.random(5) * 0.03 + 0.01, [0] * 5, 2))
    bmm(xf, wc, m.tensor("h1", [2, 3, 5], np.float32), asym=True)
    wt = m.const("wt", RNG.integers(-127, 128, (5, 12)).astype(np.int8), quant=(RNG.random(5) * 0.03 + 0.01, [0] * 5, 0))
    bmm(xf, wt, m.tensor("h2", [2, 3, 5], np.float32), adj_y=True, asym=True)
    r8 = m.const("r8", RNG.integers(-128, 128, (12, 4)).astype(np.int8), quant=(0.03, -3))
    bmm(x8, r8, m.tensor("f32", [2, 3, 4], np.float32))
    bmm(x8, r8, m.tensor("f16", [2, 3, 4], np.float16))
    r0 = m.const("r0", RNG.integers(-128, 128, (2, 4, 12)).astype(np.int8), quant=(0.03, 0))
    bmm(x0, r0, m.tensor("i32", [2, 3, 4], np.int32, quant=(0.0015, 0)), adj_y=True)
    r16 = m.const("r16", RNG.integers(-127, 128, (12, 4)).astype(np.int8), quant=(0.02, 0))
    bmm(x16, r16, m.tensor("i16", [2, 3, 4], np.int16, quant=(0.0005, 0)))
    m.output(*outs)
    return m.build(), [randn(2, 3, 12), RNG.integers(-128, 128, (2, 3, 12)).astype(np.int8),
                       RNG.integers(-128, 128, (2, 3, 12)).astype(np.int8),
                       RNG.integers(-20000, 20000, (2, 3, 12)).astype(np.int16)]



@case("q_batch_matmul_int8")
def _():
    # int8 x int8 BATCH_MATMUL (int8 / int32 / float outputs) on shapes that exercise the GEMM path: K not a
    # multiple of 4, N > 16, adj flags, batch broadcast, non-zero zero points, constant and runtime rhs.
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    a = m.input("a", [2, 3, 17, 37], np.int8, quant=(0.04, 5))
    b = m.input("b", [2, 3, 37, 21], np.int8, quant=(0.03, -7))
    bt = m.input("bt", [1, 3, 21, 37], np.int8, quant=(0.03, 3))
    at = m.input("at", [2, 1, 37, 17], np.int8, quant=(0.05, -2))
    a0 = m.input("a0", [2, 3, 17, 37], np.int8, quant=(0.04, 0))
    outs = []

    def bmm(lhs, rhs, out, adj_x=False, adj_y=False):
        bo = fb.BatchMatMulOptionsT(); bo.adjX, bo.adjY = adj_x, adj_y
        m.op("BATCH_MATMUL", [lhs, rhs], [out], "BatchMatMulOptions", bo)
        outs.append(out)

    bmm(a, b, m.tensor("o0", [2, 3, 17, 21], np.int8, quant=(0.5, 3)))
    bmm(a, bt, m.tensor("o1", [2, 3, 17, 21], np.int8, quant=(0.4, -1)), adj_y=True)
    bmm(at, b, m.tensor("o2", [2, 3, 17, 21], np.int8, quant=(0.6, 0)), adj_x=True)
    w = m.const("w", RNG.integers(-128, 128, (37, 70)).astype(np.int8), quant=(0.02, 4))
    bmm(a, w, m.tensor("o3", [2, 3, 17, 70], np.int8, quant=(0.3, 2)))
    bmm(a, w, m.tensor("o4", [2, 3, 17, 70], np.float32))
    w0 = m.const("w0", RNG.integers(-128, 128, (3, 70, 37)).astype(np.int8), quant=(0.02, 0))
    bmm(a0, w0, m.tensor("o5", [2, 3, 17, 70], np.int32, quant=(0.0008, 0)), adj_y=True)
    m.output(*outs)
    i8 = lambda *s: RNG.integers(-128, 128, s).astype(np.int8)
    return m.build(), [i8(2, 3, 17, 37), i8(2, 3, 37, 21), i8(1, 3, 21, 37), i8(2, 1, 37, 17), i8(2, 3, 17, 37)]


@case("delegate_chain")
def _():
    # Float ADD / MUL chain broken by RELU / TANH nodes: a delegate that claims only ADD and MUL gets several
    # partitions (used by the delegate API tests; also a plain golden for the CPU kernels).
    from ai_edge_litert import schema_py_generated as fb
    m = hand_model()
    x = m.input("x", [1, 4, 4, 8], np.float32)
    c = m.const("c", randn(1, 4, 4, 8))

    def binop(kind, a, b, name):
        o = m.tensor(name, [1, 4, 4, 8], np.float32)
        if kind == "ADD":
            opt = fb.AddOptionsT(); m.op("ADD", [a, b], [o], "AddOptions", opt)
        else:
            opt = fb.MulOptionsT(); m.op("MUL", [a, b], [o], "MulOptions", opt)
        return o

    def unop(kind, a, name):
        o = m.tensor(name, [1, 4, 4, 8], np.float32)
        m.op(kind, [a], [o])
        return o

    y = binop("ADD", x, c, "y")
    z = binop("MUL", y, x, "z")
    r = unop("RELU", z, "r")
    w = binop("ADD", r, y, "w")
    t = unop("TANH", w, "t")
    v = binop("MUL", t, z, "v")
    u = binop("ADD", y, c, "u")
    m.output(v, u)
    return m.build(), [randn(1, 4, 4, 8)]


@case("audio_custom_ops")
def _():
    # Custom ops of the builtin resolver: AudioSpectrogram -> Mfcc, NumericVerify, aeq.hadamard_rotation.
    m = hand_model()
    wav = m.input("wav", [400, 2], np.float32)
    spec = m.tensor("spec", [2, 5, 65], np.float32)
    m.custom_op("AudioSpectrogram", [wav], [spec], {"window_size": 100, "stride": 75, "magnitude_squared": True})
    spec2 = m.tensor("spec2", [2, 3, 129], np.float32)
    m.custom_op("AudioSpectrogram", [wav], [spec2], {"window_size": 160, "stride": 100, "magnitude_squared": False})
    mfcc = m.tensor("mfcc", [2, 5, 13], np.float32)
    m.custom_op("Mfcc", [spec, m.const("rate", np.array([16000], np.int32))], [mfcc],
                {"upper_frequency_limit": 4000, "lower_frequency_limit": 20, "filterbank_channel_count": 20,
                 "dct_coefficient_count": 13})
    q = m.input("q", [3, 4], np.int8, quant=(0.05, 3))
    ref = m.input("ref", [3, 4], np.float32)
    nv = m.tensor("nv", [3, 4], np.float32)
    m.custom_op("NumericVerify", [q, ref], [nv], {"tolerance": 0.05, "log_if_failed": False})
    hx = m.input("hx", [2, 3, 64], np.float32)
    hy = m.tensor("hy", [2, 3, 64], np.float32)
    m.custom_op("aeq.hadamard_rotation", [hx], [hy], {"hadamard_size": 16, "random_binary_vector": [1, -1, 1]})
    m.output(spec, spec2, mfcc, nv, hy)
    t = np.arange(400, dtype=np.float32)[:, None]
    w = (np.sin(t * np.array([[0.05, 0.13]], np.float32)) + 0.1 * RNG.standard_normal((400, 2))).astype(np.float32)
    return m.build(), [w, RNG.integers(-128, 128, (3, 4)).astype(np.int8), randn(3, 4), randn(2, 3, 64)]


def perception_models(out_dir):
    """Models for the perception custom ops (tflite/kernels/perception), which the ai-edge-litert wheel does not
    register: written without golden outputs; the C# tests (PerceptionOpsTests) use upstream's unit-test data."""
    import struct
    d = os.path.join(out_dir, "perception")
    os.makedirs(d, exist_ok=True)

    def argmax(name, shape, stride, filt, padding, unpool=False):
        m = hand_model()
        x = m.input("x", list(shape), np.float32)
        o = m.tensor("o", [1], np.float32)
        idx = m.tensor("idx", [1], np.int32)
        m.custom_op("MaxPoolWithArgmax", [x], [o, idx], {
            "include_batch_in_index": False, "padding": padding,
            "ksize": [1, filt[0], filt[1], 1], "strides": [1, stride[0], stride[1], 1]})
        outs = [o, idx]
        if unpool:
            u = m.tensor("u", [1], np.float32)
            pad = 1 if padding == "SAME" else 2  # kTfLitePaddingSame / Valid
            params = struct.pack("<10i", pad, stride[1], stride[0], filt[1], filt[0], 0, 0, 0, 0, 0)
            m.custom_op("MaxUnpooling2D", [o, idx], [u], params)
            outs.append(u)
        m.output(*outs)
        with open(os.path.join(d, name + ".tflite"), "wb") as f:
            f.write(m.build())

    argmax("argmax_simple", (1, 2, 4, 1), (2, 2), (2, 2), "SAME", unpool=True)
    argmax("argmax_strides2x1", (1, 4, 2, 2), (2, 1), (2, 2), "SAME", unpool=True)
    argmax("argmax_strides2x2", (1, 4, 8, 1), (2, 2), (2, 2), "SAME", unpool=True)
    argmax("argmax_strides2x2_unfit", (1, 4, 7, 1), (2, 2), (2, 2), "SAME")
    argmax("argmax_valid", (1, 4, 5, 1), (2, 2), (2, 3), "VALID", unpool=True)
    argmax("argmax_valid_unfit", (1, 4, 6, 1), (2, 2), (2, 3), "VALID")
    for name, shape, fshape in [("warp", (1, 4, 4, 1), (1, 4, 4, 2)), ("warp_batch", (2, 4, 4, 3), (2, 4, 4, 2))]:
        m = hand_model()
        x = m.input("x", list(shape), np.float32)
        fl = m.input("flow", list(fshape), np.float32)
        o = m.tensor("o", list(shape), np.float32)
        m.custom_op("DenseImageWarp", [x, fl], [o])
        m.output(o)
        with open(os.path.join(d, name + ".tflite"), "wb") as f:
            f.write(m.build())
    # "Resampler" (tensorflow_addons): no upstream CPU kernel, the GPU delegate parses it (GpuDelegateTests checks
    # it against a bilinear reference).
    m = hand_model()
    x = m.input("x", [2, 5, 6, 3], np.float32)
    w = m.input("warp", [2, 4, 3, 2], np.float32)
    o = m.tensor("o", [2, 4, 3, 3], np.float32)
    m.custom_op("Resampler", [x, w], [o])
    m.output(o)
    with open(os.path.join(d, "resampler.tflite"), "wb") as f:
        f.write(m.build())
    print("ok   perception models")


# ---------------------------------------------------------------- exact_f32_*: builtin float kernels, bit for bit
# Shapes and values that expose the builtin kernels' arithmetic (Eigen packet math built without FMA, Eigen's
# reduction order and aligned / scalar split, libm, Eigen's non-FMA GEMM); the port's exact mode must reproduce them
# bit for bit (GoldenTests.ExactModeFloatKernelsAreBitExact).
def _attention_logits(rows, depth, seed):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((rows, depth)) * 6).astype(np.float32)
    masked = rng.random((rows, depth - depth // 2)) < 0.5
    x[:, depth // 2:] += np.float32(-0.7 * np.finfo(np.float32).max) * masked
    x[::3, :50] -= 95.0  # exp arguments in (-104, -87): pexp's generic ldexp path
    return x


unary("exact_f32_mean_last_axis", lambda x: tf.reduce_mean(x, axis=-1, keepdims=True), (8, 1024))
unary("exact_f32_mean_last_axis_odd", lambda x: tf.reduce_mean(x, axis=-1), (5, 1001))
unary("exact_f32_mean_all", lambda x: tf.reduce_mean(x), (3, 333))
unary("exact_f32_rms_norm", lambda x: x * tf.math.rsqrt(tf.reduce_mean(x * x, axis=-1, keepdims=True) + 1e-6), (6, 512))
unary("exact_f32_softmax_attention", tf.nn.softmax, (16, 4096), gen=lambda s: _attention_logits(*s, 1))
unary("exact_f32_softmax_odd", tf.nn.softmax, (7, 1001), gen=lambda s: _attention_logits(*s, 2))
unary("exact_f32_logistic", tf.sigmoid, (37, 13), gen=lambda s: randn(*s, scale=30))
unary("exact_f32_exp", tf.exp, (8, 61), gen=lambda s: randn(*s, scale=8))
unary("exact_f32_log", tf.math.log, (8, 61), gen=lambda s: np.abs(randn(*s, scale=40)) + 1e-3)
unary("exact_f32_sin", tf.sin, (8, 61), gen=lambda s: (RNG.random(s) * 200).astype(np.float32))
unary("exact_f32_cos", tf.cos, (8, 61), gen=lambda s: (RNG.random(s) * 200).astype(np.float32))


@case("exact_f32_batch_matmul")
def _():
    return convert(lambda a, b: tf.linalg.matmul(a, b), [spec(2, 64, 512), spec(2, 512, 40)]), [randn(2, 64, 512), randn(2, 512, 40)]


@case("exact_f32_batch_matmul_adj_y")
def _():
    fn = lambda a, b: tf.raw_ops.BatchMatMulV2(x=a, y=b, adj_x=False, adj_y=True)
    a = np.abs(randn(2, 33, 300)); a /= a.sum(-1, keepdims=True)
    return convert(fn, [spec(2, 33, 300), spec(2, 24, 300)]), [a, randn(2, 24, 300)]



# Few LHS rows against a transposed RHS (decode attention): BatchMatMulKernel's unpacked small-M path.
@case("batch_matmul_adj_y_small_m")
def _():
    fn = lambda a, b: tf.raw_ops.BatchMatMulV2(x=a, y=b, adj_x=False, adj_y=True)
    return convert(fn, [spec(3, 2, 300), spec(3, 75, 300)]), [randn(3, 2, 300), randn(3, 75, 300)]


@case("batch_matmul_adj_y_small_m_bcast")
def _():
    fn = lambda a, b: tf.raw_ops.BatchMatMulV2(x=a, y=b, adj_x=False, adj_y=True)
    return convert(fn, [spec(2, 3, 4, 64), spec(1, 3, 130, 64)]), [randn(2, 3, 4, 64), randn(1, 3, 130, 64)]


def main():
    out_dir = sys.argv[1]
    filt = sys.argv[2] if len(sys.argv) > 2 else None
    os.makedirs(out_dir, exist_ok=True)
    if not filt or filt == "perception":
        perception_models(out_dir)
    failed = []
    for name, fn in CASES.items():
        if filt and filt not in name:
            continue
        try:
            global LAST_ARG_NAMES
            LAST_ARG_NAMES = None
            model, inputs = fn()
            emit(out_dir, name, model, inputs, LAST_ARG_NAMES)
            print("ok  ", name)
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            print("FAIL", name, type(e).__name__, str(e).splitlines()[0][:200])
    if failed:
        print("failed:", failed)
        sys.exit(1)


if __name__ == "__main__":
    main()
