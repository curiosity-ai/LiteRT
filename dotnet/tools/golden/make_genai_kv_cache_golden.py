#!/usr/bin/env python3
"""Models and goldens for the genai KV-cache custom ops (tflite/experimental/genai/kvcache.cc, Register_KV_CACHE:
"odml.update_kv_cache"; external_kvcache.cc, Register_EXTERNAL_KV_CACHE: "odml.update_external_kv_cache").

Usage: make_genai_kv_cache_golden.py <golden_dir>   (venv with ai-edge-litert, numpy, flatbuffers)

Writes <golden_dir>/genai/:
  kv_cache_test.tflite, external_kv_cache_test_{1,2}.tflite: the single-op models of kvcache_test.cc /
      external_kvcache_test.cc (SimpleCacheOpModel, ExternalKVSingleOpModel: no custom options, the cache outputs of
      SimpleCacheOpModel without a shape), used by the ports of those tests;
  <case>.tflite / .npz: models run step by step by the wheel's builtin kernels with GenAIOpsRegisterer
      (BUILTIN_WITHOUT_DEFAULT_DELEGATES; XNNPACK does not take these ops): step<s>_input_<i>, step<s>_output_<i>
      (absent for a step whose invoke fails), step<s>_ok (1 / 0), and step<s>_shape_<i> for inputs resized before it.
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ai_edge_litert import interpreter as litert
from ai_edge_litert import pywrap_genai_ops

from hand_model import HandModel

rng = np.random.default_rng(20261225)


def kv_cache_model(t, n, h, layers=None, out_shape=True):
    """Position (int64 [t]) and per layer key / value [1, t, n, h] -> full key / value caches per layer. `layers` is
    a list of (kv_cache_max, num_layers, layer_index) custom options, or None for one op without options."""
    m = HandModel()
    pos = m.input("position", [t], np.int64)
    ops = layers if layers is not None else [None]
    outs = []
    for li, opts in enumerate(ops):
        k = m.input(f"key_{li}", [1, t, n, h], np.float32)
        v = m.input(f"value_{li}", [1, t, n, h], np.float32)
        shape = [1, opts[0], n, h] if out_shape and opts else []
        kf = m.tensor(f"full_key_{li}", shape, np.float32)
        vf = m.tensor(f"full_value_{li}", shape, np.float32)
        # Without options: an empty custom_options vector, as SingleOpModel::SetCustomOp(name, {}, ...) writes (upstream's
        # flexbuffers::GetRoot reads the bytes before the options, so a model without the vector would crash it).
        options = b"" if opts is None else {"kv_cache_max": opts[0], "num_layers": opts[1], "layer_index": opts[2]}
        m.custom_op("odml.update_kv_cache", [pos, k, v], [kf, vf], options)
        outs += [kf, vf]
    m.output(*outs)
    return m.build()


def external_model(s, n, h, t):
    """k_cache, v_cache [1, s, n, h], position (int32 [t]), k_slice, v_slice [1, t, n, h] -> updated caches."""
    m = HandModel()
    kc = m.input("k_cache", [1, s, n, h], np.float32)
    vc = m.input("v_cache", [1, s, n, h], np.float32)
    pos = m.input("position", [t], np.int32)
    ks = m.input("k_slice", [1, t, n, h], np.float32)
    vs = m.input("v_slice", [1, t, n, h], np.float32)
    ko = m.tensor("updated_k_cache", [1, s, n, h], np.float32)
    vo = m.tensor("updated_v_cache", [1, s, n, h], np.float32)
    m.custom_op("odml.update_external_kv_cache", [kc, vc, pos, ks, vs], [ko, vo], b"")
    m.output(ko, vo)
    return m.build()


def run_steps(model, steps):
    """steps: list of (inputs, resize) where resize maps input index -> new shape (then allocate_tensors)."""
    it = litert.InterpreterWithCustomOps(model_content=model,
                                         experimental_op_resolver_type=litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
                                         custom_op_registerers=[pywrap_genai_ops.GenAIOpsRegisterer])
    it.allocate_tensors()
    arrays = {}
    for s, (inputs, resize) in enumerate(steps):
        if resize:
            for i, shape in resize.items():
                it.resize_tensor_input(it.get_input_details()[i]["index"], shape)
                arrays[f"step{s}_shape_{i}"] = np.array(shape, np.int32)
            it.allocate_tensors()
        for i, (d, x) in enumerate(zip(it.get_input_details(), inputs)):
            it.set_tensor(d["index"], x)
            arrays[f"step{s}_input_{i}"] = x
        try:
            it.invoke()
            ok = True
        except RuntimeError:
            ok = False
        arrays[f"step{s}_ok"] = np.array(1 if ok else 0, np.int32)
        if ok:
            for o, d in enumerate(it.get_output_details()):
                arrays[f"step{s}_output_{o}"] = it.get_tensor(d["index"]).copy()
    return arrays


def kv_steps(t, n, h, layers, positions, resize_at=None):
    steps = []
    for s, p in enumerate(positions):
        tt = len(p)
        resize = None
        if resize_at is not None and s == resize_at:
            resize = {0: [tt]}
            for li in range(layers):
                resize[1 + 2 * li] = [1, tt, n, h]
                resize[2 + 2 * li] = [1, tt, n, h]
        ins = [np.array(p, np.int64)]
        for _ in range(layers):
            ins.append(rng.uniform(-1, 1, (1, tt, n, h)).astype(np.float32))
            ins.append(rng.uniform(-1, 1, (1, tt, n, h)).astype(np.float32))
        steps.append((ins, resize))
    return steps


def external_steps(s, n, h, positions):
    steps = []
    for p in positions:
        t = len(p)
        steps.append(([rng.uniform(-1, 1, (1, s, n, h)).astype(np.float32),
                       rng.uniform(-1, 1, (1, s, n, h)).astype(np.float32),
                       np.array(p, np.int32),
                       rng.uniform(-1, 1, (1, t, n, h)).astype(np.float32),
                       rng.uniform(-1, 1, (1, t, n, h)).astype(np.float32)], None))
    return steps


def main():
    out = os.path.join(sys.argv[1], "genai")
    os.makedirs(out, exist_ok=True)

    def save(name, model, arrays=None):
        with open(os.path.join(out, name + ".tflite"), "wb") as f:
            f.write(model)
        if arrays is not None:
            np.savez_compressed(os.path.join(out, name + ".npz"), **arrays)
            print(name, "steps:", sum(1 for k in arrays if k.endswith("_ok")),
                  "failed:", [k for k, v in arrays.items() if k.endswith("_ok") and int(v) == 0])

    # The unit tests' models.
    save("kv_cache_test", kv_cache_model(2, 2, 3, out_shape=False))
    save("external_kv_cache_test_1", external_model(3, 2, 2, 1))
    save("external_kv_cache_test_2", external_model(3, 2, 2, 2))

    # Two layers sharing the cache resources (kv_cache_max 6): fill, shift by two and by three slots, a resize to one
    # slot that shifts again, a write within the span, a position before the first slot (fails), then a jump of exactly
    # kv_cache_max slots (the span moves without data motion; a longer jump would write past the cache, see the port).
    positions = [[0, 1], [2, 3], [4, 5], [6, 7], [9, 10], [11], [8], [3], [17]]
    model = kv_cache_model(2, 2, 3, layers=[(6, 2, 0), (6, 2, 1)])
    save("kv_cache_two_layers", model, run_steps(model, kv_steps(2, 2, 3, 2, positions, resize_at=5)))
    # Default options (2048 entries, 32 layers, layer 0) and a prefill of 5.
    model = kv_cache_model(5, 1, 4)
    save("kv_cache_defaults", model, run_steps(model, kv_steps(5, 1, 4, 1, [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])))
    # A layer index past num_layers' default and a cache of 4 with a three-slot input.
    model = kv_cache_model(3, 2, 2, layers=[(4, 3, 2)])
    save("kv_cache_layer2", model, run_steps(model, kv_steps(3, 2, 2, 1, [[0, 1, 2], [3, 4, 5], [1, 2, 3], [6, 7, 8]])))

    # External caches: in order, a decrease that ends the update, repeated positions, the last slot, out of bounds.
    model = external_model(5, 2, 3, 3)
    save("external_kv_cache", model,
         run_steps(model, external_steps(5, 2, 3, [[0, 1, 2], [2, 3, 4], [3, 1, 4], [2, 2, 2], [4, 0, 0], [1, 2, 5]])))


if __name__ == "__main__":
    main()
