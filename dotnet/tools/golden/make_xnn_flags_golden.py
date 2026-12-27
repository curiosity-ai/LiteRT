#!/usr/bin/env python3
"""Goldens for the XNNPACK delegate flags (CpuOptions::SetXNNPackFlags) the port follows.

Usage: make_xnn_flags_golden.py <golden_dir>   (venv with ai-edge-litert, numpy, flatbuffers)
       make_xnn_flags_golden.py --arm64 <golden_dir>   (aarch64 Python: adds the *_arm64_* arrays)

Writes xnn_flags_<name>.tflite / .npz: input_<i>, output_<i> (builtin kernels), output_xnnpack_<i> (the default CPU
path: CompiledModel without flags; the same as the interpreter's OpResolverType.AUTO) and output_xnnpack_dynfc_<i>
(CompiledModel with xnnpack_flags = QS8 | QU8 | DYNAMIC_FULLY_CONNECTED | ENABLE_LATEST_OPERATORS, LiteRT-LM's flags).
Upstream's default flags (QS8 | QU8) leave a float FULLY_CONNECTED with runtime weights or bias to the builtin kernel;
DYNAMIC_FULLY_CONNECTED gives it to XNNPACK. A quasi-static filter (DEQUANTIZE of a constant) is XNNPACK's either way.
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
from ai_edge_litert import interpreter as litert
from ai_edge_litert import schema_py_generated as fb
from ai_edge_litert.compiled_model import CompiledModel
from ai_edge_litert.hardware_accelerator import HardwareAccelerator
from ai_edge_litert.options import CpuOptions, Options

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hand_model import HandModel  # noqa: E402

rng = np.random.default_rng(20261227)
LM_FLAGS = 0x1 | 0x2 | 0x8 | 0x40


def fc_opts(act=fb.ActivationFunctionType.NONE):
    o = fb.FullyConnectedOptionsT()
    o.fusedActivationFunction = act
    return o


def dynamic_fc():
    """Runtime weights + runtime bias with a fused RELU; constant weights + runtime bias, then a RELU node (the
    delegate's clamp merging needs the producer delegated); a DEQUANTIZE (float16 -> float32) filter."""
    k, n, m = 72, 13, 5
    h = HandModel()
    x = h.input("x", [m, k], np.float32)
    w = h.input("w", [n, k], np.float32)
    b = h.input("b", [n], np.float32)
    y0 = h.tensor("y0", [m, n], np.float32)
    h.op("FULLY_CONNECTED", [x, w, b], [y0], "FullyConnectedOptions", fc_opts(fb.ActivationFunctionType.RELU))
    wc = h.const("wc", (rng.standard_normal((n, k)) / np.sqrt(k)).astype(np.float32))
    y1 = h.tensor("y1", [m, n], np.float32)
    h.op("FULLY_CONNECTED", [x, wc, b], [y1], "FullyConnectedOptions", fc_opts())
    y1r = h.tensor("y1r", [m, n], np.float32)
    h.op("RELU", [y1], [y1r])
    w16 = h.const("w16", (rng.standard_normal((n, k)) / np.sqrt(k)).astype(np.float16))
    wq = h.tensor("wq", [n, k], np.float32)
    h.op("DEQUANTIZE", [w16], [wq])
    y2 = h.tensor("y2", [m, n], np.float32)
    h.op("FULLY_CONNECTED", [x, wq, -1], [y2], "FullyConnectedOptions", fc_opts())
    y3 = h.tensor("y3", [m, n], np.float32)
    h.op("FULLY_CONNECTED", [x, w, -1], [y3], "FullyConnectedOptions", fc_opts())
    h.output(y0, y1r, y2, y3)
    inputs = [rng.standard_normal((m, k)).astype(np.float32), (rng.standard_normal((n, k)) / np.sqrt(k)).astype(np.float32),
              rng.standard_normal(n).astype(np.float32)]
    return h.build(), inputs


CASES = {"dynamic_fc": dynamic_fc}


def run_interpreter(path, inputs, resolver):
    it = litert.Interpreter(model_path=path, experimental_op_resolver_type=resolver)
    it.allocate_tensors()
    for d, x in zip(it.get_input_details(), inputs):
        it.set_tensor(d["index"], x)
    it.invoke()
    return [it.get_tensor(d["index"]) for d in it.get_output_details()]


def run_compiled(path, inputs, flags, like):
    cpu = CpuOptions(xnnpack_flags=flags) if flags is not None else None
    cm = CompiledModel.from_file(path, options=Options(HardwareAccelerator.CPU, cpu_options=cpu))
    ins, outs = cm.create_input_buffers(0), cm.create_output_buffers(0)
    for b, x in zip(ins, inputs):
        b.write(x)
    cm.run_by_index(0, ins, outs)
    return [b.read(y.size, y.dtype).reshape(y.shape) for b, y in zip(outs, like)]


def add_arm64(out_dir):
    """--arm64 (an aarch64 Python, e.g. under qemu-user with QEMU_CPU=neoverse-n1, like add_arm64_xnnpack_outputs.py):
    adds output_xnnpack_arm64_<i> and output_xnnpack_dynfc_arm64_<i> to the existing cases; other arrays are kept."""
    import platform
    if platform.machine() not in ("aarch64", "arm64"):
        sys.exit(f"--arm64 needs an aarch64 Python (this is {platform.machine()})")
    for name in CASES:
        npz = os.path.join(out_dir, f"xnn_flags_{name}.npz")
        path = npz[:-4] + ".tflite"
        with np.load(npz) as z:
            arrays = {k: z[k] for k in z.files}
        inputs = [arrays[f"input_{i}"] for i in range(sum(1 for k in arrays if k.startswith("input_")))]
        like = [arrays[f"output_{i}"] for i in range(sum(1 for k in arrays if k.startswith("output_") and k[7:].isdigit()))]
        default = run_compiled(path, inputs, None, like)
        dynfc = run_compiled(path, inputs, LM_FLAGS, like)
        for i in range(len(like)):
            arrays[f"output_xnnpack_arm64_{i}"], arrays[f"output_xnnpack_dynfc_arm64_{i}"] = default[i], dynfc[i]
        np.savez(npz, **arrays)
        same = lambda a, b: [np.array_equal(x.view(np.uint32), y.view(np.uint32)) for x, y in zip(a, b)]  # noqa: E731
        print(f"xnn_flags_{name} (arm64): default == x86 {same(default, [arrays[f'output_xnnpack_{i}'] for i in range(len(like))])}; "
              f"dynfc == x86 {same(dynfc, [arrays[f'output_xnnpack_dynfc_{i}'] for i in range(len(like))])}")


def main():
    if sys.argv[1] == "--arm64":
        add_arm64(sys.argv[2])
        return
    out_dir = sys.argv[1]
    for name, make in CASES.items():
        data, inputs = make()
        path = os.path.join(out_dir, f"xnn_flags_{name}.tflite")
        with open(path, "wb") as f:
            f.write(data)
        builtin = run_interpreter(path, inputs, litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        auto = run_interpreter(path, inputs, litert.OpResolverType.AUTO)
        default = run_compiled(path, inputs, None, builtin)
        dynfc = run_compiled(path, inputs, LM_FLAGS, builtin)
        assert all(np.array_equal(a.view(np.uint32), b.view(np.uint32)) for a, b in zip(auto, default)), "AUTO != CompiledModel"
        arrays = {f"input_{i}": x for i, x in enumerate(inputs)}
        for i in range(len(builtin)):
            arrays[f"output_{i}"], arrays[f"output_xnnpack_{i}"], arrays[f"output_xnnpack_dynfc_{i}"] = builtin[i], default[i], dynfc[i]
        np.savez(os.path.join(out_dir, f"xnn_flags_{name}.npz"), **arrays)
        same = lambda a, b: [np.array_equal(x.view(np.uint32), y.view(np.uint32)) for x, y in zip(a, b)]  # noqa: E731
        print(f"xnn_flags_{name}: default == builtin {same(default, builtin)}; dynfc == builtin {same(dynfc, builtin)}")


if __name__ == "__main__":
    main()
