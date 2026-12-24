#!/usr/bin/env python3
"""Records upstream LiteRT's magic number replacement (litert/runtime/magic_number_utils.cc) for the C# port.

The ai-edge-litert wheel's Python API has no magic number options, so this drives its C API (libLiteRt.so) with
ctypes: an environment with LiteRtMagicNumberConfigs, a CPU CompiledModel (which replaces the magic numbers in the
model), the signature shapes of the model afterwards, and the outputs of running the replaced signatures.

  python3 make_magic_number_golden.py <litert repo> <out dir>

Writes <out dir>/magic_numbers/<case>.npz with, per signature s:
  shape_<s>_in_<name> / shape_<s>_out_<name>   the tensor shapes after the replacement
and per signature that is run:
  input_<s>_<name> / output_<s>_<name>         inputs and upstream's outputs (XNNPACK, the default CPU path; of
                                               the KV cache outputs only layer 0's)
"""
import ctypes
import os
import sys

import numpy as np

import ai_edge_litert

LIB = ctypes.CDLL(os.path.join(os.path.dirname(ai_edge_litert.__file__), "libLiteRt.so"))

MAX_RANK = 8


class Layout(ctypes.Structure):
  _fields_ = [("bits", ctypes.c_uint), ("dimensions", ctypes.c_int32 * MAX_RANK),
              ("strides", ctypes.c_uint32 * MAX_RANK)]


class RankedTensorType(ctypes.Structure):
  _fields_ = [("element_type", ctypes.c_int), ("layout", Layout)]


class Any(ctypes.Structure):
  _fields_ = [("type", ctypes.c_int), ("ptr_value", ctypes.c_void_p)]


class EnvOption(ctypes.Structure):
  _fields_ = [("tag", ctypes.c_int), ("value", Any)]


class MagicNumberConfig(ctypes.Structure):
  _fields_ = [("magic_number", ctypes.c_int64), ("target_number", ctypes.c_int64),
              ("signature_prefix", ctypes.c_char_p)]


kLiteRtEnvOptionTagMagicNumberConfigs = 16
kLiteRtAnyTypeVoidPtr = 9
kLiteRtHwAcceleratorCpu = 1
DTYPES = {1: np.float32, 2: np.int32, 4: np.int64, 6: np.bool_, 9: np.int8, 3: np.uint8}


def check(status, what):
  if status != 0:
    raise RuntimeError(f"{what} failed: {status}")


def make_env(configs):
  class Configs(ctypes.Structure):
    _fields_ = [("num_configs", ctypes.c_int64), ("configs", MagicNumberConfig * len(configs))]

  c = Configs()
  c.num_configs = len(configs)
  for i, (magic, target, prefix) in enumerate(configs):
    c.configs[i] = MagicNumberConfig(magic, target, prefix.encode() if prefix else None)
  option = EnvOption(kLiteRtEnvOptionTagMagicNumberConfigs, Any(kLiteRtAnyTypeVoidPtr, ctypes.addressof(c)))
  env = ctypes.c_void_p()
  check(LIB.LiteRtCreateEnvironment(1, ctypes.byref(option), ctypes.byref(env)), "LiteRtCreateEnvironment")
  return env, c


def tensor_type(tensor):
  t = RankedTensorType()
  check(LIB.LiteRtGetRankedTensorType(tensor, ctypes.byref(t)), "LiteRtGetRankedTensorType")
  rank = t.layout.bits & 0x7F
  return t, [t.layout.dimensions[i] for i in range(rank)]


def signature_tensors(signature, outputs):
  count = ctypes.c_size_t()
  get_num = LIB.LiteRtGetNumSignatureOutputs if outputs else LIB.LiteRtGetNumSignatureInputs
  get_name = LIB.LiteRtGetSignatureOutputName if outputs else LIB.LiteRtGetSignatureInputName
  get_tensor = LIB.LiteRtGetSignatureOutputTensorByIndex if outputs else LIB.LiteRtGetSignatureInputTensorByIndex
  check(get_num(signature, ctypes.byref(count)), "num tensors")
  result = []
  for i in range(count.value):
    name = ctypes.c_char_p()
    check(get_name(signature, ctypes.c_size_t(i), ctypes.byref(name)), "name")
    tensor = ctypes.c_void_p()
    check(get_tensor(signature, ctypes.c_size_t(i), ctypes.byref(tensor)), "tensor")
    result.append((name.value.decode(), tensor))
  return result


def aligned(nbytes):
  raw = np.zeros(nbytes + 128, np.uint8)
  offset = (-raw.ctypes.data) % 64
  return raw[offset:offset + max(nbytes, 1)]


def host_buffer(ttype, array):
  buf = ctypes.c_void_p()
  check(LIB.LiteRtCreateTensorBufferFromHostMemory(ctypes.byref(ttype), ctypes.c_void_p(array.ctypes.data),
                                                   ctypes.c_size_t(array.nbytes), None, ctypes.byref(buf)),
        "LiteRtCreateTensorBufferFromHostMemory")
  return buf


def make_input(name, dtype, shape, rng):
  if dtype == np.float32:
    if "kv_cache" in name:
      # Empty caches keep the recorded arrays small; the run fills in the new entries.
      return np.zeros(shape, np.float32)
    if "mask" in name:
      return np.where(rng.random(shape) < 0.7, 0.0, -1e9).astype(np.float32)
    return rng.standard_normal(shape).astype(np.float32)
  if "pos" in name:
    return np.arange(int(np.prod(shape)), dtype=dtype).reshape(shape)
  return rng.integers(0, 100, size=shape).astype(dtype)


def record(model_path, configs, run_signatures, out_path, seed=0):
  env, keep = make_env(configs)
  # The wheel maps model files read-only, so the in-place replacement needs a model in writable memory (upstream's
  # tests load theirs with allow_modifications).
  with open(model_path, "rb") as f:
    data = f.read()
  model_bytes = aligned(len(data))
  model_bytes[:] = np.frombuffer(data, np.uint8)
  model = ctypes.c_void_p()
  check(LIB.LiteRtCreateModelFromBuffer(env, ctypes.c_void_p(model_bytes.ctypes.data), ctypes.c_size_t(len(data)),
                                        ctypes.byref(model)), "LiteRtCreateModelFromBuffer")
  options = ctypes.c_void_p()
  check(LIB.LiteRtCreateOptions(ctypes.byref(options)), "LiteRtCreateOptions")
  check(LIB.LiteRtSetOptionsHardwareAccelerators(options, kLiteRtHwAcceleratorCpu), "accelerators")
  compiled = ctypes.c_void_p()
  check(LIB.LiteRtCreateCompiledModel(env, model, options, ctypes.byref(compiled)), "LiteRtCreateCompiledModel")
  rng = np.random.default_rng(seed)
  arrays = {}
  num_signatures = ctypes.c_size_t()
  check(LIB.LiteRtGetNumModelSignatures(model, ctypes.byref(num_signatures)), "signatures")
  for s in range(num_signatures.value):
    signature = ctypes.c_void_p()
    check(LIB.LiteRtGetModelSignature(model, ctypes.c_size_t(s), ctypes.byref(signature)), "signature")
    key = ctypes.c_char_p()
    check(LIB.LiteRtGetSignatureKey(signature, ctypes.byref(key)), "key")
    key = key.value.decode()
    inputs = signature_tensors(signature, outputs=False)
    outputs = signature_tensors(signature, outputs=True)
    for name, tensor in inputs:
      arrays[f"shape_{key}_in_{name}"] = np.array(tensor_type(tensor)[1], np.int32)
    for name, tensor in outputs:
      arrays[f"shape_{key}_out_{name}"] = np.array(tensor_type(tensor)[1], np.int32)
    if key not in run_signatures:
      continue
    in_buffers, out_buffers, out_arrays = [], [], []
    for name, tensor in inputs:
      ttype, shape = tensor_type(tensor)
      value = make_input(name, DTYPES[ttype.element_type], shape, rng)
      storage = aligned(value.nbytes)
      storage[:value.nbytes] = value.view(np.uint8).reshape(-1)
      arrays[f"input_{key}_{name}"] = value
      in_buffers.append((host_buffer(ttype, storage), storage))
    for name, tensor in outputs:
      ttype, shape = tensor_type(tensor)
      dtype = DTYPES[ttype.element_type]
      storage = aligned(int(np.prod(shape)) * np.dtype(dtype).itemsize)
      out_buffers.append((host_buffer(ttype, storage), storage))
      out_arrays.append((name, dtype, shape, storage))
    ins = (ctypes.c_void_p * len(in_buffers))(*[b for b, _ in in_buffers])
    outs = (ctypes.c_void_p * len(out_buffers))(*[b for b, _ in out_buffers])
    check(LIB.LiteRtRunCompiledModel(compiled, ctypes.c_size_t(s), ctypes.c_size_t(len(in_buffers)), ins,
                                     ctypes.c_size_t(len(out_buffers)), outs), "LiteRtRunCompiledModel")
    for name, dtype, shape, storage in out_arrays:
      # Of the KV caches, only the first layer's is kept (size).
      if "kv_cache" in name and not name.endswith("_0"):
        continue
      n = int(np.prod(shape)) * np.dtype(dtype).itemsize
      arrays[f"output_{key}_{name}"] = storage[:n].view(dtype).reshape(shape).copy()
  os.makedirs(os.path.dirname(out_path), exist_ok=True)
  np.savez_compressed(out_path, **arrays)
  del keep, model_bytes
  print(out_path, len(arrays), "arrays")


def main():
  repo, out = sys.argv[1], sys.argv[2]
  testdata = os.path.join(repo, "litert", "test", "testdata")
  # magic_number_composite.tflite: 131 in the input shape and in the decomposition's slice, cache_size = 2 * 4099 in
  # the attributes of odml.cache_update. (XNNPACK runs odml.rms_norm as an RMS norm rather than its decomposition,
  # so the test checks its output against the decomposition; the shapes are upstream's.)
  record(os.path.join(testdata, "magic_number_composite.tflite"), [(131, 64, None), (4099, 1024, None)],
         ["serving_default"], os.path.join(out, "magic_numbers", "composite.npz"))
  # model_magic_test.tflite (magic_number_utils_test's model) with the short context of
  # ReplaceMagicNumbersIfAny_SuccessWithSupersetVerifications_ShortContext.
  record(os.path.join(testdata, "model_magic_test.tflite"),
         [(8209, 128, None), (4099, 64, "prefill"), (11, 3, "decode")],
         ["prefill", "decode"], os.path.join(out, "magic_numbers", "model_magic_test_short.npz"))


if __name__ == "__main__":
  main()
