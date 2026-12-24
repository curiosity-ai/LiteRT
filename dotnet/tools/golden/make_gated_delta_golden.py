#!/usr/bin/env python3
"""Goldens for the gated delta net custom ops (litert/experimental/custom_ops/gated_delta_net) from upstream's code.

Usage: make_gated_delta_golden.py <litert repo> <out dir> [--cxx clang++] [--eigen <include dir>]

Compiles upstream's gated_delta_update_impl.cc (Eigen; clang++ -O2 like the release builds, x86-64 baseline: SSE2)
with a C wrapper into a temporary shared library and records ComputeTrilInv, ComputeGatedDeltaUpdateRecurrent (with
and without valid_len, GQA) and ComputeGatedDeltaUpdateChunked on random inputs, writing <out dir>/<case>.npz with the
inputs (q, k, v, beta, g, rec, valid_len, x) and upstream's outputs (out, state / y). Eigen defaults to the headers of
the tensorflow wheel in the running interpreter's environment.
"""
import ctypes
import os
import subprocess
import sys
import tempfile

import numpy as np

WRAPPER = r"""
#include "litert/experimental/custom_ops/gated_delta_net/gated_delta_update_impl.h"
extern "C" {
void tril_inv(const float* in, float* out, int total, int c) {
  litert::gated_delta_net::ComputeTrilInv(in, out, total, c);
}
void recurrent(const float* q, const float* k, const float* v, const float* beta, const float* g, const float* rec,
               float* out, float* state, int b, int h, int n, int dk, int dv, int hk, const int* valid_len) {
  litert::gated_delta_net::ComputeGatedDeltaUpdateRecurrent(q, k, v, beta, g, rec, out, state, b, h, n, dk, dv, hk,
                                                            valid_len);
}
void chunked(const float* q, const float* k, const float* v, const float* beta, const float* g, const float* rec,
             float* out, float* state, int b, int h, int n, int dk, int dv, int hk) {
  litert::gated_delta_net::ComputeGatedDeltaUpdateChunked(q, k, v, beta, g, rec, out, state, b, h, n, dk, dv, hk);
}
}
"""


def build(repo, cxx, eigen, tmp):
    src = os.path.join(repo, "litert", "experimental", "custom_ops", "gated_delta_net", "gated_delta_update_impl.cc")
    wrapper = os.path.join(tmp, "wrapper.cc")
    with open(wrapper, "w") as f:
        f.write(WRAPPER)
    lib = os.path.join(tmp, "libgdn.so")
    subprocess.check_call([cxx, "-O2", "-std=c++17", "-shared", "-fPIC", "-DNDEBUG", f"-I{repo}", f"-I{eigen}", src, wrapper,
                           "-o", lib])
    return ctypes.CDLL(lib)


def ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p) if a is not None else None


def main():
    repo, out = sys.argv[1], sys.argv[2]
    args = sys.argv[3:]
    cxx = args[args.index("--cxx") + 1] if "--cxx" in args else "clang++"
    if "--eigen" in args:
        eigen = args[args.index("--eigen") + 1]
    else:
        import importlib.util
        eigen = os.path.join(os.path.dirname(importlib.util.find_spec("tensorflow").origin), "include")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(20261224)
    with tempfile.TemporaryDirectory() as tmp:
        lib = build(repo, cxx, eigen, tmp)

        for name, shape in [("tril_inv_3x64", (3, 64, 64)), ("tril_inv_2x2x7", (2, 2, 7, 7))]:
            c = shape[-1]
            x = np.tril(rng.uniform(-0.3, 0.3, shape), -1).astype(np.float32)
            y = np.zeros_like(x)
            lib.tril_inv(ptr(x), ptr(y), ctypes.c_int(x.size), ctypes.c_int(c))
            np.savez(os.path.join(out, name + ".npz"), x=x, y=y)
            print(name)

        def case(name, b, h, hk, n, dk, dv, valid_len=None, chunked=False, padding=False):
            q = (rng.standard_normal((b, hk, n, dk)) * 0.3).astype(np.float32)
            k = (rng.standard_normal((b, hk, n, dk)) * 0.3).astype(np.float32)
            v = (rng.standard_normal((b, h, n, dv)) * 0.5).astype(np.float32)
            beta = rng.uniform(0.1, 0.9, (b, h, n)).astype(np.float32)
            g = -rng.uniform(0.0, 0.2, (b, h, n)).astype(np.float32)
            if padding:
                # Right-padding sentinels and clamping (beta <= 0, g > 0).
                beta.reshape(-1)[::7] = -0.25
                g.reshape(-1)[::11] = 0.5
            rec = (rng.standard_normal((b, h, dk, dv)) * 0.1).astype(np.float32)
            o = np.zeros((b, h, n, dv), np.float32)
            s = np.zeros((b, h, dk, dv), np.float32)
            vl = None if valid_len is None else np.array(valid_len, np.int32)
            common = (ptr(q), ptr(k), ptr(v), ptr(beta), ptr(g), ptr(rec), ptr(o), ptr(s),
                      *[ctypes.c_int(x) for x in (b, h, n, dk, dv, hk)])
            if chunked:
                lib.chunked(*common)
            else:
                lib.recurrent(*common, ptr(vl))
            arrays = dict(q=q, k=k, v=v, beta=beta, g=g, rec=rec, out=o, state=s)
            if vl is not None:
                arrays["valid_len"] = vl
            np.savez(os.path.join(out, name + ".npz"), **arrays)
            print(name, float(np.abs(o).max()), float(np.abs(s).max()))

        case("recurrent_decode_1x4x64", 1, 4, 4, 1, 64, 64)
        case("recurrent_prefill_2x4x2_gqa", 2, 4, 2, 16, 32, 48, padding=True)
        case("recurrent_valid_len", 2, 2, 2, 12, 16, 16, valid_len=[7, 20])
        case("chunked_1x6x2_72", 1, 6, 2, 72, 16, 16, chunked=True, padding=True)
        case("chunked_1x2x2_130", 1, 2, 2, 130, 32, 32, chunked=True)

        # A model with both custom ops (graph inputs -> gated_delta_update, gdn_tril_inv), for the registered kernels;
        # its outputs are those of recurrent_prefill_2x4x2_gqa and tril_inv_2x2x7.
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from hand_model import HandModel
        z = np.load(os.path.join(out, "recurrent_prefill_2x4x2_gqa.npz"))
        t = np.load(os.path.join(out, "tril_inv_2x2x7.npz"))
        m = HandModel()
        ins = [m.input(key, z[key].shape, np.float32) for key in ("q", "k", "v", "beta", "g", "rec")]
        o, st = m.tensor("out", z["out"].shape, np.float32), m.tensor("state", z["state"].shape, np.float32)
        m.custom_op("gated_delta_update", ins, [o, st], {"mode": 0})
        x = m.input("x", t["x"].shape, np.float32)
        y = m.tensor("y", t["y"].shape, np.float32)
        m.custom_op("gdn_tril_inv", [x], [y])
        m.output(o, st, y)
        with open(os.path.join(out, "gated_delta_net.tflite"), "wb") as f:
            f.write(m.build())
        print("gated_delta_net.tflite")


if __name__ == "__main__":
    main()
