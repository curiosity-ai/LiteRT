#!/usr/bin/env python3
"""Quantized RESIZE_BILINEAR / RESIZE_NEAREST_NEIGHBOR goldens (int8, uint8, int16).

Usage: make_xnn_q8_resize_golden.py <golden_dir> [name_filter]   (venv with ai-edge-litert, numpy)

Writes xnn_q8_resize_<cfg>.tflite / .npz with input_0, output_0 (the builtin kernels, BUILTIN_WITHOUT_DEFAULT_DELEGATES:
optimized_ops::ResizeBilinear for uint8 -- the 8x8 half-pixel kernel or the float "small channel" loop --,
reference_ops::ResizeBilinearInteger for int8 / int16, optimized_ops::ResizeNearestNeighbor for 8-bit types) and
output_xnnpack_0 (OpResolverType.AUTO: XNNPACK's s8 / u8 ibilinear kernels for int8 / uint8 bilinear with a constant
size and matching input / output quantization; the builtin kernels otherwise). XNNPACK's integer kernels give the same
results on every x86 ISA.
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from ai_edge_litert import interpreter as litert
from ai_edge_litert import schema_py_generated as fb
from hand_model import HandModel

rng = np.random.default_rng(20261228)


def resize_case(op, shape, size, dt, align=False, half=False, qin=(0.05, 3), qout=None, dynamic_size=False):
    def build():
        m = HandModel()
        x = m.input("x", list(shape), dt, quant=qin)
        if dynamic_size:
            s = m.input("size", [2], np.int32)
        else:
            s = m.const("size", np.array(size, np.int32))
        o = m.tensor("o", [shape[0], size[0], size[1], shape[3]], dt, quant=qout or qin)
        if op == "RESIZE_BILINEAR":
            opt = fb.ResizeBilinearOptionsT()
            kind = "ResizeBilinearOptions"
        else:
            opt = fb.ResizeNearestNeighborOptionsT()
            kind = "ResizeNearestNeighborOptions"
        opt.alignCorners = align
        opt.halfPixelCenters = half
        m.op(op, [x, s], [o], kind, opt)
        m.output(o)
        return m.build(), shape, dt, (np.array(size, np.int32) if dynamic_size else None)
    return build


B, N = "RESIZE_BILINEAR", "RESIZE_NEAREST_NEIGHBOR"
I8, U8, I16 = np.int8, np.uint8, np.int16
CASES = {
    # uint8 bilinear: legacy (no flags), align_corners, half_pixel_centers; up and down; channel counts that exercise
    # XNNPACK's 16 / 8 / tail channel loops.
    "bilinear_up_u8": resize_case(B, (1, 5, 4, 3), (9, 7), U8, qin=(0.02, 128)),
    "bilinear_align_u8": resize_case(B, (2, 5, 6, 19), (11, 8), U8, align=True, qin=(0.02, 100)),
    "bilinear_half_u8": resize_case(B, (1, 7, 6, 24), (12, 15), U8, half=True, qin=(0.03, 7)),
    "bilinear_down_u8": resize_case(B, (1, 13, 17, 8), (5, 6), U8, half=True, qin=(0.03, 7)),
    "bilinear_down_legacy_u8": resize_case(B, (1, 12, 9, 5), (7, 4), U8, qin=(0.03, 7)),
    "bilinear_2x_u8": resize_case(B, (1, 6, 7, 16), (12, 14), U8, qin=(0.01, 0)),
    # optimized_ops::ResizeBilinear888Uint8 (half pixel, depth % 8 == 0, exact 8x).
    "bilinear_8x_half_u8": resize_case(B, (2, 3, 4, 16), (24, 32), U8, half=True, qin=(0.02, 128)),
    "bilinear_8x_legacy_u8": resize_case(B, (1, 2, 3, 8), (16, 24), U8, qin=(0.02, 128)),
    # int8 bilinear.
    "bilinear_up_i8": resize_case(B, (1, 5, 4, 3), (9, 7), I8, qin=(0.05, -3)),
    "bilinear_align_i8": resize_case(B, (2, 6, 5, 17), (13, 9), I8, align=True, qin=(0.05, 4)),
    "bilinear_half_i8": resize_case(B, (1, 7, 6, 32), (15, 13), I8, half=True, qin=(0.05, -128)),
    "bilinear_down_i8": resize_case(B, (1, 13, 17, 9), (6, 5), I8, half=True, qin=(0.05, 0)),
    "bilinear_down_align_i8": resize_case(B, (1, 9, 11, 4), (4, 1), I8, align=True, qin=(0.05, 0)),
    "bilinear_8x_half_i8": resize_case(B, (1, 2, 3, 8), (16, 24), I8, half=True, qin=(0.05, 0)),
    "bilinear_1x1_i8": resize_case(B, (1, 1, 1, 7), (5, 3), I8, half=True, qin=(0.05, 0)),
    # XNNPACK rejects these (input / output quantization differ; a non-constant size): the builtin kernels run.
    "bilinear_requant_i8": resize_case(B, (1, 4, 5, 8), (8, 9), I8, qin=(0.05, -3), qout=(0.04, 2)),
    "bilinear_dyn_size_u8": resize_case(B, (1, 4, 5, 8), (7, 9), U8, half=True, qin=(0.02, 128), dynamic_size=True),
    # int16 bilinear (reference_ops::ResizeBilinearInteger in both runtimes).
    "bilinear_up_i16": resize_case(B, (1, 5, 4, 3), (9, 7), I16, qin=(0.001, 0)),
    "bilinear_align_i16": resize_case(B, (1, 6, 5, 6), (13, 9), I16, align=True, qin=(0.001, 0)),
    "bilinear_half_i16": resize_case(B, (2, 7, 6, 5), (15, 4), I16, half=True, qin=(0.001, 0)),
    # Nearest neighbor: the optimized 8-bit kernel's 16.16 fixed-point indices (no flags), the reference otherwise.
    "nearest_up_u8": resize_case(N, (1, 5, 7, 3), (13, 17), U8, qin=(0.02, 128)),
    "nearest_down_i8": resize_case(N, (2, 17, 13, 5), (7, 6), I8, qin=(0.05, -3)),
    "nearest_align_i8": resize_case(N, (1, 5, 7, 4), (9, 13), I8, align=True, qin=(0.05, -3)),
    "nearest_half_u8": resize_case(N, (1, 6, 5, 4), (11, 9), U8, half=True, qin=(0.02, 128)),
    "nearest_half_i16": resize_case(N, (1, 6, 5, 4), (11, 9), I16, half=True, qin=(0.001, 0)),
    "nearest_odd_i16": resize_case(N, (1, 7, 3, 2), (10, 11), I16, qin=(0.001, 0)),
}


def run(model, inputs, resolver):
    it = litert.Interpreter(model_content=model, experimental_op_resolver_type=resolver)
    it.allocate_tensors()
    for d, x in zip(it.get_input_details(), inputs):
        it.set_tensor(d["index"], x)
    it.invoke()
    delegated = any(o["op_name"] == "DELEGATE" for o in it._get_ops_details())
    return it.get_tensor(it.get_output_details()[0]["index"]), delegated


def main():
    out = sys.argv[1]
    filt = sys.argv[2] if len(sys.argv) > 2 else ""
    for name, build in CASES.items():
        model, shape, dt, size = build()
        info = np.iinfo(dt)
        x = rng.integers(info.min, info.max + 1, shape).astype(dt)
        if name.startswith("bilinear_8x") or name == "bilinear_down_align_i8":
            x[0, 0, 0, :4] = [info.min, info.max, info.min, info.max]  # extremes for the 16-bit accumulators
        if filt not in name:
            continue
        inputs = [x] if size is None else [x, size]
        builtin, _ = run(model, inputs, litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        arrays = {f"input_{i}": v for i, v in enumerate(inputs)}
        try:
            xnn, delegated = run(model, inputs, litert.OpResolverType.AUTO)
        except RuntimeError as e:
            # Upstream's default path fails to prepare (XNNPACK's define step rejects mismatched quantization after the
            # delegate claimed the node); record the builtin kernels only, under a name outside the xnn_q8_ family.
            base = os.path.join(out, f"resize_q_{name}")
            with open(base + ".tflite", "wb") as fh:
                fh.write(model)
            np.savez(base + ".npz", **arrays, output_0=builtin)
            print(f"resize_q_{name}: XNNPACK failed ({str(e).splitlines()[0]}); builtin only")
            continue
        base = os.path.join(out, f"xnn_q8_resize_{name}")
        with open(base + ".tflite", "wb") as fh:
            fh.write(model)
        np.savez(base + ".npz", **arrays, output_0=builtin, output_xnnpack_0=xnn)
        diff = int(np.max(np.abs(builtin.astype(np.int32) - xnn.astype(np.int32))))
        print(f"xnn_q8_resize_{name}: delegated={delegated} max |builtin - xnnpack| = {diff}")


if __name__ == "__main__":
    main()
