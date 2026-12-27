#!/usr/bin/env python3
"""Builds the XNNPACK f16 micro-kernel blob for FORCE_FP16 (XnnF16Native.g.cs).

Usage: python3 dotnet/tools/f16/gen_f16.py <xnnpack_src> [<xnnpack_cmake_build>]

<xnnpack_src> is the XNNPACK checkout the ai-edge-litert wheel was built from (the pinned commit the other XNNPACK
goldens use); <xnnpack_cmake_build>, if given, is a CMake build of it whose build.ninja supplies each source file's
compiler flags (otherwise the ISA table below does). Every kernel in KERNELS is compiled from XNNPACK's own source
with gcc and those flags (-ffp-contract=off -O2 plus the ISA switches), linked with f16_glue.c into one
position-independent flat binary (no relocations, no libc), and written as a C# byte array with the entry offsets to
src/LiteRT.Runtime/Kernels/Internal/Optimized/XnnF16Native.g.cs. The kernels are XNNPACK's (BSD licence, see its
LICENSE file); the port maps them executable at run time (NativeCode.MapExecutable) because .NET has neither
AVX512-FP16 nor F16C intrinsics.
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "src", "LiteRT.Runtime", "Kernels", "Internal", "Optimized", "XnnF16Native.g.cs")

# The f16 micro-kernels XNNPACK's configs pick on x86 (src/configs/*-config.c): Sapphire Rapids (AVX512-FP16) and
# AVX2 + FMA3 + F16C CPUs, plus the scalar ones its AVX / SSE configs keep.
KERNELS = [
    # GEMM / IGEMM (f16_gemm_config): AMX-FP16 16x64c2 / 1x64c2 (kr = 2, f32 tiles), AVX512-FP16 8x32 / 1x32 (f16
    # accumulators), avx512skx 5x64 / 1x64 and avx2 4x16 / 1x16 (f32 accumulators).
    *[f"xnn_f16_{g}_minmax_ukernel_{t}" for g in ("gemm", "igemm") for t in
      ("1x64c2__avx512amxfp16", "16x64c2__avx512amxfp16", "1x32__avx512fp16_broadcast", "8x32__avx512fp16_broadcast")],
    *[f"xnn_f16_f32acc_{g}_minmax_ukernel_{t}" for g in ("gemm", "igemm") for t in
      ("1x64__avx512skx_broadcast", "5x64__avx512skx_broadcast", "1x16__avx2_broadcast", "4x16__avx2_broadcast")],
    # Depthwise convolution (f16_dwconv_config, unipass 3 / 4 / 9 / 25 taps).
    "xnn_f16_dwconv_minmax_ukernel_3p32c__avx512fp16",
    "xnn_f16_dwconv_minmax_ukernel_4p32c__avx512fp16",
    "xnn_f16_dwconv_minmax_ukernel_9p32c__avx512fp16",
    "xnn_f16_dwconv_minmax_ukernel_25p32c__avx512fp16_acc2",
    "xnn_f16_dwconv_minmax_ukernel_3p16c__fma3",
    "xnn_f16_dwconv_minmax_ukernel_4p16c__fma3",
    "xnn_f16_dwconv_minmax_ukernel_9p16c__fma3",
    "xnn_f16_dwconv_minmax_ukernel_25p8c__fma3_acc2",
    # 1x1 depthwise (f16_vmulcaddc_config).
    "xnn_f16_vmulcaddc_minmax_ukernel_c8__fma3_2x",
    # Binary elementwise (f16_v*_config: op_ukernel, opc_ukernel, ropc_ukernel).
    *[f"xnn_f16_{op}_ukernel__avx512fp16_u64" for op in
      ["vadd", "vaddc", "vsub", "vsubc", "vrsubc", "vmul", "vmulc", "vdiv", "vdivc", "vrdivc", "vmax", "vmaxc", "vmin",
       "vminc", "vprelu", "vpreluc", "vrpreluc", "vsqrdiff", "vsqrdiffc"]],
    *[f"xnn_f16_{op}_ukernel__f16c_u16" for op in
      ["vadd", "vaddc", "vsub", "vsubc", "vrsubc", "vmul", "vmulc", "vmax", "vmaxc", "vmin", "vminc", "vprelu",
       "vpreluc", "vrpreluc", "vsqrdiff", "vsqrdiffc"]],
    "xnn_f16_vdiv_ukernel__f16c_u8", "xnn_f16_vdivc_ukernel__f16c_u8", "xnn_f16_vrdivc_ukernel__f16c_u8",
    # Unary elementwise (f16_*_config): AVX512-FP16, AVX-512 without FP16 (avx512f / avx512skx), AVX2, scalar (no F16C).
    "xnn_f16_vabs_ukernel__avx512skx_u64", "xnn_f16_vabs_ukernel__avx2_u32",
    "xnn_f16_vapproxgelu_ukernel__avx512fp16_rational_6_4_div_u32",
    "xnn_f16_f32acc_vapproxgelu_ukernel__avx512f_rational_6_4_div_u32",
    "xnn_f16_f32acc_vapproxgelu_ukernel__f16c_rational_6_4_div_u16",
    "xnn_f16_vclamp_ukernel__f16c_u16",
    "xnn_f16_vcos_ukernel__avx512fp16_poly_3_u64", "xnn_f16_f32acc_vcos_ukernel__avx512f_poly_3_u32",
    "xnn_f16_f32acc_vcos_ukernel__f16c_poly_3_u16", "xnn_f16_f32acc_vcos_ukernel__scalar_poly_3_u4",
    "xnn_f16_velu_ukernel__avx2_rr1_p3_u16",
    "xnn_f16_vexp_ukernel__avx512fp16_poly_3_u128", "xnn_f16_f32acc_vexp_ukernel__avx512f_poly_3_u64",
    "xnn_f16_f32acc_vexp_ukernel__f16c_poly_3_u32",
    "xnn_f16_vgelu_ukernel__scalar_rational_6_4_div_u4",
    "xnn_f16_vhswish_ukernel__f16c_u16",
    "xnn_f16_vlog_ukernel__avx512fp16_rational_1_3_div_u32", "xnn_f16_f32acc_vlog_ukernel__avx512f_rational_1_3_div_u32",
    "xnn_f16_f32acc_vlog_ukernel__f16c_rational_1_3_div_u16",
    "xnn_f16_vlrelu_ukernel__f16c_u16",
    "xnn_f16_vneg_ukernel__sse2_u16",
    "xnn_f16_vrndd_ukernel__f16c_u16", "xnn_f16_vrndne_ukernel__f16c_u16", "xnn_f16_vrndu_ukernel__f16c_u16",
    "xnn_f16_vrsqrt_ukernel__f16c_rsqrt_u32",
    "xnn_f16_vsigmoid_ukernel__avx2_rr1_p2_rcp_u32",
    "xnn_f16_vsin_ukernel__avx512fp16_poly_3_u64", "xnn_f16_f32acc_vsin_ukernel__avx512f_poly_3_u32",
    "xnn_f16_f32acc_vsin_ukernel__f16c_poly_3_u16", "xnn_f16_f32acc_vsin_ukernel__scalar_poly_3_u4",
    "xnn_f16_vsqr_ukernel__f16c_u16",
    "xnn_f16_vsqrt_ukernel__f16c_rsqrt_u32",
    "xnn_f16_vtanh_ukernel__avx512fp16_rational_5_4_div_u128",
    "xnn_f16_f32acc_vtanh_ukernel__avx512f_rational_5_4_div_u64",
    "xnn_f16_f32acc_vtanh_ukernel__f16c_rational_5_4_div_u32",
    # SOFTMAX (f16_raddstoreexpminusmax_config; rmax and vmulc are exact / above).
    "xnn_f16_raddstoreexpminusmax_ukernel__avx512fp16_rr2_p2_u32",
    "xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx512f_rr1_p2_u16",
    "xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u32",
    # AVERAGE_POOL_2D (f16_avgpool_config: 9 taps per pass, f32 sums stored as f16 between passes).
    "xnn_f16_avgpool_minmax_ukernel_9p__f16c_u8",
    # SUM / MEAN (f16_f32acc_rsum_config: rsum for the innermost axis, rdsum 7p7x otherwise).
    "xnn_f16_f32acc_rsum_ukernel__avx512skx_u32_acc2", "xnn_f16_f32acc_rsum_ukernel__f16c_u32_acc4",
    "xnn_f16_f32acc_rdsum_ukernel_7p7x__avx512skx_u64", "xnn_f16_f32acc_rdsum_ukernel_7p7x__f16c_u32",
]
GLUE = ["litert_f16_from_f32", "litert_f16_to_f32", "litert_f16_round_f32"]

COMMON = ["-ffp-contract=off", "-O2", "-std=c99", "-fPIE", "-fvisibility=hidden", "-fno-asynchronous-unwind-tables",
          "-fno-stack-protector", "-fcf-protection=none", "-fno-math-errno", "-ffunction-sections", "-fdata-sections",
          "-mpreferred-stack-boundary=6", "-fomit-frame-pointer", "-mstackrealign", "-mincoming-stack-boundary=4",
          "-DNDEBUG", "-Wno-psabi"]
# ISA switches by kernel suffix (the ones XNNPACK's CMakeLists.txt uses), when no build.ninja is given.
ISA = [("avx512amxfp16", "-mf16c -mfma -mavx512f -mavx512cd -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mgfni -mavx512fp16 -mamx-tile -mamx-fp16"),
       ("avx512fp16", "-mf16c -mfma -mavx512f -mavx512cd -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mgfni -mavx512fp16"),
       ("avx512skx", "-mf16c -mfma -mavx512f -mavx512cd -mavx512bw -mavx512dq -mavx512vl"),
       ("avx2", "-mf16c -mfma -mavx2"), ("fma3", "-mf16c -mfma -mno-avx2"), ("f16c", "-mf16c -mno-avx2 -mno-fma"),
       ("sse2", "-mno-sse3"), ("scalar", "")]


def find_source(src, sym):
    out = subprocess.run(["grep", "-rl", "--include=*.c", f"^void {sym}(", os.path.join(src, "src")], capture_output=True, text=True).stdout
    files = sorted(out.split())
    if not files:
        sys.exit(f"{sym}: no definition under {src}/src")
    return files[0]


def ninja_flags(build, rel):
    if not build:
        return None
    text = open(os.path.join(build, "build.ninja")).read()
    m = re.search(r"build [^\n]*/" + re.escape(rel) + r"\.o:[^\n]*\n(?:  [^\n]*\n)*?  FLAGS = ([^\n]*)", text)
    if not m:
        return None
    keep = [f for f in m.group(1).split() if f.startswith("-m") and "stack-boundary" not in f and f != "-mstackrealign"]
    return keep


def main():
    src = os.path.abspath(sys.argv[1])
    build = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else None
    inc = ["-I" + src, "-I" + os.path.join(src, "include"), "-I" + os.path.join(src, "src")]
    files = {}
    for sym in KERNELS:
        files.setdefault(find_source(src, sym), []).append(sym)
    with tempfile.TemporaryDirectory() as d:
        # xnnpack.h includes pthreadpool.h for one typedef; the kernels need nothing else from it.
        with open(os.path.join(d, "pthreadpool.h"), "w") as f:
            f.write("typedef struct pthreadpool* pthreadpool_t;\n")
        inc.append("-I" + d)
        objs = []
        for i, (path, syms) in enumerate(sorted(files.items())):
            rel = os.path.relpath(path, src)
            isa = ninja_flags(build, rel)
            if isa is None:
                isa = next(f for k, f in ISA if k in os.path.basename(path)).split()
            o = os.path.join(d, f"k{i}.o")
            subprocess.check_call(["gcc", *COMMON, *isa, *inc, "-c", path, "-o", o])
            objs.append(o)
        g = os.path.join(d, "glue.o")
        subprocess.check_call(["gcc", *COMMON, "-mavx", "-mf16c", "-mno-avx2", "-mno-fma", "-fno-builtin",
                               "-fno-tree-loop-distribute-patterns", "-c", os.path.join(HERE, "f16_glue.c"), "-o", g])
        objs.append(g)
        roots = KERNELS + GLUE
        ld = os.path.join(d, "blob.ld")
        with open(ld, "w") as f:
            f.write("ENTRY(litert_f16_from_f32)\nSECTIONS {\n  . = 0;\n"
                    "  .text : { " + " ".join(f"KEEP(*(.text.{s}))" for s in roots) + " *(.text*) }\n"
                    "  .rodata : { *(.rodata*) }\n  .data : { *(.data*) }\n  .bss : { *(.bss*) *(COMMON) }\n"
                    "  /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) }\n}\n")
        elf = os.path.join(d, "blob.elf")
        subprocess.check_call(["ld", "-static", "-nostdlib", "--gc-sections", "-T", ld, *objs, "-o", elf])
        heads = subprocess.check_output(["objdump", "-h", elf], text=True)
        for sec in (".data", ".bss"):
            m = re.search(r"\s" + re.escape(sec) + r"\s+([0-9a-f]+)", heads)
            if m and int(m.group(1), 16) != 0:
                sys.exit(f"the blob has a writable {sec} section ({int(m.group(1), 16)} bytes)")
        binf = os.path.join(d, "blob.bin")
        subprocess.check_call(["objcopy", "-O", "binary", "-j", ".text", "-j", ".rodata", elf, binf])
        code = open(binf, "rb").read()
        offs = {}
        for line in subprocess.check_output(["nm", elf], text=True).splitlines():
            p = line.split()
            if len(p) == 3 and p[2] in roots:
                offs[p[2]] = int(p[0], 16)
    missing = [s for s in KERNELS + GLUE if s not in offs]
    if missing:
        sys.exit(f"missing entries: {missing}")
    lines = [
        "// GENERATED by dotnet/tools/f16/gen_f16.py from XNNPACK's f16 micro-kernel sources (the pinned XNNPACK of the",
        "// ai-edge-litert wheel; BSD licence) and tools/f16/f16_glue.c. Do not edit; rerun the generator.",
        "namespace LiteRT.Runtime.Kernels.Internal.Optimized;",
        "",
        "internal static partial class XnnF16Native",
        "{",
        "    /// <summary>Entry offsets in <see cref=\"Code\"/>.</summary>",
        "    internal static class Offsets",
        "    {",
    ]
    for s in KERNELS + GLUE:
        lines.append(f"        public const int {s} = 0x{offs[s]:X};")
    lines += ["    }", "", f"    /// <summary>{len(code)} bytes of x86-64 machine code (System V ABI).</summary>",
              "    private static System.ReadOnlySpan<byte> Code =>", "    ["]
    for i in range(0, len(code), 24):
        lines.append("        " + ", ".join(f"0x{x:02X}" for x in code[i:i + 24]) + ",")
    lines += ["    ];", "}", ""]
    with open(OUT, "w") as f:
        f.write("\n".join(lines))
    print(f"wrote {OUT}: {len(code)} bytes, {len(offs)} entries")


if __name__ == "__main__":
    main()
