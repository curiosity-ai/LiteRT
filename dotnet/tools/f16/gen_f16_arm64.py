#!/usr/bin/env python3
"""Builds the AArch64 XNNPACK f16 micro-kernel blob for FORCE_FP16 on Arm64 (XnnF16Native.Arm64.g.cs).

Usage: python3 dotnet/tools/f16/gen_f16_arm64.py <xnnpack_src>

<xnnpack_src> is the pinned XNNPACK checkout of the ai-edge-litert wheel (as for gen_f16.py). Every kernel in KERNELS is
compiled from XNNPACK's own source (C with clang --target=aarch64-linux-gnu, the aarch64 assembly .S files as they are)
with the flags of XNNPACK's CMakeLists.txt for its ISA (-march=armv8.2-a+fp16 for neonfp16arith and the aarch64
assembly; -ffp-contract=off -O2 for C), linked with f16_glue_arm64.c into one position-independent flat binary (no
relocations, no libc: freestanding, with the tiny assert.h / math.h stand-ins of tools/f16/arm64_include) and written
as a C# byte array with the entry offsets. These are the kernels XNNPACK's configs (src/configs/*-config.c) pick on an
AArch64 CPU with FEAT_FP16 (neonfp16arith) whose microarchitecture takes the default case (Cortex-A76 class, Neoverse
N1 / N2 / V1 / V2: the 6x16 cortex_a75 / 1x16 ld64 assembly GEMMs). The kernels are XNNPACK's (BSD licence).
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "src", "LiteRT.Runtime", "Kernels", "Internal", "Optimized", "XnnF16Native.Arm64.g.cs")

KERNELS = [
    # GEMM / IGEMM (f16_gemm_config, default uarch case: mr 6, nr 16).
    "xnn_f16_gemm_minmax_ukernel_1x16__asm_aarch64_neonfp16arith_ld64",
    "xnn_f16_gemm_minmax_ukernel_6x16__asm_aarch64_neonfp16arith_cortex_a75",
    "xnn_f16_igemm_minmax_ukernel_1x16__asm_aarch64_neonfp16arith_ld64",
    "xnn_f16_igemm_minmax_ukernel_6x16__asm_aarch64_neonfp16arith_cortex_a75",
    # Depthwise convolution (f16_dwconv_config: unipass 3 / 4 / 9 / 25 taps).
    "xnn_f16_dwconv_minmax_ukernel_3p16c__neonfp16arith",
    "xnn_f16_dwconv_minmax_ukernel_4p16c__neonfp16arith",
    "xnn_f16_dwconv_minmax_ukernel_9p16c__neonfp16arith",
    "xnn_f16_dwconv_minmax_ukernel_25p8c__neonfp16arith_acc2",
    "xnn_f16_vmulcaddc_minmax_ukernel_c8__neonfp16arith_2x",
    # Binary elementwise.
    *[f"xnn_f16_{op}_ukernel__neonfp16arith_u16" for op in
      ["vadd", "vaddc", "vsub", "vsubc", "vrsubc", "vmul", "vmulc", "vmax", "vmaxc", "vmin", "vminc", "vprelu", "vpreluc",
       "vrpreluc", "vsqrdiff", "vsqrdiffc"]],
    "xnn_f16_vdiv_ukernel__aarch64_neonfp16arith_u8", "xnn_f16_vdivc_ukernel__aarch64_neonfp16arith_u8",
    "xnn_f16_vrdivc_ukernel__aarch64_neonfp16arith_u8",
    # Unary elementwise (the native-arithmetic choices).
    "xnn_f16_vabs_ukernel__neonfp16arith_u16",
    "xnn_f16_vapproxgelu_ukernel__neonfp16arith_rational_6_4_div_u16",
    "xnn_f16_vclamp_ukernel__neonfp16arith_u16",
    "xnn_f16_vcos_ukernel__neonfp16arith_poly_3_u16",
    "xnn_f16_velu_ukernel__neonfp16arith_rr1_p3_u16",
    "xnn_f16_vexp_ukernel__neonfp16arith_poly_3_u32",
    "xnn_f16_vgelu_ukernel__neonfp16arith_rational_6_4_div_u16",
    "xnn_f16_vhswish_ukernel__neonfp16arith_u16",
    "xnn_f16_vlog_ukernel__neonfp16arith_rational_1_3_div_u16",
    "xnn_f16_vlrelu_ukernel__neonfp16arith_u16",
    "xnn_f16_vneg_ukernel__neonfp16arith_u16",
    "xnn_f16_vrndd_ukernel__neonfp16arith_u16", "xnn_f16_vrndne_ukernel__neonfp16arith_u16",
    "xnn_f16_vrndu_ukernel__neonfp16arith_u16",
    "xnn_f16_vrsqrt_ukernel__neonfp16arith_rsqrt_u16",
    "xnn_f16_vsigmoid_ukernel__neonfp16arith_rr2_p2_nr1fma_u32",
    "xnn_f16_vsin_ukernel__neonfp16arith_poly_3_u16",
    "xnn_f16_vsqr_ukernel__neonfp16arith_u16",
    "xnn_f16_vsqrt_ukernel__aarch64_neonfp16arith_sqrt_u8",
    "xnn_f16_vtanh_ukernel__neonfp16arith_rational_5_4_div_u32",
    # SOFTMAX, SUM / MEAN, AVERAGE_POOL_2D, RESIZE_BILINEAR.
    "xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u32",
    "xnn_f16_f32acc_rsum_ukernel__neonfp16arith_u32_acc4",
    "xnn_f16_f32acc_rdsum_ukernel_7p7x__neonfp16arith_u16",
    "xnn_f16_avgpool_minmax_ukernel_9p__neonfp16arith_u8",
    "xnn_f16_ibilinear_ukernel__neonfp16arith_u8",
    # Converts (QUANTIZE / DEQUANTIZE).
    "xnn_f16_qs8_vcvt_ukernel__neonfp16arith_u32",
    "xnn_qs8_f16_vcvt_ukernel__neonfp16arith_u32",
]
GLUE = ["litert_f16_from_f32", "litert_f16_to_f32", "litert_f16_round_f32"]

COMMON = ["--target=aarch64-linux-gnu", "-ffreestanding", "-fno-builtin", "-nostdinc", "-ffp-contract=off", "-O2", "-std=c99",
          "-fPIE", "-fvisibility=hidden", "-fno-asynchronous-unwind-tables", "-fno-unwind-tables", "-fno-stack-protector",
          "-fno-math-errno", "-ffunction-sections", "-fdata-sections", "-DNDEBUG", "-mno-outline-atomics",
          "-march=armv8.2-a+fp16"]


def clang_include():
    res = subprocess.check_output(["clang", "-print-resource-dir"], text=True).strip()
    return os.path.join(res, "include")


def find_source(src, sym):
    out = subprocess.run(["grep", "-rlE", "--include=*.c", "--include=*.S", f"^(void {sym}\\(|BEGIN_FUNCTION {sym}$)", os.path.join(src, "src")],
                         capture_output=True, text=True).stdout
    files = sorted(out.split())
    if not files:
        sys.exit(f"{sym}: no definition under {src}/src")
    return files[0]


def main():
    src = os.path.abspath(sys.argv[1])
    stubs = os.path.join(HERE, "arm64_include")
    inc = ["-isystem", clang_include(), "-isystem", stubs, "-I" + src, "-I" + os.path.join(src, "include"), "-I" + os.path.join(src, "src")]
    files = {}
    for sym in KERNELS:
        files.setdefault(find_source(src, sym), []).append(sym)
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "pthreadpool.h"), "w") as f:
            f.write("typedef struct pthreadpool* pthreadpool_t;\n")
        inc.append("-I" + d)
        objs = []
        for i, (path, syms) in enumerate(sorted(files.items())):
            o = os.path.join(d, f"k{i}.o")
            subprocess.check_call(["clang", *COMMON, *inc, "-c", path, "-o", o])
            objs.append(o)
        g = os.path.join(d, "glue.o")
        subprocess.check_call(["clang", *COMMON, *inc, "-c", os.path.join(HERE, "f16_glue_arm64.c"), "-o", g])
        objs.append(g)
        roots = KERNELS + GLUE
        ld = os.path.join(d, "blob.ld")
        with open(ld, "w") as f:
            # The assembly kernels sit in .text (one section per file): keep all text.
            f.write("ENTRY(litert_f16_from_f32)\nSECTIONS {\n  . = 0;\n"
                    "  .text : { " + " ".join(f"KEEP(*(.text.{s}))" for s in roots) + " KEEP(*(.text)) *(.text*) }\n"
                    "  .rodata : { *(.rodata*) }\n  .data : { *(.data*) }\n  .bss : { *(.bss*) *(COMMON) }\n"
                    "  /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) }\n}\n")
        elf = os.path.join(d, "blob.elf")
        subprocess.check_call(["ld.lld", "-static", "-nostdlib", "--gc-sections", "-T", ld, *objs, "-o", elf])
        heads = subprocess.check_output(["llvm-objdump", "-h", elf], text=True)
        for sec in (".data", ".bss", ".got"):
            m = re.search(r"\s" + re.escape(sec) + r"\s+([0-9a-f]+)", heads)
            if m and int(m.group(1), 16) != 0:
                sys.exit(f"the blob has a writable {sec} section ({int(m.group(1), 16)} bytes)")
        binf = os.path.join(d, "blob.bin")
        subprocess.check_call(["llvm-objcopy", "-O", "binary", "-j", ".text", "-j", ".rodata", elf, binf])
        code = open(binf, "rb").read()
        offs = {}
        for line in subprocess.check_output(["llvm-nm", elf], text=True).splitlines():
            p = line.split()
            if len(p) == 3 and p[2] in roots:
                offs[p[2]] = int(p[0], 16)
    missing = [s for s in roots if s not in offs]
    if missing:
        sys.exit(f"missing entries: {missing}")
    lines = [
        "// GENERATED by dotnet/tools/f16/gen_f16_arm64.py from XNNPACK's f16 micro-kernel sources (the pinned XNNPACK of",
        "// the ai-edge-litert wheel; BSD licence) and tools/f16/f16_glue_arm64.c. Do not edit; rerun the generator.",
        "namespace LiteRT.Runtime.Kernels.Internal.Optimized;",
        "",
        "internal static partial class XnnF16Native",
        "{",
        "    /// <summary>Entry offsets in <see cref=\"CodeArm64\"/>.</summary>",
        "    internal static class Arm64Offsets",
        "    {",
    ]
    for s in roots:
        lines.append(f"        public const int {s} = 0x{offs[s]:X};")
    lines += ["    }", "", f"    /// <summary>{len(code)} bytes of AArch64 machine code (AAPCS64).</summary>",
              "    private static System.ReadOnlySpan<byte> CodeArm64 =>", "    ["]
    for i in range(0, len(code), 24):
        lines.append("        " + ", ".join(f"0x{x:02X}" for x in code[i:i + 24]) + ",")
    lines += ["    ];", "}", ""]
    with open(OUT, "w") as f:
        f.write("\n".join(lines))
    print(f"wrote {OUT}: {len(code)} bytes, {len(offs)} entries")


if __name__ == "__main__":
    main()
