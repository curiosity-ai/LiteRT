#!/usr/bin/env python3
"""Assembles amx_gemm.s (GNU as) and prints the machine code as a C# byte array for AmxInt8.cs."""
import os, subprocess, tempfile
here = os.path.dirname(os.path.abspath(__file__))
with tempfile.TemporaryDirectory() as d:
    o, b = os.path.join(d, "k.o"), os.path.join(d, "k.bin")
    subprocess.check_call(["as", os.path.join(here, "amx_gemm.s"), "-o", o])
    subprocess.check_call(["objcopy", "-O", "binary", "-j", ".text", o, b])
    code = open(b, "rb").read()
rows = [", ".join(f"0x{x:02X}" for x in code[i:i + 16]) for i in range(0, len(code), 16)]
print("    private static ReadOnlySpan<byte> Code => [\n        " + ",\n        ".join(rows) + ",\n    ];")
