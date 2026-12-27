// No upstream counterpart: XNNPACK selects its avx512f / avx512skx micro-kernels from CPUID
// (src/xnnpack/hardware-config.h, use_x86_avx512f / use_x86_avx512skx); this is the .NET-side switch.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

/// <summary>Whether the 512-bit (AVX-512) kernels run on this machine.</summary>
internal static class Simd512
{
    /// <summary>
    /// True on CPUs with AVX-512 F / BW / CD / DQ / VL (the set .NET requires before it exposes any AVX-512 class), and
    /// wherever .NET reports <see cref="Vector512.IsHardwareAccelerated"/>.
    /// Port note: <see cref="Vector512.IsHardwareAccelerated"/> only reports the runtime's preferred vector width. On
    /// Skylake-X / Cascade Lake .NET prefers 256-bit vectors (AVX-512 frequency licences) and reports false there,
    /// although <see cref="Vector512{T}"/> operations still compile to zmm instructions (checked in the JIT
    /// disassembly), and nothing but the <c>DOTNET_PreferredVectorBitWidth</c> environment variable changes the
    /// preference (no runtimeconfig / AppContext knob). XNNPACK picks its avx512f / avx512skx kernels from CPUID alone,
    /// so the port keys its 512-bit kernels, and every variant choice that must match XNNPACK, on the CPU features.
    /// The JIT folds this to a constant.
    /// </summary>
    public static bool IsSupported
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => Vector512.IsHardwareAccelerated
            || (Avx512F.IsSupported && Avx512BW.IsSupported && Avx512DQ.IsSupported && Avx512F.VL.IsSupported);
    }
}
