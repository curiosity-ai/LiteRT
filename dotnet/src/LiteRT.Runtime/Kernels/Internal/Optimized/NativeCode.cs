// Executable memory for the embedded native micro-kernels (AmxInt8, VnniInt8) and the FPU-control thunks (XnnFpu).
// Port note: no upstream counterpart; .NET exposes neither AMX nor AVX512-VNNI (without AVX-VNNI) intrinsics, nor
// MXCSR / FPCR access, so these ship as machine code (tools/amx, tools/vnni, XnnFpu) mapped executable at run time.
// Linux x64, and Linux arm64 for code that asks for it.
using System.Runtime.InteropServices;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

internal static unsafe partial class NativeCode
{
    [LibraryImport("libc.so.6", EntryPoint = "mmap")]
    private static partial nint Mmap(nint addr, nuint length, int prot, int flags, int fd, nint offset);

    [LibraryImport("libc.so.6", EntryPoint = "mprotect")]
    private static partial int Mprotect(nint addr, nuint length, int prot);

    [LibraryImport("libgcc_s.so.1", EntryPoint = "__clear_cache")]
    private static partial void ClearCache(nint begin, nint end);

    /// <summary>Copies <paramref name="code"/> (machine code for <paramref name="arch"/>) to fresh read + execute pages
    /// (never freed), or returns null where that is not possible (not Linux on that architecture, no libc, mapping
    /// refused; arm64: no libgcc_s for the instruction-cache maintenance).</summary>
    public static byte* MapExecutable(ReadOnlySpan<byte> code, Architecture arch = Architecture.X64)
    {
        if (!OperatingSystem.IsLinux() || RuntimeInformation.ProcessArchitecture != arch || arch is not (Architecture.X64 or Architecture.Arm64))
            return null;
        try
        {
            const int ProtRead = 1, ProtWrite = 2, ProtExec = 4, MapPrivate = 2, MapAnonymous = 0x20;
            nuint size = (nuint)((code.Length + 4095) & ~4095);
            nint mem = Mmap(0, size, ProtRead | ProtWrite, MapPrivate | MapAnonymous, -1, 0);
            if (mem == -1 || mem == 0) return null;
            code.CopyTo(new Span<byte>((void*)mem, (int)size));
            if (Mprotect(mem, size, ProtRead | ProtExec) != 0) return null;
            // AArch64: the instruction cache is not coherent with data writes (DC CVAU / IC IVAU, as libgcc does it).
            if (arch == Architecture.Arm64) ClearCache(mem, mem + (nint)size);
            return (byte*)mem;
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return null;
        }
    }
}
