// Executable memory for the embedded native micro-kernels (AmxInt8, VnniInt8).
// Port note: no upstream counterpart; .NET exposes neither AMX nor AVX512-VNNI (without AVX-VNNI) intrinsics, so these
// kernels ship as machine code (tools/amx, tools/vnni) mapped executable at run time. Linux x64 only.
using System.Runtime.InteropServices;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

internal static unsafe partial class NativeCode
{
    [LibraryImport("libc.so.6", EntryPoint = "mmap")]
    private static partial nint Mmap(nint addr, nuint length, int prot, int flags, int fd, nint offset);

    [LibraryImport("libc.so.6", EntryPoint = "mprotect")]
    private static partial int Mprotect(nint addr, nuint length, int prot);

    /// <summary>Copies <paramref name="code"/> to fresh read + execute pages (never freed), or returns null where that is
    /// not possible (not Linux x64, no libc, mapping refused).</summary>
    public static byte* MapExecutable(ReadOnlySpan<byte> code)
    {
        if (!OperatingSystem.IsLinux() || RuntimeInformation.ProcessArchitecture != Architecture.X64) return null;
        try
        {
            const int ProtRead = 1, ProtWrite = 2, ProtExec = 4, MapPrivate = 2, MapAnonymous = 0x20;
            nuint size = (nuint)((code.Length + 4095) & ~4095);
            nint mem = Mmap(0, size, ProtRead | ProtWrite, MapPrivate | MapAnonymous, -1, 0);
            if (mem == -1 || mem == 0) return null;
            code.CopyTo(new Span<byte>((void*)mem, (int)size));
            if (Mprotect(mem, size, ProtRead | ProtExec) != 0) return null;
            return (byte*)mem;
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return null;
        }
    }
}
