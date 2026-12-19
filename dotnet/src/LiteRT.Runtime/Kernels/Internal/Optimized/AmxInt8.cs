// AMX (Advanced Matrix Extensions) int8 micro-kernel for GemmInt8.
// Port note: upstream's default CPU path (XNNPACK) runs AMX kernels on CPUs that have them
// (qs8-qc8w-gemm-16x64c4-minmax-fp32-avx512amx, qd8-f32-qc8w-gemm-16x64c4-minmax-avx512amx). .NET has no AMX
// intrinsics, so the port embeds a small native kernel assembled from tools/amx/amx_gemm.s (regenerate the
// bytes with tools/amx/gen_amx.py), maps it executable and calls it through a function pointer. It computes
// the same u8 x s8 -> s32 accumulators as the VNNI tiles, so every epilogue and every output stays bit-exact.
// Enabled on Linux x64 with AMX-TILE + AMX-INT8 once the kernel grants the tile-data permission
// (arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)); LITERT_DISABLE_AMX=1 turns it off.
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

internal static unsafe partial class AmxInt8
{
    /// <summary>Output rows / columns of one kernel call (2 x 2 tiles of 16 x 16 int32).</summary>
    public const int BlockRows = 32, BlockCols = 32, KBlock = 64;

    private static readonly delegate* unmanaged<byte*, byte*, long, sbyte*, long, int*, long, long, void> Kernel = Init();

    public static bool IsSupported => Kernel != null;

    private static ReadOnlySpan<byte> Code => [
        0x53, 0x41, 0x54, 0x41, 0x55, 0x4C, 0x8B, 0x54, 0x24, 0x20, 0x4C, 0x8B, 0x5C, 0x24, 0x28, 0xC4,
        0xE2, 0x78, 0x49, 0x07, 0xC4, 0xE2, 0x7B, 0x49, 0xC0, 0xC4, 0xE2, 0x7B, 0x49, 0xC8, 0x48, 0x89,
        0xD0, 0x48, 0xC1, 0xE0, 0x04, 0x48, 0x01, 0xF0, 0x4E, 0x8D, 0x24, 0x01, 0x48, 0xC7, 0xC3, 0x40,
        0x00, 0x00, 0x00, 0x49, 0x83, 0xFB, 0x02, 0x75, 0x53, 0xC4, 0xE2, 0x7B, 0x49, 0xD0, 0xC4, 0xE2,
        0x7B, 0x49, 0xD8, 0xC4, 0xE2, 0x7B, 0x4B, 0x24, 0x16, 0xC4, 0xE2, 0x7B, 0x4B, 0x34, 0x19, 0xC4,
        0xE2, 0x7B, 0x4B, 0x2C, 0x10, 0xC4, 0xC2, 0x7B, 0x4B, 0x3C, 0x1C, 0xC4, 0xE2, 0x49, 0x5E, 0xC4,
        0xC4, 0xE2, 0x41, 0x5E, 0xCC, 0xC4, 0xE2, 0x49, 0x5E, 0xD5, 0xC4, 0xE2, 0x41, 0x5E, 0xDD, 0x48,
        0x83, 0xC6, 0x40, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x81, 0xC1, 0x00, 0x04, 0x00, 0x00, 0x49, 0x81,
        0xC4, 0x00, 0x04, 0x00, 0x00, 0x49, 0xFF, 0xCA, 0x75, 0xB9, 0xEB, 0x33, 0xC4, 0xE2, 0x7B, 0x4B,
        0x24, 0x16, 0xC4, 0xE2, 0x7B, 0x4B, 0x34, 0x19, 0xC4, 0xC2, 0x7B, 0x4B, 0x3C, 0x1C, 0xC4, 0xE2,
        0x49, 0x5E, 0xC4, 0xC4, 0xE2, 0x41, 0x5E, 0xCC, 0x48, 0x83, 0xC6, 0x40, 0x48, 0x81, 0xC1, 0x00,
        0x04, 0x00, 0x00, 0x49, 0x81, 0xC4, 0x00, 0x04, 0x00, 0x00, 0x49, 0xFF, 0xCA, 0x75, 0xCD, 0xC4,
        0xC2, 0x7A, 0x4B, 0x04, 0x19, 0x4D, 0x8D, 0xA9, 0x00, 0x08, 0x00, 0x00, 0xC4, 0xC2, 0x7A, 0x4B,
        0x4C, 0x1D, 0x00, 0x49, 0x83, 0xFB, 0x02, 0x75, 0x1C, 0x4D, 0x8D, 0xA9, 0x00, 0x04, 0x00, 0x00,
        0xC4, 0xC2, 0x7A, 0x4B, 0x54, 0x1D, 0x00, 0x4D, 0x8D, 0xA9, 0x00, 0x0C, 0x00, 0x00, 0xC4, 0xC2,
        0x7A, 0x4B, 0x5C, 0x1D, 0x00, 0xC4, 0xE2, 0x78, 0x49, 0xC0, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3,
    ];

    [LibraryImport("libc.so.6", EntryPoint = "syscall")]
    private static partial long Syscall(long number, long a1, long a2);

    [LibraryImport("libc.so.6", EntryPoint = "mmap")]
    private static partial nint Mmap(nint addr, nuint length, int prot, int flags, int fd, nint offset);

    [LibraryImport("libc.so.6", EntryPoint = "mprotect")]
    private static partial int Mprotect(nint addr, nuint length, int prot);

    private static delegate* unmanaged<byte*, byte*, long, sbyte*, long, int*, long, long, void> Init()
    {
        try
        {
            if (System.Environment.GetEnvironmentVariable("LITERT_DISABLE_AMX") == "1") return null;
            if (!OperatingSystem.IsLinux() || RuntimeInformation.ProcessArchitecture != Architecture.X64 || !X86Base.IsSupported) return null;
            var (_, _, _, edx) = X86Base.CpuId(7, 0);
            const int AmxTile = 1 << 24, AmxInt8Bit = 1 << 25;
            if ((edx & AmxTile) == 0 || (edx & AmxInt8Bit) == 0) return null;
            const long SysArchPrctl = 158, ArchReqXcompPerm = 0x1023, XfeatureXtiledata = 18;
            if (Syscall(SysArchPrctl, ArchReqXcompPerm, XfeatureXtiledata) != 0) return null;
            const int ProtRead = 1, ProtWrite = 2, ProtExec = 4, MapPrivate = 2, MapAnonymous = 0x20;
            nuint size = 4096;
            nint mem = Mmap(0, size, ProtRead | ProtWrite, MapPrivate | MapAnonymous, -1, 0);
            if (mem == -1 || mem == 0) return null;
            Code.CopyTo(new Span<byte>((void*)mem, (int)size));
            if (Mprotect(mem, size, ProtRead | ProtExec) != 0) return null;
            return (delegate* unmanaged<byte*, byte*, long, sbyte*, long, int*, long, long, void>)mem;
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return null;
        }
    }

    /// <summary>
    /// Tile configuration (palette 1) for a block of <paramref name="rows"/> (1..32) output rows: C tiles tmm0..3
    /// and A tiles tmm4 / tmm5 cover rows 0..15 / 16..31, B tiles tmm6 / tmm7 are 16 k-quads x 64 bytes.
    /// </summary>
    public static void Config(byte* cfg, int rows)
    {
        new Span<byte>(cfg, 64).Clear();
        cfg[0] = 1;
        int r0 = Math.Min(rows, 16), r1 = rows - r0;
        void Set(int t, int r)
        {
            if (r == 0) return;
            ((ushort*)(cfg + 16))[t] = 64;
            cfg[48 + t] = (byte)r;
        }
        Set(0, r0); Set(1, r0); Set(4, r0);
        Set(2, r1); Set(3, r1); Set(5, r1);
        Set(6, 16); Set(7, 16);
    }

    /// <summary>
    /// acc0 / acc1 (rows x 16 int32 each, row stride 16) = A[rows, kp] x panels p, p + 1 of the packed weights.
    /// <paramref name="kp"/> must be a multiple of 64 and both panels must exist (zero padded).
    /// </summary>
    public static void Run(byte* cfg, int rows, byte* a, int lda, sbyte* panel0, int kp, int* acc)
    {
        Kernel(cfg, a, lda, panel0, (long)kp * PackedInt8Matrix.Panel, acc, kp / KBlock, rows > 16 ? 2 : 1);
    }
}
