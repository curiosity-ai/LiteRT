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

    // SuppressGCTransition: the kernel is short, never blocks and never calls back into the runtime, so the
    // managed / native transition (which cost about as much as a small block's TDPBUSDs) is skipped.
    private static readonly delegate* unmanaged[SuppressGCTransition]<byte*, byte*, long, sbyte*, long, int*, long, long, long, void> Kernel = Init();
    private static readonly delegate* unmanaged[SuppressGCTransition]<void> ReleaseFn = Kernel == null ? null : (delegate* unmanaged[SuppressGCTransition]<void>)((byte*)Kernel + ReleaseOffset);

    public static bool IsSupported => Kernel != null;

    private static ReadOnlySpan<byte> Code => [
        0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x4C, 0x8B, 0x74, 0x24, 0x38, 0x4C,
        0x8B, 0x5C, 0x24, 0x40, 0x4C, 0x8B, 0x7C, 0x24, 0x48, 0x48, 0x85, 0xFF, 0x74, 0x05, 0xC4, 0xE2,
        0x78, 0x49, 0x07, 0x48, 0xC7, 0xC3, 0x40, 0x00, 0x00, 0x00, 0x48, 0x89, 0xD5, 0x48, 0xC1, 0xE5,
        0x04, 0xC4, 0xE2, 0x7B, 0x49, 0xC0, 0xC4, 0xE2, 0x7B, 0x49, 0xC8, 0x4D, 0x89, 0xF2, 0x48, 0x89,
        0xF0, 0x4C, 0x8D, 0x2C, 0x2E, 0x48, 0x89, 0xCF, 0x4E, 0x8D, 0x24, 0x01, 0x49, 0x83, 0xFB, 0x02,
        0x75, 0x54, 0xC4, 0xE2, 0x7B, 0x49, 0xD0, 0xC4, 0xE2, 0x7B, 0x49, 0xD8, 0xC4, 0xE2, 0x7B, 0x4B,
        0x24, 0x10, 0xC4, 0xE2, 0x7B, 0x4B, 0x34, 0x1F, 0xC4, 0xC2, 0x7B, 0x4B, 0x6C, 0x15, 0x00, 0xC4,
        0xC2, 0x7B, 0x4B, 0x3C, 0x1C, 0xC4, 0xE2, 0x49, 0x5E, 0xC4, 0xC4, 0xE2, 0x41, 0x5E, 0xCC, 0xC4,
        0xE2, 0x49, 0x5E, 0xD5, 0xC4, 0xE2, 0x41, 0x5E, 0xDD, 0x48, 0x83, 0xC0, 0x40, 0x49, 0x83, 0xC5,
        0x40, 0x48, 0x81, 0xC7, 0x00, 0x04, 0x00, 0x00, 0x49, 0x81, 0xC4, 0x00, 0x04, 0x00, 0x00, 0x49,
        0xFF, 0xCA, 0x75, 0xB8, 0xEB, 0x33, 0xC4, 0xE2, 0x7B, 0x4B, 0x24, 0x10, 0xC4, 0xE2, 0x7B, 0x4B,
        0x34, 0x1F, 0xC4, 0xC2, 0x7B, 0x4B, 0x3C, 0x1C, 0xC4, 0xE2, 0x49, 0x5E, 0xC4, 0xC4, 0xE2, 0x41,
        0x5E, 0xCC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x81, 0xC7, 0x00, 0x04, 0x00, 0x00, 0x49, 0x81, 0xC4,
        0x00, 0x04, 0x00, 0x00, 0x49, 0xFF, 0xCA, 0x75, 0xCD, 0xC4, 0xC2, 0x7A, 0x4B, 0x04, 0x19, 0x49,
        0x8D, 0x81, 0x00, 0x08, 0x00, 0x00, 0xC4, 0xE2, 0x7A, 0x4B, 0x0C, 0x18, 0x49, 0x83, 0xFB, 0x02,
        0x75, 0x1A, 0x49, 0x8D, 0x81, 0x00, 0x04, 0x00, 0x00, 0xC4, 0xE2, 0x7A, 0x4B, 0x14, 0x18, 0x49,
        0x8D, 0x81, 0x00, 0x0C, 0x00, 0x00, 0xC4, 0xE2, 0x7A, 0x4B, 0x1C, 0x18, 0x49, 0x81, 0xC1, 0x00,
        0x10, 0x00, 0x00, 0x4A, 0x8D, 0x0C, 0x41, 0x49, 0xFF, 0xCF, 0x0F, 0x85, 0x11, 0xFF, 0xFF, 0xFF,
        0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3, 0xC4, 0xE2, 0x78, 0x49, 0xC0,
        0xC3,
    ];

    /// <summary>Offset of amx_release in <see cref="Code"/>.</summary>
    private const int ReleaseOffset = 0x12B;

    [LibraryImport("libc.so.6", EntryPoint = "syscall")]
    private static partial long Syscall(long number, long a1, long a2);

    [LibraryImport("libc.so.6", EntryPoint = "mmap")]
    private static partial nint Mmap(nint addr, nuint length, int prot, int flags, int fd, nint offset);

    [LibraryImport("libc.so.6", EntryPoint = "mprotect")]
    private static partial int Mprotect(nint addr, nuint length, int prot);

    private static delegate* unmanaged[SuppressGCTransition]<byte*, byte*, long, sbyte*, long, int*, long, long, long, void> Init()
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
            return (delegate* unmanaged[SuppressGCTransition]<byte*, byte*, long, sbyte*, long, int*, long, long, long, void>)mem;
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return null;
        }
    }

    /// <summary>Packed K: multiple of 4 up to 64 (one partial K block), else of 64.</summary>
    public static int PaddedK(int k) => k <= KBlock ? (k + 3) & ~3 : (k + KBlock - 1) & ~(KBlock - 1);

    /// <summary>
    /// Tile configuration (palette 1) for <paramref name="rows"/> (1..32) output rows and K block <paramref name="kb"/>
    /// bytes: C tiles tmm0..3 and A tiles tmm4 / tmm5 cover rows 0..15 / 16..31, B tiles tmm6 / tmm7 are kb / 4
    /// k-quads x 64 bytes.
    /// </summary>
    public static void Config(byte* cfg, int rows, int kb)
    {
        new Span<byte>(cfg, 64).Clear();
        cfg[0] = 1;
        int r0 = Math.Min(rows, 16), r1 = rows - r0;
        void Set(int t, int r, int colsb)
        {
            if (r == 0) return;
            ((ushort*)(cfg + 16))[t] = (ushort)colsb;
            cfg[48 + t] = (byte)r;
        }
        Set(0, r0, 64); Set(1, r0, 64); Set(4, r0, kb);
        Set(2, r1, 64); Set(3, r1, 64); Set(5, r1, kb);
        Set(6, kb / 4, 64); Set(7, kb / 4, 64);
    }

    /// <summary>
    /// For each of <paramref name="pairs"/> panel pairs j: acc + 1024·j (panel 2j) and acc + 1024·j + 512 (panel 2j + 1)
    /// hold rows x 16 int32 (row stride 16) of A[rows, kp] x those panels. Panels must exist (zero padded).
    /// </summary>
    /// <param name="cfg">Tile configuration to load first (from <see cref="Config"/>), or null to keep the one loaded by an
    /// earlier call on this thread. Tiles stay configured until <see cref="Release"/>.</param>
    public static void Run(byte* cfg, int rows, byte* a, int lda, sbyte* panel0, int kp, int pairs, int* acc)
    {
        Kernel(cfg, a, lda, panel0, (long)kp * PackedInt8Matrix.Panel, acc, kp <= KBlock ? 1 : kp / KBlock, rows > 16 ? 2 : 1, pairs);
    }

    /// <summary>TILERELEASE: ends a sequence of <see cref="Run"/> calls on this thread.</summary>
    public static void Release() => ReleaseFn();
}
