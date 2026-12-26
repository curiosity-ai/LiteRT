// No single upstream counterpart: XNNPACK runs every operator with denormals disabled. xnn_run_operator
// (src/operator-run.c) passes PTHREADPOOL_FLAG_DISABLE_DENORMALS to every pthreadpool_parallelize_* call, and
// pthreadpool (src/threadpool-utils.h disable_fpu_denormals, src/pthreads.c run_thread_function) then sets
// MXCSR |= 0x8040 (FTZ + DAZ) on x86, FPCR.FZ (+ FZ16) on AArch64, on the calling thread and on each worker for the
// duration of the call, restoring the previous state afterwards. On x86 that means:
//   DAZ: a subnormal source operand of an arithmetic, compare, min / max, round or conversion instruction reads as a
//        zero of the same sign (maxps / minps then return their second operand: both are zeros). Moves, blends and
//        bitwise ops (abs / sign masks) are not affected, nor is vcvtph2ps.
//   FTZ: a result that is tiny, i.e. below FLT_MIN when rounded to 24 bits with an unbounded exponent (Intel SDM
//        4.9.1.5, tininess after rounding), becomes a zero with the sign of the exact result. That includes results that
//        round up to +-FLT_MIN in the subnormal format: (2^24 - 1) * 2^-150, e.g. (4095 * 2^-75) * (4097 * 2^-75), and
//        exact tiny results (2^-65 * 2^-65). vcvtps2ph ignores FTZ.
// (Checked on Sapphire Rapids, on all four x86 tiers, against the pinned XNNPACK; see to-do.md.)
// XnnFpu sets the same MXCSR bits around the default mode's XNNPACK-order kernels (and their pool workers); the
// XnnDenormals helpers compute single operations with those semantics without it.
using System.Runtime.InteropServices;
using System.Runtime.CompilerServices;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

/// <summary>Scalar float arithmetic as an x86 CPU computes it with MXCSR FTZ + DAZ (XNNPACK's operators), for code
/// that must reproduce it whether or not <see cref="XnnFpu"/> has set those bits.</summary>
internal static unsafe class XnnDenormals
{
    public const float FltMin = 1.17549435e-38f;
    public const uint FltMinBits = 0x00800000;
    /// <summary>A result rounded (in the subnormal format) to ±FLT_MIN is tiny iff its exact magnitude is below
    /// (2^25 - 1) * 2^-151, the midpoint between FLT_MIN and the 24-bit value below it (that midpoint rounds to the
    /// even FLT_MIN).</summary>
    private static readonly double TinyBound = Math.ScaleB(33554431.0, -151);

    /// <summary>DAZ: a subnormal becomes a zero of its sign (NaN / inf / normals / zeros unchanged).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Daz(float x)
    {
        uint b = BitConverter.SingleToUInt32Bits(x);
        return (b & 0x7FFFFFFF) < FltMinBits ? BitConverter.UInt32BitsToSingle(b & 0x80000000) : x;
    }

    /// <summary>a + b under FTZ + DAZ.</summary>
    public static float Add(float a, float b) => Daz(Daz(a) + Daz(b));
    /// <summary>a * b under FTZ + DAZ.</summary>
    public static float Mul(float a, float b)
    {
        a = Daz(a); b = Daz(b);
        float r = a * b;
        uint u = BitConverter.SingleToUInt32Bits(r) & 0x7FFFFFFF;
        if (u > FltMinBits) return r;
        if (u == FltMinBits && Math.Abs((double)a * b) >= TinyBound) return r;
        return BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(r) & 0x80000000);
    }

    /// <summary>maxps(a, b) under DAZ: a &gt; b ? a : b on the flushed operands.</summary>
    public static float MaxPs(float a, float b) { a = Daz(a); b = Daz(b); return a > b ? a : b; }
    /// <summary>minps(a, b) under DAZ: a &lt; b ? a : b on the flushed operands.</summary>
    public static float MinPs(float a, float b) { a = Daz(a); b = Daz(b); return a < b ? a : b; }
}

/// <summary>
/// Sets MXCSR FTZ + DAZ for the duration of a default-mode kernel, like pthreadpool's
/// PTHREADPOOL_FLAG_DISABLE_DENORMALS: <c>using var ftz = XnnFpu.Enter();</c> (nested scopes are no-ops), and
/// <see cref="CpuBackendContext"/>'s pool sets them on its workers for the tasks of such a scope.
/// Port note: .NET exposes no MXCSR / FPCR access, so two tiny machine-code functions (stmxcsr / ldmxcsr on x64;
/// mrs / msr FPCR on arm64, setting FZ (bit 24) and FZ16 (bit 19) like pthreadpool's disable_fpu_denormals) do it
/// (see NativeCode); where they cannot be mapped (not Linux x64 / arm64) <see cref="Available"/> is false and the
/// kernels run with the default IEEE behaviour (subnormals kept), except where they emulate FTZ / DAZ themselves
/// (XnnUnary, XnnC4). AArch64's FZ flushes subnormal inputs and results (results tiny before rounding).
/// </summary>
internal static unsafe class XnnFpu
{
    // uint Enter(): stmxcsr [rsp-4]; mov eax, [rsp-4]; mov edx, eax; or edx, 0x8040; mov [rsp-8], edx;
    //               ldmxcsr [rsp-8]; ret   -> returns the previous MXCSR
    // void Set(uint csr): mov [rsp-4], edi; ldmxcsr [rsp-4]; ret
    // (System V x64: leaf functions may use the red zone below rsp.)
    private static ReadOnlySpan<byte> Code =>
    [
        0x0F, 0xAE, 0x5C, 0x24, 0xFC, 0x8B, 0x44, 0x24, 0xFC, 0x89, 0xC2, 0x81, 0xCA, 0x40, 0x80, 0x00, 0x00,
        0x89, 0x54, 0x24, 0xF8, 0x0F, 0xAE, 0x54, 0x24, 0xF8, 0xC3,
        0x90, 0x90, 0x90, 0x90, 0x90,
        0x89, 0x7C, 0x24, 0xFC, 0x0F, 0xAE, 0x54, 0x24, 0xFC, 0xC3,
    ];
    // uint Enter(): mrs x0, fpcr; orr w1, w0, #0x1000000; orr w1, w1, #0x80000; msr fpcr, x1; ret
    // void Set(uint fpcr): msr fpcr, x0; ret   (FPCR bits 63:32 and 31:27 are RES0)
    private static ReadOnlySpan<byte> CodeArm64 =>
    [
        0x00, 0x44, 0x3B, 0xD5, 0x01, 0x00, 0x08, 0x32, 0x21, 0x00, 0x0D, 0x32, 0x01, 0x44, 0x1B, 0xD5, 0xC0, 0x03, 0x5F, 0xD6,
        0x1F, 0x20, 0x03, 0xD5, 0x1F, 0x20, 0x03, 0xD5, 0x1F, 0x20, 0x03, 0xD5, // nop x3
        0x00, 0x44, 0x1B, 0xD5, 0xC0, 0x03, 0x5F, 0xD6,
    ];
    private const int SetOffset = 32;

    /// <summary>The control bits <see cref="Enter"/> sets: MXCSR FTZ | DAZ, or FPCR FZ | FZ16.</summary>
    private static readonly uint s_bits = RuntimeInformation.ProcessArchitecture == Architecture.Arm64 ? 0x01080000u : 0x8040u;

    private static readonly byte* s_code = !OperatingSystem.IsLinux() ? null
        : RuntimeInformation.ProcessArchitecture == Architecture.X64 ? NativeCode.MapExecutable(Code)
        : RuntimeInformation.ProcessArchitecture == Architecture.Arm64 ? NativeCode.MapExecutable(CodeArm64, Architecture.Arm64)
        : null;

    /// <summary>Whether FTZ / DAZ (AArch64: FZ) can be set on this machine (Linux x64 / arm64).</summary>
    public static bool Available => s_code != null;

    [ThreadStatic] private static bool t_active;

    /// <summary>True while this thread is inside a scope (the pool then sets FTZ / DAZ on its workers).</summary>
    public static bool Active => t_active;

    /// <summary>FTZ + DAZ on this thread until the returned scope is disposed (a no-op inside another scope or where
    /// <see cref="Available"/> is false).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Scope Enter() => t_active || !Available ? default : new Scope(EnterCore());

    private static uint EnterCore()
    {
        uint old = ((delegate* unmanaged[SuppressGCTransition]<uint>)s_code)();
        t_active = true;
        return old | 0x80000000u; // bit 31 of MXCSR / FPCR is reserved (zero): marks an active scope
    }

    /// <summary>Restores the MXCSR <see cref="EnterCore"/> returned.</summary>
    private static void Exit(uint old)
    {
        t_active = false;
        ((delegate* unmanaged[SuppressGCTransition]<uint, void>)(s_code + SetOffset))(old & 0x7FFFFFFFu);
    }

    /// <summary>For pool workers running a task of an active scope: sets FTZ + DAZ, returns the value for
    /// <see cref="WorkerExit"/>.</summary>
    internal static uint WorkerEnter() => ((delegate* unmanaged[SuppressGCTransition]<uint>)s_code)();

    internal static void WorkerExit(uint old) => ((delegate* unmanaged[SuppressGCTransition]<uint, void>)(s_code + SetOffset))(old);

    /// <summary>Clears FTZ + DAZ on this thread (threads inherit them from the thread that creates them).</summary>
    internal static void ClearOnThisThread()
    {
        if (s_code == null) return;
        uint csr = WorkerEnter();
        WorkerExit(csr & ~s_bits);
    }

    public readonly ref struct Scope
    {
        private readonly uint _old;
        internal Scope(uint old) => _old = old;
        public void Dispose()
        {
            if (_old != 0) Exit(_old);
        }
    }
}
