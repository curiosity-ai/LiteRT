// Port of the Eigen packet math the builtin kernels reach through optimized_ops (Eigen/src/Core/arch/Default/
// GenericPacketMathFunctions.h: pexp_float, pldexp_fast, pldexp_generic), as upstream's x86-64 builds compile it:
// 4-lane SSE packets without FMA, so pmadd(a, b, c) is a rounded multiply followed by a rounded add.
using System.Numerics;
using System.Runtime.CompilerServices;

namespace LiteRT.Runtime.Kernels.Internal;

internal static unsafe class EigenMath
{
    /// <summary>
    /// <c>dst = dst.array().exp()</c> over a contiguous block, as Eigen assigns it (LinearVectorizedTraversal): the
    /// elements before the first 16-byte boundary and the tail after the last whole packet use std::exp, the aligned
    /// packets use pexp_float.
    /// Port note: pexp_float's lanes are independent (the packet-wide fast / generic ldexp choice only changes results
    /// that under- or overflow, which the per-lane choice reproduces), so the packets run as Vector&lt;float&gt;.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ExpAssign(float* x, long size)
    {
        nuint addr = (nuint)x;
        long alignedStart = addr % sizeof(float) != 0 ? size : Math.Min((long)((4 - (addr / sizeof(float) & 3)) & 3), size);
        long alignedEnd = alignedStart + (size - alignedStart) / 4 * 4;
        for (long i = 0; i < alignedStart; i++) x[i] = MathF.Exp(x[i]);
        long j = alignedStart;
        int w = Vector<float>.Count;
        for (; j + w <= alignedEnd; j += w) PExp(Vector.Load(x + j)).Store(x + j);
        for (; j < alignedEnd; j++) x[j] = PExp(x[j]);
        for (long i = alignedEnd; i < size; i++) x[i] = MathF.Exp(x[i]);
    }

    private const float ExpHi = 88.723f, ExpLo = -104f, PldexpThreshold = 87.0f, Log2Ef = 1.44269504088896341f;
    private const float C1 = -0.693359375f, C2 = 2.12194440e-4f;
    private const float P2 = 0.49999988079071044921875f, P3 = 0.16666518151760101318359375f,
        P4 = 4.166965186595916748046875e-2f, P5 = 8.36894474923610687255859375e-3f, P6 = 1.37449637986719608306884765625e-3f;

    /// <summary>pexp_float on one lane.</summary>
    public static float PExp(float x0)
    {
        float x = MathF.Min(x0, ExpHi);
        float m = MathF.Floor(x * Log2Ef + 0.5f);
        float r = m * C1 + x;
        r = m * C2 + r;
        float r2 = r * r;
        float pEven = r2 * P6 + P4;
        float pOdd = r2 * P5 + P3;
        pEven = r2 * pEven + P2;
        float pLow = r + 1.0f;
        float y = r * pOdd + pEven;
        y = r2 * y + pLow;
        if (!(MathF.Abs(x) > PldexpThreshold)) return MathF.Max(LdexpFast(y, m), x0);
        if (x0 < ExpLo) return 0.0f;
        return MathF.Max(LdexpGeneric(y, m), x0);
    }

    private static float LdexpFast(float a, float exponent)
    {
        int e = (int)MathF.Min(MathF.Max(exponent + 127f, 0f), 255f);
        return a * BitConverter.Int32BitsToSingle(e << 23);
    }

    private static float LdexpGeneric(float a, float exponent)
    {
        int e = (int)MathF.Min(MathF.Max(exponent, -278f), 278f);
        int b = e >> 2;
        float c = BitConverter.Int32BitsToSingle((b + 127) << 23);
        float o = a * c * c * c;
        b = e - 3 * b;
        c = BitConverter.Int32BitsToSingle((b + 127) << 23);
        return o * c;
    }

    /// <summary>pexp_float, lanes as above (no FMA: the JIT does not contract a·b + c).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> PExp(Vector<float> x0)
    {
        var x = Vector.Min(x0, new Vector<float>(ExpHi));
        var m = Vector.Floor(x * new Vector<float>(Log2Ef) + new Vector<float>(0.5f));
        var r = m * new Vector<float>(C1) + x;
        r = m * new Vector<float>(C2) + r;
        var r2 = r * r;
        var pEven = r2 * new Vector<float>(P6) + new Vector<float>(P4);
        var pOdd = r2 * new Vector<float>(P5) + new Vector<float>(P3);
        pEven = r2 * pEven + new Vector<float>(P2);
        var pLow = r + Vector<float>.One;
        var y = r * pOdd + pEven;
        y = r2 * y + pLow;
        var unsafeMask = Vector.GreaterThan(Vector.Abs(x), new Vector<float>(PldexpThreshold));
        if (Vector.EqualsAll(unsafeMask, Vector<int>.Zero))
        {
            var e = Vector.ConvertToInt32(Vector.Min(Vector.Max(m + new Vector<float>(127f), Vector<float>.Zero), new Vector<float>(255f)));
            return Vector.Max(y * Vector.AsVectorSingle(Vector.ShiftLeft(e, 23)), x0);
        }
        Span<float> lanes = stackalloc float[Vector<float>.Count];
        for (int i = 0; i < lanes.Length; i++) lanes[i] = PExp(x0[i]);
        return new Vector<float>(lanes);
    }

    /// <summary>
    /// <c>y = x.unaryExpr(scalar_logistic_op&lt;float&gt;())</c> as Eigen assigns it: packetOp on the 16-byte aligned
    /// packets of <paramref name="y"/>, the scalar operator (std::exp) on the head and the tail.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void LogisticAssign(float* x, float* y, long size)
    {
        nuint addr = (nuint)y;
        long alignedStart = addr % sizeof(float) != 0 ? size : Math.Min((long)((4 - (addr / sizeof(float) & 3)) & 3), size);
        long alignedEnd = alignedStart + (size - alignedStart) / 4 * 4;
        for (long i = 0; i < alignedStart; i++) y[i] = LogisticScalar(x[i]);
        long j = alignedStart;
        int w = Vector<float>.Count;
        for (; j + w <= alignedEnd; j += w) LogisticPacket(Vector.Load(x + j)).Store(y + j);
        for (; j < alignedEnd; j++) y[j] = LogisticPacket(x[j]);
        for (long i = alignedEnd; i < size; i++) y[i] = LogisticScalar(x[i]);
    }

    private const float LogisticExpHi = 16.6355324f;
    private const float L2 = 0.49999141693115234375f, L3 = 0.16666877269744873046875f, L4 = 4.1898667812347412109375e-2f,
        L5 = 8.33471305668354034423828125e-3f;

    /// <summary>scalar_logistic_op&lt;float&gt;::operator(): e = exp(min(x, hi)), e / (1 + e).</summary>
    public static float LogisticScalar(float x)
    {
        float e = MathF.Exp(MathF.Min(x, LogisticExpHi));
        return e / (1.0f + e);
    }

    /// <summary>scalar_logistic_op&lt;float&gt;::packetOp on one lane.</summary>
    public static float LogisticPacket(float x0)
    {
        if (x0 < ExpLo) return 0.0f;
        float x = MathF.Min(x0, LogisticExpHi) * 0.5f;
        float m = MathF.Floor(x * Log2Ef + 0.5f);
        float r = m * C1 + x;
        r = m * C2 + r;
        float r2 = r * r;
        float pEven = r2 * L4 + L2;
        float pOdd = r2 * L5 + L3;
        float pLow = r + 1.0f;
        float p = r * pOdd + pEven;
        p = r2 * p + pLow;
        float e = LdexpFast(p, m);
        e *= e;
        return e / (1.0f + e);
    }

    /// <summary>scalar_logistic_op&lt;float&gt;::packetOp (no FMA, a true division).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> LogisticPacket(Vector<float> x0)
    {
        var one = Vector<float>.One;
        var zeroMask = Vector.LessThan(x0, new Vector<float>(ExpLo));
        var x = Vector.Min(x0, new Vector<float>(LogisticExpHi)) * new Vector<float>(0.5f);
        var m = Vector.Floor(x * new Vector<float>(Log2Ef) + new Vector<float>(0.5f));
        var r = m * new Vector<float>(C1) + x;
        r = m * new Vector<float>(C2) + r;
        var r2 = r * r;
        var pEven = r2 * new Vector<float>(L4) + new Vector<float>(L2);
        var pOdd = r2 * new Vector<float>(L5) + new Vector<float>(L3);
        var pLow = r + one;
        var p = r * pOdd + pEven;
        p = r2 * p + pLow;
        var biased = Vector.Min(Vector.Max(m + new Vector<float>(127f), Vector<float>.Zero), new Vector<float>(255f));
        var e = p * Vector.AsVectorSingle(Vector.ShiftLeft(Vector.ConvertToInt32(biased), 23));
        e *= e;
        return Vector.ConditionalSelect(zeroMask, Vector<float>.Zero, e / (one + e));
    }
}
