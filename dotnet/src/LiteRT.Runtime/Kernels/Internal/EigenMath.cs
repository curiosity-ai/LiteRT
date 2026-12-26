// Port of the Eigen packet math the builtin kernels reach through optimized_ops (Eigen/src/Core/arch/Default/
// GenericPacketMathFunctions.h: pexp_float, pldexp_fast, pldexp_generic, ptanh_float, twoprod_low;
// unsupported/Eigen/src/SpecialFunctions/SpecialFunctionsImpl.h: generic_fast_erfc), as upstream's x86-64 builds compile it:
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

    private const float TanhClamp = 7.90738964080810547f;
    private const float TA0 = 1.394553628e-8f, TA1 = 2.102733560e-5f, TA2 = 3.520756727e-3f, TA3 = 1.340216100e-1f;
    private const float TB0 = 8.015776984e-7f, TB1 = 3.326951409e-4f, TB2 = 2.597254514e-2f, TB3 = 4.673548340e-1f;

    /// <summary>
    /// <c>y = x.array().tanh()</c> (tensor_utils::ApplyTanhToVector, optimized_ops::Tanh): ptanh_float, Eigen's [9/8]
    /// rational approximation, built without FMA (clamp ±7.90738964). numext::tanh&lt;float&gt; (EIGEN_FAST_MATH) is
    /// the same function, so the head / tail of the assignment need no special case.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void TanhAssign(float* x, float* y, long size)
    {
        long j = 0;
        int w = Vector<float>.Count;
        for (; j + w <= size; j += w) PTanh(Vector.Load(x + j)).Store(y + j);
        for (; j < size; j++) y[j] = PTanh(x[j]);
    }

    /// <summary>ptanh_float on one lane.</summary>
    public static float PTanh(float a)
    {
        float x = MathF.Max(MathF.Min(a, TanhClamp), -TanhClamp);
        float x2 = x * x;
        float x3 = x2 * x;
        float p = TA0 * x2 + TA1;
        p = p * x2 + TA2;
        p = p * x2 + TA3;
        float q = TB0 * x2 + TB1;
        q = q * x2 + TB2;
        q = q * x2 + TB3;
        q = q * x2 + 1.0f;
        p = x3 * p + x;
        return p / q;
    }

    /// <summary>ptanh_float (no FMA: the JIT does not contract a·b + c).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> PTanh(Vector<float> a)
    {
        var x = Vector.Max(Vector.Min(a, new Vector<float>(TanhClamp)), new Vector<float>(-TanhClamp));
        var x2 = x * x;
        var x3 = x2 * x;
        var p = new Vector<float>(TA0) * x2 + new Vector<float>(TA1);
        p = p * x2 + new Vector<float>(TA2);
        p = p * x2 + new Vector<float>(TA3);
        var q = new Vector<float>(TB0) * x2 + new Vector<float>(TB1);
        q = q * x2 + new Vector<float>(TB2);
        q = q * x2 + new Vector<float>(TB3);
        q = q * x2 + Vector<float>.One;
        p = x3 * p + x;
        return p / q;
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

    // generic_fast_erfc<float> (unsupported/Eigen/src/SpecialFunctions/SpecialFunctionsImpl.h).
    private const float ErfcClamp = 11.0f;
    private const float EA0 = 5.61802298761904239654541015625e-04f, EA1 = -4.91381669417023658752441406250e-03f,
        EA2 = 2.67075151205062866210937500000e-02f, EA3 = -1.12800106406211853027343750000e-01f,
        EA4 = 3.76122951507568359375000000000e-01f, EA5 = -1.12837910652160644531250000000e+00f;
    private const float EG0 = 1.0208116471767425537109375e-01f, EG1 = 4.2920666933059692382812500e-01f,
        EG2 = 3.2379078865051269531250000e-01f, EG3 = 5.3971976041793823242187500e-02f;
    private const float ED0 = 1.7251677811145782470703125e-02f, ED1 = 3.9137163758277893066406250e-01f,
        ED2 = 1.0000000000000000000000000e+00f, ED3 = 6.2173241376876831054687500e-01f,
        ED4 = 9.5662862062454223632812500e-02f;
    private const float Sqrt1_2 = 0.70710678118654752440f;

    /// <summary>
    /// <c>y = 0.5 · x · (x · -M_SQRT1_2).erfc()</c> (reference_ops::Gelu, exact form) as Eigen assigns it: the
    /// erfc packetOp (generic_fast_erfc on 4-lane packets, pexp_float) on the 16-byte aligned packets of
    /// <paramref name="y"/>, the scalar operator (the same function with std::exp) on the head and the tail.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void GeluErfcAssign(float* x, float* y, long size)
    {
        nuint addr = (nuint)y;
        long alignedStart = addr % sizeof(float) != 0 ? size : Math.Min((long)((4 - (addr / sizeof(float) & 3)) & 3), size);
        long alignedEnd = alignedStart + (size - alignedStart) / 4 * 4;
        for (long i = 0; i < alignedStart; i++) y[i] = GeluErfcScalar(x[i]);
        long j = alignedStart;
        int w = Vector<float>.Count;
        var half = new Vector<float>(0.5f);
        var c = new Vector<float>(-Sqrt1_2);
        for (; j + w <= alignedEnd; j += w)
        {
            var v = Vector.Load(x + j);
            (half * v * PErfc(v * c)).Store(y + j);
        }
        for (; j < alignedEnd; j++) y[j] = 0.5f * x[j] * PErfc(x[j] * -Sqrt1_2, packet: true);
        for (long i = alignedEnd; i < size; i++) y[i] = GeluErfcScalar(x[i]);
    }

    /// <summary>The scalar operator of the GELU expression: 0.5 · x · numext::erfc(x · -M_SQRT1_2).</summary>
    public static float GeluErfcScalar(float x) => 0.5f * x * PErfc(x * -Sqrt1_2, packet: false);

    /// <summary>
    /// generic_fast_erfc&lt;float&gt; on one value, without FMA (pmadd = rounded multiply, rounded add; twoprod_low by
    /// Veltkamp splitting; preciprocal = 1 / x). <paramref name="packet"/>: pexp is pexp_float (packetOp lanes), else
    /// std::exp (the scalar operator).
    /// </summary>
    public static float PErfc(float xIn, bool packet)
    {
        float x = MathF.Min(MathF.Max(xIn, -ErfcClamp), ErfcClamp);
        float x2 = x * x;
        float p = EA0 * x2 + EA1;
        p = p * x2 + EA2;
        p = p * x2 + EA3;
        p = p * x2 + EA4;
        p = p * x2 + EA5;
        float small = x * p + 1.0f;
        if (!(1.0f < x2)) return small;
        float xLo = TwoProdLowSquare(x, x2);
        float e = packet ? PExp(-x2) : MathF.Exp(-x2);
        float z = e - e * xLo;
        float q2 = 1.0f / x2;
        float num = EG0 * q2 + EG1;
        num = num * q2 + EG2;
        num = num * q2 + EG3;
        float den = ED0 * q2 + ED1;
        den = den * q2 + ED2;
        den = den * q2 + ED3;
        den = den * q2 + ED4;
        den = x * den;
        float r = num / den;
        float two = x < 0.0f ? 2.0f : 0.0f;
        return z * r + two;
    }

    private static float TwoProdLowSquare(float x, float xx)
    {
        // veltkamp_splitting (shift 12) and twoprod_low(x, x, xx) with non-fused pmadd.
        float g = 4097.0f * x;
        float rho = x - g;
        float hi = rho + g;
        float lo = x - hi;
        float pl = hi * hi + -xx;
        pl = hi * lo + pl;
        pl = lo * hi + pl;
        pl = lo * lo + pl;
        return pl;
    }

    /// <summary>generic_fast_erfc&lt;float&gt; on packets (pexp_float), lanes independent.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> PErfc(Vector<float> xIn)
    {
        var x = Vector.Min(Vector.Max(xIn, new Vector<float>(-ErfcClamp)), new Vector<float>(ErfcClamp));
        var x2 = x * x;
        var one = Vector<float>.One;
        var p = new Vector<float>(EA0) * x2 + new Vector<float>(EA1);
        p = p * x2 + new Vector<float>(EA2);
        p = p * x2 + new Vector<float>(EA3);
        p = p * x2 + new Vector<float>(EA4);
        p = p * x2 + new Vector<float>(EA5);
        var small = x * p + one;
        var large = Vector.LessThan(one, x2);
        if (Vector.EqualsAll(large, Vector<int>.Zero)) return small;
        var g = new Vector<float>(4097.0f) * x;
        var rho = x - g;
        var hi = rho + g;
        var lo = x - hi;
        var pl = hi * hi + -x2;
        pl = hi * lo + pl;
        pl = lo * hi + pl;
        pl = lo * lo + pl;
        var e = PExp(-x2);
        var z = e - e * pl;
        var q2 = one / x2;
        var num = new Vector<float>(EG0) * q2 + new Vector<float>(EG1);
        num = num * q2 + new Vector<float>(EG2);
        num = num * q2 + new Vector<float>(EG3);
        var den = new Vector<float>(ED0) * q2 + new Vector<float>(ED1);
        den = den * q2 + new Vector<float>(ED2);
        den = den * q2 + new Vector<float>(ED3);
        den = den * q2 + new Vector<float>(ED4);
        den = x * den;
        var r = num / den;
        var two = Vector.ConditionalSelect(Vector.LessThan(x, Vector<float>.Zero), new Vector<float>(2.0f), Vector<float>.Zero);
        return Vector.ConditionalSelect(large, z * r + two, small);
    }
}
