// AVX-512 vectorized MultiplyByQuantizedMultiplier, bit-exact with the scalar double-rounding
// version in QuantizationUtil (SaturatingRoundingDoublingHighMul + RoundingDivideByPOT).
// Multipliers must be non-negative (true for all TFLite quantized kernels).
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

public static class Requantize
{
    public static bool IsSupported => Avx512F.IsSupported && Avx512DQ.IsSupported && !QuantizationUtil.UseSingleRounding;

    /// <summary>Splits TFLite shifts into (left, right) shift amounts: left = max(shift, 0), right = max(-shift, 0).</summary>
    public static void SplitShifts(ReadOnlySpan<int> shifts, Span<int> left, Span<int> right)
    {
        for (int i = 0; i < shifts.Length; i++)
        {
            left[i] = shifts[i] > 0 ? shifts[i] : 0;
            right[i] = shifts[i] > 0 ? 0 : -shifts[i];
        }
    }

    private static Vector512<int> OddLanes { [MethodImpl(MethodImplOptions.AggressiveInlining)] get => Vector512.Create(0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1); }

    /// <summary>MultiplyByQuantizedMultiplier for 16 lanes with per-lane multiplier and shifts.</summary>
    /// <remarks>
    /// SaturatingRoundingDoublingHighMul(a, b) = trunc((a·b + nudge) / 2^31) with nudge = 2^30 for a·b ≥ 0 and
    /// 1 − 2^30 otherwise, which equals floor((a·b + 2^30) / 2^31) for every product (round half up), and
    /// the saturating case a = b = INT_MIN cannot occur because multipliers are non-negative. So each
    /// lane is (a·b + 2^30) >> 31, computed with two vpmuldq (even / odd lanes) instead of 64-bit multiplies.
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<int> Apply(Vector512<int> x, Vector512<int> multiplier, Vector512<int> leftShift, Vector512<int> rightShift)
    {
        x = Avx512F.ShiftLeftLogicalVariable(x, leftShift.AsUInt32());
        var half = Vector512.Create(1L << 30);
        var pe = Avx512F.Multiply(x, multiplier) + half;
        var po = Avx512F.Multiply(Avx512F.ShiftRightLogical(x.AsInt64(), 32).AsInt32(),
            Avx512F.ShiftRightLogical(multiplier.AsInt64(), 32).AsInt32()) + half;
        // Bits 31..62 of each product: low dword of (pe >> 31), high dword of (po << 1).
        var h = Vector512.ConditionalSelect(OddLanes, Avx512F.ShiftLeftLogical(po, 1).AsInt32(),
            Avx512F.ShiftRightLogical(pe, 31).AsInt32());
        return RoundingDivideByPOT(h, rightShift);
    }

    /// <summary>gemmlowp RoundingDivideByPOT with per-lane exponents.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<int> RoundingDivideByPOT(Vector512<int> x, Vector512<int> exponent)
    {
        var mask = Avx512F.ShiftLeftLogicalVariable(Vector512<int>.One, exponent.AsUInt32()) - Vector512<int>.One;
        var remainder = x & mask;
        // threshold = (mask >> 1) + (x < 0 ? 1 : 0)
        var threshold = Avx512F.ShiftRightArithmetic(mask, 1) + Avx512F.ShiftRightLogical(x.AsUInt32(), 31).AsInt32();
        return Avx512F.ShiftRightArithmeticVariable(x, exponent.AsUInt32()) - Vector512.GreaterThan(remainder, threshold);
    }

    /// <summary>
    /// Per-channel constants for <see cref="Apply(Vector512{int}, in Params)"/>: MultiplyByQuantizedMultiplier
    /// with both roundings folded into one 64-bit shift.
    /// </summary>
    /// <remarks>
    /// With p = x·m (|p| &lt; 2^62), SRDHM gives h = floor((p + 2^30) / 2^31) and RoundingDivideByPOT(h, e)
    /// (round half away from zero) is floor((h + 2^(e−1) − [h &lt; 0]) / 2^e) for e &gt; 0. Nested floor
    /// divisions by powers of two combine, so the result is
    /// (p + 2^30 + 2^(30+e) − [p &lt; −2^30]·2^31) >> (31 + e), and simply (p + 2^30) >> 31 for e = 0.
    /// The sum stays below 2^63 for e ≤ 31.
    /// </remarks>
    public struct Params
    {
        public Vector512<int> Mult, MultOdd, LeftShift;
        public Vector512<long> NudgeEven, NudgeOdd, NegEven, NegOdd;
        public Vector512<ulong> ShiftEven, ShiftOdd;
        public bool AnyLeftShift;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Params Prepare(Vector512<int> multiplier, Vector512<int> leftShift, Vector512<int> rightShift)
    {
        var lo = Vector512.Create(0xFFFFFFFFL);
        var ee = rightShift.AsInt64() & lo;
        var eo = Avx512F.ShiftRightLogical(rightShift.AsInt64(), 32);
        var half = Vector512.Create(1L << 30);
        var zero = Vector512<long>.Zero;
        var posE = Vector512.GreaterThan(ee, zero);
        var posO = Vector512.GreaterThan(eo, zero);
        var negE = posE & Vector512.Create(-(1L << 31));
        var negO = posO & Vector512.Create(-(1L << 31));
        // 2^30 + 2^(30+e) for e > 0, 2^30 for e = 0.
        var nE = half + (Avx512F.ShiftLeftLogicalVariable(half, ee.AsUInt64()) & posE);
        var nO = half + (Avx512F.ShiftLeftLogicalVariable(half, eo.AsUInt64()) & posO);
        return new Params
        {
            Mult = multiplier,
            MultOdd = Avx512F.ShiftRightLogical(multiplier.AsInt64(), 32).AsInt32(),
            LeftShift = leftShift,
            AnyLeftShift = leftShift != Vector512<int>.Zero,
            NudgeEven = nE, NudgeOdd = nO, NegEven = negE, NegOdd = negO,
            ShiftEven = (ee + Vector512.Create(31L)).AsUInt64(),
            ShiftOdd = (eo + Vector512.Create(31L)).AsUInt64(),
        };
    }

    /// <summary>MultiplyByQuantizedMultiplier for 16 lanes (bit-exact), constants from <see cref="Prepare"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<int> Apply(Vector512<int> x, in Params q)
    {
        if (q.AnyLeftShift) x = Avx512F.ShiftLeftLogicalVariable(x, q.LeftShift.AsUInt32());
        var pe = Avx512F.Multiply(x, q.Mult);
        var po = Avx512F.Multiply(Avx512F.ShiftRightLogical(x.AsInt64(), 32).AsInt32(), q.MultOdd);
        var lim = Vector512.Create(-(1L << 30));
        var te = pe + q.NudgeEven;
        var to = po + q.NudgeOdd;
        te = Vector512.ConditionalSelect(Vector512.LessThan(pe, lim), te + q.NegEven, te);
        to = Vector512.ConditionalSelect(Vector512.LessThan(po, lim), to + q.NegOdd, to);
        te = Avx512F.ShiftRightArithmeticVariable(te, q.ShiftEven);
        to = Avx512F.ShiftRightArithmeticVariable(to, q.ShiftOdd);
        // Low dwords: even lanes from te, odd lanes from to.
        return Avx512F.PermuteVar16x32x2(te.AsInt32(), Vector512.Create(0, 16, 2, 18, 4, 20, 6, 22, 8, 24, 10, 26, 12, 28, 14, 30), to.AsInt32());
    }

    /// <summary>Requantizes 16 int32 accumulators: clamp(MBQM(acc + bias) + offset).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<int> Stage(Vector512<int> acc, Vector512<int> bias, in Params q,
        Vector512<int> offset, Vector512<int> min, Vector512<int> max)
    {
        var v = Apply(acc + bias, in q) + offset;
        return Vector512.Min(Vector512.Max(v, min), max);
    }

    /// <summary>Requantizes 16 int32 accumulators: clamp(MBQM(acc + bias) + offset).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<int> Stage(Vector512<int> acc, Vector512<int> bias, Vector512<int> mult, Vector512<int> ls, Vector512<int> rs,
        Vector512<int> offset, Vector512<int> min, Vector512<int> max)
    {
        var v = Apply(acc + bias, mult, ls, rs) + offset;
        return Vector512.Min(Vector512.Max(v, min), max);
    }

    /// <summary>Saturating narrow of 16 int32 (already clamped to int8 range) to int8 and store.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe void StoreInt8(sbyte* dst, Vector512<int> v) =>
        Avx512F.ConvertToVector128SByteWithSaturation(v).Store(dst);
}
