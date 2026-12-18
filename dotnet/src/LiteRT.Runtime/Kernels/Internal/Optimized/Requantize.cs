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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<long> HighMulHalf(Vector512<long> a, Vector512<long> b)
    {
        var ab = Avx512DQ.MultiplyLow(a, b);
        // nudge = ab >= 0 ? 2^30 : 1 - 2^30
        var neg = Avx512F.ShiftRightArithmetic(ab, 63); // -1 if negative else 0
        var nudge = Vector512.Create(1L << 30) + (neg & Vector512.Create(1L - (1L << 31)));
        var q = ab + nudge;
        // C-style truncating division by 2^31.
        q += Avx512F.ShiftRightArithmetic(q, 63) & Vector512.Create((1L << 31) - 1);
        return Avx512F.ShiftRightArithmetic(q, 31);
    }

    /// <summary>MultiplyByQuantizedMultiplier for 16 lanes with per-lane multiplier and shifts.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<int> Apply(Vector512<int> x, Vector512<int> multiplier, Vector512<int> leftShift, Vector512<int> rightShift)
    {
        x = Avx512F.ShiftLeftLogicalVariable(x, leftShift.AsUInt32());
        var lo = HighMulHalf(Avx512F.ConvertToVector512Int64(x.GetLower()), Avx512F.ConvertToVector512Int64(multiplier.GetLower()));
        var hi = HighMulHalf(Avx512F.ConvertToVector512Int64(x.GetUpper()), Avx512F.ConvertToVector512Int64(multiplier.GetUpper()));
        var h = Vector512.Create(Avx512F.ConvertToVector256Int32(lo), Avx512F.ConvertToVector256Int32(hi));
        return RoundingDivideByPOT(h, rightShift);
    }

    /// <summary>gemmlowp RoundingDivideByPOT with per-lane exponents.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<int> RoundingDivideByPOT(Vector512<int> x, Vector512<int> exponent)
    {
        var one = Vector512.Create(1);
        var mask = Avx512F.ShiftLeftLogicalVariable(one, exponent.AsUInt32()) - one;
        var remainder = x & mask;
        var threshold = Avx512F.ShiftRightArithmetic(mask, 1) + (Vector512.LessThan(x, Vector512<int>.Zero) & one);
        var shifted = Avx512F.ShiftRightArithmeticVariable(x, exponent.AsUInt32());
        return shifted + (Vector512.GreaterThan(remainder, threshold) & one);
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
