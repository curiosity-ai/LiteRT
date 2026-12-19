// Port of tflite/kernels/internal/quantization_util.{h,cc}, the fixed-point helpers of
// tflite/kernels/internal/common.{h,cc}, and the scalar gemmlowp primitives they use.
// Default build semantics: TFLITE_SINGLE_ROUNDING=0 (gemmlowp double rounding), as in the
// upstream release runtime. Set UseSingleRounding to switch.
using System.Runtime.CompilerServices;

namespace LiteRT.Runtime.Kernels.Internal;

public static class QuantizationUtil
{
    /// <summary>Mirrors the TFLITE_SINGLE_ROUNDING build flag (default off, as upstream).</summary>
    public static bool UseSingleRounding { get; set; }

    /// <summary>Port of <c>TfLiteRound</c> (std::round: half away from zero).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float TfLiteRound(float x) => MathF.Round(x, MidpointRounding.AwayFromZero);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static double TfLiteRound(double x) => Math.Round(x, MidpointRounding.AwayFromZero);

    /// <summary>Port of <c>std::frexp</c>.</summary>
    public static double Frexp(double d, out int exp)
    {
        exp = 0;
        if (d == 0 || double.IsNaN(d) || double.IsInfinity(d)) return d;
        long bits = BitConverter.DoubleToInt64Bits(d);
        int e = (int)((bits >> 52) & 0x7FF);
        if (e == 0)
        {
            // subnormal: normalise
            d *= 1L << 54;
            bits = BitConverter.DoubleToInt64Bits(d);
            e = (int)((bits >> 52) & 0x7FF) - 54;
        }
        exp = e - 1022;
        bits = (bits & unchecked((long)0x800FFFFFFFFFFFFFUL)) | (1022L << 52);
        return BitConverter.Int64BitsToDouble(bits);
    }

    /// <summary>Port of <c>QuantizeMultiplier</c>.</summary>
    public static void QuantizeMultiplier(double doubleMultiplier, out int quantizedMultiplier, out int shift)
    {
        if (doubleMultiplier == 0.0)
        {
            quantizedMultiplier = 0;
            shift = 0;
            return;
        }
        double q = Frexp(doubleMultiplier, out shift);
        long qFixed = (long)TfLiteRound(q * (1L << 31));
        if (qFixed > (1L << 31)) throw new TfLiteException("QuantizeMultiplier overflow");
        if (qFixed == (1L << 31))
        {
            qFixed /= 2;
            ++shift;
        }
        if (qFixed > int.MaxValue) throw new TfLiteException("QuantizeMultiplier overflow");
        if (shift < -31)
        {
            shift = 0;
            qFixed = 0;
        }
        if (UseSingleRounding && shift > 30)
        {
            shift = 30;
            qFixed = (1L << 31) - 1;
        }
        quantizedMultiplier = (int)qFixed;
    }

    public static void QuantizeMultiplierGreaterThanOne(double m, out int quantizedMultiplier, out int leftShift)
    {
        if (!(m > 1.0)) throw new TfLiteException("QuantizeMultiplierGreaterThanOne: multiplier must be > 1");
        QuantizeMultiplier(m, out quantizedMultiplier, out leftShift);
        if (leftShift < 0) throw new TfLiteException("QuantizeMultiplierGreaterThanOne: negative shift");
    }

    public static void QuantizeMultiplierSmallerThanOneExp(double m, out int quantizedMultiplier, out int leftShift)
    {
        if (!(m < 1.0) || !(m > 0.0)) throw new TfLiteException("QuantizeMultiplierSmallerThanOneExp: multiplier must be in (0,1)");
        QuantizeMultiplier(m, out quantizedMultiplier, out int shift);
        if (shift > 0) throw new TfLiteException("QuantizeMultiplierSmallerThanOneExp: positive shift");
        leftShift = shift;
    }

    // ---- gemmlowp scalar fixed-point primitives ----

    /// <summary>gemmlowp <c>SaturatingRoundingDoublingHighMul</c> (int32).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int SaturatingRoundingDoublingHighMul(int a, int b)
    {
        bool overflow = a == b && a == int.MinValue;
        long ab = (long)a * b;
        int nudge = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
        int abX2High32 = (int)((ab + nudge) / (1L << 31));
        return overflow ? int.MaxValue : abX2High32;
    }

    /// <summary>gemmlowp <c>SaturatingRoundingDoublingHighMul</c> (int16).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static short SaturatingRoundingDoublingHighMul(short a, short b)
    {
        bool overflow = a == b && a == short.MinValue;
        int ab = a * b;
        short nudge = (short)(ab >= 0 ? (1 << 14) : (1 - (1 << 14)));
        short abX2High16 = (short)((ab + nudge) / (1 << 15));
        return overflow ? short.MaxValue : abX2High16;
    }

    /// <summary>gemmlowp <c>RoundingDivideByPOT</c> (int32).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int RoundingDivideByPOT(int x, int exponent)
    {
        int mask = (int)((1L << exponent) - 1);
        int remainder = x & mask;
        int threshold = (mask >> 1) + (x < 0 ? 1 : 0);
        return (x >> exponent) + (remainder > threshold ? 1 : 0);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static short RoundingDivideByPOT(short x, int exponent)
    {
        int mask = (1 << exponent) - 1;
        int remainder = x & mask;
        int threshold = (mask >> 1) + (x < 0 ? 1 : 0);
        return (short)((x >> exponent) + (remainder > threshold ? 1 : 0));
    }

    /// <summary>Port of <c>MultiplyByQuantizedMultiplier(int32, int32, int)</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int MultiplyByQuantizedMultiplier(int x, int quantizedMultiplier, int shift)
    {
        if (UseSingleRounding)
        {
            long totalShift = 31 - shift;
            long round = 1L << (int)(totalShift - 1);
            long result = x * (long)quantizedMultiplier + round;
            return (int)(result >> (int)totalShift);
        }
        int leftShift = shift > 0 ? shift : 0;
        int rightShift = shift > 0 ? 0 : -shift;
        return RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(unchecked(x * (1 << leftShift)), quantizedMultiplier), rightShift);
    }

    /// <summary>Port of <c>MultiplyByQuantizedMultiplier(int64, int32, int)</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int MultiplyByQuantizedMultiplier(long x, int quantizedMultiplier, int shift)
    {
        int reduced = quantizedMultiplier < 0x7FFF0000 ? (quantizedMultiplier + (1 << 15)) >> 16 : 0x7FFF;
        int totalShift = 15 - shift;
        x = unchecked(x * reduced + (1L << (totalShift - 1)));
        return (int)(x >> totalShift);
    }

    /// <summary>Port of <c>MultiplyByQuantizedMultiplierSmallerThanOneExp</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int MultiplyByQuantizedMultiplierSmallerThanOneExp(int x, int quantizedMultiplier, int leftShift)
    {
        if (UseSingleRounding) return MultiplyByQuantizedMultiplier(x, quantizedMultiplier, leftShift);
        return RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(x, quantizedMultiplier), -leftShift);
    }

    /// <summary>Port of <c>MultiplyByQuantizedMultiplierGreaterThanOne</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int MultiplyByQuantizedMultiplierGreaterThanOne(int x, int quantizedMultiplier, int leftShift)
    {
        if (UseSingleRounding) return MultiplyByQuantizedMultiplier(x, quantizedMultiplier, leftShift);
        return SaturatingRoundingDoublingHighMul(unchecked(x * (1 << leftShift)), quantizedMultiplier);
    }

    /// <summary>Port of <c>CalculateInputRadius</c>.</summary>
    public static int CalculateInputRadius(int inputIntegerBits, int inputLeftShift, int totalSignedBits = 31)
    {
        double maxInputRescaled = 1.0 * ((1 << inputIntegerBits) - 1) *
                                  (1L << (totalSignedBits - inputIntegerBits)) / (1L << inputLeftShift);
        return (int)Math.Floor(maxInputRescaled);
    }
}
