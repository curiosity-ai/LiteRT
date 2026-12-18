// Port of the scalar int32 subset of gemmlowp/fixedpoint/fixedpoint.h used by TFLite reference
// kernels (softmax, logistic, tanh, LSTM), plus GetReciprocal from tflite/kernels/internal/common.h
// and PreprocessSoftmaxScaling from quantization_util.cc.
// A FixedPoint<int32, IntegerBits> value is represented by its raw int32 and the integer-bit count
// is passed explicitly.
using System.Numerics;
using System.Runtime.CompilerServices;
using static LiteRT.Runtime.Kernels.Internal.QuantizationUtil;

namespace LiteRT.Runtime.Kernels.Internal;

public static class FixedPoint
{
    /// <summary>FixedPoint&lt;int32, 0&gt;::One() (not exactly representable: saturates to max).</summary>
    public const int OneQ0 = int.MaxValue;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int FractionalBits(int integerBits) => 31 - integerBits;

    /// <summary>FixedPoint::One() for the given integer bits.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int One(int integerBits) => integerBits == 0 ? int.MaxValue : 1 << (31 - integerBits);

    /// <summary>FixedPoint::ConstantPOT&lt;Exponent&gt;().</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int ConstantPOT(int integerBits, int exponent) => 1 << (FractionalBits(integerBits) + exponent);

    /// <summary>Fixed-point multiply: (a: Ia bits) * (b: Ib bits) -> (Ia + Ib bits).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int Mul(int a, int b) => SaturatingRoundingDoublingHighMul(a, b);

    /// <summary>gemmlowp <c>SaturatingRoundingMultiplyByPOT&lt;Exponent&gt;</c>.</summary>
    public static int SaturatingRoundingMultiplyByPOT(int x, int exponent)
    {
        if (exponent == 0) return x;
        if (exponent < 0) return RoundingDivideByPOT(x, -exponent);
        int threshold = (1 << (31 - exponent)) - 1;
        if (x > threshold) return int.MaxValue;
        if (x < -threshold) return int.MinValue;
        return unchecked(x << exponent);
    }

    /// <summary>gemmlowp <c>Rescale&lt;DstIntegerBits&gt;</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int Rescale(int raw, int srcIntegerBits, int dstIntegerBits) =>
        SaturatingRoundingMultiplyByPOT(raw, srcIntegerBits - dstIntegerBits);

    /// <summary>gemmlowp <c>ExactMulByPot&lt;Exponent&gt;</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int ExactMulByPot(int raw, int exponent) => exponent >= 0 ? unchecked(raw << exponent) : raw >> -exponent;

    /// <summary>gemmlowp <c>RoundingHalfSum</c> (int32).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int RoundingHalfSum(int a, int b)
    {
        long sum = (long)a + b;
        long sign = sum >= 0 ? 1 : -1;
        return (int)((sum + sign) / 2);
    }

    /// <summary>gemmlowp <c>exp_on_interval_between_negative_one_quarter_and_0_excl</c> (Q0 in, Q0 out).</summary>
    public static int ExpOnIntervalBetweenNegativeOneQuarterAnd0Excl(int a)
    {
        const int constantTerm = 1895147668;     // exp(-1/8)
        const int constant1Over3 = 715827883;    // 1/3
        int x = unchecked(a + ConstantPOT(0, -3));
        int x2 = Mul(x, x);
        int x3 = Mul(x2, x);
        int x4 = Mul(x2, x2);
        int x4Over4 = SaturatingRoundingMultiplyByPOT(x4, -2);
        int poly = SaturatingRoundingMultiplyByPOT(unchecked(Mul(unchecked(x4Over4 + x3), constant1Over3) + x2), -1);
        return unchecked(constantTerm + Mul(constantTerm, unchecked(x + poly)));
    }

    /// <summary>gemmlowp <c>exp_on_negative_values</c>: input Q(integerBits), output Q0.</summary>
    public static int ExpOnNegativeValues(int a, int integerBits)
    {
        int fractionalBits = FractionalBits(integerBits);
        int oneQuarter = ConstantPOT(integerBits, -2);
        int mask = oneQuarter - 1;
        int aModQuarterMinusOneQuarter = unchecked((a & mask) - oneQuarter);
        int result = ExpOnIntervalBetweenNegativeOneQuarterAnd0Excl(Rescale(aModQuarterMinusOneQuarter, integerBits, 0));
        int remainder = unchecked(aModQuarterMinusOneQuarter - a);

        void Barrel(int exponent, int multiplier, ref int res)
        {
            if (integerBits > exponent)
            {
                int shiftAmount = fractionalBits + exponent;
                if ((remainder & (1 << shiftAmount)) != 0) res = Mul(res, multiplier);
            }
        }
        Barrel(-2, 1672461947, ref result);
        Barrel(-1, 1302514674, ref result);
        Barrel(+0, 790015084, ref result);
        Barrel(+1, 290630308, ref result);
        Barrel(+2, 39332535, ref result);
        Barrel(+3, 720401, ref result);
        Barrel(+4, 242, ref result);

        if (integerBits > 5)
        {
            int clampB = 36 - integerBits;
            int clamp = -(1 << clampB);
            if (a < clamp) result = 0;
        }
        if (a == 0) result = OneQ0;
        return result;
    }

    /// <summary>gemmlowp <c>one_over_one_plus_x_for_x_in_0_1</c>: Q0 in, Q0 out.</summary>
    public static int OneOverOnePlusXForXIn01(int a)
    {
        int halfDenominator = RoundingHalfSum(a, OneQ0);
        const int c48Over17 = 1515870810;     // Q2
        const int cNeg32Over17 = -1010580540; // Q2
        int x = unchecked(c48Over17 + Mul(halfDenominator, cNeg32Over17));
        for (int i = 0; i < 3; i++)
        {
            int halfDenominatorTimesX = Mul(halfDenominator, x);                 // Q2
            int oneMinus = unchecked(One(2) - halfDenominatorTimesX);           // Q2
            x = unchecked(x + Rescale(Mul(x, oneMinus), 4, 2));
        }
        return Rescale(ExactMulByPot(x, -1), 2, 0);
    }

    /// <summary>gemmlowp <c>one_minus_x_over_one_plus_x_for_x_in_0_1</c>: Q0 in, Q0 out.</summary>
    public static int OneMinusXOverOnePlusXForXIn01(int a)
    {
        int halfDenominator = RoundingHalfSum(a, OneQ0);
        const int c48Over17 = 1515870810;
        const int cNeg32Over17 = -1010580540;
        int x = unchecked(c48Over17 + Mul(halfDenominator, cNeg32Over17));
        for (int i = 0; i < 3; i++)
        {
            int halfDenominatorTimesX = Mul(halfDenominator, x);
            int oneMinus = unchecked(One(2) - halfDenominatorTimesX);
            x = unchecked(x + Rescale(Mul(x, oneMinus), 4, 2));
        }
        return Rescale(unchecked(x - One(2)), 2, 0);
    }

    /// <summary>gemmlowp <c>logistic</c>: Q(integerBits) in, Q0 out.</summary>
    public static int Logistic(int a, int integerBits)
    {
        if (a == 0) return 1 << 30; // one half
        int absInput = a > 0 ? a : unchecked(-a);
        int resultIfPositive = OneOverOnePlusXForXIn01(ExpOnNegativeValues(unchecked(-absInput), integerBits));
        return a > 0 ? resultIfPositive : unchecked(OneQ0 - resultIfPositive);
    }

    /// <summary>gemmlowp <c>tanh</c>: Q(integerBits) in, Q0 out.</summary>
    public static int Tanh(int a, int integerBits)
    {
        if (a == 0) return 0;
        int n = a < 0 ? a : unchecked(-a);
        int t = OneMinusXOverOnePlusXForXIn01(ExpOnNegativeValues(ExactMulByPot(n, 1), integerBits));
        return a < 0 ? unchecked(-t) : t;
    }

    /// <summary>Port of <c>GetReciprocal</c> (tflite/kernels/internal/common.h).</summary>
    public static int GetReciprocal(int x, int xIntegerDigits, out int numBitsOverUnit)
    {
        int headroomPlusOne = BitOperations.LeadingZeroCount((uint)x);
        numBitsOverUnit = xIntegerDigits - headroomPlusOne;
        int shiftedSumMinusOne = unchecked((int)(((uint)x << headroomPlusOne) - (1u << 31)));
        return OneOverOnePlusXForXIn01(shiftedSumMinusOne);
    }

    /// <summary>Port of <c>PreprocessSoftmaxScaling</c>.</summary>
    public static void PreprocessSoftmaxScaling(double beta, double inputScale, int inputIntegerBits,
        out int quantizedMultiplier, out int leftShift)
    {
        double maxRealMultiplier = UseSingleRounding ? (1L << 30) - 1.0 : (1L << 31) - 1.0;
        double m = Math.Min(beta * inputScale * (1L << (31 - inputIntegerBits)), maxRealMultiplier);
        QuantizeMultiplierGreaterThanOne(m, out quantizedMultiplier, out leftShift);
    }

    /// <summary>
    /// Port of <c>GetInvSqrtQuantizedMultiplierExp</c> (internal/common.h): 1/sqrt(input) as a
    /// quantized multiplier via the gemmlowp fixed-point Newton–Raphson iteration.
    /// </summary>
    public static void GetInvSqrtQuantizedMultiplierExp(int input, int reverseShift, out int outputInvSqrt, out int outputShift)
    {
        if (input <= 1)
        {
            outputInvSqrt = int.MaxValue;
            outputShift = 0;
            return;
        }
        outputShift = 11;
        while (input >= (1 << 29))
        {
            input /= 4;
            ++outputShift;
        }
        uint maxLeftShiftBits = (uint)System.Numerics.BitOperations.LeadingZeroCount((uint)input) - 1;
        uint maxLeftShiftBitPairs = maxLeftShiftBits / 2;
        uint leftShiftBitPairs = maxLeftShiftBitPairs - 1;
        outputShift -= (int)leftShiftBitPairs;
        input <<= (int)(2 * leftShiftBitPairs);
        // F3 = FixedPoint<int32, 3>, F0 = FixedPoint<int32, 0>; a*b of F_m and F_n is F_(m+n) with raw SRDHM.
        int fixedpointInput = input >> 1;                                  // F3
        int fixedpointHalfInput = SaturatingRoundingMultiplyByPOT(fixedpointInput, -1); // F3
        int fixedpointHalfThree = (1 << 28) + (1 << 27);                  // F3, 1.5
        int x = 1 << 28;                                                   // F3::One()
        for (int i = 0; i < 5; i++)
        {
            int x3 = Rescale(Mul(Mul(x, x), x), 9, 3);
            x = Rescale(unchecked(Mul(fixedpointHalfThree, x) - Mul(fixedpointHalfInput, x3)), 6, 3);
        }
        const int fixedpointHalfSqrt2 = 1518500250;                        // F0, sqrt(2)/2
        x = Mul(x, fixedpointHalfSqrt2);                                   // F3
        outputInvSqrt = x;
        if (outputShift < 0)
        {
            outputInvSqrt <<= -outputShift;
            outputShift = 0;
        }
        outputShift *= reverseShift;
    }
}
