// Port of gemmlowp's fixedpoint.h for the 16-bit raw type (FixedPoint<std::int16_t, N>): logistic and tanh,
// as used by tensor_utils::PortableApplySigmoid / PortableApplyTanh (integer LSTM). The int16 operations wrap
// (Add / Sub / Neg / ShiftLeft) or saturate (SaturatingAdd, SaturatingRoundingMultiplyByPOT) exactly as the
// scalar int16 specialisations do.
namespace LiteRT.Runtime.Kernels.Internal;

public static class FixedPoint16
{
    private static short Add(short a, short b) => unchecked((short)(a + b));
    private static short Sub(short a, short b) => unchecked((short)(a - b));
    private static short Neg(short a) => unchecked((short)-a);

    private static short SaturatingAdd(short a, short b)
    {
        int sum = a + b;
        return (short)Math.Clamp(sum, short.MinValue, short.MaxValue);
    }

    /// <summary>SaturatingRoundingDoublingHighMul (int16).</summary>
    private static short Mul(short a, short b)
    {
        bool overflow = a == b && a == short.MinValue;
        int ab = a * b;
        int nudge = ab >= 0 ? (1 << 14) : (1 - (1 << 14));
        short high = unchecked((short)((ab + nudge) / (1 << 15)));
        return overflow ? short.MaxValue : high;
    }

    private static short RoundingHalfSum(short a, short b)
    {
        int sum = a + b;
        int sign = sum >= 0 ? 1 : -1;
        return (short)((sum + sign) / 2);
    }

    /// <summary>RoundingDivideByPOT on int16 (all intermediate values int16).</summary>
    private static short RoundingDivideByPot(short x, int exponent)
    {
        short mask = unchecked((short)((1 << exponent) - 1));
        short remainder = (short)(x & mask);
        short threshold = Add((short)(mask >> 1), (short)(x < 0 ? 1 : 0));
        return Add((short)(x >> exponent), (short)(remainder > threshold ? 1 : 0));
    }

    /// <summary>SaturatingRoundingMultiplyByPOT&lt;exponent&gt; on int16.</summary>
    private static short MulByPot(short x, int exponent)
    {
        if (exponent == 0) return x;
        if (exponent < 0) return RoundingDivideByPot(x, -exponent);
        int threshold = (1 << (16 - 1 - exponent)) - 1;
        if (x > threshold) return short.MaxValue;
        if (x < -threshold) return short.MinValue;
        return unchecked((short)(x << exponent));
    }

    /// <summary>Rescale from <paramref name="srcBits"/> to <paramref name="dstBits"/> integer bits.</summary>
    private static short Rescale(short x, int srcBits, int dstBits) => MulByPot(x, srcBits - dstBits);

    /// <summary>RescaleConstantInitializer: a Q31 constant rounded to 16 bits.</summary>
    private static short Constant(int int32Value) => (short)QuantizationUtil.RoundingDivideByPOT(int32Value, 16);

    private static short One(int integerBits) => integerBits == 0 ? short.MaxValue : (short)(1 << (15 - integerBits));

    private static short ConstantPot(int integerBits, int exponent) => (short)(1 << (15 - integerBits + exponent));

    private static readonly short ExpConstantTerm = Constant(1895147668);
    private static readonly short OneThird = Constant(715827883);
    private static readonly short C48Over17 = Constant(1515870810);
    private static readonly short CNeg32Over17 = Constant(-1010580540);
    private static readonly short OneHalf = Constant(1 << 30);
    private static readonly short[] BarrelMultipliers =
        [Constant(1672461947), Constant(1302514674), Constant(790015084), Constant(290630308), Constant(39332535),
         Constant(720401), Constant(242)];

    /// <summary>exp(x) for x in [-1/4, 0) (Q0 in, Q0 out).</summary>
    private static short ExpOnIntervalBetweenNegativeOneQuarterAnd0Excl(short a)
    {
        short x = Add(a, ConstantPot(0, -3));
        short x2 = Mul(x, x);
        short x3 = Mul(x2, x);
        short x4 = Mul(x2, x2);
        short x4Over4 = MulByPot(x4, -2);
        short t = MulByPot(Add(Mul(Add(x4Over4, x3), OneThird), x2), -1);
        return SaturatingAdd(ExpConstantTerm, Mul(ExpConstantTerm, Add(x, t)));
    }

    /// <summary>exp(a) for a &lt; 0, a with <paramref name="integerBits"/> integer bits; Q0 result.</summary>
    private static short ExpOnNegativeValues(short a, int integerBits)
    {
        int fractionalBits = 15 - integerBits;
        short oneQuarter = ConstantPot(integerBits, -2);
        short mask = Sub(oneQuarter, 1);
        short aModQuarterMinusOneQuarter = Sub((short)(a & mask), oneQuarter);
        short result = ExpOnIntervalBetweenNegativeOneQuarterAnd0Excl(Rescale(aModQuarterMinusOneQuarter, integerBits, 0));
        short remainder = Sub(aModQuarterMinusOneQuarter, a);
        for (int e = -2; e <= 4; e++)
        {
            if (integerBits <= e) continue;
            int shift = fractionalBits + e;
            short bit = unchecked((short)(1 << shift));
            if ((remainder & bit) != 0) result = Mul(result, BarrelMultipliers[e + 2]);
        }
        if (integerBits > 5)
        {
            int clampB = 36 - integerBits;
            short clamp = Constant(-(1 << clampB));
            if (a < clamp) result = 0;
        }
        if (a == 0) result = One(0);
        return result;
    }

    /// <summary>Newton-Raphson reciprocal shared by the two helpers below (returns the F2 estimate).</summary>
    private static short NewtonReciprocal(short halfDenominator)
    {
        short x = Add(C48Over17, Mul(halfDenominator, CNeg32Over17));
        short oneF2 = One(2);
        for (int i = 0; i < 3; i++)
        {
            short hdx = Mul(halfDenominator, x);
            short om = Sub(oneF2, hdx);
            x = Add(x, Rescale(Mul(x, om), 4, 2));
        }
        return x;
    }

    private static short OneOverOnePlusXForXIn01(short a) =>
        Rescale(NewtonReciprocal(RoundingHalfSum(a, One(0))), 1, 0); // Rescale<0>(ExactMulByPot<-1>(x))

    private static short OneMinusXOverOnePlusXForXIn01(short a) =>
        Rescale(Sub(NewtonReciprocal(RoundingHalfSum(a, One(0))), One(2)), 2, 0);

    /// <summary>gemmlowp::logistic on FixedPoint&lt;int16, integerBits&gt;; Q0 (Q15) result.</summary>
    public static short Logistic(short a, int integerBits)
    {
        if (a == 0) return OneHalf;
        bool positive = a > 0;
        short abs = positive ? a : Neg(a);
        short resultIfPositive = OneOverOnePlusXForXIn01(ExpOnNegativeValues(Neg(abs), integerBits));
        return positive ? resultIfPositive : Sub(One(0), resultIfPositive);
    }

    /// <summary>gemmlowp::tanh on FixedPoint&lt;int16, integerBits&gt;; Q0 (Q15) result.</summary>
    public static short Tanh(short a, int integerBits)
    {
        if (a == 0) return 0;
        bool negative = a < 0;
        short n = negative ? a : Neg(a);
        // ExactMulByPot<1>: the same raw value with one more integer bit.
        short t = OneMinusXOverOnePlusXForXIn01(ExpOnNegativeValues(n, integerBits + 1));
        return negative ? Neg(t) : t;
    }
}
