// Unit tests ported from tflite/simple_memory_arena_test.cc and
// tflite/kernels/internal/quantization_util_test.cc.
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Memory;
using Xunit;

namespace LiteRT.Tests;

public class SimpleMemoryArenaTests
{
    /// <summary>
    /// FixedPoint16.Logistic / Tanh against gemmlowp's FixedPoint&lt;int16_t, I&gt; for every raw input and I = 0..6.
    /// The expected hashes fold (logistic, tanh) of all 65536 inputs, computed from tables dumped with
    /// gemmlowp/fixedpoint/fixedpoint.h.
    /// </summary>
    [Fact]
    public void LogisticVectorPathsMatchScalar()
    {
        // Eigen's packet logistic (256- and 512-bit forms) vs. the scalar e / (1 + e), and vs. the exact sigmoid.
        var rng = new Random(7);
        int n = 4099;
        var x = new float[n];
        for (int i = 0; i < n; i++) x[i] = (float)(rng.NextDouble() * 60 - 30);
        x[0] = -120f; x[1] = 20f; x[2] = 0f; x[3] = -104.5f;
        var y = new float[n];
        LiteRT.Runtime.Kernels.Internal.Optimized.Elementwise.Unary<float, LiteRT.Runtime.Kernels.Ops.LogisticOp>(x, y);
        for (int i = 0; i < n; i++)
        {
            double exact = 1.0 / (1.0 + Math.Exp(-x[i]));
            Assert.True(Math.Abs(y[i] - exact) <= 1e-6 * exact + 1e-30, $"x={x[i]}: {y[i]} vs {exact}");
            float s = LiteRT.Runtime.Kernels.Ops.LogisticOp.Invoke(x[i]);
            Assert.True(Math.Abs(y[i] - s) <= 1e-6 * Math.Abs(s) + 1e-30, $"x={x[i]}: vector {y[i]} vs scalar {s}");
        }
    }

    [Fact]
    public void FixedPoint16MatchesGemmlowp()
    {
        long[] expected = [-2176453585733924323L, -8649286867350845273L, -3882044004065041249L, -6140791863044760250L,
                           -2162202398684801615L, -1658223533452273743L, -2640540225285114319L];
        for (int bits = 0; bits <= 6; bits++)
        {
            long h = 17;
            for (int v = -32768; v <= 32767; v++)
            {
                h = unchecked(h * 31 + LiteRT.Runtime.Kernels.Internal.FixedPoint16.Logistic((short)v, bits));
                h = unchecked(h * 31 + LiteRT.Runtime.Kernels.Internal.FixedPoint16.Tanh((short)v, bits));
            }
            Assert.Equal(expected[bits], h);
        }
    }

    [Fact]
    public void BasicArenaOperations()
    {
        using var arena = new SimpleMemoryArena(64);
        var allocs = new ArenaAllocWithUsageInterval[6];
        arena.Allocate(32, 2047, 0, 1, 3, ref allocs[0]);
        arena.Allocate(32, 2047, 1, 2, 5, ref allocs[1]);
        arena.Allocate(32, 2047, 2, 3, 6, ref allocs[2]);
        arena.Allocate(32, 2047, 3, 5, 6, ref allocs[3]);
        arena.Allocate(32, 1023, 4, 4, 6, ref allocs[4]);
        arena.Allocate(32, 1023, 5, 6, 6, ref allocs[5]);
        Assert.Equal(0, allocs[0].Offset);
        Assert.Equal(2048, allocs[1].Offset);
        Assert.Equal(4096, allocs[2].Offset);
        Assert.Equal(0, allocs[3].Offset);
        Assert.Equal(6144, allocs[4].Offset);
        Assert.Equal(2048, allocs[5].Offset);
    }

    [Fact]
    public unsafe void CommitPreservesDataOnGrowth()
    {
        using var arena = new SimpleMemoryArena(64);
        var a = new ArenaAllocWithUsageInterval();
        arena.Allocate(32, 128, 0, 0, 1, ref a);
        arena.Commit();
        byte* p = arena.ResolveAlloc(a);
        for (int i = 0; i < 128; i++) p[i] = (byte)i;
        var b = new ArenaAllocWithUsageInterval();
        arena.Allocate(32, 1 << 20, 1, 0, 1, ref b);
        arena.Commit();
        byte* q = arena.ResolveAlloc(a);
        for (int i = 0; i < 128; i++) Assert.Equal((byte)i, q[i]);
    }
}

public class QuantizationUtilTests
{
    private static (int, int) Quantize(double d)
    {
        QuantizationUtil.QuantizeMultiplier(d, out int q, out int s);
        return (q, s);
    }

    [Fact]
    public void QuantizeMultiplierSmallerThanOneExp()
    {
        (int, int) Q(double d) { QuantizationUtil.QuantizeMultiplierSmallerThanOneExp(d, out int q, out int s); return (q, s); }
        Assert.Throws<TfLiteException>(() => Q(-0.1));
        Assert.Throws<TfLiteException>(() => Q(0.0));
        Assert.Equal((1073741824, -1), Q(0.25));
        Assert.Equal((2147483627, -1), Q(0.50 - 5e-9));
        Assert.Equal((1073741824, 0), Q(0.50 - 1e-10));
        Assert.Equal((1073741824, 0), Q(0.50));
        Assert.Equal((1610612736, 0), Q(0.75));
        Assert.Equal((2147483646, 0), Q(1 - 1e-9));
        Assert.Throws<TfLiteException>(() => Q(1 - 1e-15));
        Assert.Throws<TfLiteException>(() => Q(1.0));
    }

    [Fact]
    public void QuantizeMultiplierGreaterThanOne()
    {
        (int, int) Q(double d) { QuantizationUtil.QuantizeMultiplierGreaterThanOne(d, out int q, out int s); return (q, s); }
        Assert.Throws<TfLiteException>(() => Q(1 + 1e-16));
        Assert.Equal((1073741824, 1), Q(1 + 1e-11));
        Assert.Equal((1342177280, 1), Q(1.25));
        Assert.Equal((1610612736, 1), Q(1.50));
        Assert.Equal((1879048192, 1), Q(1.75));
        Assert.Equal((2147483647, 1), Q(2 - 1e-9));
        Assert.Equal((1073741824, 2), Q(2 - 1e-11));
        Assert.Equal((1073741824, 2), Q(2));
    }

    [Fact]
    public void QuantizeMultiplierUnderflow()
    {
        Assert.Equal((1073741824, -30), Quantize(Math.ScaleB(1.0, -31)));
        Assert.Equal((1073741824, -31), Quantize(Math.ScaleB(1.0, -32)));
        Assert.Equal((0, 0), Quantize(Math.ScaleB((double)0.99f, -32)));
        Assert.Equal((0, 0), Quantize(Math.ScaleB(1.0, -33)));
    }

    [Fact]
    public void MultiplyByQuantizedMultiplierInt32()
    {
        int QM(int x, double m) { var (q, s) = Quantize(m); return QuantizationUtil.MultiplyByQuantizedMultiplier(x, q, s); }
        Assert.Equal(0, QM(0, 0.1));
        Assert.Equal(0, QM(1, 0));
        Assert.Equal(10, QM(10000, 0.00097656));
        Assert.Equal(-10, QM(-10000, 0.00097656));
        Assert.Equal(-21475, QM(int.MinValue, 0.00001));
        Assert.Equal(21475, QM(int.MaxValue, 0.00001));
        Assert.Equal(-10, QM(10000, -0.00097656));
        Assert.Equal(10, QM(-10000, -0.00097656));
        Assert.Equal(21475, QM(int.MinValue, -0.00001));
        Assert.Equal(-21475, QM(int.MaxValue, -0.00001));
        int x = int.MaxValue, qm = int.MaxValue, shift = -3;
        int expected = (int)QuantizationUtil.TfLiteRound((long)x * qm / (double)(1L << (31 - shift)));
        Assert.Equal(expected, QuantizationUtil.MultiplyByQuantizedMultiplier(x, qm, shift));
        Assert.Equal(-expected, QuantizationUtil.MultiplyByQuantizedMultiplier(-x, qm, shift));
    }

    [Fact]
    public void MultiplyByQuantizedMultiplierInt64()
    {
        int QM(long x, double m) { var (q, s) = Quantize(m); return QuantizationUtil.MultiplyByQuantizedMultiplier(x, q, s); }
        Assert.Equal(0, QM(0, 0.1));
        Assert.Equal(0, QM(1, 0));
        Assert.Equal(10, QM(10000, 0.00097656));
        Assert.Equal(-10, QM(-10000, 0.00097656));
        Assert.Equal(-1407385600, QM(-(1L << 47), 0.00001));
        Assert.Equal(1407385600, QM((1L << 47) - 1, 0.00001));
        long xx = (1L << 47) - 1;
        Assert.Equal(65534, QuantizationUtil.MultiplyByQuantizedMultiplier(xx, int.MaxValue, -31));
        Assert.Equal(-65534, QuantizationUtil.MultiplyByQuantizedMultiplier(-xx, int.MaxValue, -31));
    }

    [Fact]
    public void CalculateInputRadius()
    {
        Assert.Equal(15, QuantizationUtil.CalculateInputRadius(4, 27));
        Assert.Equal(14, QuantizationUtil.CalculateInputRadius(3, 27));
        Assert.Equal(7, QuantizationUtil.CalculateInputRadius(3, 28));
        Assert.Equal(503316480, QuantizationUtil.CalculateInputRadius(4, 2));
    }

    [Fact]
    public void FrexpMatchesDefinition()
    {
        foreach (double d in new[] { 1.0, 0.5, 3.75, 1e-300, 4.9e-324, 123456.789, -0.3 })
        {
            double m = QuantizationUtil.Frexp(d, out int e);
            Assert.Equal(d, Math.ScaleB(m, e));
            Assert.True(Math.Abs(m) >= 0.5 && Math.Abs(m) < 1.0);
        }
    }
}

public class MathUtilTests
{
    [Theory]
    [InlineData(0.0)]
    [InlineData(0.1)]
    [InlineData(0.5)]
    [InlineData(1.0)]
    [InlineData(1.7)]
    [InlineData(2.5)]
    [InlineData(4.0)]
    [InlineData(-0.3)]
    [InlineData(-1.1)]
    [InlineData(-3.0)]
    [InlineData(-7.0)]
    public void ErfErfcAreAccurate(double x)
    {
        // Reference values via high-precision series/continued fraction would be ideal; check
        // the identity erf + erfc == 1 and known symmetry instead.
        Assert.Equal(1.0, MathUtil.Erf(x) + MathUtil.Erfc(x), 14);
        Assert.Equal(-MathUtil.Erf(x), MathUtil.Erf(-x), 15);
    }

    [Fact]
    public void ErfKnownValues()
    {
        Assert.Equal(0.8427007929497149, MathUtil.Erf(1.0), 15);
        Assert.Equal(0.9953222650189527, MathUtil.Erf(2.0), 15);
        Assert.Equal(4.677734981047266e-3, MathUtil.Erfc(2.0), 15);
        Assert.True(Math.Abs(1.5374597944280349e-12 - MathUtil.Erfc(5.0)) < 1e-26);
    }
}

public class VectorMathTests
{
    [Fact]
    public void VectorErfMatchesScalar()
    {
        double maxErr = 0;
        int vl = System.Numerics.Vector<float>.Count;
        var buf = new float[vl];
        for (float x = -6f; x <= 6f; x += 0.001f)
        {
            var v = VectorMath.Erf(new System.Numerics.Vector<float>(x));
            maxErr = Math.Max(maxErr, Math.Abs(v[0] - MathUtil.Erf((double)x)));
        }
        Assert.True(maxErr < 1e-6, $"max erf error {maxErr}");
    }

    [Fact]
    public void VectorTanhMatchesScalar()
    {
        double maxErr = 0;
        for (float x = -12f; x <= 12f; x += 0.001f)
        {
            var v = VectorMath.Tanh(new System.Numerics.Vector<float>(x));
            maxErr = Math.Max(maxErr, Math.Abs(v[0] - Math.Tanh(x)));
        }
        Assert.True(maxErr < 1e-6, $"max tanh error {maxErr}");
    }
}

public class FixedPointTests
{
    [Fact]
    public void PreprocessSoftmaxScalingMatchesUpstream()
    {
        (int, int) Q(double beta, double scale, int bits) { FixedPoint.PreprocessSoftmaxScaling(beta, scale, bits, out int q, out int s); return (q, s); }
        Assert.Equal((2147483647, 31), Q(1.0, 16.0, 4));
        Assert.Equal((1073741824, 31), Q(1.0, 8.0, 4));
        Assert.Equal((2147483647, 31), Q(2.0, 16.0, 5));
        Assert.Equal((1073741824, 31), Q(2.0, 8.0, 5));
    }

    [Fact]
    public void ExpOnNegativeValuesIsAccurate()
    {
        for (int bits = 1; bits <= 6; bits++)
        {
            double scale = Math.Pow(2, 31 - bits);
            for (double x = -Math.Min(30, Math.Pow(2, bits) - 0.01); x <= 0; x += 0.01)
            {
                int raw = (int)Math.Round(x * scale);
                double got = FixedPoint.ExpOnNegativeValues(raw, bits) / Math.Pow(2, 31);
                Assert.True(Math.Abs(got - Math.Exp(raw / scale)) < 2e-6, $"bits={bits} x={x}: {got} vs {Math.Exp(x)}");
            }
        }
    }

    [Fact]
    public void LogisticTanhAreAccurate()
    {
        double scale = Math.Pow(2, 27); // Q4.27
        for (double x = -7.9; x <= 7.9; x += 0.013)
        {
            int raw = (int)Math.Round(x * scale);
            double lg = FixedPoint.Logistic(raw, 4) / Math.Pow(2, 31);
            double th = FixedPoint.Tanh(raw, 4) / Math.Pow(2, 31);
            double xr = raw / scale;
            Assert.True(Math.Abs(lg - 1 / (1 + Math.Exp(-xr))) < 2e-6, $"logistic {x}: {lg}");
            Assert.True(Math.Abs(th - Math.Tanh(xr)) < 4e-6, $"tanh {x}: {th}");
        }
    }

    [Fact]
    public void GetReciprocalIsAccurate()
    {
        foreach (double v in new[] { 1.0, 1.25, 3.7, 100.0, 1000.5 })
        {
            int raw = (int)(v * (1 << 19)); // Q12.19
            int r = FixedPoint.GetReciprocal(raw, 12, out int bitsOver);
            double recip = r / Math.Pow(2, 31) / Math.Pow(2, bitsOver);
            Assert.True(Math.Abs(recip - 1.0 / v) / (1.0 / v) < 1e-6, $"{v}: {recip}");
        }
    }
}

public class RequantizeTests
{
    [Fact]
    public void VectorRequantizeIsBitExact()
    {
        if (!LiteRT.Runtime.Kernels.Internal.Optimized.Requantize.IsSupported) return;
        var rng = new Random(7);
        int[] xs = new int[16], ms = new int[16], ls = new int[16], rs = new int[16], sh = new int[16];
        for (int iter = 0; iter < 200000; iter++)
        {
            for (int i = 0; i < 16; i++)
            {
                double real = Math.Exp(rng.NextDouble() * 30 - 25); // ~1e-11 .. ~150
                QuantizationUtil.QuantizeMultiplier(real, out ms[i], out sh[i]);
                if (sh[i] > 7) sh[i] = 7;
                int range = sh[i] > 0 ? (int.MaxValue >> sh[i]) : int.MaxValue;
                xs[i] = iter % 7 == 0 ? (rng.Next(2) == 0 ? -range : range) : (int)(rng.NextInt64(-(long)range, (long)range + 1));
            }
            LiteRT.Runtime.Kernels.Internal.Optimized.Requantize.SplitShifts(sh, ls, rs);
            var v = LiteRT.Runtime.Kernels.Internal.Optimized.Requantize.Apply(
                System.Runtime.Intrinsics.Vector512.Create(xs), System.Runtime.Intrinsics.Vector512.Create(ms),
                System.Runtime.Intrinsics.Vector512.Create(ls), System.Runtime.Intrinsics.Vector512.Create(rs));
            var q = LiteRT.Runtime.Kernels.Internal.Optimized.Requantize.Prepare(
                System.Runtime.Intrinsics.Vector512.Create(ms), System.Runtime.Intrinsics.Vector512.Create(ls),
                System.Runtime.Intrinsics.Vector512.Create(rs));
            var v2 = LiteRT.Runtime.Kernels.Internal.Optimized.Requantize.Apply(System.Runtime.Intrinsics.Vector512.Create(xs), in q);
            for (int i = 0; i < 16; i++)
            {
                int expected = QuantizationUtil.MultiplyByQuantizedMultiplier(xs[i], ms[i], sh[i]);
                Assert.Equal(expected, v[i]);
                Assert.Equal(expected, v2[i]);
            }
        }
    }
}
