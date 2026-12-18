// Unit tests ported from tflite/simple_memory_arena_test.cc and
// tflite/kernels/internal/quantization_util_test.cc.
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Memory;
using Xunit;

namespace LiteRT.Tests;

public class SimpleMemoryArenaTests
{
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
