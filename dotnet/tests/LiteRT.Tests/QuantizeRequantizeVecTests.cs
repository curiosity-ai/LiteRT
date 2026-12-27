// QUANTIZE's vectorized integer requantization (QuantizeKernel.RequantizeVec) == its scalar loop, bit for bit: the
// reference MultiplyByQuantizedMultiplier and optimized_ops::Requantize's NEON rounding, every input / output type.
using System.Runtime.InteropServices;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Ops;
using Xunit;

namespace LiteRT.Tests;

public unsafe class QuantizeRequantizeVecTests
{
    private static TfLiteTensor NewTensor(TfLiteType type, long n)
    {
        int es = type == TfLiteType.Int16 ? 2 : 1;
        var t = new TfLiteTensor { Type = type, Dims = [(int)n], Bytes = n * es };
        t.Data = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(t.Bytes, 1), 64);
        return t;
    }

    [Theory]
    [InlineData(TfLiteType.Int8, TfLiteType.Int8)]
    [InlineData(TfLiteType.UInt8, TfLiteType.Int8)]
    [InlineData(TfLiteType.Int8, TfLiteType.UInt8)]
    [InlineData(TfLiteType.Int16, TfLiteType.Int8)]
    [InlineData(TfLiteType.Int8, TfLiteType.Int16)]
    [InlineData(TfLiteType.Int16, TfLiteType.Int16)]
    public void RequantizeVecMatchesScalar(TfLiteType inType, TfLiteType outType)
    {
        var rng = new Random((int)inType * 31 + (int)outType);
        const int n = 16 * 97 + 5;
        var input = NewTensor(inType, n);
        var vec = NewTensor(outType, n);
        try
        {
            var (inMin, inMax) = QuantRange.Of(inType);
            var (min, max) = QuantRange.Of(outType);
            for (int i = 0; i < n; i++) QuantizeKernel.Store(input, i, rng.Next(inMin, inMax + 1));
            // Ratios with exact ties (powers of two, 1/3 · 2^k), small and large ones.
            foreach (double ratio in new[] { 0.5, 0.25, 1.0 / 3, 0.0078125, 2.0, 3.75, 100.0, 0.17, 1.0 / 1024, 1.0 / (1 << 20) })
            foreach (bool neon in new[] { false, true })
            {
                QuantizationUtil.QuantizeMultiplier(ratio, out int mult, out int shift);
                int inZp = rng.Next(-20, 20) + (inType == TfLiteType.UInt8 ? 128 : 0);
                int zp = rng.Next(-10, 10) + (outType == TfLiteType.UInt8 ? 128 : 0);
                long done = QuantizeKernel.RequantizeVec(input, vec, n, neon, inZp, mult, shift, zp, min, max);
                for (long i = 0; i < done; i++)
                {
                    int x = QuantizeKernel.Load(input, i) - inZp;
                    int want = Math.Clamp((neon ? QuantMean.MultiplyByQuantizedMultiplierNeon(x, mult, shift)
                        : QuantizationUtil.MultiplyByQuantizedMultiplier(x, mult, shift)) + zp, min, max);
                    Assert.True(want == QuantizeKernel.Load(vec, i), $"ratio {ratio} neon {neon} [{i}] x={x}: {QuantizeKernel.Load(vec, i)} vs {want}");
                }
                Assert.True(done == 0 || done == n / 16 * 16);
            }
        }
        finally
        {
            NativeMemory.AlignedFree(input.Data);
            NativeMemory.AlignedFree(vec.Data);
        }
    }
}
