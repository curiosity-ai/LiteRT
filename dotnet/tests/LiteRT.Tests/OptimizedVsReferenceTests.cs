// Randomized checks that optimized (SIMD) helpers equal their scalar reference formulas exactly.
using System.Runtime.InteropServices;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Ops;
using Xunit;

namespace LiteRT.Tests;

public unsafe class OptimizedVsReferenceTests
{
    private static int RoundAway(float v) => (int)MathF.Round(v, MidpointRounding.AwayFromZero);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void HybridQuantizeRowMatchesScalarFormula(bool asymmetric)
    {
        var rng = new Random(42);
        for (int iter = 0; iter < 300; iter++)
        {
            int n = 1 + rng.Next(300);
            var v = new float[n];
            float scale = (float)Math.Pow(10, rng.Next(-3, 3));
            for (int i = 0; i < n; i++) v[i] = (float)(rng.NextDouble() * 2 - (asymmetric ? 0.3 : 1)) * scale;
            // Exact ties and values next to them.
            if (n > 4) { v[1] = v[0] * 0.5f; v[2] = -v[1]; v[3] = BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits(v[1]) + 1); }
            var got = new byte[n + 4];
            fixed (float* vp = v)
            fixed (byte* gp = got)
            {
                HybridUtil.QuantizeRow(vp, n, gp, n + 4, asymmetric, out float sf, out int off);
                float inv = asymmetric ? 1.0f / sf : 0;
                float mn = v.Min(), mx = v.Max();
                if (!asymmetric)
                {
                    float range = MathF.Max(MathF.Abs(mn), MathF.Abs(mx));
                    inv = 127 / range;
                }
                for (int i = 0; i < n; i++)
                {
                    int q = asymmetric ? Math.Clamp(RoundAway(off + v[i] * inv), -128, 127) : Math.Clamp(RoundAway(v[i] * inv), -127, 127);
                    Assert.Equal(q + 128, got[i]);
                }
                for (int i = n; i < n + 4; i++) Assert.Equal(0, got[i]);
            }
        }
    }

    private static TfLiteTensor NewTensor(TfLiteType type, int[] dims, int elemSize)
    {
        long n = 1;
        foreach (int d in dims) n *= d;
        var t = new TfLiteTensor { Type = type, Dims = dims, Bytes = n * elemSize };
        t.Data = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(t.Bytes, 1), 64);
        return t;
    }

    [Theory]
    [InlineData(7, 7, 32, 2, 1)]
    [InlineData(5, 5, 11, 1, 1)]
    [InlineData(3, 3, 22, 1, 2)]
    [InlineData(7, 7, 11, 1, 1)]
    [InlineData(1, 4, 17, 1, 1)]
    public void HybridDepthwiseVectorMatchesReference(int fh, int fw, int c, int stride, int dilation)
    {
        var rng = new Random(fh * 1000 + c);
        int h = 19, w = 23;
        var input = NewTensor(TfLiteType.Float32, [1, h, w, c], 4);
        var filter = NewTensor(TfLiteType.Int8, [1, fh, fw, c], 1);
        var bias = NewTensor(TfLiteType.Float32, [c], 4);
        var scales = new float[c];
        for (int i = 0; i < c; i++) scales[i] = (float)(0.001 + rng.NextDouble() * 0.05);
        filter.Quantization = new TfLiteQuantization
        {
            Type = TfLiteQuantizationType.AffineQuantization,
            Params = new TfLiteAffineQuantization { Scale = scales, ZeroPoint = new int[c], QuantizedDimension = 3 },
        };
        for (int i = 0; i < h * w * c; i++) ((float*)input.Data)[i] = (float)(rng.NextDouble() * 3 - 0.7);
        for (int i = 0; i < fh * fw * c; i++) ((sbyte*)filter.Data)[i] = (sbyte)rng.Next(-127, 128);
        for (int i = 0; i < c; i++) ((float*)bias.Data)[i] = (float)(rng.NextDouble() - 0.5);
        var p = new TfLiteDepthwiseConvParams
        {
            Padding = TfLitePadding.Same, StrideHeight = stride, StrideWidth = stride, DepthMultiplier = 1,
            Activation = TfLiteFusedActivation.None, DilationHeightFactor = dilation, DilationWidthFactor = dilation,
        };
        var pad = PaddingUtil.ComputePaddingHeightWidth(stride, stride, dilation, dilation, h, w, fh, fw, TfLitePadding.Same,
            out int outH, out int outW);
        var outVec = NewTensor(TfLiteType.Float32, [1, outH, outW, c], 4);
        var outRef = NewTensor(TfLiteType.Float32, [1, outH, outW, c], 4);
        HybridDepthwise.Prepare(filter);
        HybridDepthwise.Eval(p, pad, 1, input, filter, bias, outVec, new HybridDepthwise.Data());
        HybridDepthwise.ForceReference = true;
        try { HybridDepthwise.Eval(p, pad, 1, input, filter, bias, outRef, new HybridDepthwise.Data()); }
        finally { HybridDepthwise.ForceReference = false; }
        var a = new ReadOnlySpan<float>(outVec.Data, outH * outW * c);
        var b = new ReadOnlySpan<float>(outRef.Data, outH * outW * c);
        // Integer sums are identical; the float epilogue may differ by rounding order only.
        for (int i = 0; i < a.Length; i++) Assert.True(MathF.Abs(a[i] - b[i]) <= 1e-5f * MathF.Max(1, MathF.Abs(b[i])), $"{i}: {a[i]} vs {b[i]}");
        foreach (var t in new[] { input, filter, bias, outVec, outRef }) NativeMemory.AlignedFree(t.Data);
    }
}
