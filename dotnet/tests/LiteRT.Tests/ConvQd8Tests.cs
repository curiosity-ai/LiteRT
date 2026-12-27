// Randomized check of the dynamically quantized CONV_2D in XNNPACK's arithmetic (ConvQd8): the im2col + int8 GEMM
// path (the fully connected rewrite of 1x1 convolutions, the depthwise loop for one channel per group) equals a direct scalar loop of XNNPACK's formula.
using System.Runtime.InteropServices;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Ops;
using Xunit;

namespace LiteRT.Tests;

public unsafe class ConvQd8Tests
{
    private static TfLiteTensor NewTensor(TfLiteType type, int[] dims, int elemSize)
    {
        long n = 1;
        foreach (int d in dims) n *= d;
        var t = new TfLiteTensor { Type = type, Dims = dims, Bytes = n * elemSize, AllocationType = TfLiteAllocationType.MmapRo };
        t.Data = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(t.Bytes, 1), 64);
        return t;
    }

    /// <summary>XNNPACK's qd8 convolution written out: per-image (or, for the fully connected rewrite, per-pixel)
    /// quantization, Σ (q − zp)·w over the in-image taps, fma(float(Σ) · inv_scale, scale, bias) (mul + add on x86 without AVX2;
    /// AArch64: see <see cref="Qd8.ArmMr4"/>), clamp.</summary>
    private static void Reference(float* x, int batches, int h, int w, int c, sbyte* filt, float[] scales, float* bias, int oc,
        int fh, int fw, int fc, TfLiteConvParams p, TfLitePaddingValues pad, int oh, int ow, bool perPixel, float* y)
    {
        KernelUtil.CalculateActivationRange(p.Activation, out float min, out float max);
        int groups = c / fc, cg = oc / groups;
        int image = h * w * c;
        var q = new int[image];
        var zps = new int[image];
        var invs = new float[image];
        for (int b = 0; b < batches; b++)
        {
            float* xb = x + (long)b * image;
            int units = perPixel ? c : image;
            for (int u0 = 0; u0 < image; u0 += units)
            {
                float mn = float.PositiveInfinity, mx = float.NegativeInfinity;
                for (int i = u0; i < u0 + units; i++) { mn = MathF.Min(mn, xb[i]); mx = MathF.Max(mx, xb[i]); }
                Qd8.QuantizationParams(mn, mx, out float scale, out int zp, out float inv);
                for (int i = u0; i < u0 + units; i++)
                {
                    float v = MathF.Min(MathF.Max(xb[i] * scale, -128 - zp), 127 - zp);
                    q[i] = (int)MathF.Round(v, MidpointRounding.ToEven) + zp;
                    zps[i] = zp;
                    invs[i] = inv;
                }
            }
            for (int oy = 0; oy < oh; oy++)
                for (int ox = 0; ox < ow; ox++)
                    for (int o = 0; o < oc; o++)
                    {
                        int g = o / cg, acc = 0;
                        for (int ky = 0; ky < fh; ky++)
                            for (int kx = 0; kx < fw; kx++)
                            {
                                int iy = oy * p.StrideHeight - pad.Height + ky * p.DilationHeightFactor;
                                int ix = ox * p.StrideWidth - pad.Width + kx * p.DilationWidthFactor;
                                if ((uint)iy >= (uint)h || (uint)ix >= (uint)w) continue;
                                for (int ic = 0; ic < fc; ic++)
                                {
                                    int i = (iy * w + ix) * c + g * fc + ic;
                                    acc += (q[i] - zps[i]) * filt[((o * fh + ky) * fw + kx) * fc + ic];
                                }
                            }
                        float invScale = invs[perPixel ? (oy * w + ox) * c : 0];
                        float t = (float)acc * invScale; // XNNPACK's epilogue: fused except on x86 without AVX2
                        float r = Qd8.FusedEpilogue ? MathF.FusedMultiplyAdd(t, scales[o], bias[o]) : t * scales[o] + bias[o];
                        // AArch64: the 4x16c4 asm kernels (mr 4: more than one pixel per image, or batch pixels for the
                        // fully connected rewrite) scale by filter_scale · inv_scale and add the bias separately.
                        if (Qd8.ArmMr4(perPixel ? (long)batches * oh * ow : (long)oh * ow)) r = (float)acc * (scales[o] * invScale) + bias[o];
                        y[(((long)b * oh + oy) * ow + ox) * oc + o] = MathF.Min(MathF.Max(r, min), max);
                    }
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void MatchesScalarReference(int threads)
    {
        var rng = new Random(91 + threads);
        using var cpu = new CpuBackendContext { MaxNumThreads = threads };
        using var sg = new Subgraph(new DefaultErrorReporter(), [], cpu, 0);
        for (int iter = 0; iter < 45; iter++)
        {
            int batches = 1 + rng.Next(2), h = 3 + rng.Next(10), w = 3 + rng.Next(10);
            int groups = rng.Next(4) == 0 ? 2 : 1;
            int fc = 1 + rng.Next(iter % 3 == 0 ? 40 : 12), c = fc * groups;
            int oc = groups * (1 + rng.Next(20));
            bool pointwise = rng.Next(3) == 0;
            int fh = pointwise ? 1 : 1 + rng.Next(5), fw = pointwise ? 1 : 1 + rng.Next(5);
            if (iter >= 30)
            {
                // One input and one output channel per group (ConvNeXt's 7x7 depthwise as CONV_2D): the
                // channel-vectorized depthwise path, channel tails, and (large ones) split across threads.
                c = oc = groups = 1 + rng.Next(iter % 2 == 0 ? 20 : 100);
                fc = 1;
                pointwise = false;
                fh = 1 + rng.Next(7);
                fw = 1 + rng.Next(7);
                h = 6 + rng.Next(14);
                w = 6 + rng.Next(14);
            }
            var p = new TfLiteConvParams
            {
                Padding = rng.Next(2) == 0 ? TfLitePadding.Same : TfLitePadding.Valid,
                StrideHeight = pointwise && rng.Next(2) == 0 ? 1 : 1 + rng.Next(2), StrideWidth = 1 + rng.Next(2),
                DilationHeightFactor = 1 + rng.Next(2), DilationWidthFactor = iter >= 30 ? 1 + rng.Next(2) : 1,
                Activation = (TfLiteFusedActivation)rng.Next(4),
            };
            if (pointwise && rng.Next(2) == 0) p.StrideWidth = p.StrideHeight = 1;
            var pad = PaddingUtil.ComputePaddingHeightWidth(p.StrideHeight, p.StrideWidth, p.DilationHeightFactor, p.DilationWidthFactor,
                h, w, fh, fw, p.Padding, out int oh, out int ow);
            if (oh <= 0 || ow <= 0) continue;
            var input = NewTensor(TfLiteType.Float32, [batches, h, w, c], 4);
            var filter = NewTensor(TfLiteType.Int8, [oc, fh, fw, fc], 1);
            var bias = NewTensor(TfLiteType.Float32, [oc], 4);
            var scales = new float[oc];
            for (int i = 0; i < oc; i++) scales[i] = (float)(0.001 + rng.NextDouble() * 0.01);
            filter.Quantization = new TfLiteQuantization
            {
                Type = TfLiteQuantizationType.AffineQuantization,
                Params = new TfLiteAffineQuantization { Scale = scales, ZeroPoint = new int[oc], QuantizedDimension = 0 },
            };
            float off = (float)(rng.NextDouble() - 0.3);
            for (long i = 0; i < input.Bytes / 4; i++) ((float*)input.Data)[i] = (float)(rng.NextDouble() * 4 - 2) + off;
            for (long i = 0; i < filter.Bytes; i++) ((sbyte*)filter.Data)[i] = (sbyte)rng.Next(-127, 128);
            for (int i = 0; i < oc; i++) ((float*)bias.Data)[i] = (float)(rng.NextDouble() - 0.5);
            var output = NewTensor(TfLiteType.Float32, [batches, oh, ow, oc], 4);
            var expected = new float[batches * oh * ow * oc];
            fixed (float* e = expected)
                Reference((float*)input.Data, batches, h, w, c, (sbyte*)filter.Data, scales, (float*)bias.Data, oc, fh, fw, fc, p, pad,
                    oh, ow, ConvQd8.IsFullyConnected(p, filter, groups), e);
            using (var d = new ConvQd8.Data())
            {
                ConvQd8.Prepare(p, filter, groups, d);
                ConvQd8.Eval(sg.Context, p, pad, input, filter, bias, output, d);
            }
            var got = new ReadOnlySpan<float>(output.Data, expected.Length).ToArray();
            for (int i = 0; i < got.Length; i++)
                Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(got[i]),
                    $"iter {iter} ({batches}x{h}x{w}x{c} -> {oc}, {fh}x{fw}, groups {groups}): [{i}] expected {expected[i]:R}, got {got[i]:R}");
            foreach (var t in new[] { input, filter, bias, output }) NativeMemory.AlignedFree(t.Data);
        }
    }
}
