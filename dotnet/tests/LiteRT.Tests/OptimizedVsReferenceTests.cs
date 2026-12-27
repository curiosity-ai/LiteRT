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
    public void HybridQuantizeRowPortableMatchesScalarFormula(bool asymmetric)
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
                HybridUtil.QuantizeRowPortable(vp, n, gp, n + 4, asymmetric, out float sf, out int off);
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

    /// <summary>
    /// Exact-mode float DEPTHWISE_CONV_2D (multiplier 1) == optimized_ops::DepthwiseConv's per-output order, bit for
    /// bit: the bias, then each in-image tap (filter_y, then filter_x) as acc + input · filter, then the clamp. Image
    /// edges with taps outside the row, groups of four outputs and the overlapping channel tail.
    /// </summary>
    [Theory]
    [InlineData(5, 7, 176, 1, 1, 1)]
    [InlineData(3, 7, 176, 1, 1, 4)]
    [InlineData(5, 14, 88, 1, 1, 1)]
    [InlineData(3, 14, 88, 1, 1, 1)]
    [InlineData(5, 14, 22, 2, 1, 1)]
    [InlineData(7, 9, 44, 2, 1, 4)]
    [InlineData(3, 10, 16, 1, 2, 1)]
    [InlineData(7, 6, 32, 1, 1, 1)]
    [InlineData(3, 5, 11, 1, 1, 1)]
    public void ExactFloatDepthwiseMatchesUpstreamOrder(int k, int hw, int c, int stride, int dilation, int threads)
    {
        var rng = new Random(k * 100 + hw * 7 + c);
        var input = NewTensor(TfLiteType.Float32, [1, hw, hw + 1, c], 4);
        var filter = NewTensor(TfLiteType.Float32, [1, k, k, c], 4);
        var bias = NewTensor(TfLiteType.Float32, [c], 4);
        float* x = (float*)input.Data, f = (float*)filter.Data, b = (float*)bias.Data;
        for (int i = 0; i < hw * (hw + 1) * c; i++) x[i] = (float)(rng.NextDouble() * 4 - 2);
        for (int i = 0; i < k * k * c; i++) f[i] = (float)(rng.NextDouble() - 0.5);
        for (int i = 0; i < c; i++) b[i] = (float)(rng.NextDouble() - 0.5);
        var p = new TfLiteDepthwiseConvParams
        {
            Padding = TfLitePadding.Same, StrideHeight = stride, StrideWidth = stride, DepthMultiplier = 1,
            Activation = TfLiteFusedActivation.Relu6, DilationHeightFactor = dilation, DilationWidthFactor = dilation,
        };
        int inH = hw, inW = hw + 1;
        var pad = PaddingUtil.ComputePaddingHeightWidth(stride, stride, dilation, dilation, inH, inW, k, k, TfLitePadding.Same,
            out int outH, out int outW);
        var output = NewTensor(TfLiteType.Float32, [1, outH, outW, c], 4);
        using (var ctx = new CpuBackendContext { MaxNumThreads = threads, ExactRequantization = true })
            DepthwiseConvKernel.DepthwiseConvFloat(input, filter, bias, output, p, pad, 1, 0f, 6f, ctx);
        float* o = (float*)output.Data;
        for (int oy = 0; oy < outH; oy++)
            for (int ox = 0; ox < outW; ox++)
                for (int ch = 0; ch < c; ch++)
                {
                    float acc = b[ch];
                    for (int ky = 0; ky < k; ky++)
                    {
                        int iy = oy * stride - pad.Height + dilation * ky;
                        if ((uint)iy >= (uint)inH) continue;
                        for (int kx = 0; kx < k; kx++)
                        {
                            int ix = ox * stride - pad.Width + dilation * kx;
                            if ((uint)ix >= (uint)inW) continue;
                            acc += x[((long)iy * inW + ix) * c + ch] * f[(ky * k + kx) * c + ch];
                        }
                    }
                    float want = MathF.Max(0f, MathF.Min(6f, acc));
                    float got = o[((long)oy * outW + ox) * c + ch];
                    Assert.True(BitConverter.SingleToInt32Bits(want) == BitConverter.SingleToInt32Bits(got), $"({oy}, {ox}, {ch}): {want} vs {got}");
                }
        foreach (var t in new[] { input, filter, bias, output }) NativeMemory.AlignedFree(t.Data);
    }

    /// <summary>Grouped hybrid CONV_2D with one channel per group on the depthwise kernel == reference loop, bit for bit.</summary>
    [Theory]
    [InlineData(7, 7, 96, 1, 1, 1)]
    [InlineData(3, 3, 40, 2, 1, 4)]
    [InlineData(5, 5, 17, 1, 2, 4)]
    public void HybridGroupedConvDepthwiseMatchesReference(int fh, int fw, int c, int stride, int dilation, int threads)
    {
        if (!System.Runtime.Intrinsics.X86.Avx512BW.IsSupported) return;
        var rng = new Random(fh * 100 + c);
        int h = 13, w = 21;
        var input = NewTensor(TfLiteType.Float32, [1, h, w, c], 4);
        var filter = NewTensor(TfLiteType.Int8, [c, fh, fw, 1], 1);
        var bias = NewTensor(TfLiteType.Float32, [c], 4);
        var scales = new float[c];
        for (int i = 0; i < c; i++) scales[i] = (float)(0.001 + rng.NextDouble() * 0.05);
        filter.Quantization = new TfLiteQuantization
        {
            Type = TfLiteQuantizationType.AffineQuantization,
            Params = new TfLiteAffineQuantization { Scale = scales, ZeroPoint = new int[c], QuantizedDimension = 0 },
        };
        for (int i = 0; i < h * w * c; i++) ((float*)input.Data)[i] = (float)(rng.NextDouble() * 4 - 1.5);
        for (int i = 0; i < fh * fw * c; i++) ((sbyte*)filter.Data)[i] = (sbyte)rng.Next(-127, 128);
        for (int i = 0; i < c; i++) ((float*)bias.Data)[i] = (float)(rng.NextDouble() - 0.5);
        var p = new TfLiteConvParams
        {
            Padding = TfLitePadding.Same, StrideHeight = stride, StrideWidth = stride,
            DilationHeightFactor = dilation, DilationWidthFactor = dilation, Activation = TfLiteFusedActivation.Relu6,
        };
        var pad = PaddingUtil.ComputePaddingHeightWidth(stride, stride, dilation, dilation, h, w, fh, fw, TfLitePadding.Same,
            out int outH, out int outW);
        var outVec = NewTensor(TfLiteType.Float32, [1, outH, outW, c], 4);
        var outRef = NewTensor(TfLiteType.Float32, [1, outH, outW, c], 4);
        using var cpu = new CpuBackendContext { MaxNumThreads = threads };
        using var sg = new Subgraph(new DefaultErrorReporter(), [], cpu, 0);
        using (var d = new HybridConv.Data())
        {
            HybridConv.Prepare(filter, c, d);
            HybridConv.Eval(sg.Context, p, pad, input, filter, bias, outVec, d);
        }
        HybridConv.ForceGroupedReference = true;
        try
        {
            using var d = new HybridConv.Data();
            HybridConv.Prepare(filter, c, d);
            HybridConv.Eval(sg.Context, p, pad, input, filter, bias, outRef, d);
        }
        finally { HybridConv.ForceGroupedReference = false; }
        Assert.Equal(new ReadOnlySpan<float>(outRef.Data, outH * outW * c).ToArray(), new ReadOnlySpan<float>(outVec.Data, outH * outW * c).ToArray());
        foreach (var t in new[] { input, filter, bias, outVec, outRef }) NativeMemory.AlignedFree(t.Data);
    }

    [Theory]
    [InlineData(7, 7, 32, 2, 1)]
    [InlineData(5, 5, 11, 1, 1)]
    [InlineData(3, 3, 22, 1, 2)]
    [InlineData(7, 7, 11, 1, 1)]
    [InlineData(1, 4, 17, 1, 1)]
    [InlineData(5, 5, 37, 2, 1, 12, 12)]
    [InlineData(7, 7, 37, 1, 1, 6, 6)]
    public void HybridDepthwiseVectorMatchesReference(int fh, int fw, int c, int stride, int dilation, int h = 37, int w = 23)
    {
        var rng = new Random(fh * 1000 + c);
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
        // Threaded (row split for the passes and the taps): the same floats as one thread.
        var outVec4 = NewTensor(TfLiteType.Float32, [1, outH, outW, c], 4);
        using (var ctx = new CpuBackendContext { MaxNumThreads = 4 })
            HybridDepthwise.Eval(p, pad, 1, input, filter, bias, outVec4, new HybridDepthwise.Data(), ctx);
        Assert.Equal(new ReadOnlySpan<float>(outVec.Data, outH * outW * c).ToArray(), new ReadOnlySpan<float>(outVec4.Data, outH * outW * c).ToArray());
        NativeMemory.AlignedFree(outVec4.Data);
        HybridDepthwise.ForceReference = true;
        try { HybridDepthwise.Eval(p, pad, 1, input, filter, bias, outRef, new HybridDepthwise.Data()); }
        finally { HybridDepthwise.ForceReference = false; }
        var a = new ReadOnlySpan<float>(outVec.Data, outH * outW * c);
        var b = new ReadOnlySpan<float>(outRef.Data, outH * outW * c);
        // Integer sums are identical and both epilogues use upstream's per-channel float order (ChannelScaleFirstEnd).
        for (int i = 0; i < a.Length; i++) Assert.True(BitConverter.SingleToInt32Bits(a[i]) == BitConverter.SingleToInt32Bits(b[i]), $"{i}: {a[i]} vs {b[i]}");
        foreach (var t in new[] { input, filter, bias, outVec, outRef }) NativeMemory.AlignedFree(t.Data);
    }

    [Theory]
    [InlineData(3, 3, 32, 1, 1, 1)]
    [InlineData(3, 3, 144, 2, 1, 1)]
    [InlineData(3, 3, 22, 1, 2, 1)]
    [InlineData(5, 5, 40, 2, 1, 4)]
    [InlineData(7, 7, 11, 1, 1, 4)]
    [InlineData(1, 4, 17, 1, 1, 1)]
    [InlineData(2, 2, 48, 2, 1, 2)]
    [InlineData(3, 3, 7, 3, 3, 1)]
    [InlineData(3, 3, 256, 1, 1, 4)] // few rows, many channels: tasks split the channel blocks
    [InlineData(3, 3, 100, 2, 1, 4)]
    // 32-channel row building (+ a 16-channel remainder), split channel blocks, uint8, extreme inputs.
    [InlineData(3, 3, 96, 1, 1, 1)]
    [InlineData(3, 3, 80, 1, 1, 4)]
    [InlineData(5, 5, 240, 1, 1, 4)]
    [InlineData(3, 3, 48, 2, 2, 1)]
    [InlineData(5, 5, 64, 1, 2, 2)]
    [InlineData(3, 3, 48, 1, 1, 1, true)]
    [InlineData(5, 5, 37, 2, 1, 2, true)]
    [InlineData(3, 3, 64, 2, 1, 1, false, true)]
    [InlineData(3, 3, 64, 1, 1, 1, true, true)]
    public void Int8DepthwisePairedMatchesReference(int fh, int fw, int c, int stride, int dilation, int threads, bool u8 = false,
        bool extremes = false)
    {
        if (!QuantDepthwise.PairedSupported) return;
        var rng = new Random(fh * 1000 + c * 7 + stride + (u8 ? 1 : 0) + (extremes ? 2 : 0));
        var qt = u8 ? TfLiteType.UInt8 : TfLiteType.Int8;
        // Exact (fixed-point) and fp32 requantization: the paired kernel must match the scalar path in both modes, with
        // the native vpdpwssd row kernel (where available) and the managed accumulation loops.
        foreach (bool managedRows in new[] { false, true })
        foreach (bool fast in new[] { false, true })
        foreach (var padding in new[] { TfLitePadding.Same, TfLitePadding.Valid })
        {
            QuantDepthwise.DisableNativeRows = managedRows;
            int h = 17 + stride, w = 21, batches = 2;
            var input = NewTensor(qt, [batches, h, w, c], 1);
            var filter = NewTensor(qt, [1, fh, fw, c], 1);
            var bias = NewTensor(TfLiteType.Int32, [c], 4);
            filter.AllocationType = TfLiteAllocationType.MmapRo;
            var scales = new float[c];
            for (int i = 0; i < c; i++) scales[i] = (float)(0.001 + rng.NextDouble() * 0.05);
            if (u8)
            {
                // uint8: per-tensor filter quantization with a zero point.
                int fzp = rng.Next(0, 256);
                filter.Params = new TfLiteQuantizationParams { Scale = 0.01f, ZeroPoint = fzp };
                filter.Quantization = new TfLiteQuantization
                {
                    Type = TfLiteQuantizationType.AffineQuantization,
                    Params = new TfLiteAffineQuantization { Scale = [0.01f], ZeroPoint = [fzp] },
                };
            }
            else
                filter.Quantization = new TfLiteQuantization
                {
                    Type = TfLiteQuantizationType.AffineQuantization,
                    Params = new TfLiteAffineQuantization { Scale = scales, ZeroPoint = new int[c], QuantizedDimension = 3 },
                };
            int izp = extremes ? (u8 ? 255 : 127) : u8 ? rng.Next(0, 256) : rng.Next(-128, 128);
            input.Params = new TfLiteQuantizationParams { Scale = 0.05f, ZeroPoint = izp };
            input.Quantization = new TfLiteQuantization
            {
                Type = TfLiteQuantizationType.AffineQuantization,
                Params = new TfLiteAffineQuantization { Scale = [0.05f], ZeroPoint = [input.Params.ZeroPoint] },
            };
            rng.NextBytes(new Span<byte>(input.Data, (int)input.Bytes));
            if (extremes)
                for (long i = 0; i < input.Bytes; i++) input.Data[i] = (byte)((rng.Next(2) == 0 ? 0x80 : 0x7F) ^ (u8 ? 0x80 : 0));
            for (int i = 0; i < fh * fw * c; i++)
                ((sbyte*)filter.Data)[i] = extremes ? (sbyte)(rng.Next(2) == 0 ? -127 : 127) : (sbyte)rng.Next(-127, 128);
            for (int i = 0; i < c; i++) ((int*)bias.Data)[i] = rng.Next(-20000, 20000);
            var p = new TfLiteDepthwiseConvParams
            {
                Padding = padding, StrideHeight = stride, StrideWidth = stride, DepthMultiplier = 1,
                Activation = u8 || extremes ? TfLiteFusedActivation.None : TfLiteFusedActivation.Relu6, DilationHeightFactor = dilation, DilationWidthFactor = dilation,
            };
            var pad = PaddingUtil.ComputePaddingHeightWidth(stride, stride, dilation, dilation, h, w, fh, fw, padding,
                out int outH, out int outW);
            TfLiteTensor NewOut()
            {
                var o = NewTensor(qt, [batches, outH, outW, c], 1);
                int ozp = u8 ? 120 : -5;
                float os = extremes ? 40f : u8 ? 2f : 0.02f;
                o.Params = new TfLiteQuantizationParams { Scale = os, ZeroPoint = ozp };
                o.Quantization = new TfLiteQuantization
                {
                    Type = TfLiteQuantizationType.AffineQuantization,
                    Params = new TfLiteAffineQuantization { Scale = [os], ZeroPoint = [ozp] },
                };
                return o;
            }
            var outVec = NewOut();
            var outRef = NewOut();
            using var ctx = new CpuBackendContext { MaxNumThreads = threads };
            var dv = new QuantDepthwise.Data();
            QuantDepthwise.Prepare(input, filter, bias, outVec, p, dv, fast);
            Assert.NotNull(dv.Paired);
            QuantDepthwise.Eval(input, filter, bias, outVec, p, pad, 1, dv, ctx);
            QuantDepthwise.Eval(input, filter, bias, outVec, p, pad, 1, dv, ctx); // ring reuse across invokes
            QuantDepthwise.DisableNativeRows = false;
            var dr = new QuantDepthwise.Data();
            QuantDepthwise.Prepare(input, filter, bias, outRef, p, dr, fast);
            dr.Paired = null;
            dr.Filter32 = null; // scalar-accumulator reference-order path
            QuantDepthwise.Eval(input, filter, bias, outRef, p, pad, 1, dr, ctx);
            var a = new ReadOnlySpan<sbyte>(outVec.Data, (int)outVec.Bytes);
            var b = new ReadOnlySpan<sbyte>(outRef.Data, (int)outRef.Bytes);
            Assert.True(a.SequenceEqual(b), $"{padding} fast={fast}: first mismatch at {a.ToArray().Zip(b.ToArray()).TakeWhile(x => x.First == x.Second).Count()}");
            foreach (var t in new[] { input, filter, bias, outVec, outRef }) NativeMemory.AlignedFree(t.Data);
        }
    }

    /// <summary>int8 CONV_2D im2col rows (built inside the GEMM, (x + 128) bytes, zero point padding, zeros up to Kp)
    /// against a scalar im2col: short tap rows (one 16-byte store per filter row), up to 64 contiguous bytes (masked
    /// copy), the per-tap path (dilation, channel groups, image borders), uint8 (no flip).</summary>
    [Theory]
    [InlineData(3, 3, 3, 2, 1, 1, false)]   // first MobileNet layer: 9-byte tap rows
    [InlineData(3, 3, 5, 1, 1, 1, false)]   // 15 bytes
    [InlineData(3, 3, 16, 1, 1, 1, false)]  // 48 bytes, masked copy
    [InlineData(5, 5, 13, 2, 1, 1, false)]  // 65 bytes: per-tap path
    [InlineData(3, 3, 4, 1, 2, 1, false)]   // dilation
    [InlineData(3, 3, 6, 1, 1, 2, false)]   // two channel groups of 3
    [InlineData(2, 2, 7, 2, 1, 1, true)]
    public unsafe void Int8Im2ColMatchesScalar(int fh, int fw, int c, int stride, int dilation, int groups, bool u8)
    {
        var rng = new Random(fh * 100 + c * 3 + stride + dilation * 7 + groups);
        int h = 13, w = 17, fc = c / groups;
        var input = new sbyte[h * w * c];
        for (int i = 0; i < input.Length; i++) input[i] = (sbyte)rng.Next(-128, 128);
        int padH = (fh - 1) * dilation / 2, padW = (fw - 1) * dilation / 2;
        int outH = (h + 2 * padH - (fh - 1) * dilation - 1) / stride + 1, outW = (w + 2 * padW - (fw - 1) * dilation - 1) / stride + 1;
        int kg = fh * fw * fc, kp = (kg + 3) & ~3;
        byte xor = u8 ? (byte)0 : (byte)0x80, padValue = (byte)rng.Next(256);
        for (int g = 0; g < groups; g++)
        {
            var buf = new byte[8 * kp + 64];
            fixed (sbyte* inp = input) fixed (byte* col = buf)
            {
                var a = new QuantConv.Im2ColA
                {
                    In = inp, InH = h, InW = w, InC = c, CStart = g * fc, Fc = fc, Fh = fh, Fw = fw, Sh = stride, Sw = stride,
                    Dh = dilation, Dw = dilation, PadH = padH, PadW = padW, OutW = outW, Kg = kg, Kp = kp, PadValue = padValue, Xor = xor,
                };
                int total = outH * outW;
                for (int m0 = 0; m0 < total; m0 += 1 + rng.Next(8))
                {
                    int rows = Math.Min(1 + rng.Next(8), total - m0);
                    rng.NextBytes(buf); // stale bytes must all be overwritten
                    byte* got = a.Rows(m0, rows, col);
                    for (int r = 0; r < rows; r++)
                    {
                        int oy = (m0 + r) / outW, ox = (m0 + r) % outW;
                        for (int k = 0; k < kp; k++)
                        {
                            byte want = 0;
                            if (k < kg)
                            {
                                int ky = k / (fw * fc), kx = k / fc % fw, ch = k % fc;
                                int iy = oy * stride - padH + ky * dilation, ix = ox * stride - padW + kx * dilation;
                                want = (uint)iy < (uint)h && (uint)ix < (uint)w ? (byte)((byte)input[(iy * w + ix) * c + g * fc + ch] ^ xor) : padValue;
                            }
                            Assert.True(got[r * kp + k] == want, $"g={g} m0={m0} row {r} k={k}: {got[r * kp + k]} vs {want}");
                        }
                    }
                }
            }
        }
    }

    /// <summary>Float DEPTHWISE_CONV_2D (3x3 register-blocked rows, 4-wide stride-1 / stride-2 interior paths and the
    /// generic loop) against reference_ops::DepthwiseConv evaluated directly.</summary>
    [Theory]
    [InlineData(19, 23, 32, 1, 1, TfLitePadding.Same)]
    [InlineData(19, 23, 40, 2, 1, TfLitePadding.Same)]
    [InlineData(17, 30, 16, 2, 1, TfLitePadding.Valid)]
    [InlineData(12, 13, 48, 1, 2, TfLitePadding.Same)]
    [InlineData(9, 21, 7, 1, 1, TfLitePadding.Valid)]
    [InlineData(25, 25, 96, 2, 1, TfLitePadding.Same)]
    [InlineData(19, 23, 32, 1, 1, TfLitePadding.Same, 5)]
    [InlineData(18, 27, 40, 2, 1, TfLitePadding.Same, 5)]
    [InlineData(14, 20, 48, 1, 2, TfLitePadding.Valid, 5)]
    [InlineData(16, 16, 24, 1, 1, TfLitePadding.Same, 7)]
    // Small maps: every output has taps outside the image (pixel-at-a-time path over 64-channel groups).
    [InlineData(6, 6, 240, 1, 1, TfLitePadding.Same, 5)]
    [InlineData(3, 3, 88, 1, 1, TfLitePadding.Same, 5)]
    [InlineData(6, 7, 152, 2, 1, TfLitePadding.Same, 5)]
    [InlineData(5, 9, 72, 1, 1, TfLitePadding.Same, 3)]
    public void FloatDepthwiseMatchesReference(int h, int w, int c, int stride, int dilation, TfLitePadding padding, int k = 3)
    {
        int fh = k, fw = k;
        var rng = new Random(h * 100 + c + stride);
        var input = NewTensor(TfLiteType.Float32, [1, h, w, c], 4);
        var filter = NewTensor(TfLiteType.Float32, [1, fh, fw, c], 4);
        var bias = NewTensor(TfLiteType.Float32, [c], 4);
        float* x = (float*)input.Data, f = (float*)filter.Data, b = (float*)bias.Data;
        for (int i = 0; i < h * w * c; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < fh * fw * c; i++) f[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < c; i++) b[i] = (float)(rng.NextDouble() - 0.5);
        var p = new TfLiteDepthwiseConvParams
        {
            Padding = padding, StrideHeight = stride, StrideWidth = stride, DepthMultiplier = 1,
            Activation = TfLiteFusedActivation.Relu6, DilationHeightFactor = dilation, DilationWidthFactor = dilation,
        };
        var pad = PaddingUtil.ComputePaddingHeightWidth(stride, stride, dilation, dilation, h, w, fh, fw, padding, out int oh, out int ow);
        var output = NewTensor(TfLiteType.Float32, [1, oh, ow, c], 4);
        foreach (int threads in new[] { 1, 4 })
        {
            using var ctx = new CpuBackendContext { MaxNumThreads = threads };
            DepthwiseConvKernel.DepthwiseConvFloat(input, filter, bias, output, p, pad, 1, 0f, 6f, ctx);
            float* o = (float*)output.Data;
            for (int oy = 0; oy < oh; oy++)
                for (int ox = 0; ox < ow; ox++)
                    for (int ch = 0; ch < c; ch++)
                    {
                        float sum = 0;
                        for (int ky = 0; ky < fh; ky++)
                            for (int kx = 0; kx < fw; kx++)
                            {
                                int iy = oy * stride - pad.Height + ky * dilation, ix = ox * stride - pad.Width + kx * dilation;
                                if ((uint)iy < (uint)h && (uint)ix < (uint)w) sum += x[(iy * w + ix) * c + ch] * f[(ky * fw + kx) * c + ch];
                            }
                        float want = Math.Min(Math.Max(sum + b[ch], 0f), 6f);
                        float got = o[(oy * ow + ox) * c + ch];
                        Assert.True(MathF.Abs(want - got) <= 1e-5f * MathF.Max(1, MathF.Abs(want)), $"T{threads} ({oy},{ox},{ch}): {got} vs {want}");
                    }
        }
        foreach (var t in new[] { input, filter, bias, output }) NativeMemory.AlignedFree(t.Data);
    }

    /// <summary>Direct float CONV_2D for few input channels (stem convolutions) against reference_ops::Conv.</summary>
    [Theory]
    [InlineData(29, 31, 3, 32, 3, 2, TfLitePadding.Same)]
    [InlineData(20, 17, 3, 16, 3, 1, TfLitePadding.Valid)]
    [InlineData(23, 23, 1, 40, 5, 2, TfLitePadding.Same)]
    [InlineData(15, 26, 4, 64, 3, 2, TfLitePadding.Valid)]
    [InlineData(11, 9, 2, 8, 2, 1, TfLitePadding.Same)]
    public void DirectSmallChannelConvMatchesReference(int h, int w, int c, int oc, int k, int stride, TfLitePadding padding)
    {
        var rng = new Random(h + w * 10 + c * 100 + oc);
        var input = NewTensor(TfLiteType.Float32, [1, h, w, c], 4);
        var filter = NewTensor(TfLiteType.Float32, [oc, k, k, c], 4);
        var bias = NewTensor(TfLiteType.Float32, [oc], 4);
        float* x = (float*)input.Data, f = (float*)filter.Data, b = (float*)bias.Data;
        for (int i = 0; i < h * w * c; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < oc * k * k * c; i++) f[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < oc; i++) b[i] = (float)(rng.NextDouble() - 0.5);
        var p = new TfLiteConvParams { Padding = padding, StrideHeight = stride, StrideWidth = stride, DilationHeightFactor = 1, DilationWidthFactor = 1 };
        Assert.True(DirectSmallC.Applies(input, filter, p, 1) || !System.Runtime.Intrinsics.X86.Avx512F.IsSupported);
        if (!System.Runtime.Intrinsics.X86.Avx512F.IsSupported) return;
        var pad = PaddingUtil.ComputePaddingHeightWidth(stride, stride, 1, 1, h, w, k, k, padding, out int oh, out int ow);
        var output = NewTensor(TfLiteType.Float32, [1, oh, ow, oc], 4);
        DirectSmallC.Pack(filter, bias, out var pw, out var pb);
        foreach (int threads in new[] { 1, 4 })
        {
            using var ctx = new CpuBackendContext { MaxNumThreads = threads };
            DirectSmallC.Eval(input, output, p, k, k, pad, pw, pb, -1f, 1.5f, ctx);
            float* o = (float*)output.Data;
            for (int oy = 0; oy < oh; oy++)
                for (int ox = 0; ox < ow; ox++)
                    for (int ch = 0; ch < oc; ch++)
                    {
                        float sum = 0;
                        for (int ky = 0; ky < k; ky++)
                            for (int kx = 0; kx < k; kx++)
                            {
                                int iy = oy * stride - pad.Height + ky, ix = ox * stride - pad.Width + kx;
                                if ((uint)iy >= (uint)h || (uint)ix >= (uint)w) continue;
                                for (int ic = 0; ic < c; ic++) sum += x[(iy * w + ix) * c + ic] * f[((ch * k + ky) * k + kx) * c + ic];
                            }
                        float want = Math.Min(Math.Max(sum + b[ch], -1f), 1.5f);
                        float got = o[(oy * ow + ox) * oc + ch];
                        Assert.True(MathF.Abs(want - got) <= 1e-5f * MathF.Max(1, MathF.Abs(want)), $"T{threads} ({oy},{ox},{ch}): {got} vs {want}");
                    }
        }
        foreach (var t in new[] { input, filter, bias, output }) NativeMemory.AlignedFree(t.Data);
    }

    /// <summary>Threaded TRANSPOSE (rows split across tasks) equals a direct index computation, for every
    /// rank-4 permutation and element sizes 1 and 4.</summary>
    [Theory]
    [InlineData(4)]
    [InlineData(1)]
    public void TransposeThreadedMatchesIndexing(int es)
    {
        int[] dims = [3, 40, 9, 66]; // >= 64 KB even for int8, so the threaded path runs
        var type = es == 4 ? TfLiteType.Float32 : TfLiteType.Int8;
        var input = NewTensor(type, dims, es);
        new Random(es).NextBytes(new Span<byte>(input.Data, (int)input.Bytes));
        using var ctx = new CpuBackendContext { MaxNumThreads = 4 };
        static IEnumerable<int[]> Perms(int[] a, int k)
        {
            if (k == a.Length) { yield return (int[])a.Clone(); yield break; }
            for (int i = k; i < a.Length; i++)
            {
                (a[k], a[i]) = (a[i], a[k]);
                foreach (var p in Perms(a, k + 1)) yield return p;
                (a[k], a[i]) = (a[i], a[k]);
            }
        }
        int[] inStr = [dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1];
        foreach (var perm in Perms([0, 1, 2, 3], 0))
        {
            int[] od = [dims[perm[0]], dims[perm[1]], dims[perm[2]], dims[perm[3]]];
            var output = NewTensor(type, od, es);
            TransposeKernel.Transpose(input, output, perm, ctx);
            long o = 0;
            for (int i0 = 0; i0 < od[0]; i0++)
                for (int i1 = 0; i1 < od[1]; i1++)
                    for (int i2 = 0; i2 < od[2]; i2++)
                        for (int i3 = 0; i3 < od[3]; i3++, o++)
                        {
                            long src = (long)i0 * inStr[perm[0]] + (long)i1 * inStr[perm[1]] + (long)i2 * inStr[perm[2]] + (long)i3 * inStr[perm[3]];
                            Assert.True(new ReadOnlySpan<byte>(input.Data + src * es, es).SequenceEqual(new ReadOnlySpan<byte>(output.Data + o * es, es)),
                                $"perm {string.Join(",", perm)} at {o}");
                        }
            NativeMemory.AlignedFree(output.Data);
        }
        NativeMemory.AlignedFree(input.Data);
    }

    /// <summary>
    /// int8 MUL with XNNPACK's fp32 requantization: the vector paths (float clamp, and the int8-clamp form used when no
    /// scaled product can overflow) give exactly the scalar formula for every element, with and without a fused
    /// activation range.
    /// </summary>
    [Theory]
    [InlineData(0.004f, -128, 127)]
    [InlineData(0.004f, -20, 90)]
    [InlineData(0.9f, -128, 127)]
    [InlineData(40000f, -128, 127)]
    public void Int8MulFp32VectorMatchesScalar(float scale, int actMin, int actMax)
    {
        const int n = 1000;
        var rng = new Random(n + actMin);
        var a = NewTensor(TfLiteType.Int8, [n], 1);
        var b = NewTensor(TfLiteType.Int8, [n], 1);
        var o = NewTensor(TfLiteType.Int8, [n], 1);
        rng.NextBytes(new Span<byte>(a.Data, n));
        rng.NextBytes(new Span<byte>(b.Data, n));
        var p = new LiteRT.Runtime.Kernels.Ops.QuantArithParams
        {
            Input1Offset = 7, Input2Offset = -128, OutputOffset = -5, ActMin = actMin, ActMax = actMax, Fp32 = true, Fp32Scale = scale,
        };
        LiteRT.Runtime.Kernels.Ops.QuantArith.Eval(LiteRT.Runtime.Kernels.Ops.QuantArith.Op.Mul, p, a, b, o);
        var x = new ReadOnlySpan<sbyte>(a.Data, n);
        var y = new ReadOnlySpan<sbyte>(b.Data, n);
        var r = new ReadOnlySpan<sbyte>(o.Data, n);
        for (int i = 0; i < n; i++)
        {
            int expect = LiteRT.Runtime.Kernels.Internal.Optimized.Requantize.Fp32Scalar((x[i] + 7) * (y[i] - 128), scale, -5, actMin, actMax);
            Assert.True(expect == r[i], $"{i}: {r[i]} vs {expect}");
        }
        NativeMemory.AlignedFree(a.Data);
        NativeMemory.AlignedFree(b.Data);
        NativeMemory.AlignedFree(o.Data);
    }

    [Fact]
    public void AffineQuantizeInt8VectorMatchesScalar()
    {
        var rng = new Random(5);
        const int n = 4096;
        float* src = (float*)NativeMemory.AlignedAlloc(n * 4, 64);
        sbyte* dst = (sbyte*)NativeMemory.AlignedAlloc(n, 64);
        try
        {
            foreach (float scale in new[] { 0.1f, 0.0039215686f, 1f, 3e-5f })
                foreach (int zp in new[] { 0, -128, 17, 127 })
                {
                    for (int i = 0; i < n; i++)
                        src[i] = (i % 7) switch
                        {
                            0 => (rng.Next(-600, 600) + 0.5f) * scale, // ties
                            1 => float.NaN,
                            2 => (rng.Next(2) == 0 ? -1 : 1) * 3e38f,
                            3 => MathF.BitIncrement((rng.Next(-300, 300) + 0.5f) * scale),
                            _ => (float)(rng.NextDouble() * 400 - 200) * scale,
                        };
                    long done = QuantizeKernel.AffineQuantizeInt8Vec(src, dst, n, scale, zp, -128, 127);
                    for (long i = 0; i < done; i++)
                    {
                        int v = (int)QuantizationUtil.TfLiteRound(src[i] / scale) + zp;
                        Assert.Equal((sbyte)Math.Min(Math.Max(v, -128), 127), dst[i]);
                    }
                }
        }
        finally
        {
            NativeMemory.AlignedFree(src);
            NativeMemory.AlignedFree(dst);
        }
    }

    [Theory]
    [InlineData(TfLiteType.Int16, 0.0007f, 3, -32768, 32767)]
    [InlineData(TfLiteType.UInt8, 0.05f, 117, 0, 255)]
    public void AffineQuantizeVecMatchesScalar(TfLiteType type, float scale, int zp, int min, int max)
    {
        var rng = new Random(7);
        const int n = 1003;
        var src = new float[n];
        for (int i = 0; i < n; i++)
            src[i] = i % 7 == 0 ? (rng.Next(-40000, 40000) + 0.5f) * scale : (float)(rng.NextDouble() * 60000 - 30000) * scale;
        var dst = new byte[n * 2];
        fixed (float* s = src) fixed (byte* d = dst)
        {
            long done = QuantizeKernel.AffineQuantizeVec(s, d, type, n, scale, zp, min, max);
            for (long i = 0; i < done; i++)
            {
                int expect = Math.Min(Math.Max(RoundAway(src[i] / scale) + zp, min), max);
                int got = type == TfLiteType.Int16 ? ((short*)d)[i] : d[i];
                Assert.Equal(expect, got);
            }
        }
    }

    [Theory]
    [InlineData(TfLiteType.Int16, 2)]
    [InlineData(TfLiteType.Int8, 1)]
    [InlineData(TfLiteType.UInt8, 1)]
    public void DequantizeVecMatchesScalar(TfLiteType type, int elem)
    {
        var rng = new Random(3);
        const int n = 517;
        var input = NewTensor(type, [n], elem);
        var output = NewTensor(TfLiteType.Float32, [n], 4);
        rng.NextBytes(new Span<byte>(input.Data, n * elem));
        input.Params = new TfLiteQuantizationParams { Scale = 0.0123f, ZeroPoint = type == TfLiteType.UInt8 ? 130 : -5 };
        DequantizeKernel.DequantizeImpl(null!, input, output, null);
        for (int i = 0; i < n; i++)
        {
            float expect = (float)((double)input.Params.Scale * (QuantizeKernel.Load(input, i) - input.Params.ZeroPoint));
            Assert.Equal(BitConverter.SingleToInt32Bits(expect), BitConverter.SingleToInt32Bits(((float*)output.Data)[i]));
        }
        NativeMemory.AlignedFree(input.Data);
        NativeMemory.AlignedFree(output.Data);
    }

    [Theory]
    [InlineData(1, 1, 7)]
    [InlineData(210, 4, 54)]
    [InlineData(37, 8, 100)]
    [InlineData(16, 3, 1)]
    [InlineData(33, 5, 17)]
    [InlineData(300, 7, 64)]
    [InlineData(2304, 16, 27)]
    [InlineData(45, 12, 33)]
    [InlineData(17, 9, 5)]
    [InlineData(36, 40, 240)]
    [InlineData(19, 48, 33)]
    [InlineData(64, 72, 16)]
    [InlineData(7, 144, 9)]
    public void FloatGemmNarrowMatchesWideAndNaive(int m, int n, int k)
    {
        var rng = new Random(m * 31 + n * 7 + k);
        var a = new float[m * k];
        var w = new float[n * k];
        var bias = new float[n];
        for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < n; i++) bias[i] = (float)rng.NextDouble();
        var narrow = new float[m * n];
        var wide = new float[m * n];
        using var packed = new LiteRT.Runtime.Kernels.Internal.Optimized.PackedMatrix();
        using var ctx = new LiteRT.Runtime.CpuBackendContext { MaxNumThreads = 4 };
        fixed (float* pa = a, pw = w, pb = bias, pn = narrow, pwd = wide)
        {
            packed.PackRowMajorNK(pw, n, k, k);
            LiteRT.Runtime.Kernels.Internal.Optimized.Gemm.Run(m, n, k, pa, k, packed, pn, n, pb, -0.5f, 3f, ctx);
            // The wide kernels need full-width panels: repack with ForceWide.
            LiteRT.Runtime.Kernels.Internal.Optimized.Gemm.ForceWide = true;
            try
            {
                using var widePacked = new LiteRT.Runtime.Kernels.Internal.Optimized.PackedMatrix();
                widePacked.PackRowMajorNK(pw, n, k, k);
                Assert.Equal(LiteRT.Runtime.Kernels.Internal.Optimized.Gemm.NR, widePacked.TailWidth);
                LiteRT.Runtime.Kernels.Internal.Optimized.Gemm.Run(m, n, k, pa, k, widePacked, pwd, n, pb, -0.5f, 3f, ctx);
            }
            finally { LiteRT.Runtime.Kernels.Internal.Optimized.Gemm.ForceWide = false; }
        }
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                double r = bias[j];
                for (int kk = 0; kk < k; kk++) r += (double)a[i * k + kk] * w[j * k + kk];
                float expect = (float)Math.Min(Math.Max(r, -0.5), 3.0);
                Assert.True(MathF.Abs(narrow[i * n + j] - expect) <= 1e-4f, $"narrow {i},{j}: {narrow[i * n + j]} vs {expect}");
                Assert.True(MathF.Abs(wide[i * n + j] - narrow[i * n + j]) <= 1e-5f, $"wide {i},{j}");
            }
    }

    /// <summary>XNNPACK's int8 / uint8 bilinear resize: the vectorized, threaded kernel equals the scalar_u1 formula.</summary>
    [Theory]
    [InlineData(false, 1)]
    [InlineData(false, 4)]
    [InlineData(true, 1)]
    [InlineData(true, 4)]
    public void XnnResizeBilinearQ8MatchesScalarKernel(bool signed, int threads)
    {
        var rng = new Random(7 + threads);
        using var cpu = new CpuBackendContext { MaxNumThreads = threads };
        for (int iter = 0; iter < 60; iter++)
        {
            int b = 1 + rng.Next(2), ih = 1 + rng.Next(12), iw = 1 + rng.Next(12), c = 1 + rng.Next(40);
            int oh = 1 + rng.Next(40), ow = 1 + rng.Next(40);
            int mode = rng.Next(3);
            bool align = mode == 1, half = mode == 2;
            var input = new byte[b * ih * iw * c];
            rng.NextBytes(input);
            var got = new byte[b * oh * ow * c];
            var want = new byte[got.Length];
            fixed (byte* ip = input)
            fixed (byte* gp = got)
            fixed (byte* wp = want)
            {
                if (signed)
                {
                    LiteRT.Runtime.Kernels.Internal.Optimized.XnnResizeBilinear.RunQ8((sbyte*)ip, (sbyte*)gp, b, ih, iw, c, oh, ow, align, half, cpu);
                    LiteRT.Runtime.Kernels.Internal.Optimized.XnnResizeBilinear.ReferenceQ8((sbyte*)ip, (sbyte*)wp, b, ih, iw, c, oh, ow, align, half);
                }
                else
                {
                    LiteRT.Runtime.Kernels.Internal.Optimized.XnnResizeBilinear.RunQ8(ip, gp, b, ih, iw, c, oh, ow, align, half, cpu);
                    LiteRT.Runtime.Kernels.Internal.Optimized.XnnResizeBilinear.ReferenceQ8(ip, wp, b, ih, iw, c, oh, ow, align, half);
                }
            }
            Assert.True(got.AsSpan().SequenceEqual(want), $"iter {iter}: {b}x{ih}x{iw}x{c} -> {oh}x{ow} mode {mode}");
        }
    }

    /// <summary>The port of ResizeBilinear888Uint8 rounds the exact bilinear value (a multiple of 1/256) half up.</summary>
    [Fact]
    public void ResizeBilinear888Uint8RoundsExactValue()
    {
        var rng = new Random(11);
        for (int iter = 0; iter < 20; iter++)
        {
            int b = 1 + rng.Next(2), ih = 1 + rng.Next(4), iw = 1 + rng.Next(4), c = 8 * (1 + rng.Next(3));
            var input = new byte[b * ih * iw * c];
            rng.NextBytes(input);
            var got = new byte[b * ih * 8 * iw * 8 * c];
            fixed (byte* ip = input)
            fixed (byte* gp = got)
                ResizeKernel.Bilinear888Uint8(ip, gp, b, ih, iw, c);
            int k = 0;
            for (int n = 0; n < b; n++)
                for (int y = 0; y < ih * 8; y++)
                    for (int x = 0; x < iw * 8; x++)
                        for (int ch = 0; ch < c; ch++, k++)
                        {
                            double sy = Math.Clamp((y + 0.5) / 8 - 0.5, 0, ih - 1), sx = Math.Clamp((x + 0.5) / 8 - 0.5, 0, iw - 1);
                            int y0 = (int)sy, x0 = (int)sx, y1 = Math.Min(y0 + 1, ih - 1), x1 = Math.Min(x0 + 1, iw - 1);
                            double dy = sy - y0, dx = sx - x0;
                            double At(int yy, int xx) => input[((n * ih + yy) * iw + xx) * c + ch];
                            double v = At(y0, x0) * (1 - dy) * (1 - dx) + At(y1, x0) * dy * (1 - dx) + At(y0, x1) * (1 - dy) * dx + At(y1, x1) * dy * dx;
                            Assert.Equal((int)Math.Floor(v + 0.5), got[k]);
                        }
        }
    }
}
