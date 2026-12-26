// The default mode's float GEMM, stem convolution and depthwise blockings (AVX-512) against the XNNPACK chains they
// reproduce, written out as scalar fused multiply-adds: every output must be bit-identical, whichever micro-kernel,
// pixel group, row edge or thread split computes it. (Inputs avoid subnormals, so the kernels' FTZ / DAZ does not
// matter here.)
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using LiteRT.Runtime.Kernels.Ops;
using Xunit;

namespace LiteRT.Tests;

public unsafe class XnnChainOrderTests
{
    private static TfLiteTensor NewTensor(int[] dims)
    {
        long n = 1;
        foreach (int d in dims) n *= d;
        var t = new TfLiteTensor { Type = TfLiteType.Float32, Dims = dims, Bytes = n * 4, AllocationType = TfLiteAllocationType.MmapRo };
        t.Data = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(t.Bytes, 1), 64);
        return t;
    }

    private static void Fill(float* p, long n, Random rng, float scale = 1f)
    {
        for (long i = 0; i < n; i++) p[i] = (float)(rng.NextDouble() * 2 - 1) * scale;
    }

    /// <summary>vminps(hi, vmaxps(lo, v)), the AVX-512 kernels' clamp.</summary>
    private static float Clamp(float v, float lo, float hi)
    {
        v = lo > v ? lo : v;
        return hi < v ? hi : v;
    }

    private static void AssertBits(float* want, float* got, long n, string what)
    {
        for (long i = 0; i < n; i++)
            Assert.True(BitConverter.SingleToUInt32Bits(want[i]) == BitConverter.SingleToUInt32Bits(got[i]),
                $"{what} [{i}]: {got[i]:R} vs {want[i]:R}");
    }

    /// <summary>Partial row blocks (1-7 rows, alone and after full ones), 32-wide panels with and without a 16-wide
    /// tail, M = 1 fully connected rows, and panel-major sweeps (A small, W large).</summary>
    [Theory]
    [InlineData(1, 1280, 1000, true)]
    [InlineData(1, 64, 48, true)]
    [InlineData(3, 40, 100, true)]
    [InlineData(5, 33, 160, false)]
    [InlineData(7, 17, 64, true)]
    [InlineData(196, 64, 384, true)]
    [InlineData(196, 96, 144, true)]
    [InlineData(49, 960, 160, true)]
    [InlineData(49, 160, 960, false)]
    [InlineData(13, 960, 330, true)]
    [InlineData(49, 512, 600, true)]
    [InlineData(50, 300, 1000, false)]
    [InlineData(20, 24, 40, false)]
    [InlineData(6, 50, 16, true)]
    public void FloatGemmChainsMatch(int m, int k, int n, bool biasFirst)
    {
        if (!Gemm.Use512) return;
        var rng = new Random(m * 7919 + k * 31 + n);
        float* a = (float*)NativeMemory.AlignedAlloc((nuint)(m * k * 4), 64);
        float* w = (float*)NativeMemory.AlignedAlloc((nuint)(n * k * 4), 64);
        float* bias = (float*)NativeMemory.AlignedAlloc((nuint)(n * 4), 64);
        float* want = (float*)NativeMemory.AlignedAlloc((nuint)(m * n * 4), 64);
        float* got = (float*)NativeMemory.AlignedAlloc((nuint)(m * n * 4), 64);
        Fill(a, (long)m * k, rng); Fill(w, (long)n * k, rng); Fill(bias, n, rng);
        const float lo = -2.5f, hi = 3f;
        for (int r = 0; r < m; r++)
            for (int c = 0; c < n; c++)
            {
                float acc = biasFirst ? bias[c] : 0f;
                for (int kk = 0; kk < k; kk++) acc = MathF.FusedMultiplyAdd(a[(long)r * k + kk], w[(long)c * k + kk], acc);
                if (!biasFirst) acc += bias[c];
                want[(long)r * n + c] = Clamp(acc, lo, hi);
            }
        using var packed = new PackedMatrix();
        packed.PackRowMajorNK(w, n, k, k);
        foreach (int threads in new[] { 1, 4 })
        {
            using var ctx = new CpuBackendContext { MaxNumThreads = threads };
            new Span<float>(got, m * n).Fill(float.NaN);
            Gemm.Run(m, n, k, a, k, packed, got, n, bias, lo, hi, ctx, biasFirst);
            AssertBits(want, got, (long)m * n, $"m={m} k={k} n={n} T{threads}");
        }
        foreach (var p in new[] { a, w, bias, want, got }) NativeMemory.AlignedFree(p);
    }

    /// <summary>Stem convolutions (few input channels): XNNPACK's IGEMM chain per output (bias, then every tap in
    /// (ky, kx, ic) order, padded taps multiplying zeros), for the constant-stride 8 / 4 pixel blocks (stride · C = 6 and
    /// 3), the generic blocks, and the grouped edge and padded-row pixels; 16-, 32- and 48-channel outputs.</summary>
    [Theory]
    [InlineData(40, 70, 3, 32, 3, 2, TfLitePadding.Same)]
    [InlineData(41, 69, 3, 48, 3, 2, TfLitePadding.Same)]
    [InlineData(30, 45, 3, 16, 3, 2, TfLitePadding.Same)]
    [InlineData(25, 37, 3, 24, 3, 1, TfLitePadding.Same)]
    [InlineData(22, 30, 3, 32, 3, 1, TfLitePadding.Valid)]
    [InlineData(23, 23, 1, 40, 5, 2, TfLitePadding.Same)]
    [InlineData(15, 26, 4, 64, 3, 2, TfLitePadding.Valid)]
    [InlineData(11, 9, 2, 8, 2, 1, TfLitePadding.Same)]
    public void StemConvChainsMatch(int h, int w, int c, int oc, int k, int stride, TfLitePadding padding)
    {
        if (!Avx512F.IsSupported) return;
        var rng = new Random(h * 13 + w * 7 + c * 100 + oc);
        var input = NewTensor([1, h, w, c]);
        var filter = NewTensor([oc, k, k, c]);
        var bias = NewTensor([oc]);
        float* x = (float*)input.Data, f = (float*)filter.Data, b = (float*)bias.Data;
        Fill(x, h * w * c, rng); Fill(f, oc * k * k * c, rng); Fill(b, oc, rng);
        var p = new TfLiteConvParams { Padding = padding, StrideHeight = stride, StrideWidth = stride, DilationHeightFactor = 1, DilationWidthFactor = 1 };
        Assert.True(DirectSmallC.Applies(input, filter, p, 1));
        var pad = PaddingUtil.ComputePaddingHeightWidth(stride, stride, 1, 1, h, w, k, k, padding, out int oh, out int ow);
        var output = NewTensor([1, oh, ow, oc]);
        var want = new float[oh * ow * oc];
        const float lo = -1f, hi = 1.5f;
        for (int oy = 0; oy < oh; oy++)
            for (int ox = 0; ox < ow; ox++)
                for (int ch = 0; ch < oc; ch++)
                {
                    float acc = b[ch];
                    for (int ky = 0; ky < k; ky++)
                        for (int kx = 0; kx < k; kx++)
                        {
                            int iy = oy * stride - pad.Height + ky, ix = ox * stride - pad.Width + kx;
                            bool inside = (uint)iy < (uint)h && (uint)ix < (uint)w;
                            for (int ic = 0; ic < c; ic++)
                                acc = MathF.FusedMultiplyAdd(inside ? x[(iy * w + ix) * c + ic] : 0f, f[((ch * k + ky) * k + kx) * c + ic], acc);
                        }
                    want[(oy * ow + ox) * oc + ch] = Clamp(acc, lo, hi);
                }
        DirectSmallC.Pack(filter, bias, out var pw, out var pb);
        fixed (float* wp = want)
            foreach (int threads in new[] { 1, 4 })
            {
                using var ctx = new CpuBackendContext { MaxNumThreads = threads };
                new Span<float>(output.Data, oh * ow * oc).Fill(float.NaN);
                DirectSmallC.Eval(input, output, p, k, k, pad, pw, pb, lo, hi, ctx);
                AssertBits(wp, (float*)output.Data, oh * ow * oc, $"{h}x{w}x{c}->{oc} k{k} s{stride} T{threads}");
            }
        foreach (var t in new[] { input, filter, bias, output }) NativeMemory.AlignedFree(t.Data);
    }

    /// <summary>Depth-multiplier-1 depthwise convolutions: XNNPACK's unipass chain (bias, then the taps column-major,
    /// padded taps multiplying zeros) for the 3x3 stride-1 row kernel (input bands under and over 42 KiB), the 3x3
    /// stride-2 window kernel, the generic interior blocks and the edges; channel counts with 16-, 8- and 1-lane tails.</summary>
    [Theory]
    [InlineData(12, 20, 32, 3, 1, TfLitePadding.Same)]
    [InlineData(10, 120, 32, 3, 1, TfLitePadding.Same)]
    [InlineData(9, 40, 144, 3, 1, TfLitePadding.Same)]
    [InlineData(9, 40, 150, 3, 1, TfLitePadding.Valid)]
    [InlineData(17, 23, 40, 3, 2, TfLitePadding.Same)]
    [InlineData(16, 30, 96, 3, 2, TfLitePadding.Same)]
    [InlineData(15, 27, 19, 3, 2, TfLitePadding.Valid)]
    [InlineData(17, 31, 32, 3, 2, TfLitePadding.Same)]
    [InlineData(14, 24, 48, 3, 2, TfLitePadding.Same)]
    [InlineData(7, 7, 64, 3, 1, TfLitePadding.Same)]
    [InlineData(6, 9, 16, 3, 1, TfLitePadding.Same)]
    public void DepthwiseChainsMatch(int h, int w, int c, int k, int stride, TfLitePadding padding) =>
        DepthwiseChains(h, w, c, k, stride, padding);

    /// <summary>5x5 windows (XNNPACK's 25-tap unipass kernel): on x86 one chain like the 3x3 ones; XNNPACK's aarch64
    /// kernel (25p8c__neonfma_acc2) alternates the 25 tap slots between two chains (the odd one starts with a product)
    /// and adds them. 4x4 windows (16 taps) take the same kernel with zero slots past the window.</summary>
    [Theory]
    [InlineData(12, 14, 48, 5, 2, TfLitePadding.Same)]
    [InlineData(11, 13, 24, 5, 1, TfLitePadding.Same)]
    [InlineData(9, 10, 22, 4, 1, TfLitePadding.Valid)]
    public void Depthwise5x5ChainsMatch(int h, int w, int c, int k, int stride, TfLitePadding padding) =>
        DepthwiseChains(h, w, c, k, stride, padding, acc2: System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported);

    private void DepthwiseChains(int h, int w, int c, int k, int stride, TfLitePadding padding, bool acc2 = false)
    {
        var rng = new Random(h * 17 + w * 3 + c + stride);
        float* x = (float*)NativeMemory.AlignedAlloc((nuint)(h * w * c * 4), 64);
        float* f = (float*)NativeMemory.AlignedAlloc((nuint)(k * k * c * 4), 64);
        float* b = (float*)NativeMemory.AlignedAlloc((nuint)(c * 4), 64);
        Fill(x, h * w * c, rng); Fill(f, k * k * c, rng); Fill(b, c, rng);
        var pad = PaddingUtil.ComputePaddingHeightWidth(stride, stride, 1, 1, h, w, k, k, padding, out int oh, out int ow);
        float* want = (float*)NativeMemory.AlignedAlloc((nuint)(oh * ow * c * 4), 64);
        float* got = (float*)NativeMemory.AlignedAlloc((nuint)(oh * ow * c * 4), 64);
        // XNNPACK's x86 kernels fuse with FMA3 / AVX-512, its aarch64 ones (neonfma) always: MulAdd / MultiplyAddEstimate.
        bool fma = System.Numerics.Vector.IsHardwareAccelerated && Fma.IsSupported || System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported;
        const float lo = 0f, hi = 6f;
        for (int oy = 0; oy < oh; oy++)
            for (int ox = 0; ox < ow; ox++)
                for (int ch = 0; ch < c; ch++)
                {
                    float acc = b[ch], odd = 0f;
                    int slot = 0;
                    for (int kx = 0; kx < k; kx++)
                        for (int ky = 0; ky < k; ky++, slot++)
                        {
                            int iy = oy * stride - pad.Height + ky, ix = ox * stride - pad.Width + kx;
                            float xv = (uint)iy < (uint)h && (uint)ix < (uint)w ? x[(iy * w + ix) * c + ch] : 0f;
                            float wv = f[(ky * k + kx) * c + ch];
                            if (!acc2 || slot % 2 == 0) acc = fma ? MathF.FusedMultiplyAdd(xv, wv, acc) : xv * wv + acc;
                            else odd = slot == 1 ? xv * wv : MathF.FusedMultiplyAdd(xv, wv, odd);
                        }
                    if (acc2)
                    {
                        // Slots past the window (zero weights, zero buffer) add +0; then the two chains.
                        for (; slot < 25; slot++)
                            if (slot % 2 == 0) acc = MathF.FusedMultiplyAdd(0f, 0f, acc); else odd = MathF.FusedMultiplyAdd(0f, 0f, odd);
                        acc += odd;
                    }
                    // XNNPACK's sse kernels clamp maxps(acc, min) then minps(·, max); the same for finite accumulators.
                    want[(oy * ow + ox) * c + ch] = Clamp(acc, lo, hi);
                }
        foreach (int threads in new[] { 1, 4 })
        {
            using var ctx = new CpuBackendContext { MaxNumThreads = threads };
            new Span<float>(got, oh * ow * c).Fill(float.NaN);
            XnnDepthwise.Run(x, f, b, got, 1, h, w, c, k, k, oh, ow, c, stride, stride, 1, 1, pad.Height, pad.Width, 1, lo, hi, ctx);
            AssertBits(want, got, (long)oh * ow * c, $"{h}x{w}x{c} k{k} s{stride} T{threads}");
        }
        foreach (var p in new[] { x, f, b, want, got }) NativeMemory.AlignedFree(p);
    }
}
