// The default mode's XNNPACK-order float kernels reproduce the micro-kernel that XNNPACK selects for this machine's x86
// tier, bit for bit: f32 rsum / rsum2 (avx512f / avx / sse2), LOGISTIC (avx512f / avx2 / avx / sse41) and SOFTMAX
// (avx512f / avx2 / sse2 raddstoreexpminusmax). Golden: tools/golden/xnnpack_f32_tier_golden.c, run against the pinned
// XNNPACK sources; the inputs are its LCG. The suite runs on every tier (DOTNET_EnableAVX512=0 / AVX2=0 / AVX=0), so
// each variant is checked on one of them.
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using LiteRT.Runtime.Kernels.Ops;
using Xunit;

namespace LiteRT.Tests;

public unsafe class XnnpackTierKernelsTests
{
    private static readonly JsonElement Golden =
        JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "golden", "xnnpack_f32_tiers.json"))).RootElement;

    private static uint _s;
    private static uint Next() => _s = unchecked(_s * 1664525u + 1013904223u);
    private static float Uniform(float lo, float hi) => lo + (float)(Next() >> 8) / (float)(1 << 24) * (hi - lo);

    private static uint[] Bits(JsonElement a) => a.EnumerateArray().Select(e => e.GetUInt32()).ToArray();
    private static uint[] Bits(float[] a) => a.Select(BitConverter.SingleToUInt32Bits).ToArray();

    [Fact]
    public void RsumAndRsum2MatchEveryX86Kernel()
    {
        _s = 12345;
        int rows = 0;
        foreach (var c in Golden.GetProperty("rsum").EnumerateArray())
        {
            int n = c.GetProperty("n").GetInt32();
            var x = new float[n];
            for (int i = 0; i < n; i++) { Next(); x[i] = ((int)(_s >> 8) - (1 << 23)) / (float)(1 << 23) * (1 + (_s & 7)); }
            uint U(string k) => c.GetProperty(k).GetUInt32();
            Assert.Equal(U("avx512"), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsumAvx512(x)));
            Assert.Equal(U("avx"), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsumAvx(x)));
            Assert.Equal(U("sse2"), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsumSse2(x, square: false)));
            Assert.Equal(U("sq_avx512"), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsum2Avx512(x)));
            Assert.Equal(U("sq_avx"), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsum2Avx(x)));
            Assert.Equal(U("sq_sse2"), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsumSse2(x, square: true)));
            // The dispatch picks XNNPACK's kernel for this machine (x86: avx512f, else avx, else sse2).
            string tier = Avx512F.IsSupported ? "avx512" : Avx.IsSupported || !Sse2.IsSupported ? "avx" : "sse2";
            Assert.Equal(U(tier), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsum(x)));
            Assert.Equal(U("sq_" + tier), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsum2(x)));
            rows++;
        }
        Assert.Equal(260, rows);
    }

    [Fact]
    public void LogisticMatchesThisTiersKernel()
    {
        if (!Sse2.IsSupported) return; // x86 recordings
        var g = Golden.GetProperty("sigmoid");
        int n = g.GetProperty("n").GetInt32();
        _s = 777;
        var x = new float[n];
        for (int i = 0; i < n; i++)
        {
            uint k = Next() % 4;
            if (k == 0) x[i] = Uniform(-100, 100);
            else if (k == 1) { float v = Uniform(-87.6f, -87.0f); x[i] = (Next() & 1) != 0 ? v : -v; }
            else if (k == 2) x[i] = Uniform(-1e-37f, 1e-37f);
            else x[i] = Uniform(-12, 12);
        }
        x[0] = float.PositiveInfinity; x[1] = float.NegativeInfinity; x[2] = 0.0f; x[3] = -0.0f;
        string tier = Simd512.IsSupported ? "avx512" : Fma.IsSupported && Avx2.IsSupported ? "avx2" : Avx.IsSupported ? "avx" : "sse";
        var y = new float[n];
        Assert.True(XnnUnary.Sigmoid(x, y));
        Assert.Equal(Bits(g.GetProperty(tier)), Bits(y));
        // Odd lengths: the tails run the same vector code.
        foreach (int len in new[] { 1, 3, 5, 9, 17 })
        {
            var yt = new float[len];
            Assert.True(XnnUnary.Sigmoid(x.AsSpan(0, len), yt));
            Assert.Equal(Bits(g.GetProperty(tier))[..len], Bits(yt));
        }
    }

    [Fact]
    public void SoftmaxMatchesThisTiersKernel()
    {
        if (!Sse2.IsSupported) return;
        Assert.True(XnnUnary.SoftmaxSupported);
        string tier = Avx512F.IsSupported ? "avx512" : Avx2.IsSupported ? "avx2" : "sse2";
        _s = 4242;
        int rows = 0;
        foreach (var c in Golden.GetProperty("softmax").EnumerateArray())
        {
            int n = c.GetProperty("n").GetInt32();
            bool masked = c.GetProperty("masked").GetInt32() != 0;
            var x = new float[n];
            for (int i = 0; i < n; i++) x[i] = masked && i % 3 == 1 ? (float)(-0.7 * float.MaxValue) : Uniform(masked ? -30 : -12, masked ? 30 : 12);
            var y = new float[n];
            fixed (float* px = x, py = y) XnnUnary.SoftmaxRow(px, py, n);
            Assert.Equal(Bits(c.GetProperty(tier)), Bits(y));
            rows++;
        }
        Assert.Equal(32, rows);
    }
}
