// HybridUtil.QuantizeRow is tensor_utils::BatchQuantizeFloats as upstream's x86 builds run it: NeonSymmetricQuantizeFloats /
// NeonAsymmetricQuantizeFloats (neon_tensor_utils.cc through NEON_2_SSE). These tests check it (every SIMD tier, single
// and multi-threaded) against a scalar transcription of the upstream functions, and that the inputs the goldens
// `exact_f32_hybrid_*` use do quantize differently from the portable functions.
using System.Runtime.InteropServices;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels.Ops;
using Xunit;

namespace LiteRT.Tests;

public unsafe class NeonQuantizeFloatsTests
{
    /// <summary>static_cast&lt;int32_t&gt;(float) on x86 (cvttss2si / cvttps2dq): INT_MIN for NaN and out-of-range values.</summary>
    private static int CvtT(float v) => float.IsNaN(v) || v >= 2147483648f || v < -2147483648f ? int.MinValue : (int)v;

    private static int TfLiteRound(float v) => CvtT(MathF.Round(v, MidpointRounding.AwayFromZero));

    /// <summary>Scalar transcription of NeonSymmetricQuantizeFloats / NeonAsymmetricQuantizeFloats (RoundToNearest without vcvtaq).</summary>
    internal static sbyte[] NeonReference(float[] v, bool asymmetric, out float scalingFactor, out int offset)
    {
        int size = v.Length;
        var q = new sbyte[size];
        int postamble = size / 8 * 8;
        float inv;
        int qmin, qmax;
        if (!asymmetric)
        {
            offset = 0;
            float mn = v.Length > 0 ? v[0] : 0, mx = mn;
            foreach (float x in v) { if (x < mn) mn = x; if (x > mx) mx = x; } // std::minmax_element
            float range = MathF.Max(MathF.Abs(mn), MathF.Abs(mx));
            if (range == 0) { scalingFactor = 1; return q; }
            scalingFactor = range / 127;
            inv = 127 / range;
            qmin = -127; qmax = 127;
        }
        else
        {
            float rmin = 0, rmax = 0; // NeonMinMax caps at zero
            foreach (float x in v) { rmin = MathF.Min(rmin, x); rmax = MathF.Max(rmax, x); }
            if (rmin == rmax) { scalingFactor = 1; offset = 0; return q; }
            double scale = (rmax - rmin) / (127.0 - -128.0);
            double zpMin = -128.0 - rmin / scale, zpMax = 127.0 - rmax / scale;
            double errMin = 128.0 + Math.Abs(rmin / scale), errMax = 127.0 + Math.Abs(rmax / scale);
            double zp = errMin < errMax ? zpMin : zpMax;
            offset = zp <= -128 ? -128 : zp >= 127 ? 127 : (sbyte)Math.Round(zp, MidpointRounding.AwayFromZero);
            scalingFactor = (float)scale;
            inv = scalingFactor == 0 ? 0 : (float)(1.0 / scalingFactor);
            qmin = -128; qmax = 127;
        }
        for (int i = 0; i < size; i++)
        {
            int r;
            if (i < postamble)
            {
                float m = v[i] * inv;
                float round = (m < 0 ? -1f : 0f) + 0.5f; // vcvtq_f32_s32(vcltq_f32(m, 0)) + 0.5
                r = CvtT(m + round);
            }
            else r = TfLiteRound(inv * v[i]);
            q[i] = (sbyte)Math.Clamp(unchecked(r + offset), qmin, qmax);
        }
        return q;
    }

    private static void Check(float[] v, bool asymmetric, CpuBackendContext? ctx = null)
    {
        var want = NeonReference(v, asymmetric, out float wsf, out int woff);
        int n = v.Length, kp = n + 5;
        byte* got = (byte*)NativeMemory.AlignedAlloc((nuint)kp + 64, 64);
        try
        {
            new Span<byte>(got, kp).Fill(0xAB);
            float sf; int off;
            fixed (float* vp = v)
            {
                if (ctx == null) HybridUtil.QuantizeRow(vp, n, got, kp, asymmetric, out sf, out off);
                else HybridUtil.QuantizeRow(vp, n, got, kp, asymmetric, ctx, out sf, out off);
            }
            Assert.Equal(wsf, sf);
            Assert.Equal(woff, off);
            for (int i = 0; i < n; i++)
                Assert.True((byte)(want[i] + 128) == got[i], $"n={n} [{i}] {v[i]:R}: {got[i] - 128} vs {want[i]}");
            for (int i = n; i < kp; i++) Assert.Equal(0, got[i]);
        }
        finally { NativeMemory.AlignedFree(got); }
    }

    private static float Prev(float x) => BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits(x) - 1);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void QuantizeRowMatchesNeonReference(bool asymmetric)
    {
        var rng = new Random(asymmetric ? 11 : 12);
        for (int iter = 0; iter < 400; iter++)
        {
            int n = 1 + rng.Next(iter < 200 ? 80 : 700);
            var v = new float[n];
            float scale = (float)Math.Pow(10, rng.Next(-3, 3));
            double shift = rng.Next(3) switch { 0 => 1.0, 1 => 0.3, _ => 1.9 };
            for (int i = 0; i < n; i++) v[i] = (float)(rng.NextDouble() * 2 - shift) * scale;
            if (iter % 3 == 0 && n > 8)
            {
                // Range 127 (symmetric: inv = 1) or 255 (asymmetric: scale 1): .5 ties and the largest float below .5.
                v[0] = asymmetric ? -128 : 127;
                if (asymmetric) v[1] = 127;
                for (int i = 2; i < n; i++)
                    v[i] = (i % 4) switch { 0 => rng.Next(-120, 120) + 0.5f, 1 => Prev(0.5f), 2 => -Prev(0.5f), _ => rng.Next(-120, 120) - 0.5f };
            }
            Check(v, asymmetric);
        }
        Check([], asymmetric);
        Check(new float[37], asymmetric);
        Check([float.NaN, 1, 2, -3, 4, 5, 6, 7, 8, float.NaN], asymmetric);
    }

    [Theory]
    [InlineData(65536 + 3, false)]
    [InlineData(65536 + 5, true)]
    [InlineData(100003, true)]
    public void ThreadedQuantizeRowMatchesNeonReference(int n, bool asymmetric)
    {
        var rng = new Random(n);
        var v = new float[n];
        for (int i = 0; i < n; i++) v[i] = rng.Next(-1270, 1280) / 10f + (i % 7 == 0 ? 0.05f : 0);
        v[0] = asymmetric ? -128 : 127; v[1] = 127;
        using var ctx = new CpuBackendContext { MaxNumThreads = 4 };
        Check(v, asymmetric, ctx);
    }

    /// <summary>The portable and the NEON quantizers disagree on ties with a negative zero point and at ±0.49999997.</summary>
    [Fact]
    public void PortableQuantizerDiffers()
    {
        float[] asym = [-100f, 155f, 0.5f, 1.5f, -0.5f, 2.5f, 3f, 4f]; // scale 1, zero point -28
        float[] sym = [127f, Prev(0.5f), -Prev(0.5f), 3f, 0, 1, 2, 4];
        foreach (var (v, asymmetric) in new[] { (asym, true), (sym, false) })
        {
            var a = new byte[v.Length];
            var b = new byte[v.Length];
            fixed (float* vp = v) fixed (byte* ap = a) fixed (byte* bp = b)
            {
                HybridUtil.QuantizeRow(vp, v.Length, ap, v.Length, asymmetric, out _, out _);
                HybridUtil.QuantizeRowPortable(vp, v.Length, bp, v.Length, asymmetric, out _, out _);
            }
            Assert.False(a.AsSpan().SequenceEqual(b), $"asymmetric={asymmetric}");
        }
    }
}
