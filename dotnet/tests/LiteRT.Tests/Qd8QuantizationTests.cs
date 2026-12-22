// XNNPACK's dynamic (qd8) activation quantization (FullyConnectedQd8.cs): the vectorized row quantizer equals a scalar
// transcription of xnn_f32_qd8_asymmetric_quantization_params + f32-qs8-vcvt scalar-lrintf.
using LiteRT.Runtime.Kernels.Ops;
using Xunit;

namespace LiteRT.Tests;

public unsafe class Qd8QuantizationTests
{
    private static void Reference(float[] x, out byte[] q, out int zp, out float invScale)
    {
        float mn = x.Length == 0 ? float.PositiveInfinity : x.Min(), mx = x.Length == 0 ? float.NegativeInfinity : x.Max();
        float rmin = MathF.Min(0, mn), rmax = MathF.Max(0, mx);
        float scale = rmin == rmax ? 1.0f : 255.0f / (rmax - rmin);
        float dmin = rmin * scale, dmax = rmax * scale;
        float z = (-128 + dmin) + (127 + dmax) > 0 ? -128 - dmin : 127 - dmax;
        z = MathF.Min(MathF.Max(z, -128), 127);
        zp = (sbyte)(int)MathF.Round(z, MidpointRounding.ToEven);
        invScale = 1.0f / scale;
        q = new byte[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            float v = MathF.Min(MathF.Max(x[i] * scale, -128 - zp), 127 - zp);
            q[i] = (byte)((int)MathF.Round(v, MidpointRounding.ToEven) + zp + 128);
        }
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(31, 2)]
    [InlineData(32, 3)]
    [InlineData(100, 4)]
    [InlineData(864, 5)]
    public void VectorizedRowMatchesScalarReference(int n, int seed)
    {
        var rng = new Random(seed);
        for (int trial = 0; trial < 20; trial++)
        {
            var x = new float[n];
            for (int i = 0; i < n; i++) x[i] = (float)(rng.NextDouble() * 2 - 1) * (trial % 3 == 0 ? 1e-3f : 3f);
            if (trial == 1) for (int i = 0; i < n; i++) x[i] = Math.Abs(x[i]); // all positive: zero point -128
            if (trial == 2) Array.Clear(x);                                        // scale 1
            if (trial == 3) for (int i = 0; i < n; i++) x[i] = (i % 7 - 3) * 0.5f;  // exact .5 ties after scaling
            Reference(x, out var expected, out int ezp, out float einv);
            int kp = (n + 63) & ~63, zp;
            float inv;
            var dst = new byte[kp];
            Array.Fill(dst, (byte)0xAA);
            fixed (float* px = x)
            fixed (byte* pd = dst)
                Qd8.QuantizeRow(px, n, pd, kp, out zp, out inv);
            Assert.Equal(expected, dst[..n]);
            Assert.All(dst[n..], b => Assert.Equal(0, b));
            Assert.Equal(ezp, zp);
            Assert.Equal(einv, inv);
        }
    }
}
