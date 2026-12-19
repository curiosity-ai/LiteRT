// Randomized checks that optimized (SIMD) helpers equal their scalar reference formulas exactly.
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
}
