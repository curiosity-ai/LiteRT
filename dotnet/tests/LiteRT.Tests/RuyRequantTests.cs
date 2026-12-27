// ruy's x86 and aarch64 requantization (RuyRequantEpilogue): the 16-lane AVX-512 path equals the scalar transcription, including
// left shifts that wrap, right shifts up to 31 and the overflow branch of the rounding right shift.
using LiteRT.Runtime.Kernels.Internal.Optimized;
using Xunit;

namespace LiteRT.Tests;

public unsafe class RuyRequantTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void VectorPathMatchesScalar(int seed)
    {
        var rng = new Random(seed);
        const int rows = 7;
        int[] eb = new int[16], m = new int[16], sh = new int[16], ls = new int[16], rs = new int[16];
        for (int j = 0; j < 16; j++)
        {
            eb[j] = rng.Next(int.MinValue, int.MaxValue);
            m[j] = j is 0 or 3 ? int.MaxValue : (1 << 30) + rng.Next(0, 1 << 30);
            sh[j] = j < 3 ? 2 - j * 16 : j == 3 ? -5 : rng.Next(-31, 8); // j = 3: the overflow branch
            ls[j] = Math.Max(sh[j], 0);
            rs[j] = Math.Max(-sh[j], 0);
        }
        var acc = new int[rows * 16];
        for (int i = 0; i < acc.Length; i++)
            acc[i] = (i % 5) switch { 0 => int.MaxValue - eb[i % 16], 1 => rng.Next(-1000, 1000), _ => rng.Next(int.MinValue, int.MaxValue) };
        var got = new sbyte[rows * 16];
        fixed (int* pe = eb, pm = m, ps = sh, pl = ls, pr = rs, pa = acc) fixed (sbyte* pg = got)
        {
            var epi = new RuyRequantEpilogue
            {
                Stage = new Int8OutputStage { EffectiveBias = pe, Multiplier = pm, Shift = ps, LeftShift = pl, RightShift = pr, OutputOffset = -3, ActMin = -128, ActMax = 127 },
                C = pg, Ldc = 16,
            };
            epi.Apply(rows, 16, pa, 0, 0, null);
        }
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < 16; j++)
            {
                int v = Math.Clamp(RuyRequantEpilogue.Multiply(unchecked(acc[r * 16 + j] + eb[j]), m[j], sh[j]) - 3, -128, 127);
                Assert.Equal((sbyte)v, got[r * 16 + j]);
            }
    }

    [Fact]
    public void SecondStageTiesRoundUp()
    {
        // -3 · 2^30 / 2^31 = -1.5: both stage 1 roundings give -1; then -1 / 2 = -0.5 rounds up to 0 in ruy, away from
        // zero to -1 in reference_ops' MultiplyByQuantizedMultiplier.
        Assert.Equal(0, RuyRequantEpilogue.MultiplyX86(-3, 1 << 30, -1));
        Assert.Equal(-1, LiteRT.Runtime.Kernels.Internal.QuantizationUtil.MultiplyByQuantizedMultiplier(-3, 1 << 30, -1));
        Assert.Equal(1, RuyRequantEpilogue.MultiplyX86(3, 1 << 30, -1));
    }

    [Fact]
    public void Arm64KernelsTruncateTheFirstStage()
    {
        // ruy's aarch64 sqdmulh truncates: -3 · 2^30 / 2^31 = -1.5 -> -2, then srshl by 1: (-2 + 1) >> 1 = -1;
        // 3 · 2^30 / 2^31 = 1.5 -> 1, (1 + 1) >> 1 = 1; 5 · 2^30 / 2^31 = 2.5 -> 2 (x86: 3), shift 0.
        Assert.Equal(-1, RuyRequantEpilogue.MultiplyArm64(-3, 1 << 30, -1));
        Assert.Equal(1, RuyRequantEpilogue.MultiplyArm64(3, 1 << 30, -1));
        Assert.Equal(2, RuyRequantEpilogue.MultiplyArm64(5, 1 << 30, 0));
        Assert.Equal(3, RuyRequantEpilogue.MultiplyX86(5, 1 << 30, 0));
        Assert.Equal(int.MaxValue, RuyRequantEpilogue.MultiplyArm64(int.MinValue, int.MinValue, 0));
    }
}
