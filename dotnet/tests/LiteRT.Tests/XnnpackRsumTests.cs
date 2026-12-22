// The default float SUM / MEAN over rows reproduces XNNPACK's f32 rsum micro-kernels bit for bit
// (golden: tools/golden/xnnpack_f32_rsum_golden.c, run against the pinned XNNPACK sources), and exact mode adds in
// upstream's order (optimized_ops::ReduceImpl).
using System.Text.Json;
using LiteRT.Runtime.Kernels.Ops;
using Xunit;

namespace LiteRT.Tests;

public class XnnpackRsumTests
{
    private static float[] Row(ref uint s, int n)
    {
        var x = new float[n];
        for (int i = 0; i < n; i++)
        {
            s = unchecked(s * 1664525u + 1013904223u);
            x[i] = ((int)(s >> 8) - (1 << 23)) / (float)(1 << 23) * (1 + (s & 7));
        }
        return x;
    }

    [Fact]
    public void MatchesXnnpackKernels()
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "golden", "xnnpack_f32_rsum.json")));
        uint s = 12345;
        int checkedRows = 0;
        foreach (var c in doc.RootElement.EnumerateArray())
        {
            var x = Row(ref s, c.GetProperty("n").GetInt32());
            Assert.Equal(c.GetProperty("avx512").GetUInt32(), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsumAvx512(x)));
            Assert.Equal(c.GetProperty("avx").GetUInt32(), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsumAvx(x)));
            checkedRows++;
        }
        Assert.Equal(260, checkedRows);
    }

    [Fact]
    public void SequentialSumAddsInOrder()
    {
        uint s = 7;
        var x = Row(ref s, 100);
        float expected = x[0];
        for (int i = 1; i < x.Length; i++) expected += x[i];
        Assert.Equal(expected, ReduceKernel.SequentialSum(x));
        Assert.Equal(0.0f, ReduceKernel.SequentialSum([]));
    }
}
