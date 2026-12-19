// HybridUtil.QuantizeRow split across threads (per-chunk min / max, then elementwise quantization) must produce the
// single-threaded bytes, scale and zero point.
using System.Runtime.InteropServices;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels.Ops;
using Xunit;

namespace LiteRT.Tests;

public unsafe class HybridQuantizeThreadTests
{
    [Theory]
    [InlineData(65536, true)]
    [InlineData(20001, true)]
    [InlineData(100003, false)]
    [InlineData(37 * 23 * 96, true)]
    public void ThreadedQuantizeRowMatchesSingleThreaded(int size, bool asymmetric)
    {
        var rng = new Random(size);
        float* v = (float*)NativeMemory.AlignedAlloc((nuint)size * 4, 64);
        byte* a = (byte*)NativeMemory.AlignedAlloc((nuint)size + 64, 64);
        byte* b = (byte*)NativeMemory.AlignedAlloc((nuint)size + 64, 64);
        try
        {
            for (int i = 0; i < size; i++) v[i] = (float)(rng.NextDouble() * 6 - 1.3);
            HybridUtil.QuantizeRow(v, size, a, size + 7, asymmetric, out float sa, out int za);
            using var ctx = new CpuBackendContext { MaxNumThreads = 4 };
            HybridUtil.QuantizeRow(v, size, b, size + 7, asymmetric, ctx, out float sb, out int zb);
            Assert.Equal(sa, sb);
            Assert.Equal(za, zb);
            Assert.True(new ReadOnlySpan<byte>(a, size + 7).SequenceEqual(new ReadOnlySpan<byte>(b, size + 7)));
        }
        finally
        {
            NativeMemory.AlignedFree(v);
            NativeMemory.AlignedFree(a);
            NativeMemory.AlignedFree(b);
        }
    }
}
