// TRANSPOSE fast paths (row copies, strided gathers, the batched blocked 2-D transpose) against a naive index map.
using System.Runtime.InteropServices;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels.Ops;
using Xunit;

namespace LiteRT.Tests;

public unsafe class TransposeTests
{
    private static IEnumerable<int[]> Perms(int n)
    {
        if (n == 1) { yield return [0]; yield break; }
        foreach (var p in Perms(n - 1))
            for (int i = 0; i < n; i++)
            {
                var q = new List<int>(p);
                q.Insert(i, n - 1);
                yield return q.ToArray();
            }
    }

    [Theory]
    [InlineData(new[] { 2, 9, 10, 11 }, 1)]
    [InlineData(new[] { 1, 16, 8, 12 }, 4)]
    [InlineData(new[] { 3, 32, 8, 20 }, 4)]
    [InlineData(new[] { 2, 7, 33 }, 4)]
    public void EveryPermutationMatchesNaive(int[] dims, int threads)
    {
        int rank = dims.Length;
        long n = 1; foreach (int d in dims) n *= d;
        var inT = new TfLiteTensor { Type = TfLiteType.Float32, Dims = dims, Bytes = n * 4, Data = (byte*)NativeMemory.AlignedAlloc((nuint)(n * 4), 64) };
        var outData = (byte*)NativeMemory.AlignedAlloc((nuint)(n * 4), 64);
        using var ctx = new CpuBackendContext { MaxNumThreads = threads };
        try
        {
            var src = new Span<float>(inT.Data, (int)n);
            for (int i = 0; i < n; i++) src[i] = i;
            foreach (var perm in Perms(rank))
            {
                var od = perm.Select(p => dims[p]).ToArray();
                var outT = new TfLiteTensor { Type = TfLiteType.Float32, Dims = od, Bytes = n * 4, Data = outData };
                TransposeKernel.Transpose(inT, outT, perm, ctx);
                var dst = new Span<float>(outData, (int)n);
                var oi = new int[rank];
                for (long k = 0; k < n; k++)
                {
                    long rem = k;
                    for (int d = rank - 1; d >= 0; d--) { oi[d] = (int)(rem % od[d]); rem /= od[d]; }
                    long si = 0;
                    var ii = new int[rank];
                    for (int d = 0; d < rank; d++) ii[perm[d]] = oi[d];
                    for (int d = 0; d < rank; d++) si = si * dims[d] + ii[d];
                    Assert.True(dst[(int)k] == src[(int)si], $"perm [{string.Join(",", perm)}] at {k}");
                }
            }
        }
        finally
        {
            NativeMemory.AlignedFree(inT.Data);
            NativeMemory.AlignedFree(outData);
        }
    }
}
