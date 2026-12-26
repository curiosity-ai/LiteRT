// Randomized checks of the blockwise int4 FULLY_CONNECTED in XNNPACK's arithmetic (FullyConnectedQb4w): the packed
// SIMD kernels of every variant this CPU can run equal the scalar reference of that variant bit for bit (the Avx512Vnni
// variant with and without the native vpdpbusd panels; the Kai variant everywhere, sdot on Arm64).
using System.Runtime.InteropServices;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using LiteRT.Runtime.Kernels.Ops;
using Xunit;

namespace LiteRT.Tests;

public unsafe class FullyConnectedQb4wTests
{
    private static TfLiteTensor NewTensor(TfLiteType type, int[] dims, long bytes)
    {
        var t = new TfLiteTensor { Type = type, Dims = dims, Bytes = bytes };
        t.Data = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(bytes, 1), 64);
        return t;
    }

    [Theory]
    [InlineData(0, 1)]
    [InlineData(0, 4)]
    [InlineData(1, 1)]
    [InlineData(1, 4)]
    [InlineData(2, 1)]
    [InlineData(2, 4)]
    [InlineData(3, 1)]
    [InlineData(3, 4)]
    [InlineData(4, 1)]
    [InlineData(4, 4)]
    public void PackedKernelsMatchReference(int variantIndex, int threads)
    {
        // 0 = Avx512Vnni, 1 = Avx2, 2 = Sse (FullyConnectedQb4w.Variant is internal); 3 = Avx512Vnni without the native
        // kernel (the managed AVX-512BW panels); 4 = Kai (KleidiAI's AArch64 dotprod arithmetic, portable kernel).
        var variant = variantIndex == 4 ? FullyConnectedQb4w.Variant.Kai : (FullyConnectedQb4w.Variant)(variantIndex % 3);
        if (!FullyConnectedQb4w.CanRun(variant)) return;
        bool disable = variantIndex == 3;
        FullyConnectedQb4w.DisableNative = disable;
        try { Run(variant, threads, disable); }
        finally { FullyConnectedQb4w.DisableNative = false; }
    }

    /// <summary>Where the CPU has AVX512-VNNI (and native code can run), multi-row Avx512Vnni FULLY_CONNECTED uses it.</summary>
    [Fact]
    public void NativeKernelIsUsedWhereAvailable()
    {
        if (FullyConnectedQb4w.Current != FullyConnectedQb4w.Variant.Avx512Vnni) return;
        Assert.Equal(LiteRT.Runtime.Kernels.Internal.Optimized.VnniInt8.IsSupported, FullyConnectedQb4w.UseNative);
    }

    private void Run(FullyConnectedQb4w.Variant variant, int threads, bool disable)
    {
        var rng = new Random(17 + (int)variant * 7 + threads + (disable ? 100 : 0));
        int[] ks = [32, 64, 96, 256, 512, 1024];
        int[] ns = [1, 7, 8, 16, 17, 33, 40, 70];
        using var cpu = new CpuBackendContext { MaxNumThreads = threads };
        // The worker threads inherit nothing thread-static: Eval reads UseNative on the calling thread only.
        using var sg = new Subgraph(new DefaultErrorReporter(), [], cpu, 0);
        for (int iter = 0; iter < 40; iter++)
        {
            int k = ks[rng.Next(ks.Length)];
            int bs = 32 << rng.Next(0, 4);
            while (k % bs != 0) bs >>= 1;
            int n = ns[rng.Next(ns.Length)];
            int rows = 1 + rng.Next(iter % 4 == 0 ? 40 : 13);
            int blocks = k / bs;
            var vals = new sbyte[n * k];
            for (int i = 0; i < vals.Length; i++) vals[i] = (sbyte)rng.Next(-8, 8);
            var filter = NewTensor(TfLiteType.Int4, [n, k], (long)n * k / 2);
            for (int i = 0; i < n * k; i += 2)
                filter.Data[i / 2] = (byte)((vals[i] & 0xF) | (vals[i + 1] << 4));
            var scale = NewTensor(TfLiteType.Float16, [n, blocks], (long)n * blocks * 2);
            for (int i = 0; i < n * blocks; i++)
                ((Half*)scale.Data)[i] = rng.Next(23) == 0 ? (Half)0 : (Half)(rng.NextDouble() * 0.05 + (iter % 5 == 0 ? 1e-6 : 0.002));
            var input = NewTensor(TfLiteType.Float32, [rows, k], (long)rows * k * 4);
            float mag = iter % 3 == 0 ? 1e-3f : 3f;
            for (int i = 0; i < rows * k; i++) ((float*)input.Data)[i] = (float)(rng.NextDouble() * 2 - (iter % 7 == 0 ? 0.1 : 1)) * mag;
            if (rows > 2) new Span<float>(input.Data + (long)k * 4, k).Clear(); // an all-zero row
            bool hasBias = rng.Next(2) == 0;
            var bias = hasBias ? NewTensor(TfLiteType.Float32, [n], n * 4) : null;
            if (bias != null) for (int i = 0; i < n; i++) ((float*)bias.Data)[i] = (float)(rng.NextDouble() - 0.5);
            var act = (TfLiteFusedActivation)(new[] { 0, 1, 2, 3 }[rng.Next(4)]);
            var p = new TfLiteFullyConnectedParams { Activation = act };
            KernelUtil.CalculateActivationRange(act, out float min, out float max);
            var output = NewTensor(TfLiteType.Float32, [rows, n], (long)rows * n * 4);
            var expected = new float[rows * n];
            fixed (sbyte* w = vals)
            fixed (float* e = expected)
                FullyConnectedQb4w.Reference(variant, (float*)input.Data, rows, k, w, (Half*)scale.Data, n, bs,
                    bias != null ? (float*)bias.Data : null, min, max, e);
            using (var d = new FullyConnectedQb4w.Data())
            {
                FullyConnectedQb4w.Prepare(filter, bs, scale, d, variant);
                FullyConnectedQb4w.Eval(sg.Context, p, input, bias, output, d);
            }
            var got = new ReadOnlySpan<float>(output.Data, rows * n).ToArray();
            for (int i = 0; i < got.Length; i++)
                Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(got[i]),
                    $"iter {iter} (rows {rows}, k {k}, n {n}, bs {bs}): [{i}] expected {expected[i]:R}, got {got[i]:R}");
            foreach (var t in new[] { filter, scale, input, bias, output }) if (t != null) NativeMemory.AlignedFree(t.Data);
        }
    }
}
