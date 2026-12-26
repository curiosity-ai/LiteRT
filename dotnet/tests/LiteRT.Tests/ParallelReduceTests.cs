// MEAN / SUM split across threads (QuantMean.TryEvalRowsParallel for int8, by row ranges;
// ReduceOps InnerColumns (exact mode) / XnnReduce (default mode) for float, by output column blocks) must give the same
// bytes as the single-threaded kernels.
using System.Runtime.InteropServices;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using LiteRT.Schema.Tflite;
using Xunit;

namespace LiteRT.Tests;

public unsafe class ParallelReduceTests
{
    /// <summary>Float reference: each output is the left-to-right sum over the reduced block, then / count (exact mode)
    /// or, in the default mode, XNNPACK's rdsum: (+0 + x0) + x1 ..., times 1 / count, added to +0.</summary>
    private static float[] FloatReference(int[] dims, int[] axes, bool sum, int seed, bool exact)
    {
        var rng = new Random(seed);
        long total = 1;
        foreach (int d in dims) total *= d;
        var x = new float[total];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 10 - 5);
        int lo = axes.Min(), hi = axes.Max();
        long outer = 1, red = 1, inner = 1;
        for (int d = 0; d < lo; d++) outer *= dims[d];
        for (int d = lo; d <= hi; d++) red *= dims[d];
        for (int d = hi + 1; d < dims.Length; d++) inner *= dims[d];
        var y = new float[outer * inner];
        for (long o = 0; o < outer; o++)
            for (long c = 0; c < inner; c++)
            {
                float a = exact ? x[o * red * inner + c] : 0.0f + x[o * red * inner + c];
                for (long r = 1; r < red; r++) a += x[(o * red + r) * inner + c];
                y[o * inner + c] = exact ? (sum ? a : a / red) : 0.0f + a * (sum ? 1.0f : 1.0f / red);
            }
        return y;
    }

    private static byte[] Run(int[] dims, int[] axes, bool int8, bool sum, bool keepDims, int threads, bool exact, int seed)
    {
        var it = new Interpreter(new DefaultErrorReporter());
        it.AddSubgraphs(1);
        var sg = it.PrimarySubgraph;
        sg.AddTensors(3, out int t0);
        var type = int8 ? TfLiteType.Int8 : TfLiteType.Float32;
        TfLiteQuantization Q(float s, int zp) => int8
            ? new TfLiteQuantization { Type = TfLiteQuantizationType.AffineQuantization, Params = new TfLiteAffineQuantization { Scale = [s], ZeroPoint = [zp] } }
            : new TfLiteQuantization();
        sg.SetTensorParametersReadWrite(t0, type, "in", dims, Q(0.07f, -9));
        int* ax = (int*)NativeMemory.AlignedAlloc((nuint)(axes.Length * 4 + 4), 64);
        try
        {
            for (int i = 0; i < axes.Length; i++) ax[i] = axes[i];
            sg.SetTensorParametersReadOnly(t0 + 1, TfLiteType.Int32, "axes", [axes.Length], new TfLiteQuantization(), (byte*)ax, axes.Length * 4, null);
            var outDims = new List<int>();
            for (int d = 0; d < dims.Length; d++)
                if (!axes.Contains(d)) outDims.Add(dims[d]);
                else if (keepDims) outDims.Add(1);
            sg.SetTensorParametersReadWrite(t0 + 2, type, "out", outDims.ToArray(), Q(sum ? 0.9f : 0.03f, 4));
            sg.AddNodeWithParameters([t0, t0 + 1], [t0 + 2], [], default, false, new TfLiteReducerParams { KeepDims = keepDims },
                new BuiltinOpResolver().FindOp(sum ? BuiltinOperator.Sum : BuiltinOperator.Mean, 1)!);
            sg.SetInputs([t0]);
            sg.SetOutputs([t0 + 2]);
            it.SetNumThreads(threads);
            it.ApplyOptions(new InterpreterOptions { ExactRequantization = exact });
            Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
            var rng = new Random(seed);
            if (int8) rng.NextBytes(it.InputTensor(0).AsBytes());
            else { var f = it.InputTensor(0).AsSpan<float>(); for (int i = 0; i < f.Length; i++) f[i] = (float)(rng.NextDouble() * 10 - 5); }
            Assert.Equal(TfLiteStatus.Ok, it.Invoke());
            return it.OutputTensor(0).AsBytes().ToArray();
        }
        finally
        {
            it.Dispose();
            NativeMemory.AlignedFree(ax);
        }
    }

    public static TheoryData<int[], int[]> Shapes() => new()
    {
        { new[] { 1, 7, 7, 1280 }, new[] { 1, 2 } },
        { new[] { 1, 13, 11, 70 }, new[] { 1, 2 } },
        { new[] { 1, 9, 300, 33 }, new[] { 1 } },
        { new[] { 2, 8, 8, 96 }, new[] { 1, 2 } },
        { new[] { 1, 64, 517 }, new[] { 1 } },
        { new[] { 1, 56, 56, 24 }, new[] { 1, 2 } },
        { new[] { 1, 112, 112, 16 }, new[] { 1, 2 } },
        { new[] { 1, 40, 30, 7 }, new[] { 1, 2 } },
        // Large enough for the int8 row split (>= 2^16 elements).
        { new[] { 1, 112, 112, 32 }, new[] { 1, 2 } },
        { new[] { 1, 60, 70, 67 }, new[] { 1, 2 } },
        { new[] { 1, 3, 1000, 100 }, new[] { 1, 2 } },
    };

    [Theory]
    [MemberData(nameof(Shapes))]
    public void ThreadedEqualsSingleThreaded(int[] dims, int[] axes)
    {
        int seed = dims.Sum() * 31 + axes.Sum();
        foreach (bool int8 in new[] { false, true })
            foreach (bool sum in new[] { false, true })
                foreach (bool exact in new[] { false, true })
                {
                    bool keep = (seed & 1) == 0;
                    var one = Run(dims, axes, int8, sum, keep, 1, exact, seed);
                    var four = Run(dims, axes, int8, sum, keep, 4, exact, seed);
                    Assert.Equal(one, four);
                    if (int8)
                    {
                        // Register-blocked column sums (single thread) == the row-by-row accumulation.
                        Runtime.Kernels.Ops.QuantMean.DisableColumnSums = true;
                        try { Assert.Equal(Run(dims, axes, int8, sum, keep, 1, exact, seed), one); }
                        finally { Runtime.Kernels.Ops.QuantMean.DisableColumnSums = false; }
                    }
                    if (!int8 && dims.Length - 1 > axes.Max())
                        Assert.Equal(MemoryMarshal.AsBytes(FloatReference(dims, axes, sum, seed, exact).AsSpan()).ToArray(), four);
                }
    }
}
