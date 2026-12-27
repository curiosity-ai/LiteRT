// GPU delegate end to end (port of tflite/delegates/gpu on OpenCL): the delegated graph must reproduce upstream's
// CPU outputs within float tolerance. Runs on any OpenCL device (pocl in containers); returns early without one.
using LiteRT.Gpu;
using LiteRT.Gpu.Tasks;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using LiteRT.Schema.Tflite;
using Xunit;
using Xunit.Abstractions;

namespace LiteRT.Tests;

public class GpuDelegateTests(ITestOutputHelper output)
{
    private static bool HaveOpenCL() => GpuClTests.Env() is { } e && Dispose(e);
    private static bool Dispose(IDisposable d) { d.Dispose(); return true; }

    /// <summary>Runs a golden model with the GPU delegate; returns the number of delegated nodes (0 = nothing delegated).</summary>
    private static int RunGolden(string name, out string details) => RunGolden(name, out details, out _);

    private static int RunGolden(string name, out string details, out int totalNodes, string? dir = null,
        int maxPartitions = 1, List<BuiltinOperator>? plan = null, float? tolerance = null)
    {
        dir ??= GoldenTests.GoldenDir;
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(dir, name + ".tflite"));
        using var gpu = new GpuDelegate(new GpuDelegateOptions { AllowNonGpuDevices = true, MaxDelegatedPartitions = maxPartitions });
        var errors = new DefaultErrorReporter();
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver(), errors).Build();
        // Graphs with dynamic tensors reject a static-shape delegate (ApplicationError) and stay on the CPU.
        totalNodes = it.PrimarySubgraph.ExecutionPlan.Count;
        var status = it.ModifyGraphWithDelegate(gpu);
        details = string.Join("; ", gpu.RejectedNodes.Values.Distinct().Take(3));
        // A kernel that fails to build (an OpenCL compile error) is a failure, not a refusal.
        AssertNoBuildFailure(errors);
        if (status != TfLiteStatus.Ok || gpu.DelegatedNodes.Count == 0) return 0;
        plan?.AddRange(it.PrimarySubgraph.ExecutionPlan.Select(n => it.PrimarySubgraph.NodeAndRegistration(n).registration.BuiltinCode));
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        var io = Npz.Load(Path.Combine(dir, name + ".npz"));
        for (int i = 0; i < it.Inputs.Count; i++)
            if (io.TryGetValue($"input_{i}", out var arr) && it.InputTensor(i).Bytes == arr.Data.LongLength)
                arr.Data.CopyTo(it.InputTensor(i).AsBytes());
        // Stateful cases record the outputs after `invokes` invocations.
        int invokes = io.TryGetValue("invokes", out var inv) ? BitConverter.ToInt32(inv.Data, 0) : 1;
        for (int k = 0; k < invokes; k++) Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        // The CPU rounds float16 runtime tensors to half precision between ops; the GPU keeps float32.
        bool halfTensors = false;
        foreach (var t in it.PrimarySubgraph.Tensors)
            if (t is { Type: TfLiteType.Float16, AllocationType: not TfLiteAllocationType.MmapRo }) halfTensors = true;
        float tol = tolerance ?? (halfTensors ? 2e-3f : 2e-4f);
        for (int o = 0; o < it.Outputs.Count; o++)
        {
            if (!io.TryGetValue($"output_{o}", out var exp) || exp.Kind != 'f' || exp.ElementSize != 4) continue;
            var expected = exp.AsFloat();
            var actual = it.OutputTensor(o).AsSpan<float>();
            Assert.Equal(expected.Length, actual.Length);
            for (int k = 0; k < expected.Length; k++)
                Assert.True(expected[k] == actual[k] || MathF.Abs(expected[k] - actual[k]) <= tol * MathF.Max(1, MathF.Abs(expected[k])),
                    $"{name} output {o}[{k}]: {actual[k]} vs {expected[k]}"); // == : infinities
        }
        return gpu.DelegatedNodes.Count;
    }

    /// <summary>A delegate that refuses a graph (e.g. a per-channel quantized runtime tensor) fails its Prepare like
    /// upstream; one whose OpenCL program fails to build must fail the test instead of counting as "not delegated".</summary>
    internal static void AssertNoBuildFailure(DefaultErrorReporter errors)
    {
        var failure = errors.Messages.FirstOrDefault(m => m.Contains("Failed to build program", StringComparison.Ordinal));
        Assert.True(failure == null, failure);
    }

    [Fact]
    public void DelegateChainRunsFullyOnTheGpu()
    {
        if (!HaveOpenCL()) return;
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, "delegate_chain.tflite"));
        using var gpu = new GpuDelegate(new GpuDelegateOptions { AllowNonGpuDevices = true });
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).AddDelegate(gpu).Build();
        Assert.True(it.PrimarySubgraph.IsFullyDelegated);
        Assert.Single(it.PrimarySubgraph.ExecutionPlan);
        Assert.Equal(BuiltinOperator.Delegate, it.PrimarySubgraph.NodeAndRegistration(it.PrimarySubgraph.ExecutionPlan[0]).registration.BuiltinCode);
        Assert.Equal(7, RunGolden("delegate_chain", out _));
    }

    /// <summary>Intermediate values with disjoint lifetimes share device buffers (GREEDY_BEST).</summary>
    [Fact]
    public void IntermediateBuffersAreShared()
    {
        if (!HaveOpenCL()) return;
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, "e2e_cnn.tflite"));
        using var gpu = new GpuDelegate(new GpuDelegateOptions { AllowNonGpuDevices = true });
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).AddDelegate(gpu).Build();
        var (shared, unshared) = gpu.IntermediateBytes;
        Assert.True(shared > 0 && shared < unshared, $"{shared} vs {unshared}");
        Assert.Equal(9, RunGolden("e2e_cnn", out _));
    }

    /// <summary>merge_padding_with_convolution: the two PADs fold into the convolutions (two GPU operations remain).</summary>
    [Fact]
    public void ZeroPaddingMergesIntoConvolutions()
    {
        if (!HaveOpenCL()) return;
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, "pad_then_valid_conv.tflite"));
        using var gpu = new GpuDelegate(new GpuDelegateOptions { AllowNonGpuDevices = true });
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).AddDelegate(gpu).Build();
        Assert.Equal(2, gpu.Operations.Count);
        Assert.Equal(4, RunGolden("pad_then_valid_conv", out _));
    }

    /// <summary>
    /// remove_degenerate_upsampling drops the same-size RESIZE_BILINEAR; make_padding_from_concat turns both CONCATs
    /// with constant zeros into PADs. Outputs match upstream.
    /// </summary>
    [Fact]
    public void NoopRemovalAndPaddingFromConcat()
    {
        if (!HaveOpenCL()) return;
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, "gpu_noop_transforms.tflite"));
        using var gpu = new GpuDelegate(new GpuDelegateOptions { AllowNonGpuDevices = true });
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).AddDelegate(gpu).Build();
        output.WriteLine(string.Join(", ", gpu.Operations));
        Assert.Equal(6, gpu.Operations.Count);
        Assert.Equal(2, gpu.Operations.Count(o => o == nameof(PadOperation)));
        Assert.DoesNotContain(gpu.Operations, o => o.Contains("Concat") || o.Contains("Resize"));
        Assert.Equal(7, RunGolden("gpu_noop_transforms", out _));
    }

    /// <summary>
    /// Full-kernel LSTM (lstm_parser.cc): the three batch-1 LSTM ops run on the GPU, their variable state written back
    /// after every invoke, and after three invokes match upstream. Batched LSTMs (lstm_variants) stay on the CPU.
    /// </summary>
    [Fact]
    public void LstmRunsOnTheGpuWithState()
    {
        if (!HaveOpenCL()) return;
        Assert.Equal(3, RunGolden("lstm_batch1", out _, out int nodes));
        Assert.Equal(3, nodes);
        // int8 weights (FULLY_CONNECTED_INT8 upstream): the GPU computes in float, the CPU's hybrid kernel quantizes the
        // inputs on the fly, so outputs agree to the input quantization error only.
        Assert.Equal(2, RunGolden("lstm_hybrid_batch1", out _, out _, tolerance: 3e-2f));
        // BASIC kernel: the float LSTM is delegated, the quantized one (int16 state) stays on the CPU.
        Assert.Equal(1, RunGolden("lstm_basic", out _, out _));
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, "lstm_variants.tflite"));
        using var gpu = new GpuDelegate(new GpuDelegateOptions { AllowNonGpuDevices = true });
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).AddDelegate(gpu).Build();
        Assert.Contains(gpu.RejectedNodes.Values, r => r.Contains("Batched execution"));
    }

    /// <summary>
    /// fuse_mul_to_conv / fuse_add_to_conv: the five MUL / ADD nodes fold into the convolutions, depthwise and FC
    /// (5 GPU operations for 11 nodes); outputs match upstream within float tolerance.
    /// </summary>
    [Fact]
    public void ConvolutionsAbsorbMulAndAdd()
    {
        if (!HaveOpenCL()) return;
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, "gpu_conv_fusions.tflite"));
        using var gpu = new GpuDelegate(new GpuDelegateOptions { AllowNonGpuDevices = true });
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).AddDelegate(gpu).Build();
        output.WriteLine(string.Join(", ", gpu.Operations));
        Assert.Equal(5, gpu.Operations.Count);
        Assert.Equal(11, RunGolden("gpu_conv_fusions", out _));
    }

    /// <summary>
    /// max_delegated_partitions: two GPU regions split by REVERSE_V2. With 1 only the larger region (4 nodes) is
    /// delegated; with 2 both are, as two delegate kernels around the CPU node. Outputs match upstream either way.
    /// </summary>
    [Fact]
    public void SeveralPartitionsAreDelegated()
    {
        if (!HaveOpenCL()) return;
        var plan = new List<BuiltinOperator>();
        Assert.Equal(4, RunGolden("two_gpu_regions", out _, out _, plan: plan));
        Assert.Equal([BuiltinOperator.Conv2D, BuiltinOperator.ReverseV2, BuiltinOperator.Delegate], plan);
        plan.Clear();
        Assert.Equal(5, RunGolden("two_gpu_regions", out _, out _, maxPartitions: 2, plan: plan));
        Assert.Equal([BuiltinOperator.Delegate, BuiltinOperator.ReverseV2, BuiltinOperator.Delegate], plan);
    }

    public static IEnumerable<object[]> FloatGoldens() =>
        GoldenTests.Cases().Select(c => (string)c[0]).Where(n => !n.Contains('/') && !n.StartsWith("q_") && !n.Contains("hybrid") && !n.StartsWith("xnn_qd8_"))
            .Select(n => new object[] { n });

    /// <summary>
    /// Every float golden model: the nodes the GPU delegate accepts must give upstream's outputs. Hybrid models
    /// (dynamically quantized xnn_qd8_ goldens too) are left out: the GPU runs their int8 weights dequantized in float,
    /// the CPU quantizes the activations.
    /// </summary>
    [Fact]
    public void FloatGoldenModelsMatchUpstreamWhereDelegated()
    {
        if (!HaveOpenCL()) return;
        int delegatedModels = 0, total = 0;
        var failures = new List<string>();
        foreach (var c in FloatGoldens())
        {
            string name = (string)c[0];
            total++;
            try
            {
                int n = RunGolden(name, out string why, out int nodes);
                if (n > 0) delegatedModels++;
                output.WriteLine($"{name}: {n}/{nodes} nodes on the GPU{(why.Length > 0 ? "; rejected: " + why : "")}");
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                failures.Add($"{name}: {e.Message.Split('\n')[0]}");
            }
        }
        output.WriteLine($"{delegatedModels} of {total} float golden models had nodes delegated to the GPU.");
        Assert.True(failures.Count == 0, string.Join("\n", failures));
        Assert.True(delegatedModels > 0);
    }

    /// <summary>
    /// Quantized mode (EnableQuantizedInference, upstream's default): int8 / uint8 golden models run on the GPU in float
    /// with QUANTIZE_AND_DEQUANTIZE after each quantized output. Results are not bit-exact with the integer kernels
    /// (upstream's GPU delegate is not either); outputs must stay within a few quantization steps.
    /// </summary>
    [Fact]
    public void QuantizedGoldenModelsRunOnTheGpu()
    {
        if (!HaveOpenCL()) return;
        int delegatedModels = 0;
        var failures = new List<string>();
        foreach (var name in GoldenTests.Cases().Select(c => (string)c[0]).Where(n => !n.Contains('/') && n.StartsWith("q_")))
        {
            try
            {
                var (n, nodes, maxSteps, why) = RunQuantized(name);
                if (n > 0) delegatedModels++;
                output.WriteLine($"{name}: {n}/{nodes} nodes on the GPU, max diff {maxSteps:F2} quantization steps{(why.Length > 0 ? "; rejected: " + why : "")}");
                if (n > 0 && maxSteps > QuantStepTolerance(name)) failures.Add($"{name}: {maxSteps:F2} steps");
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                failures.Add($"{name}: {e.Message.Split('\n')[0]}");
            }
        }
        output.WriteLine($"{delegatedModels} quantized golden models had nodes delegated to the GPU.");
        Assert.True(failures.Count == 0, string.Join("\n", failures));
        Assert.True(delegatedModels > 0);
    }

    /// <summary>A few steps per model; q_e2e_mobilenet_v2's differences compound through 18 layers (upstream's XNNPACK
    /// path differs from the reference kernels by 7 steps on it too).</summary>
    private static double QuantStepTolerance(string name) => name == "q_e2e_mobilenet_v2" ? 8 : 3;

    /// <summary>Runs a quantized golden with the GPU delegate; the max output difference in units of the output's scale.</summary>
    private static (int Delegated, int Nodes, double MaxSteps, string Why) RunQuantized(string name)
    {
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, name + ".tflite"));
        using var gpu = new GpuDelegate(new GpuDelegateOptions { AllowNonGpuDevices = true });
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).Build();
        int nodes = it.PrimarySubgraph.ExecutionPlan.Count;
        var status = it.ModifyGraphWithDelegate(gpu);
        string why = string.Join("; ", gpu.RejectedNodes.Values.Distinct().Take(3));
        if (status != TfLiteStatus.Ok || gpu.DelegatedNodes.Count == 0) return (0, nodes, 0, why);
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        var io = Npz.Load(Path.Combine(GoldenTests.GoldenDir, name + ".npz"));
        for (int i = 0; i < it.Inputs.Count; i++)
            if (io.TryGetValue($"input_{i}", out var arr) && it.InputTensor(i).Bytes == arr.Data.LongLength)
                arr.Data.CopyTo(it.InputTensor(i).AsBytes());
        int invokes = io.TryGetValue("invokes", out var inv) ? BitConverter.ToInt32(inv.Data, 0) : 1;
        for (int k = 0; k < invokes; k++) Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        double maxSteps = 0;
        for (int o = 0; o < it.Outputs.Count; o++)
        {
            if (!io.TryGetValue($"output_{o}", out var exp)) continue;
            var t = it.OutputTensor(o);
            var act = new NpyArray(exp.Dtype, exp.Shape, t.AsBytes().ToArray());
            // Steps of an 8-bit grid: one LSB for int8 / uint8, 256 LSBs for int16 (e.g. a CPU op after the partition
            // with an int16 output), max|x| / 127 for float outputs.
            double step = exp.Kind == 'f' ? Math.Max(1e-6, MaxAbs(exp) / 127.0) : exp.ElementSize == 2 ? 256 : 1;
            for (long i = 0; i < exp.Count; i++) maxSteps = Math.Max(maxSteps, Math.Abs(exp.Get(i) - act.Get(i)) / step);
        }
        return (gpu.DelegatedNodes.Count, nodes, maxSteps, why);
    }

    private static double MaxAbs(NpyArray a)
    {
        double m = 0;
        for (long i = 0; i < a.Count; i++) m = Math.Max(m, Math.Abs(a.Get(i)));
        return m;
    }

    /// <summary>Float real networks of LITERT_EXTRA_GOLDEN_DIR (f_*: e.g. Keras applications), when set.</summary>
    [Fact]
    public void ExtraFloatModelsMatchUpstreamWhereDelegated()
    {
        if (GoldenTests.ExtraDir is not { } dir || !HaveOpenCL()) return;
        foreach (var f in Directory.GetFiles(dir, "f_*.tflite").Order())
        {
            string name = Path.GetFileNameWithoutExtension(f);
            int n = RunGolden(name, out string why, out int nodes, dir);
            output.WriteLine($"{name}: {n}/{nodes} nodes on the GPU{(why.Length > 0 ? "; rejected: " + why : "")}");
        }
    }
}

public class GpuCustomOpsTests
{
    private static bool HaveOpenCL() => GpuClTests.Env() is { } e && Dispose(e);
    private static bool Dispose(IDisposable d) { d.Dispose(); return true; }

    private static Interpreter Delegated(string path, GpuDelegate gpu, out FlatBufferModel model, BuiltinOpResolver? resolver = null)
    {
        model = FlatBufferModel.BuildFromFile(path);
        var it = new InterpreterBuilder(model, resolver ?? new BuiltinOpResolver()).AddDelegate(gpu).Build();
        Assert.True(it.PrimarySubgraph.IsFullyDelegated, string.Join("; ", gpu.RejectedNodes.Values));
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        return it;
    }

    /// <summary>
    /// Convolution2DTransposeBias, MaxPoolingWithArgmax2D and MaxUnpooling2D run on the GPU and give XNNPACK's pooled,
    /// unpooled and deconvolved values. The GPU numbers each window row-major (ky · kw + kx) where XNNPACK numbers it
    /// column-major (kx · kh + ky), like upstream's two backends; both name the same maximum.
    /// </summary>
    [Theory]
    [InlineData("mp_argmax_unpool", 2, 2)]
    [InlineData("mp_argmax_unpool_3x2", 3, 2)]
    [InlineData("mp_argmax_same", 2, 2)]
    [InlineData("mp_deconv_same", 0, 0)]
    [InlineData("mp_deconv_valid", 0, 0)]
    public void MediaPipeOpsRunOnTheGpu(string name, int kh, int kw)
    {
        if (!HaveOpenCL()) return;
        var io = Npz.Load(Path.Combine(GoldenTests.GoldenDir, name + ".npz"));
        using var gpu = new GpuDelegate(new GpuDelegateOptions { AllowNonGpuDevices = true });
        using var it = Delegated(Path.Combine(GoldenTests.GoldenDir, name + ".tflite"), gpu, out var model);
        using (model)
        {
            io["input_0"].Data.CopyTo(it.InputTensor(0).AsBytes());
            Assert.Equal(TfLiteStatus.Ok, it.Invoke());
            for (int o = 0; o < it.Outputs.Count; o++)
            {
                var exp = io[$"output_{o}"];
                if (kh > 0 && o == 1)
                {
                    var xnn = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, int>(exp.Data).ToArray();
                    var act = it.OutputTensor(1).AsSpan<int>();
                    for (int i = 0; i < xnn.Length; i++)
                        Assert.Equal(xnn[i] % kh * kw + xnn[i] / kh, act[i]);
                    continue;
                }
                var e = exp.AsFloat();
                var a = it.OutputTensor(o).AsSpan<float>();
                for (int i = 0; i < e.Length; i++)
                    Assert.True(MathF.Abs(e[i] - a[i]) <= 2e-4f * MathF.Max(1, MathF.Abs(e[i])), $"{name} output {o}[{i}]: {a[i]} vs {e[i]}");
            }
        }
    }

    /// <summary>
    /// Upstream's GPU parser takes SAME padding from the input size ((5 − 1) % 2 → 2 rows, a 9×9 output) where the model
    /// and XNNPACK use TFLite's padding of a 10×10 output; the port leaves such a node on the CPU (XNNPACK's results).
    /// </summary>
    [Fact]
    public void TransposeConvWithAnotherOutputShapeStaysOnTheCpu()
    {
        if (!HaveOpenCL()) return;
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, "mp_deconv_same_k3.tflite"));
        using var gpu = new GpuDelegate(new GpuDelegateOptions { AllowNonGpuDevices = true });
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).AddDelegate(gpu).Build();
        Assert.Empty(gpu.DelegatedNodes);
        Assert.Contains(gpu.RejectedNodes.Values, r => r.Contains("differs from the computed [2, 9, 9, 3]"));
    }

    /// <summary>
    /// "Resampler" has no upstream CPU kernel. A static-shape delegate prepares every node before claiming any, so,
    /// as in upstream, the op needs a registration (MediaPipe apps register their own); a placeholder that cannot run
    /// stands in here. Bilinear sampling at the warp coordinates, zero outside the source (tasks/resampler.cc).
    /// </summary>
    [Fact]
    public void ResamplerRunsOnTheGpu()
    {
        if (!HaveOpenCL()) return;
        using var gpu = new GpuDelegate(new GpuDelegateOptions { AllowNonGpuDevices = true });
        var resolver = new BuiltinOpResolver();
        resolver.AddCustom("Resampler", new TfLiteRegistration
        {
            CustomName = "Resampler", Prepare = (c, n) => TfLiteStatus.Ok, Invoke = (c, n) => TfLiteStatus.Error,
        });
        using var it = Delegated(Path.Combine(GoldenTests.GoldenDir, "perception", "resampler.tflite"), gpu, out var model, resolver);
        using (model)
        {
            var rng = new Random(5);
            var x = it.InputTensor(0).AsSpan<float>();
            var w = it.InputTensor(1).AsSpan<float>();
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
            for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 8.5 - 1.25);
            Assert.Equal(TfLiteStatus.Ok, it.Invoke());
            var o = it.OutputTensor(0).AsSpan<float>();
            int B = 2, H = 5, W = 6, C = 3, OH = 4, OW = 3;
            var xs = x.ToArray();
            float At(int b, int yy, int xx, int c) => (uint)yy < (uint)H && (uint)xx < (uint)W ? xs[((b * H + yy) * W + xx) * C + c] : 0;
            for (int b = 0; b < B; b++)
                for (int y = 0; y < OH; y++)
                    for (int xx = 0; xx < OW; xx++)
                    {
                        float fx = w[((b * OH + y) * OW + xx) * 2], fy = w[((b * OH + y) * OW + xx) * 2 + 1];
                        int x0 = (int)MathF.Floor(fx), y0 = (int)MathF.Floor(fy);
                        float tx = fx - x0, ty = fy - y0;
                        for (int c = 0; c < C; c++)
                        {
                            float top = At(b, y0, x0, c) + (At(b, y0, x0 + 1, c) - At(b, y0, x0, c)) * tx;
                            float bot = At(b, y0 + 1, x0, c) + (At(b, y0 + 1, x0 + 1, c) - At(b, y0 + 1, x0, c)) * tx;
                            float e = top + (bot - top) * ty;
                            float a = o[((b * OH + y) * OW + xx) * C + c];
                            Assert.True(MathF.Abs(e - a) <= 1e-5f, $"[{b},{y},{xx},{c}]: {a} vs {e}");
                        }
                    }
        }
    }
}
