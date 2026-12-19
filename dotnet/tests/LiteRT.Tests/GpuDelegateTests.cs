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
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).Build();
        // Graphs with dynamic tensors reject a static-shape delegate (ApplicationError) and stay on the CPU.
        totalNodes = it.PrimarySubgraph.ExecutionPlan.Count;
        var status = it.ModifyGraphWithDelegate(gpu);
        details = string.Join("; ", gpu.RejectedNodes.Values.Distinct().Take(3));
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
                Assert.True(MathF.Abs(expected[k] - actual[k]) <= tol * MathF.Max(1, MathF.Abs(expected[k])),
                    $"{name} output {o}[{k}]: {actual[k]} vs {expected[k]}");
        }
        return gpu.DelegatedNodes.Count;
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
        GoldenTests.Cases().Select(c => (string)c[0]).Where(n => !n.Contains('/') && !n.StartsWith("q_") && !n.Contains("hybrid"))
            .Select(n => new object[] { n });

    /// <summary>
    /// Every float golden model: the nodes the GPU delegate accepts must give upstream's outputs. Hybrid models are
    /// left out: the GPU runs their int8 weights dequantized in float, the CPU quantizes the activations.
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
