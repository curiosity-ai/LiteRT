// GPU delegate end to end (port of tflite/delegates/gpu on OpenCL): the delegated graph must reproduce upstream's
// CPU outputs within float tolerance. Runs on any OpenCL device (pocl in containers); returns early without one.
using LiteRT.Gpu;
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

    private static int RunGolden(string name, out string details, out int totalNodes, string? dir = null)
    {
        dir ??= GoldenTests.GoldenDir;
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(dir, name + ".tflite"));
        using var gpu = new GpuDelegate(new GpuDelegateOptions { AllowNonGpuDevices = true });
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).Build();
        // Graphs with dynamic tensors reject a static-shape delegate (ApplicationError) and stay on the CPU.
        totalNodes = it.PrimarySubgraph.ExecutionPlan.Count;
        var status = it.ModifyGraphWithDelegate(gpu);
        details = string.Join("; ", gpu.RejectedNodes.Values.Distinct().Take(3));
        if (status != TfLiteStatus.Ok || gpu.DelegatedNodes.Count == 0) return 0;
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        var io = Npz.Load(Path.Combine(dir, name + ".npz"));
        for (int i = 0; i < it.Inputs.Count; i++)
            if (io.TryGetValue($"input_{i}", out var arr) && it.InputTensor(i).Bytes == arr.Data.LongLength)
                arr.Data.CopyTo(it.InputTensor(i).AsBytes());
        Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        // The CPU rounds float16 runtime tensors to half precision between ops; the GPU keeps float32.
        bool halfTensors = false;
        foreach (var t in it.PrimarySubgraph.Tensors)
            if (t is { Type: TfLiteType.Float16, AllocationType: not TfLiteAllocationType.MmapRo }) halfTensors = true;
        float tol = halfTensors ? 2e-3f : 2e-4f;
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
