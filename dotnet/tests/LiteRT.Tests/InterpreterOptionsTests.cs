// InterpreterOptions: OptimizeMemoryForLargeTensors (dynamic allocation of large intermediates, released after
// their last use; lazy WHILE preparation) and PreserveAllTensors must not change results.
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using Xunit;

namespace LiteRT.Tests;

public class InterpreterOptionsTests
{
    private static byte[][] Run(string name, InterpreterOptions? options, out long arena, out Interpreter keep)
    {
        var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, name + ".tflite"));
        var it = new InterpreterBuilder(model, new BuiltinOpResolver()).SetNumThreads(1).Build();
        Assert.Equal(TfLiteStatus.Ok, it.ApplyOptions(options));
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        var io = Npz.Load(Path.Combine(GoldenTests.GoldenDir, name + ".npz"));
        for (int i = 0; i < it.Inputs.Count; i++)
            if (io.TryGetValue($"input_{i}", out var arr) && it.InputTensor(i).Bytes == arr.Data.LongLength)
                arr.Data.CopyTo(it.InputTensor(i).AsBytes());
        var outs = new byte[it.Outputs.Count][];
        for (int rep = 0; rep < 2; rep++)
        {
            Assert.Equal(TfLiteStatus.Ok, it.Invoke());
            for (int o = 0; o < outs.Length; o++) outs[o] = it.OutputTensor(o).AsBytes().ToArray();
        }
        arena = it.GetMemoryAllocInfo().arena;
        keep = it;
        return outs;
    }

    [Theory]
    [InlineData("e2e_cnn")]
    [InlineData("e2e_attention")]
    [InlineData("while_static")]
    [InlineData("while_keras_lstm_seq")]
    [InlineData("if_static")]
    [InlineData("conv3d")]
    [InlineData("q_conv2d")]
    public unsafe void OptimizeMemoryForLargeTensorsKeepsResults(string name)
    {
        var expected = Run(name, null, out long baseArena, out var a);
        var opts = new InterpreterOptions();
        opts.OptimizeMemoryForLargeTensors(64);
        Assert.True(opts.EnsureDynamicTensorsAreReleased);
        var got = Run(name, opts, out long arena, out var b);
        Assert.Equal(expected.Length, got.Length);
        for (int o = 0; o < got.Length; o++) Assert.Equal(expected[o], got[o]);
        Assert.True(arena <= baseArena, $"arena {arena} > {baseArena}");
        if (name == "e2e_cnn") Assert.True(arena < baseArena, $"large tensors stayed in the arena ({arena} B)");
        // Intermediate dynamic tensors are released after their last use.
        var sg = b.PrimarySubgraph;
        for (int i = 0; i < sg.Tensors.Count; i++)
        {
            var t = sg.Tensor(i);
            if (t.AllocationType == TfLiteAllocationType.Dynamic && !sg.Inputs.Contains(i) && !sg.Outputs.Contains(i)
                && t.Type is not (TfLiteType.String or TfLiteType.Resource) && sg.Context != null && IsIntermediate(sg, i))
                Assert.True(t.Data == null, $"{name}: tensor {i} ({t.Name}) still allocated");
        }
        a.Dispose();
        b.Dispose();
    }

    private static bool IsIntermediate(Subgraph sg, int tensor)
    {
        bool produced = false;
        foreach (int ni in sg.ExecutionPlan)
            if (sg.NodeAndRegistration(ni).Item1.Outputs.Contains(tensor)) produced = true;
        return produced;
    }

    [Fact]
    public void PreserveAllTensorsOption()
    {
        var expected = Run("e2e_cnn", null, out long baseArena, out var a);
        var got = Run("e2e_cnn", new InterpreterOptions { PreserveAllTensors = true }, out long arena, out var b);
        for (int o = 0; o < got.Length; o++) Assert.Equal(expected[o], got[o]);
        Assert.True(b.PrimarySubgraph.PreserveAllTensors);
        Assert.True(arena >= baseArena);
        a.Dispose();
        b.Dispose();
    }
}
