// Tests for the LiteRT CompiledModel API (port of litert/cc/litert_compiled_model_test.cc,
// adapted to golden models).
using Xunit;

namespace LiteRT.Tests;

public class CompiledModelTests
{
    private static string Golden(string name) => Path.Combine(GoldenTests.GoldenDir, name);

    [Theory]
    [InlineData("e2e_cnn")]
    [InlineData("e2e_mlp")]
    [InlineData("e2e_attention")]
    [InlineData("concat")]
    public void RunMatchesUpstream(string name)
    {
        var io = Npz.Load(Golden(name + ".npz"));
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Golden(name + ".tflite"));
        using var compiled = CompiledModel.Create(env, model, HardwareAccelerator.Cpu);
        Assert.True(model.NumSignatures >= 1);

        var inputs = compiled.CreateInputBuffers();
        var outputs = compiled.CreateOutputBuffers();
        // Signature inputs may be ordered differently from subgraph inputs: map via the tensor.
        var runner = compiled.Interpreter.GetSignatureRunner(model.GetSignature(0).Key == Model.DefaultSignatureKey ? null : model.GetSignature(0).Key)!;
        for (int i = 0; i < inputs.Length; i++)
        {
            var t = runner.InputTensor(i);
            int subgraphInput = compiled.Interpreter.Inputs.ToList().FindIndex(idx => compiled.Interpreter.Tensor(idx) == t);
            inputs[i].Write<byte>(io[$"input_{subgraphInput}"].Data);
        }
        compiled.Run(inputs, outputs);
        for (int o = 0; o < outputs.Length; o++)
        {
            var t = runner.OutputTensor(o);
            int subgraphOutput = compiled.Interpreter.Outputs.ToList().FindIndex(idx => compiled.Interpreter.Tensor(idx) == t);
            var expected = io[$"output_{subgraphOutput}"].AsFloat();
            var actual = outputs[o].ToArray<float>();
            Assert.Equal(expected.Length, actual.Length);
            for (int k = 0; k < expected.Length; k++) Assert.True(Math.Abs(expected[k] - actual[k]) < 1e-4, $"{name}[{k}]: {expected[k]} vs {actual[k]}");
        }
        Assert.True(compiled.LastInferenceDurationNanoseconds > 0);
        foreach (var b in inputs.Concat(outputs)) b.Dispose();
    }

    [Fact]
    public void ResizeInputTensorReallocates()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Golden("add.tflite"));
        using var compiled = CompiledModel.Create(env, model);
        compiled.ResizeInputTensor(0, [1, 3, 4, 5]);
        compiled.ResizeInputTensor(1, [1, 3, 4, 5]);
        var inputs = compiled.CreateInputBuffers();
        var outputs = compiled.CreateOutputBuffers();
        Assert.Equal([1, 3, 4, 5], outputs[0].TensorType.Layout.Dimensions);
        var a = Enumerable.Range(0, 60).Select(i => (float)i).ToArray();
        var b = Enumerable.Range(0, 60).Select(i => 0.5f).ToArray();
        inputs[0].Write<float>(a);
        inputs[1].Write<float>(b);
        compiled.Run(inputs, outputs);
        var r = outputs[0].ToArray<float>();
        for (int i = 0; i < 60; i++) Assert.Equal(i + 0.5f, r[i]);
    }

    [Fact]
    public void RejectsWrongInputCount()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Golden("relu.tflite"));
        using var compiled = CompiledModel.Create(env, model);
        var outputs = compiled.CreateOutputBuffers();
        var ex = Assert.Throws<LiteRtException>(() => compiled.Run([], outputs));
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, ex.Status);
    }

    [Fact]
    public void RejectsNonCpuAccelerator()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Golden("relu.tflite"));
        Assert.Throws<LiteRtException>(() => CompiledModel.Create(env, model, HardwareAccelerator.Gpu));
    }
}
