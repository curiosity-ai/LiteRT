// FLOAT16 SUB / DIV / RELU, which the builtin kernels reject and XNNPACK (upstream's default CPU path) runs: the
// default mode matches XNNPACK bit for bit (tools/golden/make_xnn_f16_golden.py: xnn_f16/binary_unary, the wheel's
// OpResolverType.AUTO), exact mode keeps the builtin kernels' refusal.
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using Xunit;

namespace LiteRT.Tests;

public sealed class XnnFloat16OpsTests
{
    private static string Golden(string ext) => Path.Combine(GoldenTests.GoldenDir, "xnn_f16", "binary_unary" + ext);

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void DefaultModeMatchesXnnpack(int threads)
    {
        var io = Npz.Load(Golden(".npz"));
        using var model = FlatBufferModel.BuildFromFile(Golden(".tflite"));
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).SetNumThreads(threads).Build();
        it.ApplyOptions(new InterpreterOptions { ExactRequantization = false });
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        for (int i = 0; i < 3; i++) io[$"input_{i}"].Data.CopyTo(it.InputTensor(i).AsBytes());
        Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        for (int i = 0; i < it.Outputs.Count; i++)
        {
            var expected = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(io[$"output_xnnpack_{i}"].Data).ToArray();
            var actual = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(it.OutputTensor(i).AsBytes()).ToArray();
            for (int k = 0; k < expected.Length; k++)
                Assert.True(expected[k] == actual[k], $"output {i} [{k}]: 0x{actual[k]:x4} vs 0x{expected[k]:x4}");
        }
    }

    [Fact]
    public void ExactModeRejectsThemLikeTheBuiltinKernels()
    {
        using var model = FlatBufferModel.BuildFromFile(Golden(".tflite"));
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver(), new DefaultErrorReporter()).Build();
        it.ApplyOptions(new InterpreterOptions { ExactRequantization = true });
        Assert.NotEqual(TfLiteStatus.Ok, SafeInvoke(it));
    }

    private static TfLiteStatus SafeInvoke(Interpreter it)
    {
        try
        {
            var s = it.AllocateTensors();
            return s != TfLiteStatus.Ok ? s : it.Invoke();
        }
        catch (TfLiteException)
        {
            return TfLiteStatus.Error;
        }
    }
}
