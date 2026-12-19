// The MediaPipe custom ops on the CPU (MediaPipeOps, registered by BuiltinOpResolver): goldens mp_* hold XNNPACK's
// outputs (upstream's only CPU implementation of them). GoldenTests compares the float outputs; the argmax indices are
// int32 bits in a float32 tensor, so they are compared bit for bit here.
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using Xunit;

namespace LiteRT.Tests;

public class MediaPipeOpsTests
{
    [Theory]
    [InlineData("mp_argmax_unpool")]
    [InlineData("mp_argmax_unpool_3x2")]
    [InlineData("mp_argmax_same")]
    public void ArgmaxIndicesMatchXnnpackBitForBit(string name)
    {
        var io = Npz.Load(Path.Combine(GoldenTests.GoldenDir, name + ".npz"));
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, name + ".tflite"));
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).Build();
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        io["input_0"].Data.CopyTo(it.InputTensor(0).AsBytes());
        Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        var expected = io["output_1"].Data;
        var actual = it.OutputTensor(1).AsBytes().ToArray();
        Assert.Equal(expected, actual);
        // Window indices are small integers (column-major kx · filter_height + ky).
        Assert.All(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, int>(actual).ToArray(), k => Assert.InRange(k, 0, 5));
    }

    [Fact]
    public void PerceptionOpsReplaceTheMediaPipeUnpooling()
    {
        var r = new BuiltinOpResolver();
        Assert.Equal("MaxUnpooling2D", r.FindOp("MaxUnpooling2D", 1)!.CustomName);
        var before = r.FindOp("MaxUnpooling2D", 1);
        LiteRT.Runtime.Kernels.Ops.PerceptionOps.AddPerceptionOps(r);
        Assert.NotSame(before, r.FindOp("MaxUnpooling2D", 1));
    }
}
