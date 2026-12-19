// Ported from tflite/kernels/perception/{max_pool_with_argmax,max_unpooling_2d,dense_image_warp}_test.cc: the
// perception custom ops (PerceptionOps.AddPerceptionOps) on models in tests/golden/perception (written by
// tools/golden/make_golden.py; the ai-edge-litert wheel does not register these ops, so the expected values are
// upstream's unit-test data).
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using LiteRT.Runtime.Kernels.Ops;
using Xunit;

namespace LiteRT.Tests;

public class PerceptionOpsTests
{
    private static Interpreter Load(string name, out FlatBufferModel model)
    {
        model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, "perception", name + ".tflite"));
        var resolver = new BuiltinOpResolver();
        PerceptionOps.AddPerceptionOps(resolver);
        var it = new InterpreterBuilder(model, resolver).Build();
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        return it;
    }

    public static IEnumerable<object[]> ArgmaxCases() =>
    [
        // MaxpoolWithArgMaxTest.SimpleTest (+ MaxUnpoolingOpTest.SimpleTest for the unpooled output).
        ["argmax_simple", new float[] { 0, 13, 2, 0, 0, 1, 4, 0 }, new[] { 1, 1, 2, 1 }, new float[] { 13, 4 }, new[] { 1, 6 }],
        // Strides2x1Test.
        ["argmax_strides2x1", new float[] { 1, 0, 0, 2, 3, 0, 0, 4, 5, 0, 0, 6, 7, 0, 0, 8 }, new[] { 1, 2, 2, 2 },
            new float[] { 3, 4, 0, 4, 7, 8, 0, 8 }, new[] { 4, 7, 2, 7, 12, 15, 10, 15 }],
        // Strides2x2Test.
        ["argmax_strides2x2", new float[] { 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 3, 0, 0, 4, 0, 0, 0, 0, 0, 5, 6, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 8 },
            new[] { 1, 2, 4, 1 }, new float[] { 1, 3, 4, 0, 0, 7, 6, 8 }, new[] { 0, 10, 13, 6, 16, 27, 20, 31 }],
        // Strides2x2UnfitTest.
        ["argmax_strides2x2_unfit", new float[] { 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 3, 0, 0, 4, 0, 0, 0, 0, 0, 5, 6, 0, 0, 0, 0, 0, 0, 7 },
            new[] { 1, 2, 4, 1 }, new float[] { 1, 3, 2, 4, 0, 0, 5, 7 }, new[] { 0, 10, 5, 13, 14, 16, 19, 27 }],
        // PaddingValidTest (+ MaxUnpoolingOpTest.PaddingValidTest).
        ["argmax_valid", new float[] { 0, 0, 0, 0, 0, 0, 7, 0, 0, 10, 0, 0, 0, 0, 0, 0, 20, 0, 0, 19 }, new[] { 1, 2, 2, 1 },
            new float[] { 7, 10, 20, 19 }, new[] { 6, 9, 16, 19 }],
        // PaddingValidUnfitTest.
        ["argmax_valid_unfit", new float[] { 0, 0, 0, 0, 0, 0, 7, 0, 0, 10, 0, 0, 0, 0, 0, 0, 20, 0, 0, 19, 24, 1, 2, 44 },
            new[] { 1, 2, 2, 1 }, new float[] { 7, 10, 24, 24 }, new[] { 6, 9, 20, 20 }],
    ];

    [Theory]
    [MemberData(nameof(ArgmaxCases))]
    public void MaxPoolWithArgmaxAndUnpooling(string name, float[] input, int[] outShape, float[] expected, int[] expectedIndices)
    {
        using var it = Load(name, out var model);
        using (model)
        {
            input.AsSpan().CopyTo(it.InputTensor(0).AsSpan<float>());
            Assert.Equal(TfLiteStatus.Ok, it.Invoke());
            Assert.Equal(outShape, it.OutputTensor(0).Dims);
            Assert.Equal(outShape, it.OutputTensor(1).Dims);
            Assert.Equal(expected, it.OutputTensor(0).AsSpan<float>().ToArray());
            Assert.Equal(expectedIndices, it.OutputTensor(1).AsSpan<int>().ToArray());
            if (it.Outputs.Count == 3)
            {
                // MaxUnpooling2D scatters each max back to its index (upstream's MaxUnpooling2D tests): the input
                // shape for SAME padding, (out − 1) · stride + filter for VALID.
                var un = it.OutputTensor(2);
                Assert.Equal(it.InputTensor(0).Dims, un.Dims);
                var want = new float[un.NumElements];
                for (int i = 0; i < expected.Length; i++) want[expectedIndices[i]] = expected[i];
                Assert.Equal(want, un.AsSpan<float>().ToArray());
            }
        }
    }

    private static readonly float[] Flow =
        [4, 10, 6, 10, 4, 2, 6, 6, 10, -4, 2, -2, 6, 8, 6, 0, 2, -2, 10, 6, 4, 4, 2, -4, -4, 10, -4, -4, -2, 6, 4, 6];

    [Fact]
    public void DenseImageWarpSimpleAndRound()
    {
        using var it = Load("warp", out var model);
        using (model)
        {
            // DenseImageWarpOpTest.SimpleTest.
            new float[] { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }.AsSpan().CopyTo(it.InputTensor(0).AsSpan<float>());
            Flow.AsSpan().CopyTo(it.InputTensor(1).AsSpan<float>());
            Assert.Equal(TfLiteStatus.Ok, it.Invoke());
            Assert.Equal([1, 4, 4, 1], it.OutputTensor(0).Dims);
            Assert.Equal(new float[] { 0, 0, 0, 0, 3, 3, 0, 3, 2, 0, 0, 3, 12, 15, 12, 0 }, it.OutputTensor(0).AsSpan<float>().ToArray());
            // RoundTest.
            new[] { 0.2f, 1.5f, 2.4f, 3.5f, 4.6f, 5.1f, 6.3f, 7.2f, 8.5f, 9.6f, 10.9f, 11.6f, 12.8f, 13.2f, 14.4f, 15.5f }.AsSpan()
                .CopyTo(it.InputTensor(0).AsSpan<float>());
            Assert.Equal(TfLiteStatus.Ok, it.Invoke());
            Assert.Equal(new[] { 0.2f, 0.2f, 0.2f, 0.2f, 3.5f, 3.5f, 0.2f, 3.5f, 2.4f, 0.2f, 0.2f, 3.5f, 12.8f, 15.5f, 12.8f, 0.2f },
                it.OutputTensor(0).AsSpan<float>().ToArray());
        }
    }

    [Fact]
    public void DenseImageWarpWithBatchAndChannel()
    {
        using var it = Load("warp_batch", out var model);
        using (model)
        {
            var x = it.InputTensor(0).AsSpan<float>();
            for (int i = 0; i < 96; i++) x[i] = i;
            float[] second = [2, -2, 10, 6, 4, 4, 2, -4, -4, 10, -4, -4, -2, 6, 4, 6];
            float[] first = Flow[..16];
            // Upstream's flow: [second half, first half] for batch 0, then the same for batch 1.
            float[] flow = [.. second, .. first, .. second, .. first];
            flow.AsSpan().CopyTo(it.InputTensor(1).AsSpan<float>());
            Assert.Equal(TfLiteStatus.Ok, it.Invoke());
            Assert.Equal([2, 4, 4, 3], it.OutputTensor(0).Dims);
            Assert.Equal(new float[]
            {
                6, 7, 8, 0, 1, 2, 0, 1, 2, 9, 10, 11, 36, 37, 38, 45, 46, 47, 36, 37, 38, 0, 1, 2, 0, 1, 2, 0,
                1, 2, 0, 1, 2, 0, 1, 2, 9, 10, 11, 21, 22, 23, 0, 1, 2, 9, 10, 11, 54, 55, 56, 48, 49, 50, 48, 49,
                50, 57, 58, 59, 84, 85, 86, 93, 94, 95, 84, 85, 86, 48, 49, 50, 48, 49, 50, 48, 49, 50, 48, 49, 50, 48, 49, 50,
                57, 58, 59, 69, 70, 71, 48, 49, 50, 57, 58, 59,
            }, it.OutputTensor(0).AsSpan<float>().ToArray());
        }
    }
}
