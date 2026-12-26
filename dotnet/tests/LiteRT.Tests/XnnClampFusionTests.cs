// Tests of the default mode's port of XNNPACK's clamp merging (src/subgraph.c optimize_common_subgraphs_merge_clamps):
// Subgraph.FuseXnnClamps folds RELU-like / MAXIMUM / MINIMUM-with-a-scalar nodes into the bounds of the op producing
// their input when XNNPACK's delegate subgraph would.
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using LiteRT.Schema.Tflite;
using Xunit;

namespace LiteRT.Tests;

public unsafe class XnnClampFusionTests
{
    private sealed record Node(BuiltinOperator Op, int[] Inputs, int[] Outputs, object? Params = null);

    /// <summary>Tensor 0: input [1, 2, 2, 1]; tensor 1: MAX_POOL_2D 2x2 output [1, 1, 1, 1]; tensors 2.. as given
    /// (shape [1, 1, 1, 1]); constant scalar <paramref name="scalarTensor"/> = <paramref name="scalar"/> if &gt;= 0.</summary>
    private static (uint[] Bits, int Fused) Run(bool exact, int tensors, Node[] nodes, int[] outputs, int scalarTensor = -1, float scalar = 0)
    {
        var it = new Interpreter(new DefaultErrorReporter());
        float* c = (float*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc(64, 64);
        try
        {
            it.AddSubgraphs(1);
            var sg = it.PrimarySubgraph;
            sg.AddTensors(tensors, out int t0);
            Assert.Equal(0, t0);
            sg.SetTensorParametersReadWrite(0, TfLiteType.Float32, "in", [1, 2, 2, 1], new TfLiteQuantization());
            for (int t = 1; t < tensors; t++)
            {
                if (t == scalarTensor)
                {
                    *c = scalar;
                    sg.SetTensorParametersReadOnly(t, TfLiteType.Float32, "c", [1], new TfLiteQuantization(), (byte*)c, 4, null);
                }
                else sg.SetTensorParametersReadWrite(t, TfLiteType.Float32, $"t{t}", [1, 1, 1, 1], new TfLiteQuantization());
            }
            var resolver = new BuiltinOpResolver();
            sg.AddNodeWithParameters([0], [1], [], default, false, new TfLitePoolParams
            {
                Padding = TfLitePadding.Valid, StrideHeight = 2, StrideWidth = 2, FilterHeight = 2, FilterWidth = 2,
            }, resolver.FindOp(BuiltinOperator.MaxPool2D, 1)!);
            foreach (var n in nodes) sg.AddNodeWithParameters(n.Inputs, n.Outputs, [], default, false, n.Params, resolver.FindOp(n.Op, 1)!);
            sg.SetInputs([0]);
            sg.SetOutputs(outputs);
            it.ApplyOptions(new InterpreterOptions { ExactRequantization = exact });
            Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
            it.InputTensor(0).AsSpan<float>().Fill(-0f); // the maximum is -0: the pool clamps with maxps(-0, 0) = +0, the clamp node keeps -0
            Assert.Equal(TfLiteStatus.Ok, it.Invoke());
            var bits = outputs.Select(o => BitConverter.SingleToUInt32Bits(sg.Tensors[o].AsSpan<float>()[0])).ToArray();
            return (bits, sg.XnnFusedClampCount);
        }
        finally
        {
            it.Dispose();
            System.Runtime.InteropServices.NativeMemory.AlignedFree(c);
        }
    }

    [Fact]
    public void ReluAfterAPoolIsMergedIntoItsBounds()
    {
        var nodes = new[] { new Node(BuiltinOperator.Relu, [1], [2]) };
        var (bits, fused) = Run(false, 3, nodes, [2]);
        Assert.Equal(1, fused);
        Assert.Equal(0u, bits[0]);
        (bits, fused) = Run(true, 3, nodes, [2]); // exact mode: the builtin kernels, separate nodes
        Assert.Equal(0, fused);
    }

    [Fact]
    public void ChainsAndScalarClampsMergeIntoTheSameProducer()
    {
        var (bits, fused) = Run(false, 4, [new Node(BuiltinOperator.Relu, [1], [2]), new Node(BuiltinOperator.Relu6, [2], [3])], [3]);
        Assert.Equal(2, fused);
        Assert.Equal(0u, bits[0]);
        // MAXIMUM(x, -0): a clamp at +0 (XNNPACK flags a zero scalar IS_ZERO), merged too.
        (bits, fused) = Run(false, 4, [new Node(BuiltinOperator.Maximum, [1, 2], [3])], [3], scalarTensor: 2, scalar: -0f);
        Assert.Equal(1, fused);
        Assert.Equal(0u, bits[0]);
    }

    [Fact]
    public void ClampsWhoseInputIsAnOutputOrHasOtherReadersStaySeparate()
    {
        // The pool output is a graph output: XNNPACK counts the external output as a consumer.
        var (bits, fused) = Run(false, 3, [new Node(BuiltinOperator.Relu, [1], [2])], [1, 2]);
        Assert.Equal(0, fused);
        Assert.Equal(0x80000000u, bits[0]);
        Assert.Equal(0x80000000u, bits[1]); // vmaxps(0, -0) keeps -0
        // Two readers.
        (bits, fused) = Run(false, 4, [new Node(BuiltinOperator.Relu, [1], [2]), new Node(BuiltinOperator.Relu6, [1], [3])], [2, 3]);
        Assert.Equal(0, fused);
        Assert.Equal(0x80000000u, bits[0]);
    }
}
