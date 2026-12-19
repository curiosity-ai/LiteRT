// Port of tflite/delegates/gpu/common/selectors/operation_selector.cc (GPUOperationFromNode), for the port's tasks.
using LiteRT.Gpu.Common;

namespace LiteRT.Gpu.Tasks;

public static class OperationSelector
{
    private static readonly Dictionary<OperationType, Func<Node, GpuOperation>> Extra = [];

    /// <summary>Registers the task for an operation type (tasks beyond elementwise plug in here).</summary>
    public static void Register(OperationType type, Func<Node, GpuOperation> factory) => Extra[type] = factory;

    public static GpuOperation FromNode(Node node)
    {
        if (Extra.TryGetValue(node.Type, out var f)) return f(node);
        return node.Type switch
        {
            OperationType.Abs or OperationType.Add or OperationType.Cast or OperationType.Ceil or OperationType.Copy or OperationType.Cos or OperationType.Div
                or OperationType.Elu or OperationType.Exp or OperationType.Floor or OperationType.FloorDiv
                or OperationType.FloorMod or OperationType.Gelu or OperationType.Prelu or OperationType.Equal
                or OperationType.NotEqual or OperationType.Greater or OperationType.GreaterEqual or OperationType.Less
                or OperationType.LessEqual or OperationType.LogicalAnd
                or OperationType.HardSwish or OperationType.Log or OperationType.Maximum or OperationType.Minimum
                or OperationType.Mul or OperationType.Neg or OperationType.Pow or OperationType.Relu or OperationType.Rsqrt
                or OperationType.Sigmoid or OperationType.Sign or OperationType.Sin or OperationType.Sqrt
                or OperationType.Square or OperationType.SquaredDiff or OperationType.Sub or OperationType.Tanh
                or OperationType.QuantizeAndDequantize
                => new ElementwiseOperation(node),
            OperationType.Convolution2D when ((Convolution2DAttributes)node.Attributes!).Groups > 1 => new GroupedConvolutionOperation(node),
            OperationType.Convolution2D => new Convolution2DOperation(node),
            OperationType.Slice => new SliceOperation(node),
            OperationType.Pack => new PackOperation(node),
            OperationType.Tile => new TileOperation(node),
            OperationType.MirrorPad => new MirrorPadOperation(node),
            OperationType.SpaceToDepth or OperationType.DepthToSpace => new SpaceDepthOperation(node),
            OperationType.Cumsum => new CumsumOperation(node),
            OperationType.Gather => new GatherOperation(node),
            OperationType.AddN => new AddNOperation(node),
            OperationType.Select => new SelectOperation(node),
            OperationType.OneHot => new OneHotOperation(node),
            OperationType.ConvolutionTransposed => new ConvolutionTransposedOperation(node),
            OperationType.DepthwiseConvolution => new DepthwiseConvolutionOperation(node),
            OperationType.FullyConnected => new FullyConnectedOperation(node),
            OperationType.Pooling2D => new Pooling2DOperation(node),
            OperationType.MaxUnpooling2D => new MaxUnpoolingOperation(node),
            OperationType.Resampler => new ResamplerOperation(node),
            OperationType.Softmax => new SoftmaxOperation(node),
            OperationType.Concat => new ConcatOperation(node),
            OperationType.Reshape => new ReshapeOperation(node),
            OperationType.Transpose => new TransposeOperation(node),
            OperationType.Pad => new PadOperation(node),
            OperationType.Mean or OperationType.ReduceSum or OperationType.ReduceProduct or OperationType.ReduceMaximum
                or OperationType.ReduceMinimum => new ReduceOperation(node),
            OperationType.Resize => new ResizeOperation(node),
            OperationType.BatchedMatMul => new MatMulOperation(node),
            OperationType.MeanStddevNormalization => new MeanStddevNormalizationOperation(node),
            OperationType.LstmCellState or OperationType.LstmCellActivation => new LstmCellOperation(node),
            _ => throw new GpuDelegateException($"No GPU task for {node.Type}."),
        };
    }
}
