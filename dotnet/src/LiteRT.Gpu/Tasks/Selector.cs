// Port of tflite/delegates/gpu/common/selectors/operation_selector.cc (GPUOperationFromNode), for the port's tasks.
using LiteRT.Gpu.Common;

namespace LiteRT.Gpu.Tasks;

public static class OperationSelector
{
    private static readonly Dictionary<OperationType, Func<Node, CalculationsPrecision, GpuOperation>> Extra = [];

    /// <summary>Registers the task for an operation type (tasks beyond elementwise plug in here).</summary>
    public static void Register(OperationType type, Func<Node, CalculationsPrecision, GpuOperation> factory) => Extra[type] = factory;

    /// <summary>The task for a node, generated for <paramref name="precision"/> (<c>OperationDef::precision</c>).</summary>
    public static GpuOperation FromNode(Node node, CalculationsPrecision precision = CalculationsPrecision.F32)
    {
        if (Extra.TryGetValue(node.Type, out var f)) return f(node, precision);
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
                => new ElementwiseOperation(node, precision),
            OperationType.Convolution2D when ((Convolution2DAttributes)node.Attributes!).Groups > 1 => new GroupedConvolutionOperation(node, precision),
            OperationType.Convolution2D => new Convolution2DOperation(node, precision),
            OperationType.Slice => new SliceOperation(node, precision),
            OperationType.Pack => new PackOperation(node, precision),
            OperationType.Tile => new TileOperation(node, precision),
            OperationType.MirrorPad => new MirrorPadOperation(node, precision),
            OperationType.SpaceToDepth or OperationType.DepthToSpace => new SpaceDepthOperation(node, precision),
            OperationType.Cumsum => new CumsumOperation(node, precision),
            OperationType.Gather => new GatherOperation(node, precision),
            OperationType.AddN => new AddNOperation(node, precision),
            OperationType.Select => new SelectOperation(node, precision),
            OperationType.OneHot => new OneHotOperation(node, precision),
            OperationType.ConvolutionTransposed => new ConvolutionTransposedOperation(node, precision),
            OperationType.DepthwiseConvolution => new DepthwiseConvolutionOperation(node, precision),
            OperationType.FullyConnected => new FullyConnectedOperation(node, precision),
            OperationType.Pooling2D => new Pooling2DOperation(node, precision),
            OperationType.MaxUnpooling2D => new MaxUnpoolingOperation(node, precision),
            OperationType.Resampler => new ResamplerOperation(node, precision),
            OperationType.Softmax => new SoftmaxOperation(node, precision),
            OperationType.Concat => new ConcatOperation(node, precision),
            OperationType.Reshape => new ReshapeOperation(node, precision),
            OperationType.Transpose => new TransposeOperation(node, precision),
            OperationType.Pad => new PadOperation(node, precision),
            OperationType.Mean or OperationType.ReduceSum or OperationType.ReduceProduct or OperationType.ReduceMaximum
                or OperationType.ReduceMinimum => new ReduceOperation(node, precision),
            OperationType.Resize => new ResizeOperation(node, precision),
            OperationType.BatchedMatMul => new MatMulOperation(node, precision),
            OperationType.MeanStddevNormalization => new MeanStddevNormalizationOperation(node, precision),
            OperationType.LstmCellState or OperationType.LstmCellActivation => new LstmCellOperation(node, precision),
            _ => throw new GpuDelegateException($"No GPU task for {node.Type}."),
        };
    }

    /// <summary>
    /// Whether <paramref name="node"/> reads its input <paramref name="slot"/> as integer values from float storage
    /// (CAST, ONE_HOT, GATHER's runtime indices, MAX_UNPOOLING's indices).
    /// </summary>
    public static bool ReadsIntegers(Node node, int slot) => (node.Type, slot) switch
    {
        (OperationType.Cast, 0) or (OperationType.OneHot, 0) or (OperationType.Gather, 1) or (OperationType.MaxUnpooling2D, 1) => true,
        _ => false,
    };

    /// <summary>Whether <paramref name="node"/> writes its output <paramref name="slot"/> as integer values (CAST, argmax indices).</summary>
    public static bool WritesIntegers(Node node, int slot) => (node.Type, slot) switch
    {
        (OperationType.Cast, 0) or (OperationType.Pooling2D, 1) => true,
        _ => false,
    };
}
