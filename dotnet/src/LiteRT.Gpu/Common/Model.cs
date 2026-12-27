// Ports of tflite/delegates/gpu/common/{shape.h (BHWC), model.h (GraphFloat32, Value, Node), operations.h
// (OperationType and attribute structs)}.
using LiteRT.Runtime;

namespace LiteRT.Gpu.Common;

/// <summary>Port of <c>BHWC</c>.</summary>
public readonly record struct BHWC(int B, int H, int W, int C)
{
    /// <summary>Number of 4-channel slices (<c>DivideRoundUp(c, 4)</c>).</summary>
    public int Slices => (C + 3) / 4;
    public long DimensionsProduct => (long)B * H * W * C;
    public override string ToString() => $"{B}x{H}x{W}x{C}";

    /// <summary>Port of <c>ExtractTensorShape</c>: 1-D = B, 2-D = BC, 3-D = BWC, 4-D = BHWC.</summary>
    public static BHWC FromTensor(TfLiteTensor t) => FromDims(t.Dims, t.Name);

    public static BHWC FromDims(ReadOnlySpan<int> d, string? name = null) => d.Length switch
    {
        0 => new BHWC(1, 1, 1, 1),
        1 => new BHWC(d[0], 1, 1, 1),
        2 => new BHWC(d[0], 1, 1, d[1]),
        3 => new BHWC(d[0], 1, d[1], d[2]),
        4 => new BHWC(d[0], d[1], d[2], d[3]),
        _ => throw new GpuDelegateException($"Tensor \"{name}\" has bad input dims size: {d.Length}."),
    };

    /// <summary>The shape of a tensor broadcast against a rank-<paramref name="rank"/> tensor (leading 1s added).</summary>
    public static BHWC Aligned(ReadOnlySpan<int> d, int rank)
    {
        if (d.Length >= rank) return FromDims(d);
        var a = new int[rank];
        a.AsSpan().Fill(1);
        d.CopyTo(a.AsSpan(rank - d.Length));
        return FromDims(a);
    }
}

/// <summary>Unsupported model / node for the GPU delegate (upstream returns absl::UnimplementedError etc.).</summary>
public sealed class GpuDelegateException(string message) : Exception(message);

/// <summary>Port of <c>OperationType</c> (subset implemented by the port's tasks; names as upstream).</summary>
public enum OperationType
{
    Unknown = 0,
    Abs, Add, AddN, BatchedMatMul, Cast, Ceil, Concat, Equal, Greater, GreaterEqual, Less, LessEqual, LogicalAnd, NotEqual,
    OneHot, Select, ConvolutionTransposed, Cumsum, DepthToSpace, FloorDiv, FloorMod, Gather,
    MirrorPad, Pack, Slice, SpaceToDepth, Tile, Convolution2D, Copy, Cos, DepthwiseConvolution, Div, Elu, Exp, Floor, FullyConnected,
    Gelu, HardSwish, Log, Maximum, Mean, Minimum, Mul, Neg, Pad, Pooling2D, Pow, Prelu, ReduceMaximum, ReduceMinimum,
    ReduceProduct, ReduceSum, Relu, Reshape, Resize, Rsqrt, Sigmoid, Sign, Sin, Softmax, Sqrt, Square, SquaredDiff, Sub,
    Tanh, Transpose, QuantizeAndDequantize, MeanStddevNormalization, LstmCellState, LstmCellActivation, MaxUnpooling2D, Resampler,
}

/// <summary>Port of <c>Value</c>: a tensor of the graph (runtime or constant).</summary>
public sealed class Value
{
    public int Id { get; init; }
    public BHWC Shape { get; set; }
    /// <summary>Index of the TfLite tensor (<c>TensorRef::ref</c>), -1 for values created by transformations.</summary>
    public int TensorIndex { get; init; } = -1;
    /// <summary>Data of a constant value, in BHWC order (port: upstream embeds constants in attributes).</summary>
    public float[]? ConstData { get; set; }
    /// <summary><c>Value::quant_params</c>: set on the float value of a quantized runtime tensor (quantized mode).</summary>
    public QuantizeAndDequantizeAttributes? QuantParams { get; set; }
    /// <summary>
    /// <c>tensor.type = DataType::INT32</c>: the value holds integers whose TfLite tensor may be declared float32 (the
    /// MediaPipe argmax indices); host copies to a float32 tensor write the integers' bits.
    /// </summary>
    public bool Int32Data { get; set; }
    /// <summary>The value holds integers: a non-constant int32 TfLite tensor, or <see cref="Int32Data"/>.</summary>
    public bool IntegerValues { get; set; }
    /// <summary>
    /// Set by the inference context: the value's device buffer holds float in every precision (integer values whose
    /// producer and consumers all read / write them as such). Port note: upstream gives such values INT32 tensors.
    /// </summary>
    public bool FloatStorage { get; set; }
    public Node? Producer { get; set; }
    public List<Node> Consumers { get; } = [];
}

/// <summary>Port of <c>Node</c> + <c>Operation</c>.</summary>
public sealed class Node
{
    public int Id { get; init; }
    public OperationType Type { get; set; }
    public object? Attributes { get; set; }
    public List<Value> Inputs { get; } = [];
    public List<Value> Outputs { get; } = [];
    public override string ToString() => $"{Type}#{Id}";
}

/// <summary>Port of <c>GraphFloat32</c> (nodes in insertion = topological order).</summary>
public sealed class GraphFloat32
{
    private readonly List<Node> _nodes = [];
    private readonly List<Value> _values = [];
    public IReadOnlyList<Node> Nodes => _nodes;
    public IReadOnlyList<Value> Values => _values;

    public Node NewNode(OperationType type, object? attributes = null)
    {
        var n = new Node { Id = _nodes.Count, Type = type, Attributes = attributes };
        _nodes.Add(n);
        return n;
    }

    /// <summary>A node placed before <paramref name="before"/> in execution order (for inputs a parser adapts).</summary>
    public Node NewNodeBefore(Node before, OperationType type, object? attributes = null)
    {
        var n = new Node { Id = _nodes.Count, Type = type, Attributes = attributes };
        _nodes.Insert(_nodes.IndexOf(before), n);
        return n;
    }

    public Value NewValue(BHWC shape, int tensorIndex = -1)
    {
        var v = new Value { Id = _values.Count, Shape = shape, TensorIndex = tensorIndex };
        _values.Add(v);
        return v;
    }

    public static void AddConsumer(Node node, Value v)
    {
        node.Inputs.Add(v);
        v.Consumers.Add(node);
    }

    public static void SetProducer(Node node, Value v)
    {
        if (v.Producer != null) throw new GpuDelegateException($"Value {v.Id} already has a producer.");
        node.Outputs.Add(v);
        v.Producer = node;
    }

    /// <summary>A node placed right after <paramref name="after"/> in execution order (InsertNodeAfter).</summary>
    public Node NewNodeAfter(Node after, OperationType type, object? attributes = null)
    {
        var n = new Node { Id = _nodes.Count, Type = type, Attributes = attributes };
        _nodes.Insert(_nodes.IndexOf(after) + 1, n);
        return n;
    }

    /// <summary>Removes a node (its input / output links must already be detached or no longer needed).</summary>
    public void RemoveNode(Node node)
    {
        foreach (var v in node.Inputs) v.Consumers.Remove(node);
        foreach (var v in node.Outputs) if (v.Producer == node) v.Producer = null;
        _nodes.Remove(node);
    }

    /// <summary>
    /// Values holding the new contents of variable input tensors (upstream: ObjectReader::AddUpdate values, graph
    /// outputs bound to the variable tensor). Their <see cref="Value.TensorIndex"/> is the variable tensor's; the
    /// partition writes them back to it after every run.
    /// </summary>
    public List<Value> VariableUpdates { get; } = [];

    /// <summary>Graph inputs: runtime values without a producer.</summary>
    public IEnumerable<Value> Inputs => _values.Where(v => v.Producer == null && v.ConstData == null);
}

// ---- attributes (operations.h) ----

/// <summary>Port of <c>QuantizeAndDequantizeAttributes</c> (also <c>QuantizationParams</c>: min / max / scale).</summary>
public sealed class QuantizeAndDequantizeAttributes
{
    public float Min, Max, Scale;
}

/// <summary>Port of <c>ElementwiseAttributes</c>: optional scalar or per-channel (linear) second operand.</summary>
public sealed class ElementwiseAttributes
{
    public float? Scalar;
    public float[]? Linear;
    /// <summary>The constant is the first operand (e.g. SUB(c, x)); upstream <c>runtime_tensor_is_second</c>.</summary>
    public bool RuntimeTensorIsSecond;
}

/// <summary>Port of <c>ReLUAttributes</c>: max(alpha·x, x) for x &lt; 0 when alpha ≠ 0, clipped at Clip (0 = none).</summary>
public sealed class ReLUAttributes
{
    public float Alpha;
    public float Clip;
    /// <summary>Lower bound (upstream <c>activation_min</c>; −1 for RELU_N1_TO_1).</summary>
    public float ActivationMin;
}

/// <summary>Port of <c>Convolution2DAttributes</c>: weights OHWI, padding = top / left (the bottom / right is implied).</summary>
public sealed class Convolution2DAttributes
{
    public required float[] Weights;
    public int O, KH, KW, I;
    /// <summary>Input channels / I (grouped convolution when > 1).</summary>
    public int Groups = 1;
    public float[]? Bias;
    public int StrideH = 1, StrideW = 1, DilationH = 1, DilationW = 1, PadTop, PadLeft;
}

/// <summary>Port of <c>DepthwiseConvolution2DAttributes</c>: weights [KH][KW][C·M] as TfLite stores them.</summary>
public sealed class DepthwiseConvolution2DAttributes
{
    public required float[] Weights;
    public int KH, KW, Channels, DepthMultiplier = 1;
    public float[]? Bias;
    public int StrideH = 1, StrideW = 1, DilationH = 1, DilationW = 1, PadTop, PadLeft;
}

/// <summary>Port of <c>FullyConnectedAttributes</c>: weights [N][K].</summary>
public sealed class FullyConnectedAttributes
{
    public required float[] Weights;
    public int N, K;
    public float[]? Bias;
}

/// <summary>Port of <c>Pooling2DAttributes</c>.</summary>
public sealed class Pooling2DAttributes
{
    public bool Max;
    public int KH, KW, StrideH, StrideW, PadTop, PadLeft;
    /// <summary><c>output_indices</c>: a second output holds the row-major window index of each maximum.</summary>
    public bool OutputIndices;
}

/// <summary>Port of <c>MaxUnpooling2DAttributes</c>; Pad* are <c>padding.appended</c> (what the kernel reads).</summary>
public sealed class MaxUnpooling2DAttributes
{
    public int KH, KW, StrideH, StrideW, PadH, PadW;
}

public sealed class SoftmaxAttributes { public float Beta = 1; }

/// <summary>Port of <c>ConcatAttributes</c>; the axis is a BHWC position (0 = B, 1 = H, 2 = W, 3 = C).</summary>
public sealed class ConcatAttributes { public int Axis; }

/// <summary>Port of <c>TransposeAttributes</c>: output BHWC position k reads input position Perm[k].</summary>
public sealed class TransposeAttributes { public int[] Perm = [0, 1, 2, 3]; }

/// <summary>Port of <c>PadAttributes</c>: elements added before each BHWC axis.</summary>
public sealed class PadAttributes
{
    public int[] Before = new int[4];
    public float Value;
    public PadMode Mode;
}

/// <summary>Port of <c>PaddingContentType</c>.</summary>
public enum PadMode { Zeros, Reflect, Symmetric }

/// <summary>Port of <c>MeanAttributes</c> / <c>ReduceAttributes</c>: reduced BHWC positions.</summary>
public sealed class ReduceAttributes { public bool[] Axes = new bool[4]; }

/// <summary>Port of <c>Resize2DAttributes</c>.</summary>
public sealed class Resize2DAttributes
{
    public bool Bilinear;
    public bool AlignCorners;
    public bool HalfPixelCenters;
}

/// <summary>BATCH_MATMUL options (adjoint flags).</summary>
/// <summary>Rank2: both operands are rank 2 ([M, K] x [K, N] live in BHWC as (M,1,1,K), (K,1,1,N)).</summary>
public sealed class MatMulAttributes { public bool AdjX, AdjY, Rank2; }

/// <summary>Port helpers: TfLite dimension d of a rank-r tensor lives at BHWC position Positions(r)[d].</summary>
public static class Bhwc
{
    public static int[] Positions(int rank) => rank switch
    {
        0 => [],
        1 => [0],
        2 => [0, 3],
        3 => [0, 2, 3],
        4 => [0, 1, 2, 3],
        _ => throw new GpuDelegateException($"Rank {rank} is not supported."),
    };

    public static int Dim(BHWC s, int pos) => pos switch { 0 => s.B, 1 => s.H, 2 => s.W, _ => s.C };
}
