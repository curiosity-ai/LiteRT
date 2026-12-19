// Ports of the remaining TFLiteOperationParser implementations of tflite/delegates/gpu/common/model_builder.cc:
// SliceOperationParser, StridedSliceOperationParser, SplitOperationParser, SplitVOperationParser,
// UnpackOperationParser, PackOperationParser, TileOperationParser, MirrorPadOperationParser,
// SpaceToDepthOperationParser, DepthToSpaceOperationParser, CumsumOperationParser, GatherOperationParser,
// AddNOperationParser, PReLUOperationParser, TransposeConvBuiltinOperationParser, DequantizeOperationParser.
// Port note: SPLIT / SPLIT_V / UNPACK become one SLICE node per output (upstream has a multi-output Split task).
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels.Ops;

namespace LiteRT.Gpu.Common;

public sealed class SliceAttributes
{
    /// <summary>Per TfLite axis of the input: first element, element count (the output extent) and step.</summary>
    public int[] Starts = [], Counts = [], Strides = [];
}

public sealed class PackAttributes
{
    public int Axis;
    public int[] OutDims = [];
}

public sealed class SpaceDepthAttributes { public int BlockSize; }

public sealed class OneHotAttributes
{
    public int Axis;
    public int[] OutDims = [];
    public float On = 1, Off;
}

public sealed class CumsumAttributes
{
    /// <summary>BHWC position of the summed axis.</summary>
    public int Axis;
    public bool Exclusive, Reverse;
}

public sealed class GatherAttributes
{
    public int Axis, InRank, AxisSize;
    public int[] Indices = [], IndexDims = [], OutDims = [];
}

/// <summary>Port of <c>ConvolutionTransposedAttributes</c>: weights OHWI, padding = top / left.</summary>
public sealed class ConvolutionTransposedAttributes
{
    public required float[] Weights;
    public int O, KH, KW, I;
    public float[]? Bias;
    public int StrideH = 1, StrideW = 1, PadTop, PadLeft;
}

internal static class SliceNodes
{
    /// <summary>A SLICE node reading the [start, start + count) block of the input along <paramref name="axis"/>.</summary>
    public static void AddAxisSlice(GraphFloat32 graph, ObjectReader reader, int inputIndex, int outputTensor, int axis, int start, int count)
    {
        var dims = reader.GetInputTensor(inputIndex).Dims;
        var a = new SliceAttributes { Starts = new int[dims.Length], Counts = (int[])dims.Clone(), Strides = new int[dims.Length] };
        Array.Fill(a.Strides, 1);
        a.Starts[axis] = start;
        a.Counts[axis] = count;
        var node = graph.NewNode(OperationType.Slice, a);
        reader.AddInput(node, inputIndex);
        reader.AddOutput(node, outputTensor);
    }
}

/// <summary>SliceOperationParser (SLICE).</summary>
internal sealed class SliceOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 2);
        ParserUtil.RequireConstant(context, node, 1, "Slice begin");
        ParserUtil.RequireConstant(context, node, 2, "Slice size");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var dims = reader.GetInputTensor(0).Dims;
        var begin = ParserUtil.ReadInts(reader.GetInputTensor(1));
        var size = ParserUtil.ReadInts(reader.GetInputTensor(2));
        var a = new SliceAttributes { Starts = begin, Counts = new int[dims.Length], Strides = new int[dims.Length] };
        for (int d = 0; d < dims.Length; d++)
        {
            a.Counts[d] = size[d] == -1 ? dims[d] - begin[d] : size[d];
            a.Strides[d] = 1;
        }
        var node = graph.NewNode(OperationType.Slice, a);
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
    }
}

/// <summary>StridedSliceOperationParser (no ellipsis / new-axis masks, like upstream).</summary>
internal sealed class StridedSliceOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 4);
        for (int i = 1; i <= 3; i++) ParserUtil.RequireConstant(context, node, i, "StridedSlice begin / end / strides");
        var p = (TfLiteStridedSliceParams)node.BuiltinData!;
        if (p.EllipsisMask != 0) throw new GpuDelegateException("Slicing with ellipsis_mask is not supported by GPU.");
        if (p.NewAxisMask != 0) throw new GpuDelegateException("Slicing with new_axis_mask is not supported by GPU.");
        if (context.GetTensor(node.Inputs[1]).Dims[0] != context.GetTensor(node.Inputs[0]).Dims.Length)
            throw new GpuDelegateException("StridedSlice begin must cover every input dimension.");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        StridedSliceKernel.Geometry((TfLiteStridedSliceParams)tfNode.BuiltinData!, reader.GetInputTensor(0), reader.GetInputTensor(1),
            reader.GetInputTensor(2), reader.GetInputTensor(3), out var starts, out var counts, out var strides, out _);
        var node = graph.NewNode(OperationType.Slice, new SliceAttributes { Starts = starts, Counts = counts, Strides = strides });
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
    }
}

/// <summary>SplitOperationParser (SPLIT: inputs axis, value).</summary>
internal sealed class SplitOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 2);
        ParserUtil.RequireConstant(context, node, 0, "Split axis");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var dims = reader.GetInputTensor(1).Dims;
        int axis = ParserUtil.ReadInts(reader.GetInputTensor(0))[0];
        if (axis < 0) axis += dims.Length;
        int n = tfNode.Outputs.Length, size = dims[axis] / n;
        for (int k = 0; k < n; k++) SliceNodes.AddAxisSlice(graph, reader, 1, tfNode.Outputs[k], axis, k * size, size);
    }
}

/// <summary>SplitVOperationParser (SPLIT_V: inputs value, size_splits, axis).</summary>
internal sealed class SplitVOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 2);
        ParserUtil.RequireConstant(context, node, 1, "SplitV size_splits");
        ParserUtil.RequireConstant(context, node, 2, "SplitV axis");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var dims = reader.GetInputTensor(0).Dims;
        int axis = ParserUtil.ReadInts(reader.GetInputTensor(2))[0];
        if (axis < 0) axis += dims.Length;
        int start = 0;
        for (int k = 0; k < tfNode.Outputs.Length; k++)
        {
            int count = reader.GetOutputTensor(k).Dims[axis];
            SliceNodes.AddAxisSlice(graph, reader, 0, tfNode.Outputs[k], axis, start, count);
            start += count;
        }
    }
}

/// <summary>UnpackOperationParser: output k is the slice at index k of the axis (the axis dropped by its shape).</summary>
internal sealed class UnpackOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg) => ModelBuilder.CheckMaxSupportedOpVersion(reg, 2);

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var p = (TfLiteUnpackParams)tfNode.BuiltinData!;
        int rank = reader.GetInputTensor(0).Dims.Length;
        int axis = p.Axis < 0 ? p.Axis + rank : p.Axis;
        for (int k = 0; k < tfNode.Outputs.Length; k++) SliceNodes.AddAxisSlice(graph, reader, 0, tfNode.Outputs[k], axis, k, 1);
    }
}

/// <summary>PackOperationParser.</summary>
internal sealed class PackOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg) => ModelBuilder.CheckMaxSupportedOpVersion(reg, 2);

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var p = (TfLitePackParams)tfNode.BuiltinData!;
        var outDims = reader.GetOutputTensor(0).Dims;
        int axis = p.Axis < 0 ? p.Axis + outDims.Length : p.Axis;
        var node = graph.NewNode(OperationType.Pack, new PackAttributes { Axis = axis, OutDims = (int[])outDims.Clone() });
        for (int i = 0; i < reader.NumInputs; i++) reader.AddInput(node, i);
        reader.AddOutputs(node);
    }
}

/// <summary>TileOperationParser.</summary>
internal sealed class TileOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 3);
        ParserUtil.RequireConstant(context, node, 1, "Tile multiples");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var node = graph.NewNode(OperationType.Tile);
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
    }
}

/// <summary>MirrorPadOperationParser.</summary>
internal sealed class MirrorPadOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 2);
        ParserUtil.RequireConstant(context, node, 1, "MirrorPad paddings");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        int rank = reader.GetInputTensor(0).Dims.Length;
        var pads = ParserUtil.ReadInts(reader.GetInputTensor(1));
        var pos = Bhwc.Positions(rank);
        var a = new PadAttributes { Mode = ((TfLiteMirrorPaddingParams)tfNode.BuiltinData!).Symmetric ? PadMode.Symmetric : PadMode.Reflect };
        for (int d = 0; d < rank; d++) a.Before[pos[d]] = pads[d * 2];
        var node = graph.NewNode(OperationType.MirrorPad, a);
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
    }
}

/// <summary>SpaceToDepthOperationParser / DepthToSpaceOperationParser.</summary>
internal sealed class SpaceDepthOperationParser(OperationType type) : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 2);
        if (context.GetTensor(node.Inputs[0]).Dims.Length != 4) throw new GpuDelegateException("Expects a 4-D input.");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        int bs = tfNode.BuiltinData switch
        {
            TfLiteSpaceToDepthParams p => p.BlockSize,
            TfLiteDepthToSpaceParams p => p.BlockSize,
            _ => throw new GpuDelegateException("Missing block size."),
        };
        var node = graph.NewNode(type, new SpaceDepthAttributes { BlockSize = bs });
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
    }
}

/// <summary>CumsumOperationParser.</summary>
internal sealed class CumsumOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 1);
        ParserUtil.RequireConstant(context, node, 1, "Cumsum axis");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var p = (TfLiteCumsumParams)tfNode.BuiltinData!;
        int rank = reader.GetInputTensor(0).Dims.Length;
        int axis = ParserUtil.ReadInts(reader.GetInputTensor(1))[0];
        if (axis < 0) axis += rank;
        var node = graph.NewNode(OperationType.Cumsum, new CumsumAttributes { Axis = Bhwc.Positions(rank)[axis], Exclusive = p.Exclusive, Reverse = p.Reverse });
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
    }
}

/// <summary>GatherOperationParser (batch_dims 0).</summary>
internal sealed class GatherOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 3);
        if (((TfLiteGatherParams)node.BuiltinData!).BatchDims != 0) throw new GpuDelegateException("Gather with batch_dims is not supported.");
        var it = context.GetTensor(node.Inputs[1]);
        if (it.Type != TfLiteType.Int32) throw new GpuDelegateException("Gather indices must be int32.");
        var input = context.GetTensor(node.Inputs[0]);
        var p = (TfLiteGatherParams)node.BuiltinData!;
        int axis = p.Axis < 0 ? p.Axis + input.Dims.Length : p.Axis;
        if (it.AllocationType != TfLiteAllocationType.MmapRo) return;
        foreach (int i in ParserUtil.ReadInts(it))
            if (i < 0 || i >= input.Dims[axis]) throw new GpuDelegateException("Gather index out of range.");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var p = (TfLiteGatherParams)tfNode.BuiltinData!;
        var input = reader.GetInputTensor(0);
        var it = reader.GetInputTensor(1);
        int axis = p.Axis < 0 ? p.Axis + input.Dims.Length : p.Axis;
        bool constant = it.AllocationType == TfLiteAllocationType.MmapRo;
        var node = graph.NewNode(OperationType.Gather, new GatherAttributes
        {
            Axis = axis, InRank = input.Dims.Length, AxisSize = input.Dims[axis], IndexDims = (int[])it.Dims.Clone(),
            Indices = constant ? ParserUtil.ReadInts(it) : [], OutDims = (int[])reader.GetOutputTensor(0).Dims.Clone(),
        });
        reader.AddInput(node, 0);
        if (!constant) reader.AddInput(node, 1);
        reader.AddOutputs(node);
    }
}

/// <summary>AddNOperationParser (inputs of the output's shape).</summary>
internal sealed class AddNOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 1);
        var o = context.GetTensor(node.Outputs[0]).Dims;
        foreach (int i in node.Inputs)
            if (!context.GetTensor(i).Dims.AsSpan().SequenceEqual(o)) throw new GpuDelegateException("AddN inputs must have the output's shape.");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var node = graph.NewNode(OperationType.AddN);
        for (int i = 0; i < reader.NumInputs; i++) reader.AddInput(node, i);
        reader.AddOutputs(node);
    }
}

/// <summary>PReLUOperationParser: per-channel alpha as a linear constant, otherwise a broadcast constant operand.</summary>
internal sealed class PReLUOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 1);
        ParserUtil.RequireConstant(context, node, 1, "PReLU alpha");
        var x = context.GetTensor(node.Inputs[0]);
        var alpha = context.GetTensor(node.Inputs[1]);
        if (alpha.Dims.Length > x.Dims.Length) throw new GpuDelegateException("PReLU alpha has a higher rank than the input.");
        var s = BHWC.Aligned(alpha.Dims, x.Dims.Length);
        var xs = BHWC.FromTensor(x);
        if ((s.B != 1 && s.B != xs.B) || (s.H != 1 && s.H != xs.H) || (s.W != 1 && s.W != xs.W) || (s.C != 1 && s.C != xs.C))
            throw new GpuDelegateException("PReLU alpha does not broadcast to the input.");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var x = reader.GetInputTensor(0);
        var alpha = reader.GetInputTensor(1);
        var data = reader.ConstantFloats(1);
        var node = graph.NewNode(OperationType.Prelu);
        reader.AddInput(node, 0);
        int c = x.Dims.Length == 0 ? 1 : x.Dims[^1];
        if (alpha.NumElements == 1) node.Attributes = new ElementwiseAttributes { Scalar = data[0] };
        else if (alpha.NumElements == c && alpha.Dims[^1] == c) node.Attributes = new ElementwiseAttributes { Linear = data };
        else reader.AddInputAligned(node, 1, x.Dims.Length);
        reader.AddOutputs(node);
    }
}

/// <summary>TransposeConvBuiltinOperationParser (inputs output_shape, weights, input, optional bias).</summary>
internal sealed class TransposeConvOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 4);
        ParserUtil.RequireConstant(context, node, 1, "TransposeConv weights");
        if (ParserUtil.HasInput(node, 3)) ParserUtil.RequireConstant(context, node, 3, "TransposeConv bias");
        if (node.Inputs[2] < 0 || ModelBuilder.ConstantSource(context, node.Inputs[2]) != null)
            throw new GpuDelegateException("TransposeConv input must be a runtime tensor.");
        var w = context.GetTensor(node.Inputs[1]);
        var input = context.GetTensor(node.Inputs[2]);
        if (w.Dims.Length != 4 || input.Dims.Length != 4 || input.Dims[3] != w.Dims[3]) throw new GpuDelegateException("TransposeConv expects 4-D input and OHWI weights.");
        if (((TfLiteTransposeConvParams)node.BuiltinData!).Activation == TfLiteFusedActivation.SignBit) throw new GpuDelegateException("Unsupported fused activation.");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var p = (TfLiteTransposeConvParams)tfNode.BuiltinData!;
        var wt = reader.GetInputTensor(1);
        var output = BHWC.FromTensor(reader.GetOutputTensor(0));
        int kh = wt.Dims[1], kw = wt.Dims[2];
        // transpose_conv.cc: padding from the output size as the "input" of a forward convolution.
        var (top, left) = ParserUtil.SamePadding(p.Padding, p.StrideHeight, p.StrideWidth, 1, 1, output, kh, kw);
        var node = graph.NewNode(OperationType.ConvolutionTransposed, new ConvolutionTransposedAttributes
        {
            Weights = reader.ConstantFloats(1), O = wt.Dims[0], KH = kh, KW = kw, I = wt.Dims[3],
            Bias = ParserUtil.HasInput(tfNode, 3) ? reader.ConstantFloats(3) : null,
            StrideH = p.StrideHeight, StrideW = p.StrideWidth, PadTop = top, PadLeft = left,
        });
        reader.AddInput(node, 2);
        reader.AddOutputs(node);
        ModelBuilder.MaybeFuseActivation(p.Activation, graph, node);
    }
}

/// <summary>
/// DequantizeOperationParser for constant inputs: the output becomes a constant value (GetOpsToReplace maps fp16 /
/// int8 weight dequantization onto the constant, so the consumers read weights directly).
/// </summary>
internal sealed class DequantizeOperationParser(bool allowQuantOps = false) : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 3);
        var t = context.GetTensor(node.Inputs[0]);
        bool constant = t.AllocationType == TfLiteAllocationType.MmapRo;
        if (constant && ObjectReader.IsReadableConstant(t)) return;
        // Runtime DEQUANTIZE: only in the quantized mode (upstream registers the parser only then).
        if (!constant && allowQuantOps && t.Type is TfLiteType.Int8 or TfLiteType.UInt8) return;
        throw new GpuDelegateException("Only DEQUANTIZE of constant fp16 / int8 / uint8 tensors is supported.");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        if (reader.IsConstant(0))
        {
            reader.SetConstantOutput(0, ObjectReader.ReadFloats(reader.GetInputTensor(0)));
            return;
        }
        // 'Dequantize' is rewritten as QuantizeAndDequantize since the tensors are floating-point versions of the
        // original ones; the quantization attributes come from the input value.
        var node = graph.NewNode(OperationType.QuantizeAndDequantize);
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
        var q = node.Inputs[0].QuantParams ?? throw new GpuDelegateException("Encountered Dequantize input with no quant params");
        node.Attributes = new QuantizeAndDequantizeAttributes { Min = q.Min, Max = q.Max, Scale = q.Scale };
    }
}

/// <summary>Port of <c>QuantizeOperationParser</c> (quantized mode only).</summary>
internal sealed class QuantizeOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg) =>
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 2);

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        // 'Quantize' is rewritten as QuantizeAndDequantize; the attributes come from the output value.
        var node = graph.NewNode(OperationType.QuantizeAndDequantize);
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
        var q = node.Outputs[0].QuantParams ?? throw new GpuDelegateException("Encountered Quantize output with no quant params");
        node.Attributes = new QuantizeAndDequantizeAttributes { Min = q.Min, Max = q.Max, Scale = q.Scale };
    }
}

/// <summary>SelectOperationParser / SelectV2OperationParser (operands broadcast to the output's rank).</summary>
internal sealed class SelectOperationParser(bool v2) : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 2);
        if (node.Inputs.Length != 3) throw new GpuDelegateException("Select expects three inputs.");
        var o = context.GetTensor(node.Outputs[0]);
        var os = BHWC.FromTensor(o);
        for (int i = 0; i < 3; i++)
        {
            var t = context.GetTensor(node.Inputs[i]);
            // SELECT (v1) broadcasts a rank-1 condition over the first dimension: not a trailing-aligned broadcast.
            if (!v2 && i == 0 && t.Dims.Length != o.Dims.Length && t.NumElements != 1)
                throw new GpuDelegateException("Select with a lower-rank condition is not supported.");
            var s = BHWC.Aligned(t.Dims, o.Dims.Length);
            if (t.NumElements == 1) continue;
            if ((s.B != 1 && s.B != os.B) || (s.H != 1 && s.H != os.H) || (s.W != 1 && s.W != os.W) || (s.C != 1 && s.C != os.C))
                throw new GpuDelegateException($"Unsupported broadcast {s} -> {os}.");
        }
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var node = graph.NewNode(OperationType.Select);
        int rank = reader.GetOutputTensor(0).Dims.Length;
        for (int i = 0; i < 3; i++) reader.AddInputAligned(node, i, rank);
        reader.AddOutputs(node);
    }
}

/// <summary>OneHotOperationParser (runtime int32 indices; depth, on and off values constant).</summary>
internal sealed class OneHotOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 1);
        for (int i = 1; i <= 3; i++) ParserUtil.RequireConstant(context, node, i, "OneHot depth / on_value / off_value");
        if (context.GetTensor(node.Outputs[0]).Type != TfLiteType.Float32 && context.GetTensor(node.Outputs[0]).Type != TfLiteType.Float16)
            throw new GpuDelegateException("OneHot output must be float.");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var outDims = reader.GetOutputTensor(0).Dims;
        int axis = ((TfLiteOneHotParams)tfNode.BuiltinData!).Axis;
        if (axis < 0) axis += outDims.Length;
        var node = graph.NewNode(OperationType.OneHot, new OneHotAttributes
        {
            Axis = axis, OutDims = (int[])outDims.Clone(), On = reader.ConstantFloats(2)[0], Off = reader.ConstantFloats(3)[0],
        });
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
    }
}
