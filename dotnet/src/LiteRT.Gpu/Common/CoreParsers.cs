// Ports of the TFLiteOperationParser implementations in tflite/delegates/gpu/common/model_builder.cc for the core
// ops (Conv2DOperationParser, DepthwiseConvolutionOperationParser, FullyConnectedOperationParser,
// Pooling2DOperationParser, SoftmaxOperationParser, ConcatenationOperationParser, ReshapeOperationParser,
// TransposeOperationParser, PadOperationParser, MeanOperationParser / ReduceOperationParser,
// Resize2DOperationParser, BatchedMatMulOperationParser), with the checks of model_builder_helper.cc.
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Schema.Tflite;

namespace LiteRT.Gpu.Common;

internal static class ParserUtil
{
    public static void RequireConstant(TfLiteContext c, TfLiteNode n, int i, string what)
    {
        if (i >= n.Inputs.Length || ModelBuilder.ConstantSource(c, n.Inputs[i]) == null)
            throw new GpuDelegateException($"{what} must be a constant tensor.");
    }

    public static bool HasInput(TfLiteNode n, int i) => i < n.Inputs.Length && n.Inputs[i] >= 0;

    /// <summary>Integer contents of a constant int32 / int64 tensor.</summary>
    public static unsafe int[] ReadInts(TfLiteTensor t)
    {
        var r = new int[t.NumElements];
        for (int i = 0; i < r.Length; i++)
            r[i] = t.Type switch
            {
                TfLiteType.Int32 => ((int*)t.Data)[i],
                TfLiteType.Int64 => checked((int)((long*)t.Data)[i]),
                _ => throw new GpuDelegateException($"Unsupported index tensor type {t.Type}."),
            };
        return r;
    }

    public static (int Top, int Left) SamePadding(TfLitePadding padding, int strideH, int strideW, int dilH, int dilW,
        BHWC input, int kh, int kw)
    {
        var pv = PaddingUtil.ComputePaddingHeightWidth(strideH, strideW, dilH, dilW, input.H, input.W, kh, kw, padding, out _, out _);
        return (pv.Height, pv.Width);
    }
}

/// <summary>Conv2DOperationParser.</summary>
internal sealed class Conv2DOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 6);
        ParserUtil.RequireConstant(context, node, 1, "Convolution weights");
        if (ParserUtil.HasInput(node, 2)) ParserUtil.RequireConstant(context, node, 2, "Convolution bias");
        var w = context.GetTensor(node.Inputs[1]);
        var input = context.GetTensor(node.Inputs[0]);
        if (w.Dims.Length != 4 || input.Dims.Length != 4) throw new GpuDelegateException("Convolution expects 4-D input and weights.");
        if (input.Dims[3] % w.Dims[3] != 0 || w.Dims[0] % (input.Dims[3] / w.Dims[3]) != 0)
            throw new GpuDelegateException("Input channels must be a multiple of the weights' input channels, the output channels of the groups.");
        var p = (TfLiteConvParams)node.BuiltinData!;
        if (p.Activation == TfLiteFusedActivation.SignBit) throw new GpuDelegateException("Unsupported fused activation.");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var p = (TfLiteConvParams)tfNode.BuiltinData!;
        var wt = reader.GetInputTensor(1);
        var input = BHWC.FromTensor(reader.GetInputTensor(0));
        int kh = wt.Dims[1], kw = wt.Dims[2];
        var (top, left) = ParserUtil.SamePadding(p.Padding, p.StrideHeight, p.StrideWidth, p.DilationHeightFactor, p.DilationWidthFactor, input, kh, kw);
        var node = graph.NewNode(OperationType.Convolution2D, new Convolution2DAttributes
        {
            Weights = reader.ConstantFloats(1), O = wt.Dims[0], KH = kh, KW = kw, I = wt.Dims[3], Groups = input.C / wt.Dims[3],
            Bias = ParserUtil.HasInput(tfNode, 2) ? reader.ConstantFloats(2) : null,
            StrideH = p.StrideHeight, StrideW = p.StrideWidth, DilationH = p.DilationHeightFactor, DilationW = p.DilationWidthFactor,
            PadTop = top, PadLeft = left,
        });
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
        ModelBuilder.MaybeFuseActivation(p.Activation, graph, node);
    }
}

/// <summary>DepthwiseConvolutionOperationParser.</summary>
internal sealed class DepthwiseConvolutionOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 6);
        ParserUtil.RequireConstant(context, node, 1, "Depthwise weights");
        if (ParserUtil.HasInput(node, 2)) ParserUtil.RequireConstant(context, node, 2, "Depthwise bias");
        var w = context.GetTensor(node.Inputs[1]);
        var input = context.GetTensor(node.Inputs[0]);
        if (w.Dims.Length != 4 || input.Dims.Length != 4 || w.Dims[0] != 1) throw new GpuDelegateException("Depthwise expects 4-D input and [1, H, W, C] weights.");
        if (w.Dims[3] % input.Dims[3] != 0) throw new GpuDelegateException("Depthwise output channels must be a multiple of the input channels.");
        var p = (TfLiteDepthwiseConvParams)node.BuiltinData!;
        if (p.Activation == TfLiteFusedActivation.SignBit) throw new GpuDelegateException("Unsupported fused activation.");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var p = (TfLiteDepthwiseConvParams)tfNode.BuiltinData!;
        var wt = reader.GetInputTensor(1);
        var input = BHWC.FromTensor(reader.GetInputTensor(0));
        int kh = wt.Dims[1], kw = wt.Dims[2];
        var (top, left) = ParserUtil.SamePadding(p.Padding, p.StrideHeight, p.StrideWidth, p.DilationHeightFactor, p.DilationWidthFactor, input, kh, kw);
        var node = graph.NewNode(OperationType.DepthwiseConvolution, new DepthwiseConvolution2DAttributes
        {
            Weights = reader.ConstantFloats(1), KH = kh, KW = kw, Channels = input.C, DepthMultiplier = wt.Dims[3] / input.C,
            Bias = ParserUtil.HasInput(tfNode, 2) ? reader.ConstantFloats(2) : null,
            StrideH = p.StrideHeight, StrideW = p.StrideWidth, DilationH = p.DilationHeightFactor, DilationW = p.DilationWidthFactor,
            PadTop = top, PadLeft = left,
        });
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
        ModelBuilder.MaybeFuseActivation(p.Activation, graph, node);
    }
}

/// <summary>FullyConnectedOperationParser (default weight format, constant weights).</summary>
internal sealed class FullyConnectedOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 9);
        var p = (TfLiteFullyConnectedParams)node.BuiltinData!;
        if (p.WeightsFormat != TfLiteFullyConnectedWeightsFormat.Default) throw new GpuDelegateException("Unsupported FullyConnected weights format.");
        if (p.Activation == TfLiteFusedActivation.SignBit) throw new GpuDelegateException("Unsupported fused activation.");
        ParserUtil.RequireConstant(context, node, 1, "FullyConnected weights");
        if (ParserUtil.HasInput(node, 2)) ParserUtil.RequireConstant(context, node, 2, "FullyConnected bias");
        var w = context.GetTensor(node.Inputs[1]);
        if (w.Dims.Length != 2) throw new GpuDelegateException("FullyConnected weights must be 2-D.");
        var input = BHWC.FromTensor(context.GetTensor(node.Inputs[0]));
        var output = BHWC.FromTensor(context.GetTensor(node.Outputs[0]));
        if (input.C != w.Dims[1]) throw new GpuDelegateException("Amount of input data should match weights width");
        if (output.C != w.Dims[0] || (long)output.B * output.H * output.W != (long)input.B * input.H * input.W)
            throw new GpuDelegateException("FullyConnected output shape does not match its input rows.");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var p = (TfLiteFullyConnectedParams)tfNode.BuiltinData!;
        var wt = reader.GetInputTensor(1);
        var node = graph.NewNode(OperationType.FullyConnected, new FullyConnectedAttributes
        {
            Weights = reader.ConstantFloats(1), N = wt.Dims[0], K = wt.Dims[1],
            Bias = ParserUtil.HasInput(tfNode, 2) ? reader.ConstantFloats(2) : null,
        });
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
        ModelBuilder.MaybeFuseActivation(p.Activation, graph, node);
    }
}

/// <summary>Pooling2DOperationParser (AVERAGE_POOL_2D / MAX_POOL_2D).</summary>
internal sealed class Pooling2DOperationParser(bool max) : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 2);
        if (context.GetTensor(node.Inputs[0]).Dims.Length != 4) throw new GpuDelegateException("Pooling expects a 4-D input.");
        if (((TfLitePoolParams)node.BuiltinData!).Activation == TfLiteFusedActivation.SignBit) throw new GpuDelegateException("Unsupported fused activation.");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var p = (TfLitePoolParams)tfNode.BuiltinData!;
        var input = BHWC.FromTensor(reader.GetInputTensor(0));
        var (top, left) = ParserUtil.SamePadding(p.Padding, p.StrideHeight, p.StrideWidth, 1, 1, input, p.FilterHeight, p.FilterWidth);
        var node = graph.NewNode(OperationType.Pooling2D, new Pooling2DAttributes
        {
            Max = max, KH = p.FilterHeight, KW = p.FilterWidth, StrideH = p.StrideHeight, StrideW = p.StrideWidth, PadTop = top, PadLeft = left,
        });
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
        ModelBuilder.MaybeFuseActivation(p.Activation, graph, node);
    }
}

/// <summary>SoftmaxOperationParser.</summary>
internal sealed class SoftmaxOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg) => ModelBuilder.CheckMaxSupportedOpVersion(reg, 2);

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var node = graph.NewNode(OperationType.Softmax, new SoftmaxAttributes { Beta = ((TfLiteSoftmaxParams)tfNode.BuiltinData!).Beta });
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
    }
}

/// <summary>ConcatenationOperationParser.</summary>
internal sealed class ConcatenationOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 2);
        int rank = context.GetTensor(node.Outputs[0]).Dims.Length;
        foreach (int i in node.Inputs)
            if (context.GetTensor(i).Dims.Length != rank) throw new GpuDelegateException("Concatenation inputs must have the output's rank.");
        if (((TfLiteConcatenationParams)node.BuiltinData!).Activation == TfLiteFusedActivation.SignBit) throw new GpuDelegateException("Unsupported fused activation.");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var p = (TfLiteConcatenationParams)tfNode.BuiltinData!;
        int rank = reader.GetOutputTensor(0).Dims.Length;
        int axis = p.Axis < 0 ? p.Axis + rank : p.Axis;
        var node = graph.NewNode(OperationType.Concat, new ConcatAttributes { Axis = Bhwc.Positions(rank)[axis] });
        for (int i = 0; i < reader.NumInputs; i++) reader.AddInput(node, i);
        reader.AddOutputs(node);
        ModelBuilder.MaybeFuseActivation(p.Activation, graph, node);
    }
}

/// <summary>ReshapeOperationParser.</summary>
internal sealed class ReshapeOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg) => ModelBuilder.CheckMaxSupportedOpVersion(reg, 1);

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var node = graph.NewNode(OperationType.Reshape);
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
    }
}

/// <summary>TransposeOperationParser.</summary>
internal sealed class TransposeOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 4);
        ParserUtil.RequireConstant(context, node, 1, "Transpose permutation");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        int rank = reader.GetInputTensor(0).Dims.Length;
        var perm = ParserUtil.ReadInts(reader.GetInputTensor(1));
        var pos = Bhwc.Positions(rank);
        int[] bhwc = [0, 1, 2, 3];
        for (int d = 0; d < rank; d++) bhwc[pos[d]] = pos[perm[d]];
        var node = graph.NewNode(OperationType.Transpose, new TransposeAttributes { Perm = bhwc });
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
    }
}

/// <summary>PadOperationParser (PAD / PADV2, constant mode; MIRROR_PAD has its own parser).</summary>
internal sealed class PadOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 2);
        ParserUtil.RequireConstant(context, node, 1, "Padding");
        if (ParserUtil.HasInput(node, 2)) ParserUtil.RequireConstant(context, node, 2, "Padding value");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        int rank = reader.GetInputTensor(0).Dims.Length;
        var pads = ParserUtil.ReadInts(reader.GetInputTensor(1));
        var pos = Bhwc.Positions(rank);
        var a = new PadAttributes();
        for (int d = 0; d < rank; d++) a.Before[pos[d]] = pads[d * 2];
        if (ParserUtil.HasInput(tfNode, 2)) a.Value = ObjectReader.ReadFloats(reader.GetInputTensor(2))[0];
        var node = graph.NewNode(OperationType.Pad, a);
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
    }
}

/// <summary>MeanOperationParser / ReduceOperationParser.</summary>
internal sealed class ReduceOperationParser(OperationType type) : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 2);
        ParserUtil.RequireConstant(context, node, 1, "Reduction axes");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        int rank = reader.GetInputTensor(0).Dims.Length;
        var pos = Bhwc.Positions(rank);
        var a = new ReduceAttributes();
        foreach (int axis in ParserUtil.ReadInts(reader.GetInputTensor(1))) a.Axes[pos[axis < 0 ? axis + rank : axis]] = true;
        var node = graph.NewNode(type, a);
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
    }
}

/// <summary>Resize2DOperationParser.</summary>
internal sealed class Resize2DOperationParser(bool bilinear) : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 3);
        if (context.GetTensor(node.Inputs[0]).Dims.Length != 4) throw new GpuDelegateException("Resize expects a 4-D input.");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var a = tfNode.BuiltinData switch
        {
            TfLiteResizeBilinearParams p => new Resize2DAttributes { Bilinear = true, AlignCorners = p.AlignCorners, HalfPixelCenters = p.HalfPixelCenters },
            TfLiteResizeNearestNeighborParams p => new Resize2DAttributes { AlignCorners = p.AlignCorners, HalfPixelCenters = p.HalfPixelCenters },
            _ => new Resize2DAttributes { Bilinear = bilinear },
        };
        var node = graph.NewNode(OperationType.Resize, a);
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
    }
}

/// <summary>BatchedMatMulOperationParser (rank-2 / 3 / 4 operands of equal rank).</summary>
internal sealed class BatchedMatMulOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 4);
        if (node.Inputs.Length != 2) throw new GpuDelegateException("BatchMatMul expects two inputs.");
        var a = context.GetTensor(node.Inputs[0]);
        var b = context.GetTensor(node.Inputs[1]);
        if (a.AllocationType == TfLiteAllocationType.MmapRo) throw new GpuDelegateException("Not supported batched mat mul case");
        if (b.AllocationType == TfLiteAllocationType.MmapRo)
        {
            // Runtime x constant 2-D matrix: a 1x1 CONVOLUTION_2D over the last dimension (Parse).
            if (b.Dims.Length != 2 || ((TfLiteBatchMatMulParams)node.BuiltinData!).AdjX || a.Dims.Length < 2)
                throw new GpuDelegateException("Not supported batched mat mul case");
            return;
        }
        int r = a.Dims.Length;
        if (r < 2 || b.Dims.Length != r) throw new GpuDelegateException("BatchMatMul operands must both have rank 2, 3 or 4.");
        for (int d = 0; d < r - 2; d++)
            if (a.Dims[d] != b.Dims[d] && a.Dims[d] != 1 && b.Dims[d] != 1) throw new GpuDelegateException("BatchMatMul batch dimensions do not broadcast.");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var p = (TfLiteBatchMatMulParams)tfNode.BuiltinData!;
        if (reader.IsConstant(1))
        {
            // BatchedMatMulOperationParser with one runtime input: the constant [K, N] (or [N, K] with adj_y) becomes
            // the weights of a 1x1 convolution, O = N, I = K. Port note: upstream ignores adj_y here; the port honours it.
            var bt = reader.GetInputTensor(1);
            var src = reader.ConstantFloats(1);
            int k = p.AdjY ? bt.Dims[1] : bt.Dims[0], n = p.AdjY ? bt.Dims[0] : bt.Dims[1];
            var w = new float[n * k];
            for (int o = 0; o < n; o++)
                for (int i = 0; i < k; i++) w[o * k + i] = p.AdjY ? src[o * k + i] : src[i * n + o];
            var conv = graph.NewNode(OperationType.Convolution2D, new Convolution2DAttributes { Weights = w, O = n, KH = 1, KW = 1, I = k });
            reader.AddInput(conv, 0);
            reader.AddOutputs(conv);
            return;
        }
        var node = graph.NewNode(OperationType.BatchedMatMul,
            new MatMulAttributes { AdjX = p.AdjX, AdjY = p.AdjY, Rank2 = reader.GetInputTensor(0).Dims.Length == 2 });
        reader.AddInput(node, 0);
        reader.AddInput(node, 1);
        reader.AddOutputs(node);
    }
}
