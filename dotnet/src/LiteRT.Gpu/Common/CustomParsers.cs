// Port of the custom-op parsers of tflite/delegates/gpu/common/model_builder.cc (NewOperationParser, kTfLiteBuiltinCustom):
// TransposeConvCustomOperationParser ("Convolution2DTransposeBias"), Pooling2DOperationParser with indices
// ("MaxPoolingWithArgmax2D"), Unpooling2DOperationParser ("MaxUnpooling2D") and ResamplerOperationParser ("Resampler"),
// with the checks of tflite/tools/versioning/gpu_compatibility.cc CheckCustomOpsGpuDelegateCompatibility.
using System.Buffers.Binary;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels.Internal;

namespace LiteRT.Gpu.Common;

internal static class CustomParsers
{
    /// <summary>Port of the kTfLiteBuiltinCustom branch of <c>NewOperationParser</c>.</summary>
    public static IOperationParser? New(string? customName) => customName switch
    {
        "Convolution2DTransposeBias" => new TransposeConvCustomOperationParser(),
        "MaxPoolingWithArgmax2D" => new PoolingWithIndicesOperationParser(),
        "MaxUnpooling2D" => new Unpooling2DOperationParser(),
        "Resampler" => new ResamplerOperationParser(),
        // NewCustomOperationParser: no custom parsers are linked in by default.
        _ => null,
    };

    private static int I(ReadOnlySpan<byte> b, int k) => BinaryPrimitives.ReadInt32LittleEndian(b[(4 * k)..]);

    /// <summary>
    /// Port of <c>RetrieveCustomInitialData</c>: the custom options reinterpreted as a C struct of
    /// <paramref name="ints"/> int32 fields (upstream requires the data to be present, not its size).
    /// </summary>
    private static ReadOnlySpan<byte> CustomData(TfLiteNode node, int ints)
    {
        var b = node.CustomInitialData.Span;
        if (b.IsEmpty) throw new GpuDelegateException("Custom data is not found.");
        if (b.Length < 4 * ints) throw new GpuDelegateException("Custom data is too small.");
        return b;
    }

    /// <summary><c>TfLitePoolParams</c>: padding, stride_width, stride_height, filter_width, filter_height, activation.</summary>
    public static TfLitePoolParams PoolParams(TfLiteNode node)
    {
        var b = CustomData(node, 6);
        return new TfLitePoolParams
        {
            Padding = (TfLitePadding)I(b, 0), StrideWidth = I(b, 1), StrideHeight = I(b, 2), FilterWidth = I(b, 3),
            FilterHeight = I(b, 4), Activation = (TfLiteFusedActivation)I(b, 5),
        };
    }

    /// <summary><c>TfLiteTransposeConvParams</c>: padding, stride_width, stride_height; null without custom data.</summary>
    public static TfLiteTransposeConvParams? TransposeConvParams(TfLiteNode node)
    {
        var b = node.CustomInitialData.Span;
        if (b.Length < 12) return null;
        return new TfLiteTransposeConvParams { Padding = (TfLitePadding)I(b, 0), StrideWidth = I(b, 1), StrideHeight = I(b, 2) };
    }

    /// <summary>Port of <c>ToHW</c>: non-positive sizes become 1.</summary>
    public static int Hw(int v) => v > 0 ? v : 1;

    /// <summary>
    /// Port of <c>CalculateSamePadding(input, kernel, dilation = 1, stride)</c> split as <c>MakeSamePadding</c> does:
    /// (prepended, appended).
    /// </summary>
    public static (int Prepended, int Appended) SamePadding(int input, int kernel, int stride)
    {
        int total = Math.Max(0, kernel - (input - 1) % stride - 1);
        return (total / 2, total - total / 2);
    }

    /// <summary>Port of <c>CheckInputsOutputs</c>: the number of runtime (non-constant) inputs and of outputs.</summary>
    public static void CheckInputsOutputs(TfLiteContext context, TfLiteNode node, int runtimeInputs, int outputs)
    {
        int runtime = 0;
        foreach (int i in node.Inputs)
            if (i >= 0 && context.GetTensor(i).AllocationType != TfLiteAllocationType.MmapRo) runtime++;
        if (runtime != runtimeInputs)
            throw new GpuDelegateException($"Expected {runtimeInputs} runtime input tensor(s), but node has {runtime} runtime input(s).");
        int outs = node.Outputs.Count(o => o >= 0);
        if (outs != outputs) throw new GpuDelegateException($"Expected {outputs} output tensor(s), but node has {outs} output(s).");
    }

    public static void CheckKernelsAndStrides(int kh, int kw, int sh, int sw)
    {
        if (kh <= 0 || kw <= 0) throw new GpuDelegateException($"Incorrect kernel values: kernel_height = {kh}, kernel_width = {kw}");
        CheckStrides(sh, sw);
    }

    public static void CheckStrides(int sh, int sw)
    {
        if (sh <= 0 || sw <= 0) throw new GpuDelegateException($"Incorrect stride values: stride_height = {sh}, stride_width = {sw}");
    }

    /// <summary>
    /// The port takes output shapes from the TfLite tensors: they must be the shape upstream computes. Port note:
    /// upstream's parsers keep the tensor's shape and the attributes they computed even when the two disagree (a
    /// Convolution2DTransposeBias whose SAME padding differs from the model's), and then compute shifted results; the
    /// port leaves such a node on the CPU.
    /// </summary>
    public static void CheckOutputShape(TfLiteContext context, TfLiteNode node, int b, int h, int w, int c)
    {
        var t = context.GetTensor(node.Outputs[0]);
        if (t.Dims.Length != 4 || t.Dims[0] != b || t.Dims[1] != h || t.Dims[2] != w || t.Dims[3] != c)
            throw new GpuDelegateException($"Output shape [{string.Join(", ", t.Dims)}] differs from the computed [{b}, {h}, {w}, {c}].");
    }
}

/// <summary>
/// TransposeConvCustomOperationParser: inputs (input, OHWI weights, optional bias), raw TfLiteTransposeConvParams
/// (absent: stride 1, no padding). The padding is <c>UpdatePadding</c> on the input shape (GPU same padding).
/// </summary>
internal sealed class TransposeConvCustomOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        // CheckTensorIsAvailable(1); ReadTensor(1) needs a constant (port: checked here, upstream fails in Parse).
        ParserUtil.RequireConstant(context, node, 1, "Convolution2DTransposeBias weights");
        if (ParserUtil.HasInput(node, 2)) ParserUtil.RequireConstant(context, node, 2, "Convolution2DTransposeBias bias");
        var p = CustomParsers.TransposeConvParams(node) ?? throw new GpuDelegateException("Custom data is not found.");
        CustomParsers.CheckStrides(p.StrideHeight, p.StrideWidth);
        var input = context.GetTensor(node.Inputs[0]);
        var w = context.GetTensor(node.Inputs[1]);
        if (input.Dims.Length != 4 || w.Dims.Length != 4 || input.Dims[3] != w.Dims[3])
            throw new GpuDelegateException("Convolution2DTransposeBias expects a 4-D input and OHWI weights.");
        var (_, _, _, _, oh, ow) = Geometry(p, input, w);
        CustomParsers.CheckOutputShape(context, node, input.Dims[0], oh, ow, w.Dims[0]);
    }

    /// <summary>
    /// ConvolutionTransposedAttributes: stride, MakeSamePadding (SAME) or none, and <c>CalculateOutputShape</c>:
    /// (in − 1) · stride − (prepended + appended) + kernel.
    /// </summary>
    private static (int Sh, int Sw, int Top, int Left, int Oh, int Ow) Geometry(TfLiteTransposeConvParams? p, TfLiteTensor input, TfLiteTensor w)
    {
        int sh = p != null ? p.StrideHeight : 1, sw = p != null ? p.StrideWidth : 1;
        int kh = w.Dims[1], kw = w.Dims[2];
        (int, int) ph = (0, 0), pw = (0, 0);
        if (p is { Padding: TfLitePadding.Same })
        {
            ph = CustomParsers.SamePadding(input.Dims[1], kh, sh);
            pw = CustomParsers.SamePadding(input.Dims[2], kw, sw);
        }
        int oh = (input.Dims[1] - 1) * sh - (ph.Item1 + ph.Item2) + kh;
        int ow = (input.Dims[2] - 1) * sw - (pw.Item1 + pw.Item2) + kw;
        return (sh, sw, ph.Item1, pw.Item1, oh, ow);
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var p = CustomParsers.TransposeConvParams(tfNode);
        var wt = reader.GetInputTensor(1);
        var (sh, sw, top, left, _, _) = Geometry(p, reader.GetInputTensor(0), wt);
        var node = graph.NewNode(OperationType.ConvolutionTransposed, new ConvolutionTransposedAttributes
        {
            Weights = reader.ConstantFloats(1), O = wt.Dims[0], KH = wt.Dims[1], KW = wt.Dims[2], I = wt.Dims[3],
            Bias = ParserUtil.HasInput(tfNode, 2) ? reader.ConstantFloats(2) : null,
            StrideH = sh, StrideW = sw, PadTop = top, PadLeft = left,
        });
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
    }
}

/// <summary>
/// Pooling2DOperationParser(MAX) for "MaxPoolingWithArgmax2D": raw TfLitePoolParams; the second output is the INT32
/// indices tensor (declared float32 in the model), <c>output_indices</c> set when it is present.
/// </summary>
internal sealed class PoolingWithIndicesOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 2);
        // CheckPooling2DGpuDelegateCompatibility, custom case.
        var p = CustomParsers.PoolParams(node);
        CustomParsers.CheckInputsOutputs(context, node, 1, 2);
        CustomParsers.CheckKernelsAndStrides(p.FilterHeight, p.FilterWidth, p.StrideHeight, p.StrideWidth);
        if (p.Activation is not (TfLiteFusedActivation.None or TfLiteFusedActivation.Relu or TfLiteFusedActivation.Relu6
            or TfLiteFusedActivation.ReluN1To1 or TfLiteFusedActivation.Tanh or TfLiteFusedActivation.Sigmoid))
            throw new GpuDelegateException("Unsupported fused activation.");
        if (context.GetTensor(node.Inputs[0]).Dims.Length != 4) throw new GpuDelegateException("Pooling expects a 4-D input.");
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var p = CustomParsers.PoolParams(tfNode);
        var input = BHWC.FromTensor(reader.GetInputTensor(0));
        int kh = CustomParsers.Hw(p.FilterHeight), kw = CustomParsers.Hw(p.FilterWidth);
        int sh = CustomParsers.Hw(p.StrideHeight), sw = CustomParsers.Hw(p.StrideWidth);
        int top = 0, left = 0;
        if (p.Padding == TfLitePadding.Same)
        {
            top = CustomParsers.SamePadding(input.H, kh, sh).Prepended;
            left = CustomParsers.SamePadding(input.W, kw, sw).Prepended;
        }
        var attr = new Pooling2DAttributes { Max = true, KH = kh, KW = kw, StrideH = sh, StrideW = sw, PadTop = top, PadLeft = left };
        var node = graph.NewNode(OperationType.Pooling2D, attr);
        reader.AddInput(node, 0);
        reader.AddOutput(node, tfNode.Outputs[0]);
        ModelBuilder.MaybeFuseActivation(p.Activation, graph, node);
        // The second output is added after MaybeFuseActivation, so the activation only follows the pooled values.
        if (tfNode.Outputs.Length > 1 && tfNode.Outputs[1] >= 0)
        {
            reader.AddOutput(node, tfNode.Outputs[1]);
            node.Outputs[1].Int32Data = true;
            node.Outputs[1].IntegerValues = true;
            attr.OutputIndices = true;
        }
    }
}

/// <summary>Unpooling2DOperationParser: inputs (values, indices), raw TfLitePoolParams.</summary>
internal sealed class Unpooling2DOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        CustomParsers.CheckInputsOutputs(context, node, 2, 1);
        var p = CustomParsers.PoolParams(node);
        CustomParsers.CheckKernelsAndStrides(p.FilterHeight, p.FilterWidth, p.StrideHeight, p.StrideWidth);
        var input = context.GetTensor(node.Inputs[0]);
        if (input.Dims.Length != 4) throw new GpuDelegateException("MaxUnpooling2D expects a 4-D input.");
        var a = Attributes(p, BHWC.FromTensor(input));
        // CalculateOutputShape(MaxUnpooling2DAttributes): in · stride − prepended − appended.
        var (ph, pw) = (a.PadH, a.PadW);
        int top = p.Padding == TfLitePadding.Same ? CustomParsers.SamePadding(input.Dims[1], a.KH, a.StrideH).Prepended : 0;
        int left = p.Padding == TfLitePadding.Same ? CustomParsers.SamePadding(input.Dims[2], a.KW, a.StrideW).Prepended : 0;
        CustomParsers.CheckOutputShape(context, node, input.Dims[0], input.Dims[1] * a.StrideH - top - ph,
            input.Dims[2] * a.StrideW - left - pw, input.Dims[3]);
    }

    private static MaxUnpooling2DAttributes Attributes(TfLitePoolParams p, BHWC input)
    {
        var a = new MaxUnpooling2DAttributes
        {
            KH = CustomParsers.Hw(p.FilterHeight), KW = CustomParsers.Hw(p.FilterWidth),
            StrideH = CustomParsers.Hw(p.StrideHeight), StrideW = CustomParsers.Hw(p.StrideWidth),
        };
        if (p.Padding == TfLitePadding.Same)
        {
            a.PadH = CustomParsers.SamePadding(input.H, a.KH, a.StrideH).Appended;
            a.PadW = CustomParsers.SamePadding(input.W, a.KW, a.StrideW).Appended;
        }
        return a;
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var p = CustomParsers.PoolParams(tfNode);
        var node = graph.NewNode(OperationType.MaxUnpooling2D, Attributes(p, BHWC.FromTensor(reader.GetInputTensor(0))));
        reader.AddInput(node, 0);
        reader.AddInput(node, 1);
        reader.AddOutputs(node);
    }
}

/// <summary>ResamplerOperationParser: bilinear sampling of src at the (x, y) coordinates of warp.</summary>
internal sealed class ResamplerOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        CustomParsers.CheckInputsOutputs(context, node, 2, 1);
        var src = context.GetTensor(node.Inputs[0]);
        var warp = context.GetTensor(node.Inputs[1]);
        if (src.Dims.Length != 4 || warp.Dims.Length != 4) throw new GpuDelegateException("src or warp dims size != 4");
        if (src.Dims[0] != warp.Dims[0]) throw new GpuDelegateException("src.b != warp.b");
        if (warp.Dims[3] < 2) throw new GpuDelegateException("warp.c < 2");
        CustomParsers.CheckOutputShape(context, node, src.Dims[0], warp.Dims[1], warp.Dims[2], src.Dims[3]);
    }

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var node = graph.NewNode(OperationType.Resampler);
        reader.AddInput(node, 0);
        reader.AddInput(node, 1);
        reader.AddOutputs(node);
    }
}
