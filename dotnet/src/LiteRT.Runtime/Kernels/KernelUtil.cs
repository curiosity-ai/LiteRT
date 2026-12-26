// Port of tflite/kernels/kernel_util.{h,cc} and the TF_LITE_ENSURE* macros.
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using LiteRT.Runtime.Kernels.Internal;

namespace LiteRT.Runtime.Kernels;

public static unsafe class KernelUtil
{
    // ---- TF_LITE_ENSURE* ----
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Ensure([DoesNotReturnIf(false)] bool condition,
        [CallerArgumentExpression(nameof(condition))] string? expr = null)
    {
        if (!condition) Fail($"{expr} was not true.");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void EnsureMsg([DoesNotReturnIf(false)] bool condition, string message)
    {
        if (!condition) Fail(message);
    }

    /// <summary>Interpolated overload: the message is only formatted when the check fails, so a passing
    /// check on the Invoke path allocates nothing.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void EnsureMsg([DoesNotReturnIf(false)] bool condition,
        [InterpolatedStringHandlerArgument(nameof(condition))] ref EnsureMessageHandler message)
    {
        if (!condition) Fail(message.ToStringAndClear());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void EnsureEq<T>(T a, T b,
        [CallerArgumentExpression(nameof(a))] string? ea = null,
        [CallerArgumentExpression(nameof(b))] string? eb = null) where T : IEquatable<T>
    {
        if (!a.Equals(b)) Fail($"{ea} != {eb} ({a} != {b})");
    }

    public static void EnsureTypesEq(TfLiteType a, TfLiteType b,
        [CallerArgumentExpression(nameof(a))] string? ea = null,
        [CallerArgumentExpression(nameof(b))] string? eb = null)
    {
        if (a != b) Fail($"{ea} != {eb} ({a.GetName()} != {b.GetName()})");
    }

    [DoesNotReturn]
    public static void Fail(string message) => throw new TfLiteException(message);

    [DoesNotReturn]
    public static TfLiteStatus UnsupportedType(TfLiteType type, string op) =>
        throw new TfLiteException($"Type {type.GetName()} is unsupported by op {op}.");

    // ---- tensor access ----
    public static int NumInputs(TfLiteNode node) => node.Inputs.Length;
    public static int NumOutputs(TfLiteNode node) => node.Outputs.Length;
    public static int NumDimensions(TfLiteTensor t) => t.Dims.Length;
    public static int SizeOfDimension(TfLiteTensor t, int dim) => t.Dims[dim];

    /// <summary>Port of GetVariableInput: an input that must be a variable (state) tensor.</summary>
    public static TfLiteTensor GetVariableInput(TfLiteContext context, TfLiteNode node, int index)
    {
        var t = GetInput(context, node, index);
        EnsureMsg(t.IsVariable, $"Input {index} must be a variable tensor.");
        return t;
    }

    public static TfLiteTensor GetInput(TfLiteContext context, TfLiteNode node, int index)
    {
        if (index < 0 || index >= node.Inputs.Length) Fail($"Input index {index} out of range.");
        int ti = node.Inputs[index];
        if (ti < 0 || ti >= context.TensorsSize) Fail($"Input {index} is missing or invalid.");
        return context.GetTensor(ti);
    }

    public static TfLiteTensor? GetOptionalInputTensor(TfLiteContext context, TfLiteNode node, int index)
    {
        if (index < 0 || index >= node.Inputs.Length) return null;
        int ti = node.Inputs[index];
        return ti < 0 ? null : context.GetTensor(ti);
    }

    public static TfLiteTensor GetOutput(TfLiteContext context, TfLiteNode node, int index)
    {
        if (index < 0 || index >= node.Outputs.Length) Fail($"Output index {index} out of range.");
        int ti = node.Outputs[index];
        if (ti < 0 || ti >= context.TensorsSize) Fail($"Output {index} is missing or invalid.");
        return context.GetTensor(ti);
    }

    public static TfLiteTensor GetTemporary(TfLiteContext context, TfLiteNode node, int index) =>
        context.GetTensor(node.Temporaries[index]);

    public static bool IsConstantTensor(TfLiteTensor t) => t.AllocationType == TfLiteAllocationType.MmapRo;
    public static bool IsConstantOrPersistentTensor(TfLiteTensor t) =>
        t.AllocationType is TfLiteAllocationType.MmapRo or TfLiteAllocationType.PersistentRo;
    public static bool IsDynamicTensor(TfLiteTensor t) => t.AllocationType == TfLiteAllocationType.Dynamic;

    /// <summary>Port of <c>SetTensorToDynamic</c>.</summary>
    public static void SetTensorToDynamic(TfLiteTensor t)
    {
        if (t.AllocationType != TfLiteAllocationType.Dynamic)
        {
            t.AllocationType = TfLiteAllocationType.Dynamic;
            t.Data = null;
        }
    }

    /// <summary>Port of <c>SetTensorToPersistentRo</c>.</summary>
    public static void SetTensorToPersistentRo(TfLiteTensor t)
    {
        if (t.AllocationType != TfLiteAllocationType.PersistentRo)
        {
            t.AllocationType = TfLiteAllocationType.PersistentRo;
            t.Data = null;
        }
    }

    public static bool HaveSameShapes(TfLiteTensor a, TfLiteTensor b) => a.Dims.AsSpan().SequenceEqual(b.Dims);

    /// <summary>Port of <c>GetTensorShape</c>.</summary>
    public static RuntimeShape GetTensorShape(TfLiteTensor? t) => t == null ? new RuntimeShape(0) : new RuntimeShape(t.Dims);

    public static int[] CopyDims(TfLiteTensor t) => (int[])t.Dims.Clone();

    /// <summary>Port of <c>CalculateShapeForBroadcast</c> (2 inputs).</summary>
    public static int[] CalculateShapeForBroadcast(TfLiteTensor input1, TfLiteTensor input2)
    {
        int dims1 = input1.Dims.Length, dims2 = input2.Dims.Length;
        int outDims = Math.Max(dims1, dims2);
        var shape = new int[outDims];
        for (int i = 0; i < outDims; ++i)
        {
            int d1 = i >= dims1 ? 1 : input1.Dims[dims1 - i - 1];
            int d2 = i >= dims2 ? 1 : input2.Dims[dims2 - i - 1];
            if (!(d1 == d2 || d1 == 1 || d2 == 1))
                Fail($"Given shapes, [{string.Join(",", input1.Dims)}] and [{string.Join(",", input2.Dims)}], are not broadcastable.");
            shape[outDims - i - 1] = (d1 == 0 || d2 == 0) ? 0 : Math.Max(d1, d2);
        }
        return shape;
    }

    /// <summary>Port of <c>CalculateShapeForBroadcast</c> (3 inputs).</summary>
    public static int[] CalculateShapeForBroadcast(TfLiteTensor input1, TfLiteTensor input2, TfLiteTensor input3)
    {
        int dims1 = input1.Dims.Length, dims2 = input2.Dims.Length, dims3 = input3.Dims.Length;
        int outDims = Math.Max(Math.Max(dims1, dims2), dims3);
        var shape = new int[outDims];
        for (int i = 0; i < outDims; ++i)
        {
            int d1 = i >= dims1 ? 1 : input1.Dims[dims1 - i - 1];
            int d2 = i >= dims2 ? 1 : input2.Dims[dims2 - i - 1];
            int d3 = i >= dims3 ? 1 : input3.Dims[dims3 - i - 1];
            int min = Math.Min(Math.Min(d1, d2), d3);
            int max = Math.Max(Math.Max(d1, d2), d3);
            if (min == 0) max = 0;
            if (!(d1 == 1 || d1 == max) || !(d2 == 1 || d2 == max) || !(d3 == 1 || d3 == max))
                Fail("Given shapes are not broadcastable.");
            shape[outDims - i - 1] = max;
        }
        return shape;
    }

    /// <summary>Port of <c>CalculateActivationRange&lt;float&gt;</c>.</summary>
    public static void CalculateActivationRange(TfLiteFusedActivation activation, out float min, out float max)
    {
        switch (activation)
        {
            case TfLiteFusedActivation.Relu: min = 0; max = float.MaxValue; break;
            case TfLiteFusedActivation.Relu6: min = 0; max = 6; break;
            case TfLiteFusedActivation.ReluN1To1: min = -1; max = 1; break;
            default: min = float.MinValue; max = float.MaxValue; break;
        }
    }

    /// <summary>The XNNPACK delegate's output range of a node that runs as XNNPACK's operator (default mode), after the
    /// clamp nodes XNNPACK's subgraph merged into it (Subgraph.FuseXnnClamps); marks the merged bounds as applied, so
    /// the elided clamp nodes copy this node's output.</summary>
    internal static void XnnActivationRange(TfLiteNode? node, TfLiteFusedActivation activation, out float min, out float max)
    {
        if (node is { XnnFusedClamp: true })
        {
            min = node.XnnFusedMin;
            max = node.XnnFusedMax;
            node.XnnFusedApplied = true;
            return;
        }
        CalculateActivationRange(activation, true, out min, out max);
    }

    /// <summary><see cref="CalculateActivationRange(TfLiteFusedActivation, out float, out float)"/>, or with
    /// <paramref name="xnn"/> (default mode: the op runs as XNNPACK's) the XNNPACK delegate's
    /// ConvertActivationToOutputRange: no activation and RELU leave infinities alone ([-inf, +inf], [0, +inf]).</summary>
    public static void CalculateActivationRange(TfLiteFusedActivation activation, bool xnn, out float min, out float max)
    {
        CalculateActivationRange(activation, out min, out max);
        if (!xnn) return;
        if (activation is not (TfLiteFusedActivation.Relu or TfLiteFusedActivation.Relu6 or TfLiteFusedActivation.ReluN1To1))
            min = float.NegativeInfinity;
        if (activation is not (TfLiteFusedActivation.Relu6 or TfLiteFusedActivation.ReluN1To1)) max = float.PositiveInfinity;
    }

    /// <summary>Port of <c>CalculateActivationRange&lt;int32_t&gt;</c> / int64.</summary>
    public static void CalculateActivationRange(TfLiteFusedActivation activation, out int min, out int max)
    {
        switch (activation)
        {
            case TfLiteFusedActivation.Relu: min = 0; max = int.MaxValue; break;
            case TfLiteFusedActivation.Relu6: min = 0; max = 6; break;
            case TfLiteFusedActivation.ReluN1To1: min = -1; max = 1; break;
            default: min = int.MinValue; max = int.MaxValue; break;
        }
    }

    public static void CalculateActivationRange(TfLiteFusedActivation activation, out long min, out long max)
    {
        switch (activation)
        {
            case TfLiteFusedActivation.Relu: min = 0; max = long.MaxValue; break;
            case TfLiteFusedActivation.Relu6: min = 0; max = 6; break;
            case TfLiteFusedActivation.ReluN1To1: min = -1; max = 1; break;
            default: min = long.MinValue; max = long.MaxValue; break;
        }
    }

    private static int QuantizeForActivation(float scale, int zeroPoint, float f)
    {
        float tmp = QuantizationUtil.TfLiteRound(f / scale);
        if (!(tmp >= int.MinValue && tmp <= int.MaxValue)) Fail("Quantized activation bound overflows int32.");
        return zeroPoint + (int)tmp;
    }

    /// <summary>
    /// The quantized output range XNNPACK uses for an int8 / uint8 node (default mode): the delegate's
    /// ConvertActivationToOutputRange bounds (none: ±inf, RELU: [0, inf), RELU6: [0, 6], RELU_N1_TO_1: [-1, 1]), quantized
    /// like xnn_qs8_quantize / xnn_qu8_quantize: <c>lrintf(clamp(v / scale + zp, qmin, qmax))</c>. It differs from
    /// <see cref="CalculateActivationRangeQuantized"/> only where v / scale + zp rounds differently (ties go to even, and
    /// the zero point is added in float). Other activations (which the delegate does not take) keep the builtin range.
    /// </summary>
    public static void XnnActivationRangeQuantized(TfLiteFusedActivation activation, TfLiteTensor output, ref int actMin, ref int actMax)
    {
        float lo, hi;
        switch (activation)
        {
            case TfLiteFusedActivation.None: lo = float.NegativeInfinity; hi = float.PositiveInfinity; break;
            case TfLiteFusedActivation.Relu: lo = 0f; hi = float.PositiveInfinity; break;
            case TfLiteFusedActivation.Relu6: lo = 0f; hi = 6f; break;
            case TfLiteFusedActivation.ReluN1To1: lo = -1f; hi = 1f; break;
            default: return;
        }
        float qmin, qmax;
        switch (output.Type)
        {
            case TfLiteType.UInt8: qmin = 0; qmax = 255; break;
            case TfLiteType.Int8: qmin = -128; qmax = 127; break;
            default: return;
        }
        float scale = output.Params.Scale, zp = output.Params.ZeroPoint;
        static int Q(float v, float scale, float zp, float qmin, float qmax) =>
            (int)MathF.Round(MathF.Min(MathF.Max(v / scale + zp, qmin), qmax), MidpointRounding.ToEven);
        actMin = Q(lo, scale, zp, qmin, qmax);
        actMax = Q(hi, scale, zp, qmin, qmax);
    }

    /// <summary>Port of <c>CalculateActivationRangeQuantized</c>.</summary>
    public static void CalculateActivationRangeQuantized(TfLiteFusedActivation activation, TfLiteTensor output, out int actMin, out int actMax)
    {
        int qmin, qmax;
        switch (output.Type)
        {
            case TfLiteType.UInt8: qmin = byte.MinValue; qmax = byte.MaxValue; break;
            case TfLiteType.Int8: qmin = sbyte.MinValue; qmax = sbyte.MaxValue; break;
            case TfLiteType.Int16: qmin = short.MinValue; qmax = short.MaxValue; break;
            default: Fail("CalculateActivationRangeQuantized: unsupported output type"); qmin = qmax = 0; break;
        }
        float scale = output.Params.Scale;
        int zp = output.Params.ZeroPoint;
        switch (activation)
        {
            case TfLiteFusedActivation.Relu:
                actMin = Math.Max(qmin, QuantizeForActivation(scale, zp, 0f));
                actMax = qmax;
                break;
            case TfLiteFusedActivation.Relu6:
                actMin = Math.Max(qmin, QuantizeForActivation(scale, zp, 0f));
                actMax = Math.Min(qmax, QuantizeForActivation(scale, zp, 6f));
                break;
            case TfLiteFusedActivation.ReluN1To1:
                actMin = Math.Max(qmin, QuantizeForActivation(scale, zp, -1f));
                actMax = Math.Min(qmax, QuantizeForActivation(scale, zp, 1f));
                break;
            default:
                actMin = qmin;
                actMax = qmax;
                break;
        }
    }

    /// <summary>Port of <c>GetQuantizedConvolutionMultipler</c>.</summary>
    public static double GetQuantizedConvolutionMultiplier(TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias, TfLiteTensor output)
    {
        double inputProductScale = (double)input.Params.Scale * filter.Params.Scale;
        if (bias != null)
        {
            double biasScale = bias.Params.Scale;
            double scaleDiff = Math.Abs(inputProductScale - biasScale);
            Ensure(scaleDiff / output.Params.Scale <= 0.02);
        }
        Ensure(inputProductScale >= 0);
        return inputProductScale / output.Params.Scale;
    }

    /// <summary>Port of <c>PopulateConvolutionQuantizationParams</c>.</summary>
    public static void PopulateConvolutionQuantizationParams(TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias,
        TfLiteTensor output, TfLiteFusedActivation activation, out int multiplier, out int shift,
        out int outputActivationMin, out int outputActivationMax, Span<int> perChannelMultiplier, Span<int> perChannelShift,
        int numChannels)
    {
        EnsureEq((int)input.Quantization.Type, (int)TfLiteQuantizationType.AffineQuantization);
        EnsureEq((int)filter.Quantization.Type, (int)TfLiteQuantizationType.AffineQuantization);
        var affine = filter.Quantization.Affine;
        Ensure(affine != null);
        bool isPerChannel = affine!.Scale.Length > 1;
        if (isPerChannel)
        {
            Ensure(input.Type == TfLiteType.Int8 || input.Type == TfLiteType.Int16);
            Ensure(filter.Type == TfLiteType.Int8 || filter.Type == TfLiteType.Int4);
            EnsureEq(affine.Scale.Length, numChannels);
            EnsureEq(numChannels, filter.Dims[affine.QuantizedDimension]);
        }
        float inputScale = input.Params.Scale;
        float outputScale = output.Params.Scale;
        for (int i = 0; i < numChannels; ++i)
        {
            float scale = isPerChannel ? affine.Scale[i] : affine.Scale[0];
            double effective = (double)inputScale * scale / outputScale;
            QuantizationUtil.QuantizeMultiplier(effective, out perChannelMultiplier[i], out perChannelShift[i]);
        }
        multiplier = 0;
        shift = 0;
        if (input.Type == TfLiteType.UInt8)
        {
            double real = GetQuantizedConvolutionMultiplier(input, filter, bias, output);
            QuantizationUtil.QuantizeMultiplier(real, out multiplier, out int exponent);
            shift = -exponent;
        }
        outputActivationMin = 0;
        outputActivationMax = 0;
        if (input.Type is TfLiteType.Int8 or TfLiteType.UInt8 or TfLiteType.Int16)
            CalculateActivationRangeQuantized(activation, output, out outputActivationMin, out outputActivationMax);
    }

    /// <summary>Port of <c>ActivationFunctionWithMinMax</c> (std::min(std::max(x, lo), hi)).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ActivationFunctionWithMinMax(float x, float min, float max)
    {
        float y = x < min ? min : x;   // std::max(x, min) == (x < min) ? min : x
        return max < y ? max : y;      // std::min(y, max) == (max < y) ? max : y
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int ActivationFunctionWithMinMax(int x, int min, int max) => Math.Min(Math.Max(x, min), max);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static long ActivationFunctionWithMinMax(long x, long min, long max) => Math.Min(Math.Max(x, min), max);
}

/// <summary>Formats an <see cref="KernelUtil.EnsureMsg(bool, ref EnsureMessageHandler)"/> message only when its condition is false.</summary>
[InterpolatedStringHandler]
public ref struct EnsureMessageHandler
{
    private DefaultInterpolatedStringHandler _inner;
    private readonly bool _active;

    public EnsureMessageHandler(int literalLength, int formattedCount, bool condition, out bool shouldAppend)
    {
        _active = !condition;
        _inner = _active ? new DefaultInterpolatedStringHandler(literalLength, formattedCount) : default;
        shouldAppend = _active;
    }

    public void AppendLiteral(string value) => _inner.AppendLiteral(value);
    public void AppendFormatted<T>(T value) => _inner.AppendFormatted(value);
    public void AppendFormatted<T>(T value, string? format) => _inner.AppendFormatted(value, format);
    public string ToStringAndClear() => _active ? _inner.ToStringAndClear() : string.Empty;
}
