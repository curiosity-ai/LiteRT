// Port of tflite/delegates/gpu/common/model_builder.cc (TFLiteOperationParser implementations, ObjectReader,
// BuildModel, GetOpsToReplace) for the operations the port's tasks implement.
using LiteRT.Runtime;
using LiteRT.Schema.Tflite;

namespace LiteRT.Gpu.Common;

/// <summary>Port of <c>ObjectReader</c>: maps TfLite tensors of the partition to graph values.</summary>
public sealed unsafe class ObjectReader(TfLiteContext context, GraphFloat32 graph, Dictionary<int, Value> tensorToValue, TfLiteNode node,
    bool allowQuantOps = false)
{
    public TfLiteContext Context => context;
    public TfLiteNode TfLiteNode => node;
    public int NumInputs => node.Inputs.Length;
    public TfLiteTensor GetInputTensor(int i) => context.GetTensor(node.Inputs[i]);
    public TfLiteTensor GetOutputTensor(int i) => context.GetTensor(node.Outputs[i]);
    public bool IsConstant(int i) => node.Inputs[i] >= 0 && GetInputTensor(i).AllocationType == TfLiteAllocationType.MmapRo;

    /// <summary>The value of tensor <paramref name="tensorIndex"/>, created as a graph input on first use.</summary>
    public Value ValueFor(int tensorIndex)
    {
        if (tensorToValue.TryGetValue(tensorIndex, out var v)) return v;
        var t = context.GetTensor(tensorIndex);
        v = graph.NewValue(BHWC.FromTensor(t), tensorIndex);
        if (t.AllocationType == TfLiteAllocationType.MmapRo) v.ConstData = ReadFloats(t);
        else if (t.Type == TfLiteType.Int32) v.IntegerValues = true;
        else if (allowQuantOps && t.Type is TfLiteType.Int8 or TfLiteType.UInt8) v.QuantParams = PopulateQuantParams(t);
        tensorToValue[tensorIndex] = v;
        return v;
    }

    /// <summary>
    /// Port of <c>PopulateQuantParams</c> (model_builder_helper.cc): the float range of a per-tensor quantized
    /// int8 / uint8 tensor. Port note: upstream (ReadNonConstantTensor) adds a float32 twin of the tensor to the TfLite
    /// graph (quant_conversion_map) and dequantizes / quantizes partition inputs / outputs into it; the port keeps the
    /// value bound to the quantized tensor and converts at the host copy (InferenceContext), with the same arithmetic.
    /// </summary>
    public static QuantizeAndDequantizeAttributes PopulateQuantParams(TfLiteTensor t)
    {
        if (t.Quantization.Type != TfLiteQuantizationType.AffineQuantization)
            throw new GpuDelegateException($"Tensor not quantized: {t.Name}");
        if (t.Quantization.Affine is { Scale.Length: > 1 })
            throw new GpuDelegateException($"Non-constant per-channel quantized tensor: {t.Name}");
        float scale = t.Params.Scale, zp = t.Params.ZeroPoint;
        float qmin = t.Type == TfLiteType.UInt8 ? 0 : -128, qmax = t.Type == TfLiteType.UInt8 ? 255 : 127;
        return new QuantizeAndDequantizeAttributes { Min = scale * (qmin - zp), Max = scale * (qmax - zp), Scale = scale };
    }

    public void AddInput(Node n, int inputIndex) => GraphFloat32.AddConsumer(n, ValueFor(node.Inputs[inputIndex]));

    /// <summary>
    /// Adds input <paramref name="inputIndex"/> broadcast to rank <paramref name="rank"/>: a lower-rank tensor gets
    /// leading 1-dimensions (a reshaped constant, or a RESHAPE node before <paramref name="n"/> for runtime tensors).
    /// Port note: upstream's parsers reshape lower-rank operands the same way (via ExtractTensorShape of the
    /// broadcast shape); the explicit RESHAPE keeps the port's single shape per value.
    /// </summary>
    public void AddInputAligned(Node n, int inputIndex, int rank)
    {
        var t = GetInputTensor(inputIndex);
        if (t.Dims.Length >= rank || t.NumElements == 1)
        {
            AddInput(n, inputIndex);
            return;
        }
        var shape = BHWC.Aligned(t.Dims, rank);
        var src = ValueFor(node.Inputs[inputIndex]);
        if (src.ConstData != null)
        {
            var c = graph.NewValue(shape);
            c.ConstData = src.ConstData;
            GraphFloat32.AddConsumer(n, c);
            return;
        }
        var reshape = graph.NewNodeBefore(n, OperationType.Reshape);
        GraphFloat32.AddConsumer(reshape, src);
        var v = graph.NewValue(shape);
        GraphFloat32.SetProducer(reshape, v);
        GraphFloat32.AddConsumer(n, v);
    }

    /// <summary>Data of constant input <paramref name="inputIndex"/> (also one produced by a delegated DEQUANTIZE of a constant).</summary>
    public float[] ConstantFloats(int inputIndex)
    {
        if (tensorToValue.TryGetValue(node.Inputs[inputIndex], out var v) && v.ConstData != null) return v.ConstData;
        var src = ModelBuilder.ConstantSource(context, node.Inputs[inputIndex])
                  ?? throw new GpuDelegateException($"Input {inputIndex} is not constant.");
        return ReadFloats(context.GetTensor(src));
    }

    /// <summary>Maps an output tensor to a constant value (DEQUANTIZE of a constant: GetOpsToReplace's quant_conversion_map).</summary>
    public void SetConstantOutput(int outputIndex, float[] data)
    {
        int ti = node.Outputs[outputIndex];
        var v = graph.NewValue(BHWC.FromTensor(context.GetTensor(ti)), ti);
        v.ConstData = data;
        tensorToValue[ti] = v;
    }

    public void AddOutputs(Node n)
    {
        foreach (int o in node.Outputs) AddOutput(n, o);
    }

    public void AddOutput(Node n, int tensorIndex)
    {
        var t = context.GetTensor(tensorIndex);
        if (tensorToValue.TryGetValue(tensorIndex, out var existing))
        {
            if (existing.Producer != null) throw new GpuDelegateException($"Tensor {tensorIndex} has two producers.");
            GraphFloat32.SetProducer(n, existing);
            return;
        }
        var v = graph.NewValue(BHWC.FromTensor(t), tensorIndex);
        if (allowQuantOps && t.Type is TfLiteType.Int8 or TfLiteType.UInt8) v.QuantParams = PopulateQuantParams(t);
        if (t.Type == TfLiteType.Int32) v.IntegerValues = true;
        tensorToValue[tensorIndex] = v;
        GraphFloat32.SetProducer(n, v);
    }

    /// <summary>Port of <c>VerifyInputsConstsOutputs</c>.</summary>
    public bool HasInputsConstsOutputs(int runtimeInputs, int constInputs, int outputs)
    {
        int runtime = 0, consts = 0;
        for (int i = 0; i < node.Inputs.Length; i++)
        {
            if (node.Inputs[i] < 0) continue;
            if (IsConstant(i)) consts++; else runtime++;
        }
        return runtime == runtimeInputs && consts == constInputs && node.Outputs.Length == outputs;
    }

    /// <summary>Constant tensor data as float (float32 / float16 / bfloat16 read directly, int8 / uint8 dequantized).</summary>
    public static float[] ReadFloats(TfLiteTensor t)
    {
        long n = t.NumElements;
        var r = new float[n];
        byte* data = t.Data;
        byte[]? dense = null;
        if (t.Sparsity != null)
        {
            // model_builder_helper.cc: sparse constants are densified with sparsity::FormatConverter.
            int es = t.Type switch
            {
                TfLiteType.Float32 => 4,
                TfLiteType.Float16 => 2,
                TfLiteType.Int8 => 1,
                _ => throw new GpuDelegateException($"Unsupported sparse constant type {t.Type}."),
            };
            dense = new byte[n * es];
            fixed (byte* d = dense)
                new LiteRT.Runtime.Kernels.Ops.SparseKernels.FormatConverter(t.Dims, t.Sparsity).SparseToDense(t.Data, n, d, es);
        }
        fixed (byte* densePtr = dense)
        {
            if (dense != null) data = densePtr;
            Convert(t, data, n, r);
        }
        return r;
    }

    /// <summary>
    /// Port of <c>DequantizeConstantTensor</c>: reference_ops::Dequantize / PerChannelDequantize, i.e.
    /// (float)(scale · (q − zero_point)) with a double scale; per-channel zero points fall back to zero_point[0].
    /// </summary>
    private static void Dequantize(TfLiteTensor t, long n, float[] r, Func<long, int> q)
    {
        var a = t.Quantization.Affine;
        int ch = a != null && a.Scale.Length > 1 ? a.QuantizedDimension : -1;
        long inner = 1;
        if (ch >= 0) for (int d = ch + 1; d < t.Dims.Length; d++) inner *= t.Dims[d];
        for (long i = 0; i < n; i++)
        {
            int c = ch >= 0 ? (int)(i / inner % a!.Scale.Length) : 0;
            double scale = ch >= 0 ? a!.Scale[c] : t.Params.Scale;
            int zp = ch >= 0 ? (a!.ZeroPoint.Length == a.Scale.Length ? a.ZeroPoint[c] : a.ZeroPoint.Length > 0 ? a.ZeroPoint[0] : 0) : t.Params.ZeroPoint;
            r[i] = (float)(scale * (q(i) - zp));
        }
    }

    /// <summary>Constant types <see cref="ReadFloats"/> converts.</summary>
    public static bool IsReadableConstant(TfLiteTensor t) =>
        t.Type is TfLiteType.Float32 or TfLiteType.Float16 or TfLiteType.Int32 or TfLiteType.Int8 or TfLiteType.UInt8 or TfLiteType.Bool
        && t.Quantization.Params is null or TfLiteAffineQuantization;

    private static void Convert(TfLiteTensor t, byte* data, long n, float[] r)
    {
        switch (t.Type)
        {
            case TfLiteType.Float32: new ReadOnlySpan<float>(data, (int)n).CopyTo(r); break;
            case TfLiteType.Float16: for (long i = 0; i < n; i++) r[i] = (float)((Half*)data)[i]; break;
            case TfLiteType.Int32 when t.Quantization.Affine != null:
                // CreateVectorCopyData<float>: int32 constants (quantized biases) are dequantized too.
                Dequantize(t, n, r, i => ((int*)data)[i]);
                break;
            case TfLiteType.Int32: for (long i = 0; i < n; i++) r[i] = ((int*)data)[i]; break;
            case TfLiteType.Bool: for (long i = 0; i < n; i++) r[i] = data[i] != 0 ? 1 : 0; break;
            case TfLiteType.Int8: Dequantize(t, n, r, i => ((sbyte*)data)[i]); break;
            case TfLiteType.UInt8: Dequantize(t, n, r, i => data[i]); break;
            default: throw new GpuDelegateException($"Unsupported constant tensor type {t.Type}.");
        }
    }
}

/// <summary>Port of <c>TFLiteOperationParser</c>: IsSupported throws <see cref="GpuDelegateException"/> when not.</summary>
public interface IOperationParser
{
    void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration registration);
    void Parse(TfLiteNode node, TfLiteRegistration registration, GraphFloat32 graph, ObjectReader reader);
}

public static class ModelBuilder
{
    internal static void CheckMaxSupportedOpVersion(TfLiteRegistration r, int max)
    {
        if (r.Version > max) throw new GpuDelegateException($"Max version supported: {max}. Requested version {r.Version}.");
    }

    /// <summary>
    /// The constant tensor behind <paramref name="tensorIndex"/>: itself when read-only, the input of the DEQUANTIZE
    /// producing it when that input is a readable constant (fp16 / int8 weights), else null.
    /// </summary>
    internal static int? ConstantSource(TfLiteContext c, int tensorIndex)
    {
        if (tensorIndex < 0) return null;
        var t = c.GetTensor(tensorIndex);
        if (t.AllocationType == TfLiteAllocationType.MmapRo) return tensorIndex;
        foreach (int n in c.GetExecutionPlan())
        {
            var (node, reg) = c.GetNodeAndRegistration(n);
            if (node.Outputs.Length == 1 && node.Outputs[0] == tensorIndex)
            {
                if (reg.BuiltinCode != BuiltinOperator.Dequantize || node.Inputs.Length != 1) return null;
                var src = c.GetTensor(node.Inputs[0]);
                return src.AllocationType == TfLiteAllocationType.MmapRo && ObjectReader.IsReadableConstant(src) ? node.Inputs[0] : null;
            }
        }
        return null;
    }

    internal static void CheckTensorIsAvailable(TfLiteContext c, TfLiteNode n, int idx)
    {
        if (idx >= n.Inputs.Length || n.Inputs[idx] < 0) throw new GpuDelegateException($"Requested index goes beyond array size: {idx}.");
    }

    /// <summary>Port of <c>MaybeFuseActivation</c>: a fused activation becomes a following node (in place on the output).</summary>
    internal static void MaybeFuseActivation(TfLiteFusedActivation act, GraphFloat32 graph, Node node)
    {
        if (act == TfLiteFusedActivation.None) return;
        Node? a = act switch
        {
            TfLiteFusedActivation.Relu => graph.NewNode(OperationType.Relu, new ReLUAttributes { Clip = 0 }),
            TfLiteFusedActivation.Relu6 => graph.NewNode(OperationType.Relu, new ReLUAttributes { Clip = 6 }),
            TfLiteFusedActivation.ReluN1To1 => graph.NewNode(OperationType.Relu, new ReLUAttributes { Clip = 1, ActivationMin = -1 }),
            TfLiteFusedActivation.Tanh => graph.NewNode(OperationType.Tanh),
            TfLiteFusedActivation.Sigmoid => graph.NewNode(OperationType.Sigmoid),
            _ => throw new GpuDelegateException($"Unsupported fused activation {act}."),
        };
        // Insert between node and its output: node -> tmp -> activation -> original output value.
        var output = node.Outputs[0];
        var tmp = graph.NewValue(output.Shape);
        node.Outputs[0] = tmp;
        tmp.Producer = node;
        output.Producer = null;
        GraphFloat32.AddConsumer(a, tmp);
        GraphFloat32.SetProducer(a, output);
    }

    private static readonly Dictionary<BuiltinOperator, Func<IOperationParser>> Parsers = new()
    {
        [BuiltinOperator.Abs] = () => new ElementwiseOperationParser(OperationType.Abs),
        [BuiltinOperator.Add] = () => new ElementwiseOperationParser(OperationType.Add),
        [BuiltinOperator.Lstm] = () => new LstmOperationParser(),
        [BuiltinOperator.Ceil] = () => new ElementwiseOperationParser(OperationType.Ceil),
        [BuiltinOperator.Cast] = () => new ElementwiseOperationParser(OperationType.Cast),
        [BuiltinOperator.Equal] = () => new ElementwiseOperationParser(OperationType.Equal),
        [BuiltinOperator.NotEqual] = () => new ElementwiseOperationParser(OperationType.NotEqual),
        [BuiltinOperator.Greater] = () => new ElementwiseOperationParser(OperationType.Greater),
        [BuiltinOperator.GreaterEqual] = () => new ElementwiseOperationParser(OperationType.GreaterEqual),
        [BuiltinOperator.Less] = () => new ElementwiseOperationParser(OperationType.Less),
        [BuiltinOperator.LessEqual] = () => new ElementwiseOperationParser(OperationType.LessEqual),
        [BuiltinOperator.LogicalAnd] = () => new ElementwiseOperationParser(OperationType.LogicalAnd),
        [BuiltinOperator.Select] = () => new SelectOperationParser(false),
        [BuiltinOperator.SelectV2] = () => new SelectOperationParser(true),
        [BuiltinOperator.OneHot] = () => new OneHotOperationParser(),
        [BuiltinOperator.Cos] = () => new ElementwiseOperationParser(OperationType.Cos),
        [BuiltinOperator.FloorDiv] = () => new ElementwiseOperationParser(OperationType.FloorDiv),
        [BuiltinOperator.FloorMod] = () => new ElementwiseOperationParser(OperationType.FloorMod),
        [BuiltinOperator.Div] = () => new ElementwiseOperationParser(OperationType.Div),
        [BuiltinOperator.Elu] = () => new ElementwiseOperationParser(OperationType.Elu),
        [BuiltinOperator.Exp] = () => new ElementwiseOperationParser(OperationType.Exp),
        [BuiltinOperator.Floor] = () => new ElementwiseOperationParser(OperationType.Floor),
        [BuiltinOperator.Gelu] = () => new ElementwiseOperationParser(OperationType.Gelu),
        [BuiltinOperator.Log] = () => new ElementwiseOperationParser(OperationType.Log),
        [BuiltinOperator.Logistic] = () => new ElementwiseOperationParser(OperationType.Sigmoid),
        [BuiltinOperator.Maximum] = () => new ElementwiseOperationParser(OperationType.Maximum),
        [BuiltinOperator.Minimum] = () => new ElementwiseOperationParser(OperationType.Minimum),
        [BuiltinOperator.Mul] = () => new ElementwiseOperationParser(OperationType.Mul),
        [BuiltinOperator.Neg] = () => new ElementwiseOperationParser(OperationType.Neg),
        [BuiltinOperator.Pow] = () => new ElementwiseOperationParser(OperationType.Pow),
        [BuiltinOperator.Rsqrt] = () => new ElementwiseOperationParser(OperationType.Rsqrt),
        [BuiltinOperator.Sign] = () => new ElementwiseOperationParser(OperationType.Sign),
        [BuiltinOperator.Sin] = () => new ElementwiseOperationParser(OperationType.Sin),
        [BuiltinOperator.Sqrt] = () => new ElementwiseOperationParser(OperationType.Sqrt),
        [BuiltinOperator.Square] = () => new ElementwiseOperationParser(OperationType.Square),
        [BuiltinOperator.SquaredDifference] = () => new ElementwiseOperationParser(OperationType.SquaredDiff),
        [BuiltinOperator.Sub] = () => new ElementwiseOperationParser(OperationType.Sub),
        [BuiltinOperator.Tanh] = () => new ElementwiseOperationParser(OperationType.Tanh),
        [BuiltinOperator.HardSwish] = () => new HardSwishOperationParser(),
        [BuiltinOperator.Relu] = () => new ReLUOperationParser(0, 0),
        [BuiltinOperator.ReluN1To1] = () => new ReLUOperationParser(-1, 1),
        [BuiltinOperator.Relu6] = () => new ReLUOperationParser(0, 6),
        [BuiltinOperator.Relu0To1] = () => new ReLUOperationParser(0, 1),
        [BuiltinOperator.LeakyRelu] = () => new ReLUOperationParser(0, 0),
        [BuiltinOperator.Conv2D] = () => new Conv2DOperationParser(),
        [BuiltinOperator.DepthwiseConv2D] = () => new DepthwiseConvolutionOperationParser(),
        [BuiltinOperator.FullyConnected] = () => new FullyConnectedOperationParser(),
        [BuiltinOperator.AveragePool2D] = () => new Pooling2DOperationParser(false),
        [BuiltinOperator.MaxPool2D] = () => new Pooling2DOperationParser(true),
        [BuiltinOperator.Softmax] = () => new SoftmaxOperationParser(),
        [BuiltinOperator.Concatenation] = () => new ConcatenationOperationParser(),
        [BuiltinOperator.Reshape] = () => new ReshapeOperationParser(),
        [BuiltinOperator.Transpose] = () => new TransposeOperationParser(),
        [BuiltinOperator.Pad] = () => new PadOperationParser(),
        [BuiltinOperator.Padv2] = () => new PadOperationParser(),
        [BuiltinOperator.Mean] = () => new ReduceOperationParser(OperationType.Mean),
        [BuiltinOperator.Sum] = () => new ReduceOperationParser(OperationType.ReduceSum),
        [BuiltinOperator.ReduceProd] = () => new ReduceOperationParser(OperationType.ReduceProduct),
        [BuiltinOperator.ReduceMax] = () => new ReduceOperationParser(OperationType.ReduceMaximum),
        [BuiltinOperator.ReduceMin] = () => new ReduceOperationParser(OperationType.ReduceMinimum),
        [BuiltinOperator.ResizeBilinear] = () => new Resize2DOperationParser(true),
        [BuiltinOperator.ResizeNearestNeighbor] = () => new Resize2DOperationParser(false),
        [BuiltinOperator.BatchMatmul] = () => new BatchedMatMulOperationParser(),
        [BuiltinOperator.Slice] = () => new SliceOperationParser(),
        [BuiltinOperator.StridedSlice] = () => new StridedSliceOperationParser(),
        [BuiltinOperator.Split] = () => new SplitOperationParser(),
        [BuiltinOperator.SplitV] = () => new SplitVOperationParser(),
        [BuiltinOperator.Unpack] = () => new UnpackOperationParser(),
        [BuiltinOperator.Pack] = () => new PackOperationParser(),
        [BuiltinOperator.Tile] = () => new TileOperationParser(),
        [BuiltinOperator.MirrorPad] = () => new MirrorPadOperationParser(),
        [BuiltinOperator.SpaceToDepth] = () => new SpaceDepthOperationParser(OperationType.SpaceToDepth),
        [BuiltinOperator.DepthToSpace] = () => new SpaceDepthOperationParser(OperationType.DepthToSpace),
        [BuiltinOperator.Cumsum] = () => new CumsumOperationParser(),
        [BuiltinOperator.Gather] = () => new GatherOperationParser(),
        [BuiltinOperator.AddN] = () => new AddNOperationParser(),
        [BuiltinOperator.Prelu] = () => new PReLUOperationParser(),
        [BuiltinOperator.TransposeConv] = () => new TransposeConvOperationParser(),
        [BuiltinOperator.Dequantize] = () => new DequantizeOperationParser(),
    };

    /// <summary>Registers an additional parser (the port's tasks for further ops plug in here).</summary>
    public static void Register(BuiltinOperator op, Func<IOperationParser> factory) => Parsers[op] = factory;

    internal static IOperationParser? NewParser(TfLiteRegistration reg, bool allowQuantOps = false) =>
        reg.BuiltinCode == BuiltinOperator.Custom ? CustomParsers.New(reg.CustomName) : NewParser(reg.BuiltinCode, allowQuantOps);

    internal static IOperationParser? NewParser(BuiltinOperator op, bool allowQuantOps = false) => op switch
    {
        // NewOperationParser: QUANTIZE (and DEQUANTIZE of runtime tensors) only in the quantized mode.
        BuiltinOperator.Quantize => allowQuantOps ? new QuantizeOperationParser() : null,
        BuiltinOperator.Dequantize => new DequantizeOperationParser(allowQuantOps),
        _ => Parsers.TryGetValue(op, out var f) ? f() : null,
    };

    /// <summary>
    /// Port of <c>IsSupported</c> checks in GetOpsToReplace: a parser exists, accepts the node, and every runtime
    /// tensor it touches is float32 (constants may be float32 / float16 / quantized weights).
    /// </summary>
    public static bool IsNodeSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg, out string? reason) =>
        IsNodeSupported(context, node, reg, allowQuantOps: false, out reason);

    public static bool IsNodeSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg, bool allowQuantOps, out string? reason)
    {
        reason = null;
        var parser = NewParser(reg, allowQuantOps);
        if (parser == null)
        {
            reason = $"Operation is not supported: {reg.OpName}";
            return false;
        }
        foreach (int i in node.Inputs)
        {
            if (i < 0) continue;
            var t = context.GetTensor(i);
            if (t.AllocationType == TfLiteAllocationType.MmapRo && !ObjectReader.IsReadableConstant(t) && t.Type != TfLiteType.Int64)
            {
                reason = $"Unsupported constant tensor type {t.Type}.";
                return false;
            }
        }
        // GetOpsToReplace: allowed types of the non-constant (arena) tensors per op; rank >= 5 is never allowed.
        List<TfLiteType> inTypes = [TfLiteType.Float32, TfLiteType.Float16], outTypes = [TfLiteType.Float32, TfLiteType.Float16];
        var code = reg.BuiltinCode;
        if (allowQuantOps)
        {
            // Since only non-constant tensors are checked, the type cannot be int32.
            inTypes.AddRange([TfLiteType.Int8, TfLiteType.UInt8]);
            outTypes.AddRange([TfLiteType.Int8, TfLiteType.UInt8]);
        }
        if (IsLogicalCode(code)) outTypes.Add(TfLiteType.Bool);
        if (code == BuiltinOperator.Cast)
        {
            inTypes.AddRange([TfLiteType.Bool, TfLiteType.Int32]);
            outTypes.AddRange([TfLiteType.Int32, TfLiteType.Bool]);
        }
        if (code == BuiltinOperator.OneHot) inTypes.Add(TfLiteType.Int32);
        if (code is BuiltinOperator.Select or BuiltinOperator.SelectV2) inTypes.Add(TfLiteType.Bool);
        if (code == BuiltinOperator.LogicalAnd)
        {
            inTypes.Add(TfLiteType.Bool);
            outTypes.Add(TfLiteType.Bool);
        }
        if (code == BuiltinOperator.Gather) inTypes.Add(TfLiteType.Int32);
        if (!IsAllAllowedTensors(context, node.Inputs, inTypes) || !IsAllAllowedTensors(context, node.Outputs, outTypes))
        {
            reason = "OP is supported, but tensor type/shape isn't compatible.";
            return false;
        }
        try
        {
            parser.IsSupported(context, node, reg);
            return true;
        }
        catch (GpuDelegateException e)
        {
            reason = e.Message;
            return false;
        }
    }

    /// <summary>
    /// Port of transformations/add_quant_adjustments.cc: after every node (other than QUANTIZE_AND_DEQUANTIZE) whose
    /// output carries quantization parameters and has consumers, a QUANTIZE_AND_DEQUANTIZE node rounds the value to
    /// the quantized grid; the consumers read the adjusted value.
    /// </summary>
    internal static void AddQuantAdjustments(GraphFloat32 graph)
    {
        foreach (var node in graph.Nodes.ToArray())
        {
            if (node.Type == OperationType.QuantizeAndDequantize) continue;
            foreach (var output in node.Outputs.ToArray())
            {
                if (output.QuantParams is not { } q || output.Consumers.Count == 0) continue;
                var qd = graph.NewNodeAfter(node, OperationType.QuantizeAndDequantize,
                    new QuantizeAndDequantizeAttributes { Min = q.Min, Max = q.Max, Scale = q.Scale });
                var adjusted = graph.NewValue(output.Shape);
                foreach (var consumer in output.Consumers)
                {
                    for (int i = 0; i < consumer.Inputs.Count; i++)
                        if (consumer.Inputs[i] == output) consumer.Inputs[i] = adjusted;
                    adjusted.Consumers.Add(consumer);
                }
                output.Consumers.Clear();
                GraphFloat32.AddConsumer(qd, output);
                GraphFloat32.SetProducer(qd, adjusted);
                // Idempotent, like upstream.
                output.QuantParams = null;
            }
        }
    }

    /// <summary>Port of <c>IsLogicalCode</c>.</summary>
    internal static bool IsLogicalCode(BuiltinOperator code) => code is BuiltinOperator.Greater or BuiltinOperator.GreaterEqual
        or BuiltinOperator.Less or BuiltinOperator.LessEqual or BuiltinOperator.Equal or BuiltinOperator.NotEqual;

    /// <summary>Port of <c>IsAllAllowedTensors</c>.</summary>
    private static bool IsAllAllowedTensors(TfLiteContext context, int[] tensors, List<TfLiteType> allowed)
    {
        foreach (int i in tensors)
        {
            if (i < 0) continue;
            var t = context.GetTensor(i);
            if (t.Dims.Length >= 5) return false;
            // Port note: upstream checks kTfLiteArenaRw tensors only; the port checks every non-constant tensor, so
            // string tensors (dynamically allocated) can never reach a GPU kernel.
            if (t.AllocationType is not (TfLiteAllocationType.MmapRo or TfLiteAllocationType.PersistentRo) && !allowed.Contains(t.Type)) return false;
        }
        return true;
    }

    /// <summary>
    /// Port of <c>CopyVariableTensorOutputs</c>: every variable input of the node gets a COPY of the parser's new value
    /// into an update value bound to the variable tensor (ObjectReader::AddUpdate).
    /// </summary>
    private static void CopyVariableTensorOutputs(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg, GraphFloat32 graph,
        Dictionary<int, Value> tensorToValue, IOperationParser parser)
    {
        var newValues = parser is IVariableInputParser vp ? vp.NewVariableInputValues : new Dictionary<int, Value>();
        int used = 0;
        for (int i = 0; i < node.Inputs.Length; i++)
        {
            int ti = node.Inputs[i];
            if (ti < 0 || !tensorToValue.TryGetValue(ti, out var value) || !context.GetTensor(ti).IsVariable) continue;
            if (!newValues.TryGetValue(i, out var newValue))
                throw new GpuDelegateException($"{reg.OpName} did not provide a new value for the variable input tensor with index {ti}");
            var copy = graph.NewNode(OperationType.Copy);
            GraphFloat32.AddConsumer(copy, newValue);
            var update = graph.NewValue(value.Shape, ti);
            GraphFloat32.SetProducer(copy, update);
            graph.VariableUpdates.Add(update);
            used++;
        }
        if (used != newValues.Count) throw new GpuDelegateException("More input variable tensors asked to be copied than present on the node");
    }

    /// <summary>Port of <c>BuildModel</c>: the GraphFloat32 of one delegated partition.</summary>
    public static GraphFloat32 BuildModel(TfLiteContext context, TfLiteDelegateParams p, out Dictionary<int, Value> tensorToValue) =>
        BuildModel(context, p, allowQuantOps: false, out tensorToValue);

    public static GraphFloat32 BuildModel(TfLiteContext context, TfLiteDelegateParams p, bool allowQuantOps, out Dictionary<int, Value> tensorToValue)
    {
        var graph = new GraphFloat32();
        tensorToValue = [];
        foreach (int nodeIndex in p.NodesToReplace)
        {
            var (node, reg) = context.GetNodeAndRegistration(nodeIndex);
            var parser = NewParser(reg, allowQuantOps) ?? throw new GpuDelegateException($"No parser for {reg.OpName}");
            parser.Parse(node, reg, graph, new ObjectReader(context, graph, tensorToValue, node, allowQuantOps));
            CopyVariableTensorOutputs(context, node, reg, graph, tensorToValue, parser);
        }
        // BuildFinalModel with a quant_conversion_map applies AddQuantAdjustments (model_transformations.cc), then
        // the general transformations the port implements.
        if (allowQuantOps) AddQuantAdjustments(graph);
        var outputs = new HashSet<int>(p.OutputTensors);
        GraphTransformations.RemoveNoops(graph, outputs);
        GraphTransformations.RemoveIdentityReshape(graph, outputs);
        GraphTransformations.RemoveIdentityStridedSlice(graph, outputs);
        GraphTransformations.MakePaddingFromConcat(graph);
        GraphTransformations.MergePaddingWithConvolution(graph, outputs);
        GraphTransformations.MergeConvolutionWithMulAdd(graph, outputs);
        foreach (int o in p.OutputTensors)
            if (!tensorToValue.ContainsKey(o)) throw new GpuDelegateException($"Partition output tensor {o} is not produced.");
        return graph;
    }
}

/// <summary>Port of <c>ElementwiseOperationParser</c>.</summary>
internal sealed class ElementwiseOperationParser(OperationType type) : IOperationParser
{
    private bool IsOneArgument => type is OperationType.Abs or OperationType.Cast or OperationType.Ceil or OperationType.Copy or OperationType.Cos or OperationType.Elu
        or OperationType.Exp or OperationType.Floor or OperationType.Gelu or OperationType.Log or OperationType.Neg
        or OperationType.Rsqrt or OperationType.Sigmoid or OperationType.Sign or OperationType.Sin or OperationType.Sqrt
        or OperationType.Square or OperationType.Tanh;

    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, type switch
        {
            OperationType.Mul => 3,
            OperationType.Equal or OperationType.NotEqual or OperationType.Greater or OperationType.GreaterEqual
                or OperationType.Less or OperationType.LessEqual or OperationType.LogicalAnd or OperationType.Cast => 4,
            _ => 2,
        });
        if (!IsOneArgument)
        {
            if (node.Inputs.Length != 2) throw new GpuDelegateException("Applies only two input tensors");
            var a = context.GetTensor(node.Inputs[0]);
            var b = context.GetTensor(node.Inputs[1]);
            if (a.AllocationType == TfLiteAllocationType.MmapRo && b.AllocationType == TfLiteAllocationType.MmapRo)
                throw new GpuDelegateException("Both inputs are constant.");
            var ot = context.GetTensor(node.Outputs[0]);
            var oshape = BHWC.FromTensor(ot);
            foreach (var t in new[] { a, b })
            {
                if (t.Dims.Length > 4) throw new GpuDelegateException("Rank > 4 is not supported.");
                var s = BHWC.Aligned(t.Dims, ot.Dims.Length);
                if (t.NumElements == 1) continue;
                if (!Bcast(s.B, oshape.B) || !Bcast(s.H, oshape.H) || !Bcast(s.W, oshape.W) || !Bcast(s.C, oshape.C))
                    throw new GpuDelegateException($"Unsupported broadcast {s} -> {oshape}.");
            }
        }
        if (Activation(node) == TfLiteFusedActivation.SignBit) throw new GpuDelegateException("Unsupported fused activation.");
    }

    private static bool Bcast(int d, int o) => d == o || d == 1;

    private static TfLiteFusedActivation Activation(TfLiteNode node) => node.BuiltinData switch
    {
        TfLiteAddParams p => p.Activation,
        TfLiteSubParams p => p.Activation,
        TfLiteMulParams p => p.Activation,
        TfLiteDivParams p => p.Activation,
        _ => TfLiteFusedActivation.None,
    };

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var node = graph.NewNode(type);
        if (IsOneArgument)
        {
            if (type == OperationType.Gelu && tfNode.BuiltinData is TfLiteGeluParams { Approximate: true })
                node.Attributes = "approximate";
            if (type == OperationType.Cast) node.Attributes = reader.GetOutputTensor(0).Type;
            reader.AddInput(node, 0);
        }
        else if (reader.HasInputsConstsOutputs(2, 0, 1))
        {
            if (tfNode.Inputs[0] == tfNode.Inputs[1])
            {
                // Same input twice: MUL(A, A) -> SQUARE(A), ADD(A, A) -> MUL(A, 2) like upstream.
                if (type == OperationType.Mul) node.Type = OperationType.Square;
                else if (type == OperationType.Add) { node.Type = OperationType.Mul; node.Attributes = new ElementwiseAttributes { Scalar = 2f }; }
                else throw new GpuDelegateException("No support of few identical inputs in the same operation.");
                reader.AddInput(node, 0);
            }
            else
            {
                int rank = reader.GetOutputTensor(0).Dims.Length;
                reader.AddInputAligned(node, 0, rank);
                reader.AddInputAligned(node, 1, rank);
            }
        }
        else
        {
            // One runtime input and one constant: scalar / per-channel constants become attributes, others a constant value.
            int constIdx = reader.IsConstant(0) ? 0 : 1;
            int runtimeIdx = 1 - constIdx;
            var ct = reader.GetInputTensor(constIdx);
            var outShape = BHWC.FromTensor(reader.GetOutputTensor(0));
            var data = ObjectReader.ReadFloats(ct);
            var attr = new ElementwiseAttributes { RuntimeTensorIsSecond = constIdx == 0 };
            if (ct.NumElements == 1) attr.Scalar = data[0];
            else if (ct.NumElements == outShape.C && ct.Dims[^1] == outShape.C) attr.Linear = data;
            else attr = null;
            if (attr != null)
            {
                node.Attributes = attr;
                reader.AddInput(node, runtimeIdx);
            }
            else
            {
                int rank = reader.GetOutputTensor(0).Dims.Length;
                reader.AddInputAligned(node, 0, rank);
                reader.AddInputAligned(node, 1, rank);
            }
        }
        reader.AddOutputs(node);
        ModelBuilder.MaybeFuseActivation(Activation(tfNode), graph, node);
    }
}

/// <summary>Port of <c>ReLUOperationParser</c> (also LEAKY_RELU through its alpha).</summary>
internal sealed class ReLUOperationParser(int activationMin, int activationMax) : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg) =>
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 2);

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var node = graph.NewNode(OperationType.Relu, new ReLUAttributes
        {
            Alpha = tfNode.BuiltinData is TfLiteLeakyReluParams l ? l.Alpha : 0,
            ActivationMin = activationMin,
            Clip = activationMax,
        });
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
    }
}

/// <summary>Port of <c>HardSwishOperationParser</c>.</summary>
internal sealed class HardSwishOperationParser : IOperationParser
{
    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg) =>
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 1);

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var node = graph.NewNode(OperationType.HardSwish);
        reader.AddInput(node, 0);
        reader.AddOutputs(node);
    }
}

/// <summary>
/// Ports of the numerically neutral transformations of transformations/model_transformations.cc
/// (ApplyGeneralTransformations): remove_degenerate_upsampling, remove_single_input_add / _concat,
/// remove_identity_reshape, remove_identity_strided_slice, make_padding_from_concat and merge_padding_with_convolution /
/// merge_padding_with_depthwise_convolution. Port note: merge_padding_with_pooling is not applied: the port's
/// pooling tasks skip out-of-image taps (TfLite's padded pooling), which differs from pooling explicit zeros.
/// </summary>
internal static class GraphTransformations
{
    /// <summary>
    /// remove_degenerate_upsampling, remove_single_input_add, remove_single_input_concat (remove_noop.cc): a RESIZE whose
    /// output shape equals its input shape, an ADD with one input and no constant operand, and a CONCAT with one input.
    /// Port note: upstream's RemoveFollowingNode also handles nodes whose output is a partition output; the port skips
    /// those (the value is bound to the TfLite output tensor).
    /// </summary>
    public static void RemoveNoops(GraphFloat32 graph, HashSet<int> partitionOutputs)
    {
        foreach (var node in graph.Nodes.ToArray())
        {
            if (node.Inputs.Count != 1 || node.Outputs.Count != 1) continue;
            Value input = node.Inputs[0], output = node.Outputs[0];
            bool noop = node.Type switch
            {
                OperationType.Resize => input.Shape.Equals(output.Shape),
                OperationType.Add => node.Attributes is null or ElementwiseAttributes { Scalar: null, Linear: null },
                OperationType.Concat => true,
                _ => false,
            };
            if (!noop || input.ConstData != null || partitionOutputs.Contains(output.TensorIndex)) continue;
            Bypass(graph, node, input, output);
        }
    }

    /// <summary>remove_identity_strided_slice: a SLICE from 0 with stride 1 whose output shape equals its input shape.</summary>
    public static void RemoveIdentityStridedSlice(GraphFloat32 graph, HashSet<int> partitionOutputs)
    {
        foreach (var node in graph.Nodes.ToArray())
        {
            if (node.Type != OperationType.Slice || node.Attributes is not SliceAttributes sa || node.Inputs.Count != 1) continue;
            Value input = node.Inputs[0], output = node.Outputs[0];
            if (!input.Shape.Equals(output.Shape) || sa.Starts.Any(x => x != 0) || sa.Strides.Any(x => x != 1)) continue;
            if (input.ConstData != null || partitionOutputs.Contains(output.TensorIndex)) continue;
            Bypass(graph, node, input, output);
        }
    }

    /// <summary>
    /// make_padding_from_concat (make_padding.cc): a two-input CONCAT along H, W or C where one input is a constant of
    /// zeros becomes a zero PAD of the other input (leading padding when the zeros come first; trailing padding is
    /// implicit in the output shape).
    /// </summary>
    public static void MakePaddingFromConcat(GraphFloat32 graph)
    {
        foreach (var node in graph.Nodes.ToArray())
        {
            if (node.Type != OperationType.Concat || node.Inputs.Count != 2 || node.Attributes is not ConcatAttributes ca) continue;
            for (int i = 0; i < 2; i++)
            {
                var zeros = node.Inputs[i];
                if (zeros.ConstData is not { } d || d.Any(x => x != 0)) continue;
                if (node.Inputs[1 - i].ConstData != null || ca.Axis == 0) break; // upstream: DECLINED for the batch axis
                var pad = new PadAttributes { Mode = PadMode.Zeros };
                if (i == 0) pad.Before[ca.Axis] = Bhwc.Dim(zeros.Shape, ca.Axis);
                zeros.Consumers.Remove(node);
                node.Inputs.RemoveAt(i);
                node.Type = OperationType.Pad;
                node.Attributes = pad;
                break;
            }
        }
    }

    /// <summary>A RESHAPE whose output shape equals its input shape is removed; its consumers read the input.</summary>
    public static void RemoveIdentityReshape(GraphFloat32 graph, HashSet<int> partitionOutputs)
    {
        foreach (var node in graph.Nodes.ToArray())
        {
            if (node.Type != OperationType.Reshape || node.Inputs.Count != 1 || node.Outputs.Count != 1) continue;
            Value input = node.Inputs[0], output = node.Outputs[0];
            if (!input.Shape.Equals(output.Shape) || partitionOutputs.Contains(output.TensorIndex)) continue;
            Bypass(graph, node, input, output);
        }
    }

    /// <summary>
    /// PAD (zeros, H / W only) feeding only a CONVOLUTION_2D or DEPTHWISE_CONVOLUTION: the leading padding moves into
    /// the convolution's padding (the trailing padding is implicit in the convolution's output size, and taps past
    /// the input read zeros in the port's tasks), and the convolution reads the PAD's input.
    /// </summary>
    public static void MergePaddingWithConvolution(GraphFloat32 graph, HashSet<int> partitionOutputs)
    {
        foreach (var node in graph.Nodes.ToArray())
        {
            if (node.Type != OperationType.Pad || node.Attributes is not PadAttributes pa || node.Inputs.Count != 1) continue;
            if (pa.Mode != PadMode.Zeros || pa.Value != 0 || pa.Before[0] != 0 || pa.Before[3] != 0) continue;
            Value input = node.Inputs[0], output = node.Outputs[0];
            if (input.Shape.B != output.Shape.B || input.Shape.C != output.Shape.C) continue;
            if (output.Consumers.Count != 1 || partitionOutputs.Contains(output.TensorIndex)) continue;
            var consumer = output.Consumers[0];
            switch (consumer.Attributes)
            {
                case Convolution2DAttributes c when consumer.Type == OperationType.Convolution2D && consumer.Inputs[0] == output:
                    c.PadTop += pa.Before[1];
                    c.PadLeft += pa.Before[2];
                    break;
                case DepthwiseConvolution2DAttributes d when consumer.Type == OperationType.DepthwiseConvolution && consumer.Inputs[0] == output:
                    d.PadTop += pa.Before[1];
                    d.PadLeft += pa.Before[2];
                    break;
                default:
                    continue;
            }
            Bypass(graph, node, input, output);
        }
    }

    /// <summary>
    /// fuse_mul_to_conv.cc / fuse_add_to_conv.cc, in upstream's order: merge_convolution_with_mul,
    /// merge_convolution_with_add, merge_add_with_convolution, merge_mul_with_convolution. A MUL / ADD by a scalar or
    /// per-channel constant directly after (or, for MUL, before; for ADD before, only a CONVOLUTION_2D that reads no
    /// out-of-image element) a CONVOLUTION_2D, DEPTHWISE_CONVOLUTION or FULLY_CONNECTED folds into its weights / bias.
    /// These change float rounding slightly (like upstream). Port note: CONVOLUTION_TRANSPOSED is not fused.
    /// </summary>
    public static void MergeConvolutionWithMulAdd(GraphFloat32 graph, HashSet<int> partitionOutputs)
    {
        static bool IsConv(Node n) => n.Type is OperationType.Convolution2D or OperationType.DepthwiseConvolution or OperationType.FullyConnected
                                      && n.Inputs.Count == 1 && n.Outputs.Count == 1;
        static bool IsConstOp(Node n, OperationType t, out ElementwiseAttributes a)
        {
            a = null!;
            if (n.Type != t || n.Inputs.Count != 1 || n.Outputs.Count != 1 || n.Attributes is not ElementwiseAttributes e) return false;
            if (e.Scalar == null && e.Linear == null) return false;
            a = e;
            return true;
        }
        // value -> its single consumer, when the value is not a partition output.
        Node? Single(Value v) => v.Consumers.Count == 1 && !partitionOutputs.Contains(v.TensorIndex) ? v.Consumers[0] : null;
        foreach (var (t, after) in new[] { (OperationType.Mul, true), (OperationType.Add, true), (OperationType.Add, false), (OperationType.Mul, false) })
        {
            foreach (var conv in graph.Nodes.ToArray())
            {
                if (!graph.Nodes.Contains(conv) || !IsConv(conv)) continue;
                if (after)
                {
                    var mid = conv.Outputs[0];
                    if (Single(mid) is not { } op || !IsConstOp(op, t, out var ea)) continue;
                    if (t == OperationType.Mul) FuseMulAfter(conv, ea); else FuseAddAfter(conv, ea);
                    // RemoveFollowingNode: the convolution produces the op's output.
                    var outV = op.Outputs[0];
                    graph.RemoveNode(op);
                    conv.Outputs[0] = outV;
                    outV.Producer = conv;
                    mid.Producer = null;
                }
                else
                {
                    var mid = conv.Inputs[0];
                    if (mid.Producer is not { } op || Single(mid) != conv || !IsConstOp(op, t, out var ea)) continue;
                    if (op.Inputs[0].ConstData != null) continue;
                    if (t == OperationType.Add && !(conv.Attributes is Convolution2DAttributes ca && ca.Groups == 1 && ReadsInsideOnly(ca, mid.Shape, conv.Outputs[0].Shape)))
                        continue;
                    // Port note: upstream's FuseMultiplyWithConvolution2D indexes the multiplier by the per-group input
                    // channel, which is only right for ungrouped convolutions; the port skips grouped ones.
                    if (t == OperationType.Mul && conv.Attributes is Convolution2DAttributes { Groups: not 1 }) continue;
                    if (t == OperationType.Mul) FuseMulBefore(conv, ea); else FuseAddBefore((Convolution2DAttributes)conv.Attributes!, ea);
                    // RemovePrecedingNode: the convolution reads the op's input.
                    var x = op.Inputs[0];
                    graph.RemoveNode(op);
                    conv.Inputs[0] = x;
                    x.Consumers.Add(conv);
                    mid.Consumers.Clear();
                }
            }
        }
    }

    private static bool ReadsInsideOnly(Convolution2DAttributes a, BHWC input, BHWC output) =>
        a.PadTop == 0 && a.PadLeft == 0
        && (output.H - 1) * a.StrideH + a.DilationH * (a.KH - 1) + 1 <= input.H
        && (output.W - 1) * a.StrideW + a.DilationW * (a.KW - 1) + 1 <= input.W;

    private static float Param(ElementwiseAttributes e, int i) => e.Linear != null ? e.Linear[i] : e.Scalar!.Value;

    /// <summary>FuseConvolution2DWithMultiply / FuseDepthwiseConvolution2DWithMultiply / FuseFullyConnectedWithMultiply.</summary>
    private static void FuseMulAfter(Node conv, ElementwiseAttributes m)
    {
        switch (conv.Attributes)
        {
            case Convolution2DAttributes a:
            {
                int per = a.KH * a.KW * a.I;
                for (int d = 0; d < a.O; d++)
                {
                    float f = Param(m, d);
                    for (int j = 0; j < per; j++) a.Weights[d * per + j] *= f;
                    if (a.Bias != null) a.Bias[d] *= f;
                }
                break;
            }
            case DepthwiseConvolution2DAttributes a:
            {
                int oc = a.Channels * a.DepthMultiplier;
                for (int t = 0; t < a.KH * a.KW; t++)
                    for (int d = 0; d < oc; d++) a.Weights[t * oc + d] *= Param(m, d);
                if (a.Bias != null) for (int d = 0; d < oc; d++) a.Bias[d] *= Param(m, d);
                break;
            }
            case FullyConnectedAttributes a:
                for (int d = 0; d < a.N; d++)
                {
                    float f = Param(m, d);
                    for (int s = 0; s < a.K; s++) a.Weights[d * a.K + s] *= f;
                    if (a.Bias != null) a.Bias[d] *= f;
                }
                break;
        }
    }

    /// <summary>FuseMultiplyWithConvolution2D / FuseMultiplyWithDepthwiseConvolution2D / FuseMultiplyWithFullyConnected.</summary>
    private static void FuseMulBefore(Node conv, ElementwiseAttributes m)
    {
        switch (conv.Attributes)
        {
            case Convolution2DAttributes a:
                for (int i = 0; i < a.Weights.Length; i++) a.Weights[i] *= Param(m, i % a.I);
                break;
            case DepthwiseConvolution2DAttributes a:
            {
                int oc = a.Channels * a.DepthMultiplier;
                for (int i = 0; i < a.Weights.Length; i++) a.Weights[i] *= Param(m, i % oc / a.DepthMultiplier);
                break;
            }
            case FullyConnectedAttributes a:
                for (int i = 0; i < a.Weights.Length; i++) a.Weights[i] *= Param(m, i % a.K);
                break;
        }
    }

    /// <summary>FuseBiasWithAddAttributes.</summary>
    private static void FuseAddAfter(Node conv, ElementwiseAttributes add)
    {
        int channels = conv.Attributes switch
        {
            Convolution2DAttributes a => a.O,
            DepthwiseConvolution2DAttributes a => a.Channels * a.DepthMultiplier,
            FullyConnectedAttributes a => a.N,
            _ => 0,
        };
        float[] bias = conv.Attributes switch
        {
            Convolution2DAttributes a => a.Bias ??= new float[channels],
            DepthwiseConvolution2DAttributes a => a.Bias ??= new float[channels],
            FullyConnectedAttributes a => a.Bias ??= new float[channels],
            _ => [],
        };
        for (int d = 0; d < channels; d++) bias[d] += Param(add, d);
    }

    /// <summary>FuseAddWithConvolution2D: bias[d] += Σ add[s] · w[d, ky, kx, s] (float sum in upstream's order).</summary>
    private static void FuseAddBefore(Convolution2DAttributes a, ElementwiseAttributes add)
    {
        a.Bias ??= new float[a.O];
        for (int d = 0; d < a.O; d++)
        {
            float sum = 0f;
            for (int s = 0; s < a.I; s++)
            {
                float v = Param(add, s);
                for (int ky = 0; ky < a.KH; ky++)
                    for (int kx = 0; kx < a.KW; kx++) sum += v * a.Weights[((d * a.KH + ky) * a.KW + kx) * a.I + s];
            }
            a.Bias[d] += sum;
        }
    }

    /// <summary>Removes single-input single-output <paramref name="node"/>: consumers of <paramref name="output"/> read <paramref name="input"/>.</summary>
    private static void Bypass(GraphFloat32 graph, Node node, Value input, Value output)
    {
        foreach (var c in output.Consumers)
        {
            for (int i = 0; i < c.Inputs.Count; i++)
                if (c.Inputs[i] == output) c.Inputs[i] = input;
            input.Consumers.Add(c);
        }
        output.Consumers.Clear();
        graph.RemoveNode(node);
    }
}
