// Port of what XNNPACK's FORCE_FP16 flag (TFLITE_XNNPACK_DELEGATE_FLAG_FORCE_FP16) does to a float graph:
//   tflite/delegates/xnnpack/xnnpack_delegate.cc (Subgraph::Create with enable_fp16: every FLOAT32 tensor of a
//     delegated partition becomes an f16 XNNPACK value; external inputs / outputs stay f32 with converts to / from an
//     internal f16 value; static weights are defined FP32 with XNN_VALUE_FLAG_PACK_TO_FP16, except the filter and bias of
//     CONV_2D / DEPTHWISE_CONV_2D / TRANSPOSE_CONV, which stay FP32 values that the f16 operators convert when packing),
//   XNNPACK src/subgraph.c (xnn_subgraph_pack_static_values_to_fp16: round to nearest even),
//   src/subgraph/rewrites/cvt_to_fp32.cc (xnn_subgraph_fallback_from_fp16_to_fp32: a node whose f16 micro-kernel config
//     is missing or invalid runs in fp32 with converts from f16 before it; its outputs, and those of every node that
//     reads them, become fp32 values),
//   and the f16 operators (XnnF16Ops) the delegate's nodes then run.
// Port note: the port keeps every tensor in its float32 arena. An f16 node reads f16 copies of its inputs (rounding
// what is not already f16, which is the delegate's convert at the partition boundary) and writes its f16 result to a
// shadow buffer, from which the float32 tensor is filled only where something other than an f16 node reads it. A node
// that XNNPACK runs in fp32 (cvt_to_fp32.cc) runs the port's float32 kernel on the rounded values of its f16 inputs.
using LiteRT.Runtime.Kernels;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using LiteRT.Runtime.Kernels.Ops;
using LiteRT.Schema.Tflite;

namespace LiteRT.Runtime;

/// <summary>How a node runs under FORCE_FP16.</summary>
internal enum XnnFp16Mode : byte
{
    /// <summary>Not an XNNPACK node: the builtin float32 kernel, unchanged.</summary>
    None,
    /// <summary>XNNPACK's f16 operator (<see cref="XnnF16Ops"/>).</summary>
    F16,
    /// <summary>An f16 node whose f16 result equals the port's float32 kernel on the f16 inputs (data movement, max /
    /// min): that kernel on the rounded inputs.</summary>
    Exact,
    /// <summary>XNNPACK's fp32 fallback (cvt_to_fp32.cc): the float32 kernel on the rounded f16 inputs, float32
    /// result.</summary>
    F32,
}

/// <summary>What the f16 subgraph does with a node (cvt_to_fp32.cc GetOpActionFp16 and the operator it defines).</summary>
internal enum XnnF16Kind : byte
{
    None, Unary, Binary, Conv2D, DepthwiseConv2D, FullyConnected, BatchMatMul, AveragePool, MaxPool, Softmax, Mean, Sum,
    ReduceMax, ReduceMin, ResizeBilinear, Copy, Pad,
    /// <summary>CAST between float types (a convert XNNPACK elides or keeps: kNone / kElide).</summary>
    Cast,
    /// <summary>QUANTIZE from float32 (xnn_unary_convert fp16 -> qint8 / quint8: kNone).</summary>
    Quantize,
    /// <summary>DEQUANTIZE of a runtime int8 / uint8 tensor (qint8 / quint8 -> fp16: kNone).</summary>
    Dequantize,
    /// <summary>TRANSPOSE_CONV and MediaPipe's Convolution2DTransposeBias (xnn_define_deconvolution_2d).</summary>
    Deconvolution,
    /// <summary>The odml.rms_norm composite XNNPACK lowers (f16 multiplies around an fp32 variance).</summary>
    RmsNorm,
    /// <summary>The odml.swiglu composite XNNPACK lowers (even split, f16 activation, f16 multiplies).</summary>
    Swiglu,
    /// <summary>A dynamically quantized FULLY_CONNECTED (or a 1x1 CONV_2D XNNPACK defines as one): the f16 -> qd8 convert
    /// is inlined into the node (xnn_subgraph_optimize_packed_lhs), whose check then needs a pf16 GEMM config (SME2
    /// only): kRewrite everywhere the port runs, the fp32 operator on the rounded input (and PACK_TO_FP16 bias).</summary>
    DynamicFullyConnected,
    /// <summary>A dynamically quantized CONV_2D: XNNPACK's f16 -> qd8 convert (f16 rminmax, the scale rounded to f16 for
    /// the f16 -> qs8 kernel) and the qd8-f16-qc8w igemm (kTransparent where the f16 GEMM config is valid, else fp32).</summary>
    DynamicConv2D,
    /// <summary>READ_VARIABLE / ASSIGN_VARIABLE of a float32 variable: copies of f16 values (the variable holds f16
    /// values).</summary>
    Variable,
}

internal sealed unsafe class XnnFp16Plan : IDisposable
{
    public readonly XnnF16Tier Tier;
    public readonly XnnF16Kernels? Kernels;
    private readonly Subgraph _sg;
    private readonly List<TfLiteTensor> _tensors;

    /// <summary>Incremented by every Invoke: an f16 shadow is valid for the invocation that wrote it.</summary>
    private int _epoch = 1;

    private sealed class Shadow
    {
        public readonly NativeScratch Buf = new();
        /// <summary>Where the values are: <see cref="Buf"/> or the tensor's slot in the shared pool.</summary>
        public byte* Ptr;
        public int Epoch;
        public bool Const;
    }

    // Port note: XNNPACK plans its f16 values in one workspace with memory reuse; the shadows of runtime tensors that
    // f16 nodes read or write share one pool the same way (first-fit by size over their [first, last] f16-node
    // positions), so the f16 working set stays cache-sized instead of one buffer per tensor (single-threaded, see Slot).
    private readonly int[] _first, _last;
    private readonly long[] _slotOffset, _slotSize;
    private readonly NativeScratch _pool = new();
    private bool _planned;

    private readonly Shadow?[] _shadow;
    /// <summary>Tensors whose float32 data something other than an f16 node reads (or that are graph outputs).</summary>
    private readonly bool[] _needF32;
    /// <summary>Tensors whose values are f16 (written by an f16 / exact node, or a converted constant).</summary>
    private readonly bool[] _f16Valued;
    private readonly Dictionary<int, NativeScratch> _roundedConst = [];

    public int F16Nodes { get; private set; }
    public int ExactNodes { get; private set; }
    public int F32Nodes { get; private set; }
    public int KeptNodes { get; private set; }

    private XnnFp16Plan(Subgraph sg, XnnF16Tier tier)
    {
        _sg = sg;
        _tensors = sg.TensorsInternal;
        Tier = tier;
        Kernels = XnnF16Native.Kernels(tier);
        _shadow = new Shadow?[_tensors.Count];
        _needF32 = new bool[_tensors.Count];
        _f16Valued = new bool[_tensors.Count];
        _first = new int[_tensors.Count];
        _last = new int[_tensors.Count];
        Array.Fill(_first, -1);
        _slotOffset = new long[_tensors.Count];
        _slotSize = new long[_tensors.Count];
    }

    private static long ShadowBytes(TfLiteTensor t) => (t.NumElements * 2 + 128 + 63) & ~63L;

    /// <summary>Lays out the pool (again when a tensor grew past its slot).</summary>
    private void PlanPool()
    {
        var order = new List<int>();
        for (int t = 0; t < _first.Length; t++)
            if (_first[t] >= 0) { _slotSize[t] = ShadowBytes(_tensors[t]); order.Add(t); }
        order.Sort((a, b) => _slotSize[b] != _slotSize[a] ? _slotSize[b].CompareTo(_slotSize[a]) : a.CompareTo(b));
        var placed = new List<int>();
        long total = 0;
        foreach (int t in order)
        {
            // Lowest offset clear of every placed tensor whose lifetime overlaps.
            var busy = new List<(long Start, long End)>();
            foreach (int u in placed)
                if (_first[u] <= _last[t] && _first[t] <= _last[u]) busy.Add((_slotOffset[u], _slotOffset[u] + _slotSize[u]));
            busy.Sort((a, b) => a.Start.CompareTo(b.Start));
            long off = 0;
            foreach (var (st, en) in busy)
            {
                if (off + _slotSize[t] <= st) break;
                off = Math.Max(off, en);
            }
            _slotOffset[t] = off;
            total = Math.Max(total, off + _slotSize[t]);
            placed.Add(t);
        }
        _pool.Dispose();
        _pool.Ensure(Math.Max(total, 64));
        _planned = true;
    }

    /// <summary>The storage of tensor <paramref name="t"/>'s shadow for <paramref name="bytes"/> bytes.</summary>
    private byte* Slot(int t, Shadow s, long bytes)
    {
        // One thread only: with several, a pooled slot was last written by whichever core ran that part of an earlier
        // node, and writing it from another core costs more than the smaller footprint saves (MobileNetV2 at T=4: 6%
        // slower, T=1: 4% faster).
        if (_first[t] >= 0 && _sg.CpuBackendContext.EffectiveNumThreads <= 1)
        {
            if (!_planned || bytes > _slotSize[t]) PlanPool();
            return s.Ptr = _pool.Ptr + _slotOffset[t];
        }
        return s.Ptr = s.Buf.Ensure(bytes);
    }

    public void BeginInvoke() => _epoch++;


    // ------------------------------------------------------------------ classification

    /// <summary>The f16 kind of an XNNPACK node with float32 tensors, or None if the delegate does not take it (the
    /// checks of the delegate's Visit*Node for these operators). <paramref name="unsupported"/> is set for nodes the
    /// delegate may take that the port does not reproduce.</summary>
    internal static XnnF16Kind Classify(List<TfLiteTensor> tensors, TfLiteNode node, TfLiteRegistration reg, XnnPackFlags flags,
        out string? unsupported)
    {
        unsupported = null;
        bool anyFloat = false;
        foreach (int t in node.Inputs) if (t >= 0 && tensors[t].Type == TfLiteType.Float32) anyFloat = true;
        foreach (int t in node.Outputs) if (t >= 0 && tensors[t].Type == TfLiteType.Float32) anyFloat = true;
        if (!anyFloat) return XnnF16Kind.None;
        TfLiteTensor In(int i) => tensors[node.Inputs[i]];
        TfLiteTensor Out(int i) => tensors[node.Outputs[i]];
        bool F32(TfLiteTensor t) => t.Type == TfLiteType.Float32;
        bool Rank(TfLiteTensor t, int max = 6) => t.Dims.Length <= max;
        bool Static(TfLiteTensor t) => KernelUtil.IsConstantTensor(t) || t.QuasiStatic;
        static bool Act(TfLiteFusedActivation a) => a is TfLiteFusedActivation.None or TfLiteFusedActivation.Relu or
            TfLiteFusedActivation.Relu6 or TfLiteFusedActivation.ReluN1To1;
        bool Unary1() => node.Inputs.Length == 1 && node.Outputs.Length == 1 && node.Inputs[0] >= 0 && F32(In(0)) && F32(Out(0)) && Rank(In(0)) && Rank(Out(0));
        switch (reg.BuiltinCode)
        {
            case BuiltinOperator.Abs: case BuiltinOperator.Ceil: case BuiltinOperator.Cos: case BuiltinOperator.Elu:
            case BuiltinOperator.Exp: case BuiltinOperator.Floor: case BuiltinOperator.Gelu: case BuiltinOperator.HardSwish:
            case BuiltinOperator.LeakyRelu: case BuiltinOperator.Logistic: case BuiltinOperator.Log: case BuiltinOperator.Neg:
            case BuiltinOperator.Relu: case BuiltinOperator.Relu6: case BuiltinOperator.ReluN1To1: case BuiltinOperator.Round:
            case BuiltinOperator.Rsqrt: case BuiltinOperator.Sin: case BuiltinOperator.Sqrt: case BuiltinOperator.Square:
            case BuiltinOperator.Tanh:
                return Unary1() ? XnnF16Kind.Unary : XnnF16Kind.None;
            case BuiltinOperator.Add: case BuiltinOperator.Sub: case BuiltinOperator.Mul: case BuiltinOperator.Div:
            case BuiltinOperator.Maximum: case BuiltinOperator.Minimum: case BuiltinOperator.SquaredDifference:
            case BuiltinOperator.Prelu:
            {
                if (node.Inputs.Length != 2 || node.Outputs.Length != 1 || !F32(In(0)) || !F32(In(1)) || !F32(Out(0))) return XnnF16Kind.None;
                if (!Rank(In(0)) || !Rank(In(1)) || !Rank(Out(0))) return XnnF16Kind.None;
                var act = node.BuiltinData switch
                {
                    TfLiteAddParams p => p.Activation, TfLiteSubParams p => p.Activation, TfLiteMulParams p => p.Activation,
                    TfLiteDivParams p => p.Activation, _ => TfLiteFusedActivation.None,
                };
                if (!Act(act)) return XnnF16Kind.None;
                if (reg.BuiltinCode == BuiltinOperator.Prelu && !Static(In(1))) return XnnF16Kind.None;
                return XnnF16Kind.Binary;
            }
            case BuiltinOperator.Conv2D:
            {
                var p = (TfLiteConvParams)node.BuiltinData!;
                if (node.Inputs.Length < 3 || node.Inputs[2] < 0) return XnnF16Kind.None; // "without bias"
                var x = In(0); var w = In(1); var b = In(2);
                if (F32(x) && IsQuantizedWeight(w))
                {
                    // VisitConv2DNode's dynamically quantized path (int8 filters only); xnn_define_convolution_2d turns a
                    // 1x1 / stride 1 / ungrouped convolution into a fully connected node.
                    if (w.Dims.Length != 4 || w.Dims[3] <= 0 || x.Dims.Length != 4) return XnnF16Kind.None;
                    int groups = x.Dims[3] / w.Dims[3];
                    if (!ConvQd8.Applies(p, x, w, b, Out(0), groups)) return XnnF16Kind.None;
                    return ConvQd8.IsFullyConnected(p, w, groups) ? XnnF16Kind.DynamicFullyConnected : XnnF16Kind.DynamicConv2D;
                }
                if (!F32(x) || !F32(w) || !F32(b) || !F32(Out(0)) || x.Dims.Length != 4 || w.Dims.Length != 4) return XnnF16Kind.None;
                if (!Static(w) || !Static(b) || !Act(p.Activation) || p.StrideHeight <= 0 || p.StrideWidth <= 0 ||
                    p.DilationHeightFactor <= 0 || p.DilationWidthFactor <= 0) return XnnF16Kind.None;
                if (w.Dims[3] <= 0 || x.Dims[3] % w.Dims[3] != 0) return XnnF16Kind.None;
                return XnnF16Kind.Conv2D;
            }
            case BuiltinOperator.DepthwiseConv2D:
            {
                var p = (TfLiteDepthwiseConvParams)node.BuiltinData!;
                if (node.Inputs.Length < 3 || node.Inputs[2] < 0) return XnnF16Kind.None;
                var x = In(0); var w = In(1); var b = In(2);
                // VisitDepthwiseConv2DNode has no dynamically quantized path: the builtin kernel runs the node.
                if (F32(x) && IsQuantizedWeight(w)) return XnnF16Kind.None;
                if (!F32(x) || !F32(w) || !F32(b) || !F32(Out(0)) || x.Dims.Length != 4 || w.Dims.Length != 4) return XnnF16Kind.None;
                if (!Static(w) || !Static(b) || !Act(p.Activation) || p.StrideHeight <= 0 || p.StrideWidth <= 0 ||
                    p.DilationHeightFactor <= 0 || p.DilationWidthFactor <= 0) return XnnF16Kind.None;
                int mult = p.DepthMultiplier > 0 ? p.DepthMultiplier : w.Dims[3] / Math.Max(1, x.Dims[3]);
                if (w.Dims[3] != x.Dims[3] * mult) return XnnF16Kind.None;
                return XnnF16Kind.DepthwiseConv2D;
            }
            case BuiltinOperator.FullyConnected:
            {
                var p = (TfLiteFullyConnectedParams)node.BuiltinData!;
                if (node.Inputs.Length < 2 || node.Outputs.Length != 1) return XnnF16Kind.None;
                var x = In(0); var w = In(1);
                var b = node.Inputs.Length > 2 && node.Inputs[2] >= 0 ? In(2) : null;
                if (F32(x) && IsQuantizedWeight(w))
                {
                    // VisitFullyConnectedNode's dynamically quantized path (the default mode's FullyConnectedQb4w /
                    // FullyConnectedQd8 nodes).
                    if (!F32(Out(0)) || !Act(p.Activation) || (b != null && !F32(b))) return XnnF16Kind.None;
                    bool qb4w = FullyConnectedQb4w.Applies(i => i >= 0 && i < tensors.Count ? tensors[i] : null, p, x, w, b, Out(0), out _, out _);
                    return qb4w || FullyConnectedQd8.Applies(x, w) ? XnnF16Kind.DynamicFullyConnected : XnnF16Kind.None;
                }
                if (!F32(x) || !F32(w) || (b != null && !F32(b)) || !F32(Out(0)) || w.Dims.Length != 2 || !Act(p.Activation)) return XnnF16Kind.None;
                if (w.Sparsity != null) return XnnF16Kind.None;
                // Runtime weights or bias (DYNAMIC_FULLY_CONNECTED): XNNPACK's dynamic f16 fully connected operator,
                // which packs them every run.
                if (!FullyConnectedKernel.XnnTakesFloat(w, b, flags)) return XnnF16Kind.None;
                return XnnF16Kind.FullyConnected;
            }
            case BuiltinOperator.BatchMatmul:
            {
                if (node.Inputs.Length == 2 && F32(In(0)) && IsQuantizedWeight(In(1)))
                {
                    if (In(1).Type == TfLiteType.Int8 && Static(In(1))) unsupported = DynamicallyQuantized("BATCH_MATMUL");
                    return XnnF16Kind.None;
                }
                if (node.Inputs.Length != 2 || !F32(In(0)) || !F32(In(1)) || !F32(Out(0))) return XnnF16Kind.None;
                if (In(0).Dims.Length < 2 || In(1).Dims.Length < 2 || !Rank(In(0)) || !Rank(In(1))) return XnnF16Kind.None;
                if (Static(In(1)))
                {
                    unsupported = "BATCH_MATMUL with a constant right-hand side under FORCE_FP16 (XNNPACK's delegate fails on it: " +
                                  "xnn_define_batch_matrix_multiply rejects fp16 x fp32)";
                    return XnnF16Kind.None;
                }
                return XnnF16Kind.BatchMatMul;
            }
            case BuiltinOperator.AveragePool2D:
            case BuiltinOperator.MaxPool2D:
            {
                var p = (TfLitePoolParams)node.BuiltinData!;
                if (!Unary1() || In(0).Dims.Length != 4) return XnnF16Kind.None;
                if (p.FilterHeight <= 0 || p.FilterWidth <= 0 || p.StrideHeight <= 0 || p.StrideWidth <= 0 || !Act(p.Activation)) return XnnF16Kind.None;
                // CheckPoolingParams: a stride above the window leaves the node to the builtin kernel (in fp32).
                if (p.StrideHeight > p.FilterHeight || p.StrideWidth > p.FilterWidth) return XnnF16Kind.None;
                if (p.FilterHeight == 1 && p.FilterWidth == 1)
                {
                    // 1x1 pooling: the delegate defines a clamp.
                    if (p.StrideHeight != 1 || p.StrideWidth != 1) return XnnF16Kind.None;
                    return XnnF16Kind.Unary;
                }
                return reg.BuiltinCode == BuiltinOperator.AveragePool2D ? XnnF16Kind.AveragePool : XnnF16Kind.MaxPool;
            }
            case BuiltinOperator.Softmax:
                return ((TfLiteSoftmaxParams)node.BuiltinData!).Beta == 1.0f && Unary1() ? XnnF16Kind.Softmax : XnnF16Kind.None;
            case BuiltinOperator.Mean: case BuiltinOperator.Sum: case BuiltinOperator.ReduceMax: case BuiltinOperator.ReduceMin:
            {
                if (node.Inputs.Length != 2 || !F32(In(0)) || !F32(Out(0)) || !Rank(In(0))) return XnnF16Kind.None;
                var axes = In(1);
                if (axes.Type != TfLiteType.Int32 || !KernelUtil.IsConstantTensor(axes) || axes.Dims.Length > 1) return XnnF16Kind.None;
                long na = axes.NumElements;
                if (na <= 0 || na > 6 || (na == 1 && In(0).Dims.Length == 0)) return XnnF16Kind.None;
                return reg.BuiltinCode switch
                {
                    BuiltinOperator.Mean => XnnF16Kind.Mean,
                    BuiltinOperator.Sum => XnnF16Kind.Sum,
                    BuiltinOperator.ReduceMax => XnnF16Kind.ReduceMax,
                    _ => XnnF16Kind.ReduceMin,
                };
            }
            case BuiltinOperator.ResizeBilinear:
                if (node.Inputs.Length != 2 || !F32(In(0)) || !F32(Out(0)) || In(0).Dims.Length != 4) return XnnF16Kind.None;
                return KernelUtil.IsConstantTensor(In(1)) ? XnnF16Kind.ResizeBilinear : XnnF16Kind.None;
            case BuiltinOperator.Pad:
                if (node.Inputs.Length < 2 || !F32(In(0)) || !F32(Out(0)) || !KernelUtil.IsConstantTensor(In(1)) || !Rank(In(0))) return XnnF16Kind.None;
                return XnnF16Kind.Pad;
            case BuiltinOperator.Reshape:
            case BuiltinOperator.ExpandDims:
            case BuiltinOperator.Transpose:
            case BuiltinOperator.Slice:
            case BuiltinOperator.StridedSlice:
            case BuiltinOperator.Split:
            case BuiltinOperator.Concatenation:
            case BuiltinOperator.DepthToSpace:
            case BuiltinOperator.SpaceToDepth:
            {
                // Data movement: exact on f16 values. Static parameter inputs as the delegate requires them.
                for (int i = 0; i < node.Outputs.Length; i++) if (!F32(Out(i)) || !Rank(Out(i))) return XnnF16Kind.None;
                int first = reg.BuiltinCode == BuiltinOperator.Split ? 1 : 0;
                for (int i = 0; i < node.Inputs.Length; i++)
                {
                    if (node.Inputs[i] < 0) continue;
                    var t = In(i);
                    bool data = reg.BuiltinCode == BuiltinOperator.Concatenation ? true : i == first;
                    if (data && (!F32(t) || !Rank(t))) return XnnF16Kind.None;
                    if (!data && t.Type == TfLiteType.Int32 && !KernelUtil.IsConstantTensor(t)) return XnnF16Kind.None;
                }
                if (reg.BuiltinCode == BuiltinOperator.Concatenation && (node.Inputs.Length < 2 || node.Inputs.Length > 5)) return XnnF16Kind.None;
                if (reg.BuiltinCode == BuiltinOperator.Split && (node.Outputs.Length < 2 || node.Outputs.Length > 4)) return XnnF16Kind.None;
                if (reg.BuiltinCode == BuiltinOperator.Concatenation && node.BuiltinData is TfLiteConcatenationParams cp &&
                    cp.Activation != TfLiteFusedActivation.None) return XnnF16Kind.None;
                return XnnF16Kind.Copy;
            }
            case BuiltinOperator.Cast:
            {
                // VisitUnaryNode: dynamic float -> float casts only (constant inputs stay with TFLite).
                if (node.Inputs.Length != 1 || node.Outputs.Length != 1) return XnnF16Kind.None;
                var x = In(0); var y = Out(0);
                bool fx = x.Type is TfLiteType.Float32 or TfLiteType.Float16, fy = y.Type is TfLiteType.Float32 or TfLiteType.Float16;
                if (!fx || !fy || x.Type == y.Type || Static(x) || !Rank(x) || !Rank(y)) return XnnF16Kind.None;
                return XnnF16Kind.Cast;
            }
            case BuiltinOperator.Quantize:
            {
                if (node.Inputs.Length != 1 || node.Outputs.Length != 1 || !F32(In(0)) || !Rank(In(0))) return XnnF16Kind.None;
                var y = Out(0);
                // The convert the default mode runs as XNNPACK's (QuantizeKernel): per-tensor int8 / uint8.
                if (y.Type is not (TfLiteType.Int8 or TfLiteType.UInt8) || y.Quantization.Affine is not { Scale.Length: 1 }) return XnnF16Kind.None;
                return XnnF16Kind.Quantize;
            }
            case BuiltinOperator.Dequantize:
            {
                if (node.Inputs.Length != 1 || node.Outputs.Length != 1 || !F32(Out(0))) return XnnF16Kind.None;
                var x = In(0);
                // A DEQUANTIZE of a constant (float16, or affine int8) is unpacked statically by the delegate: its output
                // is a static FP32 value (PACK_TO_FP16 for the f16 nodes that read it), the builtin kernel's result.
                if (Static(x)) return XnnF16Kind.None;
                if (x.Type is not (TfLiteType.Int8 or TfLiteType.UInt8) || x.Quantization.Affine is not { Scale.Length: 1 } || !Rank(x))
                    return XnnF16Kind.None;
                return XnnF16Kind.Dequantize;
            }
            case BuiltinOperator.TransposeConv:
            {
                if (node.Inputs.Length < 3 || node.Outputs.Length != 1) return XnnF16Kind.None;
                var shape = In(0); var w = In(1); var x = In(2);
                if (F32(x) && IsQuantizedWeight(w))
                {
                    if (w.Type == TfLiteType.Int8 && Static(w)) unsupported = DynamicallyQuantized("TRANSPOSE_CONV");
                    return XnnF16Kind.None;
                }
                var b = node.Inputs.Length > 3 && node.Inputs[3] >= 0 ? In(3) : null;
                var p = (TfLiteTransposeConvParams)node.BuiltinData!;
                if (!F32(x) || !F32(w) || (b != null && !F32(b)) || !F32(Out(0)) || x.Dims.Length != 4 || w.Dims.Length != 4) return XnnF16Kind.None;
                if (shape.Type != TfLiteType.Int32 || !KernelUtil.IsConstantTensor(shape) || shape.NumElements != 4) return XnnF16Kind.None;
                if (!Static(w) || (b != null && !Static(b)) || !Act(p.Activation) || p.StrideHeight <= 0 || p.StrideWidth <= 0) return XnnF16Kind.None;
                if (w.Dims[3] != x.Dims[3]) return XnnF16Kind.None;
                return XnnF16Kind.Deconvolution;
            }
            case BuiltinOperator.StablehloComposite:
            {
                var lowering = IfKernel.LoweringOf(node);
                if (lowering == null) return XnnF16Kind.None; // the decomposition (not an XNNPACK node)
                return LoweringKind(lowering, out unsupported);
            }
            case BuiltinOperator.Custom:
                switch (reg.CustomName)
                {
                    case MediaPipeTransposeConvKernel.CustomName:
                    {
                        if (node.Inputs.Length != 3 || !F32(In(0)) || !F32(In(1)) || !F32(In(2)) || !Static(In(1)) || !Static(In(2)))
                            return XnnF16Kind.None;
                        return XnnF16Kind.Deconvolution;
                    }
                    case MediaPipeMaxPoolingKernel.CustomName:
                    case MediaPipeUnpoolingKernel.CustomName:
                        // xnn_define_argmax_pooling_2d / xnn_define_unpooling_2d take fp32 values only: the delegate's
                        // subgraph fails, and so does upstream's CompiledModel (checked against the wheel).
                        unsupported = $"{reg.CustomName} under FORCE_FP16 (XNNPACK's delegate fails on it: its argmax pooling / " +
                                      "unpooling nodes take fp32 values only; upstream's CompiledModel fails too)";
                        return XnnF16Kind.None;
                    case OdmlSdpaCustomKernel.CustomName:
                    {
                        var lowering = OdmlSdpaCustomKernel.LoweringOf(node);
                        if (lowering == null) return XnnF16Kind.None;
                        return LoweringKind(lowering, out unsupported);
                    }
                    default:
                        return XnnF16Kind.None;
                }
            case BuiltinOperator.ReadVariable:
                // VisitReadVariableNode: a copy of the variable's (f16) value.
                return node.Outputs.Length == 1 && F32(Out(0)) && Rank(Out(0)) ? XnnF16Kind.Variable : XnnF16Kind.None;
            case BuiltinOperator.AssignVariable:
                // VisitAssignVariableNode: a copy of the f16 value into the variable.
                return node.Inputs.Length == 2 && F32(In(1)) && Rank(In(1)) ? XnnF16Kind.Variable : XnnF16Kind.None;
            default:
                return XnnF16Kind.None;
        }
    }

    /// <summary>An int2 / int4 / int8 constant weight read by a float node: XNNPACK's dynamically quantized (qd8)
    /// operators.</summary>
    private static bool IsQuantizedWeight(TfLiteTensor w) => w.Type is TfLiteType.Int8 or TfLiteType.Int4 or TfLiteType.Int2;

    /// <summary>VisitBatchMatMulNode / VisitTransposeConvNode define a qd8 x qc8w node with the f16 output, which
    /// xnn_define_batch_matrix_multiply / xnn_define_deconvolution_2d reject (qdint8 -> fp32 only).</summary>
    private static string DynamicallyQuantized(string op) =>
        $"a dynamically quantized {op} (float input, int8 weights) under FORCE_FP16 (XNNPACK's delegate fails on it: no qd8 x " +
        "qc8w operator with an f16 output; upstream's CompiledModel fails too)";

    private static XnnF16Kind LoweringKind(OdmlComposites.Lowering lowering, out string? unsupported)
    {
        unsupported = null;
        switch (lowering)
        {
            case OdmlComposites.RmsNorm:
                return XnnF16Kind.RmsNorm;
            case OdmlComposites.Swiglu:
                return XnnF16Kind.Swiglu;
            default:
                // VisitDotAttentionNode multiplies the f16 query by the FP32 static scale: xnn_define_binary rejects the
                // mixed datatypes, so the delegate (and upstream's CompiledModel) fails (checked against the wheel).
                unsupported = "odml.scaled_dot_product_attention under FORCE_FP16 (XNNPACK's delegate fails on it: " +
                              "xnn_define_binary(multiply) of the fp16 query and the fp32 scale; upstream's CompiledModel fails too)";
                return XnnF16Kind.None;
        }
    }

    /// <summary>cvt_to_fp32.cc's OpAction for the nodes the port reproduces.</summary>
    internal enum Action : byte
    {
        /// <summary>kTransparent: f16 unless an input was rewritten to fp32, then fp32.</summary>
        Transparent,
        /// <summary>kRewrite: fp32 (outputs fp32, f16 inputs converted).</summary>
        Rewrite,
        /// <summary>kNone: kept as defined (the converts: f16 or fp32 inputs as they are).</summary>
        Keep,
        /// <summary>kNeedsXF16Inputs (FULLY_CONNECTED / BATCH_MATMUL with an fp16 filter where f16 arithmetic is not
        /// native): rewritten inputs are converted back to f16, the node stays f16.</summary>
        NeedsF16Inputs,
    }

    /// <summary>
    /// cvt_to_fp32.cc GetOpActionFp16 for the kinds the port reproduces: kTransparent when the f16 micro-kernel configs
    /// the node needs are valid on <paramref name="tier"/>, else kRewrite. XNNPACK's x86 f16 arithmetic is never
    /// "native" (xnn_is_f16_supported_natively), so elementwise and pooling configs also need a micro-kernel tile above 1,
    /// and FULLY_CONNECTED / BATCH_MATMUL (fp16 filter: static weights are packed to fp16 before the rewrite) take
    /// kNeedsXF16Inputs. The converts (CAST, QUANTIZE, DEQUANTIZE) are kNone.
    /// </summary>
    internal static Action ActionOf(XnnF16Kind kind, XnnF16Native.UnaryOp unary, XnnF16Tier tier)
    {
        bool f16c = tier >= XnnF16Tier.Avx2;
        // AArch64 with FEAT_FP16: xnn_is_f16_supported_natively, every config the port uses is valid.
        bool native = tier == XnnF16Tier.Arm64Fp16;
        return kind switch
        {
            XnnF16Kind.Copy or XnnF16Kind.Pad or XnnF16Kind.Variable => Action.Transparent,
            // f16 rmax / rmin configs exist on every x86 tier (scalar ones without F16C; reduce configs need no tile).
            XnnF16Kind.ReduceMax or XnnF16Kind.ReduceMin => Action.Transparent,
            // static_resize_bilinear_2d needs ibilinear and ibilinear_chw; x86 has no f16 ibilinear_chw.
            XnnF16Kind.ResizeBilinear => native ? Action.Transparent : Action.Rewrite,
            XnnF16Kind.FullyConnected or XnnF16Kind.BatchMatMul when native => Action.Transparent,
            XnnF16Kind.Unary => f16c || unary is XnnF16Native.UnaryOp.Abs or XnnF16Native.UnaryOp.Cos or XnnF16Native.UnaryOp.Sin
                ? Action.Transparent : Action.Rewrite,
            XnnF16Kind.Cast or XnnF16Kind.Quantize or XnnF16Kind.Dequantize => Action.Keep,
            // XNN_FLAG_INLINE_LHS_PACKING: IsValid(xnn_init_pf16_gemm_config()), KleidiAI's SME2 kernels only.
            XnnF16Kind.DynamicFullyConnected => Action.Rewrite,
            // The convert (fp16 -> qdint8: f16 -> qs8 cvt, f16 rminmax and qs8 rsum configs, valid on every tier) stays;
            // the convolution needs the f16 gemm, vmulcaddc and dwconv configs.
            XnnF16Kind.DynamicConv2D => f16c || native ? Action.Transparent : Action.Rewrite,
            XnnF16Kind.FullyConnected or XnnF16Kind.BatchMatMul => f16c ? Action.NeedsF16Inputs : Action.Rewrite,
            _ => f16c ? Action.Transparent : Action.Rewrite,
        };
    }

    // ------------------------------------------------------------------ building

    internal sealed class NodeInfo
    {
        public XnnF16Kind Kind;
        public BuiltinOperator Op;
        public XnnF16Native.UnaryOp Unary;
        public XnnFp16Mode Mode;
        /// <summary>Exact / F32 nodes: input positions whose values the node reads rounded to f16.</summary>
        public bool[] RoundInput = [];
        public NativeScratch?[] Scratch = [];
        /// <summary>Exact nodes whose float32 kernel can produce values that are not f16 (PAD's constant, the
        /// dynamically quantized CONV_2D's epilogue).</summary>
        public bool RoundOutputs;
        /// <summary><see cref="XnnF16Kind.DynamicConv2D"/>: the f16 -> qd8 convert of an f16 input (None: an fp32
        /// fallback's output, XNNPACK's f32 -> qd8).</summary>
        public Qd8HalfConvert Qd8Convert;
        public object? State;
    }

    internal static XnnF16Native.UnaryOp UnaryOf(TfLiteNode node, TfLiteRegistration reg) => reg.BuiltinCode switch
    {
        BuiltinOperator.Abs => XnnF16Native.UnaryOp.Abs,
        BuiltinOperator.Ceil => XnnF16Native.UnaryOp.Ceil,
        BuiltinOperator.Cos => XnnF16Native.UnaryOp.Cos,
        BuiltinOperator.Elu => XnnF16Native.UnaryOp.Elu,
        BuiltinOperator.Exp => XnnF16Native.UnaryOp.Exp,
        BuiltinOperator.Floor => XnnF16Native.UnaryOp.Floor,
        BuiltinOperator.Gelu => ((TfLiteGeluParams)node.BuiltinData!).Approximate ? XnnF16Native.UnaryOp.ApproxGelu : XnnF16Native.UnaryOp.Gelu,
        BuiltinOperator.HardSwish => XnnF16Native.UnaryOp.HardSwish,
        BuiltinOperator.LeakyRelu => XnnF16Native.UnaryOp.LeakyRelu,
        BuiltinOperator.Logistic => XnnF16Native.UnaryOp.Sigmoid,
        BuiltinOperator.Log => XnnF16Native.UnaryOp.Log,
        BuiltinOperator.Neg => XnnF16Native.UnaryOp.Neg,
        BuiltinOperator.Round => XnnF16Native.UnaryOp.Round,
        BuiltinOperator.Rsqrt => XnnF16Native.UnaryOp.Rsqrt,
        BuiltinOperator.Sin => XnnF16Native.UnaryOp.Sin,
        BuiltinOperator.Sqrt => XnnF16Native.UnaryOp.Sqrt,
        BuiltinOperator.Square => XnnF16Native.UnaryOp.Square,
        BuiltinOperator.Tanh => XnnF16Native.UnaryOp.Tanh,
        _ => XnnF16Native.UnaryOp.Clamp, // RELU, RELU6, RELU_N1_TO_1, 1x1 pooling
    };

    /// <summary>Null when the port reproduces FORCE_FP16 for the nodes of this model, else the reason.</summary>
    internal static string? CheckModel(List<TfLiteTensor> tensors, IReadOnlyList<int> plan, Func<int, (TfLiteNode, TfLiteRegistration)> nodeAt,
        XnnPackFlags flags)
    {
        foreach (int ni in plan)
        {
            var (node, reg) = nodeAt(ni);
            Classify(tensors, node, reg, flags, out string? why);
            if (why != null) return why;
        }
        return null;
    }

    /// <summary>Builds the plan for <paramref name="sg"/> (default mode with FORCE_FP16) and swaps the registrations of
    /// its XNNPACK nodes.</summary>
    internal static XnnFp16Plan Build(Subgraph sg)
    {
        var tier = XnnF16Native.CurrentTier;
        if (tier == XnnF16Tier.None)
            throw new TfLiteException("XNNPACK's FORCE_FP16 is not reproduced on this machine (needs x86-64 Linux, or Arm64 Linux with FEAT_FP16).");
        var plan = new XnnFp16Plan(sg, tier);
        var tensors = sg.TensorsInternal;
        var execPlan = sg.ExecutionPlan;
        var flags = sg.CpuBackendContext.XnnPackFlags;
        var infos = new Dictionary<int, NodeInfo>();
        var delegated = new List<int>();
        foreach (int ni in execPlan)
        {
            var (node, reg) = sg.GetNodeAndRegistrationForDelegate(ni);
            var kind = Classify(tensors, node, reg, flags, out string? why);
            if (why != null) throw new TfLiteException($"XNNPACK's FORCE_FP16 is not reproduced by the port for {why}.");
            if (kind == XnnF16Kind.None) continue;
            infos[ni] = new NodeInfo { Kind = kind, Op = reg.BuiltinCode, Unary = kind == XnnF16Kind.Unary ? UnaryOf(node, reg) : default };
            delegated.Add(ni);
        }
        // The delegate's partitions (each its own XNNPACK subgraph with external inputs / outputs).
        var subsets = new List<NodeSubset>();
        if (delegated.Count > 0 && sg.PartitionForFp16(delegated, subsets) != TfLiteStatus.Ok)
            throw new TfLiteException("FORCE_FP16: partitioning failed.");
        var producerMode = new Dictionary<int, (int Node, int Partition)>();
        var fp32Variables = new HashSet<int>(); // resource tensors whose variable XNNPACK rewrote to fp32
        int part = 0;
        foreach (var subset in subsets)
        {
            if (subset.Type != NodeSubset.SubsetType.TfPartition) continue;
            part++;
            // Nodes in execution order within the partition (the subgraph's node order).
            var nodes = new List<int>(subset.Nodes);
            nodes.Sort((a, b) => IndexIn(execPlan, a).CompareTo(IndexIn(execPlan, b)));
            foreach (int ni in nodes)
            {
                var info = infos[ni];
                var (node, reg) = sg.GetNodeAndRegistrationForDelegate(ni);
                bool Overwritten(int t) => t >= 0 && tensors[t].Type == TfLiteType.Float32 && producerMode.TryGetValue(t, out var pm) &&
                                           pm.Partition == part && infos[pm.Node].Mode == XnnFp16Mode.F32;
                bool overwrittenInput = false;
                foreach (int t in node.Inputs) overwrittenInput |= Overwritten(t);
                var action = ActionOf(info.Kind, info.Unary, tier);
                if (info.Kind is XnnF16Kind.RmsNorm or XnnF16Kind.Swiglu)
                {
                    // The composites are several XNNPACK nodes; the port runs them whole: an fp32 input (from an fp32
                    // fallback in the partition) would rewrite only some of them. Without F16C every node of theirs but
                    // the rms_norm's converts falls back to fp32 (the fp32 mode below; OdmlComposites.RmsNorm keeps the
                    // converts).
                    if (overwrittenInput)
                        throw new TfLiteException($"XNNPACK's FORCE_FP16 is not reproduced by the port for an {reg.OpName} composite " +
                                                  "whose input comes from an fp32 fallback node.");
                    if (tier == XnnF16Tier.NoF16C && IfKernel.LoweringOf(node) is OdmlComposites.RmsNorm rms) rms.ForceFp16NoF16C = true;
                }
                // The variable is one XNNPACK value: an ASSIGN_VARIABLE copying an fp32 fallback's output rewrites it to
                // fp32 (kTransparent), and the READ_VARIABLEs after it then copy fp32 values.
                bool fp32Variable = false;
                if (info.Kind == XnnF16Kind.Variable)
                {
                    if (info.Op == BuiltinOperator.AssignVariable && overwrittenInput) fp32Variables.Add(node.Inputs[0]);
                    fp32Variable = fp32Variables.Contains(node.Inputs[0]);
                }
                info.Mode = action switch
                {
                    // Its qdint8 input is never rewritten (an fp32 input only changes the convert before it): f16
                    // output, the qd8-f16-qc8w epilogue rounded (the port's qd8 kernel, then the output rounded).
                    Action.Transparent when info.Kind == XnnF16Kind.DynamicConv2D => XnnFp16Mode.Exact,
                    Action.Rewrite => XnnFp16Mode.F32,
                    Action.Transparent when overwrittenInput || fp32Variable => XnnFp16Mode.F32,
                    // The filter itself rewritten to fp32: the node sees an fp32 filter, kTransparent with a rewritten input.
                    Action.NeedsF16Inputs when Overwritten(node.Inputs[1]) => XnnFp16Mode.F32,
                    // A QUANTIZE of an fp32 value converts that value (XNNPACK's f32 -> qs8 / qu8, the default mode's kernel).
                    Action.Keep when info.Kind == XnnF16Kind.Quantize && overwrittenInput => XnnFp16Mode.None,
                    _ => info.Kind switch
                    {
                        XnnF16Kind.Copy or XnnF16Kind.Pad or XnnF16Kind.MaxPool or XnnF16Kind.ReduceMax or XnnF16Kind.ReduceMin or
                            XnnF16Kind.Variable => XnnFp16Mode.Exact,
                        XnnF16Kind.Unary when tier == XnnF16Tier.NoF16C && info.Unary == XnnF16Native.UnaryOp.Abs => XnnFp16Mode.Exact,
                        _ => XnnFp16Mode.F16,
                    },
                };
                // The fp16 -> qdint8 convert needs xnn_init_f16_to_qs8_cvt_config, which is NULL without F16C
                // (xnn_is_f16_compatible_config): there it is rewritten to fp32 (the rounded input, f32 -> qd8).
                if (info.Kind == XnnF16Kind.DynamicConv2D && !Overwritten(node.Inputs[0]))
                    info.Qd8Convert = tier switch
                    {
                        XnnF16Tier.Arm64Fp16 => Qd8HalfConvert.NeonFp16,
                        XnnF16Tier.Avx512Fp16 or XnnF16Tier.AmxFp16 => Qd8HalfConvert.Avx512Fp16,
                        >= XnnF16Tier.Avx512Skx => Qd8HalfConvert.Avx512Skx,
                        XnnF16Tier.Avx2 => Qd8HalfConvert.Scalar,
                        _ => Qd8HalfConvert.None,
                    };
                if (info.Mode is XnnFp16Mode.Exact or XnnFp16Mode.F32)
                {
                    info.RoundInput = new bool[node.Inputs.Length];
                    info.Scratch = new NativeScratch?[node.Inputs.Length];
                    bool conv = info.Op is BuiltinOperator.Conv2D or BuiltinOperator.DepthwiseConv2D;
                    bool tconv = info.Op == BuiltinOperator.TransposeConv;
                    for (int i = 0; i < node.Inputs.Length; i++)
                    {
                        int t = node.Inputs[i];
                        if (t < 0 || tensors[t].Type != TfLiteType.Float32) continue;
                        bool overwritten = producerMode.TryGetValue(t, out var pm) && pm.Partition == part && infos[pm.Node].Mode == XnnFp16Mode.F32;
                        // The convolutions' filter and bias are FP32 values (the delegate's fp16 blocklist): an fp32
                        // convolution reads them unrounded; data-movement nodes copy f16 values (the parameter inputs
                        // are int32).
                        bool blocklisted = (info.Mode == XnnFp16Mode.F32 || info.Kind == XnnF16Kind.DynamicConv2D) &&
                                           (conv && i >= 1 || tconv && i is 1 or 3);
                        info.RoundInput[i] = !overwritten && !blocklisted;
                    }
                    // READ_VARIABLE: the variable holds f16 values unless something outside the f16 subgraph assigned it.
                    info.RoundOutputs = info.Kind is XnnF16Kind.Pad or XnnF16Kind.DynamicConv2D or XnnF16Kind.Variable &&
                                        info.Mode == XnnFp16Mode.Exact;
                }
                foreach (int t in node.Outputs) if (t >= 0) producerMode[t] = (ni, part);
            }
        }
        // Tensor states.
        foreach (int ni in execPlan)
        {
            var (node, _) = sg.GetNodeAndRegistrationForDelegate(ni);
            var mode = infos.TryGetValue(ni, out var info) ? info.Mode : XnnFp16Mode.None;
            foreach (int t in node.Outputs)
                if (t >= 0 && tensors[t].Type == TfLiteType.Float32) plan._f16Valued[t] = mode is XnnFp16Mode.F16 or XnnFp16Mode.Exact;
            if (mode != XnnFp16Mode.F16)
                foreach (int t in node.Inputs) if (t >= 0) plan._needF32[t] = true;
        }
        foreach (int t in sg.Outputs) plan._needF32[t] = true;
        foreach (int t in sg.Variables) plan._needF32[t] = true;
        if (sg.PreserveAllTensors) Array.Fill(plan._needF32, true);
        // Lifetimes of the pooled shadows: runtime float32 tensors of f16 nodes, over the positions of those nodes.
        for (int pos = 0; pos < execPlan.Count; pos++)
        {
            int ni = execPlan[pos];
            if (!infos.TryGetValue(ni, out var info) || info.Mode != XnnFp16Mode.F16) continue;
            var (node, _) = sg.GetNodeAndRegistrationForDelegate(ni);
            foreach (var list in new[] { node.Inputs, node.Outputs })
                foreach (int t in list)
                {
                    if (t < 0 || tensors[t].Type != TfLiteType.Float32 || KernelUtil.IsConstantTensor(tensors[t]) || tensors[t].QuasiStatic) continue;
                    if (plan._first[t] < 0) plan._first[t] = pos;
                    plan._last[t] = pos;
                }
        }
        // Swap the registrations.
        foreach (var (ni, info) in infos)
        {
            var (node, reg) = sg.GetNodeAndRegistrationForDelegate(ni);
            node.Fp16 = info;
            switch (info.Mode)
            {
                case XnnFp16Mode.F16:
                    plan.F16Nodes++;
                    sg.ReplaceRegistrationForFp16(ni, XnnF16Ops.Wrap(reg, plan, info));
                    break;
                case XnnFp16Mode.Exact:
                    plan.ExactNodes++;
                    sg.ReplaceRegistrationForFp16(ni, plan.WrapRounding(reg, info));
                    break;
                case XnnFp16Mode.F32:
                    plan.F32Nodes++;
                    sg.ReplaceRegistrationForFp16(ni, plan.WrapRounding(reg, info));
                    break;
                default:
                    plan.KeptNodes++; // an XNNPACK node whose kernel is the default mode's (a QUANTIZE of an fp32 value)
                    break;
            }
        }
        return plan;
    }

    private static int IndexIn(IReadOnlyList<int> list, int v)
    {
        for (int i = 0; i < list.Count; i++) if (list[i] == v) return i;
        return -1;
    }

    // ------------------------------------------------------------------ f16 values of tensors

    /// <summary>Whether <paramref name="t"/> holds f16 values after its producer ran (an f16 / exact node's output).</summary>
    internal bool IsF16Valued(int t) => _f16Valued[t];

    internal bool NeedF32(int t) => _needF32[t];

    private Shadow ShadowOf(int t) => _shadow[t] ??= new Shadow();

    /// <summary>
    /// The f16 values of tensor <paramref name="t"/> for an f16 node: the shadow an f16 producer wrote in this
    /// invocation, a converted constant, or the float32 data rounded now (the delegate's convert at the partition
    /// boundary). Valid until the next Invoke.
    /// </summary>
    internal ushort* Half(int t)
    {
        var tensor = _tensors[t];
        var s = ShadowOf(t);
        if (s.Const || s.Epoch == _epoch) return (ushort*)s.Ptr;
        long n = tensor.NumElements;
        var p = (ushort*)Slot(t, s, n * 2 + 128);
        XnnF16Native.FromF32(Tier, (float*)tensor.Data, p, n);
        if (KernelUtil.IsConstantTensor(tensor)) s.Const = true;
        else s.Epoch = _epoch;
        return p;
    }

    /// <summary>The shadow an f16 node writes its output <paramref name="t"/> to (then <see cref="Commit"/>).</summary>
    internal ushort* HalfOut(int t)
    {
        var s = ShadowOf(t);
        return (ushort*)Slot(t, s, _tensors[t].NumElements * 2 + 128);
    }

    /// <summary>Marks output <paramref name="t"/> written (f16) and fills its float32 data if anything reads it.</summary>
    internal void Commit(int t)
    {
        var s = ShadowOf(t);
        s.Epoch = _epoch;
        if (_needF32[t])
        {
            var tensor = _tensors[t];
            XnnF16Native.ToF32(Tier, (ushort*)s.Ptr, (float*)tensor.Data, tensor.NumElements);
        }
    }

    // ------------------------------------------------------------------ rounding wrapper (exact / fp32 nodes)

    private TfLiteRegistration WrapRounding(TfLiteRegistration reg, NodeInfo info)
    {
        var w = reg.Clone();
        var prepare = reg.Prepare;
        var invoke = reg.Invoke;
        w.Prepare = prepare == null ? null : (c, n) =>
        {
            var saved = SwapInputs(n, info, preparing: true);
            try { return prepare(c, n); }
            finally { Restore(n, saved); }
        };
        w.Invoke = invoke == null ? null : (c, n) =>
        {
            var saved = SwapInputs(n, info, preparing: false);
            TfLiteStatus s;
            try { s = invoke(c, n); }
            finally { Restore(n, saved); }
            if (s == TfLiteStatus.Ok && info.RoundOutputs)
                foreach (int t in n.Outputs)
                    if (t >= 0 && _tensors[t].Type == TfLiteType.Float32)
                        XnnF16Native.Round(Tier, (float*)_tensors[t].Data, (float*)_tensors[t].Data, _tensors[t].NumElements);
            return s;
        };
        return w;
    }

    // Saved data pointers of the swapped inputs (at most a few per node; allocation-free on the invoke path through a
    // per-node array).
    private readonly Dictionary<TfLiteNode, nint[]> _saved = [];

    private nint[]? SwapInputs(TfLiteNode node, NodeInfo info, bool preparing)
    {
        nint[]? saved = null;
        for (int i = 0; i < info.RoundInput.Length; i++)
        {
            if (!info.RoundInput[i]) continue;
            int t = node.Inputs[i];
            var tensor = _tensors[t];
            if (_f16Valued[t] || tensor.Data == null) continue;
            float* rounded;
            if (KernelUtil.IsConstantTensor(tensor))
            {
                if (!_roundedConst.TryGetValue(t, out var rc))
                {
                    rc = new NativeScratch();
                    var p = (float*)rc.Ensure(Math.Max(tensor.Bytes, 4) + 64);
                    XnnF16Native.Round(Tier, (float*)tensor.Data, p, tensor.NumElements);
                    _roundedConst[t] = rc;
                }
                rounded = (float*)rc.Ptr;
            }
            else
            {
                if (preparing) continue; // runtime values are rounded when the node runs
                var sc = info.Scratch[i] ??= new NativeScratch();
                rounded = (float*)sc.Ensure(Math.Max(tensor.Bytes, 4) + 64);
                XnnF16Native.Round(Tier, (float*)tensor.Data, rounded, tensor.NumElements);
            }
            if (saved == null)
            {
                if (!_saved.TryGetValue(node, out saved)) _saved[node] = saved = new nint[node.Inputs.Length];
                Array.Clear(saved);
            }
            saved[i] = (nint)tensor.Data;
            tensor.Data = (byte*)rounded;
        }
        return saved;
    }

    private void Restore(TfLiteNode node, nint[]? saved)
    {
        if (saved == null) return;
        for (int i = 0; i < saved.Length; i++)
            if (saved[i] != 0) _tensors[node.Inputs[i]].Data = (byte*)saved[i];
    }

    public void Dispose()
    {
        foreach (var s in _shadow) s?.Buf.Dispose();
        _pool.Dispose();
        foreach (var r in _roundedConst.Values) r.Dispose();
        _roundedConst.Clear();
    }
}
