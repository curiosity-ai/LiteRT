// Port of XNNPACK's native lowering of three STABLEHLO_COMPOSITE ops (tflite/delegates/xnnpack/xnnpack_delegate.cc:
// VisitRmsNormCompositeNode, VisitSwigluCompositeNode, VisitScaledDotAttentionCompositeNode / VisitDotAttentionNode).
// Upstream's default CPU path (XNNPACK) replaces an odml.rms_norm / odml.swiglu / odml.scaled_dot_product_attention
// composite by its own subgraph of XNNPACK ops and never runs the decomposition; the builtin kernels (exact mode here)
// run the decomposition subgraph (stablehlo_composite.cc, IfKernel). XNNPACK lowers the custom op
// odml.scaled_dot_product_attention the same way (OdmlSdpaCustomKernel).
//
// odml.rms_norm: x_sq = square(x); mean_sq = mean(x_sq, -1, keep_dims) (fused by XNNPACK into reduce_mean_squared:
// f32 rsum2 · 1/n); mean_eps = mean_sq + eps; inv_rms = rsqrt(mean_eps); out = x · inv_rms [· weight]. FP16 tensors
// compute the reduction and rsqrt in FP32, narrow inv_rms to FP16 and multiply in FP16, or, for eps <= 2.5e-10, multiply
// x · inv_rms in FP32 first.
// odml.swiglu: gate, up = even_split(x, -1) (or the two inputs); act = gate · sigmoid(gate) (silu), approxgelu(gate)
// (gelu_tanh, gelu_pytorch_tanh) or gelu(gate); out = act · up.
// odml.scaled_dot_product_attention: q [B, T, N, H], k / v [B, S, G, H], optional mask: q · scale (the "scale"
// attribute, else 1 / sqrt(H)); logits [B, N, T, S] = bmm(q, kᵀ) (per KV group for GQA, a fully connected layer for MQA);
// with "logit_cap": tanh(logits / cap) · cap; mask + logits; softmax; bmm(probs, v) transposed to [B, T, N, H]. Every
// dot product is one multiply-add chain from zero in order (XNNPACK's GEMM micro-kernels), so the port computes it
// directly instead of materializing the transposes.
//
// Port note: the delegate checks the node when it is delegated (the model's shapes); the port does the same checks in
// Init, on the shapes the model was built with, and keeps the result. Later resizes reshape the lowered ops like
// XNNPACK's reshape (output = input shape, or the halved last dimension for the split form). Messages leave out
// upstream's node index. FP16 swiglu runs XNNPACK's f16 kernels (XnnHalfUnary); on x86 without F16C XNNPACK has none,
// and its fp16 -> fp32 fallback rewrite (src/subgraph/rewrites/cvt_to_fp32.cc) runs the composites' f16 ops in fp32
// (XnnHalfUnary.Fp32Fallback).
using System.Runtime.CompilerServices;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal static unsafe partial class OdmlComposites
{
    private const int XnnMaxTensorDims = 6; // XNN_MAX_TENSOR_DIMS

    /// <summary>A composite XNNPACK lowers: Prepare / Eval in place of the decomposition subgraph.</summary>
    internal abstract class Lowering
    {
        public abstract void Prepare(TfLiteContext c, TfLiteNode n);
        public abstract void Eval(TfLiteContext c, TfLiteNode n);
    }

    /// <summary>
    /// The lowering XNNPACK would delegate the composite with, or null with the reason it would not
    /// (<paramref name="reason"/> is null for composites XNNPACK does not know).
    /// </summary>
    internal static Lowering? TryLower(TfLiteContext c, TfLiteNode n, TfLiteStablehloCompositeParams p, out string? reason)
    {
        reason = null;
        return p.Name switch
        {
            "odml.rms_norm" => RmsNorm.Check(c, n, p.Attributes, out reason),
            "odml.swiglu" => Swiglu.Check(c, n, p.Attributes, out reason),
            "odml.scaled_dot_product_attention" => Sdpa.Check(c, n, p.Attributes, out reason),
            _ => null,
        };
    }

    private static bool IsFloat(TfLiteTensor t) => t.Type is TfLiteType.Float32 or TfLiteType.Float16;

    private static TfLiteTensor? Tensor(TfLiteContext c, int index) =>
        index < 0 || index >= c.TensorsSize ? null : c.GetTensor(index);

    /// <summary>CheckTensorFloatType + CheckTensorShape(1, XNN_MAX_TENSOR_DIMS).</summary>
    private static string? CheckFloatTensor(TfLiteTensor t, int index)
    {
        if (!IsFloat(t)) return $"CheckTensorFloatType: unsupported type {t.Type.GetName()} in tensor #{index}";
        if (t.Dims.Length < 1 || t.Dims.Length > XnnMaxTensorDims)
            return $"unsupported number of shape dimensions ({t.Dims.Length}) in tensor #{index}";
        foreach (int d in t.Dims)
            if (d <= 0) return $"invalid num of elements in tensor #{index}";
        return null;
    }

    private static string? CheckAttributes(byte[] attributes, string op, out FlexBuffers.Map map)
    {
        map = default;
        if (attributes.Length == 0) return null;
        if (!FlexBuffers.VerifyBuffer(attributes)) return $"malformed attributes flexbuffer in {op} operator";
        var root = FlexBuffers.GetRoot(attributes);
        if (!root.IsMap) return $"non-map attributes in {op} operator";
        map = root.AsMap();
        return null;
    }

    // ------------------------------------------------------------------ odml.rms_norm
    internal sealed class RmsNorm : Lowering
    {
        public float Epsilon = 1e-6f;
        public bool HasWeight;
        /// <summary>FORCE_FP16 on x86 without F16C (XnnFp16Plan, float32 tensors holding the f16 inputs): XNNPACK's fp32
        /// fallback keeps the convert nodes, so inv_rms (or, for eps &lt;= 2.5e-10, the product) is rounded to f16, the
        /// multiplies run in fp32 and the output stays fp32 (an internal value of the partition).</summary>
        internal bool ForceFp16NoF16C;
        private int _rows, _channels;
        private int[] _weightRowOffset = [];
        private int _weightChannelStride;
        private float[] _inv = [];
        private float[] _x32 = [];

        /// <summary>VisitRmsNormCompositeNode's checks (subgraph == nullptr).</summary>
        public static RmsNorm? Check(TfLiteContext c, TfLiteNode n, byte[] attributes, out string? reason)
        {
            reason = CheckNode(c, n, attributes, out float epsilon, out bool hasWeight);
            return reason == null ? new RmsNorm { Epsilon = epsilon, HasWeight = hasWeight } : null;
        }

        private static string? CheckNode(TfLiteContext c, TfLiteNode n, byte[] attributes, out float epsilon, out bool hasWeight)
        {
            epsilon = 1e-6f;
            hasWeight = false;
            if (n.Inputs.Length is < 1 or > 2) return $"unexpected number of inputs ({n.Inputs.Length}) in STABLEHLO_COMPOSITE node";
            if (n.Outputs.Length != 1) return $"unexpected number of outputs ({n.Outputs.Length} != 1) in STABLEHLO_COMPOSITE node";
            int inputId = n.Inputs[0], outputId = n.Outputs[0];
            var input = Tensor(c, inputId);
            var output = Tensor(c, outputId);
            if (input == null || output == null) return "invalid tensor index in odml.rms_norm operator";
            if (!IsFloat(input)) return $"CheckTensorFloatType: unsupported type {input.Type.GetName()} in tensor #{inputId}";
            if (CheckFloatTensor(input, inputId) is { } e1) return e1;
            if (CheckFloatTensor(output, outputId) is { } e2) return e2;
            if (input.Type != output.Type) return "unsupported mixed types in odml.rms_norm operator";
            if (!HaveSameShapes(input, output)) return "mismatching input and output shapes in odml.rms_norm operator";
            hasWeight = n.Inputs.Length >= 2 && n.Inputs[1] != TfLiteConstants.OptionalTensor;
            if (hasWeight)
            {
                int weightId = n.Inputs[1];
                var weight = Tensor(c, weightId);
                if (weight == null) return $"invalid weight tensor index ({weightId}) in odml.rms_norm operator";
                if (CheckFloatTensor(weight, weightId) is { } e3) return e3;
                if (weight.Type != input.Type) return "unsupported mixed weight type in odml.rms_norm operator";
                if (WeightError(input, weight) is { } e4) return e4;
            }
            if (CheckAttributes(attributes, "odml.rms_norm", out var map) is { } e5) return e5;
            if (attributes.Length > 0)
            {
                var eps = map["epsilon"];
                if (!eps.IsNull)
                {
                    if (!eps.IsNumeric) return "non-numeric epsilon attribute in odml.rms_norm operator";
                    epsilon = eps.AsFloat();
                    if (!float.IsFinite(epsilon)) return "non-finite epsilon attribute in odml.rms_norm operator";
                }
            }
            return null;
        }

        private static string? WeightError(TfLiteTensor input, TfLiteTensor weight)
        {
            int inputDims = input.Dims.Length, weightDims = weight.Dims.Length;
            if (weightDims > inputDims) return $"unsupported weight rank ({weightDims} > {inputDims}) in odml.rms_norm operator";
            for (int i = 0; i < weightDims; i++)
            {
                int w = weight.Dims[weightDims - 1 - i], d = input.Dims[inputDims - 1 - i];
                if (w != 1 && w != d) return "incompatible weight shape in odml.rms_norm operator";
            }
            return null;
        }

        public override void Prepare(TfLiteContext c, TfLiteNode n)
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            int rank = input.Dims.Length;
            _channels = input.Dims[rank - 1];
            long rows = input.NumElements / Math.Max(_channels, 1);
            _rows = checked((int)rows);
            if (HasWeight)
            {
                // The binary multiply broadcasts the weight over x (numpy rules, aligned at the last dimension).
                var weight = GetInput(c, n, 1);
                if (WeightError(input, weight) is { } e) Fail(e);
                int wr = weight.Dims.Length;
                var stride = new long[rank];
                long s = 1;
                for (int i = rank - 1; i >= 0; i--)
                {
                    int wi = i - (rank - wr);
                    stride[i] = wi < 0 || weight.Dims[wi] == 1 ? 0 : s;
                    if (wi >= 0) s *= weight.Dims[wi];
                }
                _weightChannelStride = (int)stride[rank - 1];
                if (_weightRowOffset.Length != _rows) _weightRowOffset = new int[_rows];
                for (int r = 0; r < _rows; r++)
                {
                    long rem = r, off = 0;
                    for (int i = rank - 2; i >= 0; i--)
                    {
                        off += rem % input.Dims[i] * stride[i];
                        rem /= input.Dims[i];
                    }
                    _weightRowOffset[r] = (int)off;
                }
            }
            if (_inv.Length != _rows) _inv = new float[_rows];
            if (input.Type == TfLiteType.Float16 && _x32.Length != input.NumElements) _x32 = new float[input.NumElements];
            ControlFlowCommon.EnsureOk(c.ResizeTensor(output, CopyDims(input)));
        }

        public override void Eval(TfLiteContext c, TfLiteNode n)
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            var weight = HasWeight ? GetInput(c, n, 1) : null;
            if (_rows == 0 || _channels == 0) return;
            var ctx = c.CpuBackendContext;
            bool half = input.Type == TfLiteType.Float16;
            fixed (float* inv = _inv)
            fixed (float* x32 = _x32)
            fixed (int* wro = _weightRowOffset)
            {
                float* x = (float*)input.Data;
                if (half)
                {
                    // Convert (f16 -> f32) of the input, the FP32 variance input.
                    System.Numerics.Tensors.TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>(input.Data, _rows * _channels),
                        new Span<float>(x32, _rows * _channels));
                    x = x32;
                }
                var task = new Rows
                {
                    X = x, X16 = (Half*)input.Data, W = weight == null ? null : (float*)weight.Data, Inv = inv, Out = output.Data,
                    WeightRowOffset = wro, WeightChannelStride = _weightChannelStride, C = _channels, Eps = Epsilon,
                    Scale = 1.0f / _channels, Half = half,
                    MultiplyInFp32 = (half || ForceFp16NoF16C) && Epsilon <= 2.5e-10f, Fp32Fallback = half && XnnHalfUnary.Fp32Fallback,
                    ForceFp16NoF16C = !half && ForceFp16NoF16C,
                    Fz16 = half && System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported && XnnFpu.Available,
                };
                int threads = ctx.EffectiveNumThreads;
                bool parallel = threads > 1 && _rows >= threads && (long)_rows * _channels >= 1 << 13;
                // 1-2. mean_sq = reduce_mean_squared(x) and 4. mean_eps = mean_sq + eps, per row.
                task.Phase = 0;
                if (parallel) ctx.ExecuteRanges(threads, _rows, ref task);
                else task.Run(0, _rows);
                // 5. inv_rms = rsqrt(mean_eps) over the [rows, 1] tensor.
                var invSpan = new Span<float>(inv, _rows);
                if (!XnnUnary.Rsqrt(invSpan, invSpan, ctx))
                    for (int r = 0; r < _rows; r++) inv[r] = 1.0f / MathF.Sqrt(inv[r]);
                // 6. out = x · inv_rms [· weight].
                task.Phase = 1;
                if (parallel) ctx.ExecuteRanges(threads, _rows, ref task);
                else task.Run(0, _rows);
            }
        }

        private struct Rows : IRangeTask
        {
            public float* X, W, Inv;
            public Half* X16;
            public byte* Out;
            public int* WeightRowOffset;
            public int WeightChannelStride, C, Phase;
            public float Eps, Scale;
            public bool Half, MultiplyInFp32, Fp32Fallback, ForceFp16NoF16C, Fz16;

            /// <summary>An f16 multiply under FPCR.FZ16: subnormal operands and products tiny before rounding become
            /// zeros of the product's sign.</summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static Half MulFz16(Half a, Half b)
            {
                float fa = (float)a, fb = (float)b;
                if (MathF.Abs(fa) < 6.1035156E-05f) fa = MathF.CopySign(0f, fa);
                if (MathF.Abs(fb) < 6.1035156E-05f) fb = MathF.CopySign(0f, fb);
                float p = fa * fb; // exact
                if (MathF.Abs(p) < 6.1035156E-05f) p = MathF.CopySign(0f, p);
                return (Half)p;
            }

            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            public readonly void Run(long start, long end)
            {
                int c = C;
                for (long r = start; r < end; r++)
                {
                    float* x = X + r * c;
                    if (Phase == 0)
                    {
                        Inv[r] = (0.0f + ReduceKernel.XnnRsum2(new ReadOnlySpan<float>(x, c)) * Scale) + Eps;
                        continue;
                    }
                    float inv = Inv[r];
                    float* w = W == null ? null : W + WeightRowOffset[r];
                    int ws = WeightChannelStride;
                    if (ForceFp16NoF16C)
                    {
                        float* o = (float*)Out + r * c;
                        static float F16(float v) => (float)BitConverter.UInt16BitsToHalf(XnnHalfUnary.NarrowNoF16C(v));
                        if (MultiplyInFp32)
                            for (int i = 0; i < c; i++)
                            {
                                float norm = F16(x[i] * inv);
                                o[i] = w == null ? norm : norm * w[i * ws];
                            }
                        else
                        {
                            float inv16 = F16(inv);
                            for (int i = 0; i < c; i++)
                            {
                                float norm = x[i] * inv16;
                                o[i] = w == null ? norm : norm * w[i * ws];
                            }
                        }
                        continue;
                    }
                    if (!Half)
                    {
                        float* o = (float*)Out + r * c;
                        if (w == null) System.Numerics.Tensors.TensorPrimitives.Multiply(new ReadOnlySpan<float>(x, c), inv, new Span<float>(o, c));
                        else if (ws == 1)
                            for (int i = 0; i < c; i++) o[i] = (x[i] * inv) * w[i];
                        else
                        {
                            float wv = w[0];
                            for (int i = 0; i < c; i++) o[i] = (x[i] * inv) * wv;
                        }
                        continue;
                    }
                    Half* o16 = (Half*)Out + r * c;
                    Half* w16 = W == null ? null : (Half*)W + WeightRowOffset[r];
                    if (Fp32Fallback)
                    {
                        // No f16 kernels (x86 without F16C): XNNPACK's fp32 fallback keeps the products in fp32 and
                        // converts to f16 only at the convert nodes and the output (NaN -> 0x7E00).
                        ushort* ob = (ushort*)o16;
                        if (MultiplyInFp32)
                            for (int i = 0; i < c; i++)
                            {
                                float norm = x[i] * inv;
                                ob[i] = w16 == null ? XnnHalfUnary.NarrowNoF16C(norm)
                                    : XnnHalfUnary.NarrowNoF16C((float)BitConverter.UInt16BitsToHalf(XnnHalfUnary.NarrowNoF16C(norm)) * (float)w16[i * ws]);
                            }
                        else
                        {
                            float inv16 = (float)BitConverter.UInt16BitsToHalf(XnnHalfUnary.NarrowNoF16C(inv));
                            for (int i = 0; i < c; i++)
                            {
                                float norm = x[i] * inv16;
                                ob[i] = XnnHalfUnary.NarrowNoF16C(w16 == null ? norm : norm * (float)w16[i * ws]);
                            }
                        }
                        continue;
                    }
                    if (MultiplyInFp32)
                    {
                        // norm_f32 = x_f32 · inv_rms, then convert (and the FP16 weight multiply; the converts are not
                        // flushed by FZ16, the multiply is).
                        for (int i = 0; i < c; i++)
                        {
                            float norm = x[i] * inv;
                            o16[i] = w16 == null ? (Half)norm : Fz16 ? MulFz16((Half)norm, w16[i * ws]) : (Half)((float)(Half)norm * (float)w16[i * ws]);
                        }
                    }
                    else if (Fz16)
                    {
                        // Arm64: FPCR.FZ16 (set with FZ for XNNPACK's operators) flushes subnormal f16 operands and tiny
                        // f16 products (tininess before rounding) of the f16 multiplies to zero.
                        Half inv16 = (Half)inv;
                        Half* xh = X16 + r * c;
                        for (int i = 0; i < c; i++)
                        {
                            Half norm = MulFz16(xh[i], inv16);
                            o16[i] = w16 == null ? norm : MulFz16(norm, w16[i * ws]);
                        }
                    }
                    else
                    {
                        // inv_rms narrowed to FP16; FP16 multiplies (the product of two halves is exact in FP32).
                        float inv16 = (float)(Half)inv;
                        Half* xh = X16 + r * c;
                        for (int i = 0; i < c; i++)
                        {
                            Half norm = (Half)((float)xh[i] * inv16);
                            o16[i] = w16 == null ? norm : (Half)((float)norm * (float)w16[i * ws]);
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------ odml.swiglu
    internal enum GluActivation { Silu, GeluTanh, Gelu }

    internal sealed class Swiglu : Lowering
    {
        public GluActivation Activation = GluActivation.Silu;
        public bool HasSecondInput;
        private float[] _scratch = [];
        private Half[] _scratch16 = [];
        private float[] _in32 = [], _up32 = [], _out32 = [];

        /// <summary>VisitSwigluCompositeNode's checks (subgraph == nullptr).</summary>
        public static Swiglu? Check(TfLiteContext c, TfLiteNode n, byte[] attributes, out string? reason)
        {
            reason = CheckNode(c, n, attributes, out var activation, out bool hasSecondInput);
            // Port note: on x86 without F16C XNNPACK runs the f16 subgraph in fp32 (XnnHalfUnary.Fp32Fallback); the
            // port has XNNPACK's f16 sigmoid only for x86 AVX2 (not the other architectures' kernels), so elsewhere it
            // runs the decomposition.
            if (reason == null && GetInput(c, n, 0).Type == TfLiteType.Float16 && activation == GluActivation.Silu &&
                !XnnHalfUnary.SigmoidSupported && !XnnHalfUnary.Fp32Fallback)
                reason = "Port note: no port of XNNPACK's f16 sigmoid for this machine";
            return reason == null ? new Swiglu { Activation = activation, HasSecondInput = hasSecondInput } : null;
        }

        private static string? CheckNode(TfLiteContext c, TfLiteNode n, byte[] attributes, out GluActivation activation,
            out bool hasSecondInput)
        {
            activation = GluActivation.Silu;
            hasSecondInput = false;
            if (n.Inputs.Length is < 1 or > 2) return $"unexpected number of inputs ({n.Inputs.Length}) in STABLEHLO_COMPOSITE node";
            if (n.Outputs.Length != 1) return $"unexpected number of outputs ({n.Outputs.Length} != 1) in STABLEHLO_COMPOSITE node";
            int input0Id = n.Inputs[0], outputId = n.Outputs[0];
            var input0 = Tensor(c, input0Id);
            var output = Tensor(c, outputId);
            if (input0 == null || output == null) return "invalid tensor index in odml.swiglu operator";
            if (CheckFloatTensor(input0, input0Id) is { } e1) return e1;
            if (CheckFloatTensor(output, outputId) is { } e2) return e2;
            if (input0.Type != output.Type) return "unsupported mixed types in odml.swiglu operator";
            hasSecondInput = n.Inputs.Length >= 2 && n.Inputs[1] != TfLiteConstants.OptionalTensor;
            if (hasSecondInput)
            {
                int input1Id = n.Inputs[1];
                var input1 = Tensor(c, input1Id);
                if (input1 == null) return $"invalid second input tensor index ({input1Id}) in odml.swiglu operator";
                if (CheckFloatTensor(input1, input1Id) is { } e3) return e3;
                if (input1.Type != input0.Type) return "unsupported mixed second input type in odml.swiglu operator";
                if (!HaveSameShapes(input0, output) || !HaveSameShapes(input1, output))
                    return "mismatching input and output shapes in odml.swiglu operator";
            }
            else
            {
                int rank = input0.Dims.Length;
                if (rank != output.Dims.Length) return "mismatching input and output ranks in odml.swiglu operator";
                for (int i = 0; i < rank - 1; i++)
                    if (input0.Dims[i] != output.Dims[i]) return "mismatching leading dimensions in odml.swiglu operator";
                int inLast = input0.Dims[rank - 1], outLast = output.Dims[rank - 1];
                if (outLast <= 0 || inLast % 2 != 0 || inLast / 2 != outLast)
                    return $"unsupported split dimensions ({inLast} -> {outLast}) in odml.swiglu operator";
            }
            if (CheckAttributes(attributes, "odml.swiglu", out var map) is { } e4) return e4;
            if (attributes.Length > 0)
            {
                foreach (var key in map.Keys)
                    if (key is not ("gate_size" or "activation")) return $"unsupported attribute \"{key}\" in odml.swiglu operator";
                var gateSize = map["gate_size"];
                if (!gateSize.IsNull)
                {
                    if (!gateSize.IsInt) return "non-integer gate_size attribute in odml.swiglu operator";
                    long g = gateSize.AsInt64();
                    int outLast = output.Dims[^1];
                    if (g <= 0 || g != outLast) return $"unsupported gate_size attribute ({g}) in odml.swiglu operator";
                }
                var act = map["activation"];
                if (!act.IsNull)
                {
                    if (!act.IsString) return "non-string activation attribute in odml.swiglu operator";
                    string s = act.AsString();
                    switch (s)
                    {
                        case "silu": activation = GluActivation.Silu; break;
                        case "gelu_tanh" or "gelu_pytorch_tanh": activation = GluActivation.GeluTanh; break;
                        case "gelu": activation = GluActivation.Gelu; break;
                        default: return $"unsupported activation attribute \"{s}\" in odml.swiglu operator";
                    }
                }
            }
            return null;
        }

        public override void Prepare(TfLiteContext c, TfLiteNode n)
        {
            var input0 = GetInput(c, n, 0);
            var dims = CopyDims(input0);
            if (HasSecondInput)
            {
                EnsureMsg(HaveSameShapes(input0, GetInput(c, n, 1)), "mismatching input shapes in odml.swiglu operator");
            }
            else
            {
                EnsureMsg(dims[^1] % 2 == 0, "odd split dimension in odml.swiglu operator");
                dims[^1] /= 2;
            }
            long count = 1;
            foreach (int d in dims) count *= d;
            if (_scratch.Length != count) _scratch = new float[count];
            ControlFlowCommon.EnsureOk(c.ResizeTensor(GetOutput(c, n, 0), dims));
        }

        public override void Eval(TfLiteContext c, TfLiteNode n)
        {
            var input0 = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            int count = _scratch.Length;
            if (count == 0) return;
            if (input0.Type == TfLiteType.Float16)
            {
                EvalHalf(c, n, input0, output, count);
                return;
            }
            int gate = output.Dims[^1];
            EvalFloat((float*)input0.Data, HasSecondInput ? (float*)GetInput(c, n, 1).Data : null, (float*)output.Data, count, gate,
                c.CpuBackendContext);
        }

        /// <summary>The fp32 subgraph: x [rows, 2 · gate] (or gate and up [rows, gate]) -> o [rows, gate].</summary>
        private void EvalFloat(float* x, float* up, float* o, int count, int gate, CpuBackendContext ctx)
        {
            int rows = count / gate;
            fixed (float* g = _scratch)
            {
                // 1. gate, up = even_split(x, -1): the gate halves, contiguous.
                if (!HasSecondInput)
                    for (int r = 0; r < rows; r++)
                        Buffer.MemoryCopy(x + (long)r * 2 * gate, g + (long)r * gate, gate * 4L, gate * 4L);
                float* gp = HasSecondInput ? x : g;
                var gs = new ReadOnlySpan<float>(gp, count);
                var act = new Span<float>(o, count);
                // 2. The gate activation, into the output.
                switch (Activation)
                {
                    case GluActivation.Silu:
                        if (!XnnUnary.Sigmoid(gs, act, ctx))
                            for (int i = 0; i < count; i++) o[i] = 1.0f / (1.0f + MathF.Exp(-gp[i]));
                        System.Numerics.Tensors.TensorPrimitives.Multiply(gs, act, act);
                        break;
                    case GluActivation.GeluTanh:
                        if (!XnnUnary.ApproxGelu(gs, act, ctx))
                            for (int i = 0; i < count; i++)
                            {
                                float v = gp[i];
                                o[i] = 0.5f * v * (1.0f + MathF.Tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
                            }
                        break;
                    default:
                        if (!XnnUnary.Gelu(gs, act, ctx))
                            for (int i = 0; i < count; i++) o[i] = 0.5f * gp[i] * (1.0f + MathUtil.Erf(gp[i] * 0.7071067811865475f));
                        break;
                }
                // 3. out = act · up.
                if (HasSecondInput) System.Numerics.Tensors.TensorPrimitives.Multiply(act, new ReadOnlySpan<float>(up, count), act);
                else
                    for (int r = 0; r < rows; r++)
                    {
                        var row = act.Slice(r * gate, gate);
                        System.Numerics.Tensors.TensorPrimitives.Multiply(row, new ReadOnlySpan<float>(x + (long)r * 2 * gate + gate, gate), row);
                    }
            }
        }

        /// <summary>FLOAT16 tensors: XNNPACK's f16 subgraph (even split, f16 activation kernels, f16 multiplies).</summary>
        private void EvalHalf(TfLiteContext c, TfLiteNode n, TfLiteTensor input0, TfLiteTensor output, int count)
        {
            int gate = output.Dims[^1], rows = count / gate;
            if (XnnHalfUnary.Fp32Fallback)
            {
                // No f16 kernels (x86 without F16C): XNNPACK's fp32 fallback widens the inputs, runs the fp32 subgraph
                // and converts the output to f16 once.
                long inCount = input0.NumElements;
                if (_in32.Length != inCount) _in32 = new float[inCount];
                if (_up32.Length != (HasSecondInput ? count : 0)) _up32 = new float[HasSecondInput ? count : 0];
                if (_out32.Length != count) _out32 = new float[count];
                fixed (float* xi = _in32, ui = _up32, oi = _out32)
                {
                    System.Numerics.Tensors.TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>(input0.Data, (int)inCount),
                        new Span<float>(xi, (int)inCount));
                    if (HasSecondInput)
                        System.Numerics.Tensors.TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>(GetInput(c, n, 1).Data, count),
                            new Span<float>(ui, count));
                    EvalFloat(xi, HasSecondInput ? ui : null, oi, count, gate, c.CpuBackendContext);
                    XnnHalfUnary.NarrowNoF16C(oi, (ushort*)output.Data, count);
                }
                return;
            }
            Half* x = (Half*)input0.Data, o = (Half*)output.Data;
            Half* up = HasSecondInput ? (Half*)GetInput(c, n, 1).Data : null;
            if (_scratch16.Length != count) _scratch16 = new Half[count];
            fixed (Half* g = _scratch16)
            {
                if (!HasSecondInput)
                    for (int r = 0; r < rows; r++)
                        Buffer.MemoryCopy(x + (long)r * 2 * gate, g + (long)r * gate, gate * 2L, gate * 2L);
                Half* gp = HasSecondInput ? x : g;
                var gs = new ReadOnlySpan<Half>(gp, count);
                var act = new Span<Half>(o, count);
                switch (Activation)
                {
                    case GluActivation.Silu:
                        XnnHalfUnary.Sigmoid(gs, act);
                        XnnHalfUnary.Multiply(gs, act, act);
                        break;
                    case GluActivation.GeluTanh:
                        XnnHalfUnary.ApproxGelu(gs, act);
                        break;
                    default:
                        XnnHalfUnary.Gelu(gs, act);
                        break;
                }
                if (HasSecondInput) XnnHalfUnary.Multiply(act, new ReadOnlySpan<Half>(up, count), act);
                else
                    for (int r = 0; r < rows; r++)
                    {
                        var row = act.Slice(r * gate, gate);
                        XnnHalfUnary.Multiply(row, new ReadOnlySpan<Half>(x + (long)r * 2 * gate + gate, gate), row);
                    }
            }
        }
    }
}
