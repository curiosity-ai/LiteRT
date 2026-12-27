// Port of tflite/kernels/activations.cc (float32 paths) and gelu.cc, elu, leaky_relu,
// hard_swish reference/optimized float implementations.
using System.Runtime.CompilerServices;
using System.Numerics;
using System.Runtime.Intrinsics;
using System.Numerics.Tensors;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public readonly struct ReluOp : IUnaryOp<float>
{
    // reference_ops::Relu: val < 0 ? 0 : val
    public static float Invoke(float x) => x < 0f ? 0f : x;
    public static Vector<float> Invoke(Vector<float> x) => Vector.ConditionalSelect(Vector.LessThan(x, Vector<float>.Zero), Vector<float>.Zero, x);
}

public readonly struct ReluRangeOp<TRange> : IUnaryOp<float> where TRange : IRange
{
    // reference_ops::Relu6/Relu1/Relu0To1: val > upper ? upper : val < lower ? lower : val
    public static float Invoke(float x) => x > TRange.Upper ? TRange.Upper : x < TRange.Lower ? TRange.Lower : x;
    public static Vector<float> Invoke(Vector<float> x)
    {
        var up = new Vector<float>(TRange.Upper);
        var lo = new Vector<float>(TRange.Lower);
        return Vector.ConditionalSelect(Vector.GreaterThan(x, up), up, Vector.ConditionalSelect(Vector.LessThan(x, lo), lo, x));
    }
}

/// <summary>XNNPACK's clamp (RELU / RELU6 / RELU_N1_TO_1 / RELU_0_TO_1, default mode) under DAZ: vmaxps(min, x) then
/// vminps(max, ·) on the flushed input (a subnormal reads as a signed zero; -0 and NaN pass through).</summary>
public readonly struct XnnClampOp<TRange> : IUnaryOp<float> where TRange : IRange
{
    public static float Invoke(float x)
    {
        x = XnnDenormals.Daz(x);
        x = TRange.Lower > x ? TRange.Lower : x;
        return TRange.Upper < x ? TRange.Upper : x;
    }
    public static Vector<float> Invoke(Vector<float> x)
    {
        var up = new Vector<float>(TRange.Upper);
        var lo = new Vector<float>(TRange.Lower);
        x = XnnMaximumOp.DazV(x);
        x = Vector.ConditionalSelect(Vector.GreaterThan(lo, x), lo, x);
        return Vector.ConditionalSelect(Vector.LessThan(up, x), up, x);
    }
}

public interface IRange
{
    static abstract float Lower { get; }
    static abstract float Upper { get; }
}
public readonly struct Range0ToInf : IRange { public static float Lower => 0f; public static float Upper => float.PositiveInfinity; }
public readonly struct Range0To6 : IRange { public static float Lower => 0f; public static float Upper => 6f; }
public readonly struct RangeN1To1 : IRange { public static float Lower => -1f; public static float Upper => 1f; }
public readonly struct Range0To1 : IRange { public static float Lower => 0f; public static float Upper => 1f; }

public readonly struct LogisticOp : IUnaryOp<float>
{
    // optimized_ops::Logistic<float> = Eigen scalar_logistic_op<float>. Scalar: e = exp(min(x, hi)), e / (1 + e).
    private const float ExpHi = 16.6355324f;

    public static float Invoke(float val)
    {
        float e = MathF.Exp(val < ExpHi ? val : ExpHi);
        return e / (1.0f + e);
    }

    /// <summary>
    /// scalar_logistic_op&lt;float&gt;::packetOp: clamp, halve, Cephes range reduction exp(x/2) = 2^m · p(r) with a
    /// degree-5 minimax polynomial, pldexp_fast, square, then e / (1 + e); x &lt; -104 gives 0.
    /// </summary>
    public static Vector<float> Invoke(Vector<float> x0)
    {
        var one = Vector<float>.One;
        var half = new Vector<float>(0.5f);
        var zeroMask = Vector.LessThan(x0, new Vector<float>(-104f));
        var x = Vector.Min(x0, new Vector<float>(ExpHi)) * half;
        var m = Vector.Floor(Vector.MultiplyAddEstimate(x, new Vector<float>(1.44269504088896341f), half));
        var r = Vector.MultiplyAddEstimate(m, new Vector<float>(-0.693359375f), x);
        r = Vector.MultiplyAddEstimate(m, new Vector<float>(2.12194440e-4f), r);
        var r2 = r * r;
        var pEven = Vector.MultiplyAddEstimate(r2, new Vector<float>(4.1898667812347412109375e-2f), new Vector<float>(0.49999141693115234375f));
        var pOdd = Vector.MultiplyAddEstimate(r2, new Vector<float>(8.33471305668354034423828125e-3f), new Vector<float>(0.16666877269744873046875f));
        var pLow = r + one;
        var p = Vector.MultiplyAddEstimate(r, pOdd, pEven);
        p = Vector.MultiplyAddEstimate(r2, p, pLow);
        // pldexp_fast: p * 2^m with the biased exponent clamped to [0, 255].
        var biased = Vector.Min(Vector.Max(m + new Vector<float>(127f), Vector<float>.Zero), new Vector<float>(255f));
        var e = p * Vector.AsVectorSingle(Vector.ShiftLeft(Vector.ConvertToInt32(biased), 23));
        e *= e;
        return Vector.ConditionalSelect(zeroMask, Vector<float>.Zero, e / (one + e));
    }

    public static bool HasVector512 => true;

    /// <summary>The same packet algorithm on 16 lanes.</summary>
    public static Vector512<float> Invoke512(Vector512<float> x0)
    {
        var one = Vector512<float>.One;
        var half = Vector512.Create(0.5f);
        var zeroMask = Vector512.LessThan(x0, Vector512.Create(-104f));
        var x = System.Runtime.Intrinsics.X86.Avx512F.Min(x0, Vector512.Create(ExpHi)) * half;
        var m = Vector512.Floor(Vector512.FusedMultiplyAdd(x, Vector512.Create(1.44269504088896341f), half));
        var r = Vector512.FusedMultiplyAdd(m, Vector512.Create(-0.693359375f), x);
        r = Vector512.FusedMultiplyAdd(m, Vector512.Create(2.12194440e-4f), r);
        var r2 = r * r;
        var pEven = Vector512.FusedMultiplyAdd(r2, Vector512.Create(4.1898667812347412109375e-2f), Vector512.Create(0.49999141693115234375f));
        var pOdd = Vector512.FusedMultiplyAdd(r2, Vector512.Create(8.33471305668354034423828125e-3f), Vector512.Create(0.16666877269744873046875f));
        var p = Vector512.FusedMultiplyAdd(r, pOdd, pEven);
        p = Vector512.FusedMultiplyAdd(r2, p, r + one);
        // pldexp_fast(p, m) = p * 2^m with the biased exponent clamped to [0, 255]. For unmasked lanes (x >= -104)
        // m + 127 lies in [52, 135], so the clamp never applies and vscalefps gives the same exact product.
        var e = System.Runtime.Intrinsics.X86.Avx512F.Scale(p, m);
        e *= e;
        // Port note: e / (1 + e) as reciprocal estimate + one Newton step (relative error ~2^-28, within one float
        // ulp of the division): vdivps was the throughput limit of the whole op. d >= 1 is always finite here.
        var d = one + e;
        var y = System.Runtime.Intrinsics.X86.Avx512F.Reciprocal14(d);
        y = Vector512.FusedMultiplyAdd(Vector512.FusedMultiplyAdd(-d, y, one), y, y);
        return Vector512.ConditionalSelect(zeroMask, Vector512<float>.Zero, e * y);
    }
}

public readonly struct HardSwishOp : IUnaryOp<float>
{
    // optimized_ops::HardSwish scalar tail: in * min(6, max(0, in + 3)) * (1/6)
    public static float Invoke(float x)
    {
        float t = x + 3f;
        t = 0f < t ? t : 0f;     // std::max(0.0f, t)
        t = t < 6f ? t : 6f;     // std::min(6.0f, t)
        return x * t * (1.0f / 6.0f);
    }
    public static Vector<float> Invoke(Vector<float> x)
    {
        var t = x + new Vector<float>(3f);
        t = Vector.ConditionalSelect(Vector.LessThan(Vector<float>.Zero, t), t, Vector<float>.Zero);
        var six = new Vector<float>(6f);
        t = Vector.ConditionalSelect(Vector.LessThan(t, six), t, six);
        return x * t * new Vector<float>(1.0f / 6.0f);
    }
}

/// <summary>
/// optimized_ops::HardSwish's NEON loop (x86 builds define USE_NEON through NEON_2_SSE): (in · 1/6) ·
/// min(6, max(0, in + 3)), a different rounding from the scalar tail's in · min(..) · 1/6 (<see cref="HardSwishOp"/>),
/// which only runs on the last size mod 4 elements.
/// </summary>
public readonly struct HardSwishNeonOp : IUnaryOp<float>
{
    public static float Invoke(float x)
    {
        float t = x + 3f;
        t = 0f > t ? 0f : t;     // vmaxq_f32(zero, t) = _mm_max_ps(zero, t)
        t = 6f < t ? 6f : t;     // vminq_f32(six, t) = _mm_min_ps(six, t)
        return x * (1.0f / 6.0f) * t;
    }
    public static Vector<float> Invoke(Vector<float> x)
    {
        var t = x + new Vector<float>(3f);
        t = Vector.ConditionalSelect(Vector.GreaterThan(Vector<float>.Zero, t), Vector<float>.Zero, t);
        var six = new Vector<float>(6f);
        t = Vector.ConditionalSelect(Vector.LessThan(six, t), six, t);
        return x * new Vector<float>(1.0f / 6.0f) * t;
    }
}

public readonly struct EluOp : IUnaryOp<float>
{
    public static float Invoke(float x) => x < 0f ? MathUtil.Expm1(x) : x;
    public static Vector<float> Invoke(Vector<float> x) => throw new NotSupportedException();
    public static bool IsVectorizable => false;
}

public readonly struct GeluOp : IUnaryOp<float>
{
    // reference_ops::GeluTransform: 0.5 * x * erfc(-x / sqrt(2)) == 0.5 * x * (1 + erf(x / sqrt(2))).
    public static float Invoke(float x) => 0.5f * x * MathUtil.Erfc(x * (float)-0.70710678118654752440);
    public static Vector<float> Invoke(Vector<float> x)
    {
        var half = new Vector<float>(0.5f);
        return half * x * (Vector<float>.One + VectorMath.Erf(x * new Vector<float>(0.70710678118654752440f)));
    }
}

public readonly struct GeluApproxOp : IUnaryOp<float>
{
    private const float SqrtTwoOverPi = 0.7978845608028654f;
    public static float Invoke(float x) => 0.5f * x * (1f + MathF.Tanh(SqrtTwoOverPi * (x + 0.044715f * x * x * x)));
    public static Vector<float> Invoke(Vector<float> x)
    {
        var inner = new Vector<float>(SqrtTwoOverPi) * (x + new Vector<float>(0.044715f) * x * x * x);
        return new Vector<float>(0.5f) * x * (Vector<float>.One + VectorMath.Tanh(inner));
    }
}

/// <summary>
/// Exact mode: reference_ops::Gelu (approximate), the Eigen expression
/// <c>0.5 · x · (1 + (sqrt(2/π) · (x + 0.044715 · x.cube())).tanh())</c> as x86 builds evaluate it (cube = x·x·x, tanh
/// = ptanh_float, products and sums in the expression's order; every lane on its own).
/// </summary>
public readonly struct GeluApproxEigenOp : IUnaryOp<float>
{
    private const float SqrtTwoOverPi = (float)(1.12837916709551257390 * 0.70710678118654752440); // M_2_SQRTPI · M_SQRT1_2
    private const float C = 0.044715f;
    public static float Invoke(float x) => 0.5f * x * (1f + Internal.EigenMath.PTanh(SqrtTwoOverPi * (x + C * (x * x * x))));
    public static Vector<float> Invoke(Vector<float> x)
    {
        var inner = new Vector<float>(SqrtTwoOverPi) * (x + new Vector<float>(C) * (x * x * x));
        return new Vector<float>(0.5f) * x * (Vector<float>.One + Internal.EigenMath.PTanh(inner));
    }
}

internal sealed class LeakyReluOpData { public float Alpha; public QuantActivationsExtra.LeakyReluData? Quant; public byte[]? Lut; }

/// <summary>Port of tflite/kernels/activations.cc (float paths).</summary>
public static class ActivationsKernel
{
    private static TfLiteRegistration Make(KernelPrepareFn prepare, KernelInvokeFn eval, TfLiteInPlaceOp inplace = TfLiteInPlaceOp.None) =>
        new() { Prepare = prepare, Invoke = eval, InplaceOperator = inplace };

    /// <summary>Port of <c>GenericPrepare</c>.</summary>
    internal static TfLiteStatus GenericPrepare(TfLiteContext context, TfLiteNode node)
    {
        EnsureEq(NumInputs(node), 1);
        EnsureEq(NumOutputs(node), 1);
        var input = GetInput(context, node, 0);
        var output = GetOutput(context, node, 0);
        EnsureTypesEq(input.Type, output.Type);
        return context.ResizeTensor(output, CopyDims(input));
    }

    private static TfLiteStatus Unary<TOp>(TfLiteContext c, TfLiteNode n, string name) where TOp : IUnaryOp<float> =>
        Unary<TOp>(c, n, name, null);

    /// <summary>
    /// Float activation; by default through XNNPACK's micro-kernel (<paramref name="xnn"/>, see <see cref="XnnUnary"/>)
    /// when it has one for this ISA, as upstream's default CPU path delegates the op to XNNPACK. Exact mode keeps the
    /// builtin-kernel port.
    /// </summary>
    private static TfLiteStatus Unary<TOp>(TfLiteContext c, TfLiteNode n, string name, UnaryKernels.XnnKernel? xnn) where TOp : IUnaryOp<float>
    {
        var input = GetInput(c, n, 0);
        var output = GetOutput(c, n, 0);
        if (input.Type != TfLiteType.Float32) return UnsupportedType(input.Type, name);
        var x = input.AsReadOnlySpan<float>();
        var y = output.AsSpan<float>();
        if (xnn != null && !c.CpuBackendContext.ExactRequantization && xnn(x, y, c.CpuBackendContext)) return TfLiteStatus.Ok;
        Elementwise.Unary<float, TOp>(x, y, c.CpuBackendContext);
        return TfLiteStatus.Ok;
    }

    private static readonly UnaryKernels.XnnKernel XnnElu = (x, y, ctx) => XnnUnary.Elu(x, y, 1.0f, ctx);

    private sealed class ReluOpData { public QuantActivationsExtra.ReluData? Quant; public byte[]? Lut; }

    /// <summary>RELU family: float kernels, or QuantizedReluX for uint8 / int8 / int16.</summary>
    private static TfLiteRegistration MakeRelu(string name, float actMin, float actMax, KernelInvokeFn floatEval, TfLiteInPlaceOp inplace) => new()
    {
        Init = (c, n, b) => new ReluOpData(),
        Prepare = (c, n) =>
        {
            var s = GenericPrepare(c, n);
            var input = GetInput(c, n, 0);
            var d = (ReluOpData)n.UserData!;
            d.Quant = QuantActivationsExtra.IsQuantized(input.Type) ? QuantActivationsExtra.PrepareRelu(input, GetOutput(c, n, 0)) : null;
            d.Lut = d.Quant is { } q0
                ? QuantActivationsExtra.BuildLut(input, GetOutput(c, n, 0), (i, o) => QuantActivationsExtra.ReluX(q0, actMin, actMax, i, o))
                : null;
            return s;
        },
        Invoke = (c, n) =>
        {
            var rd = (ReluOpData)n.UserData!;
            if (rd.Lut != null)
            {
                QuantActivations.ApplyLut(rd.Lut, GetInput(c, n, 0), GetOutput(c, n, 0), c.CpuBackendContext);
                return TfLiteStatus.Ok;
            }
            if (rd.Quant is { } q)
            {
                QuantActivationsExtra.ReluX(q, actMin, actMax, GetInput(c, n, 0), GetOutput(c, n, 0));
                return TfLiteStatus.Ok;
            }
            return floatEval(c, n);
        },
        InplaceOperator = inplace,
    };

    public static TfLiteRegistration RegisterRelu() =>
        MakeRelu("RELU", 0f, float.PositiveInfinity, (c, n) => c.CpuBackendContext.ExactRequantization
            ? Unary<ReluOp>(c, n, "RELU") : Unary<XnnClampOp<Range0ToInf>>(c, n, "RELU"), TfLiteInPlaceOp.Input0Shared);
    public static TfLiteRegistration RegisterRelu6() =>
        MakeRelu("RELU6", 0f, 6f, (c, n) => c.CpuBackendContext.ExactRequantization
            ? Unary<ReluRangeOp<Range0To6>>(c, n, "RELU6") : Unary<XnnClampOp<Range0To6>>(c, n, "RELU6"), TfLiteInPlaceOp.Input0Shared);
    public static TfLiteRegistration RegisterReluN1To1() =>
        MakeRelu("RELU_N1_TO_1", -1f, 1f, (c, n) => c.CpuBackendContext.ExactRequantization
            ? Unary<ReluRangeOp<RangeN1To1>>(c, n, "RELU_N1_TO_1") : Unary<XnnClampOp<RangeN1To1>>(c, n, "RELU_N1_TO_1"), TfLiteInPlaceOp.None);
    public static TfLiteRegistration RegisterRelu0To1() =>
        MakeRelu("RELU_0_TO_1", 0f, 1f, (c, n) => Unary<ReluRangeOp<Range0To1>>(c, n, "RELU_0_TO_1"), TfLiteInPlaceOp.None);
    private sealed class LutData { public byte[]? Lut; public Int16Kernels.TanhLogisticData? Int16; }

    private static TfLiteRegistration MakeLut(string name, Func<float, float> transform, KernelInvokeFn floatEval) =>
        MakeLut(name, (_, _) => transform, floatEval);

    private static TfLiteRegistration MakeLut(string name, Func<TfLiteContext, TfLiteNode, Func<float, float>> transformFor, KernelInvokeFn floatEval) => new()
    {
        Init = (c, n, b) => new LutData(),
        Prepare = (c, n) =>
        {
            var s = GenericPrepare(c, n);
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            var d = (LutData)n.UserData!;
            d.Lut = null;
            d.Int16 = null;
            if (input.Type == TfLiteType.Int16 && name is "TANH" or "LOGISTIC")
                d.Int16 = Int16Kernels.PrepareTanhLogistic(input, output, tanh: name == "TANH");
            else if (QuantRange.IsQuantized8(input.Type))
            {
                if (name == "LOGISTIC") Ensure(output.Params.Scale == 1f / 256);
                // Port note: by default int8 / uint8 LOGISTIC / TANH and int8 ELU, which the XNNPACK delegate takes
                // (VisitUnaryNode), use XNNPACK's table (its reference kernels run on the 256 values).
                Func<float, float>? xnn = c.CpuBackendContext.ExactRequantization || input.Type != output.Type ? null : name switch
                {
                    "LOGISTIC" => QuantActivations.XnnSigmoid,
                    "TANH" => MathF.Tanh,
                    "ELU" when input.Type == TfLiteType.Int8 => QuantActivations.XnnElu,
                    _ => null,
                };
                d.Lut = xnn != null ? QuantActivations.PopulateXnnLut(input, output, xnn)
                    : QuantActivations.PopulateLut(input, output, transformFor(c, n));
            }
            return s;
        },
        Invoke = (c, n) =>
        {
            var d = (LutData)n.UserData!;
            if (d.Int16 != null)
            {
                Int16Kernels.TanhLogistic(d.Int16, GetInput(c, n, 0), GetOutput(c, n, 0), tanh: name == "TANH");
                return TfLiteStatus.Ok;
            }
            if (d.Lut != null)
            {
                QuantActivations.ApplyLut(d.Lut, GetInput(c, n, 0), GetOutput(c, n, 0), c.CpuBackendContext);
                return TfLiteStatus.Ok;
            }
            return floatEval(c, n);
        },
    };

    /// <summary>The 256-entry int8 / uint8 table of a prepared LUT activation node (LOGISTIC, TANH, ...), if any.</summary>
    internal static byte[]? Int8Lut(TfLiteNode n) => n.UserData is LutData { Int16: null, Lut: { } lut } ? lut : null;

    public static TfLiteRegistration RegisterLogistic() =>
        MakeLut("LOGISTIC", v => 1.0f / (1.0f + MathF.Exp(-v)), (c, n) =>
        {
            if (!c.CpuBackendContext.ExactRequantization) return Unary<LogisticOp>(c, n, "LOGISTIC", XnnUnary.Sigmoid);
            var input = GetInput(c, n, 0);
            if (input.Type != TfLiteType.Float32) return UnsupportedType(input.Type, "LOGISTIC");
            // optimized_ops::Logistic: Eigen scalar_logistic_op assigned over the whole tensor (one thread).
            unsafe { EigenMath.LogisticAssign((float*)input.Data, (float*)GetOutput(c, n, 0).Data, input.NumElements); }
            return TfLiteStatus.Ok;
        });
    private sealed class HardSwishOpData { public QuantActivationsExtra.HardSwishData? Quant; public byte[]? Lut; }

    public static TfLiteRegistration RegisterHardSwish() => new()
    {
        Init = (c, n, b) => new HardSwishOpData(),
        Prepare = (c, n) =>
        {
            var s = GenericPrepare(c, n);
            var output = GetOutput(c, n, 0);
            var hd = (HardSwishOpData)n.UserData!;
            hd.Quant = QuantRange.IsQuantized8(output.Type) ? QuantActivationsExtra.PrepareHardSwish(GetInput(c, n, 0), output) : null;
            hd.Lut = hd.Quant is { } q0
                ? QuantActivationsExtra.BuildLut(GetInput(c, n, 0), output, (i, o) => QuantActivationsExtra.HardSwish(q0, i, o)) : null;
            return s;
        },
        Invoke = (c, n) =>
        {
            if (((HardSwishOpData)n.UserData!).Lut is { } lut)
            {
                QuantActivations.ApplyLut(lut, GetInput(c, n, 0), GetOutput(c, n, 0), c.CpuBackendContext);
                return TfLiteStatus.Ok;
            }
            if (((HardSwishOpData)n.UserData!).Quant is { } q)
            {
                QuantActivationsExtra.HardSwish(q, GetInput(c, n, 0), GetOutput(c, n, 0));
                return TfLiteStatus.Ok;
            }
            if (c.CpuBackendContext.ExactRequantization && GetInput(c, n, 0).Type == TfLiteType.Float32)
            {
                // optimized_ops::HardSwish: the NEON loop over whole 4-lane packets, then the scalar tail.
                var x = GetInput(c, n, 0).AsReadOnlySpan<float>();
                var y = GetOutput(c, n, 0).AsSpan<float>();
                int body = x.Length & ~3;
                Elementwise.Unary<float, HardSwishNeonOp>(x[..body], y[..body], c.CpuBackendContext);
                for (int i = body; i < x.Length; i++) y[i] = HardSwishOp.Invoke(x[i]);
                return TfLiteStatus.Ok;
            }
            return Unary<HardSwishOp>(c, n, "HARD_SWISH", XnnUnary.HardSwish);
        },
    };

    // EluPrepare: int8 LUT of (x < 0 ? expm1(x) : x).
    public static TfLiteRegistration RegisterElu() =>
        MakeLut("ELU", v => v < 0f ? MathUtil.Expm1(v) : v, (c, n) => Unary<EluOp>(c, n, "ELU", XnnElu));

    public static TfLiteRegistration RegisterTanh() => MakeLut("TANH", MathF.Tanh, (c, n) =>
    {
        var input = GetInput(c, n, 0);
        var output = GetOutput(c, n, 0);
        if (input.Type != TfLiteType.Float32) return UnsupportedType(input.Type, "TANH");
        // Upstream's default CPU path runs float TANH through XNNPACK's rational 9/8 kernel; exact mode runs the
        // builtin kernel's optimized_ops::Tanh (Eigen's ptanh_float, one thread).
        if (c.CpuBackendContext.ExactRequantization)
        {
            unsafe { EigenMath.TanhAssign((float*)input.Data, (float*)output.Data, input.NumElements); }
        }
        else if (!XnnUnary.Tanh(input.AsReadOnlySpan<float>(), output.AsSpan<float>(), c.CpuBackendContext))
            TensorPrimitives.Tanh(input.AsReadOnlySpan<float>(), output.AsSpan<float>());
        return TfLiteStatus.Ok;
    });

    // GeluPrepare: uint8 / int8 LUT of GeluTransform{,Approximate}.
    public static TfLiteRegistration RegisterGelu() => MakeLut("GELU",
        (c, n) => ((TfLiteGeluParams)n.BuiltinData!).Approximate ? GeluApproxOp.Invoke : GeluOp.Invoke,
        (c, n) =>
        {
            var p = (TfLiteGeluParams)n.BuiltinData!;
            // XNNPACK: approximate -> xnn_unary_approxgelu, else xnn_unary_gelu.
            if (p.Approximate && c.CpuBackendContext.ExactRequantization) return Unary<GeluApproxEigenOp>(c, n, "GELU");
            if (!p.Approximate && c.CpuBackendContext.ExactRequantization)
            {
                // reference_ops::Gelu: Eigen's erfc expression (generic_fast_erfc, see EigenMath.GeluErfcAssign).
                var input = GetInput(c, n, 0);
                if (input.Type != TfLiteType.Float32) return UnsupportedType(input.Type, "GELU");
                unsafe { EigenMath.GeluErfcAssign((float*)input.Data, (float*)GetOutput(c, n, 0).Data, input.NumElements); }
                return TfLiteStatus.Ok;
            }
            return p.Approximate ? Unary<GeluApproxOp>(c, n, "GELU", XnnUnary.ApproxGelu) : Unary<GeluOp>(c, n, "GELU", XnnUnary.Gelu);
        });

    public static TfLiteRegistration RegisterLeakyRelu() => new()
    {
        Init = (c, n, b) => new LeakyReluOpData(),
        Prepare = (c, n) =>
        {
            var s = GenericPrepare(c, n);
            var input = GetInput(c, n, 0);
            var ld = (LeakyReluOpData)n.UserData!;
            ld.Quant = QuantActivationsExtra.IsQuantized(input.Type)
                ? QuantActivationsExtra.PrepareLeakyRelu(input, GetOutput(c, n, 0), ((TfLiteLeakyReluParams)n.BuiltinData!).Alpha) : null;
            ld.Lut = ld.Quant is { } q0
                ? QuantActivationsExtra.BuildLut(input, GetOutput(c, n, 0), (i, o) => QuantActivationsExtra.LeakyRelu(q0, i, o)) : null;
            // Default mode: the XNNPACK delegate's qs8 / qu8 leaky ReLU where it takes the node.
            if (ld.Quant != null && !c.CpuBackendContext.ExactRequantization &&
                QuantActivationsExtra.XnnLeakyReluLut(input, GetOutput(c, n, 0), ((TfLiteLeakyReluParams)n.BuiltinData!).Alpha) is { } xl)
                ld.Lut = xl;
            return s;
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            float alpha = ((TfLiteLeakyReluParams)n.BuiltinData!).Alpha;
            if (((LeakyReluOpData)n.UserData!).Lut is { } lut)
            {
                QuantActivations.ApplyLut(lut, input, output);
                return TfLiteStatus.Ok;
            }
            if (((LeakyReluOpData)n.UserData!).Quant is { } q)
            {
                QuantActivationsExtra.LeakyRelu(q, input, output);
                return TfLiteStatus.Ok;
            }
            if (input.Type != TfLiteType.Float32) return UnsupportedType(input.Type, "LEAKY_RELU");
            var i = input.AsReadOnlySpan<float>();
            var o = output.AsSpan<float>();
            // The XNNPACK delegate takes LEAKY_RELU only for a normal, non-zero alpha (x < 0 ? x * alpha : x).
            if (!c.CpuBackendContext.ExactRequantization && float.IsNormal(alpha)
                && XnnUnary.LeakyRelu(i, o, alpha, c.CpuBackendContext))
                return TfLiteStatus.Ok;
            for (int k = 0; k < i.Length; k++)
            {
                float v = i[k];
                o[k] = v > 0 ? v : v * alpha;
            }
            return TfLiteStatus.Ok;
        },
    };

    // ---- PRELU ----
    private sealed class PreluOpData { public bool RequiresBroadcast; public QuantActivationsExtra.PreluData? Quant; }

    public static TfLiteRegistration RegisterPrelu() => new()
    {
        Init = (c, n, b) => new PreluOpData(),
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var alpha = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            output.Type = input.Type;
            EnsureTypesEq(input.Type, alpha.Type);
            var data = (PreluOpData)n.UserData!;
            data.RequiresBroadcast = !HaveSameShapes(input, alpha);
            data.Quant = QuantActivationsExtra.IsQuantized(input.Type) ? QuantActivationsExtra.PreparePrelu(input, alpha, output) : null;
            return c.ResizeTensor(output, data.RequiresBroadcast ? CalculateShapeForBroadcast(input, alpha) : CopyDims(input));
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var alpha = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            if (((PreluOpData)n.UserData!).Quant is { } q)
            {
                QuantActivationsExtra.Prelu(q, input, alpha, output);
                return TfLiteStatus.Ok;
            }
            if (input.Type != TfLiteType.Float32) return UnsupportedType(input.Type, "PRELU");
            if (!c.CpuBackendContext.ExactRequantization)
            {
                using var ftz = XnnFpu.Enter();
                Elementwise.BroadcastBinary<float, XnnPreluOp>(input.Dims, input.AsReadOnlySpan<float>(), alpha.Dims,
                    alpha.AsReadOnlySpan<float>(), output.Dims, output.AsSpan<float>(), default, c.CpuBackendContext);
                return TfLiteStatus.Ok;
            }
            Elementwise.BroadcastBinary<float, PreluOp>(input.Dims, input.AsReadOnlySpan<float>(), alpha.Dims,
                alpha.AsReadOnlySpan<float>(), output.Dims, output.AsSpan<float>(), default, c.CpuBackendContext);
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>XNNPACK's f32 vprelu under FTZ + DAZ: avx512f multiplies the lanes with x &lt; 0 (a DAZ compare, so
    /// negative subnormals pass through unchanged); the avx / sse2 kernels select x * slope by the sign bit of x
    /// (blendv / an integer compare), so negative subnormals and -0 take the product.</summary>
    private readonly struct XnnPreluOp : IBinaryOp<float>
    {
        public static float Invoke(float x, float a)
        {
            bool neg = Simd512.IsSupported ? XnnDenormals.Daz(x) < 0f : BitConverter.SingleToInt32Bits(x) < 0;
            return neg ? XnnDenormals.Mul(x, a) : x;
        }
        public static Vector<float> Invoke(Vector<float> x, Vector<float> a)
        {
            Vector<int> neg = Simd512.IsSupported ? Vector.LessThan(XnnMaximumOp.DazV(x), Vector<float>.Zero)
                : Vector.LessThan(x.As<float, int>(), Vector<int>.Zero);
            return Vector.ConditionalSelect(neg, x * a, x);
        }
    }

    private readonly struct PreluOp : IBinaryOp<float>
    {
        public static float Invoke(float x, float a) => x >= 0f ? x : x * a;
        public static Vector<float> Invoke(Vector<float> x, Vector<float> a) =>
            Vector.ConditionalSelect(Vector.GreaterThanOrEqual(x, Vector<float>.Zero), x, x * a);
    }

    // ---- SOFTMAX / LOG_SOFTMAX ----
    private sealed class SoftmaxOpData { public QuantActivations.SoftmaxData? Quant; public Int16Kernels.SoftmaxData? Int16; }

    public static TfLiteRegistration RegisterSoftmax() => new()
    {
        Init = (c, n, b) => new SoftmaxOpData(),
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            EnsureTypesEq(input.Type, output.Type);
            Ensure(NumDimensions(input) >= 1);
            var d = (SoftmaxOpData)n.UserData!;
            d.Quant = QuantRange.IsQuantized8(input.Type)
                ? QuantActivations.PrepareSoftmax(input, output, ((TfLiteSoftmaxParams)n.BuiltinData!).Beta)
                : null;
            d.Int16 = input.Type == TfLiteType.Int16
                ? Int16Kernels.PrepareSoftmax(input, output, ((TfLiteSoftmaxParams)n.BuiltinData!).Beta)
                : null;
            return c.ResizeTensor(output, CopyDims(input));
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteSoftmaxParams)n.BuiltinData!;
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            if (((SoftmaxOpData)n.UserData!).Int16 is { } q16)
            {
                Int16Kernels.Softmax(q16, input, output);
                return TfLiteStatus.Ok;
            }
            if (((SoftmaxOpData)n.UserData!).Quant is { } q)
            {
                QuantActivations.Softmax(q, input, output);
                return TfLiteStatus.Ok;
            }
            if (input.Type != TfLiteType.Float32) return UnsupportedType(input.Type, "SOFTMAX");
            int depth = input.Dims[^1];
            int outer = depth == 0 ? 0 : (int)(input.NumElements / depth);
            // Port note: the XNNPACK delegate takes SOFTMAX only with beta == 1; by default that runs XNNPACK's softmax
            // operator arithmetic (exp by the rr2_p5 kernel, sum in its accumulation order, times 1 / sum).
            bool xnn = p.Beta == 1.0f && !c.CpuBackendContext.ExactRequantization && XnnUnary.SoftmaxSupported;
            SoftmaxFloat(input.AsReadOnlySpan<float>(), output.AsSpan<float>(), outer, depth, p.Beta, c.CpuBackendContext, xnn);
            return TfLiteStatus.Ok;
        },
    };

    private unsafe struct SoftmaxRowsTask : IRangeTask
    {
        public float beta;
        public int depth;
        public bool xnn, hw;
        public float* ip, op;
        public void Run(long start__, long end__) => Body((int)start__, (int)end__);

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private readonly void Body(int start, int end)
        {
            // Copy fields to locals so the JIT can enregister them (stores through pointers may alias `this`).
            var beta = this.beta;
            var depth = this.depth;
            var ip = this.ip;
            var op = this.op;
            if (xnn)
            {
                bool hw = this.hw;
                for (int b = start; b < end; b++) XnnUnary.SoftmaxRow(ip + (long)b * depth, op + (long)b * depth, depth, hw);
                return;
            }
            // Eigen (SoftmaxImpl) over the rows of this task as one contiguous block: (x - max) * beta, then exp
            // assigned with LinearVectorizedTraversal (pexp on the 16-byte aligned packets of the block, std::exp on
            // the head and the tail), then each row's Eigen sum, its inverse and a multiply.
            for (int b = start; b < end; b++)
            {
                var src = new ReadOnlySpan<float>(ip + (long)b * depth, depth);
                var dst = new Span<float>(op + (long)b * depth, depth);
                float max = TensorPrimitives.Max(src);
                TensorPrimitives.Subtract(src, max, dst);
                TensorPrimitives.Multiply(dst, beta, dst);
            }
            long size = (long)(end - start) * depth;
            float* blk = op + (long)start * depth;
            if (size > 0) EigenMath.ExpAssign(blk, size);
            for (int b = start; b < end; b++)
            {
                var dst = new Span<float>(op + (long)b * depth, depth);
                float scale = 1.0f / ReduceKernel.EigenSum(dst);
                TensorPrimitives.Multiply(dst, scale, dst);
            }
        }
    }

    /// <summary>One task of optimized_ops::Softmax's split: task t of n gets upstream's batch range.</summary>
    private unsafe struct SoftmaxSplitTask : IRangeTask
    {
        public SoftmaxRowsTask Rows;
        public int Outer, Tasks;
        public readonly void Run(long t0, long t1)
        {
            for (long t = t0; t < t1; t++)
            {
                // batch_end = batch_start + (batch_size - batch_start) / (capped_thread_count - i)
                int bs = 0, be = 0;
                for (int i = 0; i <= t; i++)
                {
                    bs = be;
                    be = bs + (Outer - bs) / (Tasks - i);
                }
                Rows.Run(bs, be);
            }
        }
    }

    /// <summary>Port of optimized_ops::SoftmaxImpl (float): exp((x - max) * beta) / sum.</summary>
    internal static unsafe void SoftmaxFloat(ReadOnlySpan<float> input, Span<float> output, int outer, int depth, float beta, CpuBackendContext ctx,
        bool xnn = false)
    {
        fixed (float* pi = input) fixed (float* po = output)
        {
            float* ip = pi, op = po;
            const int minBatchPerThread = 8;
            int threads = Math.Min(Math.Max(outer / minBatchPerThread, 1), ctx.EffectiveNumThreads);
            // XNNPACK's softmax runs under FTZ + DAZ: set them (also on the pool's workers) where MXCSR can be set.
            using var ftz = xnn && XnnFpu.Available ? XnnFpu.Enter() : default;
            var task = new SoftmaxRowsTask { beta = beta, depth = depth, ip = ip, op = op, xnn = xnn, hw = xnn && XnnFpu.Available };
            if (!xnn)
            {
                // Port note: the builtin kernel's rounding depends on its thread split (Eigen's aligned packets run
                // per task block), so the split is upstream's, whatever the size.
                if (threads <= 1) task.Run(0, outer);
                else
                {
                    var split = new SoftmaxSplitTask { Rows = task, Outer = outer, Tasks = threads };
                    ctx.ExecuteRanges(threads, threads, ref split);
                }
            }
            else if (threads <= 1 || (long)outer * depth < 4096) task.Run(0, outer);
            else ctx.ExecuteRanges(threads, outer, ref task);
        }
    }

    public static TfLiteRegistration RegisterLogSoftmax() => new()
    {
        Prepare = GenericPrepare,
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            if (input.Type != TfLiteType.Float32) return UnsupportedType(input.Type, "LOG_SOFTMAX");
            int depth = input.Dims[^1];
            int outer = depth == 0 ? 0 : (int)(input.NumElements / depth);
            var src = input.AsReadOnlySpan<float>();
            var dst = output.AsSpan<float>();
            for (int b = 0; b < outer; b++)
            {
                var s = src.Slice(b * depth, depth);
                var d = dst.Slice(b * depth, depth);
                // reference_ops::LogSoftmax (float)
                float max = TensorPrimitives.Max(s);
                float sum = 0f;
                for (int k = 0; k < depth; k++) sum += MathF.Exp(s[k] - max);
                float logSum = MathF.Log(sum);
                for (int k = 0; k < depth; k++) d[k] = s[k] - max - logSum;
            }
            return TfLiteStatus.Ok;
        },
    };
}
