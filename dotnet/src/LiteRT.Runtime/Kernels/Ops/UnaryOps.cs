// Ports of tflite/kernels/{elementwise,neg,exp,floor,ceil,round,sign}.cc (float / integer paths).
using System.Numerics;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public readonly struct AbsF : IUnaryOp<float> { public static float Invoke(float x) => MathF.Abs(x); public static Vector<float> Invoke(Vector<float> x) => Vector.Abs(x); }
public readonly struct AbsI : IUnaryOp<int> { public static int Invoke(int x) => x < 0 ? unchecked(-x) : x; public static Vector<int> Invoke(Vector<int> x) => Vector.Abs(x); }
public readonly struct NegOp<T> : IUnaryOp<T> where T : unmanaged, INumber<T> { public static T Invoke(T x) => -x; public static Vector<T> Invoke(Vector<T> x) => -x; }
// Port note: the builtin kernels call std::exp / std::log / std::sin / std::cos per element; MathF maps to the same
// C library functions, while Vector.Exp / Log / Sin / Cos are approximations that differ by an ulp or more, so these
// stay scalar (exact mode; the default mode runs XNNPACK's kernels, see XnnUnary).
public readonly struct ExpF : IUnaryOp<float> { public static float Invoke(float x) => MathF.Exp(x); public static Vector<float> Invoke(Vector<float> x) => Vector.Exp(x); public static bool IsVectorizable => false; }
public readonly struct LogF : IUnaryOp<float> { public static float Invoke(float x) => MathF.Log(x); public static Vector<float> Invoke(Vector<float> x) => Vector.Log(x); public static bool IsVectorizable => false; }
public readonly struct SqrtF : IUnaryOp<float> { public static float Invoke(float x) => MathF.Sqrt(x); public static Vector<float> Invoke(Vector<float> x) => Vector.SquareRoot(x); }
public readonly struct RsqrtF : IUnaryOp<float> { public static float Invoke(float x) => 1f / MathF.Sqrt(x); public static Vector<float> Invoke(Vector<float> x) => Vector<float>.One / Vector.SquareRoot(x); }
public readonly struct SquareF : IUnaryOp<float> { public static float Invoke(float x) => x * x; public static Vector<float> Invoke(Vector<float> x) => x * x; }
public readonly struct SinF : IUnaryOp<float> { public static float Invoke(float x) => MathF.Sin(x); public static Vector<float> Invoke(Vector<float> x) => Vector.Sin(x); public static bool IsVectorizable => false; }
public readonly struct CosF : IUnaryOp<float> { public static float Invoke(float x) => MathF.Cos(x); public static Vector<float> Invoke(Vector<float> x) => Vector.Cos(x); public static bool IsVectorizable => false; }
public readonly struct FloorF : IUnaryOp<float> { public static float Invoke(float x) => MathF.Floor(x); public static Vector<float> Invoke(Vector<float> x) => Vector.Floor(x); }
public readonly struct CeilF : IUnaryOp<float> { public static float Invoke(float x) => MathF.Ceiling(x); public static Vector<float> Invoke(Vector<float> x) => Vector.Ceiling(x); }
public readonly struct RoundF : IUnaryOp<float>
{
    // reference_ops::RoundToNearest (round half to even).
    public static float Invoke(float value)
    {
        float floorVal = MathF.Floor(value);
        float diff = value - floorVal;
        if (diff < 0.5f || (diff == 0.5f && ((int)floorVal) % 2 == 0)) return floorVal;
        return floorVal + 1.0f;
    }
    public static Vector<float> Invoke(Vector<float> x) => throw new NotSupportedException();
    public static bool IsVectorizable => false;
}
// XNNPACK's kernels for the ops below as they run under DAZ (default mode; upstream delegates the ops to XNNPACK):
// a subnormal input reads as a signed zero. NEG is 0 - x there (vneg: +0 for +-0 and subnormals, NaN quieted), ROUND
// is roundps (ties to even, -0 for -0.5 < x < 0), SQUARE flushes a subnormal x * x (FTZ; x * x never rounds to
// FLT_MIN from below, so the flush is exact).
public readonly struct XnnNegF : IUnaryOp<float>
{
    public static float Invoke(float x) => 0f - XnnDenormals.Daz(x);
    public static Vector<float> Invoke(Vector<float> x) => Vector<float>.Zero - XnnMaximumOp.DazV(x);
}
public readonly struct XnnFloorF : IUnaryOp<float>
{
    public static float Invoke(float x) => MathF.Floor(XnnDenormals.Daz(x));
    public static Vector<float> Invoke(Vector<float> x) => Vector.Floor(XnnMaximumOp.DazV(x));
}
public readonly struct XnnCeilF : IUnaryOp<float>
{
    public static float Invoke(float x) => MathF.Ceiling(XnnDenormals.Daz(x));
    public static Vector<float> Invoke(Vector<float> x) => Vector.Ceiling(XnnMaximumOp.DazV(x));
}
public readonly struct XnnRoundF : IUnaryOp<float>
{
    public static float Invoke(float x) => MathF.Round(XnnDenormals.Daz(x), MidpointRounding.ToEven);
    public static Vector<float> Invoke(Vector<float> x) => Vector.Round(XnnMaximumOp.DazV(x));
}
public readonly struct XnnSquareF : IUnaryOp<float>
{
    public static float Invoke(float x) { float y = x * x; return y < XnnDenormals.FltMin ? 0f : y; }
    public static Vector<float> Invoke(Vector<float> x)
    {
        var y = x * x;
        return Vector.ConditionalSelect(Vector.LessThan(y, new Vector<float>(XnnDenormals.FltMin)), Vector<float>.Zero, y);
    }
}
public readonly struct SignOp<T> : IUnaryOp<T> where T : unmanaged, INumber<T>
{
    public static T Invoke(T x)
    {
        if (T.IsNaN(x)) return x;
        if (x > T.Zero) return T.One;
        if (x < T.Zero) return -T.One;
        return T.Zero;
    }
    public static Vector<T> Invoke(Vector<T> x) => throw new NotSupportedException();
    public static bool IsVectorizable => false;
}

/// <summary>Port of the elementwise unary kernels.</summary>
public static unsafe class UnaryKernels
{
    /// <summary>Port of elementwise.cc <c>GenericPrepare</c>.</summary>
    internal static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n)
    {
        EnsureEq(NumInputs(n), 1);
        EnsureEq(NumOutputs(n), 1);
        var input = GetInput(c, n, 0);
        var output = GetOutput(c, n, 0);
        EnsureTypesEq(input.Type, output.Type);
        return c.ResizeTensor(output, CopyDims(input));
    }

    /// <summary>An XNNPACK f32 unary kernel (<see cref="XnnUnary"/>); false when none applies on this machine.</summary>
    internal delegate bool XnnKernel(ReadOnlySpan<float> x, Span<float> y, CpuBackendContext? ctx);

    /// <summary>
    /// The float path: upstream's default CPU path delegates these ops to XNNPACK, so the default mode runs
    /// XNNPACK's micro-kernel (<paramref name="xnn"/>) when there is one for this ISA; exact mode (and machines
    /// without one) keep the builtin-kernel port.
    /// </summary>
    private static void FloatEval<TOp>(TfLiteContext c, TfLiteTensor input, TfLiteTensor output, XnnKernel? xnn) where TOp : IUnaryOp<float>
    {
        var x = input.AsReadOnlySpan<float>();
        var y = output.AsSpan<float>();
        if (xnn != null && !c.CpuBackendContext.ExactRequantization && xnn(x, y, c.CpuBackendContext)) return;
        Elementwise.Unary<float, TOp>(x, y, c.CpuBackendContext);
    }

    private static TfLiteRegistration Float<TOp>(string name, XnnKernel? xnn = null) where TOp : IUnaryOp<float> => new()
    {
        Prepare = Prepare,
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            if (input.Type != TfLiteType.Float32) return UnsupportedType(input.Type, name);
            FloatEval<TOp>(c, input, output, xnn);
            return TfLiteStatus.Ok;
        },
    };

    // Port note: EXP / LOG / SQRT / RSQRT / SIN / COS run XNNPACK's kernels by default (rational approximations,
    // rsqrt + Newton-Raphson for SQRT / RSQRT), see XnnUnary.
    public static TfLiteRegistration RegisterExp() => Float<ExpF>("EXP", XnnUnary.Exp);
    public static TfLiteRegistration RegisterLog() => Quantizable<LogF>(QuantUnary.Op.Log, "LOG", XnnUnary.Log);
    public static TfLiteRegistration RegisterSqrt() => Quantizable<SqrtF>(QuantUnary.Op.Sqrt, "SQRT", XnnUnary.Sqrt);

    /// <summary>A float kernel whose int8 / quantized int16 inputs go to <see cref="QuantUnary"/>.</summary>
    private static TfLiteRegistration Quantizable<TOp>(QuantUnary.Op op, string name, XnnKernel? xnn = null) where TOp : IUnaryOp<float> => new()
    {
        Init = (c, n, b) => new QuantUnary.Data(),
        Prepare = (c, n) => QuantUnary.Prepare(c, n, op),
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            if (input.Type != TfLiteType.Float32) return QuantUnary.Eval(c, n, op);
            FloatEval<TOp>(c, input, output, xnn);
            return TfLiteStatus.Ok;
        },
    };
    /// <summary>elementwise.cc RSQRT: float, int8 (GetInvSqrtQuantizedMultiplierExp) or int16 (LUT).</summary>
    public static TfLiteRegistration RegisterRsqrt() => Quantizable<RsqrtF>(QuantUnary.Op.Rsqrt, "RSQRT", XnnUnary.Rsqrt);

    public static TfLiteRegistration RegisterSquare() => Float<SquareF>("SQUARE", Xnn<XnnSquareF>);
    public static TfLiteRegistration RegisterSin() => Float<SinF>("SIN", XnnUnary.Sin);
    public static TfLiteRegistration RegisterCos() => Float<CosF>("COS", XnnUnary.Cos);
    public static TfLiteRegistration RegisterFloor() => Float<FloorF>("FLOOR", Xnn<XnnFloorF>);
    public static TfLiteRegistration RegisterCeil() => Float<CeilF>("CEIL", Xnn<XnnCeilF>);
    public static TfLiteRegistration RegisterRound() => Float<RoundF>("ROUND", Xnn<XnnRoundF>);

    private static bool Xnn<TOp>(ReadOnlySpan<float> x, Span<float> y, CpuBackendContext? ctx) where TOp : IUnaryOp<float>
    {
        Elementwise.Unary<float, TOp>(x, y, ctx);
        return true;
    }

    public static TfLiteRegistration RegisterAbs() => new()
    {
        Init = (c, n, b) => new QuantUnary.Data(),
        Prepare = (c, n) => QuantUnary.Prepare(c, n, QuantUnary.Op.Abs),
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            switch (input.Type)
            {
                case TfLiteType.Float32: Elementwise.Unary<float, AbsF>(input.AsReadOnlySpan<float>(), output.AsSpan<float>()); break;
                case TfLiteType.Int32: Elementwise.Unary<int, AbsI>(input.AsReadOnlySpan<int>(), output.AsSpan<int>()); break;
                case TfLiteType.Int8 or TfLiteType.Int16: return QuantUnary.Eval(c, n, QuantUnary.Op.Abs);
                default: return UnsupportedType(input.Type, "ABS");
            }
            return TfLiteStatus.Ok;
        },
    };

    public static TfLiteRegistration RegisterNeg() => new()
    {
        Prepare = Prepare,
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            switch (input.Type)
            {
                case TfLiteType.Float32 when !c.CpuBackendContext.ExactRequantization:
                    Elementwise.Unary<float, XnnNegF>(input.AsReadOnlySpan<float>(), output.AsSpan<float>(), c.CpuBackendContext); break;
                case TfLiteType.Float32: Elementwise.Unary<float, NegOp<float>>(input.AsReadOnlySpan<float>(), output.AsSpan<float>()); break;
                case TfLiteType.Int32: Elementwise.Unary<int, NegOp<int>>(input.AsReadOnlySpan<int>(), output.AsSpan<int>()); break;
                case TfLiteType.Int64: Elementwise.Unary<long, NegOp<long>>(input.AsReadOnlySpan<long>(), output.AsSpan<long>()); break;
                default: return UnsupportedType(input.Type, "NEG");
            }
            return TfLiteStatus.Ok;
        },
    };

    public static TfLiteRegistration RegisterSign() => new()
    {
        Prepare = Prepare,
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            switch (output.Type)
            {
                case TfLiteType.Float32: Elementwise.Unary<float, SignOp<float>>(input.AsReadOnlySpan<float>(), output.AsSpan<float>()); break;
                case TfLiteType.Float64: Elementwise.Unary<double, SignOp<double>>(input.AsReadOnlySpan<double>(), output.AsSpan<double>()); break;
                case TfLiteType.Int32: Elementwise.Unary<int, SignOp<int>>(input.AsReadOnlySpan<int>(), output.AsSpan<int>()); break;
                default: return UnsupportedType(output.Type, "SIGN");
            }
            return TfLiteStatus.Ok;
        },
    };

    public static TfLiteRegistration RegisterLogicalNot() => new()
    {
        Prepare = Prepare,
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            if (input.Type != TfLiteType.Bool) return UnsupportedType(input.Type, "LOGICAL_NOT");
            var i = input.AsReadOnlySpan<byte>();
            var o = output.AsSpan<byte>();
            for (int k = 0; k < i.Length; k++) o[k] = i[k] != 0 ? (byte)0 : (byte)1;
            return TfLiteStatus.Ok;
        },
    };
}
