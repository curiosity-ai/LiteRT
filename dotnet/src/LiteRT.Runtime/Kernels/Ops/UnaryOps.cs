// Ports of tflite/kernels/{elementwise,neg,exp,floor,ceil,round,sign}.cc (float / integer paths).
using System.Numerics;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public readonly struct AbsF : IUnaryOp<float> { public static float Invoke(float x) => MathF.Abs(x); public static Vector<float> Invoke(Vector<float> x) => Vector.Abs(x); }
public readonly struct AbsI : IUnaryOp<int> { public static int Invoke(int x) => x < 0 ? unchecked(-x) : x; public static Vector<int> Invoke(Vector<int> x) => Vector.Abs(x); }
public readonly struct NegOp<T> : IUnaryOp<T> where T : unmanaged, INumber<T> { public static T Invoke(T x) => -x; public static Vector<T> Invoke(Vector<T> x) => -x; }
public readonly struct ExpF : IUnaryOp<float> { public static float Invoke(float x) => MathF.Exp(x); public static Vector<float> Invoke(Vector<float> x) => Vector.Exp(x); }
public readonly struct LogF : IUnaryOp<float> { public static float Invoke(float x) => MathF.Log(x); public static Vector<float> Invoke(Vector<float> x) => Vector.Log(x); }
public readonly struct SqrtF : IUnaryOp<float> { public static float Invoke(float x) => MathF.Sqrt(x); public static Vector<float> Invoke(Vector<float> x) => Vector.SquareRoot(x); }
public readonly struct RsqrtF : IUnaryOp<float> { public static float Invoke(float x) => 1f / MathF.Sqrt(x); public static Vector<float> Invoke(Vector<float> x) => Vector<float>.One / Vector.SquareRoot(x); }
public readonly struct SquareF : IUnaryOp<float> { public static float Invoke(float x) => x * x; public static Vector<float> Invoke(Vector<float> x) => x * x; }
public readonly struct SinF : IUnaryOp<float> { public static float Invoke(float x) => MathF.Sin(x); public static Vector<float> Invoke(Vector<float> x) => Vector.Sin(x); }
public readonly struct CosF : IUnaryOp<float> { public static float Invoke(float x) => MathF.Cos(x); public static Vector<float> Invoke(Vector<float> x) => Vector.Cos(x); }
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

    private static TfLiteRegistration Float<TOp>(string name) where TOp : IUnaryOp<float> => new()
    {
        Prepare = Prepare,
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            if (input.Type != TfLiteType.Float32) return UnsupportedType(input.Type, name);
            Elementwise.Unary<float, TOp>(input.AsReadOnlySpan<float>(), output.AsSpan<float>(), c.CpuBackendContext);
            return TfLiteStatus.Ok;
        },
    };

    public static TfLiteRegistration RegisterExp() => Float<ExpF>("EXP");
    public static TfLiteRegistration RegisterLog() => Float<LogF>("LOG");
    public static TfLiteRegistration RegisterSqrt() => Float<SqrtF>("SQRT");
    private static sbyte RsqrtInt8(RsqrtData d, int raw)
    {
        const int kShift = 20;
        int value = raw - d.InputOffset;
        if (value <= 0) return sbyte.MaxValue; // value < 0 is rejected before lookup
        Internal.FixedPoint.GetInvSqrtQuantizedMultiplierExp(value, -1, out int invMult, out int invShift);
        int data = Internal.QuantizationUtil.MultiplyByQuantizedMultiplier(1, invMult, invShift + kShift);
        int outv = Internal.QuantizationUtil.MultiplyByQuantizedMultiplier(data, d.Multiplier, d.Shift - kShift) + d.OutputOffset;
        return (sbyte)Math.Min(Math.Max(outv, sbyte.MinValue), sbyte.MaxValue);
    }

    private sealed class RsqrtData { public int Multiplier, Shift, InputOffset, OutputOffset; public bool Quantized; public byte[] Lut = new byte[256]; }

    /// <summary>elementwise.cc RSQRT: float, or int8 via GetInvSqrtQuantizedMultiplierExp (RsqrtEvalQuantizedInt8).</summary>
    public static TfLiteRegistration RegisterRsqrt() => new()
    {
        Init = (c, n, b) => new RsqrtData(),
        Prepare = (c, n) =>
        {
            var s = Prepare(c, n);
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            var d = (RsqrtData)n.UserData!;
            d.Quantized = input.Type == TfLiteType.Int8;
            if (d.Quantized)
            {
                EnsureEq((int)input.Quantization.Type, (int)TfLiteQuantizationType.AffineQuantization);
                EnsureEq((int)output.Quantization.Type, (int)TfLiteQuantizationType.AffineQuantization);
                d.InputOffset = input.Quantization.Affine!.ZeroPoint[0];
                d.OutputOffset = output.Quantization.Affine!.ZeroPoint[0];
                float inScale = input.Quantization.Affine.Scale[0], outScale = output.Quantization.Affine.Scale[0];
                double scale = 1.0 / (Math.Sqrt((double)inScale) * (double)outScale);
                Internal.QuantizationUtil.QuantizeMultiplier(scale, out d.Multiplier, out d.Shift);
                // Tabulate RsqrtEvalQuantizedInt8's per-element function (inputs below the zero point are rejected in Eval).
                for (int raw = sbyte.MinValue; raw <= sbyte.MaxValue; raw++)
                    d.Lut[(byte)(sbyte)raw] = (byte)RsqrtInt8(d, raw);
            }
            return s;
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            var d = (RsqrtData)n.UserData!;
            if (!d.Quantized)
            {
                if (input.Type != TfLiteType.Float32) return UnsupportedType(input.Type, "RSQRT");
                Elementwise.Unary<float, RsqrtF>(input.AsReadOnlySpan<float>(), output.AsSpan<float>(), c.CpuBackendContext);
                return TfLiteStatus.Ok;
            }
            sbyte* src = (sbyte*)input.Data;
            long cnt = input.NumElements;
            sbyte minIn = sbyte.MaxValue;
            for (long i = 0; i < cnt; i++) if (src[i] < minIn) minIn = src[i];
            EnsureMsg(cnt == 0 || minIn >= d.InputOffset, "Rsqrt is only defined for positive values");
            QuantActivations.ApplyLut(d.Lut, input, output);
            return TfLiteStatus.Ok;
        },
    };
    public static TfLiteRegistration RegisterSquare() => Float<SquareF>("SQUARE");
    public static TfLiteRegistration RegisterSin() => Float<SinF>("SIN");
    public static TfLiteRegistration RegisterCos() => Float<CosF>("COS");
    public static TfLiteRegistration RegisterFloor() => Float<FloorF>("FLOOR");
    public static TfLiteRegistration RegisterCeil() => Float<CeilF>("CEIL");
    public static TfLiteRegistration RegisterRound() => Float<RoundF>("ROUND");

    public static TfLiteRegistration RegisterAbs() => new()
    {
        Prepare = Prepare,
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            switch (input.Type)
            {
                case TfLiteType.Float32: Elementwise.Unary<float, AbsF>(input.AsReadOnlySpan<float>(), output.AsSpan<float>()); break;
                case TfLiteType.Int32: Elementwise.Unary<int, AbsI>(input.AsReadOnlySpan<int>(), output.AsSpan<int>()); break;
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
