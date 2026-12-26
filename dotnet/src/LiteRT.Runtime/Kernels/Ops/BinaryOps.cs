// Ports of tflite/kernels/{add,sub,mul,div,maximum_minimum,squared_difference,pow,floor_div,floor_mod}.cc
// (float32 / int32 / int64 paths; quantized paths are tracked in to-do.md).
using System.Numerics;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using LiteRT.Schema.Tflite;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

// ---- elementwise functors ----
public readonly struct AddOp<T> : IBinaryOp<T> where T : unmanaged, INumber<T>
{
    public static T Invoke(T a, T b) => a + b;
    public static Vector<T> Invoke(Vector<T> a, Vector<T> b) => a + b;
}
public readonly struct SubOp<T> : IBinaryOp<T> where T : unmanaged, INumber<T>
{
    public static T Invoke(T a, T b) => a - b;
    public static Vector<T> Invoke(Vector<T> a, Vector<T> b) => a - b;
}
public readonly struct MulOp<T> : IBinaryOp<T> where T : unmanaged, INumber<T>
{
    public static T Invoke(T a, T b) => a * b;
    public static Vector<T> Invoke(Vector<T> a, Vector<T> b) => a * b;
}
public readonly struct DivOp<T> : IBinaryOp<T> where T : unmanaged, INumber<T>
{
    public static T Invoke(T a, T b) => a / b;
    public static Vector<T> Invoke(Vector<T> a, Vector<T> b) => a / b;
    public static bool IsVectorizable => typeof(T) == typeof(float) || typeof(T) == typeof(double);
}
public readonly struct MaximumOp<T> : IBinaryOp<T> where T : unmanaged, INumber<T>
{
    public static T Invoke(T a, T b) => a > b ? a : b;
    public static Vector<T> Invoke(Vector<T> a, Vector<T> b) => Vector.ConditionalSelect(Vector.GreaterThan(a, b), a, b);
}
public readonly struct MinimumOp<T> : IBinaryOp<T> where T : unmanaged, INumber<T>
{
    public static T Invoke(T a, T b) => a < b ? a : b;
    public static Vector<T> Invoke(Vector<T> a, Vector<T> b) => Vector.ConditionalSelect(Vector.LessThan(a, b), a, b);
}
/// <summary>XNNPACK's f32 vmax / vmin: maxps / minps under DAZ (a subnormal operand reads as a signed zero, and the
/// result is that zero), emulated so the result does not depend on XnnFpu.</summary>
public readonly struct XnnMaximumOp : IBinaryOp<float>
{
    public static float Invoke(float a, float b) => XnnDenormals.MaxPs(a, b);
    public static Vector<float> Invoke(Vector<float> a, Vector<float> b)
    {
        a = DazV(a); b = DazV(b);
        return Vector.ConditionalSelect(Vector.GreaterThan(a, b), a, b);
    }
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    internal static Vector<float> DazV(Vector<float> x)
    {
        var bits = x.As<float, uint>();
        var tiny = Vector.LessThan(bits & new Vector<uint>(0x7FFFFFFF), new Vector<uint>(XnnDenormals.FltMinBits));
        return Vector.ConditionalSelect(tiny, bits & new Vector<uint>(0x80000000), bits).As<uint, float>();
    }
}
public readonly struct XnnMinimumOp : IBinaryOp<float>
{
    public static float Invoke(float a, float b) => XnnDenormals.MinPs(a, b);
    public static Vector<float> Invoke(Vector<float> a, Vector<float> b)
    {
        a = XnnMaximumOp.DazV(a); b = XnnMaximumOp.DazV(b);
        return Vector.ConditionalSelect(Vector.LessThan(a, b), a, b);
    }
}
public readonly struct SquaredDifferenceOp<T> : IBinaryOp<T> where T : unmanaged, INumber<T>
{
    public static T Invoke(T a, T b) { T d = a - b; return d * d; }
    public static Vector<T> Invoke(Vector<T> a, Vector<T> b) { var d = a - b; return d * d; }
}
public readonly struct PowFloatOp : IBinaryOp<float>
{
    public static float Invoke(float a, float b) => MathF.Pow(a, b);
    public static Vector<float> Invoke(Vector<float> a, Vector<float> b) => throw new NotSupportedException();
    public static bool IsVectorizable => false;
}
public readonly struct PowIntOp : IBinaryOp<int>
{
    /// <summary>Port of <c>IntegerPow</c>.</summary>
    public static int Invoke(int b, int e)
    {
        int result = 1;
        unchecked
        {
            while (e != 0)
            {
                if ((e & 1) != 0) result *= b;
                e >>= 1;
                b *= b;
            }
        }
        return result;
    }
    public static Vector<int> Invoke(Vector<int> a, Vector<int> b) => throw new NotSupportedException();
    public static bool IsVectorizable => false;
}
public readonly struct FloorDivOp<T> : IBinaryOp<T> where T : unmanaged, INumber<T>
{
    // reference_ops::FloorDiv: std::floor((double)a / (double)b) cast to T.
    public static T Invoke(T a, T b) => T.CreateTruncating(Math.Floor(double.CreateTruncating(a) / double.CreateTruncating(b)));
    public static Vector<T> Invoke(Vector<T> a, Vector<T> b) => throw new NotSupportedException();
    public static bool IsVectorizable => false;
}
public readonly struct FloorModOp<T> : IBinaryOp<T> where T : unmanaged, INumber<T>
{
    public static T Invoke(T a, T b)
    {
        T truncMod;
        if (typeof(T) == typeof(float)) truncMod = T.CreateTruncating(Fmod(float.CreateTruncating(a), float.CreateTruncating(b)));
        else truncMod = a % b;
        return (truncMod != T.Zero) && ((b < T.Zero) != (truncMod < T.Zero)) ? truncMod + b : truncMod;
    }
    private static float Fmod(float x, float y) => x % y; // C# % on floats is fmod
    public static Vector<T> Invoke(Vector<T> a, Vector<T> b) => throw new NotSupportedException();
    public static bool IsVectorizable => false;
}

internal sealed class BinaryOpData
{
    public bool RequiresBroadcast;
    public QuantArithParams? Quant;
}

/// <summary>Shared Prepare/Eval scaffolding for broadcasting binary kernels.</summary>
internal static class BinaryKernel
{
    public static object? Init(TfLiteContext c, TfLiteNode n, ReadOnlySpan<byte> b) => new BinaryOpData();

    /// <summary>Port of the common part of add.cc/sub.cc/mul.cc/... Prepare.</summary>
    public static TfLiteStatus PrepareBroadcast(TfLiteContext context, TfLiteNode node, bool outputTypeFromInput = true)
    {
        EnsureEq(NumInputs(node), 2);
        EnsureEq(NumOutputs(node), 1);
        var input1 = GetInput(context, node, 0);
        var input2 = GetInput(context, node, 1);
        var output = GetOutput(context, node, 0);
        EnsureTypesEq(input1.Type, input2.Type);
        if (outputTypeFromInput) output.Type = input2.Type;
        var data = (BinaryOpData)node.UserData!;
        data.RequiresBroadcast = !HaveSameShapes(input1, input2);
        int[] outSize = data.RequiresBroadcast ? CalculateShapeForBroadcast(input1, input2) : CopyDims(input1);
        return context.ResizeTensor(output, outSize);
    }

    public static void Run<T, TOp>(TfLiteContext context, TfLiteTensor in1, TfLiteTensor in2, TfLiteTensor output, Clamp<T> clamp)
        where T : unmanaged, INumber<T> where TOp : IBinaryOp<T>
    {
        Elementwise.BroadcastBinary<T, TOp>(in1.Dims, in1.AsReadOnlySpan<T>(), in2.Dims, in2.AsReadOnlySpan<T>(),
            output.Dims, output.AsSpan<T>(), clamp, context.CpuBackendContext);
    }

    /// <summary>Float ADD / SUB / MUL / DIV / SQUARED_DIFFERENCE / MAXIMUM / MINIMUM: outside exact mode upstream runs
    /// them through XNNPACK, whose operators run with FTZ + DAZ (XnnFpu); its elementwise kernels are single IEEE
    /// operations (squared difference: subtract, then multiply), so the builtin functors give its results then.</summary>
    public static void RunXnnFloat<TOp>(TfLiteContext context, TfLiteTensor in1, TfLiteTensor in2, TfLiteTensor output, Clamp<float> clamp)
        where TOp : IBinaryOp<float>
    {
        using var ftz = context.CpuBackendContext.ExactRequantization ? default : XnnFpu.Enter();
        Run<float, TOp>(context, in1, in2, output, clamp);
    }

    /// <summary>XNNPACK's binary-elementwise-nd.c runs its "ropc" kernel (b op a with b the vector) when input 1 is
    /// broadcast along the innermost non-unit output dimension; for MAXIMUM / MINIMUM that swaps maxps / minps's operands
    /// (which matters for two zeros, flushed subnormals included, and NaN).</summary>
    public static bool XnnFlipsOperands(TfLiteTensor in1, TfLiteTensor output)
    {
        int ro = output.Dims.Length, r1 = in1.Dims.Length;
        for (int j = ro - 1; j >= 0; j--)
        {
            if (output.Dims[j] == 1) continue;
            int i = j - (ro - r1);
            return i < 0 || in1.Dims[i] == 1;
        }
        return false;
    }

    public static Clamp<float> FloatClamp(TfLiteFusedActivation act, bool xnn = false)
    {
        if (act == TfLiteFusedActivation.None) return Clamp<float>.None;
        CalculateActivationRange(act, xnn, out float min, out float max);
        return new Clamp<float>(min, max);
    }

    public static Clamp<int> IntClamp(TfLiteFusedActivation act)
    {
        if (act == TfLiteFusedActivation.None) return Clamp<int>.None;
        CalculateActivationRange(act, out int min, out int max);
        return new Clamp<int>(min, max);
    }

    public static Clamp<long> LongClamp(TfLiteFusedActivation act)
    {
        if (act == TfLiteFusedActivation.None) return Clamp<long>.None;
        CalculateActivationRange(act, out long min, out long max);
        return new Clamp<long>(min, max);
    }

    public static TfLiteRegistration Make(KernelPrepareFn prepare, KernelInvokeFn eval, TfLiteInPlaceOp inplace = TfLiteInPlaceOp.None) =>
        new() { Init = Init, Prepare = prepare, Invoke = eval, InplaceOperator = inplace };

    /// <summary>Port of the "Division by 0" checks in floor_div.cc / floor_mod.cc.</summary>
    public static void CheckNoZeroDenominator<T>(TfLiteTensor t) where T : unmanaged, INumber<T>
    {
        foreach (var v in t.AsReadOnlySpan<T>())
            if (v == T.Zero) Fail("Division by 0");
    }
}

/// <summary>Port of tflite/kernels/add.cc.</summary>
public static class AddKernel
{
    public static TfLiteRegistration Register() => BinaryKernel.Make(Prepare, Eval,
        TfLiteInPlaceOp.Input0Shared | TfLiteInPlaceOp.Input1Shared);

    private static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n)
    {
        Ensure(n.BuiltinData is TfLiteAddParams);
        var s = BinaryKernel.PrepareBroadcast(c, n);
        var a = GetInput(c, n, 0); var b = GetInput(c, n, 1); var o = GetOutput(c, n, 0);
        var data = (BinaryOpData)n.UserData!;
        data.Quant = null;
        if (QuantRange.IsQuantized8(o.Type) || (o.Type == TfLiteType.Int16 && a.Quantization.Type != TfLiteQuantizationType.NoQuantization))
        {
            data.Quant = QuantArith.PrepareAddSub(a, b, o, ((TfLiteAddParams)n.BuiltinData!).Activation, ((TfLiteAddParams)n.BuiltinData!).PotScaleInt16);
            // Port note: default int8 / uint8 ADD uses XNNPACK's arithmetic (see InterpreterOptions.ExactRequantization).
            if (o.Type is TfLiteType.Int8 or TfLiteType.UInt8 && a.Type == o.Type && b.Type == o.Type && !c.CpuBackendContext.ExactRequantization &&
                QuantArith.TrySetXnnAdd(data.Quant, a, b, o, sub: false))
                XnnActivationRangeQuantized(((TfLiteAddParams)n.BuiltinData!).Activation, o, ref data.Quant.ActMin, ref data.Quant.ActMax);
        }
        return s;
    }

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n)
    {
        var p = (TfLiteAddParams)n.BuiltinData!;
        var a = GetInput(c, n, 0); var b = GetInput(c, n, 1); var o = GetOutput(c, n, 0);
        switch (o.Type)
        {
            case TfLiteType.Float32: BinaryKernel.RunXnnFloat<AddOp<float>>(c, a, b, o, BinaryKernel.FloatClamp(p.Activation, !c.CpuBackendContext.ExactRequantization)); break;
            case TfLiteType.Int32: BinaryKernel.Run<int, AddOp<int>>(c, a, b, o, BinaryKernel.IntClamp(p.Activation)); break;
            case TfLiteType.Int64: BinaryKernel.Run<long, AddOp<long>>(c, a, b, o, BinaryKernel.LongClamp(p.Activation)); break;
            case TfLiteType.Int8:
            case TfLiteType.UInt8:
                QuantArith.Eval(QuantArith.Op.Add, ((BinaryOpData)n.UserData!).Quant!, a, b, o, c.CpuBackendContext);
                break;
            case TfLiteType.Int16 when ((BinaryOpData)n.UserData!).Quant != null:
                QuantArith.Eval(QuantArith.Op.Add, ((BinaryOpData)n.UserData!).Quant!, a, b, o, c.CpuBackendContext);
                break;
            default: return UnsupportedType(o.Type, "ADD");
        }
        return TfLiteStatus.Ok;
    }
}

/// <summary>Port of tflite/kernels/sub.cc.</summary>
public static class SubKernel
{
    public static TfLiteRegistration Register() => BinaryKernel.Make(Prepare, Eval,
        TfLiteInPlaceOp.Input0Shared | TfLiteInPlaceOp.Input1Shared);

    private static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n)
    {
        Ensure(n.BuiltinData is TfLiteSubParams);
        var s = BinaryKernel.PrepareBroadcast(c, n);
        var a = GetInput(c, n, 0); var b = GetInput(c, n, 1); var o = GetOutput(c, n, 0);
        var data = (BinaryOpData)n.UserData!;
        data.Quant = null;
        if (QuantRange.IsQuantized8(o.Type) || (o.Type == TfLiteType.Int16 && a.Quantization.Type != TfLiteQuantizationType.NoQuantization))
        {
            data.Quant = QuantArith.PrepareAddSub(a, b, o, ((TfLiteSubParams)n.BuiltinData!).Activation, ((TfLiteSubParams)n.BuiltinData!).PotScaleInt16);
            // Port note: default int8 / uint8 SUB uses XNNPACK's arithmetic (see InterpreterOptions.ExactRequantization).
            if (o.Type is TfLiteType.Int8 or TfLiteType.UInt8 && a.Type == o.Type && b.Type == o.Type && !c.CpuBackendContext.ExactRequantization &&
                QuantArith.TrySetXnnAdd(data.Quant, a, b, o, sub: true))
                XnnActivationRangeQuantized(((TfLiteSubParams)n.BuiltinData!).Activation, o, ref data.Quant.ActMin, ref data.Quant.ActMax);
        }
        return s;
    }

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n)
    {
        var p = (TfLiteSubParams)n.BuiltinData!;
        var a = GetInput(c, n, 0); var b = GetInput(c, n, 1); var o = GetOutput(c, n, 0);
        switch (o.Type)
        {
            case TfLiteType.Float32: BinaryKernel.RunXnnFloat<SubOp<float>>(c, a, b, o, BinaryKernel.FloatClamp(p.Activation, !c.CpuBackendContext.ExactRequantization)); break;
            case TfLiteType.Int32: BinaryKernel.Run<int, SubOp<int>>(c, a, b, o, BinaryKernel.IntClamp(p.Activation)); break;
            case TfLiteType.Int64: BinaryKernel.Run<long, SubOp<long>>(c, a, b, o, BinaryKernel.LongClamp(p.Activation)); break;
            case TfLiteType.Int8:
            case TfLiteType.UInt8:
                QuantArith.Eval(QuantArith.Op.Sub, ((BinaryOpData)n.UserData!).Quant!, a, b, o, c.CpuBackendContext);
                break;
            case TfLiteType.Int16 when ((BinaryOpData)n.UserData!).Quant != null:
                QuantArith.Eval(QuantArith.Op.Sub, ((BinaryOpData)n.UserData!).Quant!, a, b, o, c.CpuBackendContext);
                break;
            default: return UnsupportedType(o.Type, "SUB");
        }
        return TfLiteStatus.Ok;
    }
}

/// <summary>Port of tflite/kernels/mul.cc.</summary>
public static class MulKernel
{
    public static TfLiteRegistration Register() => BinaryKernel.Make(Prepare, Eval,
        TfLiteInPlaceOp.Input0Shared | TfLiteInPlaceOp.Input1Shared);

    private static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n)
    {
        Ensure(n.BuiltinData is TfLiteMulParams);
        var s = BinaryKernel.PrepareBroadcast(c, n);
        var a = GetInput(c, n, 0); var b = GetInput(c, n, 1); var o = GetOutput(c, n, 0);
        var data = (BinaryOpData)n.UserData!;
        data.Quant = null;
        if (QuantRange.IsQuantized8(o.Type) || (o.Type == TfLiteType.Int16 && o.Quantization.Type != TfLiteQuantizationType.NoQuantization))
        {
            data.Quant = QuantArith.PrepareMul(a, b, o, ((TfLiteMulParams)n.BuiltinData!).Activation);
            // Port note: default int8 / uint8 MUL requantizes like XNNPACK (see InterpreterOptions.ExactRequantization).
            // uint8: XNNPACK's qu8-vmul, same scheme. The delegate takes MUL only for product-to-output scales in
            // [2^-16, 2^8) (CheckTensorsInputProductOutputScale).
            float productScale = a.Params.Scale * b.Params.Scale / o.Params.Scale;
            if (o.Type is TfLiteType.Int8 or TfLiteType.UInt8 && a.Type == o.Type && b.Type == o.Type && !c.CpuBackendContext.ExactRequantization &&
                productScale >= 1f / 65536 && productScale < 256f)
            {
                data.Quant.Fp32 = true;
                data.Quant.Fp32Scale = productScale;
                XnnActivationRangeQuantized(((TfLiteMulParams)n.BuiltinData!).Activation, o, ref data.Quant.ActMin, ref data.Quant.ActMax);
            }
        }
        return s;
    }

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n)
    {
        var p = (TfLiteMulParams)n.BuiltinData!;
        var a = GetInput(c, n, 0); var b = GetInput(c, n, 1); var o = GetOutput(c, n, 0);
        switch (o.Type)
        {
            case TfLiteType.Float32: BinaryKernel.RunXnnFloat<MulOp<float>>(c, a, b, o, BinaryKernel.FloatClamp(p.Activation, !c.CpuBackendContext.ExactRequantization)); break;
            case TfLiteType.Int32: BinaryKernel.Run<int, MulOp<int>>(c, a, b, o, BinaryKernel.IntClamp(p.Activation)); break;
            case TfLiteType.Int64: BinaryKernel.Run<long, MulOp<long>>(c, a, b, o, BinaryKernel.LongClamp(p.Activation)); break;
            case TfLiteType.Int8:
            case TfLiteType.UInt8:
                QuantArith.Eval(QuantArith.Op.Mul, ((BinaryOpData)n.UserData!).Quant!, a, b, o, c.CpuBackendContext);
                break;
            case TfLiteType.Int16 when ((BinaryOpData)n.UserData!).Quant != null:
                QuantArith.Eval(QuantArith.Op.Mul, ((BinaryOpData)n.UserData!).Quant!, a, b, o, c.CpuBackendContext);
                break;
            default: return UnsupportedType(o.Type, "MUL");
        }
        return TfLiteStatus.Ok;
    }
}

/// <summary>Port of tflite/kernels/div.cc.</summary>
public static class DivKernel
{
    public static TfLiteRegistration Register() => BinaryKernel.Make(Prepare, Eval,
        TfLiteInPlaceOp.Input0Shared | TfLiteInPlaceOp.Input1Shared);

    private static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n)
    {
        Ensure(n.BuiltinData is TfLiteDivParams);
        return BinaryKernel.PrepareBroadcast(c, n);
    }

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n)
    {
        var p = (TfLiteDivParams)n.BuiltinData!;
        var a = GetInput(c, n, 0); var b = GetInput(c, n, 1); var o = GetOutput(c, n, 0);
        switch (o.Type)
        {
            case TfLiteType.Float32: BinaryKernel.RunXnnFloat<DivOp<float>>(c, a, b, o, BinaryKernel.FloatClamp(p.Activation, !c.CpuBackendContext.ExactRequantization)); break;
            case TfLiteType.Int32:
                BinaryKernel.CheckNoZeroDenominator<int>(b);
                BinaryKernel.Run<int, DivOp<int>>(c, a, b, o, BinaryKernel.IntClamp(p.Activation));
                break;
            default: return UnsupportedType(o.Type, "DIV");
        }
        return TfLiteStatus.Ok;
    }
}

/// <summary>Port of tflite/kernels/maximum_minimum.cc.
/// Port note: outside exact mode a float MAXIMUM / MINIMUM with a static scalar operand runs as the clamp node
/// XNNPACK's subgraph turns it into (<see cref="XnnClamps.StaticScalarClamp"/>).</summary>
public static unsafe class MaximumMinimumKernel
{
    public static TfLiteRegistration RegisterMaximum() => BinaryKernel.Make(Prepare, EvalMax);
    public static TfLiteRegistration RegisterMinimum() => BinaryKernel.Make(Prepare, EvalMin);

    private static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n) => BinaryKernel.PrepareBroadcast(c, n);

    private static TfLiteStatus EvalMax(TfLiteContext c, TfLiteNode n)
    {
        var a = GetInput(c, n, 0); var b = GetInput(c, n, 1); var o = GetOutput(c, n, 0);
        switch (o.Type)
        {
            case TfLiteType.Float32:
                if (c.CpuBackendContext.ExactRequantization) BinaryKernel.Run<float, MaximumOp<float>>(c, a, b, o, default);
                else if (XnnClamps.StaticScalarClamp(a, b, true, out int side, out float lo, out float hi))
                    XnnClamps.Apply((float*)(side == 0 ? a : b).Data, (float*)o.Data, o.NumElements, lo, hi, c.CpuBackendContext);
                else if (BinaryKernel.XnnFlipsOperands(a, o)) BinaryKernel.RunXnnFloat<XnnMaximumOp>(c, b, a, o, default);
                else BinaryKernel.RunXnnFloat<XnnMaximumOp>(c, a, b, o, default);
                break;
            case TfLiteType.Int32: BinaryKernel.Run<int, MaximumOp<int>>(c, a, b, o, default); break;
            case TfLiteType.Int64: BinaryKernel.Run<long, MaximumOp<long>>(c, a, b, o, default); break;
            case TfLiteType.Int8: BinaryKernel.Run<sbyte, MaximumOp<sbyte>>(c, a, b, o, default); break;
            case TfLiteType.UInt8: BinaryKernel.Run<byte, MaximumOp<byte>>(c, a, b, o, default); break;
            case TfLiteType.Int16: BinaryKernel.Run<short, MaximumOp<short>>(c, a, b, o, default); break;
            default: return UnsupportedType(o.Type, "MAXIMUM");
        }
        return TfLiteStatus.Ok;
    }

    private static TfLiteStatus EvalMin(TfLiteContext c, TfLiteNode n)
    {
        var a = GetInput(c, n, 0); var b = GetInput(c, n, 1); var o = GetOutput(c, n, 0);
        switch (o.Type)
        {
            case TfLiteType.Float32:
                if (c.CpuBackendContext.ExactRequantization) BinaryKernel.Run<float, MinimumOp<float>>(c, a, b, o, default);
                else if (XnnClamps.StaticScalarClamp(a, b, false, out int side, out float lo, out float hi))
                    XnnClamps.Apply((float*)(side == 0 ? a : b).Data, (float*)o.Data, o.NumElements, lo, hi, c.CpuBackendContext);
                else if (BinaryKernel.XnnFlipsOperands(a, o)) BinaryKernel.RunXnnFloat<XnnMinimumOp>(c, b, a, o, default);
                else BinaryKernel.RunXnnFloat<XnnMinimumOp>(c, a, b, o, default);
                break;
            case TfLiteType.Int32: BinaryKernel.Run<int, MinimumOp<int>>(c, a, b, o, default); break;
            case TfLiteType.Int64: BinaryKernel.Run<long, MinimumOp<long>>(c, a, b, o, default); break;
            case TfLiteType.Int8: BinaryKernel.Run<sbyte, MinimumOp<sbyte>>(c, a, b, o, default); break;
            case TfLiteType.UInt8: BinaryKernel.Run<byte, MinimumOp<byte>>(c, a, b, o, default); break;
            case TfLiteType.Int16: BinaryKernel.Run<short, MinimumOp<short>>(c, a, b, o, default); break;
            default: return UnsupportedType(o.Type, "MINIMUM");
        }
        return TfLiteStatus.Ok;
    }
}

/// <summary>Port of tflite/kernels/squared_difference.cc (float32 / int32 / int8).</summary>
public static class SquaredDifferenceKernel
{
    public static TfLiteRegistration Register() => BinaryKernel.Make((c, n) =>
    {
        var s = BinaryKernel.PrepareBroadcast(c, n);
        var a = GetInput(c, n, 0); var b = GetInput(c, n, 1); var o = GetOutput(c, n, 0);
        ((BinaryOpData)n.UserData!).Quant = a.Type == TfLiteType.Int8 ? QuantArith.PrepareSquaredDifference(a, b, o) : null;
        return s;
    }, Eval);

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n)
    {
        var a = GetInput(c, n, 0); var b = GetInput(c, n, 1); var o = GetOutput(c, n, 0);
        switch (o.Type)
        {
            case TfLiteType.Float32: BinaryKernel.RunXnnFloat<SquaredDifferenceOp<float>>(c, a, b, o, default); break;
            case TfLiteType.Int32: BinaryKernel.Run<int, SquaredDifferenceOp<int>>(c, a, b, o, default); break;
            case TfLiteType.Int8: QuantArith.Eval(QuantArith.Op.SquaredDiff, ((BinaryOpData)n.UserData!).Quant!, a, b, o, c.CpuBackendContext); break;
            default: return UnsupportedType(o.Type, "SQUARED_DIFFERENCE");
        }
        return TfLiteStatus.Ok;
    }
}

/// <summary>Port of tflite/kernels/pow.cc.</summary>
public static class PowKernel
{
    public static TfLiteRegistration Register() => BinaryKernel.Make((c, n) => BinaryKernel.PrepareBroadcast(c, n), Eval);

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n)
    {
        var a = GetInput(c, n, 0); var b = GetInput(c, n, 1); var o = GetOutput(c, n, 0);
        switch (o.Type)
        {
            case TfLiteType.Float32: BinaryKernel.Run<float, PowFloatOp>(c, a, b, o, default); break;
            case TfLiteType.Int32:
                foreach (int v in b.AsReadOnlySpan<int>())
                    if (v < 0) Fail("POW does not support negative value for int32.");
                BinaryKernel.Run<int, PowIntOp>(c, a, b, o, default);
                break;
            default: return UnsupportedType(o.Type, "POW");
        }
        return TfLiteStatus.Ok;
    }
}

/// <summary>Port of tflite/kernels/floor_div.cc.</summary>
public static class FloorDivKernel
{
    public static TfLiteRegistration Register() => BinaryKernel.Make((c, n) => BinaryKernel.PrepareBroadcast(c, n), Eval);

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n)
    {
        var a = GetInput(c, n, 0); var b = GetInput(c, n, 1); var o = GetOutput(c, n, 0);
        switch (o.Type)
        {
            case TfLiteType.Float32: BinaryKernel.Run<float, FloorDivOp<float>>(c, a, b, o, default); break;
            case TfLiteType.Int32: BinaryKernel.CheckNoZeroDenominator<int>(b); BinaryKernel.Run<int, FloorDivOp<int>>(c, a, b, o, default); break;
            case TfLiteType.Int16: BinaryKernel.CheckNoZeroDenominator<short>(b); BinaryKernel.Run<short, FloorDivOp<short>>(c, a, b, o, default); break;
            case TfLiteType.Int8: BinaryKernel.CheckNoZeroDenominator<sbyte>(b); BinaryKernel.Run<sbyte, FloorDivOp<sbyte>>(c, a, b, o, default); break;
            default: return UnsupportedType(o.Type, "FLOOR_DIV");
        }
        return TfLiteStatus.Ok;
    }
}

/// <summary>Port of tflite/kernels/floor_mod.cc.</summary>
public static class FloorModKernel
{
    public static TfLiteRegistration Register() => BinaryKernel.Make((c, n) => BinaryKernel.PrepareBroadcast(c, n), Eval);

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n)
    {
        var a = GetInput(c, n, 0); var b = GetInput(c, n, 1); var o = GetOutput(c, n, 0);
        switch (o.Type)
        {
            case TfLiteType.Float32: BinaryKernel.Run<float, FloorModOp<float>>(c, a, b, o, default); break;
            case TfLiteType.Int32: BinaryKernel.CheckNoZeroDenominator<int>(b); BinaryKernel.Run<int, FloorModOp<int>>(c, a, b, o, default); break;
            case TfLiteType.Int64: BinaryKernel.CheckNoZeroDenominator<long>(b); BinaryKernel.Run<long, FloorModOp<long>>(c, a, b, o, default); break;
            case TfLiteType.Int16: BinaryKernel.CheckNoZeroDenominator<short>(b); BinaryKernel.Run<short, FloorModOp<short>>(c, a, b, o, default); break;
            case TfLiteType.Int8: BinaryKernel.CheckNoZeroDenominator<sbyte>(b); BinaryKernel.Run<sbyte, FloorModOp<sbyte>>(c, a, b, o, default); break;
            default: return UnsupportedType(o.Type, "FLOOR_MOD");
        }
        return TfLiteStatus.Ok;
    }
}
