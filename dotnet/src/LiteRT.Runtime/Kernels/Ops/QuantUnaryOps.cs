// Port of the quantized paths of tflite/kernels/elementwise.cc: GenericPrepare (int8, quantized int16),
// AbsEvalQuantized / AbsInt16EvalImpl, LogLUTPrepare + LogEval, SqrtEvalQuantized, RsqrtEvalQuantizedInt8 /
// RsqrtEvalQuantizedInt16, and the float LUTPopulate<int16_t> / LUTLookup they use
// (tflite/kernels/internal/common.h, reference_integer_ops::LookupTable).
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal static unsafe class QuantUnary
{
    public enum Op { Abs, Log, Sqrt, Rsqrt }

    public sealed class Data
    {
        public bool Quantized;
        public int InputOffset, OutputOffset, Multiplier, Shift;
        public bool NeedsRescale;
        public float InputScale, OutputScale;
        public byte[]? Lut8;
        public short[]? Lut16;
    }

    /// <summary>GenericPrepare (quantized part) for one op.</summary>
    public static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n, Op op)
    {
        var s = UnaryKernels.Prepare(c, n);
        if (s != TfLiteStatus.Ok) return s;
        var input = GetInput(c, n, 0);
        var output = GetOutput(c, n, 0);
        var d = (Data)n.UserData!;
        bool supported = op switch
        {
            Op.Abs => input.Type is TfLiteType.Float32 or TfLiteType.Int8 or TfLiteType.Int16 or TfLiteType.Int32,
            _ => input.Type is TfLiteType.Float32 or TfLiteType.Int8 or TfLiteType.Int16,
        };
        if (!supported) return UnsupportedType(input.Type, op.ToString().ToUpperInvariant());
        d.Quantized = input.Type == TfLiteType.Int8 ||
                      (input.Type == TfLiteType.Int16 && input.Quantization.Type != TfLiteQuantizationType.NoQuantization);
        if (!d.Quantized) return TfLiteStatus.Ok;
        EnsureEq((int)input.Quantization.Type, (int)TfLiteQuantizationType.AffineQuantization);
        EnsureEq((int)output.Quantization.Type, (int)TfLiteQuantizationType.AffineQuantization);
        var ip = input.Quantization.Affine;
        var op_ = output.Quantization.Affine;
        Ensure(ip != null && ip.Scale.Length > 0 && ip.ZeroPoint.Length > 0);
        Ensure(op_ != null && op_.Scale.Length > 0 && op_.ZeroPoint.Length > 0);
        d.InputOffset = ip!.ZeroPoint[0];
        d.OutputOffset = op_!.ZeroPoint[0];
        if (input.Type == TfLiteType.Int16)
        {
            EnsureEq(d.InputOffset, 0);
            EnsureEq(d.OutputOffset, 0);
        }
        float inScale = ip.Scale[0], outScale = op_.Scale[0];
        d.InputScale = inScale;
        d.OutputScale = outScale;
        d.NeedsRescale = inScale != outScale;
        bool i8 = input.Type == TfLiteType.Int8;
        switch (op)
        {
            case Op.Abs:
                if (d.NeedsRescale) QuantizationUtil.QuantizeMultiplier((double)inScale / (double)outScale, out d.Multiplier, out d.Shift);
                if (i8)
                {
                    d.Lut8 = new byte[256];
                    for (int v = sbyte.MinValue; v <= sbyte.MaxValue; v++) d.Lut8[(byte)(sbyte)v] = (byte)(sbyte)AbsQuantized(d, v, -128, 127);
                }
                break;
            case Op.Rsqrt:
                if (i8)
                {
                    QuantizationUtil.QuantizeMultiplier(1.0 / (Math.Sqrt((double)inScale) * (double)outScale), out d.Multiplier, out d.Shift);
                    d.Lut8 = new byte[256];
                    for (int v = sbyte.MinValue; v <= sbyte.MaxValue; v++) d.Lut8[(byte)(sbyte)v] = (byte)RsqrtInt8(d, v);
                }
                else
                {
                    float os = outScale;
                    d.Lut16 = new short[513];
                    LutPopulateInt16(inScale, d.InputOffset, outScale, d.OutputOffset,
                        v => v <= 0.0f ? short.MaxValue * os : 1.0f / MathF.Sqrt(v), d.Lut16);
                }
                break;
            case Op.Log:
            {
                // LogLUTPrepare
                float outputMin = ((i8 ? sbyte.MinValue : short.MinValue) - d.OutputOffset) * outScale;
                Func<float, float> f = v => v <= 0.0f ? outputMin : MathF.Log(v);
                if (i8) d.Lut8 = QuantActivations.PopulateLut(input, output, f);
                else
                {
                    d.Lut16 = new short[513];
                    LutPopulateInt16(inScale, d.InputOffset, outScale, d.OutputOffset, f, d.Lut16);
                }
                break;
            }
            case Op.Sqrt:
                if (i8)
                {
                    d.Lut8 = new byte[256];
                    for (int v = sbyte.MinValue; v <= sbyte.MaxValue; v++) d.Lut8[(byte)(sbyte)v] = (byte)(sbyte)SqrtQuantized(d, v, -128, 127);
                }
                break;
        }
        return TfLiteStatus.Ok;
    }

    /// <summary>RsqrtEvalQuantizedInt8's per-element function (inputs below the zero point are rejected in Eval).</summary>
    private static sbyte RsqrtInt8(Data d, int raw)
    {
        const int kShift = 20;
        int value = raw - d.InputOffset;
        if (value <= 0) return sbyte.MaxValue;
        FixedPoint.GetInvSqrtQuantizedMultiplierExp(value, -1, out int invMult, out int invShift);
        int data = QuantizationUtil.MultiplyByQuantizedMultiplier(1, invMult, invShift + kShift);
        int o = QuantizationUtil.MultiplyByQuantizedMultiplier(data, d.Multiplier, d.Shift - kShift) + d.OutputOffset;
        return (sbyte)Math.Min(Math.Max(o, sbyte.MinValue), sbyte.MaxValue);
    }

    private static int AbsQuantized(Data d, int i, int kMin, int kMax)
    {
        int value = Math.Abs(i - d.InputOffset);
        if (!d.NeedsRescale) return Math.Min(Math.Max(value + d.OutputOffset, kMin), kMax);
        int o = QuantizationUtil.MultiplyByQuantizedMultiplier(value, d.Multiplier, d.Shift) + d.OutputOffset;
        return Math.Min(Math.Max(o, kMin), kMax);
    }

    /// <summary>SqrtEvalQuantized's per-element function (negative inputs are rejected by the caller).</summary>
    private static int SqrtQuantized(Data d, int i, int kMin, int kMax)
    {
        float dq = d.InputScale * (i - d.InputOffset);
        float f = MathF.Sqrt(dq);
        int q = (int)(f / d.OutputScale) + d.OutputOffset;
        return Math.Min(Math.Max(q, kMin), kMax);
    }

    public static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n, Op op)
    {
        var input = GetInput(c, n, 0);
        var output = GetOutput(c, n, 0);
        var d = (Data)n.UserData!;
        long count = input.NumElements;
        if (input.Type == TfLiteType.Int8)
        {
            sbyte* src = (sbyte*)input.Data;
            if (op is Op.Sqrt)
            {
                for (long i = 0; i < count; i++)
                    EnsureMsg(d.InputScale * (src[i] - d.InputOffset) >= 0.0f, "Sqrt is only defined for non-negative values");
            }
            else if (op is Op.Rsqrt)
            {
                for (long i = 0; i < count; i++) EnsureMsg(src[i] >= d.InputOffset, "Rsqrt is only defined for positive values");
            }
            QuantActivations.ApplyLut(d.Lut8!, input, output);
            return TfLiteStatus.Ok;
        }
        // int16
        short* x = (short*)input.Data, y = (short*)output.Data;
        if (!d.Quantized)
        {
            // AbsInt16EvalImpl
            for (long i = 0; i < count; i++) y[i] = unchecked((short)Math.Abs((int)x[i]));
            return TfLiteStatus.Ok;
        }
        switch (op)
        {
            case Op.Abs:
                for (long i = 0; i < count; i++) y[i] = (short)AbsQuantized(d, x[i], short.MinValue, short.MaxValue);
                break;
            case Op.Sqrt:
                for (long i = 0; i < count; i++)
                {
                    EnsureMsg(d.InputScale * (x[i] - d.InputOffset) >= 0.0f, "Sqrt is only defined for non-negative values");
                    y[i] = (short)SqrtQuantized(d, x[i], short.MinValue, short.MaxValue);
                }
                break;
            case Op.Rsqrt:
                for (long i = 0; i < count; i++) EnsureMsg(x[i] >= d.InputOffset, "Rsqrt is only defined for positive values");
                LookupTable(x, count, d.Lut16!, y);
                break;
            case Op.Log:
                LookupTable(x, count, d.Lut16!, y);
                break;
        }
        return TfLiteStatus.Ok;
    }

    /// <summary>reference_integer_ops::LookupTable (int16, LUTLookup with interpolation).</summary>
    public static void LookupTable(short* input, long count, short[] lut, short* output)
    {
        fixed (short* t = lut)
            for (long i = 0; i < count; i++)
            {
                short value = input[i];
                int index = (ushort)(256 + (value >> 7));
                int offset = value & 0x7f;
                int baseV = t[index];
                int slope = t[index + 1] - t[index];
                int delta = (slope * offset + 64) >> 7;
                output[i] = unchecked((short)(baseV + delta));
            }
    }

    /// <summary>detail::LUTPopulateInt16&lt;float&gt; (internal/common.h).</summary>
    public static void LutPopulateInt16(float inputScale, int inputZeroPoint, float outputScale, int outputZeroPoint,
        Func<float, float> transform, short[] lut)
    {
        static float Round(float v) => MathF.Round(v, MidpointRounding.AwayFromZero);
        float inputMin = inputScale * (short.MinValue - inputZeroPoint);
        float inputMax = inputScale * (short.MaxValue - inputZeroPoint);
        float outputMin = outputScale * (short.MinValue - outputZeroPoint);
        float outputMax = outputScale * (short.MaxValue - outputZeroPoint);
        const int nbSteps = 512;
        float step = (inputMax - inputMin) / nbSteps;
        float halfStep = step / 2;
        float outputScalingInv = (float)(short.MaxValue - short.MinValue + 1) / (outputMax - outputMin);
        float tableMin = short.MinValue, tableMax = short.MaxValue;
        for (int i = 0; i < nbSteps; i++)
        {
            float val = transform(inputMin + i * step);
            float valMidpoint = transform(inputMin + i * step + halfStep);
            float valNext = transform(inputMin + (i + 1) * step);
            float sampleVal = Round(val * outputScalingInv);
            float midpointInterpVal = Round((valNext * outputScalingInv + Round(val * outputScalingInv)) / 2);
            float midpointVal = Round(valMidpoint * outputScalingInv);
            float midpointErr = midpointInterpVal - midpointVal;
            float bias = Round(midpointErr / 2);
            lut[i] = (short)Math.Min(Math.Max(sampleVal - bias, tableMin), tableMax);
        }
        lut[nbSteps] = (short)Math.Min(Math.Max(Round(transform(inputMax) * outputScalingInv), tableMin), tableMax);
    }
}
