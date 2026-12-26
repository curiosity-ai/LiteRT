// Quantized (uint8 / int8 / int16) activations from tflite/kernels/activations.cc:
// QuantizedReluX (reference_ops::ReluX), HardSwish (reference_ops::HardSwish, hard_swish.h),
// QuantizeLeakyRelu (reference_ops::QuantizeLeakyRelu), PRELU (reference_ops::BroadcastPrelu4DSlow).
using LiteRT.Runtime.Kernels.Internal;
using static LiteRT.Runtime.Kernels.KernelUtil;
using static LiteRT.Runtime.Kernels.Internal.QuantizationUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal static unsafe class QuantActivationsExtra
{
    /// <summary>
    /// Tabulates an elementwise 8-bit kernel: runs <paramref name="eval"/> once on all 256 input bytes,
    /// so the lookup gives exactly the reference kernel's results (Port note: upstream evaluates the
    /// fixed-point formula per element; the table is a performance-only change).
    /// </summary>
    public static byte[]? BuildLut(TfLiteTensor input, TfLiteTensor output, Action<TfLiteTensor, TfLiteTensor> eval)
    {
        if (!(input.Type is TfLiteType.Int8 or TfLiteType.UInt8) || output.Type != input.Type) return null;
        var lut = new byte[256];
        var inBytes = new byte[256];
        for (int i = 0; i < 256; i++) inBytes[i] = (byte)i;
        fixed (byte* ip = inBytes)
        fixed (byte* op = lut)
        {
            var ti = new TfLiteTensor { Type = input.Type, Dims = [256], Data = ip, Bytes = 256, Params = input.Params, Quantization = input.Quantization };
            var to = new TfLiteTensor { Type = output.Type, Dims = [256], Data = op, Bytes = 256, Params = output.Params, Quantization = output.Quantization };
            eval(ti, to);
        }
        return lut;
    }

    private static (int Min, int Max) TypeRange(TfLiteType t) => t switch
    {
        TfLiteType.Int8 => (sbyte.MinValue, sbyte.MaxValue),
        TfLiteType.UInt8 => (byte.MinValue, byte.MaxValue),
        TfLiteType.Int16 => (short.MinValue, short.MaxValue),
        _ => throw new TfLiteException($"Unsupported quantized type {t.GetName()}"),
    };

    public static bool IsQuantized(TfLiteType t) => t is TfLiteType.Int8 or TfLiteType.UInt8 or TfLiteType.Int16;

    // ------------------------------------------------------------------- RELU family
    public sealed class ReluData { public int Multiplier, Shift; }

    /// <summary>ReluPrepare (quantized part).</summary>
    public static ReluData PrepareRelu(TfLiteTensor input, TfLiteTensor output)
    {
        var d = new ReluData();
        QuantizeMultiplier((double)input.Params.Scale / output.Params.Scale, out d.Multiplier, out d.Shift);
        if (input.Type == TfLiteType.Int16)
        {
            EnsureEq(input.Params.ZeroPoint, 0);
            EnsureEq(output.Params.ZeroPoint, 0);
        }
        return d;
    }

    /// <summary>QuantizedReluX + reference_ops::ReluX(ReluParams).</summary>
    public static void ReluX(ReluData d, float actMin, float actMax, TfLiteTensor input, TfLiteTensor output)
    {
        var (tmin, tmax) = TypeRange(input.Type);
        int qmin = Math.Max(tmin, output.Params.ZeroPoint + (int)MathF.Round(actMin / output.Params.Scale, MidpointRounding.AwayFromZero));
        int qmax = float.IsPositiveInfinity(actMax) ? tmax
            : Math.Min(tmax, output.Params.ZeroPoint + (int)MathF.Round(actMax / output.Params.Scale, MidpointRounding.AwayFromZero));
        int inOff = input.Params.ZeroPoint, outOff = output.Params.ZeroPoint;
        long n = input.NumElements;
        for (long i = 0; i < n; i++)
        {
            int v = outOff + MultiplyByQuantizedMultiplier(QuantizeKernel.Load(input, i) - inOff, d.Multiplier, d.Shift);
            v = Math.Max(qmin, v);
            v = Math.Min(qmax, v);
            QuantizeKernel.Store(output, i, v);
        }
    }

    // ------------------------------------------------------------------- HARD_SWISH
    public sealed class HardSwishData
    {
        public int InputZeroPoint, OutputZeroPoint;
        public short OutputMultiplierFixedpointInt16, ReluishMultiplierFixedpointInt16;
        public int OutputMultiplierExponent, ReluishMultiplierExponent;
    }

    private static short DownScaleInt32ToInt16Multiplier(int m)
    {
        const int kRoundingOffset = 1 << 15;
        if (m >= int.MaxValue - kRoundingOffset) return short.MaxValue;
        return (short)((m + kRoundingOffset) >> 16);
    }

    /// <summary>HardSwishPrepare (uint8 / int8).</summary>
    public static HardSwishData PrepareHardSwish(TfLiteTensor input, TfLiteTensor output)
    {
        Ensure(input.Params.ZeroPoint >= short.MinValue && input.Params.ZeroPoint <= short.MaxValue);
        Ensure(output.Params.ZeroPoint >= short.MinValue && output.Params.ZeroPoint <= short.MaxValue);
        var d = new HardSwishData { InputZeroPoint = input.Params.ZeroPoint, OutputZeroPoint = output.Params.ZeroPoint };
        float inputScale = input.Params.Scale;
        float hiresInputScale = (1.0f / 128.0f) * inputScale;
        float reluishScale = 3.0f / 32768.0f;
        float outputScale = output.Params.Scale;
        float outputMultiplier = hiresInputScale / outputScale;
        QuantizeMultiplier(outputMultiplier, out int om32, out d.OutputMultiplierExponent);
        d.OutputMultiplierFixedpointInt16 = DownScaleInt32ToInt16Multiplier(om32);
        Ensure(d.OutputMultiplierExponent <= 0);
        float reluishMultiplier = hiresInputScale / reluishScale;
        QuantizeMultiplier(reluishMultiplier, out int rm32, out d.ReluishMultiplierExponent);
        d.ReluishMultiplierFixedpointInt16 = DownScaleInt32ToInt16Multiplier(rm32);
        return d;
    }

    private static short SaturatingLeftShift(short value, int amount)
    {
        long r = (long)value * (1 << amount);
        r = Math.Min(r, short.MaxValue);
        r = Math.Max(r, short.MinValue);
        return (short)r;
    }

    /// <summary>reference_ops::SaturatingDoublingHighMul (non-rounding, int16).</summary>
    private static short SaturatingDoublingHighMul(short a, short b)
    {
        bool overflow = a == b && a == short.MinValue;
        int ab = a * b;
        short high = (short)(ab / (1 << 15));
        return overflow ? short.MaxValue : high;
    }

    /// <summary>reference_ops::HardSwish (quantized).</summary>
    public static void HardSwish(HardSwishData d, TfLiteTensor input, TfLiteTensor output)
    {
        var (tmin, tmax) = TypeRange(input.Type);
        long n = input.NumElements;
        for (long i = 0; i < n; i++)
        {
            short inputValue = unchecked((short)(QuantizeKernel.Load(input, i) - d.InputZeroPoint));
            short hires = unchecked((short)(inputValue * (1 << 7)));
            short preshift = SaturatingRoundingDoublingHighMul(hires, d.OutputMultiplierFixedpointInt16);
            short reluish = hires;
            if (d.ReluishMultiplierExponent > 0) reluish = SaturatingLeftShift(reluish, d.ReluishMultiplierExponent - 1);
            reluish = SaturatingRoundingDoublingHighMul(reluish, d.ReluishMultiplierFixedpointInt16);
            if (d.ReluishMultiplierExponent > 0) reluish = SaturatingLeftShift(reluish, 1);
            if (d.ReluishMultiplierExponent < 0) reluish = RoundingDivideByPOT(reluish, -d.ReluishMultiplierExponent);
            reluish = unchecked((short)((reluish + (1 << 15)) >> 1));
            short preshiftOutput = SaturatingDoublingHighMul(reluish, preshift);
            short outputValue = RoundingDivideByPOT(preshiftOutput, -d.OutputMultiplierExponent);
            outputValue = unchecked((short)(outputValue + d.OutputZeroPoint));
            int v = Math.Min((int)outputValue, tmax);
            v = Math.Max(v, tmin);
            QuantizeKernel.Store(output, i, v);
        }
    }

    // ------------------------------------------------------------------- LEAKY_RELU
    public sealed class LeakyReluData { public int MultiplierAlpha, ShiftAlpha, MultiplierIdentity, ShiftIdentity; }

    public static LeakyReluData PrepareLeakyRelu(TfLiteTensor input, TfLiteTensor output, float alpha)
    {
        var d = new LeakyReluData();
        double alphaMultiplier = (double)input.Params.Scale * (double)alpha / (double)output.Params.Scale;
        QuantizeMultiplier(alphaMultiplier, out d.MultiplierAlpha, out d.ShiftAlpha);
        double identity = (double)input.Params.Scale / (double)output.Params.Scale;
        QuantizeMultiplier(identity, out d.MultiplierIdentity, out d.ShiftIdentity);
        if (input.Type == TfLiteType.Int16)
        {
            EnsureEq(input.Params.ZeroPoint, 0);
            EnsureEq(output.Params.ZeroPoint, 0);
        }
        return d;
    }

    /// <summary>
    /// XNNPACK's qs8 / qu8 leaky ReLU as a 256-entry table, or null where the XNNPACK delegate does not take the node
    /// (tflite/delegates/xnnpack/xnnpack_delegate.cc LEAKY_RELU checks: a normal non-zero alpha, input / output scale
    /// ratio in [2^-8, 128], ratio · alpha in [-127.99609375, 128] with magnitude at least 2^-8). Port of
    /// xnn_init_qs8_lrelu_scalar_params (multipliers lrintf(256 · s_in / s_out) and lrintf(256 · s_in / s_out · alpha))
    /// and the qs8 / qu8-vlrelu kernels (scalar-select and the x86 vpmulhrsw kernels compute the same value):
    /// y = clamp(((x − zp_in) · (x &gt; zp_in ? m_pos : m_neg) + 128) &gt;&gt; 8) + zp_out).
    /// </summary>
    public static byte[]? XnnLeakyReluLut(TfLiteTensor input, TfLiteTensor output, float alpha)
    {
        if (!(input.Type is TfLiteType.Int8 or TfLiteType.UInt8) || output.Type != input.Type) return null;
        if (!float.IsNormal(alpha)) return null;
        float inScale = input.Params.Scale, outScale = output.Params.Scale;
        if (!float.IsNormal(inScale) || !float.IsNormal(outScale)) return null;
        float positiveScale = inScale / outScale;
        if (positiveScale < 1.0f / 256.0f || positiveScale > 128.0f) return null;
        float negativeScale = positiveScale * alpha;
        if (negativeScale < -127.99609375f || negativeScale > 128.0f || MathF.Abs(negativeScale) < 1.0f / 256.0f) return null;
        int pos = (int)MathF.Round(256.0f * positiveScale, MidpointRounding.ToEven);
        int neg = (int)MathF.Round(256.0f * negativeScale, MidpointRounding.ToEven);
        int inZp = input.Params.ZeroPoint, outZp = output.Params.ZeroPoint;
        var (tmin, tmax) = TypeRange(input.Type);
        var lut = new byte[256];
        for (int b = 0; b < 256; b++)
        {
            int x = input.Type == TfLiteType.Int8 ? (sbyte)(byte)b : b;
            int acc = x - inZp;
            int v = ((acc * (acc > 0 ? pos : neg) + 128) >> 8) + outZp;
            lut[b] = (byte)Math.Min(tmax, Math.Max(tmin, v));
        }
        return lut;
    }

    /// <summary>reference_ops::QuantizeLeakyRelu.</summary>
    public static void LeakyRelu(LeakyReluData d, TfLiteTensor input, TfLiteTensor output)
    {
        var (tmin, tmax) = TypeRange(input.Type);
        bool negAlpha = d.MultiplierAlpha < 0;
        int safeAlpha = negAlpha ? -d.MultiplierAlpha : d.MultiplierAlpha;
        int inOff = input.Params.ZeroPoint, outOff = output.Params.ZeroPoint;
        long n = input.NumElements;
        for (long i = 0; i < n; i++)
        {
            int x = QuantizeKernel.Load(input, i) - inOff;
            int v = outOff;
            if (x >= 0) v += MultiplyByQuantizedMultiplier(x, d.MultiplierIdentity, d.ShiftIdentity);
            else
            {
                int s = MultiplyByQuantizedMultiplier(x, safeAlpha, d.ShiftAlpha);
                v += negAlpha ? -s : s;
            }
            QuantizeKernel.Store(output, i, Math.Min(tmax, Math.Max(tmin, v)));
        }
    }

    // ------------------------------------------------------------------- PRELU
    public sealed class PreluData { public int Multiplier1, Shift1, Multiplier2, Shift2; }

    public static PreluData PreparePrelu(TfLiteTensor input, TfLiteTensor alpha, TfLiteTensor output)
    {
        var d = new PreluData();
        QuantizeMultiplier((double)input.Params.Scale / (double)output.Params.Scale, out d.Multiplier1, out d.Shift1);
        QuantizeMultiplier((double)input.Params.Scale * (double)alpha.Params.Scale / (double)output.Params.Scale,
            out d.Multiplier2, out d.Shift2);
        return d;
    }

    /// <summary>reference_ops::BroadcastPrelu4DSlow / Prelu (quantized), with N-d broadcasting.</summary>
    public static void Prelu(PreluData d, TfLiteTensor input, TfLiteTensor alpha, TfLiteTensor output)
    {
        var (tmin, tmax) = TypeRange(input.Type);
        int inOff = -input.Params.ZeroPoint, aOff = -alpha.Params.ZeroPoint, outOff = output.Params.ZeroPoint;
        int rank = output.Dims.Length;
        Span<long> inS = stackalloc long[Math.Max(rank, 1)];
        Span<long> aS = stackalloc long[Math.Max(rank, 1)];
        BroadcastStridesFor(input.Dims, output.Dims, inS);
        BroadcastStridesFor(alpha.Dims, output.Dims, aS);
        Span<int> idx = stackalloc int[Math.Max(rank, 1)];
        long n = output.NumElements;
        long ii = 0, ai = 0;
        for (long o = 0; o < n; o++)
        {
            int x = inOff + QuantizeKernel.Load(input, ii);
            int v;
            if (x >= 0) v = MultiplyByQuantizedMultiplier(x, d.Multiplier1, d.Shift1);
            else
            {
                int a = aOff + QuantizeKernel.Load(alpha, ai);
                v = MultiplyByQuantizedMultiplier(x * a, d.Multiplier2, d.Shift2);
            }
            v += outOff;
            QuantizeKernel.Store(output, o, Math.Min(tmax, Math.Max(tmin, v)));
            for (int k = rank - 1; k >= 0; k--)
            {
                ii += inS[k];
                ai += aS[k];
                if (++idx[k] < output.Dims[k]) break;
                ii -= inS[k] * output.Dims[k];
                ai -= aS[k] * output.Dims[k];
                idx[k] = 0;
            }
        }
    }

    /// <summary>Element strides of <paramref name="dims"/> aligned to <paramref name="outDims"/> (0 on broadcast axes).</summary>
    private static void BroadcastStridesFor(int[] dims, int[] outDims, Span<long> s)
    {
        int rank = outDims.Length;
        long stride = 1;
        for (int k = rank - 1, j = dims.Length - 1; k >= 0; k--, j--)
        {
            int dim = j >= 0 ? dims[j] : 1;
            s[k] = dim == 1 ? 0 : stride;
            stride *= dim;
        }
    }
}
