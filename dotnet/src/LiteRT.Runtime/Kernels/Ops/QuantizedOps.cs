// Quantized (int8 / uint8) kernel paths. Each follows the arithmetic of the upstream reference
// kernel named in its comment so outputs are bit-exact with tflite's BUILTIN_REF resolver:
//   quantize.cc / dequantize.cc           reference_ops::AffineQuantize / Requantize / Dequantize
//   add.cc / sub.cc / mul.cc              reference_integer_ops::Add/Sub/Mul (+ broadcast variants)
//   fully_connected.cc / conv.cc          reference_integer_ops::FullyConnected(PerChannel) / ConvPerChannel
//   depthwise_conv.cc                     reference_integer_ops::DepthwiseConvPerChannel
//   pooling.cc                            reference_integer_ops::AveragePool / MaxPool
//   activations.cc                        reference_ops::Softmax (gemmlowp), LUT logistic / tanh
//   reduce.cc                             reference_ops::QuantizedMeanOrSum
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.Internal.QuantizationUtil;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal static class QuantRange
{
    public static (int min, int max) Of(TfLiteType t) => t switch
    {
        TfLiteType.Int8 => (sbyte.MinValue, sbyte.MaxValue),
        TfLiteType.UInt8 => (byte.MinValue, byte.MaxValue),
        TfLiteType.Int16 => (short.MinValue, short.MaxValue),
        TfLiteType.Int32 => (int.MinValue, int.MaxValue),
        _ => throw new TfLiteException($"Not a quantized type: {t.GetName()}"),
    };

    public static bool IsQuantized8(TfLiteType t) => t is TfLiteType.Int8 or TfLiteType.UInt8;
}

/// <summary>Native scratch buffer owned by an op (allocated in Prepare, reused across invokes).</summary>
internal sealed unsafe class NativeScratch : IDisposable
{
    public byte* Ptr;
    public long Size;
    public byte* Ensure(long size)
    {
        if (size > Size)
        {
            if (Ptr != null) NativeMemory.AlignedFree(Ptr);
            Ptr = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(size, 64), 64);
            Size = size;
        }
        return Ptr;
    }
    public void Dispose()
    {
        if (Ptr != null) NativeMemory.AlignedFree(Ptr);
        Ptr = null;
        Size = 0;
    }
    ~NativeScratch() => Dispose();
}

// ------------------------------------------------------------------- QUANTIZE / DEQUANTIZE
public static unsafe class QuantizeKernel
{
    private sealed class OpData
    {
        public int Multiplier, Shift;
        /// <summary>Default mode, int8 -> int8 / uint8 -> uint8 the XNNPACK delegate takes: qs8 / qu8 vcvt parameters.</summary>
        public bool Xnn;
        public int XnnMultiplier, XnnShift, XnnBias;
        /// <summary>Float input, per-tensor int8 / uint8 output, default mode: XNNPACK's convert (<see cref="XnnConvert"/>).</summary>
        public bool XnnF32;
        /// <summary>Float16 input (widened by HalfDispatch), per-tensor int8 / uint8 output, default mode: XNNPACK's
        /// f16 -> qs8 / qu8 convert (<see cref="XnnConvert.QuantizeHalf"/>).</summary>
        public bool XnnF16;
        /// <summary>Default mode, other int8 / uint8 -> int8 / uint8 requantizations: optimized_ops::Requantize, whose
        /// NEON loop (NEON_2_SSE on x86) does the first size / 16 · 16 values.</summary>
        public bool Neon;
    }

    /// <summary>
    /// The XNNPACK delegate's conditions for a requantizing QUANTIZE (VisitUnaryNode): int8 -> int8 or uint8 -> uint8,
    /// per-tensor quantization on both sides (CheckTensorFloatOrQUInt8Type), and input_scale / output_scale (in float)
    /// within [2^-8, 2^7]; it becomes xnn_unary_convert, the qs8 / qu8 vcvt micro-kernel.
    /// </summary>
    internal static bool XnnTakesRequantize(TfLiteTensor input, TfLiteTensor output)
    {
        if (input.Type != output.Type || input.Type is not (TfLiteType.Int8 or TfLiteType.UInt8)) return false;
        if (input.Quantization.Affine is not { Scale.Length: 1, QuantizedDimension: 0 } ia ||
            output.Quantization.Affine is not { Scale.Length: 1, QuantizedDimension: 0 } oa) return false;
        if (input.Type == TfLiteType.UInt8 && (ia.ZeroPoint.Length != 1 || oa.ZeroPoint.Length != 1)) return false;
        float ratio = input.Params.Scale / output.Params.Scale;
        return ratio >= 1.0f / 256.0f && ratio <= 128.0f;
    }

    /// <summary>
    /// xnn_init_qs8_cvt_scalar_params / xnn_init_qu8_cvt_scalar_params: a 16-bit multiplier with up to 7 bits of
    /// pre-shift for s_in / s_out; the micro-kernels compute <c>asr(bias + x · (multiplier &lt;&lt; shift), 15)</c>
    /// with <c>bias = (zp_out &lt;&lt; 15) − (multiplier &lt;&lt; shift) · zp_in + 0x4000</c>, clamped to the type.
    /// </summary>
    internal static void XnnCvtParams(float ratio, int inputZeroPoint, int outputZeroPoint, out int multiplier16, out int shift,
        out int bias)
    {
        uint bits = BitConverter.SingleToUInt32Bits(ratio);
        int exponent = (int)(bits >> 23) - 127;
        shift = Math.Min(Math.Max(exponent + 1, 0), 7);
        int m = (int)MathF.Round(BitConverter.UInt32BitsToSingle(bits + ((uint)(15 - shift) << 23)), MidpointRounding.ToEven);
        if (m == 32768)
        {
            if (shift < 7) { m = 16384; shift++; }
            else m = 32767;
        }
        multiplier16 = m;
        bias = unchecked((int)((uint)outputZeroPoint << 15) - (m << shift) * inputZeroPoint + 0x4000);
    }

    /// <summary>
    /// The qs8 / qu8 vcvt micro-kernel: out = clamp(asr(bias + x · (multiplier &lt;&lt; shift), 15)). The SIMD loops are
    /// the AVX2 kernel's int16 form, the same integers: ((zp_in − x) &lt;&lt; shift) times −multiplier with vpmulhrsw
    /// ((p + 2^14) &gt;&gt; 15; |zp_in − x| · 2^shift &lt; 2^15), plus zp_out (saturating), narrowed with saturation.
    /// </summary>
    internal static void XnnRequantize(CpuBackendContext ctx, TfLiteTensor input, TfLiteTensor output, long count, int multiplier16,
        int shift, int bias)
    {
        var task = new XnnRequantizeTask
        {
            X = input.Data, Y = output.Data, Signed = input.Type == TfLiteType.Int8, Multiplier16 = multiplier16, Shift = shift,
            Bias = bias, ZpIn = (short)input.Params.ZeroPoint, ZpOut = (short)output.Params.ZeroPoint,
        };
        // Chunks of 64 elements, at least 16 KiB per task.
        long chunks = (count + 63) / 64;
        int tasks = (int)Math.Min(ctx.EffectiveNumThreads, Math.Max(1, count / 16384));
        if (tasks <= 1) XnnRequantizeRange(in task, 0, count);
        else
        {
            task.Count = count;
            ctx.ExecuteRanges(tasks, chunks, ref task);
        }
    }

    private struct XnnRequantizeTask : IRangeTask
    {
        public byte* X, Y;
        public bool Signed;
        public int Multiplier16, Shift, Bias;
        public short ZpIn, ZpOut;
        public long Count;
        public void Run(long start, long end) => XnnRequantizeRange(in this, start * 64, Math.Min(end * 64, Count));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void XnnRequantizeRange(in XnnRequantizeTask t, long start, long end)
    {
        bool signed = t.Signed;
        int lo = signed ? -128 : 0, hi = signed ? 127 : 255;
        int multiplier16 = t.Multiplier16, shift = t.Shift, bias = t.Bias;
        int multiplier = multiplier16 << shift;
        byte* x = t.X + start, y = t.Y + start;
        long count = end - start;
        short zpIn = t.ZpIn, zpOut = t.ZpOut;
        long i = 0;
        var vsh = Vector128.CreateScalar((long)shift).AsInt16();
        if (Avx512BW.IsSupported)
        {
            var vzi = Vector512.Create(zpIn);
            var vm = Vector512.Create((short)-multiplier16);
            var vzo = Vector512.Create(zpOut);
            var vlo = Vector512.Create((short)lo);
            var vhi = Vector512.Create((short)hi);
            for (; i + 32 <= count; i += 32)
            {
                var v = signed ? Avx512BW.ConvertToVector512Int16(Vector256.Load((sbyte*)x + i))
                    : Avx512BW.ConvertToVector512Int16(Vector256.Load(x + i));
                v = Avx512BW.ShiftLeftLogical(vzi - v, vsh);
                v = Avx512BW.AddSaturate(Avx512BW.MultiplyHighRoundScale(v, vm), vzo);
                v = Vector512.Min(Vector512.Max(v, vlo), vhi);
                if (signed) Avx512BW.ConvertToVector256SByte(v).Store((sbyte*)y + i);
                else Avx512BW.ConvertToVector256Byte(v).Store(y + i);
            }
        }
        else if (Avx2.IsSupported)
        {
            var vzi = Vector256.Create(zpIn);
            var vm = Vector256.Create((short)-multiplier16);
            var vzo = Vector256.Create(zpOut);
            for (; i + 16 <= count; i += 16)
            {
                var v = signed ? Avx2.ConvertToVector256Int16(Vector128.Load((sbyte*)x + i)) : Avx2.ConvertToVector256Int16(Vector128.Load(x + i));
                v = Avx2.ShiftLeftLogical(vzi - v, vsh);
                v = Avx2.AddSaturate(Avx2.MultiplyHighRoundScale(v, vm), vzo);
                if (signed) Sse2.PackSignedSaturate(v.GetLower(), v.GetUpper()).Store((sbyte*)y + i);
                else Sse2.PackUnsignedSaturate(v.GetLower(), v.GetUpper()).Store(y + i);
            }
        }
        for (; i < count; i++)
        {
            int v = (bias + (signed ? ((sbyte*)x)[i] : x[i]) * multiplier) >> 15;
            v = Math.Min(Math.Max(v, lo), hi);
            if (signed) ((sbyte*)y)[i] = (sbyte)v;
            else y[i] = (byte)v;
        }
    }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new OpData(),
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            var data = (OpData)n.UserData!;
            EnsureEq((int)output.Quantization.Type, (int)TfLiteQuantizationType.AffineQuantization);
            EnsureMsg(output.Quantization.Affine!.Scale.Length == 1 || input.Type == TfLiteType.Float32,
                "Per-channel requantization is not supported by QUANTIZE.");
            if (input.Type == TfLiteType.Float32)
            {
                Ensure(output.Type is TfLiteType.UInt8 or TfLiteType.Int8 or TfLiteType.Int16 or TfLiteType.Int4 or TfLiteType.UInt4);
                if (PackedInt.IsPacked(output.Type))
                    EnsureMsg(output.Quantization.Affine!.Scale.Length == 1, $"Per-channel QUANTIZE to {output.Type.GetName()} is not supported.");
                // Port note: upstream's default CPU path delegates a float QUANTIZE to a per-tensor int8 / uint8 output to
                // XNNPACK (xnn_unary_convert); outside exact mode the port runs XNNPACK's conversion (XnnConvert).
                // A Float16 input (widened by HalfDispatch) runs XNNPACK's f16 -> qs8 / qu8 convert instead.
                bool xnn = !c.CpuBackendContext.ExactRequantization && output.Type is TfLiteType.Int8 or TfLiteType.UInt8
                    && output.Quantization.Affine!.Scale.Length == 1 && NumDimensions(input) <= 6;
                data.XnnF32 = xnn && !HalfDispatch.PreparingWidenedHalf;
                data.XnnF16 = xnn && HalfDispatch.PreparingWidenedHalf;
            }
            else
            {
                Ensure(input.Type is TfLiteType.Int8 or TfLiteType.UInt8 or TfLiteType.Int16);
                Ensure(output.Type is TfLiteType.Int8 or TfLiteType.UInt8 or TfLiteType.Int16);
                double effective = (double)input.Params.Scale / output.Params.Scale;
                QuantizeMultiplier(effective, out data.Multiplier, out data.Shift);
                data.Xnn = !c.CpuBackendContext.ExactRequantization && XnnTakesRequantize(input, output);
                if (data.Xnn)
                    XnnCvtParams(input.Params.Scale / output.Params.Scale, input.Params.ZeroPoint, output.Params.ZeroPoint,
                        out data.XnnMultiplier, out data.XnnShift, out data.XnnBias);
                data.Neon = !c.CpuBackendContext.ExactRequantization && !data.Xnn &&
                            input.Type is TfLiteType.Int8 or TfLiteType.UInt8 && output.Type is TfLiteType.Int8 or TfLiteType.UInt8;
            }
            return c.ResizeTensor(output, CopyDims(input));
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            var data = (OpData)n.UserData!;
            long count = input.NumElements;
            if (input.Type == TfLiteType.Float32 && PackedInt.IsPacked(output.Type))
            {
                // AffineQuantizeToInt4 / ToUInt4: round(val / (float)scale) + zp, clamped to [-8, 7] / [0, 15], packed.
                float scale4 = (float)(double)output.Params.Scale;
                var (lo, hi) = output.Type == TfLiteType.Int4 ? (-8, 7) : (0, 15);
                float* src = (float*)input.Data;
                output.AsBytes().Clear();
                for (long i = 0; i < count; i++)
                {
                    // Port note: static_cast<int32_t> of NaN / out-of-range floats is INT_MIN on x86 (cvttss2si);
                    // .NET saturates (NaN -> 0), so the x86 result is reproduced explicitly.
                    float r = TfLiteRound(src[i] / scale4);
                    int v = unchecked((float.IsNaN(r) || r >= 2147483648f || r < -2147483648f ? int.MinValue : (int)r) + output.Params.ZeroPoint);
                    PackedInt.OrInto(output.Data, output.Type, i, Math.Min(Math.Max(v, lo), hi));
                }
                return TfLiteStatus.Ok;
            }
            var (min, max) = QuantRange.Of(output.Type);
            int zp = output.Params.ZeroPoint;
            if (input.Type == TfLiteType.Float32 && output.Quantization.Affine is { Scale.Length: > 1 } pc)
            {
                // reference_ops::PerChannelQuantize: round(val / scale[c]) + zp[c], clamped.
                float* src = (float*)input.Data;
                long inner = PerChannelInner(output.Dims, pc.QuantizedDimension);
                int channels = pc.Scale.Length;
                for (long i = 0; i < count; i++)
                {
                    int ch = (int)(i / inner % channels);
                    int zpc = pc.ZeroPoint.Length == channels ? pc.ZeroPoint[ch] : pc.ZeroPoint[0];
                    int v = (int)TfLiteRound(src[i] / pc.Scale[ch]) + zpc;
                    Store(output, i, Math.Min(Math.Max(v, min), max));
                }
                return TfLiteStatus.Ok;
            }
            if (data.XnnF16 && input.Type == TfLiteType.Float32)
            {
                XnnConvert.QuantizeHalf((float*)input.Data, output.Data, count, output.Params.Scale, zp, output.Type == TfLiteType.UInt8,
                    c.CpuBackendContext);
                return TfLiteStatus.Ok;
            }
            if (data.XnnF32 && input.Type == TfLiteType.Float32)
            {
                XnnConvert.Quantize((float*)input.Data, output.Data, count, output.Params.Scale, zp, output.Type == TfLiteType.UInt8,
                    c.CpuBackendContext);
                return TfLiteStatus.Ok;
            }
            if (input.Type == TfLiteType.Float32)
            {
                // reference_ops::AffineQuantize: round(val / (float)scale) + zp, clamped.
                float scale = (float)(double)output.Params.Scale;
                float* src = (float*)input.Data;
                long i0 = output.Type switch
                {
                    TfLiteType.Int8 => AffineQuantizeInt8Vec(src, (sbyte*)output.Data, count, scale, zp, min, max),
                    TfLiteType.UInt8 or TfLiteType.Int16 => AffineQuantizeVec(src, output.Data, output.Type, count, scale, zp, min, max),
                    _ => 0,
                };
                for (long i = i0; i < count; i++)
                {
                    int v = (int)TfLiteRound(src[i] / scale) + zp;
                    Store(output, i, Math.Min(Math.Max(v, min), max));
                }
                return TfLiteStatus.Ok;
            }
            if (data.Xnn)
            {
                XnnRequantize(c.CpuBackendContext, input, output, count, data.XnnMultiplier, data.XnnShift, data.XnnBias);
                return TfLiteStatus.Ok;
            }
            // reference_ops::Requantize (optimized_ops::Requantize: its NEON loop first, MultiplyByQuantizedMultiplier4Rows'
            // vqrdmulh and rounding shift, both half up).
            int inZp = input.Params.ZeroPoint;
            long neonEnd = data.Neon ? count / 16 * 16 : 0;
            long vecDone = RequantizeVec(input, output, count, data.Neon, inZp, data.Multiplier, data.Shift, zp, min, max);
            for (long i = vecDone; i < count; i++)
            {
                int v = (i < neonEnd
                    ? QuantMean.MultiplyByQuantizedMultiplierNeon(Load(input, i) - inZp, data.Multiplier, data.Shift)
                    : MultiplyByQuantizedMultiplier(Load(input, i) - inZp, data.Multiplier, data.Shift)) + zp;
                Store(output, i, Math.Min(Math.Max(v, min), max));
            }
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>
    /// The scalar requantization loop above (reference_ops::Requantize's MultiplyByQuantizedMultiplier, or with
    /// <paramref name="neon"/> optimized_ops::Requantize's NEON loop: vqrdmulh, then a rounding shift half up) for the
    /// leading multiple of 16 elements, 16 lanes at a time; returns how many were done (0 without AVX-512).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static long RequantizeVec(TfLiteTensor input, TfLiteTensor output, long count, bool neon, int inZp, int multiplier,
        int shift, int zp, int min, int max)
    {
        if (!Requantize.IsSupported || !Avx512BW.IsSupported) return 0;
        TfLiteType it = input.Type, ot = output.Type;
        if (it is not (TfLiteType.Int8 or TfLiteType.UInt8 or TfLiteType.Int16) || ot is not (TfLiteType.Int8 or TfLiteType.UInt8 or TfLiteType.Int16))
            return 0;
        int ls = Math.Max(shift, 0), rs = Math.Max(-shift, 0);
        var vm = Vector512.Create(multiplier);
        var vls = Vector512.Create(ls);
        var vrs = Vector512.Create(rs);
        var vInZp = Vector512.Create(inZp);
        var vzp = Vector512.Create(zp);
        var vmin = Vector512.Create(min);
        var vmax = Vector512.Create(max);
        var one = Vector512<int>.One;
        var vrs1 = Vector512.Create(Math.Max(rs - 1, 0)).AsUInt32();
        long n = count / 16 * 16;
        for (long i = 0; i < n; i += 16)
        {
            Vector512<int> x = it switch
            {
                TfLiteType.Int8 => Avx512F.ConvertToVector512Int32(Vector128.Load((sbyte*)input.Data + i)),
                TfLiteType.UInt8 => Avx512F.ConvertToVector512Int32(Vector128.Load(input.Data + i)),
                _ => Avx512F.ConvertToVector512Int32(Vector256.Load((short*)input.Data + i)),
            } - vInZp;
            Vector512<int> v;
            if (neon)
            {
                // vqrdmulh of (x << ls) is SaturatingRoundingDoublingHighMul (no saturation: multiplier > 0, i.e. the
                // right-shift-free Apply); vrshl by −rs: floor((h + 2^(rs−1)) / 2^rs) = (h >> rs) + bit rs − 1 of h.
                var h = Requantize.Apply(x, vm, vls, Vector512<int>.Zero);
                v = rs == 0 ? h : Avx512F.ShiftRightArithmeticVariable(h, vrs.AsUInt32()) + (Avx512F.ShiftRightArithmeticVariable(h, vrs1) & one);
            }
            else v = Requantize.Apply(x, vm, vls, vrs);
            v = Vector512.Min(Vector512.Max(v + vzp, vmin), vmax);
            switch (ot)
            {
                case TfLiteType.Int8: Avx512F.ConvertToVector128SByte(v).Store((sbyte*)output.Data + i); break;
                case TfLiteType.UInt8: Avx512F.ConvertToVector128Byte(v).Store(output.Data + i); break;
                default: Avx512F.ConvertToVector256Int16(v).Store((short*)output.Data + i); break;
            }
        }
        return n;
    }

    /// <summary>
    /// Vectorized reference_ops::AffineQuantize to int8 for the leading multiple of 16 elements; returns how
    /// many were done. Same ops lane-wise as the scalar loop: IEEE division, round half away from zero
    /// (trunc, then ±1 when |frac| ≥ 0.5), saturating float→int conversion like the scalar (int) cast,
    /// wrapping + zp, clamp.
    /// </summary>
    internal static long AffineQuantizeInt8Vec(float* src, sbyte* dst, long count, float scale, int zp, int min, int max)
    {
        if (!Avx512F.IsSupported) return 0;
        var vs = Vector512.Create(scale);
        var vzp = Vector512.Create(zp);
        var vmin = Vector512.Create(min);
        var vmax = Vector512.Create(max);
        var half = Vector512.Create(0.5f);
        long i = 0;
        for (; i <= count - 16; i += 16)
        {
            var x = Vector512.Load(src + i) / vs;
            var t = Vector512.Truncate(x);
            var adj = Vector512.ConditionalSelect(Vector512.GreaterThanOrEqual(Vector512.Abs(x - t), half),
                Vector512.CopySign(Vector512<float>.One, x), Vector512<float>.Zero);
            var v = Vector512.ConvertToInt32(t + adj) + vzp;
            v = Vector512.Min(Vector512.Max(v, vmin), vmax);
            Avx512F.ConvertToVector128SByte(v).Store(dst + i);
        }
        return i;
    }

    /// <summary><see cref="AffineQuantizeInt8Vec"/> for uint8 / int16 outputs (values are clamped before narrowing).</summary>
    internal static long AffineQuantizeVec(float* src, byte* dst, TfLiteType type, long count, float scale, int zp, int min, int max)
    {
        if (!Avx512F.IsSupported) return 0;
        var vs = Vector512.Create(scale);
        var vzp = Vector512.Create(zp);
        var vmin = Vector512.Create(min);
        var vmax = Vector512.Create(max);
        var half = Vector512.Create(0.5f);
        bool i16 = type == TfLiteType.Int16;
        long i = 0;
        for (; i <= count - 16; i += 16)
        {
            var x = Vector512.Load(src + i) / vs;
            var t = Vector512.Truncate(x);
            var adj = Vector512.ConditionalSelect(Vector512.GreaterThanOrEqual(Vector512.Abs(x - t), half),
                Vector512.CopySign(Vector512<float>.One, x), Vector512<float>.Zero);
            var v = Vector512.ConvertToInt32(t + adj) + vzp;
            v = Vector512.Min(Vector512.Max(v, vmin), vmax);
            if (i16) Avx512F.ConvertToVector256Int16(v).Store((short*)dst + i);
            else Avx512F.ConvertToVector128Byte(v).Store(dst + i);
        }
        return i;
    }

    /// <summary>Product of the dims after the quantized dimension (elements per channel step).</summary>
    internal static long PerChannelInner(int[] dims, int quantizedDimension)
    {
        long inner = 1;
        for (int d = quantizedDimension + 1; d < dims.Length; d++) inner *= dims[d];
        return inner;
    }

    internal static int Load(TfLiteTensor t, long i) => t.Type switch
    {
        TfLiteType.Int8 => ((sbyte*)t.Data)[i],
        TfLiteType.UInt8 => t.Data[i],
        TfLiteType.Int16 => ((short*)t.Data)[i],
        TfLiteType.Int32 => ((int*)t.Data)[i],
        _ => throw new TfLiteException($"Unsupported quantized type {t.Type.GetName()}"),
    };

    internal static void Store(TfLiteTensor t, long i, int v)
    {
        switch (t.Type)
        {
            case TfLiteType.Int8: ((sbyte*)t.Data)[i] = (sbyte)v; break;
            case TfLiteType.UInt8: t.Data[i] = (byte)v; break;
            case TfLiteType.Int16: ((short*)t.Data)[i] = (short)v; break;
            case TfLiteType.Int32: ((int*)t.Data)[i] = v; break;
            default: throw new TfLiteException($"Unsupported quantized type {t.Type.GetName()}");
        }
    }
}

public static unsafe class DequantizeKernel
{
    private sealed class OpData : IDisposable
    {
        public bool FloatDequantizedWeightsInitialized;
        public sbyte* Unpacked; // int2 / int4 / uint4 inputs unpacked to int8 (allocated in Prepare)
        public long UnpackedCapacity;
        public void Dispose()
        {
            if (Unpacked != null) NativeMemory.AlignedFree(Unpacked);
            Unpacked = null;
            UnpackedCapacity = 0;
        }
    }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new OpData(),
        Free = (c, d) => (d as OpData)?.Dispose(),
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            var d = (OpData)n.UserData!;
            Ensure(input.Type is TfLiteType.Int2 or TfLiteType.Int4 or TfLiteType.UInt4 or TfLiteType.UInt8 or TfLiteType.Int8
                or TfLiteType.Int16 or TfLiteType.Float16);
            if (input.Quantization.Type == TfLiteQuantizationType.BlockwiseQuantizationV2)
            {
                Ensure(input.Type != TfLiteType.Float16);
                PackedInt.ValidateBlockwiseV2(c, input, input.Quantization.BlockwiseV2);
            }
            else if (input.Quantization.Type is not (TfLiteQuantizationType.NoQuantization or TfLiteQuantizationType.AffineQuantization))
            {
                throw new TfLiteException($"DEQUANTIZE does not support {input.Quantization.Type} quantization of its input.");
            }
            else if (input.Type == TfLiteType.Int16)
            {
                EnsureEq(input.Params.ZeroPoint, 0);
            }
            if (PackedInt.IsPacked(input.Type))
            {
                // Port note: upstream allocates the unpacked buffer per Eval; it is kept in OpData here.
                long need = Math.Max(input.NumElements, 1);
                if (need > d.UnpackedCapacity)
                {
                    d.Dispose();
                    d.Unpacked = (sbyte*)NativeMemory.AlignedAlloc((nuint)need, 64);
                    d.UnpackedCapacity = need;
                }
            }
            output.Type = TfLiteType.Float32;
            // A constant input is dequantized once into a persistent output.
            output.QuasiStatic = IsConstantTensor(input);
            if (output.QuasiStatic) output.AllocationType = TfLiteAllocationType.ArenaRwPersistent;
            d.FloatDequantizedWeightsInitialized = false;
            return c.ResizeTensor(output, CopyDims(input));
        },
        Invoke = (c, n) =>
        {
            var d = (OpData)n.UserData!;
            var input = GetInput(c, n, 0);
            if (IsConstantTensor(input) && d.FloatDequantizedWeightsInitialized) return TfLiteStatus.Ok;
            DequantizeImpl(c, input, GetOutput(c, n, 0), d.Unpacked);
            if (IsConstantTensor(input)) d.FloatDequantizedWeightsInitialized = true;
            return TfLiteStatus.Ok;
        },
    };

    internal static void DequantizeImpl(TfLiteContext c, TfLiteTensor input, TfLiteTensor output, sbyte* unpacked)
    {
        long count = input.NumElements;
        float* dst = (float*)output.Data;
        if (input.Quantization.Type == TfLiteQuantizationType.BlockwiseQuantizationV2)
        {
            BlockwiseDequantize(c, input, output, unpacked);
            return;
        }
        if (input.Type == TfLiteType.Float16)
        {
            Half* h = (Half*)input.Data;
            for (long i = 0; i < count; i++) dst[i] = (float)h[i];
            return;
        }
        // Sub-byte values are unpacked to int8 and then dequantized as int8.
        sbyte* q8 = (sbyte*)input.Data;
        bool packed = PackedInt.IsPacked(input.Type);
        if (packed)
        {
            PackedInt.Unpack(input, unpacked);
            q8 = unpacked;
        }
        if (input.Quantization.Affine is { Scale.Length: > 1 } pc)
        {
            // reference_ops::PerChannelDequantize: scale[c] * (val - zp[c]) in float.
            long inner = QuantizeKernel.PerChannelInner(input.Dims, pc.QuantizedDimension);
            int channels = pc.Scale.Length;
            for (long i = 0; i < count; i++)
            {
                int ch = (int)(i / inner % channels);
                int zpc = pc.ZeroPoint.Length == channels ? pc.ZeroPoint[ch] : pc.ZeroPoint[0];
                int v = packed ? q8[i] : QuantizeKernel.Load(input, i);
                dst[i] = pc.Scale[ch] * (v - zpc);
            }
            return;
        }
        // reference_ops::Dequantize: (float)(double scale * (val - zp))
        double scale = input.Params.Scale;
        int zp = input.Params.ZeroPoint;
        if (packed)
            for (long i = 0; i < count; i++) dst[i] = (float)(scale * (q8[i] - zp));
        else
        {
            long i = 0;
            if (Avx512F.IsSupported && input.Type is TfLiteType.Int8 or TfLiteType.UInt8 or TfLiteType.Int16)
            {
                // Same double-precision product per lane (int -> double is exact), then rounded to float.
                var vs = Vector512.Create(scale);
                var vzp = Vector256.Create(zp);
                for (; i <= count - 8; i += 8)
                {
                    Vector256<int> v = input.Type switch
                    {
                        TfLiteType.Int8 => Avx2.ConvertToVector256Int32((sbyte*)input.Data + i),
                        TfLiteType.UInt8 => Avx2.ConvertToVector256Int32(input.Data + i),
                        _ => Avx2.ConvertToVector256Int32((short*)input.Data + i),
                    };
                    var d = Avx512F.ConvertToVector512Double(v - vzp) * vs;
                    Avx512F.ConvertToVector256Single(d).Store(dst + i);
                }
            }
            for (; i < count; i++) dst[i] = (float)(scale * (QuantizeKernel.Load(input, i) - zp));
        }
    }

    /// <summary>Port of dequantize.h BlockwiseDequantizeImpl.</summary>
    private static void BlockwiseDequantize(TfLiteContext c, TfLiteTensor input, TfLiteTensor output, sbyte* unpacked)
    {
        var p = input.Quantization.BlockwiseV2!;
        PackedInt.ValidateBlockwiseV2(c, input, p);
        PackedInt.ValidateBlockwiseV2Buffers(c, input, p);
        int rank = input.Dims.Length;
        long flat = input.NumElements;
        if (flat == 0) return;
        Ensure(output.Data != null);
        sbyte* q8 = (sbyte*)input.Data;
        if (PackedInt.IsPacked(input.Type))
        {
            PackedInt.Unpack(input, unpacked);
            q8 = unpacked;
        }
        else Ensure(input.Type is TfLiteType.Int8 or TfLiteType.UInt8 or TfLiteType.Int16);
        var scaleT = c.GetTensor(p.Scale);
        var zpT = p.ZeroPoint != TfLiteConstants.OptionalTensor ? c.GetTensor(p.ZeroPoint) : null;
        Span<long> ss = stackalloc long[Math.Max(rank, 1)];
        Span<long> zs = stackalloc long[Math.Max(rank, 1)];
        Span<int> coords = stackalloc int[Math.Max(rank, 1)];
        Span<int> blockCoords = stackalloc int[Math.Max(rank, 1)];
        coords.Clear();
        blockCoords.Clear();
        Strides(scaleT, rank, ss);
        Strides(zpT, rank, zs);
        long si = 0, zi = 0;
        float* o = (float*)output.Data;
        var type = input.Type;
        for (long i = 0; i < flat; i++)
        {
            float qv = type switch
            {
                TfLiteType.UInt8 => ((byte*)input.Data)[i],
                TfLiteType.Int16 => ((short*)input.Data)[i],
                _ => q8[i],
            };
            float zpv = zpT != null ? PackedInt.ParamAsFloat(zpT, zi) : 0f;
            o[i] = PackedInt.ParamAsFloat(scaleT, si) * (qv - zpv);
            for (int dd = rank - 1; dd >= 0; dd--)
            {
                int block = p.BlockShape[dd];
                if (++coords[dd] < input.Dims[dd])
                {
                    if (coords[dd] % block == 0)
                    {
                        blockCoords[dd]++;
                        si += ss[dd];
                        zi += zs[dd];
                    }
                    break;
                }
                si -= blockCoords[dd] * ss[dd];
                zi -= blockCoords[dd] * zs[dd];
                coords[dd] = 0;
                blockCoords[dd] = 0;
            }
        }
    }

    private static void Strides(TfLiteTensor? t, int rank, Span<long> s)
    {
        s.Clear();
        if (t == null) return;
        long stride = 1;
        for (int d = rank - 1; d >= 0; d--)
        {
            int extent = t.Dims[d];
            s[d] = extent == 1 ? 0 : stride;
            stride *= extent;
        }
    }
}

// ------------------------------------------------------------------- ADD / SUB / MUL (int8, uint8)
internal sealed class QuantArithParams
{
    public int LeftShift;
    public int Input1Offset, Input2Offset, OutputOffset;
    public int Input1Multiplier, Input1Shift, Input2Multiplier, Input2Shift, OutputMultiplier, OutputShift;
    public int ActMin, ActMax;
    /// <summary>int16 power-of-two-scale path (add.cc / sub.cc "POT", used by LSTM cells).</summary>
    public bool Pot16;
    /// <summary>int8 MUL with XNNPACK's fp32 requantization (qs8-vmul minmax-fp32): out =
    /// cvt_rne(clamp((float)((x + off1)(y + off2)) · <see cref="Fp32Scale"/>, min − zp, max − zp)) + zp.</summary>
    public bool Fp32;
    /// <summary>XNNPACK's product_output_scale: (s1 · s2) / s_out in float.</summary>
    public float Fp32Scale;
    /// <summary>
    /// int8 ADD / SUB with XNNPACK's qs8-vadd arithmetic: out = clamp(((XBias + x·XMulA + y·XMulB) >> XShift) + zp)
    /// on the raw int8 values (zero points folded into the bias). See <see cref="QuantArith.TrySetXnnAdd"/>.
    /// </summary>
    public bool XnnAdd;
    public int XBias, XMulA, XMulB, XShift;
}

internal static unsafe partial class QuantArith
{
    /// <summary>Vectorized same-shape int8 ADD/SUB/MUL, bit-exact with AddFunc/SubFunc/MulElementwise.</summary>
    /// <summary>
    /// Broadcasting driver for the vectorized int8 kernels: dimensions are coalesced, then each innermost
    /// run is processed contiguously (a broadcast scalar operand is expanded into a small buffer).
    /// Element-wise arithmetic is unchanged, so results equal the reference broadcast kernels.
    /// </summary>
    private struct FlatTask : IRangeTask
    {
        public Int8Arith K;
        public QuantArithParams P;
        public sbyte* A, B, O;
        public long N;
        public void Run(long start, long end)
        {
            // Ranges are in 16-element blocks; the last one also covers the tail.
            long n = N;
            long s0 = start * 16, e0 = Math.Min(end * 16, n);
            EvalInt8Flat(in K, P, A + s0, B + s0, O + s0, e0 - s0);
        }
    }

    private static void EvalInt8Broadcast(Op op, QuantArithParams p, TfLiteTensor in1, TfLiteTensor in2, TfLiteTensor output,
        CpuBackendContext? ctx)
    {
        int rank = output.Dims.Length;
        long total = output.NumElements;
        if (total == 0) return;
        if (in1.NumElements == total && in2.NumElements == total)
        {
            // Port note: upstream's builtin int8 ADD/MUL are single-threaded; elementwise work is split
            // across the CPU backend's threads here (results are per element, so identical).
            int flatThreads = ctx?.EffectiveNumThreads ?? 1;
            // 2^15 elements: smaller ADD / MUL / SUB were slower split across threads than on one (fork-join and
            // cross-core traffic of the operands, 4 cores).
            if (flatThreads > 1 && total >= 1 << 15)
            {
                var task = new FlatTask { K = MakeInt8Arith(op, p), P = p, N = total, A = (sbyte*)in1.Data, B = (sbyte*)in2.Data, O = (sbyte*)output.Data };
                ctx!.ExecuteRanges(flatThreads, (total + 15) / 16, ref task);
                return;
            }
            EvalInt8Flat(op, p, (sbyte*)in1.Data, (sbyte*)in2.Data, (sbyte*)output.Data, total);
            return;
        }
        Span<long> dims = stackalloc long[Math.Max(rank, 1)];
        Span<long> s1 = stackalloc long[Math.Max(rank, 1)];
        Span<long> s2 = stackalloc long[Math.Max(rank, 1)];
        Span<long> t1 = stackalloc long[Math.Max(rank, 1)];
        Span<long> t2 = stackalloc long[Math.Max(rank, 1)];
        Strides(in1.Dims, output.Dims, t1);
        Strides(in2.Dims, output.Dims, t2);
        // Coalesce from the innermost dimension outwards.
        int nd = 0;
        for (int k = rank - 1; k >= 0; k--)
        {
            long d = output.Dims[k];
            if (d == 1) continue;
            if (nd > 0 && t1[k] == s1[nd - 1] * dims[nd - 1] && t2[k] == s2[nd - 1] * dims[nd - 1])
            {
                dims[nd - 1] *= d;
                continue;
            }
            dims[nd] = d; s1[nd] = t1[k]; s2[nd] = t2[k];
            nd++;
        }
        if (nd == 0) { dims[0] = 1; s1[0] = 1; s2[0] = 1; nd = 1; }
        // Now index 0 is the innermost run.
        EnsureMsg(nd <= BcastRank, "int8 broadcast: rank too large.");
        var args = new BcastArgs
        {
            K = MakeInt8Arith(op, p), P = p, X = (sbyte*)in1.Data, Y = (sbyte*)in2.Data, O = (sbyte*)output.Data, Nd = nd,
        };
        for (int k = 0; k < nd; k++) { args.Dims[k] = dims[k]; args.S1[k] = s1[k]; args.S2[k] = s2[k]; }
        long outer = total / dims[0];
        int threads = ctx?.EffectiveNumThreads ?? 1;
        if (threads > 1 && total >= 1 << 15 && outer > 1)
        {
            var task = new BcastTask { A = args };
            ctx!.ExecuteRanges((int)Math.Min(threads, outer), outer, ref task);
        }
        else BroadcastRows(in args, 0, outer);
    }

    private const int BcastRank = 16;
    [System.Runtime.CompilerServices.InlineArray(BcastRank)] private struct BcastLongs { private long _e; }

    private struct BcastArgs
    {
        public Int8Arith K;
        public QuantArithParams P;
        public sbyte* X, Y, O;
        public int Nd;
        public BcastLongs Dims, S1, S2;
    }

    private struct BcastTask : IRangeTask
    {
        public BcastArgs A;
        public void Run(long start, long end) => BroadcastRows(in A, start, end);
    }

    /// <summary>Output rows [r0, r1) of the coalesced broadcast (dims[0] is the innermost run).</summary>
    private static void BroadcastRows(in BcastArgs g, long r0, long r1)
    {
        int nd = g.Nd;
        long inner = g.Dims[0];
        long a1 = g.S1[0], a2 = g.S2[0];
        const int Chunk = 1024;
        sbyte* tmp = stackalloc sbyte[Chunk];
        Span<long> idx = stackalloc long[nd];
        idx.Clear();
        // Offsets of row r0 (mixed-radix decomposition over dims[1..nd)).
        long o1 = 0, o2 = 0, rem = r0;
        for (int k = 1; k < nd; k++)
        {
            idx[k] = rem % g.Dims[k];
            rem /= g.Dims[k];
            o1 += idx[k] * g.S1[k];
            o2 += idx[k] * g.S2[k];
        }
        sbyte* x = g.X, y = g.Y, o = g.O;
        var p = g.P;
        if (nd == 2 && a1 == 1 && a2 == 1 && g.K.Fp32 && Avx512BW.IsSupported)
        {
            // Rows of a channel-broadcast MUL (e.g. squeeze-excite x · gate[c]): one tight loop, no per-row dispatch.
            long rs1 = g.S1[1], rs2 = g.S2[1];
            for (long r = r0; r < r1; r++)
            {
                sbyte* xr = x + r * rs1, yr = y + r * rs2, dst = o + r * inner;
                long j = MulInt8VecFp32(in g.K, xr, yr, dst, inner);
                for (; j < inner; j++)
                    dst[j] = (sbyte)Requantize.Fp32Scalar((p.Input1Offset + xr[j]) * (p.Input2Offset + yr[j]), p.Fp32Scale, p.OutputOffset, p.ActMin, p.ActMax);
            }
            return;
        }
        for (long r = r0; r < r1; r++)
        {
            sbyte* dst = o + r * inner;
            if (a1 == 1 && a2 == 1) EvalInt8Flat(in g.K, p, x + o1, y + o2, dst, inner);
            else
            {
                for (long c0 = 0; c0 < inner; c0 += Chunk)
                {
                    int len = (int)Math.Min(Chunk, inner - c0);
                    sbyte* pa = a1 == 1 ? x + o1 + c0 : tmp;
                    sbyte* pb = a2 == 1 ? y + o2 + c0 : tmp;
                    if (a1 == 0) new Span<sbyte>(tmp, len).Fill(x[o1]);
                    if (a2 == 0) new Span<sbyte>(tmp, len).Fill(y[o2]);
                    if (a1 == 0 && a2 == 0) { EvalInt8Flat(in g.K, p, x + o1, y + o2, dst + c0, 1); new Span<sbyte>(dst + c0, len).Fill(dst[c0]); }
                    else EvalInt8Flat(in g.K, p, pa, pb, dst + c0, len);
                }
            }
            for (int k = 1; k < nd; k++)
            {
                o1 += g.S1[k]; o2 += g.S2[k];
                if (++idx[k] < g.Dims[k]) break;
                o1 -= g.S1[k] * g.Dims[k]; o2 -= g.S2[k] * g.Dims[k];
                idx[k] = 0;
            }
        }
    }

    private static void Strides(int[] inDims, int[] outDims, Span<long> s)
    {
        int rank = outDims.Length;
        long stride = 1;
        for (int k = rank - 1, j = inDims.Length - 1; k >= 0; k--, j--)
        {
            int d = j >= 0 ? inDims[j] : 1;
            s[k] = d == 1 ? 0 : stride;
            stride *= d;
        }
    }

    /// <summary>Vector constants of the int8 ADD/SUB/MUL/SQUARED_DIFFERENCE kernel, built once per Eval.</summary>
    private struct Int8Arith
    {
        public Op Op;
        public Vector512<int> Off1, Off2, OutOff, Mn, Mx;
        public Vector512<uint> Lsh;
        public Requantize.Params Q1, Q2, Qo;
        public bool Fp32;
        public Vector512<float> Scale, Lo, Hi;
        /// <summary>fp32 MUL whose scaled products always fit int32: the float clamp is replaced by an int8 clamp.</summary>
        public bool IntClamp;
        public bool XnnAdd;
        public Vector512<int> XBias, XMulA, XMulB;
        public Vector512<uint> XShift;
    }

    private static Int8Arith MakeInt8Arith(Op op, QuantArithParams p)
    {
        static Requantize.Params Q(int m, int shift) => Requantize.Prepare(Vector512.Create(m),
            Vector512.Create(shift > 0 ? shift : 0), Vector512.Create(shift > 0 ? 0 : -shift));
        if (op is Op.Add or Op.Sub && p.XnnAdd)
        {
            return new Int8Arith
            {
                Op = op, XnnAdd = true, OutOff = Vector512.Create(p.OutputOffset), Mn = Vector512.Create(p.ActMin), Mx = Vector512.Create(p.ActMax),
                XBias = Vector512.Create(p.XBias), XMulA = Vector512.Create(p.XMulA), XMulB = Vector512.Create(p.XMulB),
                XShift = Vector512.Create((uint)p.XShift),
            };
        }
        if (op == Op.Mul && p.Fp32)
        {
            return new Int8Arith
            {
                Op = op, Fp32 = true,
                Off1 = Vector512.Create(p.Input1Offset), Off2 = Vector512.Create(p.Input2Offset), OutOff = Vector512.Create(p.OutputOffset),
                Scale = Vector512.Create(p.Fp32Scale),
                Lo = Vector512.Create((float)(p.ActMin - p.OutputOffset)), Hi = Vector512.Create((float)(p.ActMax - p.OutputOffset)),
                // |(x + off1) · (y + off2)| <= 255 · 255; clamping before or after rounding to an integer bound gives
                // the same integer, so when no product can overflow the int32 conversion the clamp can move to int8.
                IntClamp = 65025f * MathF.Abs(p.Fp32Scale) < 1 << 30 && p.ActMin >= -128 && p.ActMax <= 127,
                Mn = Vector512.Create(p.ActMin), Mx = Vector512.Create(p.ActMax),
            };
        }
        if (!Requantize.IsSupported) return new Int8Arith { Op = op }; // the AVX2 / scalar loops read QuantArithParams
        return new Int8Arith
        {
            Op = op,
            Off1 = Vector512.Create(p.Input1Offset), Off2 = Vector512.Create(p.Input2Offset), OutOff = Vector512.Create(p.OutputOffset),
            Mn = Vector512.Create(p.ActMin), Mx = Vector512.Create(p.ActMax), Lsh = Vector512.Create((uint)p.LeftShift),
            // MultiplyByQuantizedMultiplierSmallerThanOneExp(x, m, s) == MBQM with shift s <= 0.
            Q1 = Q(p.Input1Multiplier, p.Input1Shift), Q2 = Q(p.Input2Multiplier, p.Input2Shift), Qo = Q(p.OutputMultiplier, p.OutputShift),
        };
    }

    private static void EvalInt8Flat(Op op, QuantArithParams p, sbyte* a, sbyte* b, sbyte* o, long n)
    {
        var k = MakeInt8Arith(op, p);
        EvalInt8Flat(in k, p, a, b, o, n);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long MulInt8Vec(in Int8Arith k, sbyte* a, sbyte* b, sbyte* o, long n)
    {
        var off1 = k.Off1; var off2 = k.Off2; var outOff = k.OutOff; var mn = k.Mn; var mx = k.Mx;
        var qo = k.Qo;
        var lo16 = Vector512.Create(0xFFFF);
        long i = 0;
        for (; i <= n - 16; i += 16)
        {
            var x = Avx512F.ConvertToVector512Int32(Vector128.Load(a + i)) + off1;
            var y = Avx512F.ConvertToVector512Int32(Vector128.Load(b + i)) + off2;
            // (x + off) and (y + off) fit int16: vpmaddwd with y's high halves cleared is exactly x·y.
            var xy = Avx512BW.MultiplyAddAdjacent(x.AsInt16(), (y & lo16).AsInt16());
            var r = Requantize.Apply(xy, in qo) + outOff;
            Requantize.StoreInt8(o + i, Vector512.Min(Vector512.Max(r, mn), mx));
        }
        return i;
    }

    /// <summary>fp32 MUL (see <see cref="QuantArithParams.Fp32"/>), 32 elements per step.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long MulInt8VecFp32(in Int8Arith k, sbyte* a, sbyte* b, sbyte* o, long n)
    {
        var outOff = k.OutOff; var scale = k.Scale; var lo = k.Lo; var hi = k.Hi;
        // Offsets fit int16 (zero points are int8).
        var o1 = Vector512.Create((short)k.Off1.ToScalar());
        var o2 = Vector512.Create((short)k.Off2.ToScalar());
        long i = 0;
        if (k.IntClamp)
        {
            // Same results with fewer operations: convert, pack with saturation, add the output offset as saturating
            // int16 (values outside int16 stay outside int8 after it), then clamp the bytes.
            var off16 = Vector512.Create((short)k.OutOff.ToScalar());
            var mnb = Vector256.Create((sbyte)k.Mn.ToScalar());
            var mxb = Vector256.Create((sbyte)k.Mx.ToScalar());
            for (; i <= n - 32; i += 32)
            {
                var x = Avx512BW.ConvertToVector512Int16(Vector256.Load(a + i)) + o1;
                var y = Avx512BW.ConvertToVector512Int16(Vector256.Load(b + i)) + o2;
                var pl = Avx512BW.MultiplyLow(x, y);
                var ph = Avx512BW.MultiplyHigh(x, y);
                var p0 = Avx512BW.UnpackLow(pl, ph).AsInt32();
                var p1 = Avx512BW.UnpackHigh(pl, ph).AsInt32();
                var r0 = Avx512F.ConvertToVector512Int32(Vector512.ConvertToSingle(p0) * scale);
                var r1 = Avx512F.ConvertToVector512Int32(Vector512.ConvertToSingle(p1) * scale);
                var w = Avx512BW.AddSaturate(Avx512BW.PackSignedSaturate(r0, r1), off16);
                var bytes = Avx512BW.ConvertToVector256SByteWithSaturation(w);
                Vector256.Min(Vector256.Max(bytes, mnb), mxb).Store(o + i);
            }
        }
        for (; i <= n - 32; i += 32)
        {
            // (x + off) and (y + off) fit int16; their product fits int32 (vpmullw / vpmulhw like XNNPACK's mul16).
            var x = Avx512BW.ConvertToVector512Int16(Vector256.Load(a + i)) + o1;
            var y = Avx512BW.ConvertToVector512Int16(Vector256.Load(b + i)) + o2;
            var pl = Avx512BW.MultiplyLow(x, y);
            var ph = Avx512BW.MultiplyHigh(x, y);
            // Interleave per 128-bit lane, then restore element order with a permute.
            var p0 = Avx512BW.UnpackLow(pl, ph).AsInt32();
            var p1 = Avx512BW.UnpackHigh(pl, ph).AsInt32();
            var r0 = Requantize.StageFp32(p0, Vector512<int>.Zero, scale, lo, hi, outOff);
            var r1 = Requantize.StageFp32(p1, Vector512<int>.Zero, scale, lo, hi, outOff);
            // r0 holds elements {0-3, 8-11, 16-19, 24-27}, r1 {4-7, 12-15, 20-23, 28-31}.
            var w = Avx512BW.PackSignedSaturate(r0, r1); // int16, per 128-bit lane: r0[0..3], r1[0..3] = elements 0..7 etc.
            var bytes = Avx512BW.ConvertToVector256SByteWithSaturation(w);
            bytes.Store(o + i);
        }
        for (; i <= n - 16; i += 16)
        {
            var x = Avx512F.ConvertToVector512Int32(Vector128.Load(a + i)) + k.Off1;
            var y = Avx512F.ConvertToVector512Int32(Vector128.Load(b + i)) + k.Off2;
            Requantize.StoreInt8(o + i, Requantize.StageFp32(x * y, Vector512<int>.Zero, scale, lo, hi, outOff));
        }
        return i;
    }

    /// <summary>XNNPACK qs8-vadd (see <see cref="QuantArithParams.XnnAdd"/>), 16 elements per step.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long AddInt8VecXnn(in Int8Arith k, sbyte* a, sbyte* b, sbyte* o, long n)
    {
        var bias = k.XBias; var ma = k.XMulA; var mb = k.XMulB; var sh = k.XShift; var zp = k.OutOff; var mn = k.Mn; var mx = k.Mx;
        long i = 0;
        for (; i <= n - 16; i += 16)
        {
            var x = Avx512F.ConvertToVector512Int32(Vector128.Load(a + i));
            var y = Avx512F.ConvertToVector512Int32(Vector128.Load(b + i));
            var acc = bias + x * ma + y * mb;
            var v = Avx512F.ShiftRightArithmeticVariable(acc, sh) + zp;
            Requantize.StoreInt8(o + i, Vector512.Min(Vector512.Max(v, mn), mx));
        }
        return i;
    }

    /// <summary>AVX2 form of <see cref="AddInt8VecXnn"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long AddInt8VecXnn256(QuantArithParams p, sbyte* a, sbyte* b, sbyte* o, long n)
    {
        var bias = Vector256.Create(p.XBias); var ma = Vector256.Create(p.XMulA); var mb = Vector256.Create(p.XMulB);
        var sh = Vector256.Create((uint)p.XShift); var zp = Vector256.Create(p.OutputOffset);
        var mn = Vector256.Create(p.ActMin); var mx = Vector256.Create(p.ActMax);
        long i = 0;
        for (; i <= n - 8; i += 8)
        {
            var acc = bias + Load8(a + i) * ma + Load8(b + i) * mb;
            var v = Avx2.ShiftRightArithmeticVariable(acc, sh) + zp;
            Requantize.StoreInt8x8(o + i, Vector256.Min(Vector256.Max(v, mn), mx));
        }
        return i;
    }

    /// <summary>Scalar qs8-vadd (xnn_qs8_vadd_minmax_ukernel__scalar_u1).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int XnnAddScalar(QuantArithParams p, int x, int y)
    {
        int v = ((p.XBias + x * p.XMulA + y * p.XMulB) >> p.XShift) + p.OutputOffset;
        return Math.Min(Math.Max(v, p.ActMin), p.ActMax);
    }

    /// <summary>
    /// Port of XNNPACK's <c>xnn_init_qs8_add_minmax_scalar_params</c> (SUB negates the second input's scale, as
    /// XNNPACK's subtract operator does). Returns false (exact builtin arithmetic stays) for scale ratios XNNPACK
    /// rejects (outside [2^-10, 2^8)), where the delegate would leave the op to the builtin kernel.
    /// </summary>
    public static bool TrySetXnnAdd(QuantArithParams p, TfLiteTensor in1, TfLiteTensor in2, TfLiteTensor output, bool sub)
    {
        p.XnnAdd = false;
        float aScale = in1.Params.Scale / output.Params.Scale;
        float bScale = (sub ? -in2.Params.Scale : in2.Params.Scale) / output.Params.Scale;
        float absA = MathF.Abs(aScale), absB = MathF.Abs(bScale);
        const float lo = 1f / 1024, hi = 256f;
        if (!(absA >= lo && absB >= lo && absA < hi && absB < hi)) return false;
        float maxAbs = MathF.Max(absA, absB);
        int exponent = (int)(BitConverter.SingleToUInt32Bits(maxAbs) >> 23) - 127;
        int shift = 20 - exponent;
        if (shift < 12 || shift > 30) return false;
        static int Mult(float abs, int shift) =>
            (int)MathF.Round(BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(abs) + ((uint)shift << 23)), MidpointRounding.ToEven);
        int ma = Mult(absA, shift), mb = Mult(absB, shift);
        if (float.IsNegative(aScale)) ma = -ma;
        if (float.IsNegative(bScale)) mb = -mb;
        p.XBias = unchecked((1 << (shift - 1)) - ma * in1.Params.ZeroPoint - mb * in2.Params.ZeroPoint);
        p.XMulA = ma;
        p.XMulB = mb;
        p.XShift = shift;
        p.XnnAdd = true;
        return true;
    }

    /// <summary>AVX2 form of <see cref="MulInt8VecFp32"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long MulInt8VecFp32x256(QuantArithParams p, sbyte* a, sbyte* b, sbyte* o, long n)
    {
        var off1 = Vector256.Create(p.Input1Offset); var off2 = Vector256.Create(p.Input2Offset);
        var outOff = Vector256.Create(p.OutputOffset); var scale = Vector256.Create(p.Fp32Scale);
        var lo = Vector256.Create((float)(p.ActMin - p.OutputOffset)); var hi = Vector256.Create((float)(p.ActMax - p.OutputOffset));
        long i = 0;
        for (; i <= n - 8; i += 8)
        {
            var xy = (Load8(a + i) + off1) * (Load8(b + i) + off2);
            Requantize.StoreInt8x8(o + i, Requantize.StageFp32(xy, Vector256<int>.Zero, scale, lo, hi, outOff));
        }
        return i;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long AddInt8Vec(in Int8Arith k, sbyte* a, sbyte* b, sbyte* o, long n)
    {
        var off1 = k.Off1; var off2 = k.Off2; var outOff = k.OutOff; var mn = k.Mn; var mx = k.Mx; var vlsh = k.Lsh;
        var q1 = k.Q1; var q2 = k.Q2; var qo = k.Qo;
        Op op = k.Op;
        long i = 0;
        for (; i <= n - 16; i += 16)
        {
            var x = Avx512F.ShiftLeftLogicalVariable(Avx512F.ConvertToVector512Int32(Vector128.Load(a + i)) + off1, vlsh);
            var y = Avx512F.ShiftLeftLogicalVariable(Avx512F.ConvertToVector512Int32(Vector128.Load(b + i)) + off2, vlsh);
            var sx = Requantize.Apply(x, in q1);
            var sy = Requantize.Apply(y, in q2);
            var sum = op == Op.Add ? sx + sy : sx - sy;
            if (op == Op.SquaredDiff) sum *= sum;
            var r = Requantize.Apply(sum, in qo) + outOff;
            Requantize.StoreInt8(o + i, Vector512.Min(Vector512.Max(r, mn), mx));
        }
        return i;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Load8(sbyte* p) => Avx2.ConvertToVector256Int32(Vector128.CreateScalarUnsafe(Unsafe.ReadUnaligned<long>(p)).AsSByte());

    private static (Vector256<int> M, Vector256<int> L, Vector256<int> R) Q256(int m, int shift) =>
        (Vector256.Create(m), Vector256.Create(shift > 0 ? shift : 0), Vector256.Create(shift > 0 ? 0 : -shift));

    /// <summary>AVX2 form of <see cref="MulInt8Vec"/> (8 lanes; the product of the offset inputs is exact in int32).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long MulInt8Vec256(QuantArithParams p, sbyte* a, sbyte* b, sbyte* o, long n)
    {
        var off1 = Vector256.Create(p.Input1Offset); var off2 = Vector256.Create(p.Input2Offset);
        var outOff = Vector256.Create(p.OutputOffset); var mn = Vector256.Create(p.ActMin); var mx = Vector256.Create(p.ActMax);
        var (qm, ql, qr) = Q256(p.OutputMultiplier, p.OutputShift);
        long i = 0;
        for (; i <= n - 8; i += 8)
        {
            var xy = (Load8(a + i) + off1) * (Load8(b + i) + off2);
            var r = Requantize.Apply256(xy, qm, ql, qr) + outOff;
            Requantize.StoreInt8x8(o + i, Vector256.Min(Vector256.Max(r, mn), mx));
        }
        return i;
    }

    /// <summary>AVX2 form of <see cref="AddInt8Vec"/> (ADD / SUB / SQUARED_DIFFERENCE).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long AddInt8Vec256(Op op, QuantArithParams p, sbyte* a, sbyte* b, sbyte* o, long n)
    {
        var off1 = Vector256.Create(p.Input1Offset); var off2 = Vector256.Create(p.Input2Offset);
        var outOff = Vector256.Create(p.OutputOffset); var mn = Vector256.Create(p.ActMin); var mx = Vector256.Create(p.ActMax);
        var lsh = Vector256.Create((uint)p.LeftShift);
        var (m1, l1, r1) = Q256(p.Input1Multiplier, p.Input1Shift);
        var (m2, l2, r2) = Q256(p.Input2Multiplier, p.Input2Shift);
        var (mo, lo, ro) = Q256(p.OutputMultiplier, p.OutputShift);
        long i = 0;
        for (; i <= n - 8; i += 8)
        {
            var x = Avx2.ShiftLeftLogicalVariable(Load8(a + i) + off1, lsh);
            var y = Avx2.ShiftLeftLogicalVariable(Load8(b + i) + off2, lsh);
            var sx = Requantize.Apply256(x, m1, l1, r1);
            var sy = Requantize.Apply256(y, m2, l2, r2);
            var sum = op == Op.Add ? sx + sy : sx - sy;
            if (op == Op.SquaredDiff) sum *= sum;
            var r = Requantize.Apply256(sum, mo, lo, ro) + outOff;
            Requantize.StoreInt8x8(o + i, Vector256.Min(Vector256.Max(r, mn), mx));
        }
        return i;
    }

    private static void EvalInt8Flat(in Int8Arith k, QuantArithParams p, sbyte* a, sbyte* b, sbyte* o, long n)
    {
        Op op = k.Op;
        if (k.XnnAdd)
        {
            long j = Avx512F.IsSupported ? AddInt8VecXnn(in k, a, b, o, n) : Avx2.IsSupported ? AddInt8VecXnn256(p, a, b, o, n) : 0;
            for (; j < n; j++) o[j] = (sbyte)XnnAddScalar(p, a[j], b[j]);
            return;
        }
        if (k.Fp32)
        {
            long j = Avx512BW.IsSupported ? MulInt8VecFp32(in k, a, b, o, n) : Avx2.IsSupported ? MulInt8VecFp32x256(p, a, b, o, n) : 0;
            for (; j < n; j++)
                o[j] = (sbyte)Requantize.Fp32Scalar((p.Input1Offset + a[j]) * (p.Input2Offset + b[j]), p.Fp32Scale, p.OutputOffset, p.ActMin, p.ActMax);
            return;
        }
        long i = Requantize.IsSupported ? (op == Op.Mul ? MulInt8Vec(in k, a, b, o, n) : AddInt8Vec(in k, a, b, o, n))
            : Requantize.IsSupported256 ? (op == Op.Mul ? MulInt8Vec256(p, a, b, o, n) : AddInt8Vec256(op, p, a, b, o, n))
            : 0;
        for (; i < n; i++)
        {
            int x = a[i], y = b[i], raw;
            if (op == Op.SquaredDiff)
            {
                // squared_difference.cc SquaredDifference(int8_t, int8_t, ArithmeticParams)
                int s1 = (p.Input1Offset + x) * (1 << p.LeftShift);
                int s2 = (p.Input2Offset + y) * (1 << p.LeftShift);
                int sc1 = MultiplyByQuantizedMultiplierSmallerThanOneExp(s1, p.Input1Multiplier, p.Input1Shift);
                int sc2 = MultiplyByQuantizedMultiplierSmallerThanOneExp(s2, p.Input2Multiplier, p.Input2Shift);
                int diff = sc1 - sc2;
                raw = MultiplyByQuantizedMultiplierSmallerThanOneExp(diff * diff, p.OutputMultiplier, p.OutputShift) + p.OutputOffset;
            }
            else if (op == Op.Mul)
            {
                raw = p.OutputOffset + MultiplyByQuantizedMultiplier((p.Input1Offset + x) * (p.Input2Offset + y), p.OutputMultiplier, p.OutputShift);
            }
            else
            {
                int sc1 = MultiplyByQuantizedMultiplierSmallerThanOneExp((p.Input1Offset + x) * (1 << p.LeftShift), p.Input1Multiplier, p.Input1Shift);
                int sc2 = MultiplyByQuantizedMultiplierSmallerThanOneExp((p.Input2Offset + y) * (1 << p.LeftShift), p.Input2Multiplier, p.Input2Shift);
                raw = MultiplyByQuantizedMultiplierSmallerThanOneExp(op == Op.Add ? sc1 + sc2 : sc1 - sc2, p.OutputMultiplier, p.OutputShift) + p.OutputOffset;
            }
            o[i] = (sbyte)Math.Min(p.ActMax, Math.Max(p.ActMin, raw));
        }
    }

    /// <summary>Port of the 8-bit "general quantized path" of add.cc / sub.cc Prepare.</summary>
    /// <summary>squared_difference.cc Prepare (int8).</summary>
    public static QuantArithParams PrepareSquaredDifference(TfLiteTensor in1, TfLiteTensor in2, TfLiteTensor output)
    {
        foreach (var t in new[] { in1, in2, output })
            Ensure(t.Params.ZeroPoint >= sbyte.MinValue && t.Params.ZeroPoint <= sbyte.MaxValue);
        var p = new QuantArithParams
        {
            Input1Offset = -in1.Params.ZeroPoint, Input2Offset = -in2.Params.ZeroPoint, OutputOffset = output.Params.ZeroPoint,
            LeftShift = 7, ActMin = sbyte.MinValue, ActMax = sbyte.MaxValue,
        };
        double twiceMax = 2 * (double)Math.Max(in1.Params.Scale, in2.Params.Scale);
        double r1 = in1.Params.Scale / twiceMax, r2 = in2.Params.Scale / twiceMax;
        double ro = twiceMax * twiceMax / ((1 << p.LeftShift * 2) * (double)output.Params.Scale);
        QuantizeMultiplierSmallerThanOneExp(r1, out p.Input1Multiplier, out p.Input1Shift);
        QuantizeMultiplierSmallerThanOneExp(r2, out p.Input2Multiplier, out p.Input2Shift);
        QuantizeMultiplierSmallerThanOneExp(ro, out p.OutputMultiplier, out p.OutputShift);
        return p;
    }

    public static QuantArithParams PrepareAddSub(TfLiteTensor in1, TfLiteTensor in2, TfLiteTensor output, TfLiteFusedActivation act,
        bool potScaleInt16 = false)
    {
        // add.cc / sub.cc: int16 uses the general path (left_shift 15) unless pot_scale_int16 is set and
        // every scale is a power of two, in which case the symmetric fixed-point POT path is used.
        bool int16 = in1.Type == TfLiteType.Int16 && in2.Type == TfLiteType.Int16 && output.Type == TfLiteType.Int16;
        bool general16 = false;
        if (int16)
        {
            EnsureEq(in1.Params.ZeroPoint, 0);
            EnsureEq(in2.Params.ZeroPoint, 0);
            EnsureEq(output.Params.ZeroPoint, 0);
            general16 = !potScaleInt16;
            int l1 = 0, l2 = 0, lo = 0;
            if (!general16)
                general16 = !(Int16Kernels.CheckedLog2(in1.Params.Scale, out l1) & Int16Kernels.CheckedLog2(in2.Params.Scale, out l2) &
                              Int16Kernels.CheckedLog2(output.Params.Scale, out lo));
            if (!general16)
            {
                var pp = new QuantArithParams { Pot16 = true, Input1Shift = l1 - lo, Input2Shift = l2 - lo };
                Ensure(pp.Input1Shift == 0 || pp.Input2Shift == 0);
                Ensure(pp.Input1Shift <= 0);
                Ensure(pp.Input2Shift <= 0);
                CalculateActivationRangeQuantized(act, output, out pp.ActMin, out pp.ActMax);
                return pp;
            }
        }
        var p = new QuantArithParams
        {
            Input1Offset = -in1.Params.ZeroPoint,
            Input2Offset = -in2.Params.ZeroPoint,
            OutputOffset = output.Params.ZeroPoint,
            LeftShift = general16 ? 15 : 20,
        };
        double twiceMax = 2 * (double)Math.Max(in1.Params.Scale, in2.Params.Scale);
        double r1 = in1.Params.Scale / twiceMax;
        double r2 = in2.Params.Scale / twiceMax;
        double ro = twiceMax / ((double)(1 << p.LeftShift) * output.Params.Scale);
        QuantizeMultiplierSmallerThanOneExp(r1, out p.Input1Multiplier, out p.Input1Shift);
        QuantizeMultiplierSmallerThanOneExp(r2, out p.Input2Multiplier, out p.Input2Shift);
        QuantizeMultiplierSmallerThanOneExp(ro, out p.OutputMultiplier, out p.OutputShift);
        CalculateActivationRangeQuantized(act, output, out p.ActMin, out p.ActMax);
        return p;
    }

    /// <summary>Port of mul.cc quantized Prepare.</summary>
    public static QuantArithParams PrepareMul(TfLiteTensor in1, TfLiteTensor in2, TfLiteTensor output, TfLiteFusedActivation act)
    {
        var p = new QuantArithParams
        {
            Input1Offset = -in1.Params.ZeroPoint,
            Input2Offset = -in2.Params.ZeroPoint,
            OutputOffset = output.Params.ZeroPoint,
        };
        CalculateActivationRangeQuantized(act, output, out p.ActMin, out p.ActMax);
        double real = (double)in1.Params.Scale * in2.Params.Scale / output.Params.Scale;
        QuantizeMultiplier(real, out p.OutputMultiplier, out p.OutputShift);
        return p;
    }

    public enum Op { Add, Sub, Mul, SquaredDiff }

    public static void Eval(Op op, QuantArithParams p, TfLiteTensor in1, TfLiteTensor in2, TfLiteTensor output,
        CpuBackendContext? ctx = null)
    {
        if (p.Pot16)
        {
            EvalPot16(op, p, in1, in2, output);
            return;
        }
        if (op == Op.Mul && output.Type == TfLiteType.Int16)
        {
            // mul.cc: int16 products can overflow int32 unless the quantization is symmetric.
            EnsureEq(p.Input1Offset, 0);
            EnsureEq(p.Input2Offset, 0);
            EnsureEq(p.OutputOffset, 0);
        }
        if (output.Type == TfLiteType.Int8 && (Requantize.IsSupported || Requantize.IsSupported256 || (op == Op.Mul && p.Fp32) ||
                                                (op is Op.Add or Op.Sub && p.XnnAdd)))
        {
            EvalInt8Broadcast(op, p, in1, in2, output, ctx);
            return;
        }
        if (output.Type == TfLiteType.UInt8 && in1.Type == TfLiteType.UInt8 && in2.Type == TfLiteType.UInt8 &&
            ((op == Op.Mul && p.Fp32) || (op is Op.Add or Op.Sub && p.XnnAdd)))
        {
            EvalUInt8Xnn(op, p, in1, in2, output, ctx);
            return;
        }
        if (output.Type == TfLiteType.Int16 && in1.Type == TfLiteType.Int16 && in2.Type == TfLiteType.Int16 &&
            op is Op.Add or Op.Sub or Op.Mul && Requantize.IsSupported256 && !ForceGeneric16 && EvalInt16Rows(op, p, in1, in2, output))
            return;
        EvalGeneric(op, p, in1, in2, output);
    }

    /// <summary>
    /// uint8 ADD / SUB (<see cref="QuantArithParams.XnnAdd"/>: XNNPACK's qu8-vadd / vaddc, the qs8 scheme on zero-extended
    /// values) and MUL (<see cref="QuantArithParams.Fp32"/>: qu8-vmul / vmulc minmax-fp32). Same-shape operands and a
    /// broadcast scalar run 16 / 8 lanes at a time; other broadcasts go element by element.
    /// </summary>
    private static void EvalUInt8Xnn(Op op, QuantArithParams p, TfLiteTensor in1, TfLiteTensor in2, TfLiteTensor output,
        CpuBackendContext? ctx)
    {
        long total = output.NumElements;
        if (total == 0) return;
        long n1 = in1.NumElements, n2 = in2.NumElements;
        if ((n1 == total || n1 == 1) && (n2 == total || n2 == 1))
        {
            var task = new UInt8FlatTask { P = p, Mul = op == Op.Mul, A = in1.Data, B = in2.Data, O = output.Data, N = total, ScalarA = n1 != total, ScalarB = n2 != total };
            int threads = ctx?.EffectiveNumThreads ?? 1;
            if (threads > 1 && total >= 1 << 13) ctx!.ExecuteRanges(threads, (total + 15) / 16, ref task);
            else task.Run(0, (total + 15) / 16);
            return;
        }
        // Broadcast: coalesce dimensions (as EvalInt8Broadcast), then run the innermost dimension as rows, each operand
        // a contiguous run or one value repeated along it.
        int rank = output.Dims.Length;
        Span<long> dims = stackalloc long[Math.Max(rank, 1)];
        Span<long> s1 = stackalloc long[Math.Max(rank, 1)];
        Span<long> s2 = stackalloc long[Math.Max(rank, 1)];
        Span<long> t1 = stackalloc long[Math.Max(rank, 1)];
        Span<long> t2 = stackalloc long[Math.Max(rank, 1)];
        Strides(in1.Dims, output.Dims, t1);
        Strides(in2.Dims, output.Dims, t2);
        int nd = 0;
        for (int k = rank - 1; k >= 0; k--)
        {
            long d = output.Dims[k];
            if (d == 1) continue;
            if (nd > 0 && t1[k] == s1[nd - 1] * dims[nd - 1] && t2[k] == s2[nd - 1] * dims[nd - 1])
            {
                dims[nd - 1] *= d;
                continue;
            }
            dims[nd] = d; s1[nd] = t1[k]; s2[nd] = t2[k];
            nd++;
        }
        if (nd == 0) { dims[0] = 1; s1[0] = 1; s2[0] = 1; nd = 1; }
        if (nd > BcastRank)
        {
            var body = new UInt8XnnBody { A = in1.Data, B = in2.Data, O = output.Data, P = p, Mul = op == Op.Mul };
            BroadcastIter.ForEach2(output.Dims, in1.Dims, in2.Dims, ref body);
            return;
        }
        var rowsTask = new UInt8RowsTask { P = p, Mul = op == Op.Mul, A = in1.Data, B = in2.Data, O = output.Data, Nd = nd };
        for (int k = 0; k < nd; k++) { rowsTask.Dims[k] = dims[k]; rowsTask.S1[k] = s1[k]; rowsTask.S2[k] = s2[k]; }
        long outer = total / dims[0];
        int rowThreads = ctx?.EffectiveNumThreads ?? 1;
        if (rowThreads > 1 && total >= 1 << 15 && outer > 1) ctx!.ExecuteRanges((int)Math.Min(rowThreads, outer), outer, ref rowsTask);
        else rowsTask.Run(0, outer);
    }

    private struct UInt8RowsTask : IRangeTask
    {
        public QuantArithParams P;
        public bool Mul;
        public byte* A, B, O;
        public int Nd;
        public BcastLongs Dims, S1, S2;

        public readonly void Run(long r0, long r1)
        {
            int nd = Nd;
            long inner = Dims[0], a1 = S1[0], a2 = S2[0];
            Span<long> idx = stackalloc long[nd];
            idx.Clear();
            long o1 = 0, o2 = 0, rem = r0;
            for (int k = 1; k < nd; k++)
            {
                idx[k] = rem % Dims[k];
                rem /= Dims[k];
                o1 += idx[k] * S1[k];
                o2 += idx[k] * S2[k];
            }
            for (long r = r0; r < r1; r++)
            {
                UInt8XnnFlat(P, Mul, A + o1, a1 == 0, B + o2, a2 == 0, O + r * inner, inner);
                for (int k = 1; k < nd; k++)
                {
                    o1 += S1[k]; o2 += S2[k];
                    if (++idx[k] < Dims[k]) break;
                    o1 -= S1[k] * Dims[k]; o2 -= S2[k] * Dims[k];
                    idx[k] = 0;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte UInt8XnnScalar(QuantArithParams p, bool mul, int x, int y) => mul
        ? (byte)Requantize.Qu8Scalar((p.Input1Offset + x) * (p.Input2Offset + y), p.Fp32Scale, p.OutputOffset, p.ActMin, p.ActMax)
        : (byte)XnnAddScalar(p, x, y);

    private struct UInt8XnnBody : IBroadcastBody2
    {
        public byte* A, B, O;
        public QuantArithParams P;
        public bool Mul;
        public readonly void Invoke(long i, long i1, long i2) => O[i] = UInt8XnnScalar(P, Mul, A[i1], B[i2]);
    }

    private struct UInt8FlatTask : IRangeTask
    {
        public QuantArithParams P;
        public bool Mul, ScalarA, ScalarB;
        public byte* A, B, O;
        public long N;
        public void Run(long start, long end)
        {
            long s0 = start * 16, e0 = Math.Min(end * 16, N);
            UInt8XnnFlat(P, Mul, ScalarA ? A : A + s0, ScalarA, ScalarB ? B : B + s0, ScalarB, O + s0, e0 - s0);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void UInt8XnnFlat(QuantArithParams p, bool mul, byte* a, bool scalarA, byte* b, bool scalarB, byte* o, long n)
    {
        long i = 0;
        if (Avx512F.IsSupported)
        {
            var bias = Vector512.Create(p.XBias); var ma = Vector512.Create(p.XMulA); var mb = Vector512.Create(p.XMulB);
            var sh = Vector512.Create((uint)p.XShift); var zp = Vector512.Create(p.OutputOffset);
            var mn = Vector512.Create(p.ActMin); var mx = Vector512.Create(p.ActMax);
            var off1 = Vector512.Create(p.Input1Offset); var off2 = Vector512.Create(p.Input2Offset);
            var scale = Vector512.Create(p.Fp32Scale);
            var lo = Vector512.Create((float)(p.ActMin - p.OutputOffset)); var hi = Vector512.Create((float)(p.ActMax - p.OutputOffset));
            var xs = Vector512.Create((int)a[0]); var ys = Vector512.Create((int)b[0]);
            for (; i <= n - 16; i += 16)
            {
                var x = scalarA ? xs : Avx512F.ConvertToVector512Int32(Vector128.Load(a + i));
                var y = scalarB ? ys : Avx512F.ConvertToVector512Int32(Vector128.Load(b + i));
                Vector512<int> v = mul
                    ? Requantize.StageFp32((x + off1) * (y + off2), Vector512<int>.Zero, scale, lo, hi, zp)
                    : Vector512.Min(Vector512.Max(Avx512F.ShiftRightArithmeticVariable(bias + x * ma + y * mb, sh) + zp, mn), mx);
                Avx512F.ConvertToVector128Byte(v).Store(o + i);
            }
        }
        else if (Avx2.IsSupported)
        {
            var bias = Vector256.Create(p.XBias); var ma = Vector256.Create(p.XMulA); var mb = Vector256.Create(p.XMulB);
            var sh = Vector256.Create((uint)p.XShift); var zp = Vector256.Create(p.OutputOffset);
            var mn = Vector256.Create(p.ActMin); var mx = Vector256.Create(p.ActMax);
            var off1 = Vector256.Create(p.Input1Offset); var off2 = Vector256.Create(p.Input2Offset);
            var scale = Vector256.Create(p.Fp32Scale);
            var lo = Vector256.Create((float)(p.ActMin - p.OutputOffset)); var hi = Vector256.Create((float)(p.ActMax - p.OutputOffset));
            var xs = Vector256.Create((int)a[0]); var ys = Vector256.Create((int)b[0]);
            for (; i <= n - 8; i += 8)
            {
                var x = scalarA ? xs : Avx2.ConvertToVector256Int32(a + i);
                var y = scalarB ? ys : Avx2.ConvertToVector256Int32(b + i);
                Vector256<int> v = mul
                    ? Requantize.StageFp32((x + off1) * (y + off2), Vector256<int>.Zero, scale, lo, hi, zp)
                    : Vector256.Min(Vector256.Max(Avx2.ShiftRightArithmeticVariable(bias + x * ma + y * mb, sh) + zp, mn), mx);
                var w = Avx2.PackSignedSaturate(v, v);
                var u = Avx2.PackUnsignedSaturate(w, w);
                *(int*)(o + i) = u.AsInt32().GetElement(0);
                *(int*)(o + i + 4) = u.AsInt32().GetElement(4);
            }
        }
        for (; i < n; i++) o[i] = UInt8XnnScalar(p, mul, scalarA ? a[0] : a[i], scalarB ? b[0] : b[i]);
    }

    /// <summary>Tests: keep int16 ADD / SUB / MUL on the generic (reference) loop.</summary>
    [ThreadStatic] internal static bool ForceGeneric16;

    /// <summary>
    /// int16 ADD / SUB / MUL over rows of the innermost dimension, each operand either a full row or one value
    /// broadcast along it (same arithmetic as <see cref="GenericBody"/>, 8 lanes at a time). Returns false for
    /// broadcasts it does not handle.
    /// </summary>
    private static bool EvalInt16Rows(Op op, QuantArithParams p, TfLiteTensor in1, TfLiteTensor in2, TfLiteTensor output)
    {
        int rank = output.Dims.Length;
        long total = output.NumElements;
        if (total == 0) return true;
        if (rank == 0) { Int16Row(op, p, (short*)in1.Data, 1, (short*)in2.Data, 1, (short*)output.Data, 1); return true; }
        Span<long> t1 = stackalloc long[rank];
        Span<long> t2 = stackalloc long[rank];
        Strides(in1.Dims, output.Dims, t1);
        Strides(in2.Dims, output.Dims, t2);
        long d = output.Dims[rank - 1];
        if (d > 1 && (t1[rank - 1] > 1 || t2[rank - 1] > 1)) return false;
        int sa = d == 1 ? 1 : (int)t1[rank - 1], sb = d == 1 ? 1 : (int)t2[rank - 1];
        if (in1.NumElements == total && in2.NumElements == total)
        {
            Int16Row(op, p, (short*)in1.Data, 1, (short*)in2.Data, 1, (short*)output.Data, total);
            return true;
        }
        if (in1.NumElements == total && in2.NumElements == 1)
        {
            Int16Row(op, p, (short*)in1.Data, 1, (short*)in2.Data, 0, (short*)output.Data, total);
            return true;
        }
        if (in1.NumElements == 1 && in2.NumElements == total)
        {
            Int16Row(op, p, (short*)in1.Data, 0, (short*)in2.Data, 1, (short*)output.Data, total);
            return true;
        }
        Span<int> idx = stackalloc int[rank];
        idx.Clear();
        long o1 = 0, o2 = 0;
        for (long row = 0, rows = total / Math.Max(d, 1); row < rows; row++)
        {
            Int16Row(op, p, (short*)in1.Data + o1, sa, (short*)in2.Data + o2, sb, (short*)output.Data + row * d, d);
            for (int k = rank - 2; k >= 0; k--)
            {
                o1 += t1[k]; o2 += t2[k];
                if (++idx[k] < output.Dims[k]) break;
                o1 -= t1[k] * idx[k]; o2 -= t2[k] * idx[k];
                idx[k] = 0;
            }
        }
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Int16Row(Op op, QuantArithParams p, short* a, int sa, short* b, int sb, short* o, long n)
    {
        long i = 0;
        var off1 = Vector256.Create(p.Input1Offset); var off2 = Vector256.Create(p.Input2Offset);
        var outOff = Vector256.Create(p.OutputOffset); var mn = Vector256.Create(p.ActMin); var mx = Vector256.Create(p.ActMax);
        var (m1, l1, r1) = Q256(p.Input1Multiplier, p.Input1Shift);
        var (m2, l2, r2) = Q256(p.Input2Multiplier, p.Input2Shift);
        var (mo, lo, ro) = Q256(p.OutputMultiplier, p.OutputShift);
        var lsh = Vector256.Create((uint)p.LeftShift);
        var ba = Vector256.Create((int)a[0]); var bb = Vector256.Create((int)b[0]);
        for (; i <= n - 8; i += 8)
        {
            var x = (sa == 0 ? ba : Avx2.ConvertToVector256Int32(a + i)) + off1;
            var y = (sb == 0 ? bb : Avx2.ConvertToVector256Int32(b + i)) + off2;
            Vector256<int> r;
            if (op == Op.Mul) r = Requantize.Apply256(x * y, mo, lo, ro) + outOff;
            else
            {
                var sx = Requantize.Apply256(Avx2.ShiftLeftLogicalVariable(x, lsh), m1, l1, r1);
                var sy = Requantize.Apply256(Avx2.ShiftLeftLogicalVariable(y, lsh), m2, l2, r2);
                r = Requantize.Apply256(op == Op.Add ? sx + sy : sx - sy, mo, lo, ro) + outOff;
            }
            Vector256.Narrow(Vector256.Min(Vector256.Max(r, mn), mx), Vector256<int>.Zero).GetLower().Store(o + i);
        }
        for (; i < n; i++)
        {
            int x = a[sa * i], y = b[sb * i], raw;
            if (op == Op.Mul)
                raw = p.OutputOffset + MultiplyByQuantizedMultiplier((p.Input1Offset + x) * (p.Input2Offset + y), p.OutputMultiplier, p.OutputShift);
            else
            {
                int s1 = (p.Input1Offset + x) * (1 << p.LeftShift);
                int s2 = (p.Input2Offset + y) * (1 << p.LeftShift);
                int sc1 = MultiplyByQuantizedMultiplierSmallerThanOneExp(s1, p.Input1Multiplier, p.Input1Shift);
                int sc2 = MultiplyByQuantizedMultiplierSmallerThanOneExp(s2, p.Input2Multiplier, p.Input2Shift);
                raw = MultiplyByQuantizedMultiplierSmallerThanOneExp(op == Op.Add ? sc1 + sc2 : sc1 - sc2, p.OutputMultiplier, p.OutputShift) + p.OutputOffset;
            }
            o[i] = (short)Math.Min(p.ActMax, Math.Max(p.ActMin, raw));
        }
    }

    // Port note: kept out of Eval so the closure below is only allocated on this (reference) path.
    private static void EvalGeneric(Op op, QuantArithParams p, TfLiteTensor in1, TfLiteTensor in2, TfLiteTensor output)
    {
        var body = new GenericBody
        {
            A = in1.Data, B = in2.Data, O = output.Data, Op = op, P = p,
            TA = in1.Type, TB = in2.Type, TO = output.Type,
        };
        BroadcastIter.ForEach2(output.Dims, in1.Dims, in2.Dims, ref body);
    }

    private struct GenericBody : IBroadcastBody2
    {
        public byte* A, B, O;
        public Op Op;
        public QuantArithParams P;
        public TfLiteType TA, TB, TO;

        private static int Get(byte* d, TfLiteType t, long i) => t switch
        {
            TfLiteType.Int8 => ((sbyte*)d)[i],
            TfLiteType.Int16 => ((short*)d)[i],
            _ => d[i],
        };

        public readonly void Invoke(long i, long i1, long i2)
        {
            var p = P;
            int x = Get(A, TA, i1), y = Get(B, TB, i2);
            int raw;
            if (Op == Op.SquaredDiff)
            {
                // squared_difference.cc SquaredDifference(int8_t, int8_t, ArithmeticParams)
                int s1 = (p.Input1Offset + x) * (1 << p.LeftShift);
                int s2 = (p.Input2Offset + y) * (1 << p.LeftShift);
                int sc1 = MultiplyByQuantizedMultiplierSmallerThanOneExp(s1, p.Input1Multiplier, p.Input1Shift);
                int sc2 = MultiplyByQuantizedMultiplierSmallerThanOneExp(s2, p.Input2Multiplier, p.Input2Shift);
                int diff = sc1 - sc2;
                raw = MultiplyByQuantizedMultiplierSmallerThanOneExp(diff * diff, p.OutputMultiplier, p.OutputShift) + p.OutputOffset;
            }
            else if (Op == Op.Mul)
            {
                // reference_integer_ops::MulElementwise
                int v1 = p.Input1Offset + x, v2 = p.Input2Offset + y;
                raw = p.OutputOffset + MultiplyByQuantizedMultiplier(v1 * v2, p.OutputMultiplier, p.OutputShift);
            }
            else
            {
                // reference_integer_ops::AddFunc / SubFunc (left_shift 20 for 8-bit, 15 for 16-bit)
                int s1 = (p.Input1Offset + x) * (1 << p.LeftShift);
                int s2 = (p.Input2Offset + y) * (1 << p.LeftShift);
                int sc1 = MultiplyByQuantizedMultiplierSmallerThanOneExp(s1, p.Input1Multiplier, p.Input1Shift);
                int sc2 = MultiplyByQuantizedMultiplierSmallerThanOneExp(s2, p.Input2Multiplier, p.Input2Shift);
                int sum = Op == Op.Add ? sc1 + sc2 : sc1 - sc2;
                raw = MultiplyByQuantizedMultiplierSmallerThanOneExp(sum, p.OutputMultiplier, p.OutputShift) + p.OutputOffset;
            }
            int clamped = Math.Min(p.ActMax, Math.Max(p.ActMin, raw));
            if (TO == TfLiteType.Int8) ((sbyte*)O)[i] = (sbyte)clamped;
            else if (TO == TfLiteType.Int16) ((short*)O)[i] = (short)clamped;
            else O[i] = (byte)clamped;
        }
    }
}

internal static unsafe partial class QuantArith
{
    /// <summary>
    /// reference_ops::Add (int16, pot_scale) / Sub16 for same shapes and BroadcastSub16POTSlow otherwise:
    /// gemmlowp F0 saturating add/sub after a rounding right shift of one input.
    /// </summary>
    private static void EvalPot16(Op op, QuantArithParams p, TfLiteTensor in1, TfLiteTensor in2, TfLiteTensor output)
    {
        short* a = (short*)in1.Data, b = (short*)in2.Data, o = (short*)output.Data;
        long n = output.NumElements;
        bool same = in1.NumElements == n && in2.NumElements == n;
        if (op == Op.Sub && !same)
        {
            var body = new Sub16Broadcast { A = a, B = b, O = o, P = p };
            BroadcastIter.ForEach2(output.Dims, in1.Dims, in2.Dims, ref body);
            return;
        }
        EnsureMsg(same, "int16 POT ADD requires equal input shapes.");
        bool shiftFirst = p.Input1Shift != 0;
        short* notShift = shiftFirst ? b : a, shift = shiftFirst ? a : b;
        int rs = shiftFirst ? -p.Input1Shift : -p.Input2Shift;
        for (long i = 0; i < n; i++)
        {
            int scaled = RoundingDivideByPOT((int)shift[i], rs);
            int ready = notShift[i];
            int r = op == Op.Add ? ready + scaled : (shiftFirst ? scaled - ready : ready - scaled);
            r = Math.Clamp(r, short.MinValue, short.MaxValue); // SaturatingAdd / SaturatingSub on int16
            o[i] = (short)Math.Min(p.ActMax, Math.Max(p.ActMin, r));
        }
    }

    private struct Sub16Broadcast : IBroadcastBody2
    {
        public short* A, B, O;
        public QuantArithParams P;

        public readonly void Invoke(long i, long i1, long i2)
        {
            int s1 = RoundingDivideByPOT((int)A[i1], -P.Input1Shift);
            int s2 = RoundingDivideByPOT((int)B[i2], -P.Input2Shift);
            O[i] = (short)Math.Min(P.ActMax, Math.Max(P.ActMin, s1 - s2));
        }
    }
}

internal static unsafe partial class QuantArithVec { }

// ------------------------------------------------------------------- FULLY_CONNECTED / CONV_2D (int8)
internal sealed unsafe class QuantGemmData : IDisposable
{
    public readonly PackedInt8Matrix Packed = new();
    public int[] EffectiveBias = [];
    public int[] Multiplier = [];
    public int[] Shift = [];
    public int[] LeftShift = [], RightShift = [];
    public int OutputOffset, ActMin, ActMax;
    /// <summary>Per-channel FC only: s_in·s_w[n]/s_out (reference float-scale requantization).</summary>
    public double[]? FloatScale;
    /// <summary>uint8 operands: weights packed as w − 128, raw uint8 A rows, row-sum correction.</summary>
    public bool UInt8;
    public int RowCoef;
    /// <summary>uint8 FULLY_CONNECTED in exact mode: reference_ops::FullyConnected's double-scale rounding.</summary>
    public bool ReferenceUInt8;
    /// <summary>int8 output requantized like ruy (<see cref="RuyRequantEpilogue"/>).</summary>
    public bool Ruy;

    /// <summary>Packs uint8 weights as (w − 128) int8.</summary>
    public void PackUInt8(byte* w, int n, int k, int ldw)
    {
        sbyte* tmp = (sbyte*)WeightScratch.Ensure((long)n * k);
        for (int r = 0; r < n; r++)
            for (int i = 0; i < k; i++) tmp[(long)r * k + i] = (sbyte)(w[(long)r * ldw + i] ^ 0x80);
        Packed.Pack(tmp, n, k, k);
    }
    public readonly NativeScratch Scratch = new();
    public readonly NativeScratch WeightScratch = new();
    /// <summary>The filter or the bias is not constant: weights are packed and biases folded in every Eval.</summary>
    public bool NonConstantFilter, NonConstantBias;

    public Int8OutputStage Stage(int* eb, int* m, int* s, int* ls, int* rs) => new()
    {
        EffectiveBias = eb, Multiplier = m, Shift = s, LeftShift = ls, RightShift = rs,
        OutputOffset = OutputOffset, ActMin = ActMin, ActMax = ActMax, Scale = FastScale,
    };

    /// <summary>XNNPACK fp32 requantization scales (unmanaged, <see cref="FastScaleCount"/> floats), or null in
    /// exact mode (<see cref="CpuBackendContext.ExactRequantization"/>).</summary>
    public float* FastScale;
    public int FastScaleCount;

    /// <summary>Sets (fast) or clears <see cref="FastScale"/>: s_in·s_w[c]/s_out in float for channels
    /// [<paramref name="c0"/>, c0 + n) of the filter's quantization.</summary>
    public void SetFastScale(bool fast, TfLiteTensor input, TfLiteTensor filter, TfLiteTensor output, int c0, int n)
    {
        FreeFastScale();
        if (!fast) return;
        FastScale = (float*)NativeMemory.AlignedAlloc((nuint)(n * 4 + 64), 64);
        FastScaleCount = n;
        Requantize.Fp32Scales(input, filter, output, c0, new Span<float>(FastScale, n));
    }

    private void FreeFastScale()
    {
        if (FastScale != null) NativeMemory.AlignedFree(FastScale);
        FastScale = null;
        FastScaleCount = 0;
    }
    public nint PackedSource;
    public void Dispose()
    {
        Packed.Dispose();
        Scratch.Dispose();
        WeightScratch.Dispose();
        FreeFastScale();
    }

    /// <summary>Computes multipliers and effective biases. Weights must already be packed.</summary>
    public void SetupOutputStage(TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias, TfLiteTensor output, int n,
        int[] multipliers, int[] shifts)
    {
        Multiplier = multipliers;
        Shift = shifts;
        LeftShift = new int[n];
        RightShift = new int[n];
        Requantize.SplitShifts(shifts, LeftShift, RightShift);
        EffectiveBias = new int[n];
        OutputOffset = output.Params.ZeroPoint;
        if (Packed.N == n) ComputeEffectiveBias(input, filter, bias, n);
    }

    /// <summary>Folds the bias and the zero-point corrections (which need the packed row sums) into EffectiveBias.</summary>
    public void ComputeEffectiveBias(TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias, int n)
    {
        int inputOffset = -input.Params.ZeroPoint;
        int* b = bias != null ? (int*)bias.Data : null;
        if (UInt8)
        {
            // Raw uint8 x times packed (w − 128): see UInt8RequantEpilogue for the decomposition.
            int weightOffset = -filter.Params.ZeroPoint;
            int k = Packed.K;
            RowCoef = 128 + weightOffset;
            for (int i = 0; i < n; i++)
                EffectiveBias[i] = unchecked((b != null ? b[i] : 0) + inputOffset * (Packed.RowSums[i] + 128 * k) + k * inputOffset * weightOffset);
        }
        else
        {
            for (int i = 0; i < n; i++)
                EffectiveBias[i] = unchecked((b != null ? b[i] : 0) + (inputOffset - 128) * Packed.RowSums[i]);
        }
    }
}

internal static unsafe class QuantFullyConnected
{
    public static void Prepare(TfLiteContext c, TfLiteNode n, TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias,
        TfLiteTensor output, TfLiteFullyConnectedParams p, QuantGemmData data)
    {
        bool u8 = input.Type == TfLiteType.UInt8;
        EnsureMsg((input.Type == TfLiteType.Int8 && filter.Type == TfLiteType.Int8 && output.Type == TfLiteType.Int8) ||
                  (u8 && filter.Type == TfLiteType.UInt8 && output.Type is TfLiteType.UInt8 or TfLiteType.Int16),
            $"FULLY_CONNECTED: {input.Type.GetName()} x {filter.Type.GetName()} -> {output.Type.GetName()} is not supported yet by the C# port.");
        EnsureMsg(p.WeightsFormat == TfLiteFullyConnectedWeightsFormat.Default,
            "Shuffled FULLY_CONNECTED weights are not supported yet by the C# port.");
        EnsureEq((int)input.Quantization.Type, (int)TfLiteQuantizationType.AffineQuantization);
        EnsureEq((int)filter.Quantization.Type, (int)TfLiteQuantizationType.AffineQuantization);
        if (bias != null) EnsureTypesEq(bias.Type, TfLiteType.Int32);
        data.NonConstantFilter = !IsConstantTensor(filter);
        data.NonConstantBias = bias != null && !IsConstantTensor(bias);
        var affine = filter.Quantization.Affine!;
        int units = filter.Dims[0];
        var mult = new int[units];
        var shift = new int[units];
        if (affine.Scale.Length > 1)
        {
            Ensure(!u8);
            EnsureEq(affine.QuantizedDimension, 0);
            EnsureEq(affine.Scale.Length, units);
            for (int i = 0; i < units; i++)
                QuantizeMultiplier((double)input.Params.Scale * affine.Scale[i] / output.Params.Scale, out mult[i], out shift[i]);
            // FullyConnectedPerChannelInt8 (kReference) rescales with doubles, not the multipliers.
            data.FloatScale = new double[units];
            for (int i = 0; i < units; i++)
                data.FloatScale[i] = (double)input.Params.Scale * (double)affine.Scale[i] / (double)output.Params.Scale;
        }
        else
        {
            double real = GetQuantizedConvolutionMultiplier(input, filter, bias, output);
            QuantizeMultiplier(real, out int m, out int e);
            Array.Fill(mult, m);
            Array.Fill(shift, e);
            // reference_ops::FullyConnected (int8, and uint8 -> uint8 / int16) also rescales with a double scale.
            data.FloatScale = new double[units];
            Array.Fill(data.FloatScale, (double)input.Params.Scale * (double)filter.Params.Scale / (double)output.Params.Scale);
        }
        CalculateActivationRangeQuantized(p.Activation, output, out data.ActMin, out data.ActMax);
        data.UInt8 = u8;
        if (data.NonConstantFilter) data.PackedSource = 0;
        else if (data.PackedSource != (nint)filter.Data || data.Packed.N != units || data.Packed.K != filter.Dims[1])
        {
            PackFilter(filter, data);
        }
        data.SetupOutputStage(input, filter, bias, output, units, mult, shift);
        // Port note: the default fp32 requantization replaces the reference kernels' double-precision scaling
        // (int8: XNNPACK's qs8 / qc8w FULLY_CONNECTED; uint8 -> uint8: its qu8 one; uint8 -> int16 is not delegated).
        bool fast = !c.CpuBackendContext.ExactRequantization && (!u8 || output.Type == TfLiteType.UInt8);
        data.ReferenceUInt8 = u8 && c.CpuBackendContext.ExactRequantization;
        data.SetFastScale(fast, input, filter, output, 0, units);
        if (fast) XnnActivationRangeQuantized(p.Activation, output, ref data.ActMin, ref data.ActMax);
    }

    private static void PackFilter(TfLiteTensor filter, QuantGemmData data)
    {
        int units = filter.Dims[0], k = filter.Dims[1];
        if (data.UInt8) data.PackUInt8(filter.Data, units, k, k);
        else data.Packed.Pack((sbyte*)filter.Data, units, k, k);
        data.PackedSource = (nint)filter.Data;
    }

    public static void Eval(TfLiteContext c, TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias, TfLiteTensor output,
        QuantGemmData data)
    {
        int k = filter.Dims[1], units = filter.Dims[0];
        // Port note: upstream's gemm reads non-constant weights in place (lhs_cacheable = false); the
        // port repacks them, and refolds the biases, on every Eval.
        if (data.NonConstantFilter) PackFilter(filter, data);
        if (data.NonConstantFilter || data.NonConstantBias) data.ComputeEffectiveBias(input, filter, bias, units);
        int batches = (int)(input.NumElements / k);
        int kp = data.Packed.Kp;
        if (data.UInt8)
        {
            // fully_connected.cc EvalQuantized<uint8>: reference_ops::FullyConnected (uint8 or int16 output).
            fixed (int* eb = data.EffectiveBias) fixed (int* m = data.Multiplier) fixed (int* s = data.Shift)
            fixed (int* ls = data.LeftShift) fixed (int* rs = data.RightShift) fixed (double* fs = data.FloatScale)
            {
                var src = new FlipA { Src = (sbyte*)input.Data, LdSrc = k, K = k, Kp = kp, Xor = 0 };
                var epi = new UInt8RequantEpilogue
                {
                    Stage = data.Stage(eb, m, s, ls, rs), RowCoef = data.RowCoef, C = output.Data, Ldc = units,
                    Int16Output = output.Type == TfLiteType.Int16, Qu8 = output.Type == TfLiteType.UInt8,
                    // Exact mode: the reference kernel's double scale (default mode: XNNPACK's fp32 stage, or the
                    // multiplier for int16 output, which the delegate does not take).
                    FloatScale = data.ReferenceUInt8 ? fs : null,
                };
                GemmInt8.Run(batches, units, in src, data.Packed, in epi, c.CpuBackendContext);
            }
            return;
        }
        byte* a = data.Scratch.Ensure((long)batches * kp);
        GemmInt8.ToUnsignedPadded((sbyte*)input.Data, batches, k, k, a, kp);
        if (data.FloatScale != null && data.FastScale == null)
        {
            fixed (int* eb = data.EffectiveBias) fixed (double* fs = data.FloatScale)
            {
                var epi = new FloatScaleEpilogue
                {
                    C = (sbyte*)output.Data, Ldc = units, EffectiveBias = eb, Scale = fs,
                    OutputOffset = data.OutputOffset, ActMin = data.ActMin, ActMax = data.ActMax,
                };
                GemmInt8.Run(batches, units, a, kp, data.Packed, in epi, c.CpuBackendContext);
            }
            return;
        }
        fixed (int* eb = data.EffectiveBias) fixed (int* m = data.Multiplier) fixed (int* s = data.Shift)
        fixed (int* ls = data.LeftShift) fixed (int* rs = data.RightShift)
        {
            GemmInt8.Run(batches, units, a, kp, data.Packed, data.Stage(eb, m, s, ls, rs), (sbyte*)output.Data, units, c.CpuBackendContext);
        }
    }
}

internal static unsafe class QuantConv
{
    public sealed class Data : IDisposable
    {
        public QuantGemmData[] Groups = [];
        public void Dispose() { foreach (var g in Groups) g.Dispose(); }
    }

    /// <param name="ruy">Default mode, int4 filters (not delegated): upstream's builtin optimized kernel,
    /// optimized_integer_ops::ConvPerChannel, requantizes in ruy (cpu_backend_gemm on x86); grouped convolutions run
    /// reference_integer_ops::ConvPerChannel there.</param>
    public static void Prepare(TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias, TfLiteTensor output,
        TfLiteConvParams p, int groups, Data data, bool fastRequantization, bool ruy = false)
    {
        bool u8 = input.Type == TfLiteType.UInt8;
        EnsureMsg((input.Type == TfLiteType.Int8 && filter.Type == TfLiteType.Int8) || (u8 && filter.Type == TfLiteType.UInt8),
            $"CONV_2D: {input.Type.GetName()} x {filter.Type.GetName()} is not supported yet by the C# port.");
        EnsureMsg(IsConstantTensor(filter), "Non-constant quantized CONV_2D filters are not supported yet by the C# port.");
        output.Type = input.Type;
        if (bias != null) EnsureTypesEq(bias.Type, TfLiteType.Int32);
        int outC = filter.Dims[0];
        var mult = new int[outC];
        var shift = new int[outC];
        PopulateConvolutionQuantizationParams(input, filter, bias, output, p.Activation, out _, out _,
            out int actMin, out int actMax, mult, shift, outC);
        int cg = outC / groups;
        int kg = filter.Dims[1] * filter.Dims[2] * filter.Dims[3];
        if (data.Groups.Length != groups)
        {
            data.Dispose();
            data.Groups = Enumerable.Range(0, groups).Select(_ => new QuantGemmData()).ToArray();
        }
        for (int g = 0; g < groups; g++)
        {
            var gd = data.Groups[g];
            sbyte* w = (sbyte*)filter.Data + (long)g * cg * kg;
            if (gd.PackedSource != (nint)w || gd.UInt8 != u8)
            {
                gd.UInt8 = u8;
                if (u8) gd.PackUInt8((byte*)w, cg, kg, kg);
                else gd.Packed.Pack(w, cg, kg, kg);
                gd.PackedSource = (nint)w;
            }
            var gb = bias != null ? new TfLiteTensor { Type = TfLiteType.Int32, Data = bias.Data + (long)g * cg * 4, Dims = [cg], Bytes = cg * 4 } : null;
            gd.SetupOutputStage(input, filter, gb, output, cg, mult[(g * cg)..((g + 1) * cg)], shift[(g * cg)..((g + 1) * cg)]);
            gd.ActMin = actMin;
            gd.ActMax = actMax;
            // Default mode: XNNPACK's qs8 / qc8w and qu8 "minmax-fp32" convolutions.
            gd.SetFastScale(fastRequantization, input, filter, output, g * cg, cg);
            if (fastRequantization) XnnActivationRangeQuantized(p.Activation, output, ref gd.ActMin, ref gd.ActMax);
            gd.Ruy = ruy && !fastRequantization && groups == 1 && !u8;
        }
    }

    public static void Eval(TfLiteContext c, TfLiteTensor input, TfLiteTensor filter, TfLiteTensor output, TfLiteConvParams p,
        TfLitePaddingValues pad, Data data)
    {
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], inC = input.Dims[3];
        int fh = filter.Dims[1], fw = filter.Dims[2], fc = filter.Dims[3];
        int outH = output.Dims[1], outW = output.Dims[2], outC = output.Dims[3];
        int groups = data.Groups.Length, cg = outC / groups;
        int kg = fh * fw * fc;
        int rows = outH * outW;
        bool u8 = input.Type == TfLiteType.UInt8;
        // Padding with the input zero point contributes (zp + input_offset)·w = 0, like the reference skip.
        byte padValue = u8 ? (byte)input.Params.ZeroPoint : (byte)(input.Params.ZeroPoint + 128);
        byte xor = u8 ? (byte)0 : (byte)0x80;
        bool pointwise = fh == 1 && fw == 1 && p.StrideHeight == 1 && p.StrideWidth == 1 && groups == 1;
        var ctx = c.CpuBackendContext;
        for (int g = 0; g < groups; g++)
        {
            var gd = data.Groups[g];
            int kp = gd.Packed.Kp;
            for (int b = 0; b < batches; b++)
            {
                sbyte* inB = (sbyte*)input.Data + (long)b * inH * inW * inC;
                sbyte* outB = (sbyte*)output.Data + (long)b * rows * outC + g * cg;
                fixed (int* eb = gd.EffectiveBias) fixed (int* m = gd.Multiplier) fixed (int* s = gd.Shift)
                fixed (int* ls = gd.LeftShift) fixed (int* rs = gd.RightShift)
                {
                    var stage = gd.Stage(eb, m, s, ls, rs);
                    var u8epi = new UInt8RequantEpilogue { Stage = stage, RowCoef = gd.RowCoef, C = (byte*)outB, Ldc = outC, Qu8 = true };
                    var ruyEpi = new RuyRequantEpilogue { Stage = stage, C = outB, Ldc = outC };
                    if (pointwise)
                    {
                        var src = new FlipA { Src = inB, LdSrc = inC, K = inC, Kp = kp, Xor = xor };
                        if (u8) GemmInt8.Run(rows, cg, in src, gd.Packed, in u8epi, ctx);
                        else if (gd.Ruy) GemmInt8.Run(rows, cg, in src, gd.Packed, in ruyEpi, ctx);
                        else GemmInt8.Run(rows, cg, in src, gd.Packed, stage, outB, outC, ctx);
                    }
                    else
                    {
                        var src = new Im2ColA
                        {
                            In = inB, InH = inH, InW = inW, InC = inC, CStart = g * fc, Fc = fc, Fh = fh, Fw = fw,
                            Sh = p.StrideHeight, Sw = p.StrideWidth, Dh = p.DilationHeightFactor, Dw = p.DilationWidthFactor,
                            PadH = pad.Height, PadW = pad.Width, OutW = outW, Kg = kg, Kp = kp, PadValue = padValue, Xor = xor,
                        };
                        if (u8) GemmInt8.Run(rows, cg, in src, gd.Packed, in u8epi, ctx);
                        else if (gd.Ruy) GemmInt8.Run(rows, cg, in src, gd.Packed, in ruyEpi, ctx);
                        else GemmInt8.Run(rows, cg, in src, gd.Packed, stage, outB, outC, ctx);
                    }
                }
            }
        }
    }

    private static Vector512<byte> ByteIota { [MethodImpl(MethodImplOptions.AggressiveInlining)] get => Vector512.Create(
        (byte)0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
        32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63); }

    /// <summary>im2col rows (one per output pixel) built inside the GEMM tiles; see <see cref="IInt8ASource"/>.</summary>
    internal struct Im2ColA : IInt8ASource
    {
        public sbyte* In;
        public int InH, InW, InC, CStart, Fc, Fh, Fw, Sh, Sw, Dh, Dw, PadH, PadW, OutW, Kg, Kp;
        public byte PadValue;
        /// <summary>0x80 for int8 inputs (x + 128); 0 for uint8 inputs, copied unchanged.</summary>
        public byte Xor;
        public readonly int Lda => Kp;
        public readonly byte* Rows(int m0, int rows, byte* scratch)
        {
            Im2Col(in this, m0, rows, scratch);
            return scratch;
        }
    }

    /// <summary>im2col in the (x + 128) unsigned domain; padding with the input zero point makes
    /// out-of-image taps contribute W·(zp + input_offset) = 0, exactly as the reference kernel skips them.</summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveOptimization)]
    private static void Im2Col(in Im2ColA a, int m0, int count, byte* col)
    {
        sbyte* inB = a.In;
        int inH = a.InH, inW = a.InW, inC = a.InC, fc = a.Fc, fh = a.Fh, fw = a.Fw, kp = a.Kp, kg = a.Kg;
        int n = fw * fc;
        bool contiguousTaps = a.Dw == 1 && fc == inC && n <= 64 && Avx512BW.IsSupported;
        var m = Vector512.LessThan(ByteIota, Vector512.Create((byte)Math.Min(n, 64)));
        var m16 = m.GetLower().GetLower();
        var xor = Vector512.Create(a.Xor);
        // A whole 16-byte store per filter row when the taps fit: later rows overwrite the spill, and the last one's lands
        // in the zero padding (rewritten below), the next output row or the GEMM scratch's spare bytes.
        bool short16 = n <= 16 && Avx512BW.VL.IsSupported;
        byte* inEnd = (byte*)inB + (long)inH * inW * inC;
        long rowStride = (long)a.Dh * inW * inC;
        var xor16 = Vector128.Create(a.Xor);
        int oy = m0 / a.OutW, ox = m0 % a.OutW;
        for (int r = 0; r < count; r++, ox++)
        {
            if (ox == a.OutW) { ox = 0; oy++; }
            byte* dst = col + (long)r * kp;
            int iy0 = oy * a.Sh - a.PadH, ix0 = ox * a.Sw - a.PadW;
            bool rowContiguous = contiguousTaps && ix0 >= 0 && ix0 + fw <= inW;
            if (rowContiguous && short16 && iy0 >= 0 && iy0 + (fh - 1) * a.Dh < inH)
            {
                // Interior pixel with short tap rows: fh plain 16-byte copies.
                byte* s0 = (byte*)(inB + ((long)iy0 * inW + ix0) * inC);
                if (s0 + (fh - 1) * rowStride + 16 <= inEnd)
                {
                    for (int ky = 0; ky < fh; ky++) (Vector128.Load(s0 + ky * rowStride) ^ xor16).Store(dst + ky * n);
                    for (int kk = kg; kk < kp; kk++) dst[kk] = 0;
                    continue;
                }
            }
            for (int ky = 0; ky < fh; ky++)
            {
                int iy = iy0 + ky * a.Dh;
                if (rowContiguous && (uint)iy < (uint)inH)
                {
                    // The fw taps of this row are fw·C contiguous input bytes: one masked copy.
                    byte* s = (byte*)(inB + ((long)iy * inW + ix0) * inC);
                    if (short16)
                    {
                        // A plain 16-byte load while it stays inside the image (masked loads stall here); bytes past
                        // the taps are spill, overwritten as above.
                        var v16 = s + 16 <= inEnd ? Vector128.Load(s) : Avx512BW.VL.MaskLoad(s, m16, Vector128<byte>.Zero);
                        (v16 ^ xor.GetLower().GetLower()).Store(dst + ky * n);
                        continue;
                    }
                    var v = Avx512BW.MaskLoad(s, m, Vector512<byte>.Zero) ^ xor;
                    Avx512BW.MaskStore(dst + ky * n, m, v);
                    continue;
                }
                for (int kx = 0; kx < fw; kx++)
                {
                    int ix = ix0 + kx * a.Dw;
                    byte* d = dst + (ky * fw + kx) * fc;
                    if ((uint)iy < (uint)inH && (uint)ix < (uint)inW)
                    {
                        byte* s = (byte*)(inB + ((long)iy * inW + ix) * inC + a.CStart);
                        int ch = 0;
                        var flip = Vector128.Create(a.Xor);
                        for (; ch <= fc - 16; ch += 16) (Vector128.Load(s + ch) ^ flip).Store(d + ch);
                        for (; ch < fc; ch++) d[ch] = (byte)(s[ch] ^ a.Xor);
                    }
                    else
                    {
                        new Span<byte>(d, fc).Fill(a.PadValue);
                    }
                }
            }
            for (int kk = kg; kk < kp; kk++) dst[kk] = 0;
        }
    }
}


// ------------------------------------------------------------------- DEPTHWISE_CONV_2D (int8)
internal static unsafe partial class QuantDepthwise
{
    /// <summary>Tests: run the reference uint8 loop (per thread).</summary>
    [ThreadStatic] internal static bool ForceReference;

    public sealed class Data
    {
        public int[] Multiplier = [], Shift = [], LeftShift = [], RightShift = [];
        public int ActMin, ActMax;
        /// <summary>
        /// Filter widened to int32 [fh*fw, outC] with zero high halves (constant filters only), so that
        /// vpmaddwd on (x + input_offset, which fits int16) computes exactly (x + offset)·f per lane.
        /// </summary>
        public int[]? Filter32;
        public nint FilterSource;
        /// <summary>Channel count rounded up to 16; per-channel arrays below are zero-padded to it.</summary>
        public int OutCp;
        public int[] MultP = [], LsP = [], RsP = [], BiasP = [];
        /// <summary>Paired-tap kernel state (QuantDepthwisePaired.cs), null when it does not apply.</summary>
        public PairedData? Paired;
        /// <summary>uint8 operands (per-tensor): filter values enter as w + FilterOffset.</summary>
        public bool UInt8;
        public int FilterOffset;
        /// <summary>fp32 requantization scales padded to <see cref="OutCp"/>, null in exact mode.</summary>
        public float[]? ScaleP;
        /// <summary>
        /// int8 channels [0, NeonChannels) requantized like optimized_ops::Quantize's NEON loop as upstream's x86 builds run
        /// it (NEON_2_SSE: vqrdmulh, then a rounding right shift, both half up; <see cref="QuantMean.MultiplyByQuantizedMultiplierNeon"/>),
        /// the rest with MultiplyByQuantizedMultiplier. Set for the builtin optimized kernel's arithmetic (default mode,
        /// int4 / int2 filters, which the XNNPACK delegate does not take); 0 for the reference kernel's.
        /// </summary>
        public int NeonChannels;
    }

    public static void Prepare(TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias, TfLiteTensor output,
        TfLiteDepthwiseConvParams p, Data data, bool fastRequantization, bool builtinOptimized = false)
    {
        bool u8 = input.Type == TfLiteType.UInt8;
        EnsureMsg((input.Type == TfLiteType.Int8 && filter.Type == TfLiteType.Int8) || (u8 && filter.Type == TfLiteType.UInt8),
            $"DEPTHWISE_CONV_2D: {input.Type.GetName()} x {filter.Type.GetName()} is not supported yet by the C# port.");
        output.Type = input.Type;
        data.UInt8 = u8;
        data.FilterOffset = u8 ? -filter.Params.ZeroPoint : 0;
        if (bias != null) EnsureTypesEq(bias.Type, TfLiteType.Int32);
        int outC = filter.Dims[3];
        data.Multiplier = new int[outC];
        data.Shift = new int[outC];
        PopulateConvolutionQuantizationParams(input, filter, bias, output, p.Activation, out _, out _,
            out data.ActMin, out data.ActMax, data.Multiplier, data.Shift, outC);
        data.LeftShift = new int[outC];
        data.RightShift = new int[outC];
        Requantize.SplitShifts(data.Shift, data.LeftShift, data.RightShift);
        int outCp = (outC + 15) & ~15;
        data.OutCp = outCp;
        data.MultP = new int[outCp]; data.LsP = new int[outCp]; data.RsP = new int[outCp]; data.BiasP = new int[outCp];
        data.Multiplier.CopyTo(data.MultP, 0); data.LeftShift.CopyTo(data.LsP, 0); data.RightShift.CopyTo(data.RsP, 0);
        data.ScaleP = null;
        if (fastRequantization)
        {
            // XNNPACK's qs8 / qc8w and qu8 "minmax-fp32" depthwise convolutions.
            data.ScaleP = new float[outCp];
            Requantize.Fp32Scales(input, filter, output, 0, data.ScaleP.AsSpan(0, outC));
            XnnActivationRangeQuantized(p.Activation, output, ref data.ActMin, ref data.ActMax);
        }
        // optimized_integer_ops::DepthwiseConvPerChannel -> optimized_ops::Quantize: NEON blocks of 8 channels.
        data.NeonChannels = builtinOptimized && !fastRequantization && !u8 ? outC / 8 * 8 : 0;
        if (p.DepthMultiplier <= 1 && input.Dims[3] == outC && PairedSupported && IsConstantTensor(filter)) PreparePaired(filter, data);
        else data.Paired = null;
        if (u8 || data.NeonChannels > 0)
        {
            data.Filter32 = null; // the int8 RowsVec path does not apply
            data.FilterSource = 0;
        }
        else if (IsConstantTensor(filter) && data.FilterSource != (nint)filter.Data)
        {
            int taps = filter.Dims[1] * filter.Dims[2];
            data.Filter32 = new int[taps * outCp];
            for (int t = 0; t < taps; t++)
                for (int c = 0; c < outC; c++)
                    data.Filter32[t * outCp + c] = (ushort)(short)((sbyte*)filter.Data)[(long)t * outC + c];
            data.FilterSource = (nint)filter.Data;
        }
    }

    /// <summary>Port of reference_ops::DepthwiseConv (uint8, per-tensor quantization).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void EvalUInt8Reference(byte* inp, byte* flt, int* bs, byte* outp, int batches, int inH, int inW, int inC,
        int fh, int fw, int outH, int outW, int outC, int dm, TfLiteDepthwiseConvParams p, TfLitePaddingValues pad,
        int inputOffset, int filterOffset, int outputOffset, Data data)
    {
        int mult = data.Multiplier[0], shift = data.Shift[0];
        // Default mode: XNNPACK's qu8 fp32 requantization (same integer sums).
        float[]? fp32 = data.ScaleP;
        if (!ForceReference && outC <= 4096)
        {
            // Same integer sums per output channel, accumulated tap by tap over a row of outC int32 values
            // (integer addition: identical to the reference order-by-tap sum).
            int* acc = stackalloc int[outC];
            for (int b = 0; b < batches; b++)
                for (int oy = 0; oy < outH; oy++)
                    for (int ox = 0; ox < outW; ox++)
                    {
                        int ix0 = ox * p.StrideWidth - pad.Width, iy0 = oy * p.StrideHeight - pad.Height;
                        new Span<int>(acc, outC).Clear();
                        for (int fy = 0; fy < fh; fy++)
                        {
                            int iy = iy0 + p.DilationHeightFactor * fy;
                            if ((uint)iy >= (uint)inH) continue;
                            for (int fx = 0; fx < fw; fx++)
                            {
                                int ix = ix0 + p.DilationWidthFactor * fx;
                                if ((uint)ix >= (uint)inW) continue;
                                byte* xr = inp + (((long)b * inH + iy) * inW + ix) * inC;
                                byte* fr = flt + ((long)fy * fw + fx) * outC;
                                for (int ic = 0, oc = 0; ic < inC; ic++)
                                {
                                    int iv = xr[ic] + inputOffset;
                                    for (int m = 0; m < dm; m++, oc++) acc[oc] += (fr[oc] + filterOffset) * iv;
                                }
                            }
                        }
                        byte* o = outp + (((long)b * outH + oy) * outW + ox) * outC;
                        for (int oc = 0; oc < outC; oc++)
                        {
                            int v = acc[oc];
                            if (bs != null) v += bs[oc];
                            if (fp32 != null)
                            {
                                o[oc] = (byte)Requantize.Qu8Scalar(v, fp32[oc], outputOffset, data.ActMin, data.ActMax);
                                continue;
                            }
                            v = MultiplyByQuantizedMultiplier(v, mult, shift) + outputOffset;
                            o[oc] = (byte)Math.Min(Math.Max(v, data.ActMin), data.ActMax);
                        }
                    }
            return;
        }
        for (int b = 0; b < batches; b++)
            for (int oy = 0; oy < outH; oy++)
                for (int ox = 0; ox < outW; ox++)
                    for (int ic = 0; ic < inC; ic++)
                        for (int m = 0; m < dm; m++)
                        {
                            int oc = m + ic * dm;
                            int ix0 = ox * p.StrideWidth - pad.Width, iy0 = oy * p.StrideHeight - pad.Height;
                            int acc = 0;
                            for (int fy = 0; fy < fh; fy++)
                                for (int fx = 0; fx < fw; fx++)
                                {
                                    int ix = ix0 + p.DilationWidthFactor * fx, iy = iy0 + p.DilationHeightFactor * fy;
                                    if ((uint)ix >= (uint)inW || (uint)iy >= (uint)inH) continue;
                                    int iv = inp[(((long)b * inH + iy) * inW + ix) * inC + ic];
                                    int fv = flt[((long)fy * fw + fx) * outC + oc];
                                    acc += (fv + filterOffset) * (iv + inputOffset);
                                }
                            if (bs != null) acc += bs[oc];
                            if (fp32 != null) acc = Requantize.Qu8Scalar(acc, fp32[oc], outputOffset, data.ActMin, data.ActMax);
                            else
                            {
                                acc = MultiplyByQuantizedMultiplier(acc, mult, shift) + outputOffset;
                                acc = Math.Min(Math.Max(acc, data.ActMin), data.ActMax);
                            }
                            outp[(((long)b * outH + oy) * outW + ox) * outC + oc] = (byte)acc;
                        }
    }

    private struct RowsVecTask : IRangeTask
    {
        public DwArgs A;
        public void Run(long start, long end) => RowsVec(in A, (int)start, (int)end);
    }

    private struct DwArgs
    {
        public sbyte* In, Out;
        public int* Filter, Bias, Mult, Ls, Rs;
        /// <summary>fp32 requantization scales (padded), null for the exact stage.</summary>
        public float* Scale;
        public int InH, InW, InC, Fh, Fw, OutH, OutW, OutC, OutCp, Sh, Sw, Dh, Dw, PadH, PadW, InputOffset, OutputOffset, ActMin, ActMax;
    }

    /// <summary>Vectorized depthwise (depth multiplier 1, channels % 16 == 0): int32 accumulators stay in
    /// registers per 16-channel block; arithmetic identical to the reference kernel.</summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveOptimization)]
    private static void RowsVec(in DwArgs a, int r0, int r1)
    {
        sbyte* inp = a.In, outp = a.Out;
        int* flt = a.Filter, bs = a.Bias;
        int inH = a.InH, inW = a.InW, inC = a.InC, fh = a.Fh, fw = a.Fw, outH = a.OutH, outW = a.OutW, outC = a.OutC;
        var off = Vector512.Create(a.InputOffset);
        var outOff = Vector512.Create(a.OutputOffset);
        var mn = Vector512.Create(a.ActMin);
        var mx = Vector512.Create(a.ActMax);
        var flo = Vector512.Create((float)(a.ActMin - a.OutputOffset));
        var fhi = Vector512.Create((float)(a.ActMax - a.OutputOffset));
        for (int r = r0; r < r1; r++)
        {
            int b = r / outH, oy = r % outH;
            int iy0 = oy * a.Sh - a.PadH;
            int kys = 0, kye = fh;
            while (kys < fh && iy0 + a.Dh * kys < 0) kys++;
            while (kye > kys && iy0 + a.Dh * (kye - 1) >= inH) kye--;
            sbyte* inB = inp + (long)b * inH * inW * inC;
            for (int ox = 0; ox < outW; ox++)
            {
                int ix0 = ox * a.Sw - a.PadW;
                int kxs = 0, kxe = fw;
                while (kxs < fw && ix0 + a.Dw * kxs < 0) kxs++;
                while (kxe > kxs && ix0 + a.Dw * (kxe - 1) >= inW) kxe--;
                sbyte* dst = outp + (((long)b * outH + oy) * outW + ox) * outC;
                int outCp = a.OutCp;
                for (int c = 0; c < outC; c += 16)
                {
                    int cl = Math.Min(16, outC - c);
                    var acc = Vector512<int>.Zero;
                    for (int ky = kys; ky < kye; ky++)
                    {
                        sbyte* irow = inB + ((long)(iy0 + a.Dh * ky) * inW) * inC + c;
                        int* frow = flt + (long)ky * fw * outCp + c;
                        for (int kx = kxs; kx < kxe; kx++)
                        {
                            sbyte* ip = irow + (long)(ix0 + a.Dw * kx) * inC;
                            var iv = Avx512F.ConvertToVector512Int32(cl == 16 ? Vector128.Load(ip) : LoadPartial(ip, cl)) + off;
                            // lo16(iv)·lo16(f) + hi16(iv)·0: one vpmaddwd instead of vpmulld.
                            acc += Avx512BW.MultiplyAddAdjacent(iv.AsInt16(), Vector512.Load(frow + (long)kx * outCp).AsInt16());
                        }
                    }
                    var bv = Vector512.Load(bs + c);
                    var v = a.Scale != null
                        ? Requantize.StageFp32(acc, bv, Vector512.Load(a.Scale + c), flo, fhi, outOff)
                        : Requantize.Stage(acc, bv, Vector512.Load(a.Mult + c), Vector512.Load(a.Ls + c), Vector512.Load(a.Rs + c), outOff, mn, mx);
                    if (cl == 16) Requantize.StoreInt8(dst + c, v);
                    else
                    {
                        Vector128<sbyte> tmp = default;
                        Requantize.StoreInt8((sbyte*)&tmp, v);
                        StorePartial(dst + c, tmp, cl);
                    }
                }
            }
        }
    }

    private struct RowsVec256Task : IRangeTask
    {
        public DwArgs A;
        public void Run(long start, long end) => RowsVec256(in A, (int)start, (int)end);
    }

    /// <summary>AVX2 form of <see cref="RowsVec"/>: 8 channels per step (the parameter arrays are padded to 16).</summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveOptimization)]
    private static void RowsVec256(in DwArgs a, int r0, int r1)
    {
        sbyte* inp = a.In, outp = a.Out;
        int* flt = a.Filter, bs = a.Bias;
        int inH = a.InH, inW = a.InW, inC = a.InC, fh = a.Fh, fw = a.Fw, outH = a.OutH, outW = a.OutW, outC = a.OutC;
        var off = Vector256.Create(a.InputOffset);
        var outOff = Vector256.Create(a.OutputOffset);
        var mn = Vector256.Create(a.ActMin);
        var mx = Vector256.Create(a.ActMax);
        var flo = Vector256.Create((float)(a.ActMin - a.OutputOffset));
        var fhi = Vector256.Create((float)(a.ActMax - a.OutputOffset));
        long tail = 0;
        for (int r = r0; r < r1; r++)
        {
            int b = r / outH, oy = r % outH;
            int iy0 = oy * a.Sh - a.PadH;
            int kys = 0, kye = fh;
            while (kys < fh && iy0 + a.Dh * kys < 0) kys++;
            while (kye > kys && iy0 + a.Dh * (kye - 1) >= inH) kye--;
            sbyte* inB = inp + (long)b * inH * inW * inC;
            for (int ox = 0; ox < outW; ox++)
            {
                int ix0 = ox * a.Sw - a.PadW;
                int kxs = 0, kxe = fw;
                while (kxs < fw && ix0 + a.Dw * kxs < 0) kxs++;
                while (kxe > kxs && ix0 + a.Dw * (kxe - 1) >= inW) kxe--;
                sbyte* dst = outp + (((long)b * outH + oy) * outW + ox) * outC;
                int outCp = a.OutCp;
                for (int c = 0; c < outC; c += 8)
                {
                    int cl = Math.Min(8, outC - c);
                    var acc = Vector256<int>.Zero;
                    for (int ky = kys; ky < kye; ky++)
                    {
                        sbyte* irow = inB + ((long)(iy0 + a.Dh * ky) * inW) * inC + c;
                        int* frow = flt + (long)ky * fw * outCp + c;
                        for (int kx = kxs; kx < kxe; kx++)
                        {
                            sbyte* ip = irow + (long)(ix0 + a.Dw * kx) * inC;
                            long bytes8;
                            if (cl == 8) bytes8 = Unsafe.ReadUnaligned<long>(ip);
                            else { bytes8 = 0; Buffer.MemoryCopy(ip, &bytes8, 8, cl); }
                            var iv = Avx2.ConvertToVector256Int32(Vector128.CreateScalarUnsafe(bytes8).AsSByte()) + off;
                            acc += Avx2.MultiplyAddAdjacent(iv.AsInt16(), Vector256.Load(frow + (long)kx * outCp).AsInt16());
                        }
                    }
                    var v = a.Scale != null
                        ? Requantize.StageFp32(acc, Vector256.Load(bs + c), Vector256.Load(a.Scale + c), flo, fhi, outOff)
                        : Requantize.Stage256(acc, Vector256.Load(bs + c), Vector256.Load(a.Mult + c), Vector256.Load(a.Ls + c),
                            Vector256.Load(a.Rs + c), outOff, mn, mx);
                    if (cl == 8) Requantize.StoreInt8x8(dst + c, v);
                    else
                    {
                        Requantize.StoreInt8x8((sbyte*)&tail, v);
                        Buffer.MemoryCopy(&tail, dst + c, cl, cl);
                    }
                }
            }
        }
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    internal static Vector128<sbyte> LoadPartial(sbyte* p, int n)
    {
        if (Avx512BW.VL.IsSupported) return Avx512BW.VL.MaskLoad(p, PartialMask(n), Vector128<sbyte>.Zero);
        Vector128<sbyte> v = default;
        Buffer.MemoryCopy(p, &v, 16, n);
        return v;
    }

    private static Vector128<sbyte> Iota { [MethodImpl(MethodImplOptions.AggressiveInlining)] get => Vector128.Create((sbyte)0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); }

    /// <summary>Byte mask selecting the first <paramref name="n"/> (&lt;= 16) lanes.</summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    internal static Vector128<sbyte> PartialMask(int n) => Vector128.LessThan(Iota, Vector128.Create((sbyte)n));

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    internal static void StorePartial(sbyte* p, Vector128<sbyte> v, int n)
    {
        if (Avx512BW.VL.IsSupported) Avx512BW.VL.MaskStore(p, PartialMask(n), v);
        else Buffer.MemoryCopy(&v, p, n, n);
    }

    private struct GenericDwTask : IRangeTask
    {
        public int actMax, actMin, dh, dm, dw, fh, fw, inC, inH, inW, inputOffset, outC, outH, outW, outputOffset, sh, sw, neonChannels;
        public int* bs, pls, pm, prs;
        public float* scale;
        public sbyte* flt, inp, outp;
        public int[] mult, shift;
        public TfLitePaddingValues pad;
        public void Run(long start__, long end__) => Body((int)start__, (int)end__);

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private readonly void Body(int r0, int r1)
        {
            // Copy fields to locals so the JIT can enregister them (stores through pointers may alias `this`).
            var actMax = this.actMax;
            var actMin = this.actMin;
            var dh = this.dh;
            var dm = this.dm;
            var dw = this.dw;
            var fh = this.fh;
            var fw = this.fw;
            var inC = this.inC;
            var inH = this.inH;
            var inW = this.inW;
            var inputOffset = this.inputOffset;
            var outC = this.outC;
            var outH = this.outH;
            var outW = this.outW;
            var outputOffset = this.outputOffset;
            var sh = this.sh;
            var sw = this.sw;
            var bs = this.bs;
            var pls = this.pls;
            var pm = this.pm;
            var prs = this.prs;
            var scale = this.scale;
            int neonChannels = this.neonChannels;
            var flt = this.flt;
            var inp = this.inp;
            var outp = this.outp;
            var mult = this.mult;
            var shift = this.shift;
            var pad = this.pad;
            int* acc = stackalloc int[outC];
            for (int r = r0; r < r1; r++)
            {
                int b = r / outH, oy = r % outH;
                int iy0 = oy * sh - pad.Height;
                for (int ox = 0; ox < outW; ox++)
                {
                    int ix0 = ox * sw - pad.Width;
                    new Span<int>(acc, outC).Clear();
                    for (int ky = 0; ky < fh; ky++)
                    {
                        int iy = iy0 + dh * ky;
                        if ((uint)iy >= (uint)inH) continue;
                        for (int kx = 0; kx < fw; kx++)
                        {
                            int ix = ix0 + dw * kx;
                            if ((uint)ix >= (uint)inW) continue;
                            sbyte* ip = inp + (((long)b * inH + iy) * inW + ix) * inC;
                            sbyte* fp = flt + ((long)ky * fw + kx) * outC;
                            if (dm == 1)
                            {
                                int ch = 0;
                                if (Avx512F.IsSupported)
                                {
                                    var off = Vector512.Create(inputOffset);
                                    for (; ch <= outC - 16; ch += 16)
                                    {
                                        var iv = Avx512F.ConvertToVector512Int32(Vector128.Load(ip + ch)) + off;
                                        var fv = Avx512F.ConvertToVector512Int32(Vector128.Load(fp + ch));
                                        (Vector512.Load(acc + ch) + fv * iv).Store(acc + ch);
                                    }
                                }
                                for (; ch < outC; ch++) acc[ch] += fp[ch] * (ip[ch] + inputOffset);
                            }
                            else
                            {
                                for (int ic = 0; ic < inC; ic++)
                                    for (int m = 0; m < dm; m++)
                                    {
                                        int oc = m + ic * dm;
                                        acc[oc] += fp[oc] * (ip[ic] + inputOffset);
                                    }
                            }
                        }
                    }
                    sbyte* dst = outp + (((long)b * outH + oy) * outW + ox) * outC;
                    int oc0 = 0;
                    if (neonChannels > 0)
                    {
                        for (int oc = 0; oc < outC; oc++)
                        {
                            int v = acc[oc] + (bs != null ? bs[oc] : 0);
                            v = (oc < neonChannels ? QuantMean.MultiplyByQuantizedMultiplierNeon(v, mult[oc], shift[oc])
                                : MultiplyByQuantizedMultiplier(v, mult[oc], shift[oc])) + outputOffset;
                            dst[oc] = (sbyte)Math.Min(Math.Max(v, actMin), actMax);
                        }
                        continue;
                    }
                    if (scale != null)
                    {
                        for (int oc = 0; oc < outC; oc++)
                            dst[oc] = (sbyte)Requantize.Fp32Scalar(acc[oc] + (bs != null ? bs[oc] : 0), scale[oc], outputOffset, actMin, actMax);
                        continue;
                    }
                    if (Requantize.IsSupported)
                    {
                        var off = Vector512.Create(outputOffset);
                        var mn = Vector512.Create(actMin);
                        var mx = Vector512.Create(actMax);
                        for (; oc0 <= outC - 16; oc0 += 16)
                        {
                            var bv = bs != null ? Vector512.Load(bs + oc0) : Vector512<int>.Zero;
                            var v = Requantize.Stage(Vector512.Load(acc + oc0), bv, Vector512.Load(pm + oc0), Vector512.Load(pls + oc0),
                                Vector512.Load(prs + oc0), off, mn, mx);
                            Requantize.StoreInt8(dst + oc0, v);
                        }
                    }
                    for (int oc = oc0; oc < outC; oc++)
                    {
                        int v = acc[oc];
                        if (bs != null) v += bs[oc];
                        v = MultiplyByQuantizedMultiplier(v, mult[oc], shift[oc]) + outputOffset;
                        v = Math.Max(v, actMin);
                        v = Math.Min(v, actMax);
                        dst[oc] = (sbyte)v;
                    }
                }
            }
        }
    }

    /// <summary>Port of reference_integer_ops::DepthwiseConvPerChannel (int8).</summary>
    public static void Eval(TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias, TfLiteTensor output,
        TfLiteDepthwiseConvParams p, TfLitePaddingValues pad, int dm, Data data, CpuBackendContext ctx)
    {
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], inC = input.Dims[3];
        int fh = filter.Dims[1], fw = filter.Dims[2];
        int outH = output.Dims[1], outW = output.Dims[2], outC = output.Dims[3];
        sbyte* inp = (sbyte*)input.Data;
        sbyte* flt = (sbyte*)filter.Data;
        int* bs = bias != null ? (int*)bias.Data : null;
        sbyte* outp = (sbyte*)output.Data;
        int inputOffset = -input.Params.ZeroPoint, outputOffset = output.Params.ZeroPoint;
        int[] mult = data.Multiplier, shift = data.Shift;
        int actMin = data.ActMin, actMax = data.ActMax;
        fixed (int* pmF = data.Multiplier) fixed (int* plsF = data.LeftShift) fixed (int* prsF = data.RightShift)
        {
        int* pm = pmF, pls = plsF, prs = prsF;
        int sh = p.StrideHeight, sw = p.StrideWidth, dh = p.DilationHeightFactor, dw = p.DilationWidthFactor;
        int totalRows = batches * outH;

        if (dm == 1 && EvalPaired(inp, outp, bs, batches, inH, inW, inC, fh, fw, outH, outW, p, pad, inputOffset, outputOffset, data, ctx))
            return;
        if (data.UInt8)
        {
            EvalUInt8Reference((byte*)inp, (byte*)flt, bs, (byte*)outp, batches, inH, inW, inC, fh, fw, outH, outW, outC, dm, p, pad,
                inputOffset, data.FilterOffset, outputOffset, data);
            return;
        }
        if (dm == 1 && data.Filter32 != null && ((Requantize.IsSupported && Avx512BW.IsSupported) || Requantize.IsSupported256))
        {
            bool wide = Requantize.IsSupported && Avx512BW.IsSupported;
            Array.Clear(data.BiasP);
            if (bs != null) new ReadOnlySpan<int>(bs, outC).CopyTo(data.BiasP);
            var a = new DwArgs
            {
                In = inp, Out = outp, InH = inH, InW = inW, InC = inC, Fh = fh, Fw = fw, OutH = outH, OutW = outW, OutC = outC, OutCp = data.OutCp,
                Sh = sh, Sw = sw, Dh = dh, Dw = dw, PadH = pad.Height, PadW = pad.Width, InputOffset = inputOffset, OutputOffset = outputOffset,
                ActMin = actMin, ActMax = actMax,
            };
            fixed (int* f32 = data.Filter32) fixed (int* qm = data.MultP) fixed (int* qls = data.LsP) fixed (int* qrs = data.RsP)
            fixed (int* qb = data.BiasP) fixed (float* qs = data.ScaleP)
            {
                a.Filter = f32; a.Mult = qm; a.Ls = qls; a.Rs = qrs; a.Bias = qb; a.Scale = qs;
                int thr = ctx.EffectiveNumThreads;
                long wk = (long)totalRows * outW * outC * fh * fw;
                bool single = thr <= 1 || wk < 1 << 15 || totalRows < 2;
                int tk = Math.Min(thr * 2, totalRows);
                if (wide)
                {
                    if (single) RowsVec(in a, 0, totalRows);
                    else { var vtask = new RowsVecTask { A = a }; ctx.ExecuteRanges(tk, totalRows, ref vtask); }
                }
                else
                {
                    if (single) RowsVec256(in a, 0, totalRows);
                    else { var vtask = new RowsVec256Task { A = a }; ctx.ExecuteRanges(tk, totalRows, ref vtask); }
                }
            }
            return;
        }


        int threads = ctx.EffectiveNumThreads;
        long work = (long)totalRows * outW * outC * fh * fw;
        fixed (float* scaleF = data.ScaleP)
        {
        var task = new GenericDwTask { scale = scaleF, neonChannels = data.NeonChannels, actMax = actMax, actMin = actMin, bs = bs, dh = dh, dm = dm, dw = dw, fh = fh, flt = flt, fw = fw, inC = inC, inH = inH, inW = inW, inp = inp, inputOffset = inputOffset, mult = mult, outC = outC, outH = outH, outW = outW, outp = outp, outputOffset = outputOffset, pad = pad, pls = pls, pm = pm, prs = prs, sh = sh, shift = shift, sw = sw };
        if (threads <= 1 || work < 1 << 15 || totalRows < 2) { task.Run(0, totalRows); return; }
        int tasks = Math.Min(threads * 2, totalRows);
        ctx.ExecuteRanges(tasks, totalRows, ref task);
        }
        }
    }
}

// ------------------------------------------------------------------- POOLING (int8 / uint8 / int16)
internal static unsafe class QuantPooling
{
    public static void Eval(bool isMax, TfLiteTensor input, TfLiteTensor output, TfLitePoolParams p, TfLitePaddingValues pad)
    {
        CalculateActivationRangeQuantized(p.Activation, output, out int actMin, out int actMax);
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], depth = input.Dims[3];
        int outH = output.Dims[1], outW = output.Dims[2];
        if (input.Type == TfLiteType.Int8 && Avx512F.IsSupported && Avx512BW.IsSupported)
        {
            PoolInt8(isMax, input, output, p, pad, actMin, actMax);
            return;
        }
        int typeMin = input.Type switch { TfLiteType.Int8 => sbyte.MinValue, TfLiteType.Int16 => short.MinValue, _ => byte.MinValue };
        for (int b = 0; b < batches; b++)
            for (int oy = 0; oy < outH; oy++)
                for (int ox = 0; ox < outW; ox++)
                {
                    int inX0 = ox * p.StrideWidth - pad.Width, inY0 = oy * p.StrideHeight - pad.Height;
                    int fxs = Math.Max(0, -inX0), fxe = Math.Min(p.FilterWidth, inW - inX0);
                    int fys = Math.Max(0, -inY0), fye = Math.Min(p.FilterHeight, inH - inY0);
                    for (int ch = 0; ch < depth; ch++)
                    {
                        int acc = isMax ? typeMin : 0;
                        int count = 0;
                        for (int fy = fys; fy < fye; fy++)
                            for (int fx = fxs; fx < fxe; fx++)
                            {
                                int v = QuantizeKernel.Load(input, (((long)b * inH + inY0 + fy) * inW + inX0 + fx) * depth + ch);
                                if (isMax) acc = Math.Max(acc, v); else acc += v;
                                count++;
                            }
                        if (!isMax)
                        {
                            Ensure(count != 0);
                            // Round to the closest integer value.
                            acc = acc > 0 ? (acc + count / 2) / count : (acc - count / 2) / count;
                        }
                        acc = Math.Max(acc, actMin);
                        acc = Math.Min(acc, actMax);
                        long oi = (((long)b * outH + oy) * outW + ox) * depth + ch;
                        QuantizeKernel.Store(output, oi, acc);
                    }
                }
    }

    /// <summary>
    /// int8 Max/AveragePool (reference_integer_ops::MaxPool / AveragePool) vectorized across channels:
    /// max is exact; the average keeps the reference rounding ((acc ± count/2) / count) per channel.
    /// </summary>
    private static void PoolInt8(bool isMax, TfLiteTensor input, TfLiteTensor output, TfLitePoolParams p, TfLitePaddingValues pad,
        int actMin, int actMax)
    {
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], depth = input.Dims[3];
        int outH = output.Dims[1], outW = output.Dims[2];
        sbyte* inp = (sbyte*)input.Data, outp = (sbyte*)output.Data;
        int* acc = stackalloc int[16];
        var vmin8 = Vector128.Create((sbyte)actMin);
        var vmax8 = Vector128.Create((sbyte)actMax);
        for (int b = 0; b < batches; b++)
            for (int oy = 0; oy < outH; oy++)
                for (int ox = 0; ox < outW; ox++)
                {
                    int inX0 = ox * p.StrideWidth - pad.Width, inY0 = oy * p.StrideHeight - pad.Height;
                    int fxs = Math.Max(0, -inX0), fxe = Math.Min(p.FilterWidth, inW - inX0);
                    int fys = Math.Max(0, -inY0), fye = Math.Min(p.FilterHeight, inH - inY0);
                    int count = (fye - fys) * (fxe - fxs);
                    if (!isMax) Ensure(count != 0);
                    sbyte* dst = outp + (((long)b * outH + oy) * outW + ox) * depth;
                    for (int c0 = 0; c0 < depth; c0 += 16)
                    {
                        int cl = Math.Min(16, depth - c0);
                        if (isMax)
                        {
                            var m = Vector128.Create(sbyte.MinValue);
                            for (int fy = fys; fy < fye; fy++)
                                for (int fx = fxs; fx < fxe; fx++)
                                {
                                    sbyte* src = inp + (((long)b * inH + inY0 + fy) * inW + inX0 + fx) * depth + c0;
                                    m = Vector128.Max(m, cl == 16 ? Vector128.Load(src) : QuantDepthwise.LoadPartial(src, cl));
                                }
                            m = Vector128.Min(Vector128.Max(m, vmin8), vmax8);
                            if (cl == 16) m.Store(dst + c0);
                            else QuantDepthwise.StorePartial(dst + c0, m, cl);
                        }
                        else
                        {
                            var a = Vector512<int>.Zero;
                            for (int fy = fys; fy < fye; fy++)
                                for (int fx = fxs; fx < fxe; fx++)
                                {
                                    sbyte* src = inp + (((long)b * inH + inY0 + fy) * inW + inX0 + fx) * depth + c0;
                                    a += Avx512F.ConvertToVector512Int32(cl == 16 ? Vector128.Load(src) : QuantDepthwise.LoadPartial(src, cl));
                                }
                            a.Store(acc);
                            for (int c = 0; c < cl; c++)
                            {
                                int v = acc[c];
                                v = v > 0 ? (v + count / 2) / count : (v - count / 2) / count;
                                v = Math.Max(v, actMin);
                                v = Math.Min(v, actMax);
                                dst[c0 + c] = (sbyte)v;
                            }
                        }
                    }
                }
    }
}

// ------------------------------------------------------------------- SOFTMAX / LOGISTIC / TANH (int8)
internal static unsafe class QuantActivations
{
    public sealed class SoftmaxData
    {
        public int InputMultiplier, InputLeftShift, DiffMin;
        /// <summary>When set, the optimized-kernel LUT algorithm is used (see PrepareSoftmax).</summary>
        public float[]? Table;
        public float OutputScale;
        public int OutputZeroPoint;
        /// <summary>
        /// exp(diff) (Q0.31, <see cref="FixedPoint.ExpOnNegativeValues"/>) and its Q12 rescale for diff = −idx,
        /// idx in [0, 255]; 0 / excluded where diff &lt; DiffMin (<see cref="Valid"/>).
        /// </summary>
        public int[] ExpTable = [], SumTable = [];
        public bool[] Valid = [];
    }

    /// <summary>Port of activations.cc SoftmaxPrepare (kReference, 8-bit).</summary>
    public static SoftmaxData PrepareSoftmax(TfLiteTensor input, TfLiteTensor output, float beta)
    {
        if (input.Type == TfLiteType.Int8 && output.Type == TfLiteType.Int8)
        {
            EnsureEq(output.Params.ZeroPoint, -128);
            Ensure(Math.Abs(output.Params.Scale - 1f / 256) <= 0.001f * 1f / 256);
        }
        const int kScaledDiffIntegerBits = 5;
        double realMultiplier = beta * (double)input.Params.Scale * (1L << (31 - kScaledDiffIntegerBits));
        if (!(realMultiplier > 1.0))
        {
            // Port note: the reference kernel CHECK-fails here (QuantizeMultiplierGreaterThanOne); the
            // port falls back to upstream's optimized algorithm (optimized_ops::PopulateSoftmaxLookupTable
            // + table-based Softmax), which handles tiny input scales.
            var table = new float[256];
            float scale = -input.Params.Scale * beta;
            for (int val = 0; val <= 255; val++) table[255 - val] = MathF.Exp(scale * val);
            return new SoftmaxData { Table = table, OutputScale = output.Params.Scale, OutputZeroPoint = output.Params.ZeroPoint };
        }
        FixedPoint.PreprocessSoftmaxScaling(beta, input.Params.Scale, kScaledDiffIntegerBits, out int mult, out int shift);
        var sd = new SoftmaxData
        {
            InputMultiplier = mult,
            InputLeftShift = shift,
            DiffMin = (int)(-1.0 * CalculateInputRadius(kScaledDiffIntegerBits, shift)),
            ExpTable = new int[256], SumTable = new int[256], Valid = new bool[256],
        };
        // Port note: reference_ops::Softmax evaluates the fixed-point exp of (x − max) twice per element. The
        // difference takes at most 256 values, so the port tabulates exactly those results (same functions,
        // same inputs: bit-exact) once here.
        for (int idx = 0; idx < 256; idx++)
        {
            int diff = -idx;
            if (diff < sd.DiffMin) continue;
            int rescaled = MultiplyByQuantizedMultiplierGreaterThanOne(diff, mult, shift);
            int e = FixedPoint.ExpOnNegativeValues(rescaled, kScaledDiffIntegerBits);
            sd.Valid[idx] = true;
            sd.ExpTable[idx] = e;
            sd.SumTable[idx] = FixedPoint.Rescale(e, 0, 12);
        }
        return sd;
    }

    /// <summary>Port of optimized_ops::Softmax (8-bit, float lookup table).</summary>
    private static void SoftmaxLut(SoftmaxData d, TfLiteTensor input, TfLiteTensor output)
    {
        int depth = input.Dims[^1];
        long outer = input.NumElements / depth;
        bool inI8 = input.Type == TfLiteType.Int8, outI8 = output.Type == TfLiteType.Int8;
        int clampMin = outI8 ? sbyte.MinValue : 0, clampMax = outI8 ? sbyte.MaxValue : byte.MaxValue;
        float[] table = d.Table!;
        for (long i = 0; i < outer; i++)
        {
            int In(int c) => inI8 ? ((sbyte*)input.Data)[i * depth + c] : input.Data[i * depth + c];
            int maxVal = inI8 ? sbyte.MinValue : 0;
            for (int c = 0; c < depth; c++) maxVal = Math.Max(maxVal, In(c));
            int baseIdx = 255 - maxVal;
            float sumExp = 0f;
            for (int c = 0; c < depth; c++) sumExp += table[baseIdx + In(c)];
            float invSumExp = 1.0f / (sumExp * d.OutputScale);
            for (int c = 0; c < depth; c++)
            {
                float prob = table[baseIdx + In(c)] * invSumExp;
                int q = outI8 ? (int)MathF.Round(prob, MidpointRounding.AwayFromZero) + d.OutputZeroPoint : (int)(prob + 0.5f);
                q = Math.Max(Math.Min(clampMax, q), clampMin);
                long oi = i * depth + c;
                if (outI8) ((sbyte*)output.Data)[oi] = (sbyte)q; else output.Data[oi] = (byte)q;
            }
        }
    }

    /// <summary>Port of reference_ops::Softmax (8-bit, gemmlowp fixed point).</summary>
    public static void Softmax(SoftmaxData d, TfLiteTensor input, TfLiteTensor output)
    {
        if (d.Table != null)
        {
            SoftmaxLut(d, input, output);
            return;
        }
        int depth = input.Dims[^1];
        long outer = input.NumElements / depth;
        bool inI8 = input.Type == TfLiteType.Int8, outI8 = output.Type == TfLiteType.Int8;
        if (inI8) SoftmaxRows<sbyte>(d, (sbyte*)input.Data, output.Data, outer, depth, outI8);
        else SoftmaxRows<byte>(d, input.Data, output.Data, outer, depth, outI8);
    }

    /// <summary>reference_ops::Softmax (8-bit) row loop over the tabulated exp values (see PrepareSoftmax).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SoftmaxRows<T>(SoftmaxData d, T* input, byte* output, long outer, int depth, bool outI8)
        where T : unmanaged, IBinaryInteger<T>
    {
        const int kAccumulationIntegerBits = 12, outBits = 8;
        int outMin = outI8 ? sbyte.MinValue : 0, outMax = outI8 ? sbyte.MaxValue : byte.MaxValue;
        fixed (int* expT = d.ExpTable, sumT = d.SumTable)
        fixed (bool* valid = d.Valid)
        {
            for (long i = 0; i < outer; i++)
            {
                T* row = input + i * depth;
                byte* orow = output + i * depth;
                int maxInRow = int.CreateTruncating(row[0]);
                for (int c = 1; c < depth; c++) maxInRow = Math.Max(maxInRow, int.CreateTruncating(row[c]));
                int sumOfExps = 0; // Q12
                for (int c = 0; c < depth; c++) sumOfExps = unchecked(sumOfExps + sumT[maxInRow - int.CreateTruncating(row[c])]);
                int shiftedScale = FixedPoint.GetReciprocal(sumOfExps, kAccumulationIntegerBits, out int numBitsOverUnit);
                int exponent = numBitsOverUnit + 31 - outBits;
                Ensure(0 <= exponent && exponent <= 31);
                for (int c = 0; c < depth; c++)
                {
                    int idx = maxInRow - int.CreateTruncating(row[c]);
                    int outV = outMin;
                    if (valid[idx])
                    {
                        int unsat = RoundingDivideByPOT(FixedPoint.Mul(shiftedScale, expT[idx]), exponent);
                        outV = Math.Max(Math.Min(unsat + outMin, outMax), outMin);
                    }
                    orow[c] = (byte)outV;
                }
            }
        }
    }

    /// <summary>
    /// XNNPACK's table for an int8 / uint8 unary op without a quantized micro-kernel (init_lut_op_with_config: the
    /// reference kernel unary_ukernel_quantized run on all 256 values): x = ((float)q − zp_in) · s_in, y = f(x),
    /// out = round_float_to_int(y · (1 / s_out) + zp_out) (nearbyint, NaN → 0, saturated).
    /// Port note: upstream's Arm64 builds (clang, floating-point contraction on) fuse y · (1 / s_out) + zp_out into one
    /// fma in xnnpack::quantize; x86-64 builds without FMA cannot. The port does the same per architecture (checked on
    /// Arm64 against upstream's aarch64 wheel: xnn_q8_i8_elu).
    /// </summary>
    public static byte[] PopulateXnnLut(TfLiteTensor input, TfLiteTensor output, Func<float, float> f)
    {
        bool i8 = input.Type == TfLiteType.Int8;
        float inScale = input.Params.Scale, inZp = input.Params.ZeroPoint;
        float invOutScale = 1f / output.Params.Scale, outZp = output.Params.ZeroPoint;
        int minval = i8 ? sbyte.MinValue : byte.MinValue, maxval = i8 ? sbyte.MaxValue : byte.MaxValue;
        var lut = new byte[256];
        for (int q = minval; q <= maxval; q++)
        {
            float x = ((float)q - inZp) * inScale;
            float v = System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported ? MathF.FusedMultiplyAdd(f(x), invOutScale, outZp)
                : f(x) * invOutScale + outZp;
            v = float.IsNaN(v) ? 0f : MathF.Round(v, MidpointRounding.ToEven);
            int r = (int)MathF.Min(MathF.Max(v, minval), maxval);
            lut[(byte)q] = i8 ? (byte)(sbyte)r : (byte)r;
        }
        return lut;
    }

    /// <summary>XNNPACK's reference SigmoidOp&lt;float&gt;: exp in double, e / (1 + e), saturated beyond ±100.</summary>
    public static float XnnSigmoid(float x)
    {
        if (x > 100) return 1f;
        if (x < -100) return 0f;
        double e = Math.Exp(x);
        return (float)(e / (1 + e));
    }

    /// <summary>XNNPACK's reference ELUOp (alpha 1, the delegate's): x &lt; 0 ? alpha · expm1f(x) : x.</summary>
    public static float XnnElu(float x) => x < 0 ? 1.0f * MathUtil.CrtExpm1(x) : x;

    /// <summary>Port of LUTPopulate&lt;int8_t/uint8_t&gt; (tflite/kernels/internal/common.h).</summary>
    public static byte[] PopulateLut(TfLiteTensor input, TfLiteTensor output, Func<float, float> transform)
    {
        bool i8 = input.Type == TfLiteType.Int8;
        float inScale = input.Params.Scale, outScale = output.Params.Scale;
        int inZp = input.Params.ZeroPoint, outZp = output.Params.ZeroPoint;
        var lut = new byte[256];
        float inverseScale = 1 / outScale;
        int maxval = i8 ? sbyte.MaxValue : byte.MaxValue, minval = i8 ? sbyte.MinValue : byte.MinValue;
        for (int val = minval; val <= maxval; val++)
        {
            float dequantized = inScale * (val - inZp);
            float transformed = transform(dequantized);
            float rescaled = TfLiteRound(transformed * inverseScale);
            int quantized = (int)(rescaled + outZp);
            int clamped = Math.Max(Math.Min(maxval, quantized), minval);
            lut[(byte)val] = i8 ? (byte)(sbyte)clamped : (byte)clamped;
        }
        return lut;
    }

    public static void ApplyLut(byte[] lut, TfLiteTensor input, TfLiteTensor output, CpuBackendContext? ctx = null)
    {
        long n = input.NumElements;
        int threads = ctx?.EffectiveNumThreads ?? 1;
        // Port note: upstream's LUT activations are single-threaded; large tensors are split across the backend's
        // threads (per-element table lookups: identical results).
        if (threads > 1 && n >= 1 << 16)
        {
            fixed (byte* t = lut)
            {
                var task = new LutTask { Lut = t, Src = input.Data, Dst = output.Data, N = n };
                ctx!.ExecuteRanges(threads, (n + 4095) / 4096, ref task);
            }
            return;
        }
        ApplyLut(lut, input.Data, output.Data, n);
    }

    private struct LutTask : IRangeTask
    {
        public byte* Lut, Src, Dst;
        public long N;
        public readonly void Run(long start, long end)
        {
            long a = start * 4096, b = Math.Min(N, end * 4096);
            if (b > a) ApplyLut(Lut, Src + a, Dst + a, b - a);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ApplyLut(byte* t, byte* src, byte* dst, long n)
    {
        long i = 0;
        if (System.Runtime.Intrinsics.X86.Avx512Vbmi.IsSupported && n >= 64)
        {
            var t0 = Vector512.Load(t); var t1 = Vector512.Load(t + 64);
            var t2 = Vector512.Load(t + 128); var t3 = Vector512.Load(t + 192);
            var hi = Vector512.Create((byte)0x80);
            for (; i <= n - 64; i += 64)
            {
                var idx = Vector512.Load(src + i);
                var lo = System.Runtime.Intrinsics.X86.Avx512Vbmi.PermuteVar64x8x2(t0, idx, t1);
                var up = System.Runtime.Intrinsics.X86.Avx512Vbmi.PermuteVar64x8x2(t2, idx, t3);
                var mask = Vector512.Equals(idx & hi, hi);
                Vector512.ConditionalSelect(mask, up, lo).Store(dst + i);
            }
        }
        else if (Avx512BW.IsSupported && n >= 64) i = LutShuffle512(t, src, dst, n);
        else if (Avx2.IsSupported && n >= 32) i = LutShuffle256(t, src, dst, n);
        for (; i < n; i++) dst[i] = t[src[i]];
    }

    // Port of XNNPACK's x8-lut avx512skx / avx2 vpshufb kernels (xnn_x8_lut_ukernel__avx512skx_vpshufb_u64), for CPUs
    // without VBMI: sixteen 16-entry pshufb tables T'k, where pshufb returns 0 for a negative index. Index x − 16k
    // (wrapping subtraction for k <= 8, saturating after) is in [0, 16) for the x's own block and negative or, for the
    // blocks below, positive with the same low nibble; T'0 = T0, T'k = T(k−1) ^ Tk (k = 1..7), T'k = T(k−1) ^ Tk ^ T'(k−8)
    // (k = 8..15) make the XOR of all lookups telescope to T(x >> 4)[x & 15]. Exact table lookups.

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long LutShuffle512(byte* t, byte* src, byte* dst, long n)
    {
        var tb = stackalloc Vector512<sbyte>[16];
        Vector512<sbyte> prev = default;
        for (int k = 0; k < 16; k++)
        {
            var tk = Avx512F.BroadcastVector128ToVector512((int*)(t + 16 * k)).AsSByte();
            tb[k] = k == 0 ? tk : k < 8 ? prev ^ tk : prev ^ tk ^ tb[k - 8];
            prev = tk;
        }
        var v0 = tb[0]; var v1 = tb[1]; var v2 = tb[2]; var v3 = tb[3]; var v4 = tb[4]; var v5 = tb[5]; var v6 = tb[6]; var v7 = tb[7];
        var v8 = tb[8]; var v9 = tb[9]; var vA = tb[10]; var vB = tb[11]; var vC = tb[12]; var vD = tb[13]; var vE = tb[14]; var vF = tb[15];
        var off = Vector512.Create((sbyte)16);
        long i = 0;
        for (; i <= n - 64; i += 64)
        {
            var x = Vector512.Load((sbyte*)src + i);
            var y = Avx512BW.Shuffle(v0, x);
            x = Avx512BW.Subtract(x, off); y ^= Avx512BW.Shuffle(v1, x);
            x = Avx512BW.Subtract(x, off); y ^= Avx512BW.Shuffle(v2, x);
            x = Avx512BW.Subtract(x, off); y ^= Avx512BW.Shuffle(v3, x);
            x = Avx512BW.Subtract(x, off); y ^= Avx512BW.Shuffle(v4, x);
            x = Avx512BW.Subtract(x, off); y ^= Avx512BW.Shuffle(v5, x);
            x = Avx512BW.Subtract(x, off); y ^= Avx512BW.Shuffle(v6, x);
            x = Avx512BW.Subtract(x, off); y ^= Avx512BW.Shuffle(v7, x);
            x = Avx512BW.Subtract(x, off); y ^= Avx512BW.Shuffle(v8, x);
            x = Avx512BW.SubtractSaturate(x, off); y ^= Avx512BW.Shuffle(v9, x);
            x = Avx512BW.SubtractSaturate(x, off); y ^= Avx512BW.Shuffle(vA, x);
            x = Avx512BW.SubtractSaturate(x, off); y ^= Avx512BW.Shuffle(vB, x);
            x = Avx512BW.SubtractSaturate(x, off); y ^= Avx512BW.Shuffle(vC, x);
            x = Avx512BW.SubtractSaturate(x, off); y ^= Avx512BW.Shuffle(vD, x);
            x = Avx512BW.SubtractSaturate(x, off); y ^= Avx512BW.Shuffle(vE, x);
            x = Avx512BW.SubtractSaturate(x, off); y ^= Avx512BW.Shuffle(vF, x);
            y.Store((sbyte*)dst + i);
        }
        return i;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long LutShuffle256(byte* t, byte* src, byte* dst, long n)
    {
        var tb = stackalloc Vector256<sbyte>[16];
        Vector256<sbyte> prev = default;
        for (int k = 0; k < 16; k++)
        {
            var tk = Avx2.BroadcastVector128ToVector256((sbyte*)t + 16 * k);
            tb[k] = k == 0 ? tk : k < 8 ? prev ^ tk : prev ^ tk ^ tb[k - 8];
            prev = tk;
        }
        var off = Vector256.Create((sbyte)16);
        long i = 0;
        for (; i <= n - 32; i += 32)
        {
            var x = Vector256.Load((sbyte*)src + i);
            var y = Avx2.Shuffle(tb[0], x);
            for (int k = 1; k < 9; k++)
            {
                x = Avx2.Subtract(x, off);
                y ^= Avx2.Shuffle(tb[k], x);
            }
            for (int k = 9; k < 16; k++)
            {
                x = Avx2.SubtractSaturate(x, off);
                y ^= Avx2.Shuffle(tb[k], x);
            }
            y.Store((sbyte*)dst + i);
        }
        return i;
    }

    /// <summary>
    /// 8-bit table lookup (optimized_integer_ops::LookupTable). With AVX-512 VBMI the 256-entry table is
    /// held in four registers: two vpermi2b lookups (7-bit index) and a blend on the index's top bit.
    /// </summary>
    public static void ApplyLut(byte[] lut, byte* src, byte* dst, long n)
    {
        fixed (byte* t = lut) ApplyLut(t, src, dst, n);
    }
}

// ------------------------------------------------------------------- MEAN (int8 / uint8 / int16)
internal static unsafe class QuantMean
{
    /// <summary>reduce.cc PrepareMeanOrSum: multiplier for input_scale / output_scale.</summary>
    public static (int mult, int shift) Prepare(TfLiteTensor input, TfLiteTensor output)
    {
        double real = (double)input.Params.Scale / output.Params.Scale;
        QuantizeMultiplier(real, out int m, out int e);
        return (m, e);
    }

    [ThreadStatic] private static int[]? _tempSum;

    /// <summary>
    /// XNNPACK's qs8 / qu8 MEAN / SUM output stage (src/operators/reduce-nd.c with the qs8 / qu8 rsum configs,
    /// xnn_init_qs8_reduce_scalar_params / xnn_update_qs8_reduce_scalar_params, and the reference int32 -> qs8 / qu8
    /// convert of src/reference/unary-elementwise.cc): the sum of the raw values times
    /// scale = (s_in / s_out) · (1 / N) plus y_zp = zp_out − (N · zp_in) · scale, rounded half to even
    /// (nearbyint) and clamped. Port note: the XNNPACK delegate takes int8 / uint8 MEAN and SUM (VisitReduceNode),
    /// so this is the default-mode stage; exact mode keeps reference_ops::QuantizedMeanOrSum.
    /// </summary>
    public readonly struct XnnStage
    {
        public readonly float Scale, ZeroPoint;

        public XnnStage(TfLiteTensor input, TfLiteTensor output, long n, bool computeSum)
        {
            float s = input.Params.Scale / output.Params.Scale;
            Scale = s * (computeSum ? 1.0f : 1.0f / n);
            ZeroPoint = output.Params.ZeroPoint - (int)n * (float)input.Params.ZeroPoint * Scale;
        }
    }

    /// <summary>
    /// The builtin kGenericOptimized MEAN of a keep_dims 4-D int8 / uint8 input over axes {1, 2} (reduce.cc EvalMean ->
    /// optimized_integer_ops::Mean / optimized_ops::Mean, scalar loop): raw sums, MultiplyByQuantizedMultiplier with
    /// QuantizeMultiplier(s_in / (H·W · s_out)), plus bias = zp_out − (int)(zp_in · s_in / s_out ± 0.5f), all in float.
    /// Returns false for other shapes (they take reference_ops::QuantizedMeanOrSum).
    /// </summary>
    /// <remarks>
    /// Port note: upstream's x86 builds (SSE4.1) compile the NEON path through NEON_2_SSE: 16 channels at a time from
    /// each task's first channel go through MultiplyByQuantizedMultiplier4Rows (vqrdmulh, then vrshl: both round half
    /// up), the rest through the scalar MultiplyByQuantizedMultiplier (half away from zero). The depth split across
    /// min(depth / 8, threads) tasks decides which channels take which, so it is reproduced too.
    /// </remarks>
    public static bool TryMean4D(TfLiteTensor input, TfLiteTensor output, List<int> axes, bool keepDims, int threads)
    {
        if (!keepDims || input.Dims.Length != 4 || axes.Count != 2 || !(axes.Contains(1) && axes.Contains(2))) return false;
        if (!(input.Type is TfLiteType.Int8 or TfLiteType.UInt8) || output.Type != input.Type) return false;
        int batches = input.Dims[0], h = input.Dims[1], w = input.Dims[2], depth = input.Dims[3];
        float numElementsInAxis = w * h;
        float temp = input.Params.ZeroPoint * input.Params.Scale / output.Params.Scale;
        temp = temp > 0 ? temp + 0.5f : temp - 0.5f;
        int bias = output.Params.ZeroPoint - (int)temp;
        float realScale = input.Params.Scale / (numElementsInAxis * output.Params.Scale);
        QuantizeMultiplier(realScale, out int multiplier, out int shift);
        var (kMin, kMax) = QuantRange.Of(output.Type);
        bool i8 = input.Type == TfLiteType.Int8;
        int taskCount = Math.Max(depth / 8, 1);
        taskCount = Math.Min(taskCount, Math.Max(threads, 1));
        int depthStart = 0;
        for (int t = 0; t < taskCount; t++)
        {
            int depthEnd = depthStart + (depth - depthStart) / (taskCount - t);
            for (int b = 0; b < batches; b++)
                for (int d = depthStart; d < depthEnd; d++)
                {
                    int acc = 0;
                    long baseIdx = (long)b * h * w * depth + d;
                    for (long i = 0; i < (long)h * w; i++)
                        acc += i8 ? ((sbyte*)input.Data)[baseIdx + i * depth] : input.Data[baseIdx + i * depth];
                    // NEON blocks of 16 from the task's first channel.
                    bool neon = d - depthStart < (depthEnd - depthStart) / 16 * 16;
                    acc = (neon ? MultiplyByQuantizedMultiplierNeon(acc, multiplier, shift) : MultiplyByQuantizedMultiplier(acc, multiplier, shift)) + bias;
                    acc = Math.Min(Math.Max(acc, kMin), kMax);
                    if (i8) ((sbyte*)output.Data)[(long)b * depth + d] = (sbyte)acc;
                    else output.Data[(long)b * depth + d] = (byte)acc;
                }
            depthStart = depthEnd;
        }
        return true;
    }

    /// <summary>
    /// One lane of upstream's NEON requantization as x86 builds run it through NEON_2_SSE (MultiplyByQuantizedMultiplier4Rows
    /// and optimized_ops::Quantize, double rounding): vrshl(vqrdmulh(x &lt;&lt; ls, m), rs), both rounding half up.
    /// </summary>
    internal static int MultiplyByQuantizedMultiplierNeon(int x, int multiplier, int shift)
    {
        int ls = Math.Max(shift, 0), rs = -Math.Min(shift, 0);
        long v = (long)unchecked(x << ls) * multiplier;
        // vqrdmulh: (2 · a · b + 2^31) >> 32, saturating (only for a = b = int.MinValue).
        long hi = (2 * v + (1L << 31)) >> 32;
        int r = (int)Math.Min(hi, int.MaxValue);
        if (rs == 0) return r;
        // vrshl by a negative shift: rounding (half up) arithmetic shift right.
        return (int)(((long)r + (1L << (rs - 1))) >> rs);
    }

    /// <summary>
    /// The builtin kGenericOptimized SUM stage (reduce.cc EvalSum -> optimized_ops::QuantizedMeanOrSum with
    /// compute_sum): <c>TfLiteRound(sum · scale + bias) + zp_out</c>, scale = s_in / s_out and
    /// bias = −zp_in · scale · N in float, rounded half away from zero (uint8; see the port note in Eval).
    /// </summary>
    private static void OptimizedSumRequantize(int* ts, TfLiteTensor input, TfLiteTensor output, long o0, long o1, long n, int kMin, int kMax)
    {
        float scale = input.Params.Scale / output.Params.Scale;
        float bias = -input.Params.ZeroPoint * scale * n;
        int zp = output.Params.ZeroPoint;
        for (long o = o0; o < o1; o++)
        {
            int v = (int)MathF.Round(ts[o] * scale + bias, MidpointRounding.AwayFromZero) + zp;
            QuantizeKernel.Store(output, o, Math.Min(Math.Max(v, kMin), kMax));
        }
    }

    /// <summary>Applies <see cref="XnnStage"/> to the int32 sums [o0, o1): int8 or uint8 output.</summary>
    private static void XnnRequantize(int* ts, TfLiteTensor output, long o0, long o1, in XnnStage st, int kMin, int kMax)
    {
        float scale = st.Scale, zp = st.ZeroPoint, lo = kMin, hi = kMax;
        long o = o0;
        if (Simd512.IsSupported)
        {
            var vs = Vector512.Create(scale);
            var vz = Vector512.Create(zp);
            var vlo = Vector512.Create(lo);
            var vhi = Vector512.Create(hi);
            for (; o <= o1 - 16; o += 16)
            {
                // Separate multiply and add (the reference kernel is not contracted); vcvtps2dq rounds half to even.
                var v = Vector512.ConvertToSingle(Vector512.Load(ts + o)) * vs + vz;
                var q = Avx512F.ConvertToVector512Int32(Avx512F.Min(Avx512F.Max(v, vlo), vhi));
                if (output.Type == TfLiteType.Int8) Avx512F.ConvertToVector128SByte(q).Store((sbyte*)output.Data + o);
                else Avx512F.ConvertToVector128Byte(q).Store((byte*)output.Data + o);
            }
        }
        for (; o < o1; o++)
        {
            float v = MathF.Round((float)ts[o] * scale + zp, MidpointRounding.ToEven);
            v = MathF.Min(MathF.Max(v, lo), hi);
            QuantizeKernel.Store(output, o, (int)v);
        }
    }

    /// <summary>
    /// Sum pass when the reduced axes form one contiguous block: the input is [outer, R, inner] and the
    /// int32 sums are accumulated with SIMD across `inner` (same integer sums as ReduceSumImpl).
    /// </summary>
    private static bool TrySumContiguousAxes(TfLiteTensor input, List<int> axes, int[] tempSum)
    {
        int rank = input.Dims.Length;
        if (axes.Count == 0) return false;
        // Sorted, de-duplicated axes without allocating (rank <= 8 in practice).
        Span<int> buf = stackalloc int[Math.Max(axes.Count, 1)];
        int nAx = 0;
        foreach (int a0 in axes)
        {
            int a = a0 < 0 ? a0 + rank : a0;
            if (buf[..nAx].Contains(a)) continue;
            int pos = nAx++;
            while (pos > 0 && buf[pos - 1] > a) { buf[pos] = buf[pos - 1]; pos--; }
            buf[pos] = a;
        }
        Span<int> sorted = buf[..nAx];
        for (int k = 1; k < sorted.Length; k++) if (sorted[k] != sorted[k - 1] + 1) return false;
        long outer = 1, r = 1, inner = 1;
        for (int d = 0; d < sorted[0]; d++) outer *= input.Dims[d];
        foreach (int a in sorted) r *= input.Dims[a];
        for (int d = sorted[^1] + 1; d < rank; d++) inner *= input.Dims[d];
        sbyte* x = (sbyte*)input.Data;
        fixed (int* acc = tempSum)
        {
            for (long o = 0; o < outer; o++)
            {
                int* dst = acc + o * inner;
                sbyte* src = x + o * r * inner;
                if (inner == 1)
                {
                    // Row sum.
                    long i = 0;
                    var vs = Vector512<int>.Zero;
                    if (Avx512F.IsSupported)
                        for (; i <= r - 16; i += 16) vs += Avx512F.ConvertToVector512Int32(Vector128.Load(src + i));
                    int sum = Vector512.Sum(vs);
                    for (; i < r; i++) sum += src[i];
                    dst[0] = sum;
                    continue;
                }
                if (Avx512F.IsSupported && inner >= 16 && inner <= int.MaxValue && !DisableColumnSums)
                {
                    // Columns summed in registers (64 per pass over the rows) instead of a load / add / store per row.
                    SumColumns(src, r, inner, (int)inner, dst, add: false);
                    continue;
                }
                for (long j = 0; j < r; j++)
                {
                    sbyte* row = src + j * inner;
                    long c = 0;
                    if (Avx512F.IsSupported)
                        for (; c <= inner - 16; c += 16)
                            (Vector512.Load(dst + c) + Avx512F.ConvertToVector512Int32(Vector128.Load(row + c))).Store(dst + c);
                    for (; c < inner; c++) dst[c] += row[c];
                }
            }
        }
        return true;
    }

    /// <summary>reference_ops::QuantizedMeanOrSum's multiplier for a mean over <paramref name="n"/> elements (unchanged
    /// for a sum).</summary>
    private static (int Mult, int Shift) MeanScale(int outputMultiplier, int outputShift, long n, bool computeSum)
    {
        if (computeSum) return (outputMultiplier, outputShift);
        int shift = 63 - System.Numerics.BitOperations.LeadingZeroCount((ulong)n);
        shift = Math.Min(shift, 32);
        shift = Math.Min(shift, 31 + outputShift);
        return ((int)(((long)outputMultiplier << shift) / n), outputShift - shift);
    }

    /// <summary>Requantizes int32 sums [o0, o1) into int8 outputs (the stage of <see cref="Eval"/>).</summary>
    private static void RequantizeInt8(int* ts, sbyte* dst, long o0, long o1, int mult, int sh, int inZp, long n, int outZp, int kMin, int kMax)
    {
        long o = o0;
        if (Requantize.IsSupported)
        {
            var q = Requantize.Prepare(Vector512.Create(mult), Vector512.Create(sh > 0 ? sh : 0), Vector512.Create(sh > 0 ? 0 : -sh));
            var zpN = Vector512.Create(unchecked((int)(inZp * n)));
            var vzp = Vector512.Create(outZp);
            var vmin = Vector512.Create(kMin);
            var vmax = Vector512.Create(kMax);
            for (; o <= o1 - 16; o += 16)
            {
                var v = Requantize.Apply(Vector512.Load(ts + o) - zpN, in q) + vzp;
                Requantize.StoreInt8(dst + o, Vector512.Min(Vector512.Max(v, vmin), vmax));
            }
        }
        for (; o < o1; o++)
        {
            int shifted = unchecked((int)(ts[o] - inZp * n));
            int v = MultiplyByQuantizedMultiplier(shifted, mult, sh) + outZp;
            dst[o] = (sbyte)Math.Min(Math.Max(v, kMin), kMax);
        }
    }

    /// <summary>
    /// acc[c] (= or +=) Σ_j x[j·ld + c] for columns c &lt; n over rows [0, rows), with int32 accumulators in registers
    /// (64 columns per pass over the rows); integer sums, so any order gives the same result.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SumColumns(sbyte* x, long rows, long ld, int n, int* acc, bool add)
    {
        int c = 0;
        if (Avx512F.IsSupported)
        {
            for (; c <= n - 64; c += 64)
            {
                Vector512<int> a0 = default, a1 = default, a2 = default, a3 = default;
                sbyte* p = x + c;
                for (long j = 0; j < rows; j++, p += ld)
                {
                    a0 += Avx512F.ConvertToVector512Int32(Vector128.Load(p));
                    a1 += Avx512F.ConvertToVector512Int32(Vector128.Load(p + 16));
                    a2 += Avx512F.ConvertToVector512Int32(Vector128.Load(p + 32));
                    a3 += Avx512F.ConvertToVector512Int32(Vector128.Load(p + 48));
                }
                if (add) { a0 += Vector512.Load(acc + c); a1 += Vector512.Load(acc + c + 16); a2 += Vector512.Load(acc + c + 32); a3 += Vector512.Load(acc + c + 48); }
                a0.Store(acc + c); a1.Store(acc + c + 16); a2.Store(acc + c + 32); a3.Store(acc + c + 48);
            }
            for (; c <= n - 16; c += 16)
            {
                Vector512<int> a0 = default, a1 = default;
                sbyte* p = x + c;
                long j = 0;
                for (; j + 1 < rows; j += 2, p += 2 * ld)
                {
                    a0 += Avx512F.ConvertToVector512Int32(Vector128.Load(p));
                    a1 += Avx512F.ConvertToVector512Int32(Vector128.Load(p + ld));
                }
                if (j < rows) a0 += Avx512F.ConvertToVector512Int32(Vector128.Load(p));
                a0 += a1;
                if (add) a0 += Vector512.Load(acc + c);
                a0.Store(acc + c);
            }
        }
        for (; c < n; c++)
        {
            int sum = 0;
            sbyte* p = x + c;
            for (long j = 0; j < rows; j++, p += ld) sum += *p;
            acc[c] = add ? acc[c] + sum : sum;
        }
    }

    private struct RowsTask : IRangeTask
    {
        public sbyte* X;
        public long Rows, Inner;
        /// <summary>Per-task partial sums [Tasks, Inner].</summary>
        public int* Partial;
        public int Tasks;
        public readonly void Run(long start, long end)
        {
            for (long t = start; t < end; t++)
            {
                long r0 = Rows * t / Tasks, r1 = Rows * (t + 1) / Tasks;
                SumColumns(X + r0 * Inner, r1 - r0, Inner, (int)Inner, Partial + t * Inner, add: false);
            }
        }
    }

    [ThreadStatic] private static int[]? _partialSums;

    /// <summary>A/B measurements: run int8 and float MEAN / SUM single-threaded.</summary>
    internal static bool DisableParallel;

    /// <summary>Tests: the single-threaded int8 sum over contiguous axes adds row by row (no register-blocked columns).</summary>
    [ThreadStatic] internal static bool DisableColumnSums;

    /// <summary>
    /// int8 MEAN / SUM of [R, inner] over R (e.g. a global average pool of an NHWC image) across the backend's threads:
    /// each task sums a contiguous range of rows (the rows the row-split kernel before it wrote on that core) into
    /// partial sums that the caller adds and requantizes. Port note: upstream's kernel is single-threaded; the int32
    /// sums (wrapping addition, any order) and the per-output requantization are the same, so the outputs are too.
    /// Only from 64K elements: at T=4 the smaller squeeze-excite means of q_efficientnet_b0 (192x192 input; 17-35K
    /// elements) went 2 -> 5 us, its 48x48x32 and 24x24x144 ones (74-83K) 12 -> 4 us.
    /// </summary>
    private static bool TryEvalRowsParallel(TfLiteTensor input, TfLiteTensor output, List<int> axes, int outputMultiplier,
        int outputShift, bool computeSum, bool xnnpack, CpuBackendContext ctx)
    {
        int threads = ctx.EffectiveNumThreads;
        // AVX-512 only (SumColumns' vector path; its scalar column loop is slower than the serial kernel).
        if (threads <= 1 || !Avx512F.IsSupported || input.Type != TfLiteType.Int8 || output.Type != TfLiteType.Int8 || axes.Count == 0)
            return false;
        int rank = input.Dims.Length;
        // The reduced axes must be one contiguous block ending before the last axis, with only size-1 axes before
        // them: the input is then [R, inner] and the output [inner].
        int lo = rank, hi = -1;
        foreach (int a0 in axes)
        {
            int a = a0 < 0 ? a0 + rank : a0;
            lo = Math.Min(lo, a);
            hi = Math.Max(hi, a);
        }
        if (hi >= rank - 1 || lo < 0 || axes.Count != hi - lo + 1) return false;
        long r = 1, inner = 1;
        for (int d = 0; d < lo; d++) if (input.Dims[d] != 1) return false;
        for (int d = lo; d <= hi; d++)
        {
            bool reduced = false;
            foreach (int a0 in axes) if ((a0 < 0 ? a0 + rank : a0) == d) reduced = true;
            if (!reduced) return false;
            r *= input.Dims[d];
        }
        for (int d = hi + 1; d < rank; d++) inner *= input.Dims[d];
        if (r == 0 || r * inner < 1 << 16 || inner > 1 << 20) return false;
        var (mult, sh) = MeanScale(outputMultiplier, outputShift, r, computeSum);
        var (kMin, kMax) = QuantRange.Of(output.Type);
        var task = new RowsTask { X = (sbyte*)input.Data, Rows = r, Inner = inner };
        int tasks = (int)Math.Min(threads, r);
        if (tasks < 2) return false;
        long need = tasks * inner;
        if (_partialSums == null || _partialSums.Length < need) _partialSums = new int[need];
        fixed (int* part = _partialSums)
        {
            task.Partial = part;
            task.Tasks = tasks;
            ctx.ExecuteRanges(tasks, tasks, ref task);
            for (int t = 1; t < tasks; t++)
            {
                int* src = part + t * inner;
                long c = 0;
                if (Avx512F.IsSupported)
                    for (; c <= inner - 16; c += 16) (Vector512.Load(part + c) + Vector512.Load(src + c)).Store(part + c);
                for (; c < inner; c++) part[c] += src[c];
            }
            if (xnnpack) XnnRequantize(part, output, 0, inner, new XnnStage(input, output, r, computeSum), kMin, kMax);
            else if (computeSum && input.Type == TfLiteType.UInt8) OptimizedSumRequantize(part, input, output, 0, inner, r, kMin, kMax);
            else RequantizeInt8(part, (sbyte*)output.Data, 0, inner, mult, sh, input.Params.ZeroPoint, r, output.Params.ZeroPoint, kMin, kMax);
        }
        return true;
    }

    /// <summary>
    /// Port of reference_ops::QuantizedMeanOrSum (compute_sum=false); with <paramref name="xnnpack"/> (int8 / uint8,
    /// the default mode) the sums go through XNNPACK's stage (<see cref="XnnStage"/>) instead.
    /// </summary>
    public static void Eval(TfLiteTensor input, TfLiteTensor output, List<int> axes, int outputMultiplier, int outputShift,
        bool computeSum = false, CpuBackendContext? ctx = null, bool xnnpack = false)
    {
        var (kMin, kMax) = QuantRange.Of(output.Type);
        long numOutputs = output.NumElements;
        if (ctx != null && !DisableParallel && TryEvalRowsParallel(input, output, axes, outputMultiplier, outputShift, computeSum, xnnpack, ctx)) return;
        if (_tempSum == null || _tempSum.Length < Math.Max(numOutputs, 1)) _tempSum = new int[Math.Max(numOutputs, 1)];
        var tempSum = _tempSum;
        Array.Clear(tempSum, 0, (int)Math.Max(numOutputs, 1));
        foreach (int d in input.Dims)
            if (d == 0)
            {
                for (long i = 0; i < numOutputs; i++) QuantizeKernel.Store(output, i, 0);
                return;
            }
        // ReduceSumImpl over raw values.
        int rank = input.Dims.Length;
        long total = input.NumElements;
        if (input.Type == TfLiteType.Int8 && TrySumContiguousAxes(input, axes, tempSum)) goto Requantize;
        Span<long> st = stackalloc long[Math.Max(rank, 1)];
        long accS = 1;
        for (int d = rank - 1; d >= 0; d--)
        {
            if (axes.Contains(d)) { st[d] = 0; continue; }
            st[d] = accS;
            accS *= input.Dims[d];
        }
        Span<int> idx = stackalloc int[Math.Max(rank, 1)];
        long outIdx = 0;
        for (long i = 0; i < total; i++)
        {
            tempSum[outIdx] = unchecked(tempSum[outIdx] + QuantizeKernel.Load(input, i));
            for (int d = rank - 1; d >= 0; d--)
            {
                outIdx += st[d];
                if (++idx[d] < input.Dims[d]) break;
                outIdx -= st[d] * idx[d];
                idx[d] = 0;
            }
        }
    Requantize:
        long numElementsInAxis = 1;
        foreach (int a in axes) numElementsInAxis *= input.Dims[a];
        if (numElementsInAxis == 0) return;
        // Port note: upstream's (wheel) int8 / int16 SUM matches the reference stage, its uint8 SUM the optimized one.
        if (xnnpack || (computeSum && input.Type == TfLiteType.UInt8))
        {
            fixed (int* ts = tempSum)
            {
                if (xnnpack) XnnRequantize(ts, output, 0, numOutputs, new XnnStage(input, output, numElementsInAxis, computeSum), kMin, kMax);
                else OptimizedSumRequantize(ts, input, output, 0, numOutputs, numElementsInAxis, kMin, kMax);
            }
            return;
        }
        int mult = outputMultiplier, sh = outputShift;
        if (!computeSum)
        {
            int shift = 63 - System.Numerics.BitOperations.LeadingZeroCount((ulong)numElementsInAxis);
            shift = Math.Min(shift, 32);
            shift = Math.Min(shift, 31 + outputShift);
            mult = (int)(((long)outputMultiplier << shift) / numElementsInAxis);
            sh = outputShift - shift;
        }
        int inZp = input.Params.ZeroPoint, outZp = output.Params.ZeroPoint;
        long o0 = 0;
        if (output.Type == TfLiteType.Int8 && Requantize.IsSupported)
        {
            var q = Requantize.Prepare(Vector512.Create(mult), Vector512.Create(sh > 0 ? sh : 0), Vector512.Create(sh > 0 ? 0 : -sh));
            var zpN = Vector512.Create(unchecked((int)(inZp * numElementsInAxis)));
            var vzp = Vector512.Create(outZp);
            var vmin = Vector512.Create(kMin);
            var vmax = Vector512.Create(kMax);
            sbyte* dst = (sbyte*)output.Data;
            fixed (int* ts = tempSum)
                for (; o0 <= numOutputs - 16; o0 += 16)
                {
                    var v = Requantize.Apply(Vector512.Load(ts + o0) - zpN, in q) + vzp;
                    Requantize.StoreInt8(dst + o0, Vector512.Min(Vector512.Max(v, vmin), vmax));
                }
        }
        for (long o = o0; o < numOutputs; o++)
        {
            int shifted = unchecked((int)(tempSum[o] - inZp * numElementsInAxis));
            int v = MultiplyByQuantizedMultiplier(shifted, mult, sh) + outZp;
            v = Math.Min(Math.Max(v, kMin), kMax);
            QuantizeKernel.Store(output, o, v);
        }
    }
}

/// <summary>Port of reference_ops::QuantizedReduceProd (int8/int16): each product step rescaled by
/// input_scale / output_scale^(1/N) (GetQuantProdScaling).</summary>
internal static unsafe class QuantProd
{
    [ThreadStatic] private static int[]? _temp;

    public static (int Multiplier, int Shift) Prepare(TfLiteTensor input, TfLiteTensor output)
    {
        long inSize = input.NumElements, outSize = output.NumElements;
        if (inSize == 0 || outSize == 0) return (0, 0);
        int reduced = (int)(inSize / outSize);
        double scaling = input.Params.Scale / Math.Pow(output.Params.Scale, 1.0 / reduced);
        QuantizeMultiplier(scaling, out int m, out int sh);
        return (m, sh);
    }

    public static void Eval(TfLiteTensor input, TfLiteTensor output, List<int> axes, int multiplier, int shift)
    {
        foreach (int d in input.Dims) if (d == 0) return;
        var (kMin, kMax) = QuantRange.Of(output.Type);
        long numOutputs = output.NumElements;
        if (_temp == null || _temp.Length < numOutputs) _temp = new int[Math.Max(numOutputs, 1)];
        var prod = _temp;
        int rank = input.Dims.Length;
        Span<long> st = stackalloc long[Math.Max(rank, 1)];
        long acc = 1;
        for (int d = rank - 1; d >= 0; d--)
        {
            if (axes.Contains(d)) { st[d] = 0; continue; }
            st[d] = acc;
            acc *= input.Dims[d];
        }
        Span<int> idx = stackalloc int[Math.Max(rank, 1)];
        int zp = input.Params.ZeroPoint;
        long total = input.NumElements, outIdx = 0;
        for (long i = 0; i < total; i++)
        {
            int v = QuantizeKernel.Load(input, i) - zp;
            bool first = true;
            foreach (int a in axes) if (idx[a] != 0) { first = false; break; }
            prod[outIdx] = first ? v : MultiplyByQuantizedMultiplier((long)prod[outIdx] * v, multiplier, shift);
            for (int d = rank - 1; d >= 0; d--)
            {
                outIdx += st[d];
                if (++idx[d] < input.Dims[d]) break;
                outIdx -= st[d] * idx[d];
                idx[d] = 0;
            }
        }
        int outZp = output.Params.ZeroPoint;
        for (long o = 0; o < numOutputs; o++)
        {
            int r = MultiplyByQuantizedMultiplier((long)prod[o], multiplier, shift) + outZp;
            QuantizeKernel.Store(output, o, Math.Min(Math.Max(r, kMin), kMax));
        }
    }
}
