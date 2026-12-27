// Hybrid (dynamic-range quantized) kernels: float activations × int8 weights.
// Ports of EvalHybridDense (tflite/kernels/fully_connected.cc) and the tensor_utils helpers it uses
// (BatchQuantizeFloats in tflite/kernels/internal/portable_tensor_utils.h; NeonSymmetricQuantizeFloats /
// NeonAsymmetricQuantizeFloats in tflite/kernels/internal/optimized/neon_tensor_utils.cc, which x86 builds dispatch
// to through sse_tensor_utils.h; PortableSymmetricQuantizeFloats / PortableAsymmetricQuantizeFloats in
// tflite/kernels/internal/reference/portable_tensor_utils.cc).
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Runtime.InteropServices;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

/// <summary>Scratch and packed weights of a hybrid GEMM (allocated in Prepare / first Eval).</summary>
internal sealed unsafe class HybridGemmData : IDisposable
{
    public readonly PackedInt8Matrix Packed = new();
    public nint PackedSource;
    public byte* QuantizedInput; // (q + 128) as unsigned, rows padded to Kp
    public long QuantizedCapacity;
    public float[] ScalingFactors = [];
    public int[] InputOffsets = [];
    public float[]? PerChannelScale;

    public void EnsureRows(int rows, int kp)
    {
        long need = (long)rows * kp;
        if (need > QuantizedCapacity)
        {
            if (QuantizedInput != null) NativeMemory.AlignedFree(QuantizedInput);
            QuantizedInput = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(need, 64), 64);
            QuantizedCapacity = need;
        }
        if (ScalingFactors.Length < rows) { ScalingFactors = new float[rows]; InputOffsets = new int[rows]; }
    }

    public void Dispose()
    {
        Packed.Dispose();
        if (QuantizedInput != null) NativeMemory.AlignedFree(QuantizedInput);
        QuantizedInput = null;
        QuantizedCapacity = 0;
    }
}

internal static unsafe class HybridUtil
{
    private static int Round(float v) => (int)MathF.Round(v, MidpointRounding.AwayFromZero); // TfLiteRound

    /// <summary>
    /// static_cast&lt;int32_t&gt;(float) as x86 compiles it (cvttss2si): truncation, INT_MIN for NaN and out-of-range
    /// values (C# casts saturate instead).
    /// </summary>
    private static int CvtT(float v) => float.IsNaN(v) || v >= 2147483648f || v < -2147483648f ? int.MinValue : (int)v;

    /// <summary>
    /// tensor_utils::BatchQuantizeFloats for one row as upstream's x86 builds run it, writing q + 128 (unsigned)
    /// followed by zero padding to <paramref name="kp"/> (a zero activation contributes 128·w, which the epilogue
    /// removes via row sums; padding contributes nothing because the packed weights are zero there).
    /// x86 builds define USE_NEON (neon_check.h: SSE4.1 with NEON_2_SSE) and sse_tensor_utils.h dispatches
    /// SymmetricQuantizeFloats / AsymmetricQuantizeFloats with NEON_OR_PORTABLE, so this is
    /// NeonSymmetricQuantizeFloats / NeonAsymmetricQuantizeFloats (see <see cref="QuantizeWithRange"/>).
    /// </summary>
    public static void QuantizeRow(float* values, int size, byte* dst, int kp, bool asymmetric, out float scalingFactor, out int offset)
    {
        MinMax(values, size, out float mn, out float mx);
        QuantizeWithRange(values, 0, size, size, dst, asymmetric, mn, mx, out scalingFactor, out offset);
        for (int i = size; i < kp; i++) dst[i] = 0;
    }

    /// <summary>
    /// <see cref="QuantizeRow"/> of a large tensor (a whole conv input image) split across the backend's threads:
    /// per-chunk min / max combined (exact in any order), then every chunk quantized with the parameters of the
    /// whole range (elementwise; the vector / tail split stays at the whole row's size / 8 · 8), so the bytes and the
    /// parameters are those of the single-threaded call.
    /// </summary>
    public static void QuantizeRow(float* values, int size, byte* dst, int kp, bool asymmetric, CpuBackendContext? ctx,
        out float scalingFactor, out int offset)
    {
        int threads = ctx?.EffectiveNumThreads ?? 1;
        if (threads <= 1 || size < 1 << 16)
        {
            QuantizeRow(values, size, dst, kp, asymmetric, out scalingFactor, out offset);
            return;
        }
        float* mins = stackalloc float[threads];
        float* maxs = stackalloc float[threads];
        var mm = new MinMaxTask { V = values, Size = size, Chunks = threads, Mins = mins, Maxs = maxs };
        ctx!.ExecuteRanges(threads, threads, ref mm);
        float mn = mins[0], mx = maxs[0];
        for (int t = 1; t < threads; t++) { mn = MathF.Min(mn, mins[t]); mx = MathF.Max(mx, maxs[t]); }
        var qt = new QuantizeChunksTask { V = values, Dst = dst, Size = size, Chunks = threads, Asym = asymmetric, Mn = mn, Mx = mx };
        ctx.ExecuteRanges(threads, threads, ref qt);
        QuantizeWithRange(values, 0, 0, size, dst, asymmetric, mn, mx, out scalingFactor, out offset);
        for (int i = size; i < kp; i++) dst[i] = 0;
    }

    private struct MinMaxTask : IRangeTask
    {
        public float* V, Mins, Maxs;
        public int Size, Chunks;
        public readonly void Run(long start, long end)
        {
            for (long t = start; t < end; t++)
            {
                int a = (int)((long)Size * t / Chunks), b = (int)((long)Size * (t + 1) / Chunks);
                MinMax(V + a, b - a, out Mins[t], out Maxs[t]);
            }
        }
    }

    private struct QuantizeChunksTask : IRangeTask
    {
        public float* V;
        public byte* Dst;
        public int Size, Chunks;
        public bool Asym;
        public float Mn, Mx;
        public readonly void Run(long start, long end)
        {
            for (long t = start; t < end; t++)
            {
                int a = (int)((long)Size * t / Chunks), b = (int)((long)Size * (t + 1) / Chunks);
                QuantizeWithRange(V, a, b, Size, Dst, Asym, Mn, Mx, out _, out _);
            }
        }
    }

    /// <summary>
    /// The quantization step of <see cref="QuantizeRow"/> for the value range [mn, mx] of a row of
    /// <paramref name="size"/> values, writing elements [from, to). It differs from the portable functions
    /// (<see cref="QuantizeRowPortable"/>) in two ways:
    /// <list type="bullet">
    /// <item>The first size / 8 · 8 values round with RoundToNearest's pre-ARMv8 form (NEON_2_SSE defines no
    /// __ARM_ARCH, so no vcvtaq): trunc(m + (m &lt; 0 ? −0.5 : 0.5)) in float, where m = v · inv. It equals
    /// TfLiteRound(m) except at m = ±0.49999997 (the float sum rounds up to 1). The tail uses TfLiteRound.</item>
    /// <item>Asymmetric: the rounded value is added to the zero point (offset + round(m), the portable function
    /// rounds offset + m), the range rmax − rmin is a float subtraction (NeonMinMax returns floats) before it is
    /// widened for the double scale, and the reciprocal is (float)(1.0 / scaling_factor).</item>
    /// </list>
    /// NeonSymmetricQuantizeFloats takes its min / max from std::minmax_element and its scale like the portable one.
    /// </summary>
    private static void QuantizeWithRange(float* values, int from, int to, int size, byte* dst, bool asymmetric, float mn, float mx,
        out float scalingFactor, out int offset)
    {
        int qmin, qmax;
        float inv;
        if (!asymmetric)
        {
            const int kScale = 127;
            offset = 0;
            float range = MathF.Max(MathF.Abs(mn), MathF.Abs(mx));
            if (range == 0)
            {
                new Span<byte>(dst + from, to - from).Fill(128);
                scalingFactor = 1;
                return;
            }
            scalingFactor = range / kScale;
            inv = kScale / range;
            qmin = -kScale;
            qmax = kScale;
        }
        else
        {
            const int kMin = -128, kMax = 127;
            // NeonMinMax starts from 0.
            float rmin = MathF.Min(0f, mn), rmax = MathF.Max(0f, mx);
            if (rmin == rmax)
            {
                new Span<byte>(dst + from, to - from).Fill(128);
                scalingFactor = 1;
                offset = 0;
                return;
            }
            double scale = (double)(rmax - rmin) / (kMax - (double)kMin);
            double zpFromMin = kMin - rmin / scale;
            double zpFromMax = kMax - rmax / scale;
            double zpFromMinErr = Math.Abs((double)kMin) + Math.Abs(rmin / scale);
            double zpFromMaxErr = Math.Abs((double)kMax) + Math.Abs(rmax / scale);
            double zp = zpFromMinErr < zpFromMaxErr ? zpFromMin : zpFromMax;
            offset = zp <= kMin ? kMin : zp >= kMax ? kMax : (sbyte)Math.Round(zp, MidpointRounding.AwayFromZero);
            scalingFactor = (float)scale;
            inv = scalingFactor == 0 ? 0 : (float)(1.0 / scalingFactor);
            qmin = kMin;
            qmax = kMax;
        }
        int vecEnd = size / 8 * 8;
        int i = from, mid = Math.Min(to, vecEnd);
        if (i < mid) i += QuantizeVecNeon(values + i, mid - i, dst + i, inv, offset, qmin, qmax);
        for (; i < mid; i++)
        {
            float m = values[i] * inv;
            dst[i] = (byte)(Math.Clamp(unchecked(CvtT(m + (m < 0 ? -0.5f : 0.5f)) + offset), qmin, qmax) + 128);
        }
        for (; i < to; i++)
            dst[i] = (byte)(Math.Clamp(unchecked(offset + CvtT(MathF.Round(inv * values[i], MidpointRounding.AwayFromZero))), qmin, qmax) + 128);
    }

    /// <summary>
    /// The portable functions, PortableSymmetricQuantizeFloats / PortableAsymmetricQuantizeFloats (q + 128, padded
    /// to <paramref name="kp"/>), for the callers that name them (FULLY_CONNECTED's EvalBlockwiseFilter calls
    /// tensor_utils::PortableAsymmetricQuantizeFloats and QuantizeRowsSymmetric, which rounds like
    /// PortableSymmetricQuantizeFloats). Asymmetric: round(offset + v · inv), the double range, inv = 1.0f / scale.
    /// </summary>
    public static void QuantizeRowPortable(float* values, int size, byte* dst, int kp, bool asymmetric, out float scalingFactor, out int offset)
    {
        MinMax(values, size, out float mn, out float mx);
        if (!asymmetric)
        {
            offset = 0;
            const int kScale = 127;
            float range = MathF.Max(MathF.Abs(mn), MathF.Abs(mx));
            if (range == 0)
            {
                new Span<byte>(dst, size).Fill(128);
                scalingFactor = 1;
            }
            else
            {
                scalingFactor = range / kScale;
                float inv = kScale / range;
                int i0 = QuantizeVec(values, size, dst, inv, 0, -kScale, kScale);
                for (int i = i0; i < size; i++)
                    dst[i] = (byte)(Math.Clamp(Round(values[i] * inv), -kScale, kScale) + 128);
            }
        }
        else
        {
            const int kMin = -128, kMax = 127;
            double rmin = Math.Min(0.0f, mn), rmax = Math.Max(0.0f, mx);
            if (rmin == rmax)
            {
                new Span<byte>(dst, size).Fill(128);
                scalingFactor = 1;
                offset = 0;
            }
            else
            {
                double scale = (rmax - rmin) / (kMax - (double)kMin);
                double zpFromMin = kMin - rmin / scale;
                double zpFromMax = kMax - rmax / scale;
                double zpFromMinErr = Math.Abs((double)kMin) + Math.Abs(rmin / scale);
                double zpFromMaxErr = Math.Abs((double)kMax) + Math.Abs(rmax / scale);
                double zp = zpFromMinErr < zpFromMaxErr ? zpFromMin : zpFromMax;
                int nudged = zp <= kMin ? kMin : zp >= kMax ? kMax : (sbyte)Math.Round(zp, MidpointRounding.AwayFromZero);
                scalingFactor = (float)scale;
                offset = nudged;
                float inv = 1.0f / scalingFactor;
                int i0 = QuantizeVec(values, size, dst, inv, offset, kMin, kMax);
                for (int i = i0; i < size; i++)
                    dst[i] = (byte)(Math.Clamp(Round(offset + values[i] * inv), kMin, kMax) + 128);
            }
        }
        for (int i = size; i < kp; i++) dst[i] = 0;
    }

    /// <summary>
    /// Vector form of <c>clamp(cvtt(m + (m &lt; 0 ? −0.5 : 0.5)) + offset) + 128</c>, m = v · inv (the NEON loop of
    /// Neon(A)SymmetricQuantizeFloats). (m &amp; sign) | 0.5 gives −0.5 for −0.0 too, which truncates to 0 either way;
    /// NaN and out-of-range sums convert to INT_MIN like vcvtq_s32_f32 under NEON_2_SSE. Returns the number of elements
    /// processed.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int QuantizeVecNeon(float* values, int size, byte* dst, float inv, int offset, int qmin, int qmax)
    {
        int i = 0;
        if (Avx512F.IsSupported)
        {
            var vinv = Vector512.Create(inv);
            var half = Vector512.Create(0.5f);
            var sign = Vector512.Create(int.MinValue).AsSingle();
            var voff = Vector512.Create(offset);
            var lo = Vector512.Create(qmin);
            var hi = Vector512.Create(qmax);
            var flip = Vector128.Create((byte)0x80);
            for (; i <= size - 32; i += 32)
            {
                var m0 = Vector512.Load(values + i) * vinv;
                var m1 = Vector512.Load(values + i + 16) * vinv;
                var q0 = Avx512F.ConvertToVector512Int32WithTruncation(m0 + ((m0 & sign) | half)) + voff;
                var q1 = Avx512F.ConvertToVector512Int32WithTruncation(m1 + ((m1 & sign) | half)) + voff;
                q0 = Vector512.Min(Vector512.Max(q0, lo), hi);
                q1 = Vector512.Min(Vector512.Max(q1, lo), hi);
                (Avx512F.ConvertToVector128SByte(q0).AsByte() ^ flip).Store(dst + i);
                (Avx512F.ConvertToVector128SByte(q1).AsByte() ^ flip).Store(dst + i + 16);
            }
            for (; i <= size - 16; i += 16)
            {
                var m = Vector512.Load(values + i) * vinv;
                var q = Avx512F.ConvertToVector512Int32WithTruncation(m + ((m & sign) | half)) + voff;
                q = Vector512.Min(Vector512.Max(q, lo), hi);
                (Avx512F.ConvertToVector128SByte(q).AsByte() ^ flip).Store(dst + i);
            }
        }
        else if (Avx2.IsSupported)
        {
            var vinv = Vector256.Create(inv);
            var half = Vector256.Create(0.5f);
            var sign = Vector256.Create(int.MinValue).AsSingle();
            var voff = Vector256.Create(offset);
            var lo = Vector256.Create(qmin);
            var hi = Vector256.Create(qmax);
            var flip = Vector256.Create((byte)0x80);
            for (; i <= size - 32; i += 32)
            {
                var m0 = Vector256.Load(values + i) * vinv;
                var m1 = Vector256.Load(values + i + 8) * vinv;
                var m2 = Vector256.Load(values + i + 16) * vinv;
                var m3 = Vector256.Load(values + i + 24) * vinv;
                var q0 = Vector256.Min(Vector256.Max(Avx.ConvertToVector256Int32WithTruncation(m0 + ((m0 & sign) | half)) + voff, lo), hi);
                var q1 = Vector256.Min(Vector256.Max(Avx.ConvertToVector256Int32WithTruncation(m1 + ((m1 & sign) | half)) + voff, lo), hi);
                var q2 = Vector256.Min(Vector256.Max(Avx.ConvertToVector256Int32WithTruncation(m2 + ((m2 & sign) | half)) + voff, lo), hi);
                var q3 = Vector256.Min(Vector256.Max(Avx.ConvertToVector256Int32WithTruncation(m3 + ((m3 & sign) | half)) + voff, lo), hi);
                var b = Vector256.Narrow(Vector256.Narrow(q0, q1), Vector256.Narrow(q2, q3)).AsByte() ^ flip;
                b.Store(dst + i);
            }
        }
        return i;
    }

    /// <summary>
    /// Minimum and maximum in one pass (std::minmax_element in BatchQuantizeFloats). Port note: vminps /
    /// vmaxps keep the second operand when a NaN is involved, while minmax_element ignores NaNs after the first
    /// element; inputs with NaNs have no meaningful quantization either way.
    /// </summary>
    internal static void MinMax(float* v, int size, out float mn, out float mx)
    {
        int i = 0;
        if (Avx512F.IsSupported && size >= 64)
        {
            Vector512<float> lo0 = Vector512.Load(v), hi0 = lo0, lo1 = lo0, hi1 = lo0, lo2 = lo0, hi2 = lo0, lo3 = lo0, hi3 = lo0;
            for (; i <= size - 64; i += 64)
            {
                var a = Vector512.Load(v + i); var b = Vector512.Load(v + i + 16);
                var c = Vector512.Load(v + i + 32); var d = Vector512.Load(v + i + 48);
                lo0 = Avx512F.Min(lo0, a); hi0 = Avx512F.Max(hi0, a);
                lo1 = Avx512F.Min(lo1, b); hi1 = Avx512F.Max(hi1, b);
                lo2 = Avx512F.Min(lo2, c); hi2 = Avx512F.Max(hi2, c);
                lo3 = Avx512F.Min(lo3, d); hi3 = Avx512F.Max(hi3, d);
            }
            var lo = Avx512F.Min(Avx512F.Min(lo0, lo1), Avx512F.Min(lo2, lo3));
            var hi = Avx512F.Max(Avx512F.Max(hi0, hi1), Avx512F.Max(hi2, hi3));
            mn = lo[0]; mx = hi[0];
            for (int j = 1; j < 16; j++) { mn = MathF.Min(mn, lo[j]); mx = MathF.Max(mx, hi[j]); }
        }
        else if (Avx.IsSupported && size >= 32)
        {
            Vector256<float> lo0 = Vector256.Load(v), hi0 = lo0, lo1 = lo0, hi1 = lo0, lo2 = lo0, hi2 = lo0, lo3 = lo0, hi3 = lo0;
            for (; i <= size - 32; i += 32)
            {
                var a = Vector256.Load(v + i); var b = Vector256.Load(v + i + 8);
                var c = Vector256.Load(v + i + 16); var d = Vector256.Load(v + i + 24);
                lo0 = Avx.Min(lo0, a); hi0 = Avx.Max(hi0, a);
                lo1 = Avx.Min(lo1, b); hi1 = Avx.Max(hi1, b);
                lo2 = Avx.Min(lo2, c); hi2 = Avx.Max(hi2, c);
                lo3 = Avx.Min(lo3, d); hi3 = Avx.Max(hi3, d);
            }
            var lo = Avx.Min(Avx.Min(lo0, lo1), Avx.Min(lo2, lo3));
            var hi = Avx.Max(Avx.Max(hi0, hi1), Avx.Max(hi2, hi3));
            mn = lo[0]; mx = hi[0];
            for (int j = 1; j < 8; j++) { mn = MathF.Min(mn, lo[j]); mx = MathF.Max(mx, hi[j]); }
        }
        else
        {
            if (size == 0) { mn = mx = 0; return; }
            mn = mx = v[0];
        }
        for (; i < size; i++)
        {
            if (v[i] < mn) mn = v[i];
            if (v[i] > mx) mx = v[i];
        }
    }

    /// <summary>
    /// Vector form of <c>clamp(TfLiteRound(offset + v * inv)) + 128</c> (offset 0 gives the symmetric
    /// formula round(v * inv): adding 0f is exact). Rounding half away from zero is computed exactly as
    /// trunc(x) ± 1 when |x − trunc(x)| ≥ 0.5. Returns the number of elements processed.
    /// </summary>
    private static int QuantizeVec(float* values, int size, byte* dst, float inv, int offset, int qmin, int qmax)
    {
        if (!Avx512F.IsSupported) return 0;
        var vinv = Vector512.Create(inv);
        var voff = Vector512.Create((float)offset);
        // round half away from zero = trunc(x + copysign(0.49999997, x)): exact for |x| < 2^23 (the largest float
        // below 0.5 never carries an x below .5 over the next integer); larger |x| clamp to qmin / qmax anyway.
        var almostHalf = Vector512.Create(0.49999997f);
        var sign = Vector512.Create(int.MinValue).AsSingle();
        var lo = Vector512.Create(qmin);
        var hi = Vector512.Create(qmax);
        var flip = Vector128.Create((byte)0x80);
        int i = 0;
        for (; i <= size - 32; i += 32)
        {
            var x0 = voff + Vector512.Load(values + i) * vinv;
            var x1 = voff + Vector512.Load(values + i + 16) * vinv;
            var q0 = Avx512F.ConvertToVector512Int32WithTruncation(x0 + ((x0 & sign) | almostHalf));
            var q1 = Avx512F.ConvertToVector512Int32WithTruncation(x1 + ((x1 & sign) | almostHalf));
            q0 = Vector512.Min(Vector512.Max(q0, lo), hi);
            q1 = Vector512.Min(Vector512.Max(q1, lo), hi);
            (Avx512F.ConvertToVector128SByte(q0).AsByte() ^ flip).Store(dst + i);
            (Avx512F.ConvertToVector128SByte(q1).AsByte() ^ flip).Store(dst + i + 16);
        }
        for (; i <= size - 16; i += 16)
        {
            var x = voff + Vector512.Load(values + i) * vinv;
            var q = Vector512.Min(Vector512.Max(Avx512F.ConvertToVector512Int32WithTruncation(x + ((x & sign) | almostHalf)), lo), hi);
            (Avx512F.ConvertToVector128SByte(q).AsByte() ^ flip).Store(dst + i);
        }
        return i;
    }

    /// <summary>Per-channel scales when the filter is per-channel quantized along dim 0, else null.</summary>
    public static float[]? PerChannelScales(TfLiteTensor filter)
    {
        if (filter.Quantization.Affine is not { } a || a.Scale.Length <= 1) return null;
        EnsureEq(a.QuantizedDimension, 0);
        EnsureEq(a.Scale.Length, filter.Dims[0]);
        return a.Scale;
    }

    /// <summary>
    /// result[b, n] (pre-filled with bias) += hybrid GEMM of float rows <paramref name="input"/>[b, k]
    /// against the int8 matrix packed in <paramref name="d"/>.
    /// </summary>
    public static void Run(HybridGemmData d, float* input, int batches, int k, float filterScale, bool asymmetric,
        float* result, int ldResult, CpuBackendContext ctx)
    {
        var w = d.Packed;
        d.EnsureRows(batches, w.Kp);
        for (int b = 0; b < batches; b++)
        {
            QuantizeRow(input + (long)b * k, k, d.QuantizedInput + (long)b * w.Kp, w.Kp, asymmetric, out float sf, out int off);
            // Per-tensor: scaling_factors[b] *= filter->params.scale (EvalHybridDense).
            d.ScalingFactors[b] = d.PerChannelScale == null ? sf * filterScale : sf;
            d.InputOffsets[b] = off;
        }
        fixed (float* sfp = d.ScalingFactors)
        fixed (int* offp = d.InputOffsets)
        fixed (int* rs = w.RowSums)
        fixed (float* pcs = d.PerChannelScale)
        {
            var epi = new HybridEpilogue
            {
                Result = result, Ldc = ldResult, ScalingFactors = sfp, InputOffsets = offp, RowSums = rs,
                PerChannelScale = d.PerChannelScale != null ? pcs : null, RowsPerBatch = 1,
            };
            GemmInt8.Run(batches, w.N, d.QuantizedInput, w.Kp, w, in epi, ctx);
        }
    }

    public static bool IsZeroVector(float* v, long n)
    {
        for (long i = 0; i < n; i++) if (v[i] != 0) return false;
        return true;
    }
}

/// <summary>Port of EvalHybridDense (dense int8 weights; int4/int2 and sparse weights are not ported).</summary>
internal static unsafe class HybridFullyConnected
{
    public static void Prepare(TfLiteTensor filter, HybridGemmData d)
    {
        EnsureMsg(filter.Type == TfLiteType.Int8, $"Hybrid FULLY_CONNECTED with {filter.Type.GetName()} weights is not supported yet by the C# port.");
        d.PerChannelScale = HybridUtil.PerChannelScales(filter);
    }

    public static void Eval(TfLiteContext c, TfLiteFullyConnectedParams p, TfLiteTensor input, TfLiteTensor filter,
        TfLiteTensor? bias, TfLiteTensor output, HybridGemmData d)
    {
        int inputSize = filter.Dims[1];
        long total = input.NumElements;
        int batches = (int)(total / inputSize);
        int units = filter.Dims[0];
        float* o = (float*)output.Data;
        if (bias != null)
        {
            var bs = new ReadOnlySpan<float>(bias.Data, units);
            for (int b = 0; b < batches; b++) bs.CopyTo(new Span<float>(o + (long)b * units, units));
        }
        else new Span<float>(o, batches * units).Clear();
        if (!HybridUtil.IsZeroVector((float*)input.Data, total))
        {
            if (d.PackedSource != (nint)filter.Data || !IsConstantTensor(filter))
            {
                d.Packed.Pack((sbyte*)filter.Data, units, inputSize, inputSize);
                d.PackedSource = (nint)filter.Data;
            }
            HybridUtil.Run(d, (float*)input.Data, batches, inputSize, filter.Params.Scale, p.AsymmetricQuantizeInputs, o, units,
                c.CpuBackendContext);
        }
        LstmEvalFloat.ApplyActivationToVector(o, batches * units, p.Activation, o);
    }
}

/// <summary>
/// Ports of conv.cc EvalHybridPerChannel (asymmetric input quantization, per-channel filter scales)
/// and EvalHybrid (symmetric input quantization, per-tensor filter scale), both via
/// optimized_ops::HybridConv{,PerChannel}: im2col on the quantized image, int8 GEMM,
/// <c>out = clamp((acc − row_sums·zp) · scale + bias)</c>.
/// </summary>
internal static unsafe class HybridConv
{
    public sealed class Data : IDisposable
    {
        public readonly HybridGemmData Gemm = new();
        public bool PerChannel;
        public int Groups = 1;
        public float FilterScale;
        public byte* Image; // quantized image (q + 128)
        public long ImageCapacity;
        public byte* Col;
        public long ColCapacity;
        /// <summary>Grouped convolution with one input and one output channel per group: the filter transposed to the
        /// depthwise layout [fh, fw, C], run by the vectorized hybrid depthwise kernel.</summary>
        public sbyte[]? DepthwiseWeights;
        public nint DepthwiseSource;
        public HybridDepthwise.Data? Depthwise;

        public void Dispose()
        {
            Gemm.Dispose();
            if (Image != null) NativeMemory.AlignedFree(Image);
            if (Col != null) NativeMemory.AlignedFree(Col);
            Image = Col = null;
            ImageCapacity = ColCapacity = 0;
        }
    }

    private static byte* EnsureBuffer(ref byte* p, ref long cap, long need)
    {
        if (need > cap)
        {
            if (p != null) NativeMemory.AlignedFree(p);
            p = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(need, 64), 64);
            cap = need;
        }
        return p;
    }

    public static void Prepare(TfLiteTensor filter, int groups, Data d)
    {
        EnsureMsg(filter.Type == TfLiteType.Int8, $"Hybrid CONV_2D with {filter.Type.GetName()} weights is not supported yet by the C# port.");
        var a = filter.Quantization.Affine;
        d.Groups = groups;
        if (groups != 1)
        {
            // Grouped hybrid convolution requires per-channel scales and runs the reference kernel.
            Ensure(a != null);
            EnsureEq(a!.QuantizedDimension, 0);
            EnsureEq(a.Scale.Length, filter.Dims[0]);
            d.PerChannel = true;
            d.FilterScale = a.Scale[0];
            d.Gemm.PerChannelScale = a.Scale;
            return;
        }
        d.PerChannel = false;
        d.FilterScale = filter.Params.Scale;
        if (a != null && a.Scale.Length > 1)
        {
            d.FilterScale = a.Scale[0];
            for (int i = 1; i < a.Scale.Length; i++)
                if (a.Scale[i] != a.Scale[0]) { d.PerChannel = true; break; }
        }
        d.Gemm.PerChannelScale = d.PerChannel ? HybridUtil.PerChannelScales(filter) : null;
    }

    public static void Eval(TfLiteContext c, TfLiteConvParams p, TfLitePaddingValues pad, TfLiteTensor input, TfLiteTensor filter,
        TfLiteTensor? bias, TfLiteTensor output, Data d)
    {
        if (d.Groups != 1)
        {
            if (d.Groups == input.Dims[3] && filter.Dims[3] == 1 && filter.Dims[0] == d.Groups && Avx512BW.IsSupported &&
                !HybridDepthwise.ForceReference && !ForceGroupedReference)
            {
                EvalDepthwiseLike(c, p, pad, input, filter, bias, output, d);
                return;
            }
            EvalGroupedReference(p, pad, input, filter, bias, output, d);
            return;
        }
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], inC = input.Dims[3];
        int fh = filter.Dims[1], fw = filter.Dims[2];
        int outH = output.Dims[1], outW = output.Dims[2], outC = output.Dims[3];
        int k = fh * fw * inC;
        var w = d.Gemm.Packed;
        if (d.Gemm.PackedSource != (nint)filter.Data || !IsConstantTensor(filter))
        {
            w.Pack((sbyte*)filter.Data, outC, k, k);
            d.Gemm.PackedSource = (nint)filter.Data;
        }
        int kp = w.Kp;
        int imageSize = inH * inW * inC;
        int rows = outH * outW;
        byte* image = EnsureBuffer(ref d.Image, ref d.ImageCapacity, imageSize);
        bool pointwise = fh == 1 && fw == 1 && p.StrideHeight == 1 && p.StrideWidth == 1;
        // A 1x1 stride-1 convolution with no K padding reads the quantized image directly (im2col would copy it).
        bool direct = pointwise && kp == k;
        // Other shapes build their im2col rows inside the GEMM tasks (QuantConv.Im2ColA, as the int8 conv does),
        // so the copy is split across threads with the GEMM instead of running serially before it.
        bool fused = !direct && !pointwise;
        byte* col = direct || fused ? null : EnsureBuffer(ref d.Col, ref d.ColCapacity, (long)rows * kp);
        d.Gemm.EnsureRows(batches, kp);
        CalculateActivationRange(p.Activation, out float actMin, out float actMax);
        for (int b = 0; b < batches; b++)
        {
            float* src = (float*)input.Data + (long)b * imageSize;
            HybridUtil.QuantizeRow(src, imageSize, image, imageSize, asymmetric: d.PerChannel, c.CpuBackendContext, out float sf, out int zp);
            d.Gemm.ScalingFactors[b] = d.PerChannel ? sf : sf * d.FilterScale;
            d.Gemm.InputOffsets[b] = zp;
            byte padValue = (byte)(zp + 128);
            if (direct) col = image;
            else if (fused) { }
            else for (int oy = 0; oy < outH; oy++)
                for (int ox = 0; ox < outW; ox++)
                {
                    byte* dst = col + ((long)oy * outW + ox) * kp;
                    if (pointwise)
                    {
                        Buffer.MemoryCopy(image + ((long)oy * inW + ox) * inC, dst, inC, inC);
                    }
                    else if (p.DilationWidthFactor == 1)
                    {
                        // Taps kx = 0..fw-1 of a filter row are contiguous in the image: one copy for the in-image
                        // run, padding fills on either side.
                        int iy0 = oy * p.StrideHeight - pad.Height, ix0 = ox * p.StrideWidth - pad.Width;
                        int kxLo = Math.Max(0, -ix0), kxHi = Math.Min(fw, inW - ix0);
                        for (int ky = 0; ky < fh; ky++)
                        {
                            int iy = iy0 + ky * p.DilationHeightFactor;
                            byte* dd = dst + ky * fw * inC;
                            if ((uint)iy >= (uint)inH || kxHi <= kxLo)
                            {
                                new Span<byte>(dd, fw * inC).Fill(padValue);
                                continue;
                            }
                            if (kxLo > 0) new Span<byte>(dd, kxLo * inC).Fill(padValue);
                            Buffer.MemoryCopy(image + ((long)iy * inW + ix0 + kxLo) * inC, dd + kxLo * inC, (kxHi - kxLo) * inC, (kxHi - kxLo) * inC);
                            if (kxHi < fw) new Span<byte>(dd + kxHi * inC, (fw - kxHi) * inC).Fill(padValue);
                        }
                    }
                    else
                    {
                        int iy0 = oy * p.StrideHeight - pad.Height, ix0 = ox * p.StrideWidth - pad.Width;
                        for (int ky = 0; ky < fh; ky++)
                        {
                            int iy = iy0 + ky * p.DilationHeightFactor;
                            for (int kx = 0; kx < fw; kx++)
                            {
                                int ix = ix0 + kx * p.DilationWidthFactor;
                                byte* dd = dst + (ky * fw + kx) * inC;
                                if ((uint)iy < (uint)inH && (uint)ix < (uint)inW)
                                    Buffer.MemoryCopy(image + ((long)iy * inW + ix) * inC, dd, inC, inC);
                                else
                                    new Span<byte>(dd, inC).Fill(padValue);
                            }
                        }
                    }
                    for (int kk = k; kk < kp; kk++) dst[kk] = 0;
                }
            fixed (float* sfp = d.Gemm.ScalingFactors)
            fixed (int* offp = d.Gemm.InputOffsets)
            fixed (int* rs = w.RowSums)
            fixed (float* pcs = d.Gemm.PerChannelScale)
            {
                var epi = new HybridEpilogue
                {
                    Result = (float*)output.Data + (long)b * rows * outC, Ldc = outC,
                    ScalingFactors = sfp + b, InputOffsets = offp + b, RowSums = rs, RowsPerBatch = int.MaxValue,
                    PerChannelScale = d.PerChannel ? pcs : null, Store = true,
                    Bias = bias != null ? (float*)bias.Data : null, ActMin = actMin, ActMax = actMax,
                };
                if (fused)
                {
                    // The quantized image already holds q + 128 (unsigned): copy without flipping, pad with zp + 128.
                    var src2 = new QuantConv.Im2ColA
                    {
                        In = (sbyte*)image, InH = inH, InW = inW, InC = inC, CStart = 0, Fc = inC, Fh = fh, Fw = fw,
                        Sh = p.StrideHeight, Sw = p.StrideWidth, Dh = p.DilationHeightFactor, Dw = p.DilationWidthFactor,
                        PadH = pad.Height, PadW = pad.Width, OutW = outW, Kg = k, Kp = kp, PadValue = padValue, Xor = 0,
                    };
                    GemmInt8.Run(rows, outC, in src2, w, in epi, c.CpuBackendContext);
                }
                else GemmInt8.Run(rows, outC, col, kp, w, in epi, c.CpuBackendContext);
            }
        }
    }

    /// <summary>Tests: run grouped hybrid convolutions on the reference loop (per thread).</summary>
    [ThreadStatic] internal static bool ForceGroupedReference;

    /// <summary>
    /// Grouped convolution with one input and one output channel per group is a depthwise convolution: the same
    /// integer tap sums (exact), and the reference's float order (acc · per_channel_scale) · input_scale + bias.
    /// </summary>
    private static void EvalDepthwiseLike(TfLiteContext c, TfLiteConvParams p, TfLitePaddingValues pad, TfLiteTensor input,
        TfLiteTensor filter, TfLiteTensor? bias, TfLiteTensor output, Data d)
    {
        int ch = filter.Dims[0], fh = filter.Dims[1], fw = filter.Dims[2], taps = fh * fw;
        bool constant = IsConstantTensor(filter);
        if (d.DepthwiseWeights == null || d.DepthwiseSource != (nint)filter.Data || !constant)
        {
            d.DepthwiseWeights ??= new sbyte[taps * ch];
            sbyte* src = (sbyte*)filter.Data;
            for (int o = 0; o < ch; o++)
                for (int t = 0; t < taps; t++) d.DepthwiseWeights[(long)t * ch + o] = src[(long)o * taps + t];
            d.DepthwiseSource = (nint)filter.Data;
            d.Depthwise = new HybridDepthwise.Data();
        }
        var dp = new TfLiteDepthwiseConvParams
        {
            Padding = p.Padding, StrideWidth = p.StrideWidth, StrideHeight = p.StrideHeight, DepthMultiplier = 1,
            Activation = p.Activation, DilationWidthFactor = p.DilationWidthFactor, DilationHeightFactor = p.DilationHeightFactor,
        };
        fixed (sbyte* w = d.DepthwiseWeights)
            HybridDepthwise.EvalCore(dp, pad, 1, input, w, constant, fh, fw, d.Gemm.PerChannelScale!, bias, output, d.Depthwise!,
                c.CpuBackendContext, scaleChannelFirst: true);
    }

    /// <summary>reference_ops::HybridConvPerChannel (used upstream for grouped hybrid convolutions).</summary>
    private static void EvalGroupedReference(TfLiteConvParams p, TfLitePaddingValues pad, TfLiteTensor input, TfLiteTensor filter,
        TfLiteTensor? bias, TfLiteTensor output, Data d)
    {
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], inC = input.Dims[3];
        int outC = filter.Dims[0], fh = filter.Dims[1], fw = filter.Dims[2], fIn = filter.Dims[3];
        int outH = output.Dims[1], outW = output.Dims[2];
        int groups = inC / fIn, perGroup = outC / groups;
        int imageSize = inH * inW * inC;
        byte* image = EnsureBuffer(ref d.Image, ref d.ImageCapacity, imageSize);
        float[] pcs = d.Gemm.PerChannelScale!;
        CalculateActivationRange(p.Activation, out float actMin, out float actMax);
        sbyte* w = (sbyte*)filter.Data;
        float* bp = bias != null ? (float*)bias.Data : null;
        for (int b = 0; b < batches; b++)
        {
            HybridUtil.QuantizeRow((float*)input.Data + (long)b * imageSize, imageSize, image, imageSize, asymmetric: true,
                out float sf, out int zp);
            float* o = (float*)output.Data + (long)b * outH * outW * outC;
            for (int oy = 0; oy < outH; oy++)
                for (int ox = 0; ox < outW; ox++)
                    for (int oc = 0; oc < outC; oc++)
                    {
                        int g = oc / perGroup;
                        int ix0 = ox * p.StrideWidth - pad.Width, iy0 = oy * p.StrideHeight - pad.Height;
                        int acc = 0;
                        for (int ky = 0; ky < fh; ky++)
                            for (int kx = 0; kx < fw; kx++)
                            {
                                int ix = ix0 + p.DilationWidthFactor * kx, iy = iy0 + p.DilationHeightFactor * ky;
                                if ((uint)ix >= (uint)inW || (uint)iy >= (uint)inH) continue;
                                byte* x = image + ((long)iy * inW + ix) * inC + g * fIn;
                                sbyte* f = w + (((long)oc * fh + ky) * fw + kx) * fIn;
                                for (int ic = 0; ic < fIn; ic++) acc += f[ic] * (x[ic] - 128 - zp);
                            }
                        float v = acc * pcs[oc] * sf;
                        if (bp != null) v += bp[oc];
                        o[((long)oy * outW + ox) * outC + oc] = ActivationFunctionWithMinMax(v, actMin, actMax);
                    }
        }
    }
}

/// <summary>
/// Port of depthwise_conv.cc EvalHybridPerChannel (reference_integer_ops::DepthwiseConvHybridPerChannel):
/// <c>acc = Σ w·(q − zp)</c> over in-image taps, <c>out = clamp(acc · (per_channel_scale · scaling_factor) + bias)</c>.
/// </summary>
internal static unsafe class HybridDepthwise
{
    public sealed class Data
    {
        public int[] Filter32 = []; // [fh*fw, outC]
        public nint FilterSource;
        public int[] Input32 = [];  // (q − zp) expanded to output channels [H*W, outC]
        public byte[] Quantized = [];
        public int[] Acc = [];
        /// <summary>Filter as int32 with zero high halves (vpmaddwd operand), [fh*fw, outC].</summary>
        public int[] Filter16 = [];
        public nint Filter16Source;
        public int OutCp;
        public float[] PcsP = [], BiasP = [];
        /// <summary>Filter taps paired along x: int32 lane = (ushort)f[kx] | f[kx+1] &lt;&lt; 16, [fh, ceil(fw/2), outCp].</summary>
        public int[] FilterPairs = [];
        /// <summary>(q − 128 − zp) as int16, channels padded to OutCp (+32 slack), [H, W, outCp].</summary>
        public short[] Input16 = [];
        /// <summary>Input pairs along x: int32 lane = (ushort)x[iy, ix] | x[iy, ix + dw] &lt;&lt; 16 (0 past the edge), [H, W, outCp].</summary>
        public int[] InputPairs = [];
    }

    /// <summary>Tests: run the scalar reference path instead of the vectorized one (per thread).</summary>
    [ThreadStatic] internal static bool ForceReference;

    private static Vector512<short> InterleaveIdx { [MethodImpl(MethodImplOptions.AggressiveInlining)] get => Vector512.Create(
        (short)0, 32, 1, 33, 2, 34, 3, 35, 4, 36, 5, 37, 6, 38, 7, 39, 8, 40, 9, 41, 10, 42, 11, 43, 12, 44, 13, 45, 14, 46, 15, 47); }

    /// <summary>
    /// Vectorized depth-multiplier-1 path: 16 channels per register, vpmaddwd on (q − zp) (fits int16) and
    /// the filter; integer sums identical to the reference, float epilogue in the optimized kernel's order.
    /// </summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveOptimization)]
    private static void EvalVec(TfLiteDepthwiseConvParams p, TfLitePaddingValues pad, byte* q, int zp, float sf, float[] pcs, float* bias,
        float* outB, Data d, int inH, int inW, int c, int fh, int fw, int outH, int outW, float actMin, float actMax,
        CpuBackendContext? ctx, bool scaleChannelFirst)
    {
        var off = Vector512.Create(-128 - zp);
        var vsf = Vector512.Create(sf);
        var vmin = Vector512.Create(actMin);
        var vmax = Vector512.Create(actMax);
        int cp = d.OutCp;
        int pairs = (fw + 1) / 2;
        long dxw = (long)p.DilationWidthFactor * cp;
        // (q − 128 − zp) as int16 with padded channels, built once per image.
        long need = (long)inH * inW * cp + 32;
        if (d.Input16.Length < need) d.Input16 = new short[need];
        fixed (int* f16 = d.Filter16)
        fixed (int* fpairs = d.FilterPairs)
        fixed (short* in16 = d.Input16)
        fixed (float* ps = pcs)
        fixed (float* bp = d.BiasP)
        {
            // Pairs (x[ix], x[ix + dw]) built once per image over a row zero-padded left and right, so every output
            // column reads in-bounds pairs (a zero (q − zp) contributes nothing, as the reference skips the tap).
            int dw = p.DilationWidthFactor, sw = p.StrideWidth, padL = pad.Width;
            int wp = Math.Max(inW + padL, (outW - 1) * sw + (fw - 1) * dw + 1 + (pairs * 2 - fw) * dw);
            long pairsNeed = (long)inH * wp * cp + 16;
            if (d.InputPairs.Length < pairsNeed) d.InputPairs = new int[pairsNeed];
            int threads = ctx?.EffectiveNumThreads ?? 1;
            long work = (long)outH * outW * c * fh * fw;
            // Port note: both passes move (q − zp) pairs between cores when split by rows, which costs more than the
            // taps save on small images: split from 2^16 input values, or for windows with enough taps per value
            // (2^19 multiply-adds) and at least three output rows per thread (measured on the dynamic-range
            // MobileNet / EfficientNet / NASNet depthwise layers at 1 and 4 threads, in model order).
            bool parallel = threads > 1 && work >= 1 << 16
                            && ((long)inH * inW * c >= 1 << 16 || (work >= 1 << 19 && outH >= 3 * threads));
            fixed (int* inPairs = d.InputPairs)
            {
                // Port note: both passes and the taps are split by rows across the backend's threads (each core builds
                // and reads the rows next to the ones the previous row-split op wrote); results are per element.
                var build = new PairRowsTask { Q = q, In16 = in16, InPairs = inPairs, C = c, Cp = cp, InW = inW, Wp = wp, PadL = padL, Dw = dw, O16 = (short)(-128 - zp) };
                if (parallel && inH >= threads) ctx!.ExecuteRanges(threads, inH, ref build);
                else build.Run(0, inH);
                var task = new DwTask
                {
                    InPairs = inPairs, FPairs = fpairs, Ps = ps, Bp = bp, Out = outB, C = c, Cp = cp, Fh = fh, Pairs = pairs,
                    OutH = outH, OutW = outW, InH = inH, Wp = wp, Sw = sw, Sh = p.StrideHeight, Dh = p.DilationHeightFactor,
                    PadH = pad.Height, Dxw = dxw, Sf = sf, ActMin = actMin, ActMax = actMax,
                    ScaleFirstEnd = ChannelScaleFirstEnd(c, scaleChannelFirst),
                };
                int blocks = (c + 15) / 16;
                if (!parallel || (blocks == 1 && outH < threads)) task.Run(0, blocks);
                else if (outH >= threads)
                {
                    task.RowSplit = true;
                    ctx!.ExecuteRanges(threads, outH, ref task);
                }
                else ctx!.ExecuteRanges(Math.Min(blocks, threads), blocks, ref task);
            }
        }
    }

    /// <summary>Input rows [start, end) of <see cref="EvalVec"/>'s two passes: (q − 128 − zp) as int16, then the x pairs.</summary>
    private struct PairRowsTask : IRangeTask
    {
        public byte* Q;
        public short* In16;
        public int* InPairs;
        public int C, Cp, InW, Wp, PadL, Dw;
        public short O16;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Run(long start, long end)
        {
            int c = C, cp = Cp, inW = InW, wp = Wp, padL = PadL, dw = Dw;
            short o16 = O16;
            for (long px = start * inW; px < end * inW; px++)
            {
                byte* src = Q + px * c;
                short* dst = In16 + px * cp;
                int ch = 0;
                for (; ch <= c - 16; ch += 16)
                    (Avx2.ConvertToVector256Int16(Vector128.Load(src + ch)) + Vector256.Create(o16)).Store(dst + ch);
                for (; ch < c; ch++) dst[ch] = (short)(src[ch] + o16);
                for (; ch < cp; ch++) dst[ch] = 0;
            }
            for (long iy = start; iy < end; iy++)
                for (int xp = 0; xp < wp; xp++)
                {
                    int ia = xp - padL, ib = ia + dw;
                    bool va = (uint)ia < (uint)inW, vb = (uint)ib < (uint)inW;
                    int* dst = InPairs + (iy * wp + xp) * cp;
                    short* a0 = In16 + (iy * inW + ia) * cp;
                    short* a1 = In16 + (iy * inW + ib) * cp;
                    for (int ch = 0; ch < cp; ch += 16)
                    {
                        var x0 = va ? Vector256.Load(a0 + ch).ToVector512Unsafe() : Vector512<short>.Zero;
                        var x1 = vb ? Vector256.Load(a1 + ch).ToVector512Unsafe() : Vector512<short>.Zero;
                        Avx512BW.PermuteVar32x16x2(x0, InterleaveIdx, x1).AsInt32().Store(dst + ch);
                    }
                }
        }
    }

    /// <summary>The per-channel-block part of <see cref="EvalVec"/> (blocks of 16 channels split across threads).</summary>
    private struct DwTask : IRangeTask
    {
        public int* InPairs, FPairs;
        public float* Ps, Bp, Out;
        public int C, Cp, Fh, Pairs, OutH, OutW, InH, Wp, Sw, Sh, Dh, PadH;
        public long Dxw;
        public float Sf, ActMin, ActMax;
        /// <summary>Channels below this multiply by the channel scale first (see <see cref="ChannelScaleFirstEnd"/>).</summary>
        public int ScaleFirstEnd;
        /// <summary>Run's range is output rows (all channel blocks) instead of channel blocks (all rows).</summary>
        public bool RowSplit;

        public readonly void Run(long start, long end)
        {
            if (RowSplit) Blocks(0, (C + 15) / 16, (int)start, (int)end);
            else Blocks(start, end, 0, OutH);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private readonly void Blocks(long start, long end, int oyStart, int oyEnd)
        {
            int* inPairs = InPairs, fpairs = FPairs;
            float* ps = Ps, bp = Bp, outB = Out;
            int c = C, cp = Cp, fh = Fh, pairs = Pairs, outH = OutH, outW = OutW, inH = InH, wp = Wp, sw = Sw, sh = Sh, dh = Dh, padH = PadH;
            long dxw = Dxw, step = (long)sw * cp;
            int scaleFirstEnd = ScaleFirstEnd;
            var vsf = Vector512.Create(Sf);
            var vmin = Vector512.Create(ActMin);
            var vmax = Vector512.Create(ActMax);
            // Channel group outermost: one group's input rows (fh x wp x 64 bytes) stay in L1 across output rows.
            for (int c0 = (int)start * 16; c0 < c && c0 < end * 16; c0 += 16)
            {
                int cl = Math.Min(16, c - c0);
                // (acc · x) · y with x = pcs, y = sf on the channels that scale by the channel first, else swapped.
                var first = Vector512.LessThan(Vector512<int>.Indices + Vector512.Create(c0), Vector512.Create(scaleFirstEnd)).AsSingle();
                var vps = Vector512.Load(ps + c0);
                var mx = Vector512.ConditionalSelect(first, vps, vsf);
                var my = Vector512.ConditionalSelect(first, vsf, vps);
                var vb = Vector512.Load(bp + c0);
                for (int oy = oyStart; oy < oyEnd; oy++)
                {
                    int iy0 = oy * sh - padH;
                    int ox = 0;
                    for (; ox + 4 <= outW; ox += 4)
                    {
                        Vector512<int> a0 = default, a1 = default, a2 = default, a3 = default;
                        for (int ky = 0; ky < fh; ky++)
                        {
                            int iy = iy0 + ky * dh;
                            if ((uint)iy >= (uint)inH) continue;
                            int* row = inPairs + ((long)iy * wp + ox * sw) * cp + c0;
                            int* fp = fpairs + (long)ky * pairs * cp + c0;
                            for (int pi = 0; pi < pairs; pi++)
                            {
                                var f = Vector512.Load(fp + (long)pi * cp).AsInt16();
                                int* r = row + 2L * pi * dxw;
                                a0 += Avx512BW.MultiplyAddAdjacent(Vector512.Load(r).AsInt16(), f);
                                a1 += Avx512BW.MultiplyAddAdjacent(Vector512.Load(r + step).AsInt16(), f);
                                a2 += Avx512BW.MultiplyAddAdjacent(Vector512.Load(r + 2 * step).AsInt16(), f);
                                a3 += Avx512BW.MultiplyAddAdjacent(Vector512.Load(r + 3 * step).AsInt16(), f);
                            }
                        }
                        float* o = outB + ((long)oy * outW + ox) * c + c0;
                        StoreHybrid(o, a0, mx, my, vb, vmin, vmax, cl);
                        StoreHybrid(o + c, a1, mx, my, vb, vmin, vmax, cl);
                        StoreHybrid(o + 2 * c, a2, mx, my, vb, vmin, vmax, cl);
                        StoreHybrid(o + 3 * c, a3, mx, my, vb, vmin, vmax, cl);
                    }
                    for (; ox < outW; ox++)
                    {
                        var acc = Vector512<int>.Zero;
                        for (int ky = 0; ky < fh; ky++)
                        {
                            int iy = iy0 + ky * dh;
                            if ((uint)iy >= (uint)inH) continue;
                            int* row = inPairs + ((long)iy * wp + ox * sw) * cp + c0;
                            int* fp = fpairs + (long)ky * pairs * cp + c0;
                            for (int pi = 0; pi < pairs; pi++)
                                acc += Avx512BW.MultiplyAddAdjacent(Vector512.Load(row + 2L * pi * dxw).AsInt16(), Vector512.Load(fp + (long)pi * cp).AsInt16());
                        }
                        StoreHybrid(outB + ((long)oy * outW + ox) * c + c0, acc, mx, my, vb, vmin, vmax, cl);
                    }
                }
            }
        }
    }

    /// <summary>
    /// The channels [0, end) whose epilogue is (acc · pcs) · sf; the others use (acc · sf) · pcs. Grouped conv (reference
    /// HybridConvPerChannel): all of them. Depthwise (optimized_integer_ops::DepthwiseConvHybridGeneral, built with
    /// USE_NEON on x86 too): its NEON store loop covers outC / 4 · 4 channels as (acc · pcs) · sf, and the scalar
    /// loop for the rest computes acc · input_scale · per_channel_scale.
    /// </summary>
    internal static int ChannelScaleFirstEnd(int outC, bool scaleChannelFirst) => scaleChannelFirst ? outC : outC / 4 * 4;

    /// <summary>Scaled accumulator ((acc · x) · y) + bias, clamped.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreHybrid(float* o, Vector512<int> acc, Vector512<float> x, Vector512<float> y, Vector512<float> bias,
        Vector512<float> vmin, Vector512<float> vmax, int cl)
    {
        var a = Vector512.ConvertToSingle(acc);
        var v = a * x * y + bias;
        v = Vector512.Min(Vector512.Max(v, vmin), vmax);
        if (cl == 16) v.Store(o);
        else Avx512F.MaskStore(o, DepthwiseConvKernel.PartialMask(cl), v);
    }

    /// <summary>
    /// Any depth multiplier over the (q − zp) input expanded to output channels: integer tap sums (exact), then
    /// optimized_integer_ops::DepthwiseConvHybridPerChannel's float epilogue (order per <see cref="ChannelScaleFirstEnd"/>) + bias.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void GenericRows(TfLiteDepthwiseConvParams p, TfLitePaddingValues pad, int* in32, int* f32, float* pcs,
        float* biasP, float sf, float* outB, int inH, int inW, int outC, int fh, int fw, int outH, int outW, float actMin, float actMax,
        int scaleFirstEnd)
    {
        for (int oy = 0; oy < outH; oy++)
            for (int ox = 0; ox < outW; ox++)
            {
                int iy0 = oy * p.StrideHeight - pad.Height, ix0 = ox * p.StrideWidth - pad.Width;
                float* o = outB + ((long)oy * outW + ox) * outC;
                int ch = 0;
                if (Vector256.IsHardwareAccelerated)
                {
                    var vsf = Vector256.Create(sf);
                    var vmin = Vector256.Create(actMin);
                    var vmax = Vector256.Create(actMax);
                    for (; ch + 8 <= outC; ch += 8)
                    {
                        var acc = Vector256<int>.Zero;
                        for (int ky = 0; ky < fh; ky++)
                        {
                            int iy = iy0 + ky * p.DilationHeightFactor;
                            if ((uint)iy >= (uint)inH) continue;
                            for (int kx = 0; kx < fw; kx++)
                            {
                                int ix = ix0 + kx * p.DilationWidthFactor;
                                if ((uint)ix >= (uint)inW) continue;
                                acc += Vector256.Load(f32 + (ky * fw + kx) * outC + ch) * Vector256.Load(in32 + ((long)iy * inW + ix) * outC + ch);
                            }
                        }
                        var first = Vector256.LessThan(Vector256<int>.Indices + Vector256.Create(ch), Vector256.Create(scaleFirstEnd)).AsSingle();
                        var vps = Vector256.Load(pcs + ch);
                        var v = Vector256.ConvertToSingle(acc) * Vector256.ConditionalSelect(first, vps, vsf) * Vector256.ConditionalSelect(first, vsf, vps);
                        if (biasP != null) v += Vector256.Load(biasP + ch);
                        Vector256.Min(Vector256.Max(v, vmin), vmax).Store(o + ch);
                    }
                }
                for (; ch < outC; ch++)
                {
                    int acc = 0;
                    for (int ky = 0; ky < fh; ky++)
                    {
                        int iy = iy0 + ky * p.DilationHeightFactor;
                        if ((uint)iy >= (uint)inH) continue;
                        for (int kx = 0; kx < fw; kx++)
                        {
                            int ix = ix0 + kx * p.DilationWidthFactor;
                            if ((uint)ix >= (uint)inW) continue;
                            acc += f32[(ky * fw + kx) * outC + ch] * in32[((long)iy * inW + ix) * outC + ch];
                        }
                    }
                    float v = ch < scaleFirstEnd ? acc * pcs[ch] * sf : acc * sf * pcs[ch];
                    if (biasP != null) v += biasP[ch];
                    o[ch] = ActivationFunctionWithMinMax(v, actMin, actMax);
                }
            }
    }

    public static void Prepare(TfLiteTensor filter)
    {
        EnsureMsg(filter.Type == TfLiteType.Int8, $"Hybrid DEPTHWISE_CONV_2D with {filter.Type.GetName()} weights is not supported yet by the C# port.");
        var a = filter.Quantization.Affine;
        EnsureMsg(a != null && a.Scale.Length == filter.Dims[3], "Hybrid DEPTHWISE_CONV_2D requires per-channel filter scales.");
        EnsureEq(a!.QuantizedDimension, 3);
    }

    public static void Eval(TfLiteDepthwiseConvParams p, TfLitePaddingValues pad, int depthMultiplier, TfLiteTensor input,
        TfLiteTensor filter, TfLiteTensor? bias, TfLiteTensor output, Data d, CpuBackendContext? ctx = null) =>
        EvalCore(p, pad, depthMultiplier, input, (sbyte*)filter.Data, IsConstantTensor(filter), filter.Dims[1], filter.Dims[2],
            filter.Quantization.Affine!.Scale, bias, output, d, ctx, scaleChannelFirst: false);

    /// <summary>
    /// The kernel on weights <paramref name="w"/> in depthwise layout [fh, fw, outC]; <paramref name="scaleChannelFirst"/>
    /// selects the float order of the grouped-convolution reference (HybridConvPerChannel) for CONV_2D callers.
    /// </summary>
    internal static void EvalCore(TfLiteDepthwiseConvParams p, TfLitePaddingValues pad, int depthMultiplier, TfLiteTensor input,
        sbyte* w, bool constWeights, int fh, int fw, float[] pcs, TfLiteTensor? bias, TfLiteTensor output, Data d,
        CpuBackendContext? ctx, bool scaleChannelFirst)
    {
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], inC = input.Dims[3];
        int outH = output.Dims[1], outW = output.Dims[2], outC = output.Dims[3];
        if (d.FilterSource != (nint)w || !constWeights)
        {
            int taps = fh * fw;
            if (d.Filter32.Length != taps * outC) d.Filter32 = new int[taps * outC];
            for (int i = 0; i < taps * outC; i++) d.Filter32[i] = w[i];
            int outCp = (outC + 15) & ~15;
            d.OutCp = outCp;
            d.Filter16 = new int[taps * outCp];
            for (int t = 0; t < taps; t++)
                for (int ch = 0; ch < outC; ch++)
                    d.Filter16[t * outCp + ch] = (ushort)(short)w[(long)t * outC + ch];
            int pairs = (fw + 1) / 2;
            d.FilterPairs = new int[fh * pairs * outCp];
            for (int y = 0; y < fh; y++)
                for (int pi = 0; pi < pairs; pi++)
                    for (int ch = 0; ch < outC; ch++)
                    {
                        int f0 = w[((long)y * fw + 2 * pi) * outC + ch];
                        int f1 = 2 * pi + 1 < fw ? w[((long)y * fw + 2 * pi + 1) * outC + ch] : 0;
                        d.FilterPairs[((long)y * pairs + pi) * outCp + ch] = (ushort)(short)f0 | ((ushort)(short)f1 << 16);
                    }
            d.PcsP = new float[outCp];
            pcs.CopyTo(d.PcsP, 0);
            d.BiasP = new float[outCp];
            d.FilterSource = (nint)w;
        }
        int imageSize = inH * inW * inC;
        if (d.Input32.Length < inH * inW * outC) d.Input32 = new int[inH * inW * outC];
        if (d.Quantized.Length < imageSize) d.Quantized = new byte[imageSize];
        if (d.Acc.Length < outC) d.Acc = new int[outC];
        var q = d.Quantized;
        CalculateActivationRange(p.Activation, out float actMin, out float actMax);
        float* biasP = bias != null ? (float*)bias.Data : null;
        var acc = d.Acc;
        fixed (byte* qp = q)
        fixed (int* in32 = d.Input32)
        fixed (int* f32 = d.Filter32)
        fixed (int* accp = acc)
        {
            for (int b = 0; b < batches; b++)
            {
                float* src = (float*)input.Data + (long)b * imageSize;
                HybridUtil.QuantizeRow(src, imageSize, qp, imageSize, asymmetric: true, ctx, out float sf, out int zp);
                if (depthMultiplier == 1 && System.Runtime.Intrinsics.X86.Avx512BW.IsSupported && !ForceReference)
                {
                    Array.Clear(d.BiasP);
                    if (biasP != null) new ReadOnlySpan<float>(biasP, outC).CopyTo(d.BiasP);
                    EvalVec(p, pad, qp, zp, sf, d.PcsP, null, (float*)output.Data + (long)b * outH * outW * outC, d, inH, inW, outC, fh, fw,
                        outH, outW, actMin, actMax, ctx, scaleChannelFirst);
                    continue;
                }
                for (int px = 0; px < inH * inW; px++)
                {
                    byte* qrow = qp + (long)px * inC;
                    int* drow = in32 + (long)px * outC;
                    for (int ic = 0; ic < inC; ic++)
                    {
                        int x = qrow[ic] - 128 - zp;
                        if (depthMultiplier >= 8) new Span<int>(drow + ic * depthMultiplier, depthMultiplier).Fill(x);
                        else for (int m = 0; m < depthMultiplier; m++) drow[ic * depthMultiplier + m] = x;
                    }
                }
                float* outB = (float*)output.Data + (long)b * outH * outW * outC;
                fixed (float* pcsp = pcs)
                    GenericRows(p, pad, in32, f32, pcsp, biasP, sf, outB, inH, inW, outC, fh, fw, outH, outW, actMin, actMax,
                        ChannelScaleFirstEnd(outC, scaleChannelFirst));
            }
        }
    }
}
