// Port of the col2im stage of tflite/kernels/internal/optimized/optimized_ops.h TransposeConvV2 (Col2im, then the
// bias / activation or requantization epilogue of transpose_conv.cc), threaded over output rows.
// Port note: upstream scatters every input pixel's taps into the output in input order on one thread. The port
// gathers instead: each output row adds, for the input rows that reach it in ascending order and the input columns
// in ascending order, the taps that land in it. Every output element therefore receives its contributions in
// upstream's order (input row, then input column), so float sums are bit-identical, and rows are independent, so
// they run in parallel with the epilogue fused per row.
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe partial class TransposeConvKernel
{
    private enum ScatterEpilogue
    {
        /// <summary>Float: Acc is the float output; v = clamp(acc + bias).</summary>
        Float,
        /// <summary>int8, XNNPACK's fp32 requantization: round_even(clamp(float(acc + bias) · scale[c])) + zp.</summary>
        Int8Fp32,
        /// <summary>int8, optimized_ops::Quantize (NEON MultiplyByQuantizedMultiplier for the first NeonChannels).</summary>
        Int8Fixed,
        /// <summary>Hybrid, XNNPACK's qd8-f32-qc8w: clamp(fma(float(acc) · inv, scale[c], bias[c])) (mul + add on x86 without AVX2).</summary>
        Qd8,
    }

    private struct ScatterArgs : IRangeTask
    {
        public ScatterEpilogue Kind;
        /// <summary>col[in_pixel, (ky, kx, oc)]: float for <see cref="ScatterEpilogue.Float"/>, else int32.</summary>
        public void* Col;
        public int InH, InW, OutH, OutW, OutC, Fh, Fw, Sh, Sw, PadH, PadW;
        /// <summary>One image's accumulators: the float output itself, or int32 scratch.</summary>
        public void* Acc;
        /// <summary>One image's output (int kinds): sbyte* or float*.</summary>
        public void* Out;
        public float* FBias;
        public int* IBias;
        public float Min, Max, Inv;
        public int ActMin, ActMax, OutOff, NeonChannels;
        public float* Scales;
        public int* Mult, Shift;
        /// <summary>Scalar epilogue only (the reference path).</summary>
        public bool ScalarOnly;
        /// <summary><see cref="ScatterEpilogue.Qd8"/>: <see cref="Qd8.ArmMr4"/> of XNNPACK's deconvolution.</summary>
        public bool ArmMr4;

        public void Run(long start, long end) => Rows(in this, (int)start, (int)end);
    }

    /// <summary>Tests: smallest scatter (input pixels · taps · channels) that runs on more than one thread.</summary>
    [ThreadStatic] internal static long ScatterMinWorkOverride;

    /// <summary>Scatters one image's col buffer into its output rows and applies the epilogue, in parallel.</summary>
    private static void RunScatter(CpuBackendContext ctx, ref ScatterArgs a)
    {
        if (ForceReference)
        {
            ReferenceScatter(in a);
            return;
        }
        int threads = ctx.EffectiveNumThreads;
        long work = (long)a.InH * a.InW * a.Fh * a.Fw * a.OutC;
        if (threads <= 1 || work < (ScatterMinWorkOverride > 0 ? ScatterMinWorkOverride : 1 << 15) || a.OutH < 2)
        {
            Rows(in a, 0, a.OutH);
            return;
        }
        ctx.ExecuteRanges(Math.Min(threads * 2, a.OutH), a.OutH, ref a);
    }

    /// <summary>Upstream's Col2im order on one thread (every input pixel's taps in input order), then the scalar epilogue.</summary>
    private static void ReferenceScatter(in ScatterArgs a)
    {
        if (a.Kind == ScatterEpilogue.Float) ReferenceScatter((float*)a.Col, (float*)a.Acc, in a);
        else ReferenceScatter((int*)a.Col, (int*)a.Acc, in a);
        var s = a;
        s.ScalarOnly = true;
        EpilogueRows(in s, 0, a.OutH * a.OutW);
    }

    private static void ReferenceScatter<T>(T* col, T* ob, in ScatterArgs a) where T : unmanaged, INumber<T>
    {
        int outH = a.OutH, outW = a.OutW, outC = a.OutC, fh = a.Fh, fw = a.Fw, n = fh * fw * outC;
        new Span<T>(ob, checked(outH * outW * outC)).Clear();
        for (int iy = 0; iy < a.InH; iy++)
            for (int ix = 0; ix < a.InW; ix++)
            {
                int oy0 = iy * a.Sh - a.PadH, ox0 = ix * a.Sw - a.PadW;
                T* cr = col + ((long)iy * a.InW + ix) * n;
                for (int ky = 0; ky < fh; ky++)
                {
                    int oy = oy0 + ky;
                    if ((uint)oy >= (uint)outH) continue;
                    for (int kx = 0; kx < fw; kx++)
                    {
                        int ox = ox0 + kx;
                        if ((uint)ox >= (uint)outW) continue;
                        T* dst = ob + ((long)oy * outW + ox) * outC;
                        T* src = cr + (ky * fw + kx) * outC;
                        for (int ch = 0; ch < outC; ch++) dst[ch] += src[ch];
                    }
                }
            }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Rows(in ScatterArgs a, int start, int end)
    {
        int rowLen = a.OutW * a.OutC;
        bool isFloat = a.Kind == ScatterEpilogue.Float;
        for (int oy = start; oy < end; oy++)
        {
            if (isFloat) ScatterRow((float*)a.Col, (float*)a.Acc + (long)oy * rowLen, in a, oy);
            else ScatterRow((int*)a.Col, (int*)a.Acc + (long)oy * rowLen, in a, oy);
            EpilogueRows(in a, (long)oy * a.OutW, a.OutW);
        }
    }

    /// <summary>
    /// Output row <paramref name="oy"/> = Σ over input rows iy (ascending, tap row ky = oy + pad − iy·stride) and input
    /// columns ix (ascending) of the col taps (ky, kx) that land in the row.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ScatterRow<T>(T* col, T* dst, in ScatterArgs a, int oy) where T : unmanaged, INumber<T>
    {
        int outC = a.OutC, outW = a.OutW, fw = a.Fw, n = a.Fh * fw * outC;
        new Span<T>(dst, outW * outC).Clear();
        int t = oy + a.PadH;
        if (t < 0) return;
        int lo = t - (a.Fh - 1);
        int iyLo = lo <= 0 ? 0 : (lo + a.Sh - 1) / a.Sh;
        int iyHi = Math.Min(a.InH - 1, t / a.Sh);
        for (int iy = iyLo; iy <= iyHi; iy++)
        {
            int ky = t - iy * a.Sh;
            T* rowCol = col + (long)iy * a.InW * n + ky * fw * outC;
            for (int ix = 0; ix < a.InW; ix++)
            {
                int ox0 = ix * a.Sw - a.PadW;
                T* src = rowCol + (long)ix * n;
                for (int kx = 0; kx < fw; kx++)
                {
                    int ox = ox0 + kx;
                    if ((uint)ox >= (uint)outW) continue;
                    var d = new Span<T>(dst + (long)ox * outC, outC);
                    System.Numerics.Tensors.TensorPrimitives.Add(d, new ReadOnlySpan<T>(src + kx * outC, outC), d);
                }
            }
        }
    }

    /// <summary>The epilogue of <paramref name="pixels"/> output pixels starting at pixel <paramref name="p0"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void EpilogueRows(in ScatterArgs a, long p0, int pixels)
    {
        int outC = a.OutC;
        bool simd = Vector.IsHardwareAccelerated && !a.ScalarOnly;
        switch (a.Kind)
        {
            case ScatterEpilogue.Float:
            {
                float* o = (float*)a.Acc + p0 * outC;
                float* bias = a.FBias;
                var vmin = new Vector<float>(a.Min);
                var vmax = new Vector<float>(a.Max);
                for (int px = 0; px < pixels; px++, o += outC)
                {
                    int ch = 0;
                    if (simd)
                        for (; ch + Vector<float>.Count <= outC; ch += Vector<float>.Count)
                        {
                            var v = Vector.Load(o + ch) + (bias != null ? Vector.Load(bias + ch) : Vector<float>.Zero);
                            // std::max(x, min) then std::min(y, max), operand order included (NaN, signed zeros).
                            v = Vector.ConditionalSelect(Vector.LessThan(v, vmin), vmin, v);
                            v = Vector.ConditionalSelect(Vector.LessThan(vmax, v), vmax, v);
                            v.Store(o + ch);
                        }
                    for (; ch < outC; ch++)
                        o[ch] = ActivationFunctionWithMinMax(o[ch] + (bias != null ? bias[ch] : 0f), a.Min, a.Max);
                }
                break;
            }
            case ScatterEpilogue.Int8Fp32:
            {
                int* acc = (int*)a.Acc + p0 * outC;
                sbyte* o = (sbyte*)a.Out + p0 * outC;
                int* bias = a.IBias;
                float* scale = a.Scales;
                int off = a.OutOff;
                bool v512 = simd && Internal.Optimized.Simd512.IsSupported, v256 = simd && System.Runtime.Intrinsics.X86.Avx2.IsSupported;
                var lo512 = Vector512.Create((float)(a.ActMin - off)); var hi512 = Vector512.Create((float)(a.ActMax - off));
                var lo256 = Vector256.Create((float)(a.ActMin - off)); var hi256 = Vector256.Create((float)(a.ActMax - off));
                var off512 = Vector512.Create(off); var off256 = Vector256.Create(off);
                for (int px = 0; px < pixels; px++, acc += outC, o += outC)
                {
                    int ch = 0;
                    if (v512)
                        for (; ch + 16 <= outC; ch += 16)
                            Internal.Optimized.Requantize.StoreInt8(o + ch, Internal.Optimized.Requantize.StageFp32(Vector512.Load(acc + ch),
                                bias != null ? Vector512.Load(bias + ch) : Vector512<int>.Zero, Vector512.Load(scale + ch), lo512, hi512, off512));
                    if (v256)
                        for (; ch + 8 <= outC; ch += 8)
                            Internal.Optimized.Requantize.StoreInt8x8(o + ch, Internal.Optimized.Requantize.StageFp32(Vector256.Load(acc + ch),
                                bias != null ? Vector256.Load(bias + ch) : Vector256<int>.Zero, Vector256.Load(scale + ch), lo256, hi256, off256));
                    for (; ch < outC; ch++)
                        o[ch] = (sbyte)Internal.Optimized.Requantize.Fp32Scalar(unchecked(acc[ch] + (bias != null ? bias[ch] : 0)),
                            scale[ch], off, a.ActMin, a.ActMax);
                }
                break;
            }
            case ScatterEpilogue.Int8Fixed:
            {
                int* acc = (int*)a.Acc + p0 * outC;
                sbyte* o = (sbyte*)a.Out + p0 * outC;
                int* bias = a.IBias;
                for (int px = 0; px < pixels; px++, acc += outC, o += outC)
                    for (int ch = 0; ch < outC; ch++)
                    {
                        int v = acc[ch];
                        if (bias != null) v += bias[ch];
                        v = (ch < a.NeonChannels
                            ? QuantMean.MultiplyByQuantizedMultiplierNeon(v, a.Mult[ch], a.Shift[ch])
                            : Internal.QuantizationUtil.MultiplyByQuantizedMultiplier(v, a.Mult[ch], a.Shift[ch])) + a.OutOff;
                        v = Math.Max(v, a.ActMin);
                        v = Math.Min(v, a.ActMax);
                        o[ch] = (sbyte)v;
                    }
                break;
            }
            case ScatterEpilogue.Qd8:
                if (a.ScalarOnly)
                {
                    for (long i = 0; i < (long)pixels * outC; i++)
                    {
                        int ch = (int)(i % outC);
                        float v = Qd8.Epilogue((float)((int*)a.Acc)[p0 * outC + i], a.Inv, a.Scales[ch], a.FBias != null ? a.FBias[ch] : 0f, a.ArmMr4);
                        ((float*)a.Out)[p0 * outC + i] = MathF.Min(MathF.Max(v, a.Min), a.Max);
                    }
                    break;
                }
                Qd8Epilogue((int*)a.Acc + p0 * outC, (float*)a.Out + p0 * outC, pixels, outC, a.Inv, a.Scales, a.FBias, a.Min, a.Max, a.ArmMr4);
                break;
        }
    }
}
