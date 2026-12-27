// Port of XNNPACK's f32 bilinear resize as the TFLite XNNPACK delegate runs it (upstream's default CPU path):
//   XNNPACK src/indirection.c (xnn_indirection_init_resize_bilinear2d_hwc_f32: the source pixels and weights),
//   src/f32-ibilinear/sse.c.in (xnn_f32_ibilinear_ukernel__sse_u8, the kernel of every x86 tier),
//   src/operators/resize-bilinear-nhwc.c, tflite/delegates/xnnpack/xnnpack_delegate.cc (VisitResizeBilinearNode:
//   align_corners -> XNN_FLAG_ALIGN_CORNERS, else no half_pixel_centers -> XNN_FLAG_TENSORFLOW_LEGACY_MODE).
// Port note: XNNPACK walks an indirection buffer of four pixel pointers and two weights per output pixel; the port
// computes the same pointers and weights per output row and column (they are separable). Each channel is
// top = tl + (tr - tl) · αx, bottom = bl + (br - bl) · αx, out = top + (bottom - top) · αy with separate multiplies
// and adds (no FMA, like the sse kernel), under FTZ + DAZ; every lane is independent, so any vector width gives the
// same bits.
// The int8 / uint8 resize (xnn_indirection_init_resize_bilinear2d_hwc_q11, src/s8-ibilinear/{scalar,sse,neon}.c.in and
// the u8 instances: sse41_u16 / sse2_u8 on x86, neon_u16 on Arm64) takes the same pixels with Q11 weights
// lrintf(α · 2048) and computes t = (tl << 11) + (tr − tl) · αh, b = (bl << 11) + (br − bl) · αh,
// out = asr((t << 11) + (b − t) · αv + 2^21, 22) exactly in 32-bit integers (the sse2 kernel's 16-bit multiply
// halves and the neon kernel's high-half + rounding narrow give the same integers), so every tier and Arm64 agree.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

internal static unsafe class XnnResizeBilinear
{
    /// <summary>input [batches, inH, inW, c] -> output [batches, outH, outW, c].</summary>
    public static void Run(float* input, float* output, int batches, int inH, int inW, int c, int outH, int outW,
        bool alignCorners, bool halfPixelCenters, CpuBackendContext? ctx)
    {
        if (batches == 0 || outH == 0 || outW == 0 || c == 0) return;
        bool legacy = !alignCorners && !halfPixelCenters;
        using var ftz = XnnFpu.Enter(); // XNNPACK's operators run with FTZ + DAZ
        var t = new RowsTask
        {
            In = input, Out = output, InH = inH, InW = inW, C = c, OutH = outH, OutW = outW,
            AlignOrLegacy = alignCorners || legacy,
        };
        // Scales and offsets exactly as xnn_indirection_init_resize_bilinear2d_hwc_f32 computes them.
        int wAdj = alignCorners && outW != 1 ? 1 : 0, hAdj = alignCorners && outH != 1 ? 1 : 0;
        t.WScale = (float)(inW - wAdj) / (float)(outW - wAdj);
        t.HScale = (float)(inH - hAdj) / (float)(outH - hAdj);
        t.HOffset = 0.5f * t.HScale - 0.5f;
        t.WOffset = 0.5f * t.WScale - 0.5f;
        long rows = (long)batches * outH;
        int threads = ctx?.EffectiveNumThreads ?? 1;
        threads = (int)Math.Min(threads, rows);
        if (threads > 1 && rows * outW * c >= 1 << 15) ctx!.ExecuteRanges(threads, rows, ref t);
        else t.Run(0, rows);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Min(float a, float b) => b < a ? b : a; // math_min_f32

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Max(float a, float b) => b < a ? a : b; // math_max_f32

    /// <summary>Source index pair and weight of output coordinate <paramref name="o"/> (one axis).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Axis(int o, float scale, float offset, int inSize, bool alignOrLegacy, out int lo, out int hi, out float alpha)
    {
        int max = inSize - 1;
        float v = alignOrLegacy ? Min((float)o * scale, (float)max) : Min(Max((float)o * scale + offset, 0.0f), (float)max);
        lo = (int)v;
        hi = Math.Min(lo + 1, max);
        alpha = v - (float)lo;
    }

    private struct RowsTask : IRangeTask
    {
        public float* In, Out;
        public int InH, InW, C, OutH, OutW;
        public float HScale, WScale, HOffset, WOffset;
        public bool AlignOrLegacy;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Run(long start, long end)
        {
            int c = C, inW = InW, outW = OutW;
            for (long r = start; r < end; r++)
            {
                int b = (int)(r / OutH), oy = (int)(r % OutH);
                Axis(oy, HScale, HOffset, InH, AlignOrLegacy, out int yt, out int yb, out float ay);
                float* img = In + (long)b * InH * inW * c;
                float* top = img + (long)yt * inW * c, bot = img + (long)yb * inW * c;
                float* o = Out + r * outW * c;
                for (int ox = 0; ox < outW; ox++, o += c)
                {
                    Axis(ox, WScale, WOffset, inW, AlignOrLegacy, out int xl, out int xr, out float ax);
                    Pixel(top + (long)xl * c, top + (long)xr * c, bot + (long)xl * c, bot + (long)xr * c, o, c, ax, ay);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Pixel(float* tl, float* tr, float* bl, float* br, float* o, int c, float ax, float ay)
    {
        int i = 0;
        if (Vector256.IsHardwareAccelerated && c >= 8)
        {
            var vah = Vector256.Create(ax);
            var vav = Vector256.Create(ay);
            for (; i + 8 <= c; i += 8)
            {
                var vtl = Vector256.Load(tl + i);
                var vbl = Vector256.Load(bl + i);
                var vt = vtl + (Vector256.Load(tr + i) - vtl) * vah;
                var vb = vbl + (Vector256.Load(br + i) - vbl) * vah;
                Vector256.Store(vt + (vb - vt) * vav, o + i);
            }
        }
        if (Vector128.IsHardwareAccelerated)
        {
            var vah = Vector128.Create(ax);
            var vav = Vector128.Create(ay);
            for (; i + 4 <= c; i += 4)
            {
                var vtl = Vector128.Load(tl + i);
                var vbl = Vector128.Load(bl + i);
                var vt = vtl + (Vector128.Load(tr + i) - vtl) * vah;
                var vb = vbl + (Vector128.Load(br + i) - vbl) * vah;
                Vector128.Store(vt + (vb - vt) * vav, o + i);
            }
        }
        for (; i < c; i++)
        {
            float t = tl[i] + (tr[i] - tl[i]) * ax;
            float bt = bl[i] + (br[i] - bl[i]) * ax;
            o[i] = t + (bt - t) * ay;
        }
    }

    /// <summary>int8 (<typeparamref name="T"/> = sbyte) / uint8 (byte) resize: input [batches, inH, inW, c] -> output
    /// [batches, outH, outW, c].</summary>
    public static void RunQ8<T>(T* input, T* output, int batches, int inH, int inW, int c, int outH, int outW,
        bool alignCorners, bool halfPixelCenters, CpuBackendContext? ctx) where T : unmanaged
    {
        if (batches == 0 || outH == 0 || outW == 0 || c == 0) return;
        var t = new Q8RowsTask<T> { In = input, Out = output, InH = inH, InW = inW, C = c, OutH = outH, OutW = outW };
        Scales(inH, inW, outH, outW, alignCorners, halfPixelCenters, out t.HScale, out t.WScale, out t.HOffset, out t.WOffset,
            out t.AlignOrLegacy);
        long rows = (long)batches * outH;
        int threads = ctx?.EffectiveNumThreads ?? 1;
        threads = (int)Math.Min(threads, rows);
        if (threads > 1 && rows * outW * c >= 1 << 16) ctx!.ExecuteRanges(threads, rows, ref t);
        else t.Run(0, rows);
    }

    /// <summary>Scalar reference of <see cref="RunQ8{T}"/> (the scalar_u1 kernel over the indirection buffer).</summary>
    internal static void ReferenceQ8<T>(T* input, T* output, int batches, int inH, int inW, int c, int outH, int outW,
        bool alignCorners, bool halfPixelCenters) where T : unmanaged
    {
        Scales(inH, inW, outH, outW, alignCorners, halfPixelCenters, out float hs, out float ws, out float ho, out float wo,
            out bool al);
        for (int b = 0; b < batches; b++)
            for (int oy = 0; oy < outH; oy++)
            {
                Axis(oy, hs, ho, inH, al, out int yt, out int yb, out float ay);
                int av = Q11(ay);
                for (int ox = 0; ox < outW; ox++)
                {
                    Axis(ox, ws, wo, inW, al, out int xl, out int xr, out float ax);
                    int ah = Q11(ax);
                    T* img = input + (long)b * inH * inW * c;
                    T* i0 = img + ((long)yt * inW + xl) * c, i1 = img + ((long)yt * inW + xr) * c;
                    T* i2 = img + ((long)yb * inW + xl) * c, i3 = img + ((long)yb * inW + xr) * c;
                    T* o = output + (((long)b * outH + oy) * outW + ox) * c;
                    for (int i = 0; i < c; i++)
                    {
                        int tl = Ld(i0 + i), tr = Ld(i1 + i), bl = Ld(i2 + i), br = Ld(i3 + i);
                        int vt = (int)((uint)tl << 11) + (tr - tl) * ah;
                        int vb = (int)((uint)bl << 11) + (br - bl) * ah;
                        int acc = (int)((uint)vt << 11) + (vb - vt) * av;
                        St(o + i, (acc + 0x00200000) >> 22);
                    }
                }
            }
    }

    private static void Scales(int inH, int inW, int outH, int outW, bool alignCorners, bool halfPixelCenters,
        out float hScale, out float wScale, out float hOffset, out float wOffset, out bool alignOrLegacy)
    {
        // Scales and offsets exactly as xnn_indirection_init_resize_bilinear2d_hwc_q11 computes them.
        int wAdj = alignCorners && outW != 1 ? 1 : 0, hAdj = alignCorners && outH != 1 ? 1 : 0;
        wScale = (float)(inW - wAdj) / (float)(outW - wAdj);
        hScale = (float)(inH - hAdj) / (float)(outH - hAdj);
        hOffset = 0.5f * hScale - 0.5f;
        wOffset = 0.5f * wScale - 0.5f;
        alignOrLegacy = alignCorners || !halfPixelCenters;
    }

    /// <summary>(int16_t) lrintf(α · 0x1.0p+11f): round half to even (the default rounding mode).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Q11(float alpha) => (short)(int)MathF.Round(alpha * 2048.0f, MidpointRounding.ToEven);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Ld<T>(T* p) where T : unmanaged => typeof(T) == typeof(sbyte) ? *(sbyte*)p : *(byte*)p;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void St<T>(T* p, int v) where T : unmanaged
    {
        if (typeof(T) == typeof(sbyte)) *(sbyte*)p = (sbyte)v;
        else *(byte*)p = (byte)v;
    }

    private struct Q8RowsTask<T> : IRangeTask where T : unmanaged
    {
        public T* In, Out;
        public int InH, InW, C, OutH, OutW;
        public float HScale, WScale, HOffset, WOffset;
        public bool AlignOrLegacy;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Run(long start, long end)
        {
            int c = C, inW = InW, outW = OutW;
            for (long r = start; r < end; r++)
            {
                int b = (int)(r / OutH), oy = (int)(r % OutH);
                Axis(oy, HScale, HOffset, InH, AlignOrLegacy, out int yt, out int yb, out float ay);
                int av = Q11(ay);
                T* img = In + (long)b * InH * inW * c;
                T* top = img + (long)yt * inW * c, bot = img + (long)yb * inW * c;
                T* o = Out + r * outW * c;
                for (int ox = 0; ox < outW; ox++, o += c)
                {
                    Axis(ox, WScale, WOffset, inW, AlignOrLegacy, out int xl, out int xr, out float ax);
                    PixelQ8(top + (long)xl * c, top + (long)xr * c, bot + (long)xl * c, bot + (long)xr * c, o, c, Q11(ax), av);
                }
            }
        }
    }

    /// <summary>Eight channels widened to two vectors of int32.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Load8<T>(T* p, out Vector128<int> lo, out Vector128<int> hi) where T : unmanaged
    {
        Vector128<short> w;
        if (typeof(T) == typeof(sbyte)) w = Vector128.WidenLower(Vector128.CreateScalar(*(long*)p).AsSByte());
        else w = Vector128.WidenLower(Vector128.CreateScalar(*(long*)p).AsByte()).AsInt16();
        lo = Vector128.WidenLower(w);
        hi = Vector128.WidenUpper(w);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> Lerp(Vector128<int> tl, Vector128<int> tr, Vector128<int> bl, Vector128<int> br,
        Vector128<int> ah, Vector128<int> av)
    {
        var vt = (tl << 11) + (tr - tl) * ah;
        var vb = (bl << 11) + (br - bl) * ah;
        var acc = (vt << 11) + (vb - vt) * av;
        return Vector128.ShiftRightArithmetic(acc + Vector128.Create(0x00200000), 22);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PixelQ8<T>(T* tl, T* tr, T* bl, T* br, T* o, int c, int ah, int av) where T : unmanaged
    {
        int i = 0;
        if (Vector128.IsHardwareAccelerated && c >= 8)
        {
            var vah = Vector128.Create(ah);
            var vav = Vector128.Create(av);
            for (; i + 8 <= c; i += 8)
            {
                Load8(tl + i, out var tl0, out var tl1);
                Load8(tr + i, out var tr0, out var tr1);
                Load8(bl + i, out var bl0, out var bl1);
                Load8(br + i, out var br0, out var br1);
                var r16 = Vector128.Narrow(Lerp(tl0, tr0, bl0, br0, vah, vav), Lerp(tl1, tr1, bl1, br1, vah, vav));
                // The results lie within the type's range, so the truncating narrows are exact.
                *(long*)(o + i) = Vector128.Narrow(r16, r16).AsInt64().ToScalar();
            }
        }
        for (; i < c; i++)
        {
            int vtl = Ld(tl + i), vtr = Ld(tr + i), vbl = Ld(bl + i), vbr = Ld(br + i);
            int vt = (int)((uint)vtl << 11) + (vtr - vtl) * ah;
            int vb = (int)((uint)vbl << 11) + (vbr - vbl) * ah;
            St(o + i, ((int)((uint)vt << 11) + (vb - vt) * av + 0x00200000) >> 22);
        }
    }
}
