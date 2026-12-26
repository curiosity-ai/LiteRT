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
}
