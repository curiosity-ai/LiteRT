// Port of XNNPACK's f32 average pooling as the TFLite XNNPACK delegate runs it (upstream's default CPU path):
//   XNNPACK src/f32-avgpool/avgpool.c.in (xnn_f32_avgpool_minmax_ukernel_9p),
//   src/operators/average-pooling-nhwc.c (TF SAME padding, pixelwise multipliers),
//   src/indirection.c (xnn_indirection_init_dwconv2d_compressed window order, xnn_indirection_init_pavgpool2d_f32),
//   src/subgraph.c (should_decompose_separable_pooling / decompose_separable_pooling_node).
// Port note: XNNPACK walks an indirection buffer of input pointers; the port computes the same addresses on the fly.
// The window is visited column-major (kernel_x outer, kernel_y inner) with the zero buffer standing in for padded
// taps, in passes of 9 taps summed as ((i2+i3)+(i4+i5)) + (((i0+i1)+i8)+(i6+i7)) and added to the running sum, then
// multiplied by scale / (float)valid_taps and clamped, exactly like the microkernel. Results are bit-exact with
// XNNPACK on every SIMD width (each lane is computed independently).
using System.Numerics;
using System.Runtime.CompilerServices;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

public static unsafe class XnnAvgPool
{
    /// <summary>Port of subgraph.c <c>should_decompose_separable_pooling</c> for an f32 AVERAGE_POOL_2D with static
    /// shape (TFLite padding is always TF SAME or VALID). Returns true and the pass order when XNNPACK splits the pool
    /// into a horizontal (1 x kw) and a vertical (kh x 1) pass.</summary>
    public static bool ShouldDecompose(int kh, int kw, int sh, int sw, int inH, int inW, bool samePadding,
        out bool horizontalFirst)
    {
        horizontalFirst = sw != sh ? sw > sh : (sh == 1 || kw <= kh);
        ulong poolingSize = (ulong)kh * (ulong)kw;
        ulong pass1Kernel = (ulong)(horizontalFirst ? kw : kh);
        ulong pass2Kernel = (ulong)(horizontalFirst ? kh : kw);
        ulong pass2Stride = (ulong)(horizontalFirst ? sh : sw);
        if (kh < 3 || kw < 3 || poolingSize < 25 || pass2Stride == 0 || pass2Stride >= pass2Kernel
            || poolingSize / 2 < pass2Stride * pass1Kernel + pass2Kernel)
            return false;
        // TFLite never passes explicit padding, so the one-axis-only padding exclusion cannot trigger.
        ulong pass2In = (ulong)(horizontalFirst ? inH : inW);
        ulong pass2Out;
        if (samePadding) pass2Out = (pass2In - 1) / pass2Stride + 1;
        else
        {
            ulong excess = pass2In > pass2Kernel ? pass2In - pass2Kernel : 0;
            pass2Out = excess / pass2Stride + 1;
        }
        ulong directTaps = pass2Out * poolingSize;
        ulong pass1Taps = pass2In * pass1Kernel;
        ulong pass2Taps = pass2Out * pass2Kernel;
        return directTaps / 2 >= pass1Taps + pass2Taps;
    }

    private struct PoolTask : IRangeTask
    {
        public float* In, Out;
        public int InH, InW, C, OutH, OutW, Kh, Kw, Sh, Sw, PadTop, PadLeft;
        public float Min, Max;
        public void Run(long start, long end) => Rows(this, (int)start, (int)end);
    }

    /// <summary>One XNNPACK average-pooling operator: NHWC, TF-style top/left padding, pixelwise valid-tap divisor,
    /// output clamped to [min, max].</summary>
    public static void Pool(float* input, float* output, int batches, int inH, int inW, int channels, int kh, int kw,
        int sh, int sw, int padTop, int padLeft, int outH, int outW, float min, float max, CpuBackendContext? ctx)
    {
        var t = new PoolTask
        {
            In = input, Out = output, InH = inH, InW = inW, C = channels, OutH = outH, OutW = outW, Kh = kh, Kw = kw,
            Sh = sh, Sw = sw, PadTop = padTop, PadLeft = padLeft, Min = min, Max = max,
        };
        int rows = batches * outH;
        int threads = ctx?.EffectiveNumThreads ?? 1;
        long work = (long)rows * outW * channels * kh * kw;
        if (threads <= 1 || work < 1 << 16 || rows < 2) { t.Run(0, rows); return; }
        ctx!.ExecuteRanges(Math.Min(threads, rows), rows, ref t);
    }

    /// <summary>Taps up to which per-pixel offsets live on the stack; larger windows compute them per pass.</summary>
    private const int MaxStackTaps = 1024;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Rows(in PoolTask t, int start, int end)
    {
        float* input = t.In, output = t.Out;
        int inH = t.InH, inW = t.InW, c = t.C, outH = t.OutH, outW = t.OutW, kh = t.Kh, kw = t.Kw;
        int sh = t.Sh, sw = t.Sw, padTop = t.PadTop, padLeft = t.PadLeft;
        float vminS = t.Min, vmaxS = t.Max;
        int taps = kh * kw;
        int passes = (taps + 8) / 9;
        int vl = Vector<float>.Count;
        var vmin = new Vector<float>(vminS);
        var vmax = new Vector<float>(vmaxS);
        // Input offsets (in floats) of every tap of the current window, column-major as XNNPACK's indirection
        // buffer, padded to whole passes; -1 stands for the zero buffer.
        bool onStack = passes * 9 <= MaxStackTaps;
        long* off = stackalloc long[onStack ? passes * 9 : 9];
        for (int r = start; r < end; r++)
        {
            int b = r / outH, oy = r % outH;
            int y0 = oy * sh - padTop;
            int yStart = Math.Max(y0, 0), yEnd = Math.Min(y0 + kh, inH);
            float* inBatch = input + (long)b * inH * inW * c;
            for (int ox = 0; ox < outW; ox++)
            {
                int x0 = ox * sw - padLeft;
                int xStart = Math.Max(x0, 0), xEnd = Math.Min(x0 + kw, inW);
                // xnn_indirection_init_pavgpool2d_f32: scale / (float)(int32)(y_range * x_range), scale = 1.
                float mul = 1f / (float)((yEnd - yStart) * (xEnd - xStart));
                var vmul = new Vector<float>(mul);
                float* dst = output + (((long)b * outH + oy) * outW + ox) * c;
                if (onStack) FillOffsets(off, 0, passes * 9, taps, kh, x0, y0, inH, inW, c);
                int ch = 0;
                for (; ch <= c - vl; ch += vl)
                {
                    var acc = Vector<float>.Zero;
                    for (int pass = 0; pass < passes; pass++)
                    {
                        long* o = off;
                        if (onStack) o += pass * 9;
                        else FillOffsets(off, pass * 9, 9, taps, kh, x0, y0, inH, inW, c);
                        float* src = inBatch + ch;
                        var v0 = L(src, o[0]); var v1 = L(src, o[1]); var v2 = L(src, o[2]);
                        var v3 = L(src, o[3]); var v4 = L(src, o[4]); var v5 = L(src, o[5]);
                        var v6 = L(src, o[6]); var v7 = L(src, o[7]); var v8 = L(src, o[8]);
                        var s018 = (v0 + v1) + v8;
                        var s23 = v2 + v3;
                        var s45 = v4 + v5;
                        var s67 = v6 + v7;
                        var s2345 = s23 + s45;
                        var s01678 = s018 + s67;
                        acc = acc + (s2345 + s01678);
                    }
                    acc *= vmul;
                    // maxps(acc, min), minps(·, max): a NaN sum gives min (maxps returns its second operand).
                    acc = Vector.ConditionalSelect(Vector.GreaterThan(acc, vmin), acc, vmin);
                    acc = Vector.ConditionalSelect(Vector.LessThan(acc, vmax), acc, vmax);
                    Unsafe.WriteUnaligned(dst + ch, acc);
                }
                for (; ch < c; ch++)
                {
                    float acc = 0f;
                    for (int pass = 0; pass < passes; pass++)
                    {
                        long* o = off;
                        if (onStack) o += pass * 9;
                        else FillOffsets(off, pass * 9, 9, taps, kh, x0, y0, inH, inW, c);
                        float* src = inBatch + ch;
                        float i0 = V(src, o[0]), i1 = V(src, o[1]), i2 = V(src, o[2]);
                        float i3 = V(src, o[3]), i4 = V(src, o[4]), i5 = V(src, o[5]);
                        float i6 = V(src, o[6]), i7 = V(src, o[7]), i8 = V(src, o[8]);
                        float s018 = (i0 + i1) + i8;
                        float s23 = i2 + i3;
                        float s45 = i4 + i5;
                        float s67 = i6 + i7;
                        float s2345 = s23 + s45;
                        float s01678 = s018 + s67;
                        acc = acc + (s2345 + s01678);
                    }
                    acc *= mul;
                    // xnn_max_f32 / xnn_min_f32 order: max with min first, then min with max.
                    acc = acc > vminS ? acc : vminS;
                    acc = acc < vmaxS ? acc : vmaxS;
                    dst[ch] = acc;
                }
            }
        }
    }

    /// <summary>Offsets of taps [first, first + count) of the window at (x0, y0): tap k is kernel_x = k / kh,
    /// kernel_y = k % kh (xnn_indirection_init_dwconv2d_compressed); padded or missing taps are -1.</summary>
    private static void FillOffsets(long* dst, int first, int count, int taps, int kh, int x0, int y0, int inH,
        int inW, int c)
    {
        for (int j = 0; j < count; j++)
        {
            int k = first + j;
            long v = -1;
            if (k < taps)
            {
                int iy = y0 + k % kh, ix = x0 + k / kh;
                if ((uint)iy < (uint)inH && (uint)ix < (uint)inW) v = ((long)iy * inW + ix) * c;
            }
            dst[j] = v;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float V(float* p, long off) => off < 0 ? 0f : p[off];

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<float> L(float* p, long off) =>
        off < 0 ? Vector<float>.Zero : Unsafe.ReadUnaligned<Vector<float>>(p + off);
}
