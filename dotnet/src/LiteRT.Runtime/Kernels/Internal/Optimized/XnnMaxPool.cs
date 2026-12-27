// Port of XNNPACK's float max pooling as the TFLite XNNPACK delegate runs it (default mode):
// src/f32-maxpool/maxpool.c.in (xnn_f32_maxpool_minmax_ukernel_9p__avx_u8 / __sse2_u4), the window order of
// xnn_indirection_init_maxpool2d (src/indirection.c) and the pass structure of src/operators/max-pooling-nhwc.c.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

/// <summary>
/// XNNPACK's f32 max pool under DAZ. Per output pixel the window's taps are listed column by column
/// (tap e = px * KH + py, the indirection buffer's order) with their coordinates clamped into the input (no padding
/// value), and consumed 9 at a time: the first pass computes max(max(max(i0, i1), i8), max(i2, i3), ...) in the
/// kernel's tree (unused taps repeat i0), clamps maxps(acc, min) then minps(acc, max) and ORs an all-ones NaN mask;
/// each further pass merges maxps(previous output, its tree) and clamps minps(·, max) only. maxps returns its second
/// operand unless the first is greater, and DAZ reads subnormal inputs as signed zeros, so a window whose maximum is
/// zero gives the zero the tree picks; a window holding a NaN gives 0xFFFFFFFF. All x86 tiers run the same tree
/// (avx_u8 from AVX up, sse2_u4 below); the lane width does not change the per-channel result.
/// </summary>
internal static unsafe class XnnMaxPool
{
    /// <summary>MXCSR DAZ is available (<see cref="XnnFpu"/>): maxps / minps then flush subnormal operands themselves
    /// (and return the flushed zero), so the vector paths run them directly; otherwise the inputs are flushed first.</summary>
    private static readonly bool s_hw = XnnFpu.Available && Sse.IsSupported;

    public static void Pool(float* src, float* dst, int batches, int inH, int inW, int depth, int fh, int fw, int sh, int sw,
        int padTop, int padLeft, int outH, int outW, float min, float max, CpuBackendContext ctx)
    {
        var task = new Task
        {
            Src = src, Dst = dst, InH = inH, InW = inW, Depth = depth, Fh = fh, Fw = fw, Sh = sh, Sw = sw,
            PadTop = padTop, PadLeft = padLeft, OutH = outH, OutW = outW, Min = min, Max = max,
        };
        using var ftz = s_hw ? XnnFpu.Enter() : default; // XNNPACK's operators run with FTZ + DAZ
        int rows = batches * outH;
        long work = (long)rows * outW * depth * fh * fw;
        int threads = ctx.EffectiveNumThreads;
        if (threads <= 1 || work < 1 << 16 || rows < 2) { task.Run(0, rows); return; }
        ctx.ExecuteRanges(Math.Min(threads, rows), rows, ref task);
    }

    private struct Task : IRangeTask
    {
        public float* Src, Dst;
        public int InH, InW, Depth, Fh, Fw, Sh, Sw, PadTop, PadLeft, OutH, OutW;
        public float Min, Max;

        public readonly void Run(long start, long end)
        {
            var t = this;
            Rows(ref t, (int)start, (int)end);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Rows(ref Task t, int start, int end)
    {
        int inH = t.InH, inW = t.InW, depth = t.Depth, fh = t.Fh, sh = t.Sh, sw = t.Sw, padTop = t.PadTop, padLeft = t.PadLeft;
        int outH = t.OutH, outW = t.OutW, taps = fh * t.Fw;
        float min = t.Min, max = t.Max;
        float** p = stackalloc float*[9];
        for (int r = start; r < end; r++)
        {
            int b = r / outH, oy = r % outH;
            float* image = t.Src + (long)b * inH * inW * depth;
            for (int ox = 0; ox < outW; ox++)
            {
                float* o = t.Dst + ((long)r * outW + ox) * depth;
                for (int e0 = 0; e0 < taps; e0 += 9)
                {
                    int k = Math.Min(9, taps - e0);
                    int px = e0 / fh, py = e0 - px * fh;
                    for (int j = 0; j < k; j++)
                    {
                        int iy = Math.Clamp(oy * sh + py - padTop, 0, inH - 1);
                        int ix = Math.Clamp(ox * sw + px - padLeft, 0, inW - 1);
                        p[j] = image + ((long)iy * inW + ix) * depth;
                        if (++py == fh) { py = 0; px++; }
                    }
                    for (int j = k; j < 9; j++) p[j] = p[0]; // unused taps repeat the pass's first one
                    Pass(p, o, depth, e0 == 0, min, max);
                }
            }
        }
    }

    /// <summary>One pass over all channels. The last vector overlaps the previous one when the channels are not a
    /// multiple of its width: a pass is idempotent per lane (maxps(maxps(prev, m), m) = maxps(prev, m), the clamp and
    /// the NaN mask alike), so recomputing a lane gives the same bits.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Pass(float** p, float* o, int depth, bool first, float min, float max)
    {
        float* i0 = p[0], i1 = p[1], i2 = p[2], i3 = p[3], i4 = p[4], i5 = p[5], i6 = p[6], i7 = p[7], i8 = p[8];
        if (Vector512.IsHardwareAccelerated && depth >= 16)
        {
            for (int c = 0; c < depth; c += 16)
            {
                int cc = Math.Min(c, depth - 16);
                V512(i0 + cc, i1 + cc, i2 + cc, i3 + cc, i4 + cc, i5 + cc, i6 + cc, i7 + cc, i8 + cc, o + cc, first, min, max);
            }
            return;
        }
        if (Vector256.IsHardwareAccelerated && depth >= 8)
        {
            for (int c = 0; c < depth; c += 8)
            {
                int cc = Math.Min(c, depth - 8);
                V256(i0 + cc, i1 + cc, i2 + cc, i3 + cc, i4 + cc, i5 + cc, i6 + cc, i7 + cc, i8 + cc, o + cc, first, min, max);
            }
            return;
        }
        if (Vector128.IsHardwareAccelerated && depth >= 4)
        {
            for (int c = 0; c < depth; c += 4)
            {
                int cc = Math.Min(c, depth - 4);
                V128(i0 + cc, i1 + cc, i2 + cc, i3 + cc, i4 + cc, i5 + cc, i6 + cc, i7 + cc, i8 + cc, o + cc, first, min, max);
            }
            return;
        }
        for (int c = 0; c < depth; c++)
            Scalar(i0[c], i1[c], i2[c], i3[c], i4[c], i5[c], i6[c], i7[c], i8[c], o + c, first, min, max);
    }

    // maxps / minps: the second operand unless the first compares greater / less (NaN, equal zeros: the second).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float MaxPs(float a, float b) => a > b ? a : b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Scalar(float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7, float v8,
        float* o, bool first, float min, float max)
    {
        v0 = XnnDenormals.Daz(v0); v1 = XnnDenormals.Daz(v1); v2 = XnnDenormals.Daz(v2);
        v3 = XnnDenormals.Daz(v3); v4 = XnnDenormals.Daz(v4); v5 = XnnDenormals.Daz(v5);
        v6 = XnnDenormals.Daz(v6); v7 = XnnDenormals.Daz(v7); v8 = XnnDenormals.Daz(v8);
        float m018 = MaxPs(MaxPs(v0, v1), v8), m23 = MaxPs(v2, v3), m45 = MaxPs(v4, v5), m67 = MaxPs(v6, v7);
        float acc = MaxPs(MaxPs(m23, m45), MaxPs(m018, m67));
        bool nan = float.IsNaN(v0) | float.IsNaN(v1) | float.IsNaN(v2) | float.IsNaN(v3) | float.IsNaN(v4)
            | float.IsNaN(v5) | float.IsNaN(v6) | float.IsNaN(v7) | float.IsNaN(v8);
        if (first) acc = MaxPs(acc, min);
        else
        {
            float prev = *o;
            nan |= float.IsNaN(prev);
            acc = MaxPs(prev, acc);
        }
        acc = acc < max ? acc : max;
        *o = nan ? BitConverter.UInt32BitsToSingle(0xFFFFFFFFu) : acc;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Daz(Vector512<float> v)
    {
        if (s_hw) return v;
        var bits = v.AsUInt32();
        return Vector512.ConditionalSelect(Vector512.LessThan(bits & Vector512.Create(0x7FFFFFFFu), Vector512.Create(XnnDenormals.FltMinBits)),
            bits & Vector512.Create(0x80000000u), bits).AsSingle();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Max(Vector512<float> a, Vector512<float> b) =>
        s_hw ? Avx512F.Max(a, b) : Vector512.ConditionalSelect(Vector512.GreaterThan(a, b), a, b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Ord(Vector512<float> a, Vector512<float> b) =>
        Avx512F.IsSupported ? Avx512F.CompareOrdered(a, b) : Vector512.Equals(a, a) & Vector512.Equals(b, b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void V512(float* i0, float* i1, float* i2, float* i3, float* i4, float* i5, float* i6, float* i7, float* i8,
        float* o, bool first, float min, float max)
    {
        var v0 = Daz(Vector512.Load(i0)); var v1 = Daz(Vector512.Load(i1)); var v2 = Daz(Vector512.Load(i2));
        var v3 = Daz(Vector512.Load(i3)); var v4 = Daz(Vector512.Load(i4)); var v5 = Daz(Vector512.Load(i5));
        var v6 = Daz(Vector512.Load(i6)); var v7 = Daz(Vector512.Load(i7)); var v8 = Daz(Vector512.Load(i8));
        var acc = Max(Max(Max(v2, v3), Max(v4, v5)), Max(Max(Max(v0, v1), v8), Max(v6, v7)));
        var ord = Ord(v0, v1) & Ord(v2, v3) & Ord(v4, v5) & Ord(v6, v7) & Ord(v8, v8);
        if (first) acc = Max(acc, Vector512.Create(min));
        else
        {
            var prev = Vector512.Load(o);
            ord &= Ord(prev, prev);
            acc = Max(prev, acc);
        }
        var vmax = Vector512.Create(max);
        acc = s_hw ? Avx512F.Min(acc, vmax) : Vector512.ConditionalSelect(Vector512.LessThan(acc, vmax), acc, vmax);
        (acc | ~ord).Store(o);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Daz(Vector256<float> v)
    {
        if (s_hw && Avx.IsSupported) return v;
        var bits = v.AsUInt32();
        return Vector256.ConditionalSelect(Vector256.LessThan(bits & Vector256.Create(0x7FFFFFFFu), Vector256.Create(XnnDenormals.FltMinBits)),
            bits & Vector256.Create(0x80000000u), bits).AsSingle();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Max(Vector256<float> a, Vector256<float> b) =>
        s_hw && Avx.IsSupported ? Avx.Max(a, b) : Vector256.ConditionalSelect(Vector256.GreaterThan(a, b), a, b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Ord(Vector256<float> a, Vector256<float> b) =>
        Avx.IsSupported ? Avx.Compare(a, b, FloatComparisonMode.OrderedNonSignaling) : Vector256.Equals(a, a) & Vector256.Equals(b, b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void V256(float* i0, float* i1, float* i2, float* i3, float* i4, float* i5, float* i6, float* i7, float* i8,
        float* o, bool first, float min, float max)
    {
        var v0 = Daz(Vector256.Load(i0)); var v1 = Daz(Vector256.Load(i1)); var v2 = Daz(Vector256.Load(i2));
        var v3 = Daz(Vector256.Load(i3)); var v4 = Daz(Vector256.Load(i4)); var v5 = Daz(Vector256.Load(i5));
        var v6 = Daz(Vector256.Load(i6)); var v7 = Daz(Vector256.Load(i7)); var v8 = Daz(Vector256.Load(i8));
        var acc = Max(Max(Max(v2, v3), Max(v4, v5)), Max(Max(Max(v0, v1), v8), Max(v6, v7)));
        var ord = Ord(v0, v1) & Ord(v2, v3) & Ord(v4, v5) & Ord(v6, v7) & Ord(v8, v8);
        if (first) acc = Max(acc, Vector256.Create(min));
        else
        {
            var prev = Vector256.Load(o);
            ord &= Ord(prev, prev);
            acc = Max(prev, acc);
        }
        var vmax = Vector256.Create(max);
        acc = s_hw && Avx.IsSupported ? Avx.Min(acc, vmax) : Vector256.ConditionalSelect(Vector256.LessThan(acc, vmax), acc, vmax);
        (acc | ~ord).Store(o);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Daz(Vector128<float> v)
    {
        if (s_hw) return v;
        var bits = v.AsUInt32();
        return Vector128.ConditionalSelect(Vector128.LessThan(bits & Vector128.Create(0x7FFFFFFFu), Vector128.Create(XnnDenormals.FltMinBits)),
            bits & Vector128.Create(0x80000000u), bits).AsSingle();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Max(Vector128<float> a, Vector128<float> b) =>
        s_hw ? Sse.Max(a, b) : Vector128.ConditionalSelect(Vector128.GreaterThan(a, b), a, b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Ord(Vector128<float> a, Vector128<float> b) =>
        Sse.IsSupported ? Sse.CompareOrdered(a, b) : Vector128.Equals(a, a) & Vector128.Equals(b, b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void V128(float* i0, float* i1, float* i2, float* i3, float* i4, float* i5, float* i6, float* i7, float* i8,
        float* o, bool first, float min, float max)
    {
        var v0 = Daz(Vector128.Load(i0)); var v1 = Daz(Vector128.Load(i1)); var v2 = Daz(Vector128.Load(i2));
        var v3 = Daz(Vector128.Load(i3)); var v4 = Daz(Vector128.Load(i4)); var v5 = Daz(Vector128.Load(i5));
        var v6 = Daz(Vector128.Load(i6)); var v7 = Daz(Vector128.Load(i7)); var v8 = Daz(Vector128.Load(i8));
        var acc = Max(Max(Max(v2, v3), Max(v4, v5)), Max(Max(Max(v0, v1), v8), Max(v6, v7)));
        var ord = Ord(v0, v1) & Ord(v2, v3) & Ord(v4, v5) & Ord(v6, v7) & Ord(v8, v8);
        if (first) acc = Max(acc, Vector128.Create(min));
        else
        {
            var prev = Vector128.Load(o);
            ord &= Ord(prev, prev);
            acc = Max(prev, acc);
        }
        var vmax = Vector128.Create(max);
        acc = s_hw ? Sse.Min(acc, vmax) : Vector128.ConditionalSelect(Vector128.LessThan(acc, vmax), acc, vmax);
        (acc | ~ord).Store(o);
    }
}
