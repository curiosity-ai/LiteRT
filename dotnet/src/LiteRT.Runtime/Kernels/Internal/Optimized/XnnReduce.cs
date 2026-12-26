// Port of XNNPACK's f32 SUM / MEAN / REDUCE_MAX / REDUCE_MIN as the TFLite XNNPACK delegate runs them (default mode):
// src/operators/reduce-nd.c (axis normalization, the contiguous / discontiguous split, scale = 1 / count, identities),
// src/normalization.c (xnn_normalize_reduction), src/operator-run.c (xnn_compute_contiguous_reduce /
// xnn_compute_discontiguous_reduce: outputs initialized, then accumulated), src/f32-rdsum/simd.c.in (7p7x rdsum2),
// src/f32-rminmax (rmax / rmin acc4 kernels), src/f32-rdminmax (2p2x).
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;
using LiteRT.Runtime.Kernels.Ops;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

/// <summary>
/// XNNPACK's float SUM / MEAN over any axes. The shape is normalized (size-1 dimensions dropped, adjacent reduced /
/// kept dimensions merged) and padded to six alternating dimensions. When the innermost dimension is reduced, every
/// output is +0 followed by out += rsum(row) · scale for each row of the outer reduced dimensions (the f32 rsum
/// micro-kernel, <see cref="ReduceKernel.XnnRsum"/>); otherwise each output channel is +0 followed by
/// out = out + (((+0 + x0) + x1) + ... + x(k−1)) · scale for each (k3, k2) of the outer reduced dimensions (rdsum2:
/// rows added one at a time). scale = 1 / count for MEAN, 1 for SUM. Runs under XNNPACK's FTZ + DAZ.
/// </summary>
internal static unsafe class XnnReduce
{
    /// <summary>Normalized six-dimensional shape: dims 1, 3, 5 reduced when <paramref name="contiguous"/>, else 0, 2, 4.</summary>
    internal static void Normalize(ReadOnlySpan<int> dims, ReadOnlySpan<bool> reduced, Span<long> shape6, out bool contiguous,
        out long count)
    {
        count = 1;
        for (int i = 0; i < dims.Length; i++) if (reduced[i]) count *= dims[i];
        Span<long> d = stackalloc long[dims.Length + 1];
        Span<bool> r = stackalloc bool[dims.Length + 1];
        int nd = 0;
        bool anyReducedKept = false;
        for (int i = 0; i < dims.Length; i++)
        {
            // Size-1 dimensions go, unless the reduction is over a single element (the first reduced one stays).
            if (reduced[i])
            {
                if (dims[i] != 1 || (count == 1 && !anyReducedKept)) { d[nd] = dims[i]; r[nd++] = true; anyReducedKept = true; }
            }
            else if (dims[i] != 1) { d[nd] = dims[i]; r[nd++] = false; }
        }
        if (nd == 0) { d[0] = 1; r[0] = false; nd = 1; }
        // Merge runs of the same kind.
        int m = 0;
        for (int i = 0; i < nd; i++)
        {
            if (m > 0 && r[m - 1] == r[i]) d[m - 1] *= d[i];
            else { d[m] = d[i]; r[m++] = r[i]; }
        }
        shape6.Fill(1);
        for (int i = 0; i < m; i++) shape6[6 - m + i] = d[i];
        contiguous = r[m - 1];
    }

    public static void Run(float* input, float* output, ReadOnlySpan<int> dims, ReadOnlySpan<bool> reduced, bool mean,
        CpuBackendContext? ctx)
    {
        Span<long> s = stackalloc long[6];
        Normalize(dims, reduced, s, out bool contiguous, out long count);
        float scale = mean ? 1.0f / count : 1.0f;
        using var ftz = XnnFpu.Enter(); // XNNPACK's operators run with FTZ + DAZ
        int threads = ctx?.EffectiveNumThreads ?? 1;
        if (contiguous)
        {
            var t = new Contiguous { In = input, Out = output, S0 = s[0], S1 = s[1], S2 = s[2], S3 = s[3], S4 = s[4], S5 = s[5], Scale = scale };
            long outputs = s[0] * s[2] * s[4];
            if (threads > 1 && outputs >= threads && outputs * s[1] * s[3] * s[5] >= 1 << 13) ctx!.ExecuteRanges(threads, outputs, ref t);
            else t.Run(0, outputs);
        }
        else
        {
            var t = new Discontiguous { In = input, Out = output, S0 = s[0], S1 = s[1], S2 = s[2], S3 = s[3], S4 = s[4], S5 = s[5], Scale = scale };
            long blocks = (s[5] + 63) / 64;
            long tasks = s[1] * s[3] * blocks;
            if (threads > 1 && tasks >= threads && tasks * 64 * s[0] * s[2] * s[4] >= 1 << 14) ctx!.ExecuteRanges(threads, tasks, ref t);
            else t.Run(0, tasks);
        }
    }

    private struct Contiguous : IRangeTask
    {
        public float* In, Out;
        public long S0, S1, S2, S3, S4, S5;
        public float Scale;

        public readonly void Run(long start, long end)
        {
            if (S1 == 1 && S3 == 1 && Simd512.IsSupported)
            {
                // Rows reduced whole (the usual last-axis MEAN / SUM): output o is +0 + rsum(row o) · scale, without the
                // per-output index arithmetic and call.
                float* x = In + start * S5;
                int n = (int)S5;
                float scale = Scale;
                for (long o = start; o < end; o++, x += n) Out[o] = 0.0f + ReduceKernel.RsumAvx512Core(x, n) * scale;
                return;
            }
            for (long o = start; o < end; o++)
            {
                long i4 = o % S4, i2 = o / S4 % S2, i0 = o / (S4 * S2);
                float acc = 0.0f;
                for (long i1 = 0; i1 < S1; i1++)
                    for (long i3 = 0; i3 < S3; i3++)
                    {
                        long off = ((((i0 * S1 + i1) * S2 + i2) * S3 + i3) * S4 + i4) * S5;
                        acc += ReduceKernel.XnnRsum(new ReadOnlySpan<float>(In + off, (int)S5)) * Scale;
                    }
                Out[o] = acc;
            }
        }
    }

    /// <summary>Tasks are (i1, i3, 64-channel block); the reduced dimensions 0, 2, 4 are walked whole.</summary>
    private struct Discontiguous : IRangeTask
    {
        public float* In, Out;
        public long S0, S1, S2, S3, S4, S5;
        public float Scale;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Run(long start, long end)
        {
            long blocks = (S5 + 63) / 64;
            long rowStride = S5, s2Stride = S3 * S4 * S5, s0Stride = S1 * S2 * s2Stride;
            for (long t = start; t < end; t++)
            {
                long blk = t % blocks, i3 = t / blocks % S3, i1 = t / (blocks * S3);
                long c0 = blk * 64, n = Math.Min(64, S5 - c0);
                float* dst = Out + (i1 * S3 + i3) * S5 + c0;
                float* baseIn = In + i1 * S2 * s2Stride + i3 * S4 * S5 + c0;
                Column(baseIn, dst, (int)n, S0, s0Stride, S2, s2Stride, S4, rowStride, Scale);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Column(float* x, float* dst, int n, long k3, long s3, long k2, long s2, long k1, long s1, float scale)
    {
        int c = 0;
        int w = Vector<float>.Count;
        var vscale = new Vector<float>(scale);
        if (Vector.IsHardwareAccelerated)
        {
            // Four independent column vectors at a time (each lane is its own chain, as in rdsum).
            for (; c + 4 * w <= n; c += 4 * w)
            {
                Vector<float> o0 = default, o1 = default, o2 = default, o3 = default;
                for (long k = 0; k < k3; k++)
                    for (long j = 0; j < k2; j++)
                    {
                        float* p = x + k * s3 + j * s2 + c;
                        Vector<float> a0 = default, a1 = default, a2 = default, a3 = default;
                        for (long r = 0; r < k1; r++, p += s1)
                        {
                            a0 = Vector.Load(p) + a0; a1 = Vector.Load(p + w) + a1;
                            a2 = Vector.Load(p + 2 * w) + a2; a3 = Vector.Load(p + 3 * w) + a3;
                        }
                        o0 = o0 + a0 * vscale; o1 = o1 + a1 * vscale; o2 = o2 + a2 * vscale; o3 = o3 + a3 * vscale;
                    }
                o0.Store(dst + c); o1.Store(dst + c + w); o2.Store(dst + c + 2 * w); o3.Store(dst + c + 3 * w);
            }
            for (; c + w <= n; c += w)
            {
                var o = Vector<float>.Zero;
                for (long k = 0; k < k3; k++)
                    for (long j = 0; j < k2; j++)
                    {
                        float* p = x + k * s3 + j * s2 + c;
                        var acc = Vector<float>.Zero;
                        for (long r = 0; r < k1; r++, p += s1) acc = Vector.Load(p) + acc;
                        o = o + acc * vscale;
                    }
                o.Store(dst + c);
            }
        }
        for (; c < n; c++)
        {
            float o = 0.0f;
            for (long k = 0; k < k3; k++)
                for (long j = 0; j < k2; j++)
                {
                    float* p = x + k * s3 + j * s2 + c;
                    float acc = 0.0f;
                    for (long r = 0; r < k1; r++, p += s1) acc = *p + acc;
                    o = o + acc * scale;
                }
            dst[c] = o;
        }
    }

    // ---------------- REDUCE_MAX / REDUCE_MIN ----------------
    // src/f32-rminmax (rmax / rmin: avx512f_u64_acc4, avx_u32_acc4, sse_u16_acc4), src/f32-rdminmax (2p2x), identity
    // -inf / +inf. maxps / minps return the second operand unless the first compares greater / less (NaN, equal
    // zeros: the second); DAZ reads subnormal inputs as signed zeros.

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Pick(float a, float b, bool max) => max ? (a > b ? a : b) : (a < b ? a : b);

    /// <summary>XNNPACK's float REDUCE_MAX (<paramref name="max"/>) or REDUCE_MIN over any axes.</summary>
    public static void RunMinMax(float* input, float* output, ReadOnlySpan<int> dims, ReadOnlySpan<bool> reduced, bool max,
        CpuBackendContext? ctx)
    {
        Span<long> s = stackalloc long[6];
        Normalize(dims, reduced, s, out bool contiguous, out _);
        float identity = max ? float.NegativeInfinity : float.PositiveInfinity;
        if (contiguous)
        {
            long outputs = s[0] * s[2] * s[4];
            int lanes = Avx512F.IsSupported ? 16 : Avx.IsSupported ? 8 : 4;
            Span<float> acc = stackalloc float[64];
            for (long o = 0; o < outputs; o++)
            {
                long i4 = o % s[4], i2 = o / s[4] % s[2], i0 = o / (s[4] * s[2]);
                float r = identity;
                for (long i1 = 0; i1 < s[1]; i1++)
                    for (long i3 = 0; i3 < s[3]; i3++)
                    {
                        long off = ((((i0 * s[1] + i1) * s[2] + i2) * s[3] + i3) * s[4] + i4) * s[5];
                        r = RowMinMax(input + off, (int)s[5], r, lanes, max, acc);
                    }
                output[o] = r;
            }
            return;
        }
        long rowStride = s[5], s2Stride = s[3] * s[4] * s[5], s0Stride = s[1] * s[2] * s2Stride;
        for (long i1 = 0; i1 < s[1]; i1++)
            for (long i3 = 0; i3 < s[3]; i3++)
            {
                float* dst = output + (i1 * s[3] + i3) * s[5];
                float* src = input + i1 * s[2] * s2Stride + i3 * s[4] * s[5];
                ColumnsMinMax(src, dst, (int)s[5], s[0], s0Stride, s[2], s2Stride, s[4], rowStride, identity, max);
            }
    }

    /// <summary>rdmax / rdmin: out = identity, then out = op(out, x) for every row in order.</summary>
    private static void ColumnsMinMax(float* x, float* dst, int n, long k3, long s3, long k2, long s2, long k1, long s1,
        float identity, bool max)
    {
        int c = 0, w = Vector<float>.Count;
        if (Vector.IsHardwareAccelerated)
            for (; c + w <= n; c += w)
            {
                var o = new Vector<float>(identity);
                for (long k = 0; k < k3; k++)
                    for (long j = 0; j < k2; j++)
                    {
                        float* p = x + k * s3 + j * s2 + c;
                        for (long r = 0; r < k1; r++, p += s1)
                        {
                            var v = XnnMaximumOp.DazV(Vector.Load(p));
                            o = Vector.ConditionalSelect(max ? Vector.GreaterThan(o, v) : Vector.LessThan(o, v), o, v);
                        }
                    }
                o.Store(dst + c);
            }
        for (; c < n; c++)
        {
            float o = identity;
            for (long k = 0; k < k3; k++)
                for (long j = 0; j < k2; j++)
                {
                    float* p = x + k * s3 + j * s2 + c;
                    for (long r = 0; r < k1; r++, p += s1) o = Pick(o, XnnDenormals.Daz(*p), max);
                }
            dst[c] = o;
        }
    }

    /// <summary>One rmax / rmin call: four accumulators of <paramref name="lanes"/> lanes set to <paramref name="init"/>
    /// over blocks of 4 · lanes, merged (0, 1), (2, 3), (0, 2), blocks of lanes into accumulator 0, the tail (all lanes on
    /// AVX / AVX-512, lane 0 only on SSE), then the kernel's horizontal tree.</summary>
    private static float RowMinMax(float* x, int n, float init, int lanes, bool max, Span<float> a)
    {
        for (int l = 0; l < 4 * lanes; l++) a[l] = init;
        int i = 0;
        for (; i + 4 * lanes <= n; i += 4 * lanes)
            for (int l = 0; l < 4 * lanes; l++) a[l] = Pick(a[l], XnnDenormals.Daz(x[i + l]), max);
        for (int l = 0; l < lanes; l++)
        {
            a[l] = Pick(a[l], a[lanes + l], max);
            a[2 * lanes + l] = Pick(a[2 * lanes + l], a[3 * lanes + l], max);
            a[l] = Pick(a[l], a[2 * lanes + l], max);
        }
        for (; i + lanes <= n; i += lanes)
            for (int l = 0; l < lanes; l++) a[l] = Pick(a[l], XnnDenormals.Daz(x[i + l]), max);
        for (; i < n; i++)
        {
            float t = XnnDenormals.Daz(x[i]);
            if (lanes == 4) a[0] = Pick(a[0], t, max);
            else for (int l = 0; l < lanes; l++) a[l] = Pick(a[l], t, max);
        }
        if (lanes == 16)
        {
            // GCC's _mm512_reduce_max_ps: op(hi256, lo256), op(hi128, lo128), op(v, v[2,3,0,1]), op(v, v[1,0,1,0]).
            for (int l = 0; l < 8; l++) a[l] = Pick(a[8 + l], a[l], max);
            for (int l = 0; l < 4; l++) a[l] = Pick(a[4 + l], a[l], max);
            float t0 = Pick(a[0], a[2], max), t1 = Pick(a[1], a[3], max);
            return Pick(t0, t1, max);
        }
        if (lanes == 8)
            for (int l = 0; l < 4; l++) a[l] = Pick(a[l], a[4 + l], max); // op(lo128, hi128)
        // op(v, movehl(v)) then op_ss(v, v[1]).
        float u0 = Pick(a[0], a[2], max), u1 = Pick(a[1], a[3], max);
        return Pick(u0, u1, max);
    }
}
