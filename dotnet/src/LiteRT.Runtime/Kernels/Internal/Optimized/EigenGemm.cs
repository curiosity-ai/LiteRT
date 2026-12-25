// Port of the float GEMM upstream's x86 builds run for cpu_backend_gemm (tflite/kernels/cpu_backend_gemm_eigen.cc,
// GemmImplUsingEigen: TFLITE_WITH_RUY is not defined on x86) with Eigen's products as they compile for baseline SSE
// without FMA (Packet4f, pmadd = mulps + addps, 16 registers):
//   Eigen/src/Core/products/GeneralMatrixVector.h   general_matrix_vector_product<RowMajor>  (one rhs / lhs column)
//   Eigen/src/Core/Redux.h, ProductEvaluators.h      the dot product / coefficient-based (lazy) product
//   Eigen/src/Core/products/GeneralMatrixMatrix.h, GeneralBlockPanelKernel.h   gebp_kernel and its blocking heuristic
// Only the evaluation order is reproduced (the packing, prefetching and register blocking that do not change any sum
// are not).
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using LiteRT.Runtime.Kernels.Ops;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

internal static unsafe class EigenGemm
{
    /// <summary>
    /// <c>dst = lhs · rhs</c> with lhs row-major [m, k], rhs column-major [k, n] (column j at rhs + j·k) and dst
    /// column-major [m, n] (column j at dst + j·m), as GemmImplUsingEigen::Run evaluates it before its bias / clamp:
    /// n == 1: <c>dst.col(0) = lhs · rhs.col(0)</c> (GEMV; a 1×1 result is a dot product); m == 1:
    /// <c>dst.row(0) = lhs.row(0) · rhs</c> (the transposed GEMV); otherwise the GEMM, which is the coefficient-based
    /// product when k + m + n &lt; 20 (EIGEN_GEMM_TO_COEFFBASED_THRESHOLD) and gebp otherwise.
    /// Port note: the per-output sums are independent, so the work is split across threads (Eigen runs one).
    /// </summary>
    public static void Run(float* lhs, float* rhs, float* dst, int m, int k, int n, NativeScratch scratch, CpuBackendContext? ctx)
    {
        if (m <= 0 || n <= 0) return;
        if (k == 0)
        {
            new Span<float>(dst, checked(m * n)).Clear();
            return;
        }
        if (n == 1 && m == 1) { dst[0] = 0f + Dot(lhs, rhs, k); return; }
        if (n == 1 || m == 1)
        {
            // Rows of the GEMV: lhs rows against the rhs column, or (m == 1) rhs columns against the lhs row.
            var t = new GemvTask { Rows = n == 1 ? lhs : rhs, V = n == 1 ? rhs : lhs, Dst = dst, K = k };
            int rows = n == 1 ? m : n;
            Execute(ref t, rows, (long)rows * k, ctx);
            return;
        }
        if (k + m + n < 20)
        {
            for (int j = 0; j < n; j++)
                for (int i = 0; i < m; i++) dst[(long)j * m + i] = Dot(lhs + (long)i * k, rhs + (long)j * k, k);
            return;
        }
        Gebp(lhs, rhs, dst, m, k, n, scratch, ctx);
    }

    private static void Execute<T>(ref T task, int count, long work, CpuBackendContext? ctx) where T : struct, IRangeTask
    {
        int threads = ctx == null || work < 32768 ? 1 : Math.Min(ctx.EffectiveNumThreads, count);
        if (threads <= 1) task.Run(0, count);
        else ctx!.ExecuteRanges(threads, count, ref task);
    }

    /// <summary>
    /// <c>a.dot(b)</c> / the lazy product's <c>(lhs.row(i).transpose().cwiseProduct(rhs.col(j))).sum()</c>:
    /// redux_impl&lt;LinearVectorizedTraversal&gt; over the products (an expression without direct access: aligned
    /// start 0), two packet accumulators over pairs of packets, one more packet, predux, then the tail.
    /// </summary>
    internal static float Dot(float* a, float* b, int k)
    {
        if (k < 4)
        {
            float r = a[0] * b[0];
            for (int i = 1; i < k; i++) r += a[i] * b[i];
            return r;
        }
        int aligned = k & ~3, aligned2 = k & ~7;
        var p0 = Vector128.Load(a) * Vector128.Load(b);
        if (aligned > 4)
        {
            var p1 = Vector128.Load(a + 4) * Vector128.Load(b + 4);
            for (int i = 8; i < aligned2; i += 8)
            {
                p0 += Vector128.Load(a + i) * Vector128.Load(b + i);
                p1 += Vector128.Load(a + i + 4) * Vector128.Load(b + i + 4);
            }
            p0 += p1;
            if (aligned > aligned2) p0 += Vector128.Load(a + aligned2) * Vector128.Load(b + aligned2);
        }
        float res = Predux(p0);
        for (int i = aligned; i < k; i++) res += a[i] * b[i];
        return res;
    }

    /// <summary>predux&lt;Packet4f&gt; (SSE): (a0 + a2) + (a1 + a3).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Predux(Vector128<float> a) => (a[0] + a[2]) + (a[1] + a[3]);

    /// <summary>
    /// general_matrix_vector_product&lt;RowMajor&gt; (SSE, no half packets): per row, one packet accumulator over the
    /// whole packets (c = a·b + c), predux, the remaining products added in turn; res = 0 + cc (dst.setZero(),
    /// res += alpha · cc). Four rows run side by side.
    /// </summary>
    private struct GemvTask : IRangeTask
    {
        public float* Rows, V, Dst;
        public int K;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Run(long start, long end)
        {
            int k = K, full = k & ~3;
            float* v = V;
            long r = start;
            for (; r + 4 <= end; r += 4)
            {
                float* a0 = Rows + r * k, a1 = a0 + k, a2 = a1 + k, a3 = a2 + k;
                var c0 = Vector128<float>.Zero;
                var c1 = c0;
                var c2 = c0;
                var c3 = c0;
                for (int j = 0; j < full; j += 4)
                {
                    var b = Vector128.Load(v + j);
                    c0 = Vector128.Load(a0 + j) * b + c0;
                    c1 = Vector128.Load(a1 + j) * b + c1;
                    c2 = Vector128.Load(a2 + j) * b + c2;
                    c3 = Vector128.Load(a3 + j) * b + c3;
                }
                float cc0 = Predux(c0), cc1 = Predux(c1), cc2 = Predux(c2), cc3 = Predux(c3);
                for (int j = full; j < k; j++)
                {
                    float b = v[j];
                    cc0 += a0[j] * b;
                    cc1 += a1[j] * b;
                    cc2 += a2[j] * b;
                    cc3 += a3[j] * b;
                }
                Dst[r] = 0f + cc0;
                Dst[r + 1] = 0f + cc1;
                Dst[r + 2] = 0f + cc2;
                Dst[r + 3] = 0f + cc3;
            }
            for (; r < end; r++)
            {
                float* a0 = Rows + r * k;
                var c0 = Vector128<float>.Zero;
                for (int j = 0; j < full; j += 4) c0 = Vector128.Load(a0 + j) * Vector128.Load(v + j) + c0;
                float cc0 = Predux(c0);
                for (int j = full; j < k; j++) cc0 += a0[j] * v[j];
                Dst[r] = 0f + cc0;
            }
        }
    }

    private const int Mr = 8, Nr = 4, KPeeling = 8;

    private static long _l1;

    /// <summary>
    /// The L1 data cache size Eigen's manage_caching_sizes reads (queryCacheSizes: cpuid leaf 4 on Intel, leaf
    /// 0x80000005 on AMD; 32 KiB if unknown). It sets gebp's depth blocking.
    /// </summary>
    internal static long L1CacheSize
    {
        get
        {
            if (_l1 != 0) return _l1;
            long l1 = 0;
            try
            {
                if (X86Base.IsSupported)
                {
                    var (maxLeaf, ebx, ecx, edx) = X86Base.CpuId(0, 0);
                    bool intel = ebx == 0x756e6547 && edx == 0x49656e69 && ecx == 0x6c65746e; // "GenuineIntel"
                    bool amd = ebx == 0x68747541 && edx == 0x69746e65 && ecx == 0x444d4163;   // "AuthenticAMD"
                    if (intel && maxLeaf >= 4)
                    {
                        for (int i = 0; i < 16; i++)
                        {
                            var (a, b, c, _) = X86Base.CpuId(4, i);
                            int type = a & 0xF;
                            if (type == 0) break;
                            int level = (a >> 5) & 0x7;
                            if (level == 1 && (type == 1 || type == 3))
                            {
                                long ways = ((b >> 22) & 0x3FF) + 1, partitions = ((b >> 12) & 0x3FF) + 1;
                                long line = (b & 0xFFF) + 1, sets = (uint)c + 1L;
                                l1 = ways * partitions * line * sets;
                            }
                        }
                    }
                    else if (amd)
                    {
                        var (_, _, c, _) = X86Base.CpuId(unchecked((int)0x80000005), 0);
                        l1 = ((uint)c >> 24) * 1024L;
                    }
                }
            }
            catch (PlatformNotSupportedException) { }
            _l1 = l1 > 0 ? l1 : 32 * 1024;
            return _l1;
        }
    }

    /// <summary>evaluateProductBlockingSizesHeuristic (one thread): the depth block kc.</summary>
    internal static int DepthBlock(int k, int m, int n)
    {
        if (Math.Max(k, Math.Max(m, n)) < 48) return k;
        const int kDiv = Mr * sizeof(float) + Nr * sizeof(float), kSub = Mr * Nr * sizeof(float);
        long maxKc = Math.Max(((L1CacheSize - kSub) / kDiv) & ~(KPeeling - 1), 1);
        if (k <= maxKc) return k;
        return (int)(k % maxKc == 0 ? maxKc : maxKc - KPeeling * ((maxKc - 1 - k % maxKc) / (KPeeling * (k / maxKc + 1))));
    }

    /// <summary>
    /// gebp_kernel&lt;float, float, mr = 8, nr = 4&gt; over depth blocks of kc (dst = 0, then res += alpha · C per
    /// block). Rows come in groups of 8 (two packets), then one group of 4, then single rows; columns in groups of 4,
    /// then single. Within a block, every output sums its products in depth order (C = a·b + C) except:
    /// a 4-row group × 4 columns accumulates even and odd depths apart below depth &amp; ~7 (C*, D*; C += D), and a
    /// single row × 4 columns accumulates depth mod 4 apart below depth &amp; ~3 ((C0 + C1) + (C2 + C3)); the
    /// remaining depths then go to C in order.
    /// </summary>
    private static void Gebp(float* lhs, float* rhs, float* dst, int m, int k, int n, NativeScratch scratch, CpuBackendContext? ctx)
    {
        int kc = DepthBlock(k, m, n);
        int pmc2 = m / 8 * 8, pmc1 = pmc2 + (m - pmc2) / 4 * 4, cols4 = n / 4 * 4;
        // Rows [0, pmc2): the lhs packed in panels of 8 rows, [pmc2 / 8][k][8], so that rows are vectorized.
        float* lt = pmc2 > 0 ? (float*)scratch.Ensure((long)k * pmc2 * sizeof(float)) : null;
        if (pmc2 > 0)
        {
            var pack = new PackTask { Lhs = lhs, Lt = lt, K = k };
            Execute(ref pack, pmc2 / 8, (long)pmc2 * k / 8, ctx);
        }
        if (pmc2 > 0)
        {
            var t = new SequentialRowsTask { Lt = lt, Rhs = rhs, Dst = dst, M = m, Rows = pmc2, K = k, Kc = kc };
            Execute(ref t, n, (long)n * pmc2 * k, ctx);
        }
        for (int i = pmc2; i < m; i++)
        {
            float* a = lhs + (long)i * k;
            for (int j = 0; j < n; j++)
            {
                float* b = rhs + (long)j * k;
                int pattern = j >= cols4 ? 0 : i < pmc1 ? 1 : 2;
                float r = 0f;
                for (int k0 = 0; k0 < k; k0 += kc)
                {
                    int depth = Math.Min(kc, k - k0);
                    r += BlockSum(a + k0, b + k0, depth, pattern);
                }
                dst[(long)j * m + i] = r;
            }
        }
    }

    private struct PackTask : IRangeTask
    {
        public float* Lhs, Lt;
        public int K;

        public readonly void Run(long start, long end)
        {
            int k = K;
            for (long p = start; p < end; p++)
            {
                float* panel = Lt + p * 8 * k;
                for (int r = 0; r < 8; r++)
                {
                    float* src = Lhs + (p * 8 + r) * k;
                    for (int kk = 0; kk < k; kk++) panel[(long)kk * 8 + r] = src[kk];
                }
            }
        }
    }

    private static float BlockSum(float* a, float* b, int depth, int pattern)
    {
        int kk = 0;
        float c0 = 0f;
        if (pattern == 1)
        {
            float d0 = 0f;
            int peeled = depth & ~7;
            for (; kk < peeled; kk += 2)
            {
                c0 = a[kk] * b[kk] + c0;
                d0 = a[kk + 1] * b[kk + 1] + d0;
            }
            c0 += d0;
        }
        else if (pattern == 2)
        {
            float c1 = 0f, c2 = 0f, c3 = 0f;
            int end4 = depth & ~3;
            for (; kk < end4; kk += 4)
            {
                c0 = a[kk] * b[kk] + c0;
                c1 = a[kk + 1] * b[kk + 1] + c1;
                c2 = a[kk + 2] * b[kk + 2] + c2;
                c3 = a[kk + 3] * b[kk + 3] + c3;
            }
            c0 = (c0 + c1) + (c2 + c3);
        }
        for (; kk < depth; kk++) c0 = a[kk] * b[kk] + c0;
        return c0;
    }

    /// <summary>
    /// Rows [0, Rows) of gebp's two-packet groups: per column, depth-ordered sums per block, res += C. Panels of
    /// 8 rows (two at a time) by four columns at a time (the sums are independent).
    /// </summary>
    private struct SequentialRowsTask : IRangeTask
    {
        public float* Lt, Rhs, Dst;
        public int M, Rows, K, Kc;

        public readonly void Run(long start, long end)
        {
            int rows = Rows;
            int p = 0;
            for (; p + 16 <= rows; p += 16) Panels(p, 2, start, end);
            for (; p < rows; p += 8) Panels(p, 1, start, end);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private readonly void Panels(int p0, int count, long start, long end)
        {
            int k = K, kcb = Kc;
            long m = M;
            float* pa = Lt + (long)p0 * k, pb = pa + 8L * k;
            long j = start;
            for (; j + 4 <= end; j += 4)
            {
                float* b0 = Rhs + j * k, b1 = b0 + k, b2 = b1 + k, b3 = b2 + k;
                float* o = Dst + j * m + p0;
                Vector256<float> r0 = default, r1 = default, r2 = default, r3 = default;
                Vector256<float> s0 = default, s1 = default, s2 = default, s3 = default;
                for (int k0 = 0; k0 < k; k0 += kcb)
                {
                    int k1 = Math.Min(k, k0 + kcb);
                    Vector256<float> c0 = default, c1 = default, c2 = default, c3 = default;
                    Vector256<float> d0 = default, d1 = default, d2 = default, d3 = default;
                    if (count == 2)
                    {
                        for (int kk = k0; kk < k1; kk++)
                        {
                            var la = Vector256.Load(pa + (long)kk * 8);
                            var lb = Vector256.Load(pb + (long)kk * 8);
                            var x0 = Vector256.Create(b0[kk]);
                            var x1 = Vector256.Create(b1[kk]);
                            var x2 = Vector256.Create(b2[kk]);
                            var x3 = Vector256.Create(b3[kk]);
                            c0 = la * x0 + c0; c1 = la * x1 + c1; c2 = la * x2 + c2; c3 = la * x3 + c3;
                            d0 = lb * x0 + d0; d1 = lb * x1 + d1; d2 = lb * x2 + d2; d3 = lb * x3 + d3;
                        }
                    }
                    else
                    {
                        for (int kk = k0; kk < k1; kk++)
                        {
                            var la = Vector256.Load(pa + (long)kk * 8);
                            c0 = la * Vector256.Create(b0[kk]) + c0;
                            c1 = la * Vector256.Create(b1[kk]) + c1;
                            c2 = la * Vector256.Create(b2[kk]) + c2;
                            c3 = la * Vector256.Create(b3[kk]) + c3;
                        }
                    }
                    r0 += c0; r1 += c1; r2 += c2; r3 += c3;
                    s0 += d0; s1 += d1; s2 += d2; s3 += d3;
                }
                r0.Store(o);
                r1.Store(o + m);
                r2.Store(o + 2 * m);
                r3.Store(o + 3 * m);
                if (count == 2)
                {
                    s0.Store(o + 8);
                    s1.Store(o + m + 8);
                    s2.Store(o + 2 * m + 8);
                    s3.Store(o + 3 * m + 8);
                }
            }
            for (; j < end; j++)
            {
                float* b = Rhs + j * k;
                float* o = Dst + j * m + p0;
                for (int q = 0; q < count; q++)
                {
                    float* panel = pa + q * 8L * k;
                    var r = Vector256<float>.Zero;
                    for (int k0 = 0; k0 < k; k0 += kcb)
                    {
                        int k1 = Math.Min(k, k0 + kcb);
                        var c = Vector256<float>.Zero;
                        for (int kk = k0; kk < k1; kk++) c = Vector256.Load(panel + (long)kk * 8) * Vector256.Create(b[kk]) + c;
                        r += c;
                    }
                    r.Store(o + q * 8);
                }
            }
        }
    }
}
