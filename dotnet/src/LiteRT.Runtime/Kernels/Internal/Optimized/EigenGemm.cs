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
    public static void Run(float* lhs, float* rhs, float* dst, int m, int k, int n, Workspace ws, bool lhsConstant, CpuBackendContext? ctx) =>
        RunCore(lhs, rhs, dst, m, k, n, ws, lhsConstant, ctx);

    /// <summary>
    /// <see cref="Run(float*, float*, float*, int, int, int, Workspace, bool, CpuBackendContext?)"/>, then
    /// <see cref="BiasAndClamp"/> of every column with <paramref name="bias"/> (m values; none when null). gebp applies
    /// it per tile while the tile is in cache (the same values as a pass afterwards).
    /// </summary>
    public static void Run(float* lhs, float* rhs, float* dst, int m, int k, int n, Workspace ws, bool lhsConstant, CpuBackendContext? ctx,
        float* bias, float min, float max)
    {
        if (m <= 0 || n <= 0) return;
        if (bias != null && k > 0 && n > 1 && m > 1 && k + m + n >= 20)
        {
            Gebp(lhs, rhs, dst, m, k, n, ws, lhsConstant, ctx, bias, min, max);
            return;
        }
        RunCore(lhs, rhs, dst, m, k, n, ws, lhsConstant, ctx);
        if (bias != null) BiasAndClamp(dst, n, m, bias, min, max, ctx);
    }

    private static void RunCore(float* lhs, float* rhs, float* dst, int m, int k, int n, Workspace ws, bool lhsConstant, CpuBackendContext? ctx)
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
        Gebp(lhs, rhs, dst, m, k, n, ws, lhsConstant, ctx, null, 0f, 0f);
    }

    /// <summary>
    /// BiasAndClamp (kernels/internal/common.h) over <paramref name="rows"/> rows of <paramref name="biasSize"/>
    /// values: x + bias, then vmaxq_f32(min, ·), vminq_f32(max, ·) (NEON_2_SSE: maxps / minps with the clamp first),
    /// which per element is the scalar tail's ActivationFunctionWithMinMax (NaN and -0 included), so every element
    /// takes the same formula and rows are split across threads.
    /// </summary>
    public static void BiasAndClamp(float* data, long rows, int biasSize, float* bias, float min, float max, CpuBackendContext? ctx)
    {
        var t = new BiasClampTask { Data = data, Bias = bias, BiasSize = biasSize, Min = min, Max = max };
        Execute(ref t, checked((int)rows), rows * biasSize / 4, ctx);
    }

    private struct BiasClampTask : IRangeTask
    {
        public float* Data, Bias;
        public int BiasSize;
        public float Min, Max;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Run(long start, long end)
        {
            int c = BiasSize;
            float lo = Min, hi = Max;
            var vlo = System.Numerics.Vector.Create(lo);
            var vhi = System.Numerics.Vector.Create(hi);
            int w = System.Numerics.Vector<float>.Count;
            for (long r = start; r < end; r++)
            {
                float* o = Data + r * c;
                int i = 0;
                for (; i + w <= c; i += w)
                {
                    var x = System.Numerics.Vector.Load(o + i) + System.Numerics.Vector.Load(Bias + i);
                    x = System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.GreaterThan(vlo, x), vlo, x);
                    x = System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.LessThan(vhi, x), vhi, x);
                    System.Numerics.Vector.Store(x, o + i);
                }
                for (; i < c; i++) o[i] = KernelUtil.ActivationFunctionWithMinMax(o[i] + Bias[i], lo, hi);
            }
        }
    }

    /// <summary>BiasAndClamp's per-element formula on rows [r0, r1) of columns [j0, j1) of a column-major [m, n] dst.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void BiasClampBlock(float* dst, int m, int r0, int r1, long j0, long j1, float* bias, float lo, float hi)
    {
        if (r1 - r0 == 16 && Vector512.IsHardwareAccelerated)
        {
            // One 16-row group: the loads match the kernel's 512-bit stores (store forwarding).
            var b16 = Vector512.Load(bias + r0);
            var lo16 = Vector512.Create(lo);
            var hi16 = Vector512.Create(hi);
            for (long j = j0; j < j1; j++)
            {
                float* o = dst + j * m + r0;
                var x = Vector512.Load(o) + b16;
                x = Vector512.ConditionalSelect(Vector512.GreaterThan(lo16, x), lo16, x);
                x = Vector512.ConditionalSelect(Vector512.LessThan(hi16, x), hi16, x);
                x.Store(o);
            }
            return;
        }
        var vlo = System.Numerics.Vector.Create(lo);
        var vhi = System.Numerics.Vector.Create(hi);
        int w = System.Numerics.Vector<float>.Count;
        for (long j = j0; j < j1; j++)
        {
            float* o = dst + j * m;
            int i = r0;
            for (; i + w <= r1; i += w)
            {
                var x = System.Numerics.Vector.Load(o + i) + System.Numerics.Vector.Load(bias + i);
                x = System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.GreaterThan(vlo, x), vlo, x);
                x = System.Numerics.Vector.ConditionalSelect(System.Numerics.Vector.LessThan(vhi, x), vhi, x);
                System.Numerics.Vector.Store(x, o + i);
            }
            for (; i < r1; i++) o[i] = KernelUtil.ActivationFunctionWithMinMax(o[i] + bias[i], lo, hi);
        }
    }

    /// <summary>gebp's packed lhs panels, kept while a constant lhs is unchanged.</summary>
    public sealed class Workspace : IDisposable
    {
        private readonly NativeScratch _buf = new(), _tail = new();
        private nint _src;
        private int _m, _k;

        internal float* Panels(float* lhs, int m, int k, int rows, bool constant, CpuBackendContext? ctx)
        {
            if (constant && _src == (nint)lhs && _m == m && _k == k) return (float*)_buf.Ptr;
            float* lt = (float*)_buf.Ensure((long)k * rows * sizeof(float));
            var pack = new PackTask { Lhs = lhs, Lt = lt, K = k, Rows = rows };
            Execute(ref pack, (rows / 8 + 1) / 2, (long)rows * k / 8, ctx);
            _src = constant ? (nint)lhs : 0;
            _m = m;
            _k = k;
            return lt;
        }

        private nint _tailSrc;
        private int _tailM, _tailK;

        /// <summary>
        /// Rows [pmc2, m): the 4-row group [k][4] and the single rows [k][4] (zero lanes beyond m), then the single rows
        /// again as [k / 4][4 rows][4 depths] (a row's depth-mod-4 accumulators side by side); kept while a constant lhs
        /// is unchanged.
        /// </summary>
        internal float* TailPanels(float* lhs, int m, int k, int pmc2, int pmc1, bool constant)
        {
            if (constant && _tailSrc == (nint)lhs && _tailM == m && _tailK == k) return (float*)_tail.Ptr;
            float* tail = (float*)_tail.Ensure(12L * k * sizeof(float));
            for (int kk = 0; kk < k; kk++)
                for (int l = 0; l < 8; l++)
                {
                    int i = (l < 4 ? pmc2 : pmc1) + (l & 3);
                    bool valid = l < 4 ? i < pmc1 : i < m;
                    tail[(l < 4 ? 0 : 4L * k) + (long)kk * 4 + (l & 3)] = valid ? lhs[(long)i * k + kk] : 0f;
                }
            float* p2q = tail + 8L * k;
            for (int kk = 0; kk + 4 <= k; kk += 4)
                for (int s = 0; s < 4; s++)
                    for (int q = 0; q < 4; q++)
                        p2q[(long)kk * 4 + s * 4 + q] = pmc1 + s < m ? lhs[(long)(pmc1 + s) * k + kk + q] : 0f;
            _tailSrc = constant ? (nint)lhs : 0;
            _tailM = m;
            _tailK = k;
            return tail;
        }

        public void Dispose()
        {
            _buf.Dispose();
            _tail.Dispose();
            _src = 0;
            _tailSrc = 0;
        }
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
    private static void Gebp(float* lhs, float* rhs, float* dst, int m, int k, int n, Workspace ws, bool lhsConstant, CpuBackendContext? ctx,
        float* bias, float min, float max)
    {
        int kc = DepthBlock(k, m, n);
        int pmc2 = m / 8 * 8, pmc1 = pmc2 + (m - pmc2) / 4 * 4, cols4 = n / 4 * 4;
        // Rows [pmc2, m): the 4-row group and the single rows as two [k][4] panels (zero lanes beyond m), with their
        // gebp patterns per lane group.
        var tail = new TailRowsTask
        {
            Rhs = rhs, Dst = dst, M = m, K = k, Kc = kc, Cols4 = cols4, Row1 = pmc2, Row2 = pmc1, Rows2 = m - pmc1,
            Bias = bias, Min = min, Max = max,
        };
        if (m > pmc2)
        {
            float* tp = ws.TailPanels(lhs, m, k, pmc2, pmc1, lhsConstant);
            tail.P1 = pmc1 > pmc2 ? tp : null;
            tail.P2 = m > pmc1 ? tp + 4L * k : null;
            tail.P2q = tp + 8L * k;
        }
        // Rows [0, pmc2): the lhs packed in groups of 16 (8) rows, so that rows are vectorized; tiles of up to 16 rows
        // by 64 columns, the tail rows of a column chunk as one more tile right after its groups (its output lines are
        // still in cache).
        if (pmc2 > 0)
        {
            float* lt = ws.Panels(lhs, m, k, pmc2, lhsConstant, ctx);
            int groups = (pmc2 / 8 + 1) / 2;
            int rowTiles = groups + (m > pmc2 ? 1 : 0);
            // Column chunks of 64; narrower (multiples of 4) when that leaves threads without tiles.
            int chunk = 64, threads = ctx?.EffectiveNumThreads ?? 1;
            if (threads > 1 && (long)rowTiles * ((n + 63) / 64) < 2 * threads)
            {
                int perRow = (2 * threads + rowTiles - 1) / rowTiles;
                chunk = Math.Clamp(((n + perRow - 1) / perRow + 3) & ~3, 12, 64);
            }
            var t = new SequentialRowsTask
            {
                Lt = lt, Rhs = rhs, Dst = dst, M = m, N = n, Rows = pmc2, K = k, Kc = kc, Groups = groups,
                Tiles = rowTiles, ColChunk = chunk, Tail = tail, Bias = bias, Min = min, Max = max,
            };
            long tiles = (long)rowTiles * ((n + chunk - 1) / chunk);
            Execute(ref t, checked((int)tiles), (long)n * m * k, ctx);
        }
        else
        {
            Execute(ref tail, n, (long)n * m * k, ctx);
        }
    }

    /// <summary>
    /// Rows [pmc2, m) of gebp, four lanes per panel: the 4-row group (even / odd depths apart for 4-column groups) and
    /// the single rows (depth mod 4 apart for 4-column groups); remaining columns sum in depth order.
    /// </summary>
    private struct TailRowsTask : IRangeTask
    {
        public float* P1, P2, P2q, Rhs, Dst, Bias;
        public int M, K, Kc, Cols4, Row1, Row2, Rows2;
        public float Min, Max;

        public readonly void Run(long start, long end)
        {
            if (Vector512.IsHardwareAccelerated && Avx512F.IsSupported) Run512(start, end);
            else RunVector128(start, end);
            if (Bias != null) BiasClampBlock(Dst, M, Row1, M, start, end, Bias, Min, Max);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private readonly void RunVector128(long start, long end)
        {
            int k = K;
            long j = start;
            for (; j + 4 <= end && (j + 3 < Cols4 || j >= Cols4); j += 4)
            {
                int pattern = j < Cols4 ? 1 : 0;
                if (P1 != null)
                {
                    Sum4(P1, Rhs + j * k, k, Kc, pattern, out var r0, out var r1, out var r2, out var r3);
                    Store(Dst + j * M + Row1, M, 4, r0, r1, r2, r3);
                }
                if (P2 != null)
                {
                    Sum4(P2, Rhs + j * k, k, Kc, pattern == 1 ? 2 : 0, out var r0, out var r1, out var r2, out var r3);
                    Store(Dst + j * M + Row2, M, Rows2, r0, r1, r2, r3);
                }
            }
            for (; j < end; j++)
            {
                float* b = Rhs + j * k;
                float* o = Dst + j * M;
                bool grouped = j < Cols4;
                if (P1 != null)
                {
                    var r = Sum(P1, b, k, Kc, grouped ? 1 : 0);
                    for (int l = 0; l < 4; l++) o[Row1 + l] = r[l];
                }
                if (P2 != null)
                {
                    var r = Sum(P2, b, k, Kc, grouped ? 2 : 0);
                    for (int l = 0; l < Rows2; l++) o[Row2 + l] = r[l];
                }
            }
        }

        /// <summary>
        /// AVX-512: the grouped columns (j &lt; Cols4) eight at a time with each zmm holding independent accumulators
        /// (the 4-row group: rows × even / odd depth × two columns; the single rows: rows × depth mod 4), then the
        /// other columns per column.
        /// </summary>
        private readonly void Run512(long start, long end)
        {
            long gEnd = Math.Min(end, Cols4);
            long j = start;
            for (; j + 8 <= gEnd; j += 8)
            {
                if (P1 != null) Group4Rows8(j);
                if (P2 != null) SingleRows8(j);
            }
            int k = K;
            for (; j < end; j++)
            {
                float* b = Rhs + j * k;
                float* o = Dst + j * M;
                bool grouped = j < Cols4;
                if (P1 != null)
                {
                    var r = Sum(P1, b, k, Kc, grouped ? 1 : 0);
                    for (int l = 0; l < 4; l++) o[Row1 + l] = r[l];
                }
                if (P2 != null)
                {
                    var r = Sum(P2, b, k, Kc, grouped ? 2 : 0);
                    for (int l = 0; l < Rows2; l++) o[Row2 + l] = r[l];
                }
            }
        }

        private static Vector512<int> PairIndex => Vector512.Create(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);

        /// <summary>[b0[q], b0[q + 1], b1[q], b1[q + 1]], each repeated over the four rows' lanes.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector512<float> Pairs(float* b0, float* b1) =>
            Avx512F.PermuteVar16x32(Sse2.LoadHigh(Sse2.LoadScalarVector128((double*)b0), (double*)b1).AsSingle().ToVector256Unsafe().ToVector512Unsafe(), PairIndex);

        /// <summary>Sum pattern 1 for eight columns: lanes [col j: even depths, odd depths | col j + 1: ...].</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private readonly void Group4Rows8(long j)
        {
            int k = K, kc = Kc;
            float* p1 = P1;
            float* b0 = Rhs + j * k, b1 = b0 + k, b2 = b1 + k, b3 = b2 + k, b4 = b3 + k, b5 = b4 + k, b6 = b5 + k, b7 = b6 + k;
            Vector128<float> r0 = default, r1 = default, r2 = default, r3 = default, r4 = default, r5 = default, r6 = default, r7 = default;
            for (int k0 = 0; k0 < k; k0 += kc)
            {
                int depth = Math.Min(kc, k - k0), peeled = depth & ~7;
                Vector512<float> c01 = default, c23 = default, c45 = default, c67 = default;
                for (int kk = 0; kk < peeled; kk += 2)
                {
                    int q = k0 + kk;
                    var l = Avx512F.BroadcastVector256ToVector512((double*)(p1 + (long)q * 4)).AsSingle();
                    c01 = l * Pairs(b0 + q, b1 + q) + c01;
                    c23 = l * Pairs(b2 + q, b3 + q) + c23;
                    c45 = l * Pairs(b4 + q, b5 + q) + c45;
                    c67 = l * Pairs(b6 + q, b7 + q) + c67;
                }
                // c += d: the even-depth lanes plus the odd-depth lanes of each column.
                Vector128<float> s0 = c01.GetLower().GetLower() + c01.GetLower().GetUpper();
                Vector128<float> s1 = c01.GetUpper().GetLower() + c01.GetUpper().GetUpper();
                Vector128<float> s2 = c23.GetLower().GetLower() + c23.GetLower().GetUpper();
                Vector128<float> s3 = c23.GetUpper().GetLower() + c23.GetUpper().GetUpper();
                Vector128<float> s4 = c45.GetLower().GetLower() + c45.GetLower().GetUpper();
                Vector128<float> s5 = c45.GetUpper().GetLower() + c45.GetUpper().GetUpper();
                Vector128<float> s6 = c67.GetLower().GetLower() + c67.GetLower().GetUpper();
                Vector128<float> s7 = c67.GetUpper().GetLower() + c67.GetUpper().GetUpper();
                for (int kk = peeled; kk < depth; kk++)
                {
                    int q = k0 + kk;
                    var l = Vector128.Load(p1 + (long)q * 4);
                    s0 = l * Vector128.Create(b0[q]) + s0;
                    s1 = l * Vector128.Create(b1[q]) + s1;
                    s2 = l * Vector128.Create(b2[q]) + s2;
                    s3 = l * Vector128.Create(b3[q]) + s3;
                    s4 = l * Vector128.Create(b4[q]) + s4;
                    s5 = l * Vector128.Create(b5[q]) + s5;
                    s6 = l * Vector128.Create(b6[q]) + s6;
                    s7 = l * Vector128.Create(b7[q]) + s7;
                }
                r0 += s0; r1 += s1; r2 += s2; r3 += s3; r4 += s4; r5 += s5; r6 += s6; r7 += s7;
            }
            float* o = Dst + j * M + Row1;
            long m = M;
            r0.Store(o); r1.Store(o + m); r2.Store(o + 2 * m); r3.Store(o + 3 * m);
            r4.Store(o + 4 * m); r5.Store(o + 5 * m); r6.Store(o + 6 * m); r7.Store(o + 7 * m);
        }

        /// <summary>(c0 + c1) + (c2 + c3) of each row's four depth-mod-4 lanes, rows in the low lanes.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<float> Reduce4(Vector512<float> c)
        {
            var a = c + Avx512F.Permute4x32(c, 0b10_11_00_01);
            var b = a + Avx512F.Permute4x32(a, 0b01_00_11_10);
            return Avx512F.PermuteVar16x32(b, Vector512.Create(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)).GetLower().GetLower();
        }

        /// <summary>Sum pattern 2 for eight columns: lanes [row][depth mod 4].</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private readonly void SingleRows8(long j)
        {
            int k = K, kc = Kc;
            float* pq = P2q, p2 = P2;
            float* b0 = Rhs + j * k, b1 = b0 + k, b2 = b1 + k, b3 = b2 + k, b4 = b3 + k, b5 = b4 + k, b6 = b5 + k, b7 = b6 + k;
            Vector128<float> r0 = default, r1 = default, r2 = default, r3 = default, r4 = default, r5 = default, r6 = default, r7 = default;
            for (int k0 = 0; k0 < k; k0 += kc)
            {
                int depth = Math.Min(kc, k - k0), peeled = depth & ~3;
                Vector512<float> c0 = default, c1 = default, c2 = default, c3 = default, c4 = default, c5 = default, c6 = default, c7 = default;
                for (int kk = 0; kk < peeled; kk += 4)
                {
                    int q = k0 + kk;
                    var l = Vector512.Load(pq + (long)q * 4);
                    c0 = l * Avx512F.BroadcastVector128ToVector512(b0 + q) + c0;
                    c1 = l * Avx512F.BroadcastVector128ToVector512(b1 + q) + c1;
                    c2 = l * Avx512F.BroadcastVector128ToVector512(b2 + q) + c2;
                    c3 = l * Avx512F.BroadcastVector128ToVector512(b3 + q) + c3;
                    c4 = l * Avx512F.BroadcastVector128ToVector512(b4 + q) + c4;
                    c5 = l * Avx512F.BroadcastVector128ToVector512(b5 + q) + c5;
                    c6 = l * Avx512F.BroadcastVector128ToVector512(b6 + q) + c6;
                    c7 = l * Avx512F.BroadcastVector128ToVector512(b7 + q) + c7;
                }
                Vector128<float> s0 = Reduce4(c0), s1 = Reduce4(c1), s2 = Reduce4(c2), s3 = Reduce4(c3);
                Vector128<float> s4 = Reduce4(c4), s5 = Reduce4(c5), s6 = Reduce4(c6), s7 = Reduce4(c7);
                for (int kk = peeled; kk < depth; kk++)
                {
                    int q = k0 + kk;
                    var l = Vector128.Load(p2 + (long)q * 4);
                    s0 = l * Vector128.Create(b0[q]) + s0;
                    s1 = l * Vector128.Create(b1[q]) + s1;
                    s2 = l * Vector128.Create(b2[q]) + s2;
                    s3 = l * Vector128.Create(b3[q]) + s3;
                    s4 = l * Vector128.Create(b4[q]) + s4;
                    s5 = l * Vector128.Create(b5[q]) + s5;
                    s6 = l * Vector128.Create(b6[q]) + s6;
                    s7 = l * Vector128.Create(b7[q]) + s7;
                }
                r0 += s0; r1 += s1; r2 += s2; r3 += s3; r4 += s4; r5 += s5; r6 += s6; r7 += s7;
            }
            float* o = Dst + j * M + Row2;
            long m = M;
            int rows = Rows2;
            for (int l = 0; l < rows; l++)
            {
                o[l] = r0[l]; o[m + l] = r1[l]; o[2 * m + l] = r2[l]; o[3 * m + l] = r3[l];
                o[4 * m + l] = r4[l]; o[5 * m + l] = r5[l]; o[6 * m + l] = r6[l]; o[7 * m + l] = r7[l];
            }
        }

        private static void Store(float* o, long m, int rows, Vector128<float> r0, Vector128<float> r1, Vector128<float> r2, Vector128<float> r3)
        {
            for (int l = 0; l < rows; l++)
            {
                o[l] = r0[l];
                o[m + l] = r1[l];
                o[2 * m + l] = r2[l];
                o[3 * m + l] = r3[l];
            }
        }

        /// <summary><see cref="Sum"/> for four columns at once (independent chains).</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Sum4(float* panel, float* b, int k, int kc, int pattern, out Vector128<float> r0, out Vector128<float> r1,
            out Vector128<float> r2, out Vector128<float> r3)
        {
            float* b1 = b + k, b2 = b1 + k, b3 = b2 + k;
            if (pattern == 2)
            {
                // Four accumulators per column already.
                r0 = Sum(panel, b, k, kc, 2);
                r1 = Sum(panel, b1, k, kc, 2);
                r2 = Sum(panel, b2, k, kc, 2);
                r3 = Sum(panel, b3, k, kc, 2);
                return;
            }
            r0 = r1 = r2 = r3 = Vector128<float>.Zero;
            for (int k0 = 0; k0 < k; k0 += kc)
            {
                int depth = Math.Min(kc, k - k0);
                float* p = panel + (long)k0 * 4;
                int kk = 0;
                Vector128<float> c0 = default, c1 = default, c2 = default, c3 = default;
                if (pattern == 1)
                {
                    Vector128<float> d0 = default, d1 = default, d2 = default, d3 = default;
                    for (int peeled = depth & ~7; kk < peeled; kk += 2)
                    {
                        var le = Vector128.Load(p + kk * 4);
                        var lo = Vector128.Load(p + kk * 4 + 4);
                        int q = k0 + kk;
                        c0 = le * Vector128.Create(b[q]) + c0; d0 = lo * Vector128.Create(b[q + 1]) + d0;
                        c1 = le * Vector128.Create(b1[q]) + c1; d1 = lo * Vector128.Create(b1[q + 1]) + d1;
                        c2 = le * Vector128.Create(b2[q]) + c2; d2 = lo * Vector128.Create(b2[q + 1]) + d2;
                        c3 = le * Vector128.Create(b3[q]) + c3; d3 = lo * Vector128.Create(b3[q + 1]) + d3;
                    }
                    c0 += d0; c1 += d1; c2 += d2; c3 += d3;
                }
                for (; kk < depth; kk++)
                {
                    var l = Vector128.Load(p + kk * 4);
                    int q = k0 + kk;
                    c0 = l * Vector128.Create(b[q]) + c0;
                    c1 = l * Vector128.Create(b1[q]) + c1;
                    c2 = l * Vector128.Create(b2[q]) + c2;
                    c3 = l * Vector128.Create(b3[q]) + c3;
                }
                r0 += c0; r1 += c1; r2 += c2; r3 += c3;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<float> Sum(float* panel, float* b, int k, int kc, int pattern)
        {
            var r = Vector128<float>.Zero;
            for (int k0 = 0; k0 < k; k0 += kc)
            {
                int depth = Math.Min(kc, k - k0);
                float* p = panel + (long)k0 * 4;
                float* bb = b + k0;
                int kk = 0;
                var c0 = Vector128<float>.Zero;
                if (pattern == 1)
                {
                    var d0 = Vector128<float>.Zero;
                    for (int peeled = depth & ~7; kk < peeled; kk += 2)
                    {
                        c0 = Vector128.Load(p + kk * 4) * Vector128.Create(bb[kk]) + c0;
                        d0 = Vector128.Load(p + kk * 4 + 4) * Vector128.Create(bb[kk + 1]) + d0;
                    }
                    c0 += d0;
                }
                else if (pattern == 2)
                {
                    Vector128<float> c1 = default, c2 = default, c3 = default;
                    for (int end4 = depth & ~3; kk < end4; kk += 4)
                    {
                        c0 = Vector128.Load(p + kk * 4) * Vector128.Create(bb[kk]) + c0;
                        c1 = Vector128.Load(p + kk * 4 + 4) * Vector128.Create(bb[kk + 1]) + c1;
                        c2 = Vector128.Load(p + kk * 4 + 8) * Vector128.Create(bb[kk + 2]) + c2;
                        c3 = Vector128.Load(p + kk * 4 + 12) * Vector128.Create(bb[kk + 3]) + c3;
                    }
                    c0 = (c0 + c1) + (c2 + c3);
                }
                for (; kk < depth; kk++) c0 = Vector128.Load(p + kk * 4) * Vector128.Create(bb[kk]) + c0;
                r += c0;
            }
            return r;
        }
    }

    /// <summary>
    /// Packs rows [0, Rows) in groups of 16 (the last one 8 when Rows / 8 is odd): group g at Lt + 16·g·k as
    /// [k][width], so that a group's rows at one depth are one 512-bit (or two 256-bit) load.
    /// </summary>
    private struct PackTask : IRangeTask
    {
        public float* Lhs, Lt;
        public int K, Rows;

        public readonly void Run(long start, long end)
        {
            int k = K;
            for (long g = start; g < end; g++)
            {
                float* panel = Lt + g * 16 * k;
                int width = (int)Math.Min(16, Rows - g * 16);
                for (int r = 0; r < width; r++)
                {
                    float* src = Lhs + (g * 16 + r) * k;
                    for (int kk = 0; kk < k; kk++) panel[(long)kk * width + r] = src[kk];
                }
            }
        }
    }

    /// <summary>
    /// Rows [0, Rows) of gebp's two-packet groups: per column, depth-ordered sums per block, res += C. Groups of
    /// 16 rows (the last one 8) by up to twelve columns at a time (the sums are independent), then the tail rows of
    /// each column chunk (<see cref="TailRowsTask"/>) and the optional BiasAndClamp epilogue per tile.
    /// </summary>
    private struct SequentialRowsTask : IRangeTask
    {
        public float* Lt, Rhs, Dst, Bias;
        public int M, N, Rows, K, Kc, Groups, Tiles, ColChunk;
        public float Min, Max;
        public TailRowsTask Tail;

        public readonly void Run(long start, long end)
        {
            for (long t = start; t < end; t++)
            {
                long chunk = t / Tiles;
                int g = (int)(t - chunk * Tiles);
                long j0 = chunk * ColChunk;
                long j1 = Math.Min(j0 + ColChunk, N);
                if (g == Groups)
                {
                    Tail.Run(j0, j1);
                    continue;
                }
                int p0 = g * 16;
                Panels(p0, p0 + 16 <= Rows ? 2 : 1, j0, j1);
                if (Bias != null) BiasClampBlock(Dst, M, p0, Math.Min(p0 + 16, Rows), j0, j1, Bias, Min, Max);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private readonly void Panels(int p0, int count, long start, long end)
        {
            if (count == 2 && Vector512.IsHardwareAccelerated) Group16x512(p0, start, end);
            else if (count == 2) Group16x256(p0, start, end);
            else Group8(p0, start, end);
        }

        /// <summary>A 16-row group as one 512-bit lane group: twelve, then eight columns side by side.</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private readonly void Group16x512(int p0, long start, long end)
        {
            int k = K, kcb = Kc;
            long m = M;
            float* pa = Lt + (long)p0 * k;
            long j = start;
            for (; j + 12 <= end; j += 12)
            {
                float* b0 = Rhs + j * k, b4 = b0 + 4L * k, b8 = b4 + 4L * k;
                float* o = Dst + j * m + p0;
                Vector512<float> r0 = default, r1 = default, r2 = default, r3 = default, r4 = default, r5 = default;
                Vector512<float> r6 = default, r7 = default, r8 = default, r9 = default, r10 = default, r11 = default;
                for (int k0 = 0; k0 < k; k0 += kcb)
                {
                    int k1 = Math.Min(k, k0 + kcb);
                    Vector512<float> c0 = default, c1 = default, c2 = default, c3 = default, c4 = default, c5 = default;
                    Vector512<float> c6 = default, c7 = default, c8 = default, c9 = default, c10 = default, c11 = default;
                    for (int kk = k0; kk < k1; kk++)
                    {
                        var la = Vector512.Load(pa + (long)kk * 16);
                        float* x0 = b0 + kk, x4 = b4 + kk, x8 = b8 + kk;
                        c0 = la * Vector512.Create(x0[0]) + c0;
                        c1 = la * Vector512.Create(x0[k]) + c1;
                        c2 = la * Vector512.Create(x0[2 * k]) + c2;
                        c3 = la * Vector512.Create(x0[3 * k]) + c3;
                        c4 = la * Vector512.Create(x4[0]) + c4;
                        c5 = la * Vector512.Create(x4[k]) + c5;
                        c6 = la * Vector512.Create(x4[2 * k]) + c6;
                        c7 = la * Vector512.Create(x4[3 * k]) + c7;
                        c8 = la * Vector512.Create(x8[0]) + c8;
                        c9 = la * Vector512.Create(x8[k]) + c9;
                        c10 = la * Vector512.Create(x8[2 * k]) + c10;
                        c11 = la * Vector512.Create(x8[3 * k]) + c11;
                    }
                    r0 += c0; r1 += c1; r2 += c2; r3 += c3; r4 += c4; r5 += c5;
                    r6 += c6; r7 += c7; r8 += c8; r9 += c9; r10 += c10; r11 += c11;
                }
                r0.Store(o); r1.Store(o + m); r2.Store(o + 2 * m); r3.Store(o + 3 * m);
                r4.Store(o + 4 * m); r5.Store(o + 5 * m); r6.Store(o + 6 * m); r7.Store(o + 7 * m);
                r8.Store(o + 8 * m); r9.Store(o + 9 * m); r10.Store(o + 10 * m); r11.Store(o + 11 * m);
            }
            if (j + 8 <= end)
            {
                float* b0 = Rhs + j * k, b4 = b0 + 4L * k;
                float* o = Dst + j * m + p0;
                Vector512<float> r0 = default, r1 = default, r2 = default, r3 = default, r4 = default, r5 = default, r6 = default, r7 = default;
                for (int k0 = 0; k0 < k; k0 += kcb)
                {
                    int k1 = Math.Min(k, k0 + kcb);
                    Vector512<float> c0 = default, c1 = default, c2 = default, c3 = default, c4 = default, c5 = default, c6 = default, c7 = default;
                    for (int kk = k0; kk < k1; kk++)
                    {
                        var la = Vector512.Load(pa + (long)kk * 16);
                        float* x0 = b0 + kk, x4 = b4 + kk;
                        c0 = la * Vector512.Create(x0[0]) + c0;
                        c1 = la * Vector512.Create(x0[k]) + c1;
                        c2 = la * Vector512.Create(x0[2 * k]) + c2;
                        c3 = la * Vector512.Create(x0[3 * k]) + c3;
                        c4 = la * Vector512.Create(x4[0]) + c4;
                        c5 = la * Vector512.Create(x4[k]) + c5;
                        c6 = la * Vector512.Create(x4[2 * k]) + c6;
                        c7 = la * Vector512.Create(x4[3 * k]) + c7;
                    }
                    r0 += c0; r1 += c1; r2 += c2; r3 += c3; r4 += c4; r5 += c5; r6 += c6; r7 += c7;
                }
                r0.Store(o); r1.Store(o + m); r2.Store(o + 2 * m); r3.Store(o + 3 * m);
                r4.Store(o + 4 * m); r5.Store(o + 5 * m); r6.Store(o + 6 * m); r7.Store(o + 7 * m);
                j += 8;
            }
            // Fewer than eight columns: two 256-bit halves keep eight independent chains for four columns.
            if (j < end) Group16x256(p0, j, end);
        }

        private const int PrefetchFloats = 512;

        /// <summary>A 16-row group as two 256-bit lane groups, four columns side by side.</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private readonly void Group16x256(int p0, long start, long end)
        {
            int k = K, kcb = Kc;
            long m = M;
            float* pa = Lt + (long)p0 * k;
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
                    for (int kk = k0; kk < k1; kk++)
                    {
                        var la = Vector256.Load(pa + (long)kk * 16);
                        var lb = Vector256.Load(pa + (long)kk * 16 + 8);
                        if (Sse.IsSupported) Sse.Prefetch0(pa + (long)kk * 16 + PrefetchFloats);
                        var x0 = Vector256.Create(b0[kk]);
                        var x1 = Vector256.Create(b1[kk]);
                        var x2 = Vector256.Create(b2[kk]);
                        var x3 = Vector256.Create(b3[kk]);
                        c0 = la * x0 + c0; c1 = la * x1 + c1; c2 = la * x2 + c2; c3 = la * x3 + c3;
                        d0 = lb * x0 + d0; d1 = lb * x1 + d1; d2 = lb * x2 + d2; d3 = lb * x3 + d3;
                    }
                    r0 += c0; r1 += c1; r2 += c2; r3 += c3;
                    s0 += d0; s1 += d1; s2 += d2; s3 += d3;
                }
                r0.Store(o); r1.Store(o + m); r2.Store(o + 2 * m); r3.Store(o + 3 * m);
                s0.Store(o + 8); s1.Store(o + m + 8); s2.Store(o + 2 * m + 8); s3.Store(o + 3 * m + 8);
            }
            for (; j < end; j++)
            {
                float* b = Rhs + j * k;
                float* o = Dst + j * m + p0;
                Vector256<float> r = default, s = default;
                for (int k0 = 0; k0 < k; k0 += kcb)
                {
                    int k1 = Math.Min(k, k0 + kcb);
                    Vector256<float> c = default, d = default;
                    for (int kk = k0; kk < k1; kk++)
                    {
                        var x = Vector256.Create(b[kk]);
                        c = Vector256.Load(pa + (long)kk * 16) * x + c;
                        d = Vector256.Load(pa + (long)kk * 16 + 8) * x + d;
                    }
                    r += c;
                    s += d;
                }
                r.Store(o);
                s.Store(o + 8);
            }
        }

        /// <summary>The last 8-row group (Rows / 8 odd): eight, four, then single columns side by side.</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private readonly void Group8(int p0, long start, long end)
        {
            int k = K, kcb = Kc;
            long m = M;
            float* pa = Lt + (long)p0 * k;
            long j = start;
            for (; j + 8 <= end; j += 8)
            {
                float* b0 = Rhs + j * k;
                float* o = Dst + j * m + p0;
                Vector256<float> r0 = default, r1 = default, r2 = default, r3 = default, r4 = default, r5 = default, r6 = default, r7 = default;
                for (int k0 = 0; k0 < k; k0 += kcb)
                {
                    int k1 = Math.Min(k, k0 + kcb);
                    Vector256<float> c0 = default, c1 = default, c2 = default, c3 = default, c4 = default, c5 = default, c6 = default, c7 = default;
                    for (int kk = k0; kk < k1; kk++)
                    {
                        var la = Vector256.Load(pa + (long)kk * 8);
                        float* bk = b0 + kk;
                        c0 = la * Vector256.Create(bk[0]) + c0;
                        c1 = la * Vector256.Create(bk[k]) + c1;
                        c2 = la * Vector256.Create(bk[2 * k]) + c2;
                        c3 = la * Vector256.Create(bk[3 * k]) + c3;
                        c4 = la * Vector256.Create(bk[4 * k]) + c4;
                        c5 = la * Vector256.Create(bk[5 * k]) + c5;
                        c6 = la * Vector256.Create(bk[6 * k]) + c6;
                        c7 = la * Vector256.Create(bk[7 * k]) + c7;
                    }
                    r0 += c0; r1 += c1; r2 += c2; r3 += c3; r4 += c4; r5 += c5; r6 += c6; r7 += c7;
                }
                r0.Store(o); r1.Store(o + m); r2.Store(o + 2 * m); r3.Store(o + 3 * m);
                r4.Store(o + 4 * m); r5.Store(o + 5 * m); r6.Store(o + 6 * m); r7.Store(o + 7 * m);
            }
            for (; j + 4 <= end; j += 4)
            {
                float* b0 = Rhs + j * k, b1 = b0 + k, b2 = b1 + k, b3 = b2 + k;
                float* o = Dst + j * m + p0;
                Vector256<float> r0 = default, r1 = default, r2 = default, r3 = default;
                for (int k0 = 0; k0 < k; k0 += kcb)
                {
                    int k1 = Math.Min(k, k0 + kcb);
                    Vector256<float> c0 = default, c1 = default, c2 = default, c3 = default;
                    for (int kk = k0; kk < k1; kk++)
                    {
                        var la = Vector256.Load(pa + (long)kk * 8);
                        c0 = la * Vector256.Create(b0[kk]) + c0;
                        c1 = la * Vector256.Create(b1[kk]) + c1;
                        c2 = la * Vector256.Create(b2[kk]) + c2;
                        c3 = la * Vector256.Create(b3[kk]) + c3;
                    }
                    r0 += c0; r1 += c1; r2 += c2; r3 += c3;
                }
                r0.Store(o); r1.Store(o + m); r2.Store(o + 2 * m); r3.Store(o + 3 * m);
            }
            for (; j < end; j++)
            {
                float* b = Rhs + j * k;
                var r = Vector256<float>.Zero;
                for (int k0 = 0; k0 < k; k0 += kcb)
                {
                    int k1 = Math.Min(k, k0 + kcb);
                    var c = Vector256<float>.Zero;
                    for (int kk = k0; kk < k1; kk++) c = Vector256.Load(pa + (long)kk * 8) * Vector256.Create(b[kk]) + c;
                    r += c;
                }
                r.Store(Dst + j * m + p0);
            }
        }
    }
}
