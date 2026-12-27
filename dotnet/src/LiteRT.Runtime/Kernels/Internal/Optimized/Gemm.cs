// Float GEMM used by FULLY_CONNECTED, CONV_2D (im2col) and BATCH_MATMUL.
// Port note: upstream dispatches to ruy / Eigen / XNNPACK. This is a .NET-native packed GEMM:
//   C[M,N] = A[M,K] · Wᵀ  where W is [N,K] row-major (TFLite filter layout),
// with W pre-packed into NR-wide column panels ([panel][k][NR]) and an MR×NR register-blocked
// micro-kernel using Vector<float> FMA. Bias add and activation clamp are fused in the epilogue.
// Default mode, x86 without AVX: also XNNPACK's nr2 kernels, src/f32-gemm/gen/f32-gemm-4x2c4-minmax-sse.c and
// src/f32-igemm/gen/f32-igemm-4x2c4-minmax-sse.c (selection: src/configs/gemm-config.c f32_gemm_nr2_config,
// src/operators/fully-connected-nc.c / convolution-nhwc.c, src/microkernel-utils.c xnn_use_nr2).
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

/// <summary>Which XNNPACK operator a default-mode GEMM stands for (it then runs with XNNPACK's FTZ + DAZ and, on x86
/// without AVX, XNNPACK's nr2 micro-kernel choice).</summary>
public enum XnnGemmKind
{
    /// <summary>Not an XNNPACK-order GEMM (exact mode, other kernels): IEEE arithmetic.</summary>
    None,
    /// <summary>FULLY_CONNECTED (static or dynamic filter): fully-connected-nc.c, xnn_use_nr2.</summary>
    FullyConnected,
    /// <summary>CONV_2D: convolution-nhwc.c (nr2 when the group has fewer output channels than nr).</summary>
    Convolution,
    /// <summary>BATCH_MATMUL and other GEMMs XNNPACK runs with its default f32 GEMM config.</summary>
    BatchMatMul,
}

/// <summary>W [N,K] packed into column panels of width <see cref="Gemm.NR"/>.</summary>
public sealed unsafe class PackedMatrix : IDisposable
{
    public int N { get; private set; }
    public int K { get; private set; }

    /// <summary>Default mode: the GEMM runs as this XNNPACK operator, with its FTZ + DAZ (<see cref="XnnFpu"/>) and,
    /// on x86 without AVX, its nr2 micro-kernel choice.</summary>
    public XnnGemmKind Xnn { get; private set; }

    /// <summary>Input channels per tap of a convolution (XNNPACK's IGEMM restarts its k loop per tap); K otherwise.</summary>
    public int TapChannels { get; private set; }
    public float* Data { get; private set; }
    private long _capacity;

    public int Panels => (N + Gemm.NR - 1) / Gemm.NR;

    /// <summary>
    /// Width of the last panel (<see cref="Gemm.TailWidthFor"/>): 16 on AVX-512 when at most 16 columns remain, 8 for the
    /// N &lt;= 8 narrow kernel, else <see cref="Gemm.NR"/>. Panel p starts at p · K · NR either way.
    /// </summary>
    public int TailWidth { get; private set; }

    private int Width(int p) => p == Panels - 1 ? TailWidth : Gemm.NR;

    public void EnsureCapacity(int n, int k)
    {
        int tail = Gemm.TailWidthFor(n);
        int panels = (n + Gemm.NR - 1) / Gemm.NR;
        long needed = (long)Math.Max(panels - 1, 0) * k * Gemm.NR + (long)k * tail;
        if (needed > _capacity)
        {
            if (Data != null) NativeMemory.AlignedFree(Data);
            Data = (float*)NativeMemory.AlignedAlloc((nuint)(Math.Max(needed, 1) * sizeof(float)), 64);
            _capacity = needed;
        }
        N = n;
        K = k;
        TailWidth = tail;
    }

    /// <summary>Packs W given as rows of length K with row stride <paramref name="ldw"/> (W[n,k] = w[n*ldw + k]).
    /// <paramref name="xnn"/>: see <see cref="Xnn"/>; <paramref name="tapChannels"/>: see <see cref="TapChannels"/>.</summary>
    public void PackRowMajorNK(float* w, int n, int k, int ldw, XnnGemmKind xnn = XnnGemmKind.None, int tapChannels = 0)
    {
        EnsureCapacity(n, k);
        SetXnn(xnn, tapChannels);
        int nr = Gemm.NR;
        for (int p = 0; p < Panels; p++)
        {
            float* dst = Data + (long)p * k * nr;
            int n0 = p * nr, pw = Width(p);
            int cols = Math.Min(pw, n - n0);
            int kFast = 0;
            if (Avx.IsSupported && cols == pw && pw % 8 == 0)
            {
                // Port note: 8 x 8 blocks transposed in registers (contiguous loads of 8 rows, contiguous stores of 8
                // packed k-rows) instead of a strided gather per element; the packed values are the same.
                kFast = k / 8 * 8;
                for (int kb = 0; kb < kFast; kb += 8)
                    for (int jb = 0; jb < pw; jb += 8)
                        Transpose8x8(w + (long)(n0 + jb) * ldw + kb, ldw, dst + (long)kb * pw + jb, pw);
            }
            for (int kk = kFast; kk < k; kk++)
            {
                float* d = dst + (long)kk * pw;
                int j = 0;
                for (; j < cols; j++) d[j] = w[(long)(n0 + j) * ldw + kk];
                for (; j < pw; j++) d[j] = 0f;
            }
        }
    }

    /// <summary>dst[c * ldd + r] = src[r * lds + c] for an 8 x 8 block.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Transpose8x8(float* src, int lds, float* dst, int ldd)
    {
        var r0 = Avx.LoadVector256(src); var r1 = Avx.LoadVector256(src + lds);
        var r2 = Avx.LoadVector256(src + 2L * lds); var r3 = Avx.LoadVector256(src + 3L * lds);
        var r4 = Avx.LoadVector256(src + 4L * lds); var r5 = Avx.LoadVector256(src + 5L * lds);
        var r6 = Avx.LoadVector256(src + 6L * lds); var r7 = Avx.LoadVector256(src + 7L * lds);
        var t0 = Avx.UnpackLow(r0, r1); var t1 = Avx.UnpackHigh(r0, r1);
        var t2 = Avx.UnpackLow(r2, r3); var t3 = Avx.UnpackHigh(r2, r3);
        var t4 = Avx.UnpackLow(r4, r5); var t5 = Avx.UnpackHigh(r4, r5);
        var t6 = Avx.UnpackLow(r6, r7); var t7 = Avx.UnpackHigh(r6, r7);
        var u0 = Avx.Shuffle(t0, t2, 0x44); var u1 = Avx.Shuffle(t0, t2, 0xEE);
        var u2 = Avx.Shuffle(t1, t3, 0x44); var u3 = Avx.Shuffle(t1, t3, 0xEE);
        var u4 = Avx.Shuffle(t4, t6, 0x44); var u5 = Avx.Shuffle(t4, t6, 0xEE);
        var u6 = Avx.Shuffle(t5, t7, 0x44); var u7 = Avx.Shuffle(t5, t7, 0xEE);
        Avx.Store(dst, Avx.Permute2x128(u0, u4, 0x20));
        Avx.Store(dst + ldd, Avx.Permute2x128(u1, u5, 0x20));
        Avx.Store(dst + 2L * ldd, Avx.Permute2x128(u2, u6, 0x20));
        Avx.Store(dst + 3L * ldd, Avx.Permute2x128(u3, u7, 0x20));
        Avx.Store(dst + 4L * ldd, Avx.Permute2x128(u0, u4, 0x31));
        Avx.Store(dst + 5L * ldd, Avx.Permute2x128(u1, u5, 0x31));
        Avx.Store(dst + 6L * ldd, Avx.Permute2x128(u2, u6, 0x31));
        Avx.Store(dst + 7L * ldd, Avx.Permute2x128(u3, u7, 0x31));
    }

    /// <summary>Packs W given as [K,N] row-major (W[n,k] = w[k*ldw + n]); <paramref name="xnn"/>: see <see cref="Xnn"/>.</summary>
    public void PackRowMajorKN(float* w, int n, int k, int ldw, XnnGemmKind xnn = XnnGemmKind.None)
    {
        EnsureCapacity(n, k);
        SetXnn(xnn, 0);
        int nr = Gemm.NR;
        for (int p = 0; p < Panels; p++)
        {
            float* dst = Data + (long)p * k * nr;
            int n0 = p * nr, pw = Width(p);
            int cols = Math.Min(pw, n - n0);
            for (int kk = 0; kk < k; kk++)
            {
                float* d = dst + (long)kk * pw;
                float* s = w + (long)kk * ldw + n0;
                int j = 0;
                for (; j < cols; j++) d[j] = s[j];
                for (; j < pw; j++) d[j] = 0f;
            }
        }
    }

    /// <summary>Sizes the matrix for N x K and sets its kind, for a caller that writes the panels itself: panel p at
    /// <see cref="Data"/> + p · K · <see cref="Gemm.NR"/>, k-row kk at + kk · <see cref="PanelWidth"/>(p), columns beyond N zero.</summary>
    internal void BeginFill(int n, int k, XnnGemmKind xnn)
    {
        EnsureCapacity(n, k);
        SetXnn(xnn, 0);
    }

    internal int PanelWidth(int p) => Width(p);

    private void SetXnn(XnnGemmKind xnn, int tapChannels)
    {
        Xnn = xnn;
        TapChannels = tapChannels > 0 ? tapChannels : K;
    }

    public void Dispose()
    {
        if (Data != null) NativeMemory.AlignedFree(Data);
        Data = null;
        _capacity = 0;
    }

    ~PackedMatrix() => Dispose();
}

public static unsafe partial class Gemm
{
    /// <summary>True when the AVX-512 (Vector512) micro-kernel is used.</summary>
    public static readonly bool Use512 = Simd512.IsSupported;
    /// <summary>Panel width (columns of W per packed panel): two SIMD vectors.</summary>
    public static readonly int NR = Use512 ? 32 : 2 * Vector<float>.Count;
    /// <summary>Rows per micro-tile.</summary>
    public static readonly int MR = Use512 ? 8 : 6;

    /// <summary>
    /// Packed width of the last panel of an N-column W: 8 for the N &lt;= 8 (256-bit FMA) narrow kernel, 16 on AVX-512
    /// when at most 16 columns remain (the 8 x 16 tail kernel, and the N &lt;= 16 narrow kernel), else NR. Port note:
    /// XNNPACK's AVX-512 f32 GEMMs use 16-wide panels; a 32-wide tail panel wasted up to half its work and weight traffic.
    /// </summary>
    internal static int TailWidthFor(int n)
    {
        if (ForceWide) return NR;
        if (n <= 8 && NR >= 8 && Fma.IsSupported) return 8;
        if (Use512 && n % NR is > 0 and <= 16) return 16;
        return NR;
    }

    /// <summary>C[m, n] = clamp(Σ_k A[m,k]·W[n,k] + bias[n], min, max). Each output is one FMA chain over k in
    /// order. With <paramref name="biasFirst"/> the chain starts at bias[n] (XNNPACK's f32 GEMM / IGEMM micro-kernels,
    /// whose packed weights lead with the bias); otherwise it starts at zero and the bias is added after the chain
    /// (the builtin kernels' epilogue).
    /// <para>With <see cref="PackedMatrix.Xnn"/> set (default mode) the kernels run with XNNPACK's FTZ + DAZ
    /// (<see cref="XnnFpu"/>), and on x86 without AVX the shapes for which XNNPACK picks its nr2 micro-kernel (4x2c4:
    /// four k-lane partial sums per output) run <see cref="XnnC4"/>.</para></summary>
    /// <para><paramref name="xnnM"/>: the batch size of the XNNPACK operator this GEMM is part of, where it is not
    /// <paramref name="m"/> (AArch64 picks its 1x8 micro-kernel for batch 1); 0: <paramref name="m"/>.</para>
    public static void Run(int m, int n, int k, float* a, int lda, PackedMatrix w, float* c, int ldc,
        float* bias, float actMin, float actMax, CpuBackendContext? ctx, bool biasFirst = false, int xnnM = 0)
    {
        if (m == 0 || n == 0) return;
        biasFirst &= bias != null;
        if (w.Xnn != XnnGemmKind.None && ArmGemmOrder(w.Xnn, xnnM > 0 ? xnnM : m, n) is var order and not ArmOrder.Chain)
        {
            ArmGemm(order, m, n, k, a, lda, w, c, ldc, bias, actMin, actMax);
            return;
        }
        if (w.Xnn != XnnGemmKind.None && UsesC4(w.Xnn, n))
        {
            XnnC4(m, n, k, a, lda, w, c, ldc, bias, actMin, actMax);
            return;
        }
        using var ftz = w.Xnn != XnnGemmKind.None ? XnnFpu.Enter() : default;
        RunCore(m, n, k, a, lda, w, c, ldc, bias, actMin, actMax, ctx, biasFirst);
    }

    private static void RunCore(int m, int n, int k, float* a, int lda, PackedMatrix w, float* c, int ldc,
        float* bias, float actMin, float actMax, CpuBackendContext? ctx, bool biasFirst)
    {
        if (n <= 8 && w.TailWidth == 8 && Fma.IsSupported)
        {
            RunNarrow(m, n, k, a, lda, w, c, ldc, bias, actMin, actMax, ctx, biasFirst);
            return;
        }
        if (n <= 16 && Use512 && w.TailWidth == 16)
        {
            RunNarrow16(m, n, k, a, lda, w, c, ldc, bias, actMin, actMax, ctx, biasFirst);
            return;
        }
        var args = new Args
        {
            M = m, N = n, K = k, A = a, Lda = lda, W = w.Data, C = c, Ldc = ldc, Bias = bias, ActMin = actMin, ActMax = actMax,
            Panels = w.Panels, RowBlocks = (m + MR - 1) / MR, TailWidth = w.TailWidth, BiasFirst = biasFirst,
            XnnSse = w.Xnn != XnnGemmKind.None && Sse.IsSupported && !Avx.IsSupported,
        };
        // Tile order: when A is small enough to stay cache resident, sweep panel-major so each packed
        // W panel is loaded once; otherwise sweep row-block-major so each A block is loaded once.
        long totalTiles = (long)args.RowBlocks * args.Panels;
        long flops = 2L * m * n * k;
        int threads = ctx?.EffectiveNumThreads ?? 1;
        // Multithreaded with enough row blocks: row-block-major tiles, so each worker's contiguous task range covers
        // whole output rows. With the pool's static task assignment, the next op (which splits rows the same way)
        // then finds its input rows in the same core's cache.
        // Panel-major also needs W to be worth keeping cached: when all of W fits in L1 / L2 anyway (small K x N),
        // row-major order writes C sequentially instead of in column slices of every row.
        args.PanelMajor = (long)m * k * sizeof(float) <= (1 << 20) && (long)w.Panels * k * NR * sizeof(float) > (256 << 10) &&
                          !(threads > 1 && flops >= (1 << 17) && args.RowBlocks >= threads * 4L);
        if (threads <= 1 || flops < (1 << 17) || totalTiles == 1)
        {
            RunTiles(in args, 0, totalTiles);
            return;
        }
        int tasks = (int)Math.Min(totalTiles, threads * 4L);
        var task = new TilesTask { A = args };
        ctx!.ExecuteRanges(tasks, totalTiles, ref task);
    }

    /// <summary>Tests: always use the wide micro-kernels.</summary>
    [ThreadStatic] internal static bool ForceWide;

    private static readonly int NarrowRows = Use512 ? 16 : 8;

    /// <summary>
    /// N ≤ 8 (one packed panel, zero padded): the wide tiles would waste most of their lanes, so rows are
    /// processed <see cref="NarrowRows"/> at a time against one 8-wide panel row per k (same per-output FMA order).
    /// </summary>
    private static void RunNarrow(int m, int n, int k, float* a, int lda, PackedMatrix w, float* c, int ldc,
        float* bias, float actMin, float actMax, CpuBackendContext? ctx, bool biasFirst)
    {
        var args = new Args { M = m, N = n, K = k, A = a, Lda = lda, W = w.Data, C = c, Ldc = ldc, Bias = bias, ActMin = actMin, ActMax = actMax, BiasFirst = biasFirst, TailWidth = w.TailWidth };
        int blocks = (m + NarrowRows - 1) / NarrowRows;
        int threads = ctx?.EffectiveNumThreads ?? 1;
        if (threads <= 1 || 2L * m * n * k < (1 << 17) || blocks == 1)
        {
            NarrowBlocks(in args, 0, blocks);
            return;
        }
        var task = new NarrowTask { A = args };
        ctx!.ExecuteRanges((int)Math.Min(blocks, threads * 4L), blocks, ref task);
    }

    private struct NarrowTask : IRangeTask
    {
        public Args A;
        public void Run(long start, long end) => NarrowBlocks(in A, start, end);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void NarrowBlocks(in Args g, long start, long end)
    {
        int nr = g.TailWidth, rowsPer = NarrowRows, n = g.N, k = g.K, lda = g.Lda;
        float* bv = stackalloc float[8];
        for (int j = 0; j < 8; j++) bv[j] = g.Bias != null ? (j < n ? g.Bias[j] : 0f) : -0f;
        var bias = Vector256.Load(bv);
        // Bias first: every chain starts at the bias and the epilogue adds -0 (the identity, also for a -0 result).
        var init = g.BiasFirst ? bias : Vector256<float>.Zero;
        if (g.BiasFirst) bias = Vector256.Create(-0f);
        var lo = Vector256.Create(g.ActMin);
        var hi = Vector256.Create(g.ActMax);
        float* tmp = stackalloc float[8];
        for (long blk = start; blk < end; blk++)
        {
            int m0 = (int)blk * rowsPer;
            int rows = Math.Min(rowsPer, g.M - m0);
            float* a0 = g.A + (long)m0 * lda;
            if (rows == 16)
            {
                Vector256<float> c0 = init, c1 = init, c2 = init, c3 = init, c4 = init, c5 = init, c6 = init, c7 = init;
                Vector256<float> c8 = init, c9 = init, c10 = init, c11 = init, c12 = init, c13 = init, c14 = init, c15 = init;
                float* b = g.W;
                // Six row pointers + la / la2 offsets: single addressing modes (see Narrow16Blocks).
                long la = lda, la2 = 2L * lda;
                float* p0 = a0, p3 = a0 + 3 * la, p6 = a0 + 6 * la, p9 = a0 + 9 * la, p12 = a0 + 12 * la, p15 = a0 + 15 * la;
                for (int kk = 0; kk < k; kk++, b += nr, p0++, p3++, p6++, p9++, p12++, p15++)
                {
                    var w = Vector256.Load(b);
                    c0 = Fma.MultiplyAdd(Vector256.Create(*p0), w, c0);
                    c1 = Fma.MultiplyAdd(Vector256.Create(p0[la]), w, c1);
                    c2 = Fma.MultiplyAdd(Vector256.Create(p0[la2]), w, c2);
                    c3 = Fma.MultiplyAdd(Vector256.Create(*p3), w, c3);
                    c4 = Fma.MultiplyAdd(Vector256.Create(p3[la]), w, c4);
                    c5 = Fma.MultiplyAdd(Vector256.Create(p3[la2]), w, c5);
                    c6 = Fma.MultiplyAdd(Vector256.Create(*p6), w, c6);
                    c7 = Fma.MultiplyAdd(Vector256.Create(p6[la]), w, c7);
                    c8 = Fma.MultiplyAdd(Vector256.Create(p6[la2]), w, c8);
                    c9 = Fma.MultiplyAdd(Vector256.Create(*p9), w, c9);
                    c10 = Fma.MultiplyAdd(Vector256.Create(p9[la]), w, c10);
                    c11 = Fma.MultiplyAdd(Vector256.Create(p9[la2]), w, c11);
                    c12 = Fma.MultiplyAdd(Vector256.Create(*p12), w, c12);
                    c13 = Fma.MultiplyAdd(Vector256.Create(p12[la]), w, c13);
                    c14 = Fma.MultiplyAdd(Vector256.Create(p12[la2]), w, c14);
                    c15 = Fma.MultiplyAdd(Vector256.Create(*p15), w, c15);
                }
                float* cr = g.C + (long)m0 * g.Ldc;
                NarrowStore(c0, bias, lo, hi, cr, n, tmp); cr += g.Ldc;
                NarrowStore(c1, bias, lo, hi, cr, n, tmp); cr += g.Ldc;
                NarrowStore(c2, bias, lo, hi, cr, n, tmp); cr += g.Ldc;
                NarrowStore(c3, bias, lo, hi, cr, n, tmp); cr += g.Ldc;
                NarrowStore(c4, bias, lo, hi, cr, n, tmp); cr += g.Ldc;
                NarrowStore(c5, bias, lo, hi, cr, n, tmp); cr += g.Ldc;
                NarrowStore(c6, bias, lo, hi, cr, n, tmp); cr += g.Ldc;
                NarrowStore(c7, bias, lo, hi, cr, n, tmp); cr += g.Ldc;
                NarrowStore(c8, bias, lo, hi, cr, n, tmp); cr += g.Ldc;
                NarrowStore(c9, bias, lo, hi, cr, n, tmp); cr += g.Ldc;
                NarrowStore(c10, bias, lo, hi, cr, n, tmp); cr += g.Ldc;
                NarrowStore(c11, bias, lo, hi, cr, n, tmp); cr += g.Ldc;
                NarrowStore(c12, bias, lo, hi, cr, n, tmp); cr += g.Ldc;
                NarrowStore(c13, bias, lo, hi, cr, n, tmp); cr += g.Ldc;
                NarrowStore(c14, bias, lo, hi, cr, n, tmp); cr += g.Ldc;
                NarrowStore(c15, bias, lo, hi, cr, n, tmp);
                continue;
            }
            // Fewer rows (or the 8-row AVX2 form): two rows at a time.
            int r = 0;
            for (; r + 2 <= rows; r += 2)
            {
                Vector256<float> c0 = init, c1 = init;
                float* b = g.W;
                float* ar = a0 + (long)r * lda;
                for (int kk = 0; kk < k; kk++, b += nr)
                {
                    var w = Vector256.Load(b);
                    c0 = Fma.MultiplyAdd(Vector256.Create(ar[kk]), w, c0);
                    c1 = Fma.MultiplyAdd(Vector256.Create(ar[lda + kk]), w, c1);
                }
                NarrowStore(c0, bias, lo, hi, g.C + (long)(m0 + r) * g.Ldc, n, tmp);
                NarrowStore(c1, bias, lo, hi, g.C + (long)(m0 + r + 1) * g.Ldc, n, tmp);
            }
            for (; r < rows; r++)
            {
                Vector256<float> c0 = init;
                float* b = g.W;
                float* ar = a0 + (long)r * lda;
                for (int kk = 0; kk < k; kk++, b += nr) c0 = Fma.MultiplyAdd(Vector256.Create(ar[kk]), Vector256.Load(b), c0);
                NarrowStore(c0, bias, lo, hi, g.C + (long)(m0 + r) * g.Ldc, n, tmp);
            }
        }
    }

    /// <summary>
    /// 8 &lt; N ≤ 16 with 32-wide panels: the wide 8 x 32 tile would leave half of every FMA unused, so 16 rows
    /// run against the first 16 lanes of the panel (same per-output FMA order as the wide tile).
    /// </summary>
    private static void RunNarrow16(int m, int n, int k, float* a, int lda, PackedMatrix w, float* c, int ldc,
        float* bias, float actMin, float actMax, CpuBackendContext? ctx, bool biasFirst)
    {
        var args = new Args { M = m, N = n, K = k, A = a, Lda = lda, W = w.Data, C = c, Ldc = ldc, Bias = bias, ActMin = actMin, ActMax = actMax, TailWidth = w.TailWidth, BiasFirst = biasFirst };
        int blocks = (m + 15) / 16;
        int threads = ctx?.EffectiveNumThreads ?? 1;
        if (threads <= 1 || 2L * m * n * k < (1 << 17) || blocks == 1)
        {
            Narrow16Blocks(in args, 0, blocks);
            return;
        }
        var task = new Narrow16Task { A = args };
        ctx!.ExecuteRanges((int)Math.Min(blocks, threads * 4L), blocks, ref task);
    }

    private struct Narrow16Task : IRangeTask
    {
        public Args A;
        public void Run(long start, long end) => Narrow16Blocks(in A, start, end);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Narrow16Blocks(in Args g, long start, long end)
    {
        int nr = g.TailWidth, n = g.N, k = g.K, lda = g.Lda;
        var mask = Vector512.LessThan(Vector512.Create(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Vector512.Create(n)).AsSingle();
        var bias = g.Bias != null ? Avx512F.MaskLoad(g.Bias, mask, Vector512<float>.Zero) : Vector512.Create(-0f);
        var init = g.BiasFirst ? bias : Vector512<float>.Zero;
        if (g.BiasFirst) bias = Vector512.Create(-0f);
        var lo = Vector512.Create(g.ActMin);
        var hi = Vector512.Create(g.ActMax);
        for (long blk = start; blk < end; blk++)
        {
            int m0 = (int)blk * 16;
            int rows = Math.Min(16, g.M - m0);
            float* a0 = g.A + (long)m0 * lda;
            float* cr = g.C + (long)m0 * g.Ldc;
            if (rows == 16)
            {
                Vector512<float> c0 = init, c1 = init, c2 = init, c3 = init, c4 = init, c5 = init, c6 = init, c7 = init;
                Vector512<float> c8 = init, c9 = init, c10 = init, c11 = init, c12 = init, c13 = init, c14 = init, c15 = init;
                float* b = g.W;
                // Rows 3j .. 3j+2 are addressed as p[0], p[la], p[la2] from six row pointers (single x86 addressing
                // modes; indexing a0 by i * lda made the JIT recompute 16 offsets per k).
                long la = lda, la2 = 2L * lda;
                float* p0 = a0, p3 = a0 + 3 * la, p6 = a0 + 6 * la, p9 = a0 + 9 * la, p12 = a0 + 12 * la, p15 = a0 + 15 * la;
                for (int kk = 0; kk < k; kk++, b += nr, p0++, p3++, p6++, p9++, p12++, p15++)
                {
                    var w = Vector512.Load(b);
                    c0 = Avx512F.FusedMultiplyAdd(Vector512.Create(*p0), w, c0);
                    c1 = Avx512F.FusedMultiplyAdd(Vector512.Create(p0[la]), w, c1);
                    c2 = Avx512F.FusedMultiplyAdd(Vector512.Create(p0[la2]), w, c2);
                    c3 = Avx512F.FusedMultiplyAdd(Vector512.Create(*p3), w, c3);
                    c4 = Avx512F.FusedMultiplyAdd(Vector512.Create(p3[la]), w, c4);
                    c5 = Avx512F.FusedMultiplyAdd(Vector512.Create(p3[la2]), w, c5);
                    c6 = Avx512F.FusedMultiplyAdd(Vector512.Create(*p6), w, c6);
                    c7 = Avx512F.FusedMultiplyAdd(Vector512.Create(p6[la]), w, c7);
                    c8 = Avx512F.FusedMultiplyAdd(Vector512.Create(p6[la2]), w, c8);
                    c9 = Avx512F.FusedMultiplyAdd(Vector512.Create(*p9), w, c9);
                    c10 = Avx512F.FusedMultiplyAdd(Vector512.Create(p9[la]), w, c10);
                    c11 = Avx512F.FusedMultiplyAdd(Vector512.Create(p9[la2]), w, c11);
                    c12 = Avx512F.FusedMultiplyAdd(Vector512.Create(*p12), w, c12);
                    c13 = Avx512F.FusedMultiplyAdd(Vector512.Create(p12[la]), w, c13);
                    c14 = Avx512F.FusedMultiplyAdd(Vector512.Create(p12[la2]), w, c14);
                    c15 = Avx512F.FusedMultiplyAdd(Vector512.Create(*p15), w, c15);
                }
                long ld = g.Ldc;
                Narrow16Store(c0, bias, lo, hi, cr, mask); Narrow16Store(c1, bias, lo, hi, cr + ld, mask);
                Narrow16Store(c2, bias, lo, hi, cr + 2 * ld, mask); Narrow16Store(c3, bias, lo, hi, cr + 3 * ld, mask);
                Narrow16Store(c4, bias, lo, hi, cr + 4 * ld, mask); Narrow16Store(c5, bias, lo, hi, cr + 5 * ld, mask);
                Narrow16Store(c6, bias, lo, hi, cr + 6 * ld, mask); Narrow16Store(c7, bias, lo, hi, cr + 7 * ld, mask);
                Narrow16Store(c8, bias, lo, hi, cr + 8 * ld, mask); Narrow16Store(c9, bias, lo, hi, cr + 9 * ld, mask);
                Narrow16Store(c10, bias, lo, hi, cr + 10 * ld, mask); Narrow16Store(c11, bias, lo, hi, cr + 11 * ld, mask);
                Narrow16Store(c12, bias, lo, hi, cr + 12 * ld, mask); Narrow16Store(c13, bias, lo, hi, cr + 13 * ld, mask);
                Narrow16Store(c14, bias, lo, hi, cr + 14 * ld, mask); Narrow16Store(c15, bias, lo, hi, cr + 15 * ld, mask);
                continue;
            }
            for (int r = 0; r < rows; r++)
            {
                var c0 = init;
                float* b = g.W;
                float* ar = a0 + (long)r * lda;
                for (int kk = 0; kk < k; kk++, b += nr) c0 = Avx512F.FusedMultiplyAdd(Vector512.Create(ar[kk]), Vector512.Load(b), c0);
                Narrow16Store(c0, bias, lo, hi, cr + (long)r * g.Ldc, mask);
            }
        }
    }

    /// <summary>acc + bias, clamped like the wide epilogue (bias add, then activation clamp), masked to N columns.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Narrow16Store(Vector512<float> acc, Vector512<float> bias, Vector512<float> lo, Vector512<float> hi, float* dst,
        Vector512<float> mask)
    {
        var v = acc + bias;
        v = Vector512.ConditionalSelect(Vector512.LessThan(v, lo), lo, v);
        v = Vector512.ConditionalSelect(Vector512.LessThan(hi, v), hi, v);
        Avx512F.MaskStore(dst, mask, v);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void NarrowStore(Vector256<float> acc, Vector256<float> bias, Vector256<float> lo, Vector256<float> hi, float* dst, int n,
        float* tmp)
    {
        var v = acc + bias;
        v = Vector256.ConditionalSelect(Vector256.LessThan(v, lo), lo, v);
        v = Vector256.ConditionalSelect(Vector256.LessThan(hi, v), hi, v);
        if (n == 8) { v.Store(dst); return; }
        // vmaskmovps: lanes j < n.
        Avx.MaskStore(dst, Vector256.LessThan(Vector256.Create(0, 1, 2, 3, 4, 5, 6, 7), Vector256.Create(n)).AsSingle(), v);
    }

    /// <summary>
    /// Several same-shaped GEMMs C_b = A_b · W_{pack(b)} (no bias, no clamp) in one parallel dispatch over (batch, tile),
    /// with the tile order Run would use for one of them. False when Run would take a narrow-N path (the caller then
    /// loops over Run).
    /// </summary>
    public static bool RunBatched(int batches, int m, int n, int k, float** a, int lda, PackedMatrix[] packs, int* packOf,
        float* c, long cStride, int ldc, CpuBackendContext ctx)
    {
        if (m == 0 || n == 0 || batches == 0) return true;
        var w0 = packs[packOf[0]];
        if ((n <= 8 && w0.TailWidth == 8 && Fma.IsSupported) || (n <= 16 && Use512 && w0.TailWidth == 16)) return false;
        if (w0.Xnn != XnnGemmKind.None && (UsesC4(w0.Xnn, n) || ArmGemmOrder(w0.Xnn, m, n) != ArmOrder.Chain)) return false;
        using var ftz = w0.Xnn != XnnGemmKind.None ? XnnFpu.Enter() : default;
        var task = new BatchedTilesTask { A = a, PackOf = packOf, Packs = packs, C = c, CStride = cStride };
        var args = new Args
        {
            M = m, N = n, K = k, Lda = lda, Ldc = ldc, ActMin = float.NegativeInfinity, ActMax = float.PositiveInfinity,
            Panels = w0.Panels, RowBlocks = (m + MR - 1) / MR, TailWidth = w0.TailWidth,
            XnnSse = w0.Xnn != XnnGemmKind.None && Sse.IsSupported && !Avx.IsSupported,
        };
        long packedBytes = (long)w0.Panels * k * NR * sizeof(float);
        args.PanelMajor = packedBytes > (256 << 10);
        task.Args = args;
        task.TilesPerBatch = (long)args.RowBlocks * args.Panels;
        long total = task.TilesPerBatch * batches;
        int threads = ctx.EffectiveNumThreads;
        if (threads <= 1) task.Run(0, total);
        // Many small tasks: the tiles of large batched products are cheap, and finer ranges balance uneven cores.
        else ctx.ExecuteRanges((int)Math.Min(total, threads * 16L), total, ref task);
        return true;
    }

    private struct BatchedTilesTask : IRangeTask
    {
        public Args Args;
        public float** A;
        public int* PackOf;
        public PackedMatrix[] Packs;
        public float* C;
        public long CStride, TilesPerBatch;
        public void Run(long start, long end)
        {
            while (start < end)
            {
                long b = start / TilesPerBatch, t0 = start % TilesPerBatch;
                long t1 = Math.Min(TilesPerBatch, t0 + (end - start));
                var g = Args;
                g.A = A[b];
                g.W = Packs[PackOf[b]].Data;
                g.C = C + b * CStride;
                RunTiles(in g, t0, t1);
                start += t1 - t0;
            }
        }
    }

    private struct TilesTask : IRangeTask
    {
        public Args A;
        public void Run(long start, long end) => RunTiles(in A, start, end);
    }

    private struct Args
    {
        public int M, N, K, Lda, Ldc, Panels, RowBlocks, TailWidth;
        public float* A, W, C, Bias;
        public float ActMin, ActMax;
        public bool PanelMajor, BiasFirst;
        /// <summary>XNNPACK's sse kernels' clamp order (x86 without AVX, default mode).</summary>
        public bool XnnSse;
    }

    /// <summary>Prefetch distance of the partial-row kernels, in floats of the packed panel (16 k steps).</summary>
    private const int EdgePrefetch = 512;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunTiles(in Args g, long start, long end)
    {
        int nr = NR, mr = MR;
        int m = g.M, n = g.N, k = g.K, lda = g.Lda, ldc = g.Ldc;
        float* a = g.A, w = g.W, c = g.C, bias = g.Bias;
        float actMin = g.ActMin, actMax = g.ActMax;
        bool bf = g.BiasFirst;
        for (long i = start; i < end; i++)
        {
            int rb, p;
            if (g.PanelMajor) { p = (int)(i / g.RowBlocks); rb = (int)(i % g.RowBlocks); }
            else { rb = (int)(i / g.Panels); p = (int)(i % g.Panels); }
            int m0 = rb * mr;
            int rows = Math.Min(mr, m - m0);
            int n0 = p * nr;
            int cols = Math.Min(nr, n - n0);
            float* bp = w + (long)p * k * nr;
            float* ap = a + (long)m0 * lda;
            float* cp = c + (long)m0 * ldc + n0;
            float* biasP = bias != null ? bias + n0 : null;
            if (Use512)
            {
                if (p == g.Panels - 1 && g.TailWidth == 16) Kernel8x16(rows, k, ap, lda, bp, cp, ldc, biasP, actMin, actMax, cols, bf);
                else if (rows == mr) Kernel8x32(k, ap, lda, bp, cp, ldc, biasP, actMin, actMax, cols, bf);
                else EdgeRows512(rows, cols, k, ap, lda, bp, cp, ldc, biasP, actMin, actMax, bf);
            }
            else if (rows == mr && cols == nr)
            {
                Kernel6(k, ap, lda, bp, cp, ldc, biasP, actMin, actMax, bf, g.XnnSse);
            }
            else if (cols == nr && rows > 1)
            {
                // Two to four rows at a time; a single row (alone or left over) stays on KernelEdge, where repeating it
                // would only add work to the weight stream.
                int r = 0;
                for (; rows - r >= 2; r += 4)
                    Edge4V(Math.Min(4, rows - r), k, ap + (long)r * lda, lda, bp, cp + (long)r * ldc, ldc, biasP, actMin, actMax, bf,
                        g.XnnSse);
                if (r < rows)
                    KernelEdge(rows - r, cols, k, ap + (long)r * lda, lda, bp, cp + (long)r * ldc, ldc, biasP, actMin, actMax, bf, g.XnnSse);
            }
            else
            {
                KernelEdge(rows, cols, k, ap, lda, bp, cp, ldc, biasP, actMin, actMax, bf, g.XnnSse);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Clamp(Vector512<float> x, Vector512<float> lo, Vector512<float> hi) =>
        // std::min(std::max(x, lo), hi): vmaxps(lo, x) returns x unless lo > x (NaN x passes through), vminps(hi, x)
        // returns x unless hi < x.
        Avx512F.Min(hi, Avx512F.Max(lo, x));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<float> Clamp(Vector<float> x, Vector<float> lo, Vector<float> hi, bool sse)
    {
        if (sse)
        {
            // XNNPACK's sse gemm / igemm: minps(acc, max) then maxps(acc, min) (NaN -> max; -0 -> +0 for min = 0).
            x = Vector.ConditionalSelect(Vector.LessThan(x, hi), x, hi);
            return Vector.ConditionalSelect(Vector.GreaterThan(x, lo), x, lo);
        }
        // std::min(std::max(x, lo), hi) with std:: semantics (= the avx kernels' vmaxps(min, acc), vminps(max, ·)).
        x = Vector.ConditionalSelect(Vector.LessThan(x, lo), lo, x);
        return Vector.ConditionalSelect(Vector.LessThan(hi, x), hi, x);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Clamp(float x, float lo, float hi, bool sse)
    {
        if (sse)
        {
            x = x < hi ? x : hi;
            return x > lo ? x : lo;
        }
        x = x < lo ? lo : x;
        return hi < x ? hi : x;
    }

    private static Vector512<float> LaneIndex { [MethodImpl(MethodImplOptions.AggressiveInlining)] get => Vector512.Create(0f, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Kernel8x32(int k, float* a, int lda, float* b, float* c, int ldc, float* bias, float actMin, float actMax, int cols,
        bool biasFirst)
    {
        Vector512<float> i0 = default, i1 = default;
        if (biasFirst)
        {
            if (cols < 32)
            {
                i0 = System.Runtime.Intrinsics.X86.Avx512F.MaskLoad(bias, Vector512.LessThan(LaneIndex, Vector512.Create((float)cols)), Vector512<float>.Zero);
                i1 = System.Runtime.Intrinsics.X86.Avx512F.MaskLoad(bias + 16, Vector512.LessThan(LaneIndex, Vector512.Create((float)(cols - 16))), Vector512<float>.Zero);
            }
            else { i0 = Vector512.Load(bias); i1 = Vector512.Load(bias + 16); }
            bias = null;
        }
        Vector512<float> c00 = i0, c01 = i1, c10 = i0, c11 = i1, c20 = i0, c21 = i1, c30 = i0, c31 = i1;
        Vector512<float> c40 = i0, c41 = i1, c50 = i0, c51 = i1, c60 = i0, c61 = i1, c70 = i0, c71 = i1;
        float* a0 = a, a1 = a + lda, a2 = a + 2 * lda, a3 = a + 3 * lda;
        float* a4 = a + 4 * lda, a5 = a + 5 * lda, a6 = a + 6 * lda, a7 = a + 7 * lda;
        for (int kk = 0; kk < k; kk++)
        {
            var b0 = Vector512.Load(b);
            var b1 = Vector512.Load(b + 16);
            b += 32;
            var av = Vector512.Create(a0[kk]); c00 = Vector512.FusedMultiplyAdd(av, b0, c00); c01 = Vector512.FusedMultiplyAdd(av, b1, c01);
            av = Vector512.Create(a1[kk]); c10 = Vector512.FusedMultiplyAdd(av, b0, c10); c11 = Vector512.FusedMultiplyAdd(av, b1, c11);
            av = Vector512.Create(a2[kk]); c20 = Vector512.FusedMultiplyAdd(av, b0, c20); c21 = Vector512.FusedMultiplyAdd(av, b1, c21);
            av = Vector512.Create(a3[kk]); c30 = Vector512.FusedMultiplyAdd(av, b0, c30); c31 = Vector512.FusedMultiplyAdd(av, b1, c31);
            av = Vector512.Create(a4[kk]); c40 = Vector512.FusedMultiplyAdd(av, b0, c40); c41 = Vector512.FusedMultiplyAdd(av, b1, c41);
            av = Vector512.Create(a5[kk]); c50 = Vector512.FusedMultiplyAdd(av, b0, c50); c51 = Vector512.FusedMultiplyAdd(av, b1, c51);
            av = Vector512.Create(a6[kk]); c60 = Vector512.FusedMultiplyAdd(av, b0, c60); c61 = Vector512.FusedMultiplyAdd(av, b1, c61);
            av = Vector512.Create(a7[kk]); c70 = Vector512.FusedMultiplyAdd(av, b0, c70); c71 = Vector512.FusedMultiplyAdd(av, b1, c71);
        }
        var lo = Vector512.Create(actMin);
        var hi = Vector512.Create(actMax);
        if (cols < 32)
        {
            // Partial panel: masked bias loads and masked stores (packed W is zero padded).
            var m0 = Vector512.LessThan(LaneIndex, Vector512.Create((float)cols));
            var m1 = Vector512.LessThan(LaneIndex, Vector512.Create((float)(cols - 16)));
            // No bias (or bias first): add -0, the identity (it keeps a -0 result, unlike +0).
            Vector512<float> pb0 = Vector512.Create(-0f), pb1 = pb0;
            if (bias != null)
            {
                pb0 = System.Runtime.Intrinsics.X86.Avx512F.MaskLoad(bias, m0, Vector512<float>.Zero);
                pb1 = System.Runtime.Intrinsics.X86.Avx512F.MaskLoad(bias + 16, m1, Vector512<float>.Zero);
            }
            StoreMasked(c, c00, c01, pb0, pb1, lo, hi, m0, m1); c += ldc;
            StoreMasked(c, c10, c11, pb0, pb1, lo, hi, m0, m1); c += ldc;
            StoreMasked(c, c20, c21, pb0, pb1, lo, hi, m0, m1); c += ldc;
            StoreMasked(c, c30, c31, pb0, pb1, lo, hi, m0, m1); c += ldc;
            StoreMasked(c, c40, c41, pb0, pb1, lo, hi, m0, m1); c += ldc;
            StoreMasked(c, c50, c51, pb0, pb1, lo, hi, m0, m1); c += ldc;
            StoreMasked(c, c60, c61, pb0, pb1, lo, hi, m0, m1); c += ldc;
            StoreMasked(c, c70, c71, pb0, pb1, lo, hi, m0, m1);
            return;
        }
        if (bias == null)
        {
            // Bias first (or none): the epilogue's + -0 is the identity (accumulators are never subnormal under FTZ, and
            // without FTZ there is no DAZ either), so it is skipped.
            Clamp(c00, lo, hi).Store(c); Clamp(c01, lo, hi).Store(c + 16); c += ldc;
            Clamp(c10, lo, hi).Store(c); Clamp(c11, lo, hi).Store(c + 16); c += ldc;
            Clamp(c20, lo, hi).Store(c); Clamp(c21, lo, hi).Store(c + 16); c += ldc;
            Clamp(c30, lo, hi).Store(c); Clamp(c31, lo, hi).Store(c + 16); c += ldc;
            Clamp(c40, lo, hi).Store(c); Clamp(c41, lo, hi).Store(c + 16); c += ldc;
            Clamp(c50, lo, hi).Store(c); Clamp(c51, lo, hi).Store(c + 16); c += ldc;
            Clamp(c60, lo, hi).Store(c); Clamp(c61, lo, hi).Store(c + 16); c += ldc;
            Clamp(c70, lo, hi).Store(c); Clamp(c71, lo, hi).Store(c + 16);
            return;
        }
        var bias0 = Vector512.Load(bias);
        var bias1 = Vector512.Load(bias + 16);
        Clamp(c00 + bias0, lo, hi).Store(c); Clamp(c01 + bias1, lo, hi).Store(c + 16); c += ldc;
        Clamp(c10 + bias0, lo, hi).Store(c); Clamp(c11 + bias1, lo, hi).Store(c + 16); c += ldc;
        Clamp(c20 + bias0, lo, hi).Store(c); Clamp(c21 + bias1, lo, hi).Store(c + 16); c += ldc;
        Clamp(c30 + bias0, lo, hi).Store(c); Clamp(c31 + bias1, lo, hi).Store(c + 16); c += ldc;
        Clamp(c40 + bias0, lo, hi).Store(c); Clamp(c41 + bias1, lo, hi).Store(c + 16); c += ldc;
        Clamp(c50 + bias0, lo, hi).Store(c); Clamp(c51 + bias1, lo, hi).Store(c + 16); c += ldc;
        Clamp(c60 + bias0, lo, hi).Store(c); Clamp(c61 + bias1, lo, hi).Store(c + 16); c += ldc;
        Clamp(c70 + bias0, lo, hi).Store(c); Clamp(c71 + bias1, lo, hi).Store(c + 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreMasked(float* c, Vector512<float> v0, Vector512<float> v1, Vector512<float> b0, Vector512<float> b1,
        Vector512<float> lo, Vector512<float> hi, Vector512<float> m0, Vector512<float> m1)
    {
        System.Runtime.Intrinsics.X86.Avx512F.MaskStore(c, m0, Clamp(v0 + b0, lo, hi));
        System.Runtime.Intrinsics.X86.Avx512F.MaskStore(c + 16, m1, Clamp(v1 + b1, lo, hi));
    }

    /// <summary>
    /// The 16-wide tail panel: up to 8 rows x <paramref name="cols"/> (&lt;= 16) columns, one accumulator per row (same
    /// per-output FMA order and epilogue as the 32-wide tile).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Kernel8x16(int rows, int k, float* a, int lda, float* b, float* c, int ldc, float* bias, float actMin, float actMax,
        int cols, bool biasFirst)
    {
        var mask = Vector512.LessThan(LaneIndex, Vector512.Create((float)cols));
        var pb = bias != null ? System.Runtime.Intrinsics.X86.Avx512F.MaskLoad(bias, mask, Vector512<float>.Zero) : Vector512.Create(-0f);
        var init = biasFirst ? pb : Vector512<float>.Zero;
        if (biasFirst) pb = Vector512.Create(-0f);
        var lo = Vector512.Create(actMin);
        var hi = Vector512.Create(actMax);
        if (rows == 8)
        {
            Vector512<float> c0 = init, c1 = init, c2 = init, c3 = init, c4 = init, c5 = init, c6 = init, c7 = init;
            long la = lda, la2 = 2L * lda;
            float* p0 = a, p3 = a + 3 * la, p6 = a + 6 * la;
            for (int kk = 0; kk < k; kk++, b += 16, p0++, p3++, p6++)
            {
                var w = Vector512.Load(b);
                c0 = Vector512.FusedMultiplyAdd(Vector512.Create(*p0), w, c0);
                c1 = Vector512.FusedMultiplyAdd(Vector512.Create(p0[la]), w, c1);
                c2 = Vector512.FusedMultiplyAdd(Vector512.Create(p0[la2]), w, c2);
                c3 = Vector512.FusedMultiplyAdd(Vector512.Create(*p3), w, c3);
                c4 = Vector512.FusedMultiplyAdd(Vector512.Create(p3[la]), w, c4);
                c5 = Vector512.FusedMultiplyAdd(Vector512.Create(p3[la2]), w, c5);
                c6 = Vector512.FusedMultiplyAdd(Vector512.Create(*p6), w, c6);
                c7 = Vector512.FusedMultiplyAdd(Vector512.Create(p6[la]), w, c7);
            }
            long lc = ldc;
            Narrow16Store(c0, pb, lo, hi, c, mask); Narrow16Store(c1, pb, lo, hi, c + lc, mask);
            Narrow16Store(c2, pb, lo, hi, c + 2 * lc, mask); Narrow16Store(c3, pb, lo, hi, c + 3 * lc, mask);
            Narrow16Store(c4, pb, lo, hi, c + 4 * lc, mask); Narrow16Store(c5, pb, lo, hi, c + 5 * lc, mask);
            Narrow16Store(c6, pb, lo, hi, c + 6 * lc, mask); Narrow16Store(c7, pb, lo, hi, c + 7 * lc, mask);
            return;
        }
        EdgeRows16(rows, k, a, lda, b, c, ldc, init, pb, lo, hi, mask);
    }

    /// <summary>Fewer than 8 rows of the 16-wide tail panel (<see cref="Kernel8x16"/>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void EdgeRows16(int rows, int k, float* a, int lda, float* b, float* c, int ldc, Vector512<float> init,
        Vector512<float> pb, Vector512<float> lo, Vector512<float> hi, Vector512<float> mask)
    {
        // Fewer than 8 rows: the missing rows repeat the last one and are not stored (one row's chain alone would be
        // bound by the FMA latency; eight take the same time).
        Vector512<float> c0 = init, c1 = init, c2 = init, c3 = init, c4 = init, c5 = init, c6 = init, c7 = init;
        long la = lda;
        float* p0 = a, p1 = a + Math.Min(1, rows - 1) * la, p2 = a + Math.Min(2, rows - 1) * la, p3 = a + Math.Min(3, rows - 1) * la;
        float* p4 = a + Math.Min(4, rows - 1) * la, p5 = a + Math.Min(5, rows - 1) * la, p6 = a + Math.Min(6, rows - 1) * la;
        float* p7 = a + Math.Min(7, rows - 1) * la;
        for (long kk = 0; kk < k; kk++, b += 16)
        {
            var w = Vector512.Load(b);
            c0 = Vector512.FusedMultiplyAdd(Vector512.Create(p0[kk]), w, c0);
            c1 = Vector512.FusedMultiplyAdd(Vector512.Create(p1[kk]), w, c1);
            c2 = Vector512.FusedMultiplyAdd(Vector512.Create(p2[kk]), w, c2);
            c3 = Vector512.FusedMultiplyAdd(Vector512.Create(p3[kk]), w, c3);
            c4 = Vector512.FusedMultiplyAdd(Vector512.Create(p4[kk]), w, c4);
            c5 = Vector512.FusedMultiplyAdd(Vector512.Create(p5[kk]), w, c5);
            c6 = Vector512.FusedMultiplyAdd(Vector512.Create(p6[kk]), w, c6);
            c7 = Vector512.FusedMultiplyAdd(Vector512.Create(p7[kk]), w, c7);
        }
        long lc = ldc;
        Narrow16Store(c0, pb, lo, hi, c, mask);
        if (rows > 1) Narrow16Store(c1, pb, lo, hi, c + lc, mask);
        if (rows > 2) Narrow16Store(c2, pb, lo, hi, c + 2 * lc, mask);
        if (rows > 3) Narrow16Store(c3, pb, lo, hi, c + 3 * lc, mask);
        if (rows > 4) Narrow16Store(c4, pb, lo, hi, c + 4 * lc, mask);
        if (rows > 5) Narrow16Store(c5, pb, lo, hi, c + 5 * lc, mask);
        if (rows > 6) Narrow16Store(c6, pb, lo, hi, c + 6 * lc, mask);
        if (rows > 7) Narrow16Store(c7, pb, lo, hi, c + 7 * lc, mask);
    }

    /// <summary>
    /// Fewer than MR rows (AVX-512) of one 32-wide panel (<paramref name="cols"/> ≤ 32 columns stored): four rows at a
    /// time, a last group of one to three repeating its last row (not stored), so every pass over the panel has eight
    /// independent chains (one row alone is bound by the FMA latency) and the panel is read as one stream. Same
    /// per-output FMA order and epilogue as <see cref="Kernel8x32"/>.
    /// </summary>
    private static void EdgeRows512(int rows, int cols, int k, float* a, int lda, float* b, float* c, int ldc, float* bias,
        float actMin, float actMax, bool biasFirst)
    {
        for (int r = 0; r < rows; r += 4)
            Edge4x32(Math.Min(4, rows - r), k, a + (long)r * lda, lda, b, c + (long)r * ldc, ldc, bias, actMin, actMax, cols, biasFirst);
    }

    /// <summary>The chain start and epilogue bias of a 32-column slice (see <see cref="Kernel8x32"/>), and its store masks.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void EdgeInit(float* bias, int cols, bool biasFirst, out Vector512<float> i0, out Vector512<float> i1,
        out Vector512<float> pb0, out Vector512<float> pb1, out Vector512<float> m0, out Vector512<float> m1)
    {
        m0 = Vector512.LessThan(LaneIndex, Vector512.Create((float)cols));
        m1 = Vector512.LessThan(LaneIndex, Vector512.Create((float)(cols - 16)));
        pb0 = Vector512.Create(-0f); pb1 = pb0;
        if (bias != null)
        {
            pb0 = Avx512F.MaskLoad(bias, m0, Vector512<float>.Zero);
            pb1 = Avx512F.MaskLoad(bias + 16, m1, Vector512<float>.Zero);
        }
        i0 = default; i1 = default;
        if (biasFirst) { i0 = pb0; i1 = pb1; pb0 = Vector512.Create(-0f); pb1 = pb0; }
    }

    /// <summary>One to four rows x one 32-wide panel; missing rows repeat the last one and are not stored.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Edge4x32(int rows, int k, float* a, int lda, float* b, float* c, int ldc, float* bias, float actMin, float actMax,
        int cols, bool biasFirst)
    {
        EdgeInit(bias, cols, biasFirst, out var i0, out var i1, out var pb0, out var pb1, out var m0, out var m1);
        Vector512<float> c00 = i0, c01 = i1, c10 = i0, c11 = i1, c20 = i0, c21 = i1, c30 = i0, c31 = i1;
        float* a0 = a, a1 = a + Math.Min(1, rows - 1) * (long)lda, a2 = a + Math.Min(2, rows - 1) * (long)lda, a3 = a + Math.Min(3, rows - 1) * (long)lda;
        for (int kk = 0; kk < k; kk++, b += 32)
        {
            // Few rows: little compute per line of the packed panel, which then streams from memory; prefetch it.
            Sse.Prefetch0(b + EdgePrefetch);
            Sse.Prefetch0(b + EdgePrefetch + 16);
            var b0 = Vector512.Load(b);
            var b1 = Vector512.Load(b + 16);
            var av = Vector512.Create(a0[kk]); c00 = Vector512.FusedMultiplyAdd(av, b0, c00); c01 = Vector512.FusedMultiplyAdd(av, b1, c01);
            av = Vector512.Create(a1[kk]); c10 = Vector512.FusedMultiplyAdd(av, b0, c10); c11 = Vector512.FusedMultiplyAdd(av, b1, c11);
            av = Vector512.Create(a2[kk]); c20 = Vector512.FusedMultiplyAdd(av, b0, c20); c21 = Vector512.FusedMultiplyAdd(av, b1, c21);
            av = Vector512.Create(a3[kk]); c30 = Vector512.FusedMultiplyAdd(av, b0, c30); c31 = Vector512.FusedMultiplyAdd(av, b1, c31);
        }
        var lo = Vector512.Create(actMin);
        var hi = Vector512.Create(actMax);
        StoreMasked(c, c00, c01, pb0, pb1, lo, hi, m0, m1);
        if (rows > 1) StoreMasked(c + ldc, c10, c11, pb0, pb1, lo, hi, m0, m1);
        if (rows > 2) StoreMasked(c + 2L * ldc, c20, c21, pb0, pb1, lo, hi, m0, m1);
        if (rows > 3) StoreMasked(c + 3L * ldc, c30, c31, pb0, pb1, lo, hi, m0, m1);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Kernel6(int k, float* a, int lda, float* b, float* c, int ldc, float* bias, float actMin, float actMax,
        bool biasFirst, bool sse)
    {
        int vl = Vector<float>.Count;
        Vector<float> i0 = default, i1 = default;
        if (biasFirst)
        {
            i0 = Unsafe.ReadUnaligned<Vector<float>>(bias);
            i1 = Unsafe.ReadUnaligned<Vector<float>>(bias + vl);
            bias = null;
        }
        Vector<float> c00 = i0, c01 = i1, c10 = i0, c11 = i1, c20 = i0, c21 = i1;
        Vector<float> c30 = i0, c31 = i1, c40 = i0, c41 = i1, c50 = i0, c51 = i1;
        float* a0 = a, a1 = a + lda, a2 = a + 2 * lda, a3 = a + 3 * lda, a4 = a + 4 * lda, a5 = a + 5 * lda;
        int nr = 2 * vl;
        for (int kk = 0; kk < k; kk++)
        {
            var b0 = Unsafe.ReadUnaligned<Vector<float>>(b);
            var b1 = Unsafe.ReadUnaligned<Vector<float>>(b + vl);
            b += nr;
            var av = new Vector<float>(a0[kk]);
            c00 = Vector.MultiplyAddEstimate(av, b0, c00); c01 = Vector.MultiplyAddEstimate(av, b1, c01);
            av = new Vector<float>(a1[kk]);
            c10 = Vector.MultiplyAddEstimate(av, b0, c10); c11 = Vector.MultiplyAddEstimate(av, b1, c11);
            av = new Vector<float>(a2[kk]);
            c20 = Vector.MultiplyAddEstimate(av, b0, c20); c21 = Vector.MultiplyAddEstimate(av, b1, c21);
            av = new Vector<float>(a3[kk]);
            c30 = Vector.MultiplyAddEstimate(av, b0, c30); c31 = Vector.MultiplyAddEstimate(av, b1, c31);
            av = new Vector<float>(a4[kk]);
            c40 = Vector.MultiplyAddEstimate(av, b0, c40); c41 = Vector.MultiplyAddEstimate(av, b1, c41);
            av = new Vector<float>(a5[kk]);
            c50 = Vector.MultiplyAddEstimate(av, b0, c50); c51 = Vector.MultiplyAddEstimate(av, b1, c51);
        }
        var lo = new Vector<float>(actMin);
        var hi = new Vector<float>(actMax);
        if (bias == null)
        {
            // Bias first (or none): the epilogue's + -0 is the identity (see Kernel8x32), so it is skipped.
            StoreNoBias(c, c00, c01, lo, hi, vl, sse);
            StoreNoBias(c + ldc, c10, c11, lo, hi, vl, sse);
            StoreNoBias(c + 2 * ldc, c20, c21, lo, hi, vl, sse);
            StoreNoBias(c + 3 * ldc, c30, c31, lo, hi, vl, sse);
            StoreNoBias(c + 4 * ldc, c40, c41, lo, hi, vl, sse);
            StoreNoBias(c + 5 * ldc, c50, c51, lo, hi, vl, sse);
            return;
        }
        var bias0 = Unsafe.ReadUnaligned<Vector<float>>(bias);
        var bias1 = Unsafe.ReadUnaligned<Vector<float>>(bias + vl);
        Store(c, c00, c01, bias0, bias1, lo, hi, vl, sse);
        Store(c + ldc, c10, c11, bias0, bias1, lo, hi, vl, sse);
        Store(c + 2 * ldc, c20, c21, bias0, bias1, lo, hi, vl, sse);
        Store(c + 3 * ldc, c30, c31, bias0, bias1, lo, hi, vl, sse);
        Store(c + 4 * ldc, c40, c41, bias0, bias1, lo, hi, vl, sse);
        Store(c + 5 * ldc, c50, c51, bias0, bias1, lo, hi, vl, sse);
    }

    /// <summary>One to four rows of a full-width panel (the partial row block of <see cref="Kernel6"/>): the same
    /// chains and epilogue, the rows past <paramref name="rows"/> repeating the last one (computed, not stored), so
    /// eight multiply-add chains run per pass instead of two.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Edge4V(int rows, int k, float* a, int lda, float* b, float* c, int ldc, float* bias, float actMin,
        float actMax, bool biasFirst, bool sse)
    {
        int vl = Vector<float>.Count;
        Vector<float> i0 = default, i1 = default;
        if (biasFirst)
        {
            i0 = Unsafe.ReadUnaligned<Vector<float>>(bias);
            i1 = Unsafe.ReadUnaligned<Vector<float>>(bias + vl);
            bias = null;
        }
        Vector<float> c00 = i0, c01 = i1, c10 = i0, c11 = i1, c20 = i0, c21 = i1, c30 = i0, c31 = i1;
        float* a0 = a, a1 = rows > 1 ? a0 + lda : a0, a2 = rows > 2 ? a1 + lda : a1, a3 = rows > 3 ? a2 + lda : a2;
        int nr = 2 * vl;
        for (int kk = 0; kk < k; kk++)
        {
            var b0 = Unsafe.ReadUnaligned<Vector<float>>(b);
            var b1 = Unsafe.ReadUnaligned<Vector<float>>(b + vl);
            b += nr;
            var av = new Vector<float>(a0[kk]);
            c00 = Vector.MultiplyAddEstimate(av, b0, c00); c01 = Vector.MultiplyAddEstimate(av, b1, c01);
            av = new Vector<float>(a1[kk]);
            c10 = Vector.MultiplyAddEstimate(av, b0, c10); c11 = Vector.MultiplyAddEstimate(av, b1, c11);
            av = new Vector<float>(a2[kk]);
            c20 = Vector.MultiplyAddEstimate(av, b0, c20); c21 = Vector.MultiplyAddEstimate(av, b1, c21);
            av = new Vector<float>(a3[kk]);
            c30 = Vector.MultiplyAddEstimate(av, b0, c30); c31 = Vector.MultiplyAddEstimate(av, b1, c31);
        }
        var lo = new Vector<float>(actMin);
        var hi = new Vector<float>(actMax);
        if (bias == null)
        {
            StoreNoBias(c, c00, c01, lo, hi, vl, sse);
            if (rows > 1) StoreNoBias(c + ldc, c10, c11, lo, hi, vl, sse);
            if (rows > 2) StoreNoBias(c + 2 * ldc, c20, c21, lo, hi, vl, sse);
            if (rows > 3) StoreNoBias(c + 3 * ldc, c30, c31, lo, hi, vl, sse);
            return;
        }
        var bias0 = Unsafe.ReadUnaligned<Vector<float>>(bias);
        var bias1 = Unsafe.ReadUnaligned<Vector<float>>(bias + vl);
        Store(c, c00, c01, bias0, bias1, lo, hi, vl, sse);
        if (rows > 1) Store(c + ldc, c10, c11, bias0, bias1, lo, hi, vl, sse);
        if (rows > 2) Store(c + 2 * ldc, c20, c21, bias0, bias1, lo, hi, vl, sse);
        if (rows > 3) Store(c + 3 * ldc, c30, c31, bias0, bias1, lo, hi, vl, sse);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreNoBias(float* c, Vector<float> v0, Vector<float> v1, Vector<float> lo, Vector<float> hi, int vl, bool sse)
    {
        Unsafe.WriteUnaligned(c, Clamp(v0, lo, hi, sse));
        Unsafe.WriteUnaligned(c + vl, Clamp(v1, lo, hi, sse));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store(float* c, Vector<float> v0, Vector<float> v1, Vector<float> b0, Vector<float> b1,
        Vector<float> lo, Vector<float> hi, int vl, bool sse)
    {
        Unsafe.WriteUnaligned(c, Clamp(v0 + b0, lo, hi, sse));
        Unsafe.WriteUnaligned(c + vl, Clamp(v1 + b1, lo, hi, sse));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void KernelEdge(int rows, int cols, int k, float* a, int lda, float* b, float* c, int ldc,
        float* bias, float actMin, float actMax, bool biasFirst, bool sse)
    {
        int nr = NR;
        float* tmp = stackalloc float[nr];
        // Bias-first chains start from the bias, zero padded to the panel width.
        float* init = stackalloc float[nr];
        for (int j = 0; j < nr; j++) init[j] = biasFirst && j < cols ? bias[j] : 0f;
        if (biasFirst) bias = null;
        for (int r = 0; r < rows; r++)
        {
            float* ar = a + (long)r * lda;
            float* bb = b;
            if (Use512)
            {
                Vector512<float> acc0 = Vector512.Load(init), acc1 = Vector512.Load(init + 16);
                for (int kk = 0; kk < k; kk++)
                {
                    var av = Vector512.Create(ar[kk]);
                    acc0 = Vector512.FusedMultiplyAdd(av, Vector512.Load(bb), acc0);
                    acc1 = Vector512.FusedMultiplyAdd(av, Vector512.Load(bb + 16), acc1);
                    bb += nr;
                }
                acc0.Store(tmp);
                acc1.Store(tmp + 16);
            }
            else
            {
                int vl = Vector<float>.Count;
                Vector<float> acc0 = Unsafe.ReadUnaligned<Vector<float>>(init), acc1 = Unsafe.ReadUnaligned<Vector<float>>(init + vl);
                for (int kk = 0; kk < k; kk++)
                {
                    var av = new Vector<float>(ar[kk]);
                    acc0 = Vector.MultiplyAddEstimate(av, Unsafe.ReadUnaligned<Vector<float>>(bb), acc0);
                    acc1 = Vector.MultiplyAddEstimate(av, Unsafe.ReadUnaligned<Vector<float>>(bb + vl), acc1);
                    bb += nr;
                }
                Unsafe.WriteUnaligned(tmp, acc0);
                Unsafe.WriteUnaligned(tmp + vl, acc1);
            }
            float* cr = c + (long)r * ldc;
            for (int j = 0; j < cols; j++)
            {
                float v = tmp[j] + (bias != null ? bias[j] : -0f);
                cr[j] = Clamp(v, actMin, actMax, sse);
            }
        }
    }

    // ---- default mode, x86 without AVX: XNNPACK's nr2 micro-kernel ----

    /// <summary>On x86 without AVX XNNPACK's f32 GEMM config is sse_load1 4x8 (nr 8) and its nr2 config sse 4x2c4:
    /// FULLY_CONNECTED switches to nr2 when xnn_use_nr2(8, 2, N), CONV_2D when the group has fewer than 8 output
    /// channels (src/configs/gemm-config.c, operators/fully-connected-nc.c, convolution-nhwc.c).</summary>
    internal static bool UsesC4(XnnGemmKind kind, int n)
    {
        if (Avx.IsSupported || !Sse.IsSupported) return false;
        return kind switch
        {
            XnnGemmKind.FullyConnected => 8 > n || ((2 - n % 2) % 2 < (8 - n % 8) % 8 && (8 - n % 8) % 8 * 100 > n),
            XnnGemmKind.Convolution => n < 8,
            _ => false,
        };
    }

    /// <summary>
    /// xnn_f32_gemm_minmax_ukernel_4x2c4__sse / xnn_f32_igemm_minmax_ukernel_4x2c4__sse under FTZ + DAZ: per output,
    /// four partial sums over k = 4i + j (lane 0 starts at the bias), multiply then add; a convolution restarts the k
    /// loop at every tap of <see cref="PackedMatrix.TapChannels"/> channels, and the last block of a tap masks the
    /// activations where the packed weight is zero; then (l0 + l2) + (l1 + l3) and minps(·, max), maxps(·, min).
    /// </summary>
    private static void XnnC4(int m, int n, int k, float* a, int lda, PackedMatrix w, float* c, int ldc,
        float* bias, float actMin, float actMax)
    {
        int nr = NR, kc = w.TapChannels, taps = k / kc;
        float* l = stackalloc float[4];
        for (int r = 0; r < m; r++)
        {
            float* ar = a + (long)r * lda;
            for (int j = 0; j < n; j++)
            {
                int p = j / nr, pj = j % nr, pw = p == w.Panels - 1 ? w.TailWidth : nr;
                float* wp = w.Data + (long)p * k * nr + pj;
                l[0] = bias != null ? XnnDenormals.Daz(bias[j]) : 0f;
                l[1] = l[2] = l[3] = 0f;
                for (int t = 0; t < taps; t++)
                {
                    int k0 = t * kc, q = 0;
                    for (; q + 4 <= kc; q += 4)
                        for (int e = 0; e < 4; e++)
                            l[e] = XnnDenormals.Add(l[e], XnnDenormals.Mul(ar[k0 + q + e], wp[(long)(k0 + q + e) * pw]));
                    if (q < kc)
                        for (int e = 0; e < 4; e++)
                        {
                            // Lanes past the tap read zero-padded weights (and arbitrary activations, masked).
                            float wv = q + e < kc ? wp[(long)(k0 + q + e) * pw] : 0f;
                            float av = XnnDenormals.Daz(wv) == 0f ? 0f : ar[k0 + q + e];
                            l[e] = XnnDenormals.Add(l[e], XnnDenormals.Mul(av, wv));
                        }
                }
                float v = XnnDenormals.Add(XnnDenormals.Add(l[0], l[2]), XnnDenormals.Add(l[1], l[3]));
                v = v < actMax ? v : actMax;   // minps(v, max)
                c[(long)r * ldc + j] = v > actMin ? v : actMin; // maxps(v, min)
            }
        }
    }
}
