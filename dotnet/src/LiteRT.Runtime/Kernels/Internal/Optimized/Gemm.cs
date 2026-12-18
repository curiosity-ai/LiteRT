// Float GEMM used by FULLY_CONNECTED, CONV_2D (im2col) and BATCH_MATMUL.
// Port note: upstream dispatches to ruy / Eigen / XNNPACK. This is a .NET-native packed GEMM:
//   C[M,N] = A[M,K] · Wᵀ  where W is [N,K] row-major (TFLite filter layout),
// with W pre-packed into NR-wide column panels ([panel][k][NR]) and an MR×NR register-blocked
// micro-kernel using Vector<float> FMA. Bias add and activation clamp are fused in the epilogue.
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

/// <summary>W [N,K] packed into column panels of width <see cref="Gemm.NR"/>.</summary>
public sealed unsafe class PackedMatrix : IDisposable
{
    public int N { get; private set; }
    public int K { get; private set; }
    public float* Data { get; private set; }
    private long _capacity;

    public int Panels => (N + Gemm.NR - 1) / Gemm.NR;

    public void EnsureCapacity(int n, int k)
    {
        long needed = (long)((n + Gemm.NR - 1) / Gemm.NR) * k * Gemm.NR;
        if (needed > _capacity)
        {
            if (Data != null) NativeMemory.AlignedFree(Data);
            Data = (float*)NativeMemory.AlignedAlloc((nuint)(Math.Max(needed, 1) * sizeof(float)), 64);
            _capacity = needed;
        }
        N = n;
        K = k;
    }

    /// <summary>Packs W given as rows of length K with row stride <paramref name="ldw"/> (W[n,k] = w[n*ldw + k]).</summary>
    public void PackRowMajorNK(float* w, int n, int k, int ldw)
    {
        EnsureCapacity(n, k);
        int nr = Gemm.NR;
        for (int p = 0; p < Panels; p++)
        {
            float* dst = Data + (long)p * k * nr;
            int n0 = p * nr;
            int cols = Math.Min(nr, n - n0);
            for (int kk = 0; kk < k; kk++)
            {
                float* d = dst + (long)kk * nr;
                int j = 0;
                for (; j < cols; j++) d[j] = w[(long)(n0 + j) * ldw + kk];
                for (; j < nr; j++) d[j] = 0f;
            }
        }
    }

    /// <summary>Packs W given as [K,N] row-major (W[n,k] = w[k*ldw + n]).</summary>
    public void PackRowMajorKN(float* w, int n, int k, int ldw)
    {
        EnsureCapacity(n, k);
        int nr = Gemm.NR;
        for (int p = 0; p < Panels; p++)
        {
            float* dst = Data + (long)p * k * nr;
            int n0 = p * nr;
            int cols = Math.Min(nr, n - n0);
            for (int kk = 0; kk < k; kk++)
            {
                float* d = dst + (long)kk * nr;
                float* s = w + (long)kk * ldw + n0;
                int j = 0;
                for (; j < cols; j++) d[j] = s[j];
                for (; j < nr; j++) d[j] = 0f;
            }
        }
    }

    public void Dispose()
    {
        if (Data != null) NativeMemory.AlignedFree(Data);
        Data = null;
        _capacity = 0;
    }

    ~PackedMatrix() => Dispose();
}

public static unsafe class Gemm
{
    public static readonly int VL = Vector<float>.Count;
    /// <summary>Panel width: two SIMD vectors.</summary>
    public static readonly int NR = 2 * Vector<float>.Count;
    public const int MR = 6;

    /// <summary>C[m, n] = clamp(Σ_k A[m,k]·W[n,k] + bias[n], min, max).</summary>
    public static void Run(int m, int n, int k, float* a, int lda, PackedMatrix w, float* c, int ldc,
        float* bias, float actMin, float actMax, CpuBackendContext? ctx)
    {
        if (m == 0 || n == 0) return;
        int panels = w.Panels;
        int rowBlocks = (m + MR - 1) / MR;
        // Partition work over (rowBlock, panel) tiles; choose granularity to give each thread
        // a reasonable amount of work.
        long flops = 2L * m * n * k;
        int threads = ctx?.EffectiveNumThreads ?? 1;
        if (flops < 1 << 18) threads = 1;
        if (threads <= 1)
        {
            for (int rb = 0; rb < rowBlocks; rb++)
                for (int p = 0; p < panels; p++)
                    Tile(rb, p, m, n, k, a, lda, w, c, ldc, bias, actMin, actMax);
            return;
        }
        int totalTiles = rowBlocks * panels;
        int tasks = Math.Min(totalTiles, threads * 4);
        ctx!.Execute(tasks, t =>
        {
            long start = (long)totalTiles * t / tasks;
            long end = (long)totalTiles * (t + 1) / tasks;
            for (long i = start; i < end; i++)
            {
                // Iterate panels fastest within a row block so A rows stay in cache.
                int rb = (int)(i / panels), p = (int)(i % panels);
                Tile(rb, p, m, n, k, a, lda, w, c, ldc, bias, actMin, actMax);
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Tile(int rb, int p, int m, int n, int k, float* a, int lda, PackedMatrix w, float* c, int ldc,
        float* bias, float actMin, float actMax)
    {
        int nr = NR;
        int m0 = rb * MR;
        int rows = Math.Min(MR, m - m0);
        int n0 = p * nr;
        int cols = Math.Min(nr, n - n0);
        float* bp = w.Data + (long)p * k * nr;
        float* ap = a + (long)m0 * lda;
        float* cp = c + (long)m0 * ldc + n0;
        float* biasP = bias != null ? bias + n0 : null;
        if (rows == MR && cols == nr)
            Kernel6(k, ap, lda, bp, cp, ldc, biasP, actMin, actMax);
        else
            KernelEdge(rows, cols, k, ap, lda, bp, cp, ldc, biasP, actMin, actMax);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<float> Clamp(Vector<float> x, Vector<float> lo, Vector<float> hi)
    {
        // std::min(std::max(x, lo), hi) with std:: semantics.
        x = Vector.ConditionalSelect(Vector.LessThan(x, lo), lo, x);
        return Vector.ConditionalSelect(Vector.LessThan(hi, x), hi, x);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Kernel6(int k, float* a, int lda, float* b, float* c, int ldc, float* bias, float actMin, float actMax)
    {
        int vl = VL;
        Vector<float> c00 = default, c01 = default, c10 = default, c11 = default, c20 = default, c21 = default;
        Vector<float> c30 = default, c31 = default, c40 = default, c41 = default, c50 = default, c51 = default;
        float* a0 = a, a1 = a + lda, a2 = a + 2 * lda, a3 = a + 3 * lda, a4 = a + 4 * lda, a5 = a + 5 * lda;
        int nr = 2 * vl;
        for (int kk = 0; kk < k; kk++)
        {
            var b0 = Unsafe.ReadUnaligned<Vector<float>>(b);
            var b1 = Unsafe.ReadUnaligned<Vector<float>>(b + vl);
            b += nr;
            var av = new Vector<float>(a0[kk]);
            c00 = Vector.FusedMultiplyAdd(av, b0, c00); c01 = Vector.FusedMultiplyAdd(av, b1, c01);
            av = new Vector<float>(a1[kk]);
            c10 = Vector.FusedMultiplyAdd(av, b0, c10); c11 = Vector.FusedMultiplyAdd(av, b1, c11);
            av = new Vector<float>(a2[kk]);
            c20 = Vector.FusedMultiplyAdd(av, b0, c20); c21 = Vector.FusedMultiplyAdd(av, b1, c21);
            av = new Vector<float>(a3[kk]);
            c30 = Vector.FusedMultiplyAdd(av, b0, c30); c31 = Vector.FusedMultiplyAdd(av, b1, c31);
            av = new Vector<float>(a4[kk]);
            c40 = Vector.FusedMultiplyAdd(av, b0, c40); c41 = Vector.FusedMultiplyAdd(av, b1, c41);
            av = new Vector<float>(a5[kk]);
            c50 = Vector.FusedMultiplyAdd(av, b0, c50); c51 = Vector.FusedMultiplyAdd(av, b1, c51);
        }
        Vector<float> bias0 = default, bias1 = default;
        if (bias != null)
        {
            bias0 = Unsafe.ReadUnaligned<Vector<float>>(bias);
            bias1 = Unsafe.ReadUnaligned<Vector<float>>(bias + vl);
        }
        var lo = new Vector<float>(actMin);
        var hi = new Vector<float>(actMax);
        Store(c, c00, c01, bias0, bias1, lo, hi, vl);
        Store(c + ldc, c10, c11, bias0, bias1, lo, hi, vl);
        Store(c + 2 * ldc, c20, c21, bias0, bias1, lo, hi, vl);
        Store(c + 3 * ldc, c30, c31, bias0, bias1, lo, hi, vl);
        Store(c + 4 * ldc, c40, c41, bias0, bias1, lo, hi, vl);
        Store(c + 5 * ldc, c50, c51, bias0, bias1, lo, hi, vl);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store(float* c, Vector<float> v0, Vector<float> v1, Vector<float> b0, Vector<float> b1,
        Vector<float> lo, Vector<float> hi, int vl)
    {
        Unsafe.WriteUnaligned(c, Clamp(v0 + b0, lo, hi));
        Unsafe.WriteUnaligned(c + vl, Clamp(v1 + b1, lo, hi));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void KernelEdge(int rows, int cols, int k, float* a, int lda, float* b, float* c, int ldc,
        float* bias, float actMin, float actMax)
    {
        int vl = VL;
        int nr = 2 * vl;
        float* tmp = stackalloc float[nr];
        var lo = new Vector<float>(actMin);
        var hi = new Vector<float>(actMax);
        for (int r = 0; r < rows; r++)
        {
            float* ar = a + (long)r * lda;
            Vector<float> acc0 = default, acc1 = default;
            float* bb = b;
            for (int kk = 0; kk < k; kk++)
            {
                var av = new Vector<float>(ar[kk]);
                acc0 = Vector.FusedMultiplyAdd(av, Unsafe.ReadUnaligned<Vector<float>>(bb), acc0);
                acc1 = Vector.FusedMultiplyAdd(av, Unsafe.ReadUnaligned<Vector<float>>(bb + vl), acc1);
                bb += nr;
            }
            Unsafe.WriteUnaligned(tmp, acc0);
            Unsafe.WriteUnaligned(tmp + vl, acc1);
            float* cr = c + (long)r * ldc;
            for (int j = 0; j < cols; j++)
            {
                float v = tmp[j] + (bias != null ? bias[j] : 0f);
                cr[j] = KernelUtil.ActivationFunctionWithMinMax(v, actMin, actMax);
            }
        }
    }
}
