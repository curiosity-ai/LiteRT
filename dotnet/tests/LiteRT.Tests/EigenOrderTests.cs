// EigenGemm (cpu_backend_gemm's Eigen GEMV / GEMM order), EigenMath.TanhAssign (ptanh_float) and
// RnnUtil.NeonMatVecAccumulate are vectorized / threaded; these tests check them bit for bit against scalar
// transcriptions of the upstream functions on every SIMD tier, single and multi-threaded.
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using LiteRT.Runtime.Kernels.Ops;
using Xunit;

namespace LiteRT.Tests;

public unsafe class EigenOrderTests
{
    private static float[] Random(Random r, int n, float scale = 1f)
    {
        var v = new float[n];
        for (int i = 0; i < n; i++) v[i] = (float)(r.NextDouble() * 2 - 1) * scale;
        return v;
    }

    private static float ScalarPredux(float a0, float a1, float a2, float a3) => (a0 + a2) + (a1 + a3);

    /// <summary>general_matrix_vector_product&lt;RowMajor&gt; row on SSE, scalar: four lane sums, predux, tail.</summary>
    private static float GemvRow(float[] a, int ao, float[] b, int bo, int k)
    {
        float l0 = 0, l1 = 0, l2 = 0, l3 = 0;
        int full = k / 4 * 4;
        for (int j = 0; j < full; j += 4)
        {
            l0 = a[ao + j] * b[bo + j] + l0;
            l1 = a[ao + j + 1] * b[bo + j + 1] + l1;
            l2 = a[ao + j + 2] * b[bo + j + 2] + l2;
            l3 = a[ao + j + 3] * b[bo + j + 3] + l3;
        }
        float cc = ScalarPredux(l0, l1, l2, l3);
        for (int j = full; j < k; j++) cc += a[ao + j] * b[bo + j];
        return 0f + cc;
    }

    /// <summary>redux_impl&lt;LinearVectorizedTraversal&gt; of the products, scalar.</summary>
    private static float Redux(float[] a, int ao, float[] b, int bo, int k)
    {
        float X(int i) => a[ao + i] * b[bo + i];
        if (k < 4)
        {
            float s = X(0);
            for (int i = 1; i < k; i++) s += X(i);
            return s;
        }
        int aligned = k / 4 * 4, aligned2 = k / 8 * 8;
        var p0 = new float[4];
        for (int l = 0; l < 4; l++) p0[l] = X(l);
        if (aligned > 4)
        {
            var p1 = new float[4];
            for (int l = 0; l < 4; l++) p1[l] = X(4 + l);
            for (int i = 8; i < aligned2; i += 8)
                for (int l = 0; l < 4; l++) { p0[l] += X(i + l); p1[l] += X(i + 4 + l); }
            for (int l = 0; l < 4; l++) p0[l] += p1[l];
            if (aligned > aligned2) for (int l = 0; l < 4; l++) p0[l] += X(aligned2 + l);
        }
        float res = ScalarPredux(p0[0], p0[1], p0[2], p0[3]);
        for (int i = aligned; i < k; i++) res += X(i);
        return res;
    }

    /// <summary>gebp_kernel (mr 8, nr 4, SSE without FMA) per output, scalar.</summary>
    private static float Gebp(float[] lhs, float[] rhs, int i, int j, int m, int k, int n)
    {
        int kc = EigenGemm.DepthBlock(k, m, n);
        int pmc2 = m / 8 * 8, pmc1 = pmc2 + (m - pmc2) / 4 * 4, cols4 = n / 4 * 4;
        float r = 0f;
        for (int k0 = 0; k0 < k; k0 += kc)
        {
            int depth = Math.Min(kc, k - k0);
            float A(int kk) => lhs[i * k + k0 + kk] * rhs[j * k + k0 + kk];
            float c = 0f;
            int kk = 0;
            if (i >= pmc2 && i < pmc1 && j < cols4)
            {
                float d = 0f;
                for (; kk < (depth & ~7); kk += 2) { c = A(kk) + c; d = A(kk + 1) + d; }
                c += d;
            }
            else if (i >= pmc1 && j < cols4)
            {
                float c1 = 0f, c2 = 0f, c3 = 0f;
                for (; kk < (depth & ~3); kk += 4) { c = A(kk) + c; c1 = A(kk + 1) + c1; c2 = A(kk + 2) + c2; c3 = A(kk + 3) + c3; }
                c = (c + c1) + (c2 + c3);
            }
            for (; kk < depth; kk++) c = A(kk) + c;
            r += c;
        }
        return r;
    }

    private static float Expected(float[] lhs, float[] rhs, int i, int j, int m, int k, int n)
    {
        if (n == 1 && m == 1) return 0f + Redux(lhs, 0, rhs, 0, k);
        if (n == 1) return GemvRow(lhs, i * k, rhs, 0, k);
        if (m == 1) return GemvRow(rhs, j * k, lhs, 0, k);
        if (k + m + n < 20) return Redux(lhs, i * k, rhs, j * k, k);
        return Gebp(lhs, rhs, i, j, m, k, n);
    }

    public static IEnumerable<object[]> Shapes() =>
    [
        [1, 1, 1], [1, 7, 1], [1, 9, 1], [13, 1, 1], [15, 43, 1], [64, 300, 1], [1, 21, 5], [1, 3, 17],
        [6, 5, 3], [4, 4, 4], [2, 3, 13], [15, 43, 6], [12, 8, 7], [21, 600, 9], [33, 17, 11], [9, 1, 30],
        [48, 64, 48], [19, 2000, 5],
        // 16-row groups (12- / 8-column blocks, then 4-column and single columns), the 8-row group, 4-row group and
        // single rows in 8-column blocks, depth blocks, narrower column chunks for threads.
        [44, 300, 37], [36, 1500, 29], [11, 33, 100], [32, 50, 13], [27, 1030, 21], [64, 128, 200], [22, 22, 70],
    ];

    [Theory]
    [MemberData(nameof(Shapes))]
    public void EigenGemmMatchesScalarTranscription(int m, int k, int n)
    {
        var r = new Random(m * 1000003 + k * 1009 + n);
        float[] lhs = Random(r, m * k), rhs = Random(r, k * n);
        foreach (int threads in new[] { 1, 4 })
        {
            using var ctx = new CpuBackendContext { MaxNumThreads = threads };
            using var scratch = new EigenGemm.Workspace();
            var dst = new float[m * n];
            fixed (float* l = lhs, rh = rhs, d = dst) EigenGemm.Run(l, rh, d, m, k, n, scratch, false, ctx);
            for (int j = 0; j < n; j++)
                for (int i = 0; i < m; i++)
                {
                    float want = Expected(lhs, rhs, i, j, m, k, n);
                    Assert.True(BitConverter.SingleToInt32Bits(want) == BitConverter.SingleToInt32Bits(dst[j * m + i]),
                        $"[{m},{k},{n}] T={threads} ({i},{j}): {dst[j * m + i]:R} != {want:R}");
                }
            // With the BiasAndClamp epilogue (per gebp tile): the product, + bias, then the clamp.
            var bias = Random(r, m, 0.5f);
            var dst2 = new float[m * n];
            fixed (float* l = lhs, rh = rhs, d = dst2, bp = bias) EigenGemm.Run(l, rh, d, m, k, n, scratch, true, ctx, bp, -0.75f, 0.5f);
            for (int j = 0; j < n; j++)
                for (int i = 0; i < m; i++)
                {
                    float want = LiteRT.Runtime.Kernels.KernelUtil.ActivationFunctionWithMinMax(dst[j * m + i] + bias[i], -0.75f, 0.5f);
                    Assert.True(BitConverter.SingleToInt32Bits(want) == BitConverter.SingleToInt32Bits(dst2[j * m + i]),
                        $"[{m},{k},{n}] T={threads} bias ({i},{j}): {dst2[j * m + i]:R} != {want:R}");
                }
        }
    }

    [Fact]
    public void TanhAssignMatchesScalar()
    {
        var r = new Random(7);
        var x = Random(r, 1037, 12f);
        x[0] = float.NaN; x[1] = 7.90738964f; x[2] = -0f; x[3] = 1e-30f;
        var y = new float[x.Length];
        fixed (float* px = x, py = y) EigenMath.TanhAssign(px, py, x.Length);
        for (int i = 0; i < x.Length; i++)
            Assert.Equal(BitConverter.SingleToInt32Bits(EigenMath.PTanh(x[i])), BitConverter.SingleToInt32Bits(y[i]));
        Assert.Equal(1f, EigenMath.PTanh(20f));
        Assert.Equal(-1f, EigenMath.PTanh(-20f));
    }

    [Theory]
    [InlineData(7, 43)]
    [InlineData(4, 4)]
    [InlineData(9, 3)]
    [InlineData(1, 9)]
    [InlineData(17, 45)]
    [InlineData(16, 8)]
    public void NeonMatVecAccumulateMatchesScalar(int rows, int cols)
    {
        var r = new Random(rows * 31 + cols);
        float[] w = Random(r, rows * cols), v = Random(r, cols), res = Random(r, rows);
        var got = (float[])res.Clone();
        fixed (float* pw = w, pv = v, pg = got) RnnUtil.NeonMatVecAccumulate(pw, rows, cols, pv, pg);
        for (int i = 0; i < rows; i++)
        {
            float l0 = 0, l1 = 0, l2 = 0, l3 = 0;
            int post = cols / 4 * 4;
            for (int c = 0; c < post; c += 4)
            {
                l0 += w[i * cols + c] * v[c]; l1 += w[i * cols + c + 1] * v[c + 1];
                l2 += w[i * cols + c + 2] * v[c + 2]; l3 += w[i * cols + c + 3] * v[c + 3];
            }
            float want = res[i] + (l0 + l1 + l2 + l3);
            for (int c = post; c < cols; c++) want += w[i * cols + c] * v[c];
            Assert.Equal(BitConverter.SingleToInt32Bits(want), BitConverter.SingleToInt32Bits(got[i]));
        }
    }
}
