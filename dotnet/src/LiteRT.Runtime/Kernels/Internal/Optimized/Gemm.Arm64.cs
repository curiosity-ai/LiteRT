// Default mode on AArch64: the XNNPACK f32 GEMM / IGEMM micro-kernels whose summation order differs from one FMA chain
// per output (XNNPACK 3d9b1d60; selection for a Neoverse-N1-class core: src/configs/gemm-config.c, f32_gemm_config /
// f32_igemm_config (cortex_a75_prfm 1x8 / 4x8 / 6x8) and f32_gemm_nr2_config; src/operators/fully-connected-nc.c,
// batch-matrix-multiply-nc.c, convolution-nhwc.c, src/microkernel-utils.c xnn_use_nr2):
//   src/f32-gemm/gen/f32-gemm-1x8-minmax-asm-aarch64-neonfma-cortex-a75-prfm.S   (batch 1: even / odd k accumulators)
//   src/f32-igemm/gen/f32-igemm-1x8-minmax-asm-aarch64-neonfma-cortex-a75-prfm.S (output size 1: alike, per tap)
//   src/f32-gemm/gen/f32-gemm-4x2-minmax-asm-aarch64-neonfma-ld128.S             (FULLY_CONNECTED nr2: four k lanes)
//   src/f32-igemm/gen/f32-igemm-4x2-minmax-asm-aarch64-neonfma-cortex-a75-prfm.S (CONV_2D nr2: even / odd k, per tap)
// The 4x8 / 6x8 kernels keep one FMA chain per output, as the shared tiles compute.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

public static unsafe partial class Gemm
{
    /// <summary>Which AArch64 XNNPACK micro-kernel order a default-mode GEMM of this shape runs with, if not one FMA
    /// chain per output.</summary>
    internal enum ArmOrder { Chain, EvenOdd, Lanes4, EvenOddNr2 }

    internal static ArmOrder ArmGemmOrder(XnnGemmKind kind, int m, int n)
    {
        if (!AdvSimd.Arm64.IsSupported) return ArmOrder.Chain;
        switch (kind)
        {
            case XnnGemmKind.FullyConnected:
                // xnn_use_nr2(8, 2, n): the nr2 config has only the 4x2 kernel, also for batch 1.
                if (8 > n || ((2 - n % 2) % 2 < (8 - n % 8) % 8 && (8 - n % 8) % 8 * 100 > n)) return ArmOrder.Lanes4;
                return m == 1 ? ArmOrder.EvenOdd : ArmOrder.Chain;
            case XnnGemmKind.Convolution:
                if (n < 8) return ArmOrder.EvenOddNr2;
                return m == 1 ? ArmOrder.EvenOdd : ArmOrder.Chain;
            case XnnGemmKind.BatchMatMul:
                return m == 1 ? ArmOrder.EvenOdd : ArmOrder.Chain;
            default:
                return ArmOrder.Chain;
        }
    }

    /// <summary>
    /// The AArch64 micro-kernels of <see cref="ArmGemmOrder"/>: per output, EvenOdd / EvenOddNr2 accumulate the
    /// channels of each tap with even index into a chain that starts at the bias and the odd ones into a chain that
    /// starts at zero, then add the two; Lanes4 (4x2 ld128) keeps four lanes over k = 4i + j (lane 0 starts at the
    /// bias), folds them (l0 + l1) + (l2 + l3) (two faddp) and continues one chain over the last k % 4. Then
    /// fmax(·, min), fmin(·, max).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ArmGemm(ArmOrder order, int m, int n, int k, float* a, int lda, PackedMatrix w, float* c, int ldc,
        float* bias, float actMin, float actMax)
    {
        int nr = NR, kc = order == ArmOrder.Lanes4 ? k : w.TapChannels, taps = k / kc;
        var vmin = Vector128.Create(actMin);
        var vmax = Vector128.Create(actMax);
        float* bb = stackalloc float[4];
        for (int r = 0; r < m; r++)
        {
            float* ar = a + (long)r * lda;
            for (int j0 = 0; j0 < n; j0 += 4)
            {
                int cols = Math.Min(4, n - j0);
                int p = j0 / nr, pj = j0 % nr, pw = p == w.Panels - 1 ? w.TailWidth : nr;
                float* wp = w.Data + (long)p * k * nr + pj;
                for (int e = 0; e < 4; e++) bb[e] = bias != null && e < cols ? bias[j0 + e] : 0f;
                var vb = Vector128.Load(bb);
                Vector128<float> acc;
                if (order == ArmOrder.Lanes4)
                {
                    // Four lanes per output: one vector per lane, four outputs per vector.
                    Vector128<float> l0 = vb, l1 = default, l2 = default, l3 = default;
                    int q = 0;
                    for (; q + 4 <= k; q += 4)
                    {
                        l0 = AdvSimd.FusedMultiplyAdd(l0, Vector128.Create(ar[q]), Vector128.Load(wp + (long)q * pw));
                        l1 = AdvSimd.FusedMultiplyAdd(l1, Vector128.Create(ar[q + 1]), Vector128.Load(wp + (long)(q + 1) * pw));
                        l2 = AdvSimd.FusedMultiplyAdd(l2, Vector128.Create(ar[q + 2]), Vector128.Load(wp + (long)(q + 2) * pw));
                        l3 = AdvSimd.FusedMultiplyAdd(l3, Vector128.Create(ar[q + 3]), Vector128.Load(wp + (long)(q + 3) * pw));
                    }
                    acc = AdvSimd.Add(AdvSimd.Add(l0, l1), AdvSimd.Add(l2, l3));
                    for (; q < k; q++) acc = AdvSimd.FusedMultiplyAdd(acc, Vector128.Create(ar[q]), Vector128.Load(wp + (long)q * pw));
                }
                else
                {
                    Vector128<float> ea = vb, ob = default;
                    for (int t = 0; t < taps; t++)
                    {
                        int k0 = t * kc, q = 0;
                        for (; q + 2 <= kc; q += 2)
                        {
                            ea = AdvSimd.FusedMultiplyAdd(ea, Vector128.Create(ar[k0 + q]), Vector128.Load(wp + (long)(k0 + q) * pw));
                            ob = AdvSimd.FusedMultiplyAdd(ob, Vector128.Create(ar[k0 + q + 1]), Vector128.Load(wp + (long)(k0 + q + 1) * pw));
                        }
                        if (q < kc) ea = AdvSimd.FusedMultiplyAdd(ea, Vector128.Create(ar[k0 + q]), Vector128.Load(wp + (long)(k0 + q) * pw));
                    }
                    acc = AdvSimd.Add(ea, ob);
                }
                acc = AdvSimd.Min(AdvSimd.Max(acc, vmin), vmax);
                float* cr = c + (long)r * ldc + j0;
                if (cols == 4) acc.Store(cr);
                else for (int e = 0; e < cols; e++) cr[e] = acc.GetElement(e);
            }
        }
    }
}
