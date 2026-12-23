// Port of XNNPACK's f32 unary micro-kernels that the TFLite XNNPACK delegate (upstream's default CPU path) runs:
//   XNNPACK src/f32-vtanh/rational-9-8.c.in (xnn_f32_vtanh_ukernel__{avx512f,fma3,avx,sse2}_rational_9_8_div),
//   selected by src/configs/unary-elementwise-config.c (init_f32_tanh_config_impl).
// Every lane is computed independently, so the vector width does not change the results.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

public static unsafe class XnnUnary
{
    // rational-9-8: tanh(x) ~= x * P(x^2) / Q(x^2) on x clamped to +-max_x.
    private const float MaxXFma = 7.9807181358e+00f;
    private const float MaxXNoFma = 7.8522667885e+00f;
    private const float Alpha3 = 1.3412411511e-01f, Alpha5 = 3.5330520477e-03f, Alpha7 = 2.1235626264e-05f, Alpha9 = 1.4248920266e-08f;
    private const float Beta2 = 4.6745735407e-01f, Beta4 = 2.6018999517e-02f, Beta6 = 3.3472978976e-04f, Beta8 = 8.1365948290e-07f;

    /// <summary>True when XNNPACK would pick an FMA variant (avx512f / fma3 / neon); otherwise the avx / sse2
    /// variants multiply and add separately (and clamp at a smaller |x|).</summary>
    public static bool HasFma => Fma.IsSupported || System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported;

    /// <summary>y = tanh(x) as xnn_f32_vtanh_ukernel__*_rational_9_8_div computes it.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Tanh(ReadOnlySpan<float> x, Span<float> y)
    {
        int n = x.Length, i = 0;
        fixed (float* px = x)
        fixed (float* py = y)
        {
            if (Vector512.IsHardwareAccelerated)
                for (; i <= n - 16; i += 16) TanhFma(Vector512.Load(px + i)).Store(py + i);
            if (Fma.IsSupported)
                for (; i <= n - 8; i += 8) TanhFma(Vector256.Load(px + i)).Store(py + i);
            bool fma = HasFma;
            for (; i < n; i++) py[i] = fma ? TanhFmaScalar(px[i]) : TanhNoFmaScalar(px[i]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> TanhFma(Vector512<float> vx)
    {
        // xnn_min_f32(vmax_x, vx) / xnn_max_f32(vmin_x, vx): vminps / vmaxps with the constant first.
        vx = Avx512F.Min(Vector512.Create(MaxXFma), vx);
        vx = Avx512F.Max(Vector512.Create(-MaxXFma), vx);
        var vx2 = vx * vx;
        var vp = Avx512F.FusedMultiplyAdd(vx2, Vector512.Create(Alpha9), Vector512.Create(Alpha7));
        vp = Avx512F.FusedMultiplyAdd(vx2, vp, Vector512.Create(Alpha5));
        vp = Avx512F.FusedMultiplyAdd(vx2, vp, Vector512.Create(Alpha3));
        vp = Avx512F.FusedMultiplyAdd(vx2, vp, Vector512<float>.One);
        vp = vx * vp;
        var vq = Avx512F.FusedMultiplyAdd(vx2, Vector512.Create(Beta8), Vector512.Create(Beta6));
        vq = Avx512F.FusedMultiplyAdd(vx2, vq, Vector512.Create(Beta4));
        vq = Avx512F.FusedMultiplyAdd(vx2, vq, Vector512.Create(Beta2));
        vq = Avx512F.FusedMultiplyAdd(vx2, vq, Vector512<float>.One);
        return vp / vq;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> TanhFma(Vector256<float> vx)
    {
        vx = Avx.Min(Vector256.Create(MaxXFma), vx);
        vx = Avx.Max(Vector256.Create(-MaxXFma), vx);
        var vx2 = vx * vx;
        var vp = Fma.MultiplyAdd(vx2, Vector256.Create(Alpha9), Vector256.Create(Alpha7));
        vp = Fma.MultiplyAdd(vx2, vp, Vector256.Create(Alpha5));
        vp = Fma.MultiplyAdd(vx2, vp, Vector256.Create(Alpha3));
        vp = Fma.MultiplyAdd(vx2, vp, Vector256<float>.One);
        vp = vx * vp;
        var vq = Fma.MultiplyAdd(vx2, Vector256.Create(Beta8), Vector256.Create(Beta6));
        vq = Fma.MultiplyAdd(vx2, vq, Vector256.Create(Beta4));
        vq = Fma.MultiplyAdd(vx2, vq, Vector256.Create(Beta2));
        vq = Fma.MultiplyAdd(vx2, vq, Vector256<float>.One);
        return vp / vq;
    }

    /// <summary>minps / maxps semantics: the second operand is returned when either is NaN.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float MinPs(float a, float b) => a < b ? a : b;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float MaxPs(float a, float b) => a > b ? a : b;

    private static float TanhFmaScalar(float x)
    {
        x = MinPs(MaxXFma, x);
        x = MaxPs(-MaxXFma, x);
        float x2 = x * x;
        float p = MathF.FusedMultiplyAdd(x2, Alpha9, Alpha7);
        p = MathF.FusedMultiplyAdd(x2, p, Alpha5);
        p = MathF.FusedMultiplyAdd(x2, p, Alpha3);
        p = MathF.FusedMultiplyAdd(x2, p, 1f);
        p = x * p;
        float q = MathF.FusedMultiplyAdd(x2, Beta8, Beta6);
        q = MathF.FusedMultiplyAdd(x2, q, Beta4);
        q = MathF.FusedMultiplyAdd(x2, q, Beta2);
        q = MathF.FusedMultiplyAdd(x2, q, 1f);
        return p / q;
    }

    private static float TanhNoFmaScalar(float x)
    {
        x = MinPs(MaxXNoFma, x);
        x = MaxPs(-MaxXNoFma, x);
        float x2 = x * x;
        float p = x2 * Alpha9 + Alpha7;
        p = x2 * p + Alpha5;
        p = x2 * p + Alpha3;
        p = x2 * p + 1f;
        p = x * p;
        float q = x2 * Beta8 + Beta6;
        q = x2 * q + Beta4;
        q = x2 * q + Beta2;
        q = x2 * q + 1f;
        return p / q;
    }
}
