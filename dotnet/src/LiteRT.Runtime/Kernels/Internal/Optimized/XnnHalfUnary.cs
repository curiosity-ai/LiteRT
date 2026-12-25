// Ports of the XNNPACK f16 unary micro-kernels that the FP16 odml.swiglu lowering runs on x86 (OdmlComposites.Swiglu):
//   xnn_f16_vsigmoid_ukernel__avx2_rr1_p2_rcp_u32 (src/f16-vsigmoid/gen/f16-vsigmoid-avx2-rr1-p2-rcp-u32.c; the only
//       x86 f16 sigmoid, AVX2 + F16C),
//   xnn_f16_f32acc_vapproxgelu_ukernel__avx512f_rational_6_4_div_u32 and ..._f16c_rational_6_4_div_u16
//       (src/f16-vapproxgelu/gen/f16-f32acc-vapproxgelu-{avx512f,f16c}-rational-6-4-div.c: f32 arithmetic, with FMA on
//       AVX-512 and separate multiplies and adds on AVX),
//   xnn_f16_vgelu_ukernel__scalar_rational_6_4_div_u4 (src/f16-vgelu/gen/f16-vgelu-scalar-rational-6-4-div.c, x86 has
//       no other f16 GELU: every operation rounds to f16, xnn_fmadd_f16 as a float multiply and add rounded once),
// and the f16 binary multiply (f32 product of the halves, which is exact, rounded to f16).
// The kernels read and write whole vectors; the port runs the vector body on a zero-padded copy of the tail, which
// gives the same per-element results.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

public static unsafe class XnnHalfUnary
{
    /// <summary>Whether XNNPACK has an f16 sigmoid on this machine (AVX2 with F16C, which every AVX2 CPU has).</summary>
    public static bool SigmoidSupported => Avx2.IsSupported && Fma.IsSupported;

    private static float F(int bits) => BitConverter.Int32BitsToSingle(bits);

    /// <summary>y = sigmoid(x), xnn_f16_vsigmoid_ukernel__avx2_rr1_p2_rcp_u32. Requires <see cref="SigmoidSupported"/>.</summary>
    public static void Sigmoid(ReadOnlySpan<Half> x, Span<Half> y)
    {
        if (!SigmoidSupported) throw new PlatformNotSupportedException("XNNPACK's f16 sigmoid needs AVX2.");
        fixed (Half* px = x) fixed (Half* py = y) Blocks<SigmoidK>(px, py, x.Length);
    }

    /// <summary>y = approxgelu(x) (tanh GELU), the f16 / f32-accumulation rational 6/4 kernel of this machine.</summary>
    public static void ApproxGelu(ReadOnlySpan<Half> x, Span<Half> y)
    {
        fixed (Half* px = x) fixed (Half* py = y)
        {
            if (Avx512F.IsSupported) Blocks<ApproxGeluFmaK>(px, py, x.Length);
            else Blocks<ApproxGeluK>(px, py, x.Length);
        }
    }

    /// <summary>y = gelu(x), xnn_f16_vgelu_ukernel__scalar_rational_6_4_div_u4 (f16 operations).</summary>
    public static void Gelu(ReadOnlySpan<Half> x, Span<Half> y)
    {
        // Constants rounded to f16 (XNN_SIMD_CONST_F16_FROM_FLOAT); XNN_SIMD_HAS_NATIVE_FMA is 1 without _Float16.
        Half maxAbs = (Half)3.5f, alpha1 = (Half)7.9763203859e-01f, alpha3 = (Half)1.5397867560e-01f,
            alpha5 = (Half)4.5998394489e-03f, beta2 = (Half)3.5756936669e-01f, beta4 = (Half)4.2862996459e-02f,
            one = (Half)1.0f, half = (Half)0.5f;
        Half negMax = Neg(maxAbs);
        for (int i = 0; i < x.Length; i++)
        {
            Half xo = x[i];
            Half v = Min(maxAbs, xo);
            v = Max(negMax, v);
            Half v2 = Mul(v, v);
            Half p = Fmadd(v2, alpha5, alpha3);
            p = Fmadd(v2, p, alpha1);
            p = Mul(v, p);
            Half q = Fmadd(v2, beta4, beta2);
            q = Fmadd(v2, q, one);
            Half erf = (Half)((float)p / (float)q);
            y[i] = Mul(Mul(xo, half), (Half)((float)erf + (float)one));
        }
    }

    /// <summary>y = a · b for f16 tensors (f16 vmul: the exact f32 product rounded to f16).</summary>
    public static void Multiply(ReadOnlySpan<Half> a, ReadOnlySpan<Half> b, Span<Half> y)
    {
        for (int i = 0; i < y.Length; i++) y[i] = (Half)((float)a[i] * (float)b[i]);
    }

    // xnn_simd f16 scalar ops (src/xnnpack/simd/f16-scalar.h) without _Float16: each through float, rounded to f16.
    private static Half Mul(Half a, Half b) => (Half)((float)a * (float)b);
    private static Half Fmadd(Half a, Half b, Half c) => (Half)((float)a * (float)b + (float)c);
    private static Half Min(Half a, Half b) => (float)a < (float)b ? a : b;
    private static Half Max(Half a, Half b) => (float)a > (float)b ? a : b;
    private static Half Neg(Half a) => BitConverter.UInt16BitsToHalf((ushort)(BitConverter.HalfToUInt16Bits(a) ^ 0x8000));

    private interface IKernel
    {
        static abstract Vector256<float> Compute(Vector256<float> x);
    }

    private static void Blocks<TK>(Half* x, Half* y, int n) where TK : struct, IKernel
    {
        int i = 0;
        for (; i + 8 <= n; i += 8) Store(y + i, TK.Compute(Load(x + i)));
        if (i < n)
        {
            Half* bx = stackalloc Half[8];
            Half* by = stackalloc Half[8];
            for (int j = 0; j < 8; j++) bx[j] = i + j < n ? x[i + j] : default;
            Store(by, TK.Compute(Load(bx)));
            for (int j = 0; i + j < n; j++) y[i + j] = by[j];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Load(Half* p)
    {
        // _mm256_cvtph_ps (exact).
        var v = Vector256<float>.Zero;
        for (int j = 0; j < 8; j++) v = v.WithElement(j, (float)p[j]);
        return v;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store(Half* p, Vector256<float> v)
    {
        // _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT).
        for (int j = 0; j < 8; j++) p[j] = (Half)v.GetElement(j);
    }

    private readonly struct SigmoidK : IKernel
    {
        public static Vector256<float> Compute(Vector256<float> vx)
        {
            var vsignMask = Vector256.Create(-0.0f);
            var vmagicBias = Vector256.Create(F(0x4b40007f));
            var vlog2e = Vector256.Create(F(0x3fb8aa3b));
            var vminusLn2 = Vector256.Create(F(unchecked((int)0xbf317218)));
            var vc2 = Vector256.Create(F(0x3eff9d19));
            var vc1 = Vector256.Create(F(0x3f81cf08));
            var vone = Vector256.Create(1.0f);
            var vdenormCutoff = Vector256.Create(F(unchecked((int)0xc11b4000)));
            var vz = Avx.Or(vx, vsignMask);
            var vn = Fma.MultiplyAdd(vz, vlog2e, vmagicBias);
            var vs = Avx2.ShiftLeftLogical(vn.AsInt32(), 23).AsSingle();
            vn = Avx.Subtract(vn, vmagicBias);
            var vt = Fma.MultiplyAdd(vn, vminusLn2, vz);
            var vp = Fma.MultiplyAdd(vc2, vt, vc1);
            vt = Avx.Multiply(vt, vs);
            var ve = Fma.MultiplyAdd(vt, vp, vs);
            var vd = Avx.Add(ve, vone);
            var vr = Avx.Reciprocal(vd);
            var vf = Avx.Multiply(ve, vr);
            vf = Avx.AndNot(Avx.Compare(vz, vdenormCutoff, FloatComparisonMode.OrderedLessThanSignaling), vf);
            return Avx.BlendVariable(Avx.Subtract(vone, vf), vf, vx);
        }
    }

    /// <summary>The avx512f kernel's arithmetic (XNN_SIMD_HAS_NATIVE_FMA: fused, clamp 3.26367188).</summary>
    private readonly struct ApproxGeluFmaK : IKernel
    {
        public static Vector256<float> Compute(Vector256<float> vxo) => ApproxGelu(vxo, 3.26367188e+00f, fused: true);
    }

    /// <summary>The f16c kernel's arithmetic (AVX without FMA: multiply then add, clamp 3.26953125).</summary>
    private readonly struct ApproxGeluK : IKernel
    {
        public static Vector256<float> Compute(Vector256<float> vxo) => ApproxGelu(vxo, 3.26953125e+00f, fused: false);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> ApproxGelu(Vector256<float> vxo, float maxAbs, bool fused)
    {
        var vmax = Vector256.Create(maxAbs);
        var valpha1 = Vector256.Create(7.9763704538e-01f);
        var valpha3 = Vector256.Create(1.4811584353e-01f);
        var valpha5 = Vector256.Create(4.3507730588e-03f);
        var vbeta2 = Vector256.Create(3.5130375624e-01f);
        var vbeta4 = Vector256.Create(4.0821321309e-02f);
        var vone = Vector256.Create(1.0f);
        var vhalf = Vector256.Create(0.5f);
        // xnn_min_f32 / xnn_max_f32: minps / maxps (the second operand where either is NaN).
        var vx = MinPs(vmax, vxo);
        vx = MaxPs(-vmax, vx);
        var vx2 = vx * vx;
        var vp = Madd(vx2, valpha5, valpha3, fused);
        vp = Madd(vx2, vp, valpha1, fused);
        vp = vx * vp;
        var vq = Madd(vx2, vbeta4, vbeta2, fused);
        vq = Madd(vx2, vq, vone, fused);
        var verf = vp / vq;
        return (vxo * vhalf) * (verf + vone);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Madd(Vector256<float> a, Vector256<float> b, Vector256<float> c, bool fused) =>
        fused ? Vector256.FusedMultiplyAdd(a, b, c) : a * b + c;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> MinPs(Vector256<float> a, Vector256<float> b) =>
        Vector256.ConditionalSelect(Vector256.LessThan(a, b), a, b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> MaxPs(Vector256<float> a, Vector256<float> b) =>
        Vector256.ConditionalSelect(Vector256.GreaterThan(a, b), a, b);
}
