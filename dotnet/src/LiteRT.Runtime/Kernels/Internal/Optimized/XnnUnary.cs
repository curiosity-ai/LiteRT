// Port of XNNPACK's f32 unary micro-kernels that the TFLite XNNPACK delegate (upstream's default CPU path) runs
// (XNNPACK 3d9b1d60, the commit litert_workspace.bzl pins; selection: src/configs/unary-elementwise-config.c, default
// i.e. not XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC; x86 order avx512f > fma3/avx2 > avx > sse2, aarch64 neon):
//   src/f32-vtanh/rational-9-8.c.in        xnn_f32_vtanh_ukernel__{avx512f,fma3,avx,sse2,neon}_rational_9_8_div
//   src/f32-vgelu/rational-12-10.c.in      xnn_f32_vgelu_ukernel__{avx512f,fma3,avx,sse2,neon}_rational_12_10_div
//   src/f32-vapproxgelu/rational-12-10.c.in  xnn_f32_vapproxgelu_ukernel__*_rational_12_10_div
//   src/f32-vexp/rational-3-2.c.in         xnn_f32_vexp_ukernel__*_rational_3_2_div
//   src/f32-vlog/rational-3-3.c.in         xnn_f32_vlog_ukernel__{avx512f,fma3,avx2,sse2,neon}_rational_3_3_div
//   src/f32-vsin/rational-5-4.c.in, gen/f32-vcos-*  xnn_f32_v{sin,cos}_ukernel__*_rational_5_4_div
//   src/f32-vhswish/simd.c.in              xnn_f32_vhswish_ukernel__{avx512f,fma3,avx,sse2,neon}
//   src/f32-vrsqrt/simd-rsqrt.c.in         xnn_f32_vrsqrt_ukernel__{avx512f,avx,sse2}_rsqrt
//   src/f32-vsqrt/simd-rsqrt.c.in          xnn_f32_vsqrt_ukernel__{avx512f,avx,sse2}_rsqrt
//   aarch64: xnn_f32_vsqrt_ukernel__aarch64_neon_sqrt (vsqrtq) and xnn_f32_vrsqrt_ukernel__scalar_sqrt (1 / sqrtf)
//   src/f32-vsigmoid/avx512f-rr2-lut32-p2-perm2-scalef.c.in, avx2-rr1-p5.c.in, avx-rr2-p5.c.in,
//     sse-rr2-lut64-p2-div.c.in (sse41 / sse2), neon-p5.c.in (aarch64_neonfma_rr1_p5_div)   (div variants)
//   src/f32-velu/avx512f-rr1-p6.c.in, avx2-rr1-lut4-p4-perm.c.in, avx-rr2-lut4-p4-perm.c.in, sse-rr2-lut16-p3.c.in,
//     neon-p6.c.in (neonfma_rr1_p6)
//   src/f32-vlrelu/avx512f.c.in, avx.c.in, sse.c.in, neon.c.in
//   src/f32-raddstoreexpminusmax/avx512f-rr2-p5, avx2-rr2-p5, sse2-rr2-p5 (u64_acc2 / u32_acc2 / u16_acc2)
//     + operators/softmax-nc.c
// The SIMD helper structs mirror src/xnnpack/simd/f32-{avx512f,fma3,avx,sse2,neon}.h. Every lane is computed
// independently, and the tail goes through the same vector code on a zero-padded copy (XNNPACK's masked tail load),
// so the vector width and the thread split do not change the results.
// XNNPACK runs every operator with denormals disabled (operator-run.c: PTHREADPOOL_FLAG_DISABLE_DENORMALS, i.e.
// MXCSR FTZ + DAZ on x86, FPCR.FZ on ARM). .NET cannot set MXCSR, so the port flushes subnormal inputs and outputs to
// signed zero and, inside the kernels, the intermediates whose flushing changes a result (Ftz calls); other
// intermediates cannot be subnormal, or only where the output is flushed anyway.
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

/// <summary>One vector ISA as XNNPACK's <c>xnn_simd_f32_*</c> helpers define it.</summary>
internal interface IXnnSimd<TV> where TV : struct
{
    /// <summary>XNN_SIMD_HAS_NATIVE_FMA: <see cref="Fmadd"/> is fused; otherwise a multiply and an add.</summary>
    static abstract bool NativeFma { get; }
    static abstract int Count { get; }
    static abstract unsafe TV Load(float* p);
    static abstract unsafe void Store(float* p, TV v);
    static abstract TV C(float v);
    static abstract TV CI(int bits);
    static abstract TV Add(TV a, TV b);
    static abstract TV Sub(TV a, TV b);
    static abstract TV Mul(TV a, TV b);
    static abstract TV Div(TV a, TV b);
    /// <summary>a * b + c.</summary>
    static abstract TV Fmadd(TV a, TV b, TV c);
    /// <summary>c - a * b.</summary>
    static abstract TV Fnmadd(TV a, TV b, TV c);
    /// <summary>minps / vminq semantics (x86: the second operand when either is NaN).</summary>
    static abstract TV Min(TV a, TV b);
    static abstract TV Max(TV a, TV b);
    static abstract TV Round(TV a);
    static abstract TV And(TV a, TV b);
    static abstract TV Or(TV a, TV b);
    /// <summary>~a &amp; b.</summary>
    static abstract TV AndNot(TV a, TV b);
    static abstract TV Sll(TV a, [ConstantExpected] byte bits);
    static abstract TV Sra(TV a, [ConstantExpected] byte bits);
    /// <summary>_CMP_EQ_OQ as an all-ones / zero lane mask.</summary>
    static abstract TV CmpEq(TV a, TV b);
    /// <summary>_CMP_NEQ_OQ (false for NaN).</summary>
    static abstract TV CmpNeq(TV a, TV b);
    /// <summary>a &gt;= b (ordered) as a lane mask.</summary>
    static abstract TV CmpGe(TV a, TV b);
    static abstract TV Rsqrt(TV a);
    /// <summary>vlog's <c>xnn_signed_getexp_f32</c>: the unbiased exponent as a float, -inf for zero, NaN below zero.</summary>
    static abstract TV SignedGetExp(TV a);
    /// <summary>Flush-to-zero / denormals-are-zero: subnormal lanes become a zero of the same sign.</summary>
    static abstract TV Ftz(TV a);
}

internal readonly struct XS512 : IXnnSimd<Vector512<float>>
{
    public static bool NativeFma => true;
    public static int Count => 16;
    public static unsafe Vector512<float> Load(float* p) => Vector512.Load(p);
    public static unsafe void Store(float* p, Vector512<float> v) => v.Store(p);
    public static Vector512<float> C(float v) => Vector512.Create(v);
    public static Vector512<float> CI(int bits) => Vector512.Create(bits).AsSingle();
    public static Vector512<float> Add(Vector512<float> a, Vector512<float> b) => Avx512F.Add(a, b);
    public static Vector512<float> Sub(Vector512<float> a, Vector512<float> b) => Avx512F.Subtract(a, b);
    public static Vector512<float> Mul(Vector512<float> a, Vector512<float> b) => Avx512F.Multiply(a, b);
    public static Vector512<float> Div(Vector512<float> a, Vector512<float> b) => Avx512F.Divide(a, b);
    public static Vector512<float> Fmadd(Vector512<float> a, Vector512<float> b, Vector512<float> c) => Avx512F.FusedMultiplyAdd(a, b, c);
    public static Vector512<float> Fnmadd(Vector512<float> a, Vector512<float> b, Vector512<float> c) => Avx512F.FusedMultiplyAddNegated(a, b, c);
    public static Vector512<float> Min(Vector512<float> a, Vector512<float> b) => Avx512F.Min(a, b);
    public static Vector512<float> Max(Vector512<float> a, Vector512<float> b) => Avx512F.Max(a, b);
    public static Vector512<float> Round(Vector512<float> a) => Avx512F.RoundScale(a, 0x08); // nearest | no-exc
    public static Vector512<float> And(Vector512<float> a, Vector512<float> b) => a & b;
    public static Vector512<float> Or(Vector512<float> a, Vector512<float> b) => a | b;
    public static Vector512<float> AndNot(Vector512<float> a, Vector512<float> b) => Vector512.AndNot(b, a);
    public static Vector512<float> Sll(Vector512<float> a, [ConstantExpected] byte bits) => Avx512F.ShiftLeftLogical(a.AsInt32(), bits).AsSingle();
    public static Vector512<float> Sra(Vector512<float> a, [ConstantExpected] byte bits) => Avx512F.ShiftRightArithmetic(a.AsInt32(), bits).AsSingle();
    public static Vector512<float> CmpEq(Vector512<float> a, Vector512<float> b) => Vector512.Equals(a, b);
    public static Vector512<float> CmpGe(Vector512<float> a, Vector512<float> b) => Vector512.GreaterThanOrEqual(a, b);
    public static Vector512<float> CmpNeq(Vector512<float> a, Vector512<float> b) => Vector512.AndNot(Vector512.Equals(a, a) & Vector512.Equals(b, b), Vector512.Equals(a, b));
    public static Vector512<float> Rsqrt(Vector512<float> a) => Avx512F.ReciprocalSqrt14(a);
    public static Vector512<float> Ftz(Vector512<float> a) => XnnUnary.Ftz(a);
    public static Vector512<float> SignedGetExp(Vector512<float> a)
    {
        // vgetexpps, then -inf where a == 0 and the NaN 0x7FC00001 where a < 0.
        var res = Avx512F.GetExponent(a);
        res = Vector512.ConditionalSelect(Vector512.Equals(a, Vector512<float>.Zero), CI(unchecked((int)0xFF800000)), res);
        return Vector512.ConditionalSelect(Vector512.LessThan(a, Vector512<float>.Zero), CI(0x7FC00001), res);
    }
}

/// <summary>f32-fma3.h (AVX + FMA3; integer ops need AVX2, which XNNPACK's fma3 tier always has).</summary>
internal readonly struct XS256Fma : IXnnSimd<Vector256<float>>
{
    public static bool NativeFma => true;
    public static int Count => 8;
    public static unsafe Vector256<float> Load(float* p) => Vector256.Load(p);
    public static unsafe void Store(float* p, Vector256<float> v) => v.Store(p);
    public static Vector256<float> C(float v) => Vector256.Create(v);
    public static Vector256<float> CI(int bits) => Vector256.Create(bits).AsSingle();
    public static Vector256<float> Add(Vector256<float> a, Vector256<float> b) => Avx.Add(a, b);
    public static Vector256<float> Sub(Vector256<float> a, Vector256<float> b) => Avx.Subtract(a, b);
    public static Vector256<float> Mul(Vector256<float> a, Vector256<float> b) => Avx.Multiply(a, b);
    public static Vector256<float> Div(Vector256<float> a, Vector256<float> b) => Avx.Divide(a, b);
    public static Vector256<float> Fmadd(Vector256<float> a, Vector256<float> b, Vector256<float> c) => Fma.MultiplyAdd(a, b, c);
    public static Vector256<float> Fnmadd(Vector256<float> a, Vector256<float> b, Vector256<float> c) => Fma.MultiplyAddNegated(a, b, c);
    public static Vector256<float> Min(Vector256<float> a, Vector256<float> b) => Avx.Min(a, b);
    public static Vector256<float> Max(Vector256<float> a, Vector256<float> b) => Avx.Max(a, b);
    public static Vector256<float> Round(Vector256<float> a) => Avx.RoundToNearestInteger(a);
    public static Vector256<float> And(Vector256<float> a, Vector256<float> b) => a & b;
    public static Vector256<float> Or(Vector256<float> a, Vector256<float> b) => a | b;
    public static Vector256<float> AndNot(Vector256<float> a, Vector256<float> b) => Vector256.AndNot(b, a);
    public static Vector256<float> Sll(Vector256<float> a, [ConstantExpected] byte bits) => Vector256.ShiftLeft(a.AsInt32(), bits).AsSingle();
    public static Vector256<float> Sra(Vector256<float> a, [ConstantExpected] byte bits) => Vector256.ShiftRightArithmetic(a.AsInt32(), bits).AsSingle();
    public static Vector256<float> CmpEq(Vector256<float> a, Vector256<float> b) => Vector256.Equals(a, b);
    public static Vector256<float> CmpGe(Vector256<float> a, Vector256<float> b) => Vector256.GreaterThanOrEqual(a, b);
    public static Vector256<float> CmpNeq(Vector256<float> a, Vector256<float> b) => Avx.Compare(a, b, FloatComparisonMode.OrderedNotEqualNonSignaling);
    public static Vector256<float> Rsqrt(Vector256<float> a) => Avx.ReciprocalSqrt(a);
    public static Vector256<float> SignedGetExp(Vector256<float> a) => XnnSimd.SignedGetExpBits<XS256Fma, Vector256<float>>(a);
    public static Vector256<float> Ftz(Vector256<float> a) => XnnUnary.Ftz(a);
}

/// <summary>f32-avx.h (no FMA: xnn_fmadd_f32 is a multiply and an add).</summary>
internal readonly struct XS256 : IXnnSimd<Vector256<float>>
{
    public static bool NativeFma => false;
    public static int Count => 8;
    public static unsafe Vector256<float> Load(float* p) => Vector256.Load(p);
    public static unsafe void Store(float* p, Vector256<float> v) => v.Store(p);
    public static Vector256<float> C(float v) => Vector256.Create(v);
    public static Vector256<float> CI(int bits) => Vector256.Create(bits).AsSingle();
    public static Vector256<float> Add(Vector256<float> a, Vector256<float> b) => Avx.Add(a, b);
    public static Vector256<float> Sub(Vector256<float> a, Vector256<float> b) => Avx.Subtract(a, b);
    public static Vector256<float> Mul(Vector256<float> a, Vector256<float> b) => Avx.Multiply(a, b);
    public static Vector256<float> Div(Vector256<float> a, Vector256<float> b) => Avx.Divide(a, b);
    public static Vector256<float> Fmadd(Vector256<float> a, Vector256<float> b, Vector256<float> c) => Avx.Add(Avx.Multiply(a, b), c);
    public static Vector256<float> Fnmadd(Vector256<float> a, Vector256<float> b, Vector256<float> c) => Avx.Subtract(c, Avx.Multiply(a, b));
    public static Vector256<float> Min(Vector256<float> a, Vector256<float> b) => Avx.Min(a, b);
    public static Vector256<float> Max(Vector256<float> a, Vector256<float> b) => Avx.Max(a, b);
    public static Vector256<float> Round(Vector256<float> a) => Avx.RoundToNearestInteger(a);
    public static Vector256<float> And(Vector256<float> a, Vector256<float> b) => a & b;
    public static Vector256<float> Or(Vector256<float> a, Vector256<float> b) => a | b;
    public static Vector256<float> AndNot(Vector256<float> a, Vector256<float> b) => Vector256.AndNot(b, a);
    public static Vector256<float> Sll(Vector256<float> a, [ConstantExpected] byte bits) => Vector256.ShiftLeft(a.AsInt32(), bits).AsSingle();
    public static Vector256<float> Sra(Vector256<float> a, [ConstantExpected] byte bits) => Vector256.ShiftRightArithmetic(a.AsInt32(), bits).AsSingle();
    public static Vector256<float> CmpEq(Vector256<float> a, Vector256<float> b) => Vector256.Equals(a, b);
    public static Vector256<float> CmpGe(Vector256<float> a, Vector256<float> b) => Vector256.GreaterThanOrEqual(a, b);
    public static Vector256<float> CmpNeq(Vector256<float> a, Vector256<float> b) => Avx.Compare(a, b, FloatComparisonMode.OrderedNotEqualNonSignaling);
    public static Vector256<float> Rsqrt(Vector256<float> a) => Avx.ReciprocalSqrt(a);
    public static Vector256<float> SignedGetExp(Vector256<float> a) => XnnSimd.SignedGetExpBits<XS256, Vector256<float>>(a);
    public static Vector256<float> Ftz(Vector256<float> a) => XnnUnary.Ftz(a);
}

/// <summary>f32-sse2.h (no FMA; round via cvtps2dq / cvtdq2ps for |x| &lt; 2^23).</summary>
internal readonly struct XS128 : IXnnSimd<Vector128<float>>
{
    public static bool NativeFma => false;
    public static int Count => 4;
    public static unsafe Vector128<float> Load(float* p) => Vector128.Load(p);
    public static unsafe void Store(float* p, Vector128<float> v) => v.Store(p);
    public static Vector128<float> C(float v) => Vector128.Create(v);
    public static Vector128<float> CI(int bits) => Vector128.Create(bits).AsSingle();
    public static Vector128<float> Add(Vector128<float> a, Vector128<float> b) => Sse.Add(a, b);
    public static Vector128<float> Sub(Vector128<float> a, Vector128<float> b) => Sse.Subtract(a, b);
    public static Vector128<float> Mul(Vector128<float> a, Vector128<float> b) => Sse.Multiply(a, b);
    public static Vector128<float> Div(Vector128<float> a, Vector128<float> b) => Sse.Divide(a, b);
    public static Vector128<float> Fmadd(Vector128<float> a, Vector128<float> b, Vector128<float> c) => Sse.Add(Sse.Multiply(a, b), c);
    public static Vector128<float> Fnmadd(Vector128<float> a, Vector128<float> b, Vector128<float> c) => Sse.Subtract(c, Sse.Multiply(a, b));
    public static Vector128<float> Min(Vector128<float> a, Vector128<float> b) => Sse.Min(a, b);
    public static Vector128<float> Max(Vector128<float> a, Vector128<float> b) => Sse.Max(a, b);
    public static Vector128<float> Round(Vector128<float> a)
    {
        var filter = Sse.CompareLessThan(Sse.And(a, CI(0x7FFFFFFF)), C(8388608.0f));
        var r = Sse2.ConvertToVector128Single(Sse2.ConvertToVector128Int32(a));
        return Sse.Or(Sse.And(filter, r), Sse.AndNot(filter, a));
    }
    public static Vector128<float> And(Vector128<float> a, Vector128<float> b) => a & b;
    public static Vector128<float> Or(Vector128<float> a, Vector128<float> b) => a | b;
    public static Vector128<float> AndNot(Vector128<float> a, Vector128<float> b) => Vector128.AndNot(b, a);
    public static Vector128<float> Sll(Vector128<float> a, [ConstantExpected] byte bits) => Vector128.ShiftLeft(a.AsInt32(), bits).AsSingle();
    public static Vector128<float> Sra(Vector128<float> a, [ConstantExpected] byte bits) => Vector128.ShiftRightArithmetic(a.AsInt32(), bits).AsSingle();
    public static Vector128<float> CmpEq(Vector128<float> a, Vector128<float> b) => Sse.CompareEqual(a, b);
    public static Vector128<float> CmpGe(Vector128<float> a, Vector128<float> b) => Sse.CompareGreaterThanOrEqual(a, b);
    public static Vector128<float> CmpNeq(Vector128<float> a, Vector128<float> b) => Sse.And(Sse.CompareNotEqual(a, b), Sse.CompareOrdered(a, b));
    public static Vector128<float> Rsqrt(Vector128<float> a) => Sse.ReciprocalSqrt(a);
    public static Vector128<float> SignedGetExp(Vector128<float> a) => XnnSimd.SignedGetExpBits<XS128, Vector128<float>>(a);
    public static Vector128<float> Ftz(Vector128<float> a) => XnnUnary.Ftz(a);
}

/// <summary>f32-neon.h on AArch64 (vfmaq, vminq / vmaxq, vrndnq, vdivq). Used only by kernels whose NEON variant
/// is the same template.</summary>
internal readonly struct XSNeon : IXnnSimd<Vector128<float>>
{
    public static bool NativeFma => true;
    public static int Count => 4;
    public static unsafe Vector128<float> Load(float* p) => Vector128.Load(p);
    public static unsafe void Store(float* p, Vector128<float> v) => v.Store(p);
    public static Vector128<float> C(float v) => Vector128.Create(v);
    public static Vector128<float> CI(int bits) => Vector128.Create(bits).AsSingle();
    public static Vector128<float> Add(Vector128<float> a, Vector128<float> b) => AdvSimd.Add(a, b);
    public static Vector128<float> Sub(Vector128<float> a, Vector128<float> b) => AdvSimd.Subtract(a, b);
    public static Vector128<float> Mul(Vector128<float> a, Vector128<float> b) => AdvSimd.Multiply(a, b);
    public static Vector128<float> Div(Vector128<float> a, Vector128<float> b) => AdvSimd.Arm64.Divide(a, b);
    public static Vector128<float> Fmadd(Vector128<float> a, Vector128<float> b, Vector128<float> c) => AdvSimd.FusedMultiplyAdd(c, a, b);
    public static Vector128<float> Fnmadd(Vector128<float> a, Vector128<float> b, Vector128<float> c) => AdvSimd.FusedMultiplySubtract(c, a, b);
    public static Vector128<float> Min(Vector128<float> a, Vector128<float> b) => AdvSimd.Min(a, b);
    public static Vector128<float> Max(Vector128<float> a, Vector128<float> b) => AdvSimd.Max(a, b);
    public static Vector128<float> Round(Vector128<float> a) => AdvSimd.RoundToNearest(a);
    public static Vector128<float> And(Vector128<float> a, Vector128<float> b) => a & b;
    public static Vector128<float> Or(Vector128<float> a, Vector128<float> b) => a | b;
    public static Vector128<float> AndNot(Vector128<float> a, Vector128<float> b) => Vector128.AndNot(b, a);
    public static Vector128<float> Sll(Vector128<float> a, [ConstantExpected] byte bits) => Vector128.ShiftLeft(a.AsInt32(), bits).AsSingle();
    public static Vector128<float> Sra(Vector128<float> a, [ConstantExpected] byte bits) => Vector128.ShiftRightArithmetic(a.AsInt32(), bits).AsSingle();
    public static Vector128<float> CmpEq(Vector128<float> a, Vector128<float> b) => Vector128.Equals(a, b);
    public static Vector128<float> CmpGe(Vector128<float> a, Vector128<float> b) => Vector128.GreaterThanOrEqual(a, b);
    public static Vector128<float> CmpNeq(Vector128<float> a, Vector128<float> b) => Vector128.AndNot(Vector128.Equals(a, a) & Vector128.Equals(b, b), Vector128.Equals(a, b));
    public static Vector128<float> Rsqrt(Vector128<float> a) => throw new NotSupportedException();
    public static Vector128<float> SignedGetExp(Vector128<float> a) => XnnSimd.SignedGetExpBits<XSNeon, Vector128<float>>(a);
    public static Vector128<float> Ftz(Vector128<float> a) => XnnUnary.Ftz(a);
}

internal static class XnnSimd
{
    /// <summary>vlog's integer <c>xnn_signed_getexp_f32</c> (fma3 / avx2 / sse2 / neon): (sign|exp >> 8 arithmetic | 256.0f) - 383.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static TV SignedGetExpBits<TS, TV>(TV a) where TS : IXnnSimd<TV> where TV : struct
    {
        a = TS.Or(TS.And(TS.CmpEq(a, TS.C(0f)), TS.C(-0.0f)), a);
        var exp = TS.Sra(TS.And(a, TS.CI(unchecked((int)0xFF800000))), 8);
        return TS.Sub(TS.Or(TS.C(256.0f), exp), TS.C(383.0f));
    }
}

/// <summary>An XNNPACK unary micro-kernel family: one method per x86 / ARM tier that XNNPACK distinguishes.</summary>
internal interface IXnnUnaryKernel
{
    static abstract Vector512<float> Avx512(Vector512<float> x, Vector512<float> p);
    /// <summary>The AVX2 + FMA3 tier (XNNPACK's fma3 / avx2 kernel).</summary>
    static abstract Vector256<float> Fma3(Vector256<float> x, Vector256<float> p);
    static virtual bool HasAvx => false;
    static virtual Vector256<float> Avx(Vector256<float> x, Vector256<float> p) => throw new NotSupportedException();
    static virtual bool HasSse2 => false;
    static virtual Vector128<float> Sse2(Vector128<float> x, Vector128<float> p) => throw new NotSupportedException();
    static virtual bool HasNeon => false;
    static virtual Vector128<float> Neon(Vector128<float> x, Vector128<float> p) => throw new NotSupportedException();
    /// <summary>False for kernels that pass some inputs through without arithmetic (FTZ / DAZ then leave them alone).</summary>
    static virtual bool FlushDenormals => true;
    /// <summary>False where DAZ on the input cannot change the (flushed) output: a subnormal input then gives the
    /// same result as a zero of its sign, or a subnormal result that the output flush zeroes. Saves the input flush.</summary>
    static virtual bool FlushInput => true;
    /// <summary>False where the output cannot be subnormal once the input is flushed (log, rsqrt, sqrt).</summary>
    static virtual bool FlushOutput => true;
    /// <summary>True if <see cref="Avx512Ftz"/> is XNNPACK's avx512f instruction sequence as such, for use while MXCSR
    /// FTZ + DAZ are set (<see cref="XnnFpu"/>), without the emulation of FTZ / DAZ that <see cref="Avx512"/> carries.</summary>
    static virtual bool HasAvx512Ftz => false;
    static virtual Vector512<float> Avx512Ftz(Vector512<float> x, Vector512<float> p) => throw new NotSupportedException();
}

public static unsafe class XnnUnary
{
    /// <summary>True when XNNPACK would pick an FMA variant (avx512f / fma3 / neon); otherwise the avx / sse2
    /// variants multiply and add separately (and clamp some functions at a smaller |x|).</summary>
    public static bool HasFma => Fma.IsSupported || AdvSimd.Arm64.IsSupported;

    // Same split as Elementwise.Unary (the builtin path and the binary ops): the next op then finds its input rows in
    // the same core's cache.
    private const int ParallelThreshold = 1 << 14;

    private enum Tier { None, Avx512, Fma3, Avx, Sse2, Neon }

    /// <summary>Test hook: run the FTZ / DAZ emulation even where MXCSR can be set.</summary>
    internal static bool SoftwareFtz;

    // Where MXCSR can be set (XnnFpu.Available), the kernels run under FTZ + DAZ like XNNPACK's operators: the output
    // flush around them (K512 / K256 / K128) is then skipped (the hardware flushes arithmetic results, and lanes passed
    // through bitwise ops come from the flushed input), and kernels with an Avx512Ftz variant run XNNPACK's
    // instructions as such; elsewhere they emulate FTZ / DAZ. Same results either way.

    private static Tier Select<TK>() where TK : IXnnUnaryKernel
    {
        // XNNPACK takes its avx512f variant on every AVX-512 CPU (some differ from fma3 in a few lanes), also where .NET
        // does not accelerate Vector512 (Simd512).
        if (Simd512.IsSupported) return Tier.Avx512;
        if (Fma.IsSupported && Avx2.IsSupported) return Tier.Fma3;
        if (System.Runtime.Intrinsics.X86.Avx.IsSupported && TK.HasAvx) return Tier.Avx;
        if (System.Runtime.Intrinsics.X86.Sse2.IsSupported && TK.HasSse2) return Tier.Sse2;
        if (AdvSimd.Arm64.IsSupported && TK.HasNeon) return Tier.Neon;
        return Tier.None;
    }

    /// <summary>Whether XNNPACK's kernel for <typeparamref name="TK"/> is available on this machine.</summary>
    private static bool Supported<TK>() where TK : IXnnUnaryKernel => Select<TK>() != Tier.None;

    private struct Task<TK> : IRangeTask where TK : IXnnUnaryKernel
    {
        public float* X, Y;
        public float P;
        public Tier T;
        public bool Hw;
        public readonly void Run(long s, long e) => Range<TK>(T, X + s, Y + s, (int)(e - s), P, Hw);
    }

    /// <summary>Runs the kernel over x into y (in place allowed); false when no XNNPACK tier applies here.</summary>
    private static bool Run<TK>(ReadOnlySpan<float> x, Span<float> y, float p, CpuBackendContext? ctx) where TK : IXnnUnaryKernel
    {
        var tier = Select<TK>();
        if (tier == Tier.None) return false;
        int n = Math.Min(x.Length, y.Length);
        bool hw = XnnFpu.Available && tier != Tier.Neon && !SoftwareFtz;
        using var ftz = hw ? XnnFpu.Enter() : default; // the pool sets FTZ + DAZ on its workers too
        fixed (float* px = x)
        fixed (float* py = y)
        {
            if (ctx != null && n >= ParallelThreshold && ctx.EffectiveNumThreads > 1)
            {
                int tasks = Math.Min(ctx.EffectiveNumThreads, n / (ParallelThreshold / 4));
                var task = new Task<TK> { X = px, Y = py, P = p, T = tier, Hw = hw };
                ctx.ExecuteRanges(tasks, n, ref task);
            }
            else Range<TK>(tier, px, py, n, p, hw);
        }
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Range<TK>(Tier tier, float* x, float* y, int n, float p, bool hw) where TK : IXnnUnaryKernel
    {
        int i = 0;
        // The tail runs the same vector code on a zero-padded copy (XNNPACK's masked tail load / store).
        float* buf = stackalloc float[16];
        switch (tier)
        {
            case Tier.Avx512 when hw:
            {
                var vp = Vector512.Create(p);
                for (; i <= n - 16; i += 16) K512Hw<TK>(Vector512.Load(x + i), vp).Store(y + i);
                if (i < n)
                {
                    Tail(x + i, buf, n - i, 16);
                    K512Hw<TK>(Vector512.Load(buf), vp).Store(buf);
                    new Span<float>(buf, n - i).CopyTo(new Span<float>(y + i, n - i));
                }
                break;
            }
            case Tier.Avx512:
            {
                var vp = Vector512.Create(p);
                for (; i <= n - 16; i += 16) K512<TK>(Vector512.Load(x + i), vp).Store(y + i);
                if (i < n)
                {
                    Tail(x + i, buf, n - i, 16);
                    K512<TK>(Vector512.Load(buf), vp).Store(buf);
                    new Span<float>(buf, n - i).CopyTo(new Span<float>(y + i, n - i));
                }
                break;
            }
            case Tier.Fma3:
            case Tier.Avx:
            {
                var vp = Vector256.Create(p);
                bool fma = tier == Tier.Fma3, f = TK.FlushDenormals, fo = f && !hw;
                for (; i <= n - 8; i += 8) K256<TK>(Vector256.Load(x + i), vp, fma, f, fo).Store(y + i);
                if (i < n)
                {
                    Tail(x + i, buf, n - i, 8);
                    K256<TK>(Vector256.Load(buf), vp, fma, f, fo).Store(buf);
                    new Span<float>(buf, n - i).CopyTo(new Span<float>(y + i, n - i));
                }
                break;
            }
            case Tier.Sse2:
            case Tier.Neon:
            {
                var vp = Vector128.Create(p);
                bool neon = tier == Tier.Neon, f = TK.FlushDenormals, fo = f && !hw;
                for (; i <= n - 4; i += 4) K128<TK>(Vector128.Load(x + i), vp, neon, f, fo).Store(y + i);
                if (i < n)
                {
                    Tail(x + i, buf, n - i, 4);
                    K128<TK>(Vector128.Load(buf), vp, neon, f, fo).Store(buf);
                    new Span<float>(buf, n - i).CopyTo(new Span<float>(y + i, n - i));
                }
                break;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> K512Hw<TK>(Vector512<float> x, Vector512<float> p) where TK : IXnnUnaryKernel
    {
        if (TK.HasAvx512Ftz) return TK.Avx512Ftz(x, p);
        // The input flush stays: kernels pass some lanes through bitwise ops (no DAZ) where XNNPACK multiplies.
        if (TK.FlushDenormals && TK.FlushInput) x = Ftz(x);
        return TK.Avx512(x, p);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> K512<TK>(Vector512<float> x, Vector512<float> p) where TK : IXnnUnaryKernel
    {
        if (TK.FlushDenormals && TK.FlushInput) x = Ftz(x);
        var y = TK.Avx512(x, p);
        return TK.FlushDenormals && TK.FlushOutput ? Ftz(y) : y;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> K256<TK>(Vector256<float> x, Vector256<float> p, bool fma, bool flush, bool flushOut) where TK : IXnnUnaryKernel
    {
        if (flush && TK.FlushInput) x = Ftz(x);
        var y = fma ? TK.Fma3(x, p) : TK.Avx(x, p);
        return flushOut && TK.FlushOutput ? Ftz(y) : y;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> K128<TK>(Vector128<float> x, Vector128<float> p, bool neon, bool flush, bool flushOut) where TK : IXnnUnaryKernel
    {
        if (flush && TK.FlushInput) x = Ftz(x);
        var y = neon ? TK.Neon(x, p) : TK.Sse2(x, p);
        return flushOut && TK.FlushOutput ? Ftz(y) : y;
    }

    private const float FltMin = 1.17549435e-38f; // 2^-126

    // FTZ / DAZ: clear the magnitude bits of lanes with |x| < FLT_MIN (NaN compares false and is kept).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector512<float> Ftz(Vector512<float> a) =>
        Vector512.ConditionalSelect(Vector512.LessThan(Vector512.Abs(a), Vector512.Create(FltMin)), a & Vector512.Create(-0.0f), a);
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> Ftz(Vector256<float> a) =>
        Vector256.ConditionalSelect(Vector256.LessThan(Vector256.Abs(a), Vector256.Create(FltMin)), a & Vector256.Create(-0.0f), a);
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<float> Ftz(Vector128<float> a) =>
        Vector128.ConditionalSelect(Vector128.LessThan(Vector128.Abs(a), Vector128.Create(FltMin)), a & Vector128.Create(-0.0f), a);

    private static float Ftz(float a) => MathF.Abs(a) < FltMin ? MathF.CopySign(0f, a) : a;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Tail(float* src, float* buf, int count, int width)
    {
        new Span<float>(buf, width).Clear();
        new ReadOnlySpan<float>(src, count).CopyTo(new Span<float>(buf, count));
    }

    // ---- public entry points (false: no XNNPACK kernel for this machine, use the caller's fallback) ----

    /// <summary>y = tanh(x) as xnn_f32_vtanh_ukernel__*_rational_9_8_div computes it.</summary>
    public static bool Tanh(ReadOnlySpan<float> x, Span<float> y, CpuBackendContext? ctx = null) => Run<TanhK>(x, y, 0f, ctx);
    /// <summary>GELU (erf form) as xnn_f32_vgelu_ukernel__*_rational_12_10_div.</summary>
    public static bool Gelu(ReadOnlySpan<float> x, Span<float> y, CpuBackendContext? ctx = null) => Run<GeluK>(x, y, 0f, ctx);
    /// <summary>GELU (tanh approximation) as xnn_f32_vapproxgelu_ukernel__*_rational_12_10_div.</summary>
    public static bool ApproxGelu(ReadOnlySpan<float> x, Span<float> y, CpuBackendContext? ctx = null) => Run<ApproxGeluK>(x, y, 0f, ctx);
    public static bool Exp(ReadOnlySpan<float> x, Span<float> y, CpuBackendContext? ctx = null) => Run<ExpK>(x, y, 0f, ctx);
    public static bool Log(ReadOnlySpan<float> x, Span<float> y, CpuBackendContext? ctx = null) => Run<LogK>(x, y, 0f, ctx);
    public static bool Sin(ReadOnlySpan<float> x, Span<float> y, CpuBackendContext? ctx = null) => Run<SinK>(x, y, 0f, ctx);
    public static bool Cos(ReadOnlySpan<float> x, Span<float> y, CpuBackendContext? ctx = null) => Run<CosK>(x, y, 0f, ctx);
    public static bool HardSwish(ReadOnlySpan<float> x, Span<float> y, CpuBackendContext? ctx = null) => Run<HardSwishK>(x, y, 0f, ctx);
    public static bool Rsqrt(ReadOnlySpan<float> x, Span<float> y, CpuBackendContext? ctx = null) => Run<RsqrtK>(x, y, 0f, ctx);
    public static bool Sqrt(ReadOnlySpan<float> x, Span<float> y, CpuBackendContext? ctx = null) => Run<SqrtK>(x, y, 0f, ctx);
    /// <summary>LOGISTIC as xnn_f32_vsigmoid_ukernel__avx512f_rr2_lut32_p2_perm2_scalef_div / avx2_rr1_p5_div.</summary>
    public static bool Sigmoid(ReadOnlySpan<float> x, Span<float> y, CpuBackendContext? ctx = null) => Run<SigmoidK>(x, y, 0f, ctx);
    /// <summary>ELU (prescale = beta = 1) as xnn_f32_velu_ukernel__avx512f_rr1_p6 / avx2_rr1_lut4_p4_perm /
    /// avx_rr2_lut4_p4_perm / sse2_rr2_lut16_p3.</summary>
    public static bool Elu(ReadOnlySpan<float> x, Span<float> y, float alpha, CpuBackendContext? ctx = null) => Run<EluK>(x, y, alpha, ctx);
    /// <summary>LEAKY_RELU as xnn_f32_vlrelu_ukernel__{avx512f,avx,sse}.</summary>
    public static bool LeakyRelu(ReadOnlySpan<float> x, Span<float> y, float slope, CpuBackendContext? ctx = null) => Run<LeakyReluK>(x, y, slope, ctx);

    // ---- rational-9-8 tanh ----
    private readonly struct TanhK : IXnnUnaryKernel
    {
        public static bool FlushInput => false;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Avx512(Vector512<float> x, Vector512<float> p) => Core<XS512, Vector512<float>>(x);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Fma3(Vector256<float> x, Vector256<float> p) => Core<XS256Fma, Vector256<float>>(x);
        public static bool HasAvx => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Avx(Vector256<float> x, Vector256<float> p) => Core<XS256, Vector256<float>>(x);
        public static bool HasSse2 => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Sse2(Vector128<float> x, Vector128<float> p) => Core<XS128, Vector128<float>>(x);
        public static bool HasNeon => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Neon(Vector128<float> x, Vector128<float> p) => Core<XSNeon, Vector128<float>>(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static TV Core<TS, TV>(TV vx) where TS : IXnnSimd<TV> where TV : struct
        {
            float maxX = TS.NativeFma ? 7.9807181358e+00f : 7.8522667885e+00f;
            vx = TS.Min(TS.C(maxX), vx);
            vx = TS.Max(TS.C(-maxX), vx);
            var vx2 = TS.Mul(vx, vx);
            var vp = TS.Fmadd(vx2, TS.C(1.4248920266e-08f), TS.C(2.1235626264e-05f));
            vp = TS.Fmadd(vx2, vp, TS.C(3.5330520477e-03f));
            vp = TS.Fmadd(vx2, vp, TS.C(1.3412411511e-01f));
            vp = TS.Fmadd(vx2, vp, TS.C(1.0f));
            vp = TS.Mul(vx, vp);
            var vq = TS.Fmadd(vx2, TS.C(8.1365948290e-07f), TS.C(3.3472978976e-04f));
            vq = TS.Fmadd(vx2, vq, TS.C(2.6018999517e-02f));
            vq = TS.Fmadd(vx2, vq, TS.C(4.6745735407e-01f));
            vq = TS.Fmadd(vx2, vq, TS.C(1.0f));
            return TS.Div(vp, vq);
        }
    }

    // ---- rational-12-10 gelu: 0.5 x (1 + erf(x / sqrt 2)) ----
    private readonly struct GeluK : IXnnUnaryKernel
    {
        public static bool FlushInput => false;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Avx512(Vector512<float> x, Vector512<float> p) => Core<XS512, Vector512<float>>(x);
        public static bool HasAvx512Ftz => true;
        /// <summary>Under MXCSR FTZ + DAZ the hardware flushes x · 0.5 itself (no HalfFtz).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Avx512Ftz(Vector512<float> x, Vector512<float> p) => Core<XS512, Vector512<float>>(x, hw: true);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Fma3(Vector256<float> x, Vector256<float> p) => Core<XS256Fma, Vector256<float>>(x);
        public static bool HasAvx => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Avx(Vector256<float> x, Vector256<float> p) => Core<XS256, Vector256<float>>(x);
        public static bool HasSse2 => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Sse2(Vector128<float> x, Vector128<float> p) => Core<XS128, Vector128<float>>(x);
        public static bool HasNeon => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Neon(Vector128<float> x, Vector128<float> p) => Core<XSNeon, Vector128<float>>(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static TV Core<TS, TV>(TV vxOrig, bool hw = false) where TS : IXnnSimd<TV> where TV : struct
        {
            var vmaxAbs = TS.C(TS.NativeFma ? 5.1638283730e+00f : 5.1158981323e+00f);
            var vx = TS.Min(vmaxAbs, vxOrig);
            vx = TS.Max(TS.Sub(TS.C(0f), vmaxAbs), vx); // xnn_neg_f32
            var vx2 = TS.Mul(vx, vx);
            var vp = TS.Fmadd(vx2, TS.C(4.5835321316e-08f), TS.C(1.2609783880e-05f));
            vp = TS.Fmadd(vx2, vp, TS.C(3.2973114867e-04f));
            vp = TS.Fmadd(vx2, vp, TS.C(9.3065137044e-03f));
            vp = TS.Fmadd(vx2, vp, TS.C(6.6972173750e-02f));
            vp = TS.Fmadd(vx2, vp, TS.C(7.9788452387e-01f));
            vp = TS.Mul(vx, vp);
            var vq = TS.Fmadd(vx2, TS.C(1.1988805682e-06f), TS.C(7.2267655923e-05f));
            vq = TS.Fmadd(vx2, vq, TS.C(1.8622842617e-03f));
            vq = TS.Fmadd(vx2, vq, TS.C(2.8431978077e-02f));
            vq = TS.Fmadd(vx2, vq, TS.C(2.5060352683e-01f));
            vq = TS.Fmadd(vx2, vq, TS.C(1.0f));
            var verf = TS.Div(vp, vq);
            return TS.Mul(hw ? TS.Mul(vxOrig, TS.C(0.5f)) : HalfFtz<TS, TV>(vxOrig), TS.Add(verf, TS.C(1.0f)));
        }
    }

    /// <summary>x * 0.5 under FTZ: FTZ flushes a result that is tiny at full precision (rounded to 24 bits with an
    /// unbounded exponent), so x = ±0x00FFFFFF, whose half (2 - 2^-23) * 2^-127 only rounds up to FLT_MIN in the
    /// subnormal format, gives ±0 too; smaller results are subnormal and flushed by the output flush.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TV HalfFtz<TS, TV>(TV vx) where TS : IXnnSimd<TV> where TV : struct
    {
        return HalfTinyToZero<TS, TV>(vx, TS.Mul(vx, TS.C(0.5f)));
    }

    /// <summary>Lanes of <paramref name="vy"/> (≈ x / 2 for tiny x) where |x| &lt;= 0x00FFFFFF (|x| &lt; 2^-125) become
    /// ±0 with the sign of x: XNNPACK's x / 2 is tiny there and FTZ flushes it. NaN x is kept.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TV HalfTinyToZero<TS, TV>(TV vx, TV vy) where TS : IXnnSimd<TV> where TV : struct
    {
        var vtiny = TS.CmpGe(TS.CI(0x00FFFFFF), TS.And(vx, TS.CI(0x7FFFFFFF)));
        return TS.Or(TS.AndNot(vtiny, vy), TS.And(vtiny, TS.And(vx, TS.C(-0.0f))));
    }

    // ---- rational-12-10 approxgelu: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) ----
    private readonly struct ApproxGeluK : IXnnUnaryKernel
    {
        public static bool FlushInput => false;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Avx512(Vector512<float> x, Vector512<float> p) => Core<XS512, Vector512<float>>(x);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Fma3(Vector256<float> x, Vector256<float> p) => Core<XS256Fma, Vector256<float>>(x);
        public static bool HasAvx => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Avx(Vector256<float> x, Vector256<float> p) => Core<XS256, Vector256<float>>(x);
        public static bool HasSse2 => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Sse2(Vector128<float> x, Vector128<float> p) => Core<XS128, Vector128<float>>(x);
        public static bool HasNeon => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Neon(Vector128<float> x, Vector128<float> p) => Core<XSNeon, Vector128<float>>(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static TV Core<TS, TV>(TV vxOrig) where TS : IXnnSimd<TV> where TV : struct
        {
            float maxX = TS.NativeFma ? 4.84974098e+00f : 4.86115026e+00f;
            var vx = TS.Min(TS.C(maxX), vxOrig);
            vx = TS.Max(TS.C(-maxX), vx);
            var vx2 = TS.Mul(vx, vx);
            var vp = TS.Fmadd(vx2, TS.C(4.9544411240e-08f), TS.C(1.4302649106e-05f));
            vp = TS.Fmadd(vx2, vp, TS.C(2.6887017884e-04f));
            vp = TS.Fmadd(vx2, vp, TS.C(7.2898347862e-03f));
            vp = TS.Fmadd(vx2, vp, TS.C(6.0803253204e-02f));
            vp = TS.Fmadd(vx2, vp, TS.C(7.9788458347e-01f));
            vp = TS.Mul(vx, vp);
            var vq = TS.Fmadd(vx2, TS.C(1.3433452750e-06f), TS.C(7.6477612311e-05f));
            vq = TS.Fmadd(vx2, vq, TS.C(1.3060354395e-03f));
            vq = TS.Fmadd(vx2, vq, TS.C(2.4381054565e-02f));
            vq = TS.Fmadd(vx2, vq, TS.C(2.4369759858e-01f));
            vq = TS.Fmadd(vx2, vq, TS.C(1.0f));
            var verf = TS.Div(vp, vq);
            return TS.Mul(HalfFtz<TS, TV>(vxOrig), TS.Add(verf, TS.C(1.0f)));
        }
    }

    // ---- rational-3-2 exp: 2^round(x log2 e) * 2^r, 2^r - 1 ~ p(r) / q(r) ----
    private readonly struct ExpK : IXnnUnaryKernel
    {
        public static bool FlushInput => false;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Avx512(Vector512<float> x, Vector512<float> p) => Core<XS512, Vector512<float>>(x);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Fma3(Vector256<float> x, Vector256<float> p) => Core<XS256Fma, Vector256<float>>(x);
        public static bool HasAvx => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Avx(Vector256<float> x, Vector256<float> p) => Core<XS256, Vector256<float>>(x);
        public static bool HasSse2 => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Sse2(Vector128<float> x, Vector128<float> p) => Core<XS128, Vector128<float>>(x);
        public static bool HasNeon => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Neon(Vector128<float> x, Vector128<float> p) => Core<XSNeon, Vector128<float>>(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static TV Core<TS, TV>(TV vx) where TS : IXnnSimd<TV> where TV : struct
        {
            var vzPrime = TS.Mul(vx, TS.C(1.44269504089f));
            vzPrime = TS.Min(TS.C(128.0f), TS.Max(TS.C(-127.0f), vzPrime));
            // xnn_qd_round_f32: (magic + x) - magic, magic = 2^23 + 2^22.
            var vz = TS.Sub(TS.Add(TS.C(12582912.0f), vzPrime), TS.C(12582912.0f));
            var vr = TS.Sub(vzPrime, vz);
            // xnn_setexp_f32: (z + 2^23 + 127) << 23.
            var v2z = TS.Sll(TS.Add(vz, TS.C(8388735.0f)), 23);
            var vp = TS.Fmadd(vr, TS.C(5.5375634693e-03f), TS.C(4.8078041524e-02f));
            vp = TS.Fmadd(vr, vp, TS.C(6.9314718246e-01f));
            vp = TS.Mul(vr, vp);
            var vq = TS.Fmadd(vr, TS.C(2.3987604305e-02f), TS.C(-2.7721086144e-01f));
            vq = TS.Fmadd(vr, vq, TS.C(1.0f));
            var v2r = TS.Add(TS.Div(vp, vq), TS.C(1.0f));
            return TS.Mul(v2z, v2r);
        }
    }

    // ---- rational-3-3 log: exponent * ln 2 + log1p(mantissa / sqrt 2 - 1) ~ p / q ----
    private readonly struct LogK : IXnnUnaryKernel
    {
        public static bool FlushOutput => false;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Avx512(Vector512<float> x, Vector512<float> p) => Core<XS512, Vector512<float>>(x);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Fma3(Vector256<float> x, Vector256<float> p) => Core<XS256Fma, Vector256<float>>(x);
        // Without AVX2 XNNPACK runs the sse2 kernel (there is no avx log kernel).
        public static bool HasSse2 => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Sse2(Vector128<float> x, Vector128<float> p) => Core<XS128, Vector128<float>>(x);
        // Lanes differ from fma3 only for non-positive, denormal or infinite inputs (vgetexpps vs the integer trick).
        // aarch64: neon_rational_3_3_div, the fma3 template with NEON's fused multiply-adds.
        public static bool HasNeon => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Neon(Vector128<float> x, Vector128<float> p) => Core<XSNeon, Vector128<float>>(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static TV Core<TS, TV>(TV vx) where TS : IXnnSimd<TV> where TV : struct
        {
            var vone = TS.C(1.0f);
            vx = TS.Mul(vx, TS.C((float)1.4142134190e+00));
            var vexp = TS.SignedGetExp(vx);
            vx = TS.Or(TS.And(vx, TS.CI(0x007FFFFF)), vone);
            vx = TS.Sub(TS.Mul(vx, TS.C((float)7.0710688829e-01)), vone);
            var vp = TS.Fmadd(vx, TS.C((float)1.824996918440e-01), vone);
            vp = TS.Fmadd(vx, vp, vone);
            vp = TS.Mul(vx, vp);
            var vq = TS.Fmadd(vx, TS.C((float)0.049584995955), TS.C((float)0.599170029163));
            vq = TS.Fmadd(vx, vq, TS.C(1.5f));
            vq = TS.Fmadd(vx, vq, vone);
            var vy = TS.Div(vp, vq);
            return TS.Fmadd(vexp, TS.C((float)0.69314718055994531), vy);
        }
    }

    // ---- rational-5-4 sin / cos: reduce by multiples of 2 pi, fold into [-pi/2, pi/2], p / q ----
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TV SinCos<TS, TV>(TV vx, bool cos) where TS : IXnnSimd<TV> where TV : struct
    {
        var vpi = TS.C(3.1415927f);
        var vxDiv2pi = TS.Round(TS.Mul(vx, TS.C(0.15915494f)));
        vx = TS.Fnmadd(vxDiv2pi, TS.C(6.28125f), vx);
        vx = TS.Fnmadd(vxDiv2pi, TS.C((float)1.9353072e-3), vx);
        if (cos) vx = TS.Add(TS.Sub(TS.C(1.5707963705e+00f), vx), TS.C(-4.3711388e-08f));
        vx = TS.Min(vx, TS.Sub(vpi, vx));
        vx = TS.Max(vx, TS.Sub(TS.Sub(TS.C(0f), vpi), vx));
        vx = TS.Min(vx, TS.Sub(vpi, vx));
        var vx2 = TS.Mul(vx, vx);
        var vp = TS.Fmadd(vx2, TS.C(3.2340581529e-03f), TS.C(-1.3314664364e-01f));
        vp = TS.Fmadd(vx2, vp, TS.C(1.0f));
        vp = TS.Mul(vx, vp);
        var vq = TS.Fmadd(vx2, TS.C(4.8770775902e-04f), TS.C(3.3519912511e-02f));
        vq = TS.Fmadd(vx2, vq, TS.C(1.0f));
        return TS.Div(vp, vq);
    }

    private readonly struct SinK : IXnnUnaryKernel
    {
        // Needs the input flush: DAZ turns -subnormal into -0, which the 2 pi reduction maps to +0.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Avx512(Vector512<float> x, Vector512<float> p) => SinCos<XS512, Vector512<float>>(x, false);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Fma3(Vector256<float> x, Vector256<float> p) => SinCos<XS256Fma, Vector256<float>>(x, false);
        public static bool HasAvx => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Avx(Vector256<float> x, Vector256<float> p) => SinCos<XS256, Vector256<float>>(x, false);
        public static bool HasSse2 => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Sse2(Vector128<float> x, Vector128<float> p) => SinCos<XS128, Vector128<float>>(x, false);
        public static bool HasNeon => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Neon(Vector128<float> x, Vector128<float> p) => SinCos<XSNeon, Vector128<float>>(x, false);
    }

    private readonly struct CosK : IXnnUnaryKernel
    {
        public static bool FlushInput => false;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Avx512(Vector512<float> x, Vector512<float> p) => SinCos<XS512, Vector512<float>>(x, true);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Fma3(Vector256<float> x, Vector256<float> p) => SinCos<XS256Fma, Vector256<float>>(x, true);
        public static bool HasAvx => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Avx(Vector256<float> x, Vector256<float> p) => SinCos<XS256, Vector256<float>>(x, true);
        public static bool HasSse2 => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Sse2(Vector128<float> x, Vector128<float> p) => SinCos<XS128, Vector128<float>>(x, true);
        public static bool HasNeon => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Neon(Vector128<float> x, Vector128<float> p) => SinCos<XSNeon, Vector128<float>>(x, true);
    }

    // ---- hswish: x * clamp(x / 6 + 1/2, 0, 1) ----
    private readonly struct HardSwishK : IXnnUnaryKernel
    {
        public static bool FlushInput => false;
        // y = x · clamp(x / 6 + 1/2, 0, 1) is tiny only for |x| < 2^-125 (the factor is >= ~2^-49 unless 0, and 1/2
        // for tiny x), the lanes HalfTinyToZero already zeroes with the sign of x (that of y): no output flush.
        public static bool FlushOutput => false;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Avx512(Vector512<float> x, Vector512<float> p) => Core<XS512, Vector512<float>>(x);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Fma3(Vector256<float> x, Vector256<float> p) => Core<XS256Fma, Vector256<float>>(x);
        public static bool HasAvx => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Avx(Vector256<float> x, Vector256<float> p) => Core<XS256, Vector256<float>>(x);
        public static bool HasSse2 => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Sse2(Vector128<float> x, Vector128<float> p) => Core<XS128, Vector128<float>>(x);
        public static bool HasNeon => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Neon(Vector128<float> x, Vector128<float> p) => Core<XSNeon, Vector128<float>>(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static TV Core<TS, TV>(TV vx) where TS : IXnnSimd<TV> where TV : struct
        {
            var vacc = TS.Fmadd(vx, TS.CI(0x3E2AAAAB) /* 0x1.555556p-3f */, TS.C(0.5f));
            vacc = TS.Max(vacc, TS.C(0f));
            vacc = TS.Min(vacc, TS.C(1.0f));
            // For tiny x, vacc = 0.5 exactly: x = ±0x00FFFFFF gives ±0 under FTZ (see HalfFtz).
            return HalfTinyToZero<TS, TV>(vx, TS.Mul(vacc, vx));
        }
    }

    // ---- rsqrt: rsqrt estimate + one Newton-Raphson step (avx512f: vrsqrt14ps; avx / sse2: vrsqrtps) ----
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TV RsqrtNr<TS, TV>(TV vx) where TS : IXnnSimd<TV> where TV : struct
    {
        var vy = TS.Rsqrt(vx);
        // y * y underflows for x > 2^126; FTZ then makes the step y + y / 2. (y * y >= 0: keep lanes >= FLT_MIN.)
        var vt1 = TS.Mul(vy, vy);
        vt1 = TS.And(vt1, TS.CmpGe(vt1, TS.C(1.17549435e-38f)));
        var vt2 = TS.Mul(vx, vt1);
        var vt3 = TS.Sub(vt2, TS.C(1.0f));
        var vt4 = TS.Mul(TS.C(0.5f), vy);
        var vt5 = TS.Mul(vt3, vt4);
        return TS.Sub(vy, vt5);
    }

    private readonly struct RsqrtK : IXnnUnaryKernel
    {
        public static bool FlushOutput => false;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Avx512(Vector512<float> x, Vector512<float> p) => Core<XS512, Vector512<float>>(x);
        // XNNPACK has no fma3 rsqrt kernel: the AVX one (no FMA in it) runs on AVX2 machines too.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Fma3(Vector256<float> x, Vector256<float> p) => Core<XS256, Vector256<float>>(x);
        public static bool HasAvx => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Avx(Vector256<float> x, Vector256<float> p) => Core<XS256, Vector256<float>>(x);
        public static bool HasSse2 => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Sse2(Vector128<float> x, Vector128<float> p) => Core<XS128, Vector128<float>>(x);
        // aarch64 has no rsqrt-estimate kernel in the default configuration: scalar_sqrt_u4, 1 / sqrtf(x).
        public static bool HasNeon => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Neon(Vector128<float> x, Vector128<float> p) =>
            AdvSimd.Arm64.Divide(Vector128.Create(1.0f), AdvSimd.Arm64.Sqrt(x));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static TV Core<TS, TV>(TV vx) where TS : IXnnSimd<TV> where TV : struct =>
            TS.AndNot(TS.CmpEq(TS.C(float.PositiveInfinity), vx), RsqrtNr<TS, TV>(vx));
    }

    private readonly struct SqrtK : IXnnUnaryKernel
    {
        public static bool FlushOutput => false;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Avx512(Vector512<float> x, Vector512<float> p) => Core<XS512, Vector512<float>>(x);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Fma3(Vector256<float> x, Vector256<float> p) => Core<XS256, Vector256<float>>(x);
        public static bool HasAvx => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Avx(Vector256<float> x, Vector256<float> p) => Core<XS256, Vector256<float>>(x);
        public static bool HasSse2 => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Sse2(Vector128<float> x, Vector128<float> p) => Core<XS128, Vector128<float>>(x);
        /// <summary>aarch64_neon_sqrt: vsqrtq_f32 (correctly rounded).</summary>
        public static bool HasNeon => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Neon(Vector128<float> x, Vector128<float> p) => AdvSimd.Arm64.Sqrt(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static TV Core<TS, TV>(TV vx) where TS : IXnnSimd<TV> where TV : struct
        {
            var vinf = TS.C(float.PositiveInfinity);
            var vzeroMask = TS.CmpNeq(vx, TS.C(0f));
            var vt7 = TS.And(vzeroMask, RsqrtNr<TS, TV>(vx));
            var vy = TS.Mul(vx, vt7);
            var vinfMask = TS.CmpEq(vinf, vx);
            return TS.Or(TS.AndNot(vinfMask, vy), TS.And(vinfMask, vinf));
        }
    }

    // ---- sigmoid ----
    // 2^(k/32), k = 0..31 (XNNPACK's xnn_table_exp2_k_over_32), as vector constants (the JIT folds them; a static readonly field costs a class-init check per use in
    // the AggressiveOptimization loops).
    private static Vector512<float> SigTableLo
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => Vector512.Create(0x3f800000u, 0x3f82cd87u, 0x3f85aac3u, 0x3f88980fu, 0x3f8b95c2u, 0x3f8ea43au, 0x3f91c3d3u, 0x3f94f4f0u,
            0x3f9837f0u, 0x3f9b8d3au, 0x3f9ef532u, 0x3fa27043u, 0x3fa5fed7u, 0x3fa9a15bu, 0x3fad583fu, 0x3fb123f6u).AsSingle();
    }
    private static Vector512<float> SigTableHi
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => Vector512.Create(0x3fb504f3u, 0x3fb8fbafu, 0x3fbd08a4u, 0x3fc12c4du, 0x3fc5672au, 0x3fc9b9beu, 0x3fce248cu, 0x3fd2a81eu,
            0x3fd744fdu, 0x3fdbfbb8u, 0x3fe0ccdfu, 0x3fe5b907u, 0x3feac0c7u, 0x3fefe4bau, 0x3ff5257du, 0x3ffa83b3u).AsSingle();
    }

    private static float F(uint bits) => BitConverter.UInt32BitsToSingle(bits);

    private readonly struct SigmoidK : IXnnUnaryKernel
    {
        public static bool FlushInput => false;
        public static bool HasAvx512Ftz => true;

        /// <summary>xnn_f32_vsigmoid_ukernel__avx512f_rr2_lut32_p2_perm2_scalef_div as XNNPACK runs it (under FTZ + DAZ).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Avx512Ftz(Vector512<float> vx, Vector512<float> unused)
        {
            var vone = Vector512.Create(1.0f);
            var vmagic = Vector512.Create(F(0x48c00000)); // 0x1.800000p18f
            var vz = (vx.AsInt32() | Vector512.Create(unchecked((int)0x80000000))).AsSingle();
            var vn = Avx512F.FusedMultiplyAdd(vz, Vector512.Create(F(0x3fb8aa3b)), vmagic);
            var vl = Avx512F.PermuteVar16x32x2(SigTableLo, vn.AsInt32(), SigTableHi);
            vn = Avx512F.Subtract(vn, vmagic);
            var vt = Avx512F.FusedMultiplyAdd(vn, Vector512.Create(F(0xbf317218)), vz);
            vt = Avx512F.FusedMultiplyAdd(vn, Vector512.Create(F(0x3102e308)), vt);
            var vp = Avx512F.FusedMultiplyAdd(vt, Vector512.Create(F(0x3f000000)), Vector512.Create(F(0x3f80007b)));
            vt = Avx512F.Multiply(vt, vl);
            vp = Avx512F.FusedMultiplyAdd(vt, vp, vl);
            var ve = Avx512F.Scale(vp, vn);
            var vf = Avx512F.Divide(ve, Avx512F.Add(ve, vone));
            var positive = Vector512.Equals(vx.AsInt32() & Vector512.Create(unchecked((int)0x80000000)), Vector512<int>.Zero).AsSingle();
            return Vector512.ConditionalSelect(positive, Avx512F.Subtract(vone, vf), vf);
        }

        /// <summary>avx512f_rr2_lut32_p2_perm2_scalef_div: e = exp(-|x|) from a 32-entry 2^(k/32) table (vpermt2ps),
        /// a degree-2 polynomial and vscalefps; f = e / (e + 1), 1 - f for x &gt;= 0.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Avx512(Vector512<float> vx, Vector512<float> unused)
        {
            var vone = Vector512.Create(1.0f);
            var vmagic = Vector512.Create(F(0x48c00000)); // 0x1.800000p18f
            var vz = (vx.AsInt32() | Vector512.Create(unchecked((int)0x80000000))).AsSingle();
            // Port note: below z = -87.5, e = exp(z) < FLT_MIN is subnormal, which XNNPACK's FTZ / DAZ turns into 0
            // (f = 0). Without FTZ the subnormal intermediates take the CPU's slow microcode path, so those lanes
            // compute on a clamped z and get f = 0 at the end: same results, no denormal stalls. vmaxps(T, z) keeps NaN.
            var vtiny = Vector512.LessThan(vz, Vector512.Create(-87.5f));
            // Below z = -2^23 the reduction no longer works (n is no longer a multiple of 1/32 and t is not small):
            // XNNPACK's polynomial then overflows for |x| from ~4.3e26 on in a pattern that depends on the bits of x,
            // and the kernel returns NaN there (inf / inf), 0 / 1 elsewhere. Those lanes run the unclamped arithmetic
            // (such inputs never occur in practice); with n <= -2^23 the scalef result is 0 or inf, never subnormal, so
            // FTZ does not matter there. (Blended rather than branched: a call in the loop spilled every register.)
            var vhuge = Vector512.LessThan(vz, Vector512.Create(-8388608.0f));
            vz = Vector512.ConditionalSelect(vhuge, vz, Avx512F.Max(Vector512.Create(-87.5f), vz));
            var vn = Avx512F.FusedMultiplyAdd(vz, Vector512.Create(F(0x3fb8aa3b)), vmagic);
            var vl = Avx512F.PermuteVar16x32x2(SigTableLo, vn.AsInt32(), SigTableHi);
            vn = Avx512F.Subtract(vn, vmagic);
            var vt = Avx512F.FusedMultiplyAdd(vn, Vector512.Create(F(0xbf317218)), vz);   // -0x1.62E430p-1f
            vt = Avx512F.FusedMultiplyAdd(vn, Vector512.Create(F(0x3102e308)), vt);       // 0x1.05C61p-29f
            var vp = Avx512F.FusedMultiplyAdd(vt, Vector512.Create(F(0x3f000000)), Vector512.Create(F(0x3f80007b)));
            vt = Avx512F.Multiply(vt, vl);
            vp = Avx512F.FusedMultiplyAdd(vt, vp, vl);
            var ve = Avx512F.Scale(vp, vn);
            var vd = Avx512F.Add(ve, vone);
            var vf = Vector512.ConditionalSelect(vtiny & ~vhuge, Vector512<float>.Zero, Avx512F.Divide(ve, vd));
            // _mm512_testn_epi32_mask(x, sign): sign bit clear -> 1 - f.
            var positive = Vector512.Equals(vx.AsInt32() & Vector512.Create(unchecked((int)0x80000000)), Vector512<int>.Zero).AsSingle();
            return Vector512.ConditionalSelect(positive, Avx512F.Subtract(vone, vf), vf);
        }

        /// <summary>avx2_rr1_p5_div: e = 2^n p5(t), zero below the denormal cutoff, blend on the sign of x.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Fma3(Vector256<float> vx, Vector256<float> unused)
        {
            var vone = Vector256.Create(1.0f);
            var vmagic = Vector256.Create(F(0x4b40007f)); // 0x1.8000FEp23f
            var vz = System.Runtime.Intrinsics.X86.Avx.Or(vx, Vector256.Create(-0.0f));
            // Port note: lanes below the cutoff end up 0 (the andnot below); computing them on z = 0 avoids subnormal
            // intermediates (denormal stalls without FTZ; at the cutoff itself vt * vs is subnormal) and changes no
            // result. NaN z is kept.
            var vzc = Vector256.ConditionalSelect(Vector256.LessThan(vz, Vector256.Create(F(0xc2aeac4f))), Vector256<float>.Zero, vz);
            var vn = Fma.MultiplyAdd(vzc, Vector256.Create(F(0x3fb8aa3b)), vmagic);
            var vs = System.Runtime.Intrinsics.X86.Avx2.ShiftLeftLogical(vn.AsInt32(), 23).AsSingle();
            vn = System.Runtime.Intrinsics.X86.Avx.Subtract(vn, vmagic);
            var vt = Fma.MultiplyAdd(vn, Vector256.Create(F(0xbf317218)), vzc);
            var vp = Fma.MultiplyAdd(Vector256.Create(F(0x3c07cfce)), vt, Vector256.Create(F(0x3d2b9d0d)));
            vp = Fma.MultiplyAdd(vp, vt, Vector256.Create(F(0x3e2aad40)));
            vp = Fma.MultiplyAdd(vp, vt, Vector256.Create(F(0x3efffee3)));
            vp = Fma.MultiplyAdd(vp, vt, Vector256.Create(F(0x3f7ffffb)));
            vt = Ftz(System.Runtime.Intrinsics.X86.Avx.Multiply(vt, vs)); // subnormal for z near the cutoff
            var ve = Fma.MultiplyAdd(vt, vp, vs);
            var vd = System.Runtime.Intrinsics.X86.Avx.Add(ve, vone);
            var vf = System.Runtime.Intrinsics.X86.Avx.Divide(ve, vd);
            vf = System.Runtime.Intrinsics.X86.Avx.AndNot(System.Runtime.Intrinsics.X86.Avx.Compare(vz, Vector256.Create(F(0xc2aeac4f)), FloatComparisonMode.OrderedLessThanSignaling), vf);
            return System.Runtime.Intrinsics.X86.Avx.BlendVariable(System.Runtime.Intrinsics.X86.Avx.Subtract(vone, vf), vf, vx);
        }

        public static bool HasAvx => true;

        /// <summary>avx_rr2_p5_div (AVX without AVX2): the avx2 kernel's algorithm with a two-constant ln 2 reduction,
        /// separate multiplies and adds, and the 2^n shift done on 128-bit halves.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Avx(Vector256<float> vx, Vector256<float> unused)
        {
            var vone = Vector256.Create(1.0f);
            var vmagic = Vector256.Create(F(0x4b40007f)); // 0x1.8000FEp23f
            var vcutoff = Vector256.Create(F(0xc2aeac4f));
            var vz = System.Runtime.Intrinsics.X86.Avx.Or(vx, Vector256.Create(-0.0f));
            var vlow = System.Runtime.Intrinsics.X86.Avx.Compare(vz, vcutoff, FloatComparisonMode.OrderedLessThanSignaling);
            // Port note: as in Fma3, lanes below the cutoff (zeroed at the end) are computed on z = 0.
            var vzc = System.Runtime.Intrinsics.X86.Avx.BlendVariable(vz, Vector256<float>.Zero, vlow);
            var vn = Add256(Mul256(vzc, Vector256.Create(F(0x3fb8aa3b))), vmagic);
            var vs = Vector256.Create(System.Runtime.Intrinsics.X86.Sse2.ShiftLeftLogical(vn.GetLower().AsInt32(), 23), System.Runtime.Intrinsics.X86.Sse2.ShiftLeftLogical(vn.GetUpper().AsInt32(), 23)).AsSingle();
            vn = System.Runtime.Intrinsics.X86.Avx.Subtract(vn, vmagic);
            var vt = Add256(Mul256(vn, Vector256.Create(F(0xbf317200))), vzc);  // -0x1.62E400p-1f
            vt = Add256(Mul256(vn, Vector256.Create(F(0xb5bfbe8e))), vt);        // -0x1.7F7D1Cp-20f
            var vp = Add256(Mul256(Vector256.Create(F(0x3c07cfce)), vt), Vector256.Create(F(0x3d2b9d0d)));
            vp = Add256(Mul256(vp, vt), Vector256.Create(F(0x3e2aad40)));
            vp = Add256(Mul256(vp, vt), Vector256.Create(F(0x3efffee3)));
            vp = Add256(Mul256(vp, vt), Vector256.Create(F(0x3f7ffffb)));
            vt = Ftz(Mul256(vt, vs));
            var ve = Add256(Ftz(Mul256(vt, vp)), vs);
            var vf = System.Runtime.Intrinsics.X86.Avx.Divide(ve, Add256(ve, vone));
            vf = System.Runtime.Intrinsics.X86.Avx.AndNot(vlow, vf);
            return System.Runtime.Intrinsics.X86.Avx.BlendVariable(System.Runtime.Intrinsics.X86.Avx.Subtract(vone, vf), vf, vx);
        }

        public static bool HasSse2 => true;

        /// <summary>sse41_rr2_lut64_p2_div (x86 without AVX; sse2_rr2_lut64_p2_div without SSE4.1, the same but for the
        /// blend): e = 2^(n/64) from the 64-entry exp2minus table and a degree-2 polynomial, f = e / (e + 1), 1 - f for
        /// x &gt;= 0.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Sse2(Vector128<float> vx, Vector128<float> unused)
        {
            var vone = Vector128.Create(1.0f);
            var vmagic = Vector128.Create(F(0x48400000)); // 0x1.800000p17f
            var vz = Sse.Or(vx, Vector128.Create(-0.0f));
            var vlow = Sse.CompareLessThan(vz, Vector128.Create(F(0xc2aeac4f)));
            // Port note: lanes below the cutoff are computed on z = 0 (no subnormal intermediates), then zeroed.
            var vzc = Sse.AndNot(vlow, vz);
            var vn = Sse.Add(Sse.Multiply(vzc, Vector128.Create(F(0x3fb8aa3b))), vmagic);
            var vni = vn.AsInt32();
            var ve = System.Runtime.Intrinsics.X86.Sse2.ShiftLeftLogical(vni, 17);
            var vl = Vector128.Create(Exp2MinusKOver64[vni.GetElement(0) & 63], Exp2MinusKOver64[vni.GetElement(1) & 63],
                Exp2MinusKOver64[vni.GetElement(2) & 63], Exp2MinusKOver64[vni.GetElement(3) & 63]).AsInt32();
            var vs = System.Runtime.Intrinsics.X86.Sse2.Add(vl, ve).AsSingle();
            vn = Sse.Subtract(vn, vmagic);
            var vt = Sse.Add(vzc, Sse.Multiply(vn, Vector128.Create(F(0xbf318000))));  // -0x1.630000p-1f
            vt = Sse.Add(vt, Sse.Multiply(vn, Vector128.Create(F(0x395e8083))));      // 0x1.BD0106p-13f
            var vp = Sse.Multiply(vt, Vector128.Create(F(0x3effff85)));                // 0x1.FFFF0Ap-2f
            vp = Sse.Add(vt, Sse.Multiply(vp, vt));
            var vy = Sse.Add(vs, Ftz(Sse.Multiply(vs, vp)));
            var vf = Sse.Divide(vy, Sse.Add(vy, vone));
            vf = Sse.AndNot(vlow, vf);
            var vneg = System.Runtime.Intrinsics.X86.Sse2.ShiftRightArithmetic(vx.AsInt32(), 31).AsSingle();
            return Vector128.ConditionalSelect(vneg, vf, Sse.Subtract(vone, vf));
        }

        public static bool HasNeon => true;

        /// <summary>aarch64_neonfma_rr1_p5_div (src/f32-vsigmoid/neon-p5.c.in): the avx2 kernel's algorithm on z = |x|
        /// (negated constants), zero where |x| exceeds the denormal cutoff (vcagtq), 1 - f unless x &lt; 0.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Neon(Vector128<float> vx, Vector128<float> unused)
        {
            var vone = Vector128.Create(1.0f);
            var vmagic = Vector128.Create(F(0x4b40007f)); // 0x1.8000FEp23f
            var vz = AdvSimd.Abs(vx);
            var vn = AdvSimd.FusedMultiplyAdd(vmagic, vz, Vector128.Create(F(0xbfb8aa3b))); // -0x1.715476p0f
            var vs = Vector128.ShiftLeft(vn.AsInt32(), 23).AsSingle();
            vn = AdvSimd.Subtract(vn, vmagic);
            var vt = AdvSimd.FusedMultiplyAdd(vz, vn, Vector128.Create(F(0x3f317218)));      // 0x1.62E430p-1f
            var vp = AdvSimd.FusedMultiplyAdd(Vector128.Create(F(0x3d2b9d0d)), Vector128.Create(F(0xbc07cfce)), vt);
            vp = AdvSimd.FusedMultiplyAdd(Vector128.Create(F(0xbe2aad40)), vp, vt);
            vp = AdvSimd.FusedMultiplyAdd(Vector128.Create(F(0x3efffee3)), vp, vt);
            vp = AdvSimd.FusedMultiplyAdd(Vector128.Create(F(0xbf7ffffb)), vp, vt);
            vt = Ftz(AdvSimd.Multiply(vt, vs)); // subnormal for |x| near the cutoff (FPCR.FZ flushes it)
            var ve = AdvSimd.FusedMultiplyAdd(vs, vp, vt);
            var vd = AdvSimd.Add(ve, vone);
            var vf = AdvSimd.Arm64.Divide(ve, vd);
            vf = Vector128.AndNot(vf, AdvSimd.AbsoluteCompareGreaterThan(vx, Vector128.Create(F(0x42aeac4f)))); // 0x1.5D589Ep+6f
            return Vector128.ConditionalSelect(Vector128.LessThan(vx, Vector128<float>.Zero), vf, AdvSimd.Subtract(vone, vf));
        }
    }

    /// <summary>xnn_table_exp2minus_k_over_64 (src/tables/exp2minus-k-over-64.c): 2^(-k/64), k = 0..63.</summary>
    private static readonly uint[] Exp2MinusKOver64 =
    [
        0x3f800000, 0x3f7f64d2, 0x3f7ecd87, 0x3f7e3a29, 0x3f7daac3, 0x3f7d1f62, 0x3f7c980f, 0x3f7c14d5,
        0x3f7b95c2, 0x3f7b1adf, 0x3f7aa43a, 0x3f7a31dc, 0x3f79c3d3, 0x3f795a2b, 0x3f78f4f0, 0x3f78942d,
        0x3f7837f0, 0x3f77e046, 0x3f778d3a, 0x3f773eda, 0x3f76f532, 0x3f76b051, 0x3f767043, 0x3f763516,
        0x3f75fed7, 0x3f75cd94, 0x3f75a15b, 0x3f757a3a, 0x3f75583f, 0x3f753b79, 0x3f7523f6, 0x3f7511c4,
        0x3f7504f3, 0x3f74fd92, 0x3f74fbaf, 0x3f74ff5b, 0x3f7508a4, 0x3f75179a, 0x3f752c4d, 0x3f7546cd,
        0x3f75672a, 0x3f758d75, 0x3f75b9be, 0x3f75ec15, 0x3f76248c, 0x3f766334, 0x3f76a81e, 0x3f76f35b,
        0x3f7744fd, 0x3f779d16, 0x3f77fbb8, 0x3f7860f5, 0x3f78ccdf, 0x3f793f89, 0x3f79b907, 0x3f7a396a,
        0x3f7ac0c7, 0x3f7b4f30, 0x3f7be4ba, 0x3f7c8177, 0x3f7d257d, 0x3f7dd0df, 0x3f7e83b3, 0x3f7f3e0c,
    ];

    // AVX (no FMA) multiply / add without Vector256's software fallback when .NET does not accelerate Vector256.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Mul256(Vector256<float> a, Vector256<float> b) => System.Runtime.Intrinsics.X86.Avx.Multiply(a, b);
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Add256(Vector256<float> a, Vector256<float> b) => System.Runtime.Intrinsics.X86.Avx.Add(a, b);

    // ---- elu (prescale = beta = 1, alpha from the op) ----
    private readonly struct EluK : IXnnUnaryKernel
    {
        // beta = 1 (TFLite's ELU). XNNPACK multiplies the pass-through lanes by it, which only quiets signaling NaNs
        // (the JIT folds x * 1, so the quiet bit is set explicitly).
        private static Vector512<float> Beta512(Vector512<float> x) => x | (~Vector512.Equals(x, x) & Vector512.Create(0x00400000).AsSingle());
        private static Vector256<float> Beta256(Vector256<float> x) => x | (~Vector256.Equals(x, x) & Vector256.Create(0x00400000).AsSingle());
        private static Vector128<float> Beta128(Vector128<float> x) => x | (~Vector128.Equals(x, x) & Vector128.Create(0x00400000).AsSingle());

        /// <summary>avx512f_rr1_p6: expm1 via 2^n and a degree-6 polynomial, x for x &gt;= 0 (and NaN).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Avx512(Vector512<float> vx, Vector512<float> valpha)
        {
            var vmagic = Vector512.Create(F(0x4b40007f));
            var vz = Avx512F.Max(Vector512.Create(F(0xc18aa123)), vx); // prescale 1: x * 1 == x
            var vn = Avx512F.FusedMultiplyAdd(vz, Vector512.Create(F(0x3fb8aa3b)), vmagic);
            var vs = Avx512F.ShiftLeftLogical(vn.AsInt32(), 23).AsSingle();
            vn = Avx512F.Subtract(vn, vmagic);
            var vt = Avx512F.FusedMultiplyAdd(vn, Vector512.Create(F(0xbf317218)), vz);
            var vp = Avx512F.FusedMultiplyAdd(Vector512.Create(F(0x3ab5b99c)), vt, Vector512.Create(F(0x3c0913c7)));
            vp = Avx512F.FusedMultiplyAdd(vp, vt, Vector512.Create(F(0x3d2aab8b)));
            vp = Avx512F.FusedMultiplyAdd(vp, vt, Vector512.Create(F(0x3e2aaa58)));
            vp = Avx512F.FusedMultiplyAdd(vp, vt, Vector512.Create(F(0x3effffff)));
            vp = Avx512F.Multiply(vp, vt);
            vt = Avx512F.Multiply(vt, vs);
            vs = Avx512F.FusedMultiplySubtract(vs, valpha, valpha);
            vp = Avx512F.FusedMultiplyAdd(vp, vt, vt);
            var vy = Avx512F.FusedMultiplyAdd(vp, valpha, vs);
            // _CMP_NLT_US: !(x < 0) -> x * beta (beta = 1; the multiply quiets a signaling NaN).
            return Vector512.ConditionalSelect(Vector512.LessThan(vx, Vector512<float>.Zero), vy, Beta512(vx));
        }

        /// <summary>avx2_rr1_lut4_p4_perm: 2^(n/4) from a 4-entry table (vpermilps), degree-4 polynomial, blend on
        /// the sign of x.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Fma3(Vector256<float> vx, Vector256<float> valpha)
        {
            var vtable = Vector256.Create(F(0x3f800000), F(0x3f7837f0), F(0x3f7504f3), F(0x3f7744fd),
                                          F(0x3f800000), F(0x3f7837f0), F(0x3f7504f3), F(0x3f7744fd));
            var vmagic = Vector256.Create(F(0x4a400000)); // 0x1.800000p21f
            var vz = System.Runtime.Intrinsics.X86.Avx.Max(Vector256.Create(F(0xc18aa123)), vx);
            var vn = Fma.MultiplyAdd(vz, Vector256.Create(F(0x3fb8aa3b)), vmagic);
            var ven = Avx2.ShiftLeftLogical(vn.AsInt32(), 21);
            var vl = System.Runtime.Intrinsics.X86.Avx.PermuteVar(vtable, vn.AsInt32()).AsInt32();
            var vs = Avx2.Add(vl, ven).AsSingle();
            vn = System.Runtime.Intrinsics.X86.Avx.Subtract(vn, vmagic);
            var vt = Fma.MultiplyAdd(vn, Vector256.Create(F(0xbf317218)), vz);
            var vp = Fma.MultiplyAdd(Vector256.Create(F(0x3d2aa7cd)), vt, Vector256.Create(F(0x3e2ab841)));
            vp = Fma.MultiplyAdd(vp, vt, Vector256.Create(F(0x3f000001)));
            vp = System.Runtime.Intrinsics.X86.Avx.Multiply(vp, vt);
            vt = System.Runtime.Intrinsics.X86.Avx.Multiply(vt, vs);
            vs = Fma.MultiplySubtract(vs, valpha, valpha);
            vp = Fma.MultiplyAdd(vp, vt, vt);
            var ve = Fma.MultiplyAdd(vp, valpha, vs);
            return System.Runtime.Intrinsics.X86.Avx.BlendVariable(Beta256(vx), ve, vx); // x * beta
        }

        public static bool HasAvx => true;

        /// <summary>avx_rr2_lut4_p4_perm (AVX without AVX2): 2^(n/4) from a 4-entry table (vpermilps) times 2^n built on
        /// 128-bit halves, a two-constant ln 2 reduction and separate multiplies and adds.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Avx(Vector256<float> vx, Vector256<float> valpha)
        {
            var vtable = Vector256.Create(F(0x3f800000), F(0x3f9837f0), F(0x3fb504f3), F(0x3fd744fd),
                                          F(0x3f800000), F(0x3f9837f0), F(0x3fb504f3), F(0x3fd744fd));
            var vmagic = Vector256.Create(F(0x4a4001fc)); // 0x1.8003F8p21f
            var vz = System.Runtime.Intrinsics.X86.Avx.Max(Vector256.Create(F(0xc18aa123)), vx); // prescale 1
            var vn = Add256(Mul256(vz, Vector256.Create(F(0x3fb8aa3b))), vmagic);
            var ven = System.Runtime.Intrinsics.X86.Avx.AndNot(Vector256.Create(3).AsSingle(), vn);
            var vl = System.Runtime.Intrinsics.X86.Avx.PermuteVar(vtable, vn.AsInt32());
            ven = Vector256.Create(System.Runtime.Intrinsics.X86.Sse2.ShiftLeftLogical(ven.GetLower().AsInt32(), 21), System.Runtime.Intrinsics.X86.Sse2.ShiftLeftLogical(ven.GetUpper().AsInt32(), 21)).AsSingle();
            vn = System.Runtime.Intrinsics.X86.Avx.Subtract(vn, vmagic);
            var vt = Add256(Mul256(vn, Vector256.Create(F(0xbf317200))), vz);  // -0x1.62E400p-1f
            vt = Add256(Mul256(vn, Vector256.Create(F(0xb5bfbe8e))), vt);      // -0x1.7F7D1Cp-20f
            var vs = Mul256(vl, ven);
            var vp = Add256(Mul256(Vector256.Create(F(0x3d2aa7cd)), vt), Vector256.Create(F(0x3e2ab841)));
            vp = Add256(Mul256(vp, vt), Vector256.Create(F(0x3f000001)));
            vp = Mul256(vp, vt);
            vt = Mul256(vt, vs);
            vs = System.Runtime.Intrinsics.X86.Avx.Subtract(vs, Vector256.Create(1.0f));
            vp = Add256(Mul256(vp, vt), vt);
            var ve = Mul256(Add256(vp, vs), valpha);
            return System.Runtime.Intrinsics.X86.Avx.BlendVariable(Beta256(vx), ve, vx); // x * beta
        }

        public static bool HasSse2 => true;

        /// <summary>sse2_rr2_lut16_p3 (x86 without AVX): 2^(n/16) from xnn_table_exp2minus_k_over_16 plus the exponent
        /// bits, a degree-3 polynomial, the result where the sign bit of x is set.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Sse2(Vector128<float> vx, Vector128<float> valpha)
        {
            var vz = Sse.Max(Vector128.Create(F(0xc18aa123)), vx); // prescale 1
            var vn = Sse.Add(Sse.Multiply(vz, Vector128.Create(F(0x3fb8aa3b))), Vector128.Create(F(0x49400000))); // 0x1.8p19f
            var vni = vn.AsInt32();
            var ven = System.Runtime.Intrinsics.X86.Sse2.ShiftLeftLogical(vni, 19);
            var vl = Vector128.Create(Exp2MinusKOver16[vni.GetElement(0) & 15], Exp2MinusKOver16[vni.GetElement(1) & 15],
                Exp2MinusKOver16[vni.GetElement(2) & 15], Exp2MinusKOver16[vni.GetElement(3) & 15]).AsInt32();
            var vs = System.Runtime.Intrinsics.X86.Sse2.Add(vl, ven).AsSingle();
            vn = Sse.Subtract(vn, Vector128.Create(F(0x49400000)));
            var vt = Sse.Add(Sse.Multiply(vn, Vector128.Create(F(0xbf317200))), vz);
            vt = Sse.Add(Sse.Multiply(vn, Vector128.Create(F(0xb5bfbe8e))), vt);
            var vp = Sse.Add(Sse.Multiply(Vector128.Create(F(0x3e2aab0e)), vt), Vector128.Create(F(0x3f0000f6))); // c3, c2
            vp = Sse.Multiply(vp, vt);
            vt = Sse.Multiply(vt, vs);
            vs = Sse.Subtract(vs, Vector128.Create(1.0f));
            vp = Sse.Add(Sse.Multiply(vp, vt), vt);
            var ve = Sse.Multiply(Sse.Add(vp, vs), valpha);
            var vm = System.Runtime.Intrinsics.X86.Sse2.CompareGreaterThan(Vector128<int>.Zero, vx.AsInt32()).AsSingle();
            return Sse.Or(Sse.And(ve, vm), Sse.AndNot(vm, Beta128(vx))); // x * beta
        }

        public static bool HasNeon => true;

        /// <summary>neonfma_rr1_p6 (src/f32-velu/neon-p6.c.in, aarch64): avx512f_rr1_p6's reduction and polynomial, but
        /// s - 1 and (p + s) · alpha with separate roundings, x &lt; 0 by a float compare.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Neon(Vector128<float> vx, Vector128<float> valpha)
        {
            var vmagic = Vector128.Create(F(0x4b40007f)); // 0x1.8000FEp23f
            var vz = AdvSimd.Max(vx, Vector128.Create(F(0xc18aa123))); // prescale 1: x * 1 == x
            var vn = AdvSimd.FusedMultiplyAdd(vmagic, vz, Vector128.Create(F(0x3fb8aa3b)));
            var vs = Vector128.ShiftLeft(vn.AsInt32(), 23).AsSingle();
            vn = AdvSimd.Subtract(vn, vmagic);
            var vt = AdvSimd.FusedMultiplyAdd(vz, vn, Vector128.Create(F(0xbf317218)));
            var vp = AdvSimd.FusedMultiplyAdd(Vector128.Create(F(0x3c0913c7)), Vector128.Create(F(0x3ab5b99c)), vt);
            vp = AdvSimd.FusedMultiplyAdd(Vector128.Create(F(0x3d2aab8b)), vp, vt);
            vp = AdvSimd.FusedMultiplyAdd(Vector128.Create(F(0x3e2aaa58)), vp, vt);
            vp = AdvSimd.FusedMultiplyAdd(Vector128.Create(F(0x3effffff)), vp, vt);
            vp = AdvSimd.Multiply(vp, vt);
            vt = AdvSimd.Multiply(vt, vs);
            vs = AdvSimd.Subtract(vs, Vector128.Create(1.0f));
            vp = AdvSimd.FusedMultiplyAdd(vt, vp, vt);
            var ve = AdvSimd.Multiply(AdvSimd.Add(vp, vs), valpha);
            return Vector128.ConditionalSelect(Vector128.LessThan(vx, Vector128<float>.Zero), ve, Beta128(vx)); // x * beta
        }
    }

    /// <summary>xnn_table_exp2minus_k_over_16 (src/tables/exp2minus-k-over-16.c): 2^(-k/16), k = 0..15.</summary>
    private static readonly uint[] Exp2MinusKOver16 =
    [
        0x3F800000, 0x3F7DAAC3, 0x3F7B95C2, 0x3F79C3D3, 0x3F7837F0, 0x3F76F532, 0x3F75FED7, 0x3F75583F,
        0x3F7504F3, 0x3F7508A4, 0x3F75672A, 0x3F76248C, 0x3F7744FD, 0x3F78CCDF, 0x3F7AC0C7, 0x3F7D257D,
    ];

    // ---- leaky relu ----
    private readonly struct LeakyReluK : IXnnUnaryKernel
    {
        // avx512f: masked multiply where x < 0. avx / sse: blend on the sign bit, which only differs for -0 and
        // negative NaNs, where x * slope gives the same bits.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Avx512(Vector512<float> x, Vector512<float> s) =>
            Vector512.ConditionalSelect(Vector512.LessThan(Ftz(x), Vector512<float>.Zero), Ftz(Avx512F.Multiply(x, s)), x);
        // The blend variants (avx, sse, neon: vcltq_s32 on the bits) multiply every lane with the sign bit set, so DAZ
        // turns negative subnormals into -0 * s; the compare variant (avx512f) sees them as zero and passes them through.
        public static bool FlushDenormals => false;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Fma3(Vector256<float> x, Vector256<float> s) => System.Runtime.Intrinsics.X86.Avx.BlendVariable(x, Ftz(System.Runtime.Intrinsics.X86.Avx.Multiply(Ftz(x), s)), x);
        public static bool HasAvx => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Avx(Vector256<float> x, Vector256<float> s) => System.Runtime.Intrinsics.X86.Avx.BlendVariable(x, Ftz(System.Runtime.Intrinsics.X86.Avx.Multiply(Ftz(x), s)), x);
        public static bool HasSse2 => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Sse2(Vector128<float> x, Vector128<float> s) =>
            Vector128.ConditionalSelect(Vector128.ShiftRightArithmetic(x.AsInt32(), 31).AsSingle(), Ftz(Sse.Multiply(Ftz(x), s)), x);
        public static bool HasNeon => true;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<float> Neon(Vector128<float> x, Vector128<float> s) =>
            Vector128.ConditionalSelect(Vector128.ShiftRightArithmetic(x.AsInt32(), 31).AsSingle(), Ftz(AdvSimd.Multiply(Ftz(x), s)), x);
    }

    // ---- softmax (operators/softmax-nc.c: rmax, raddstoreexpminusmax, y *= 1 / sum) ----

    /// <summary>True when the default mode can run float SOFTMAX in XNNPACK's arithmetic on this machine:
    /// XNNPACK's raddstoreexpminusmax: avx512f_rr2_p5_u64_acc2 with AVX-512F, avx2_rr2_p5_u32_acc2 with AVX2, else
    /// sse2_rr2_p5_u16_acc2 (also on AVX CPUs without AVX2).</summary>
    public static bool SoftmaxSupported => Avx512F.IsSupported || (Fma.IsSupported && Avx2.IsSupported) || (Sse2.IsSupported && !Avx2.IsSupported)
                                           || AdvSimd.Arm64.IsSupported;

    /// <summary>One softmax row (beta = 1) as XNNPACK's f32 softmax operator computes it.</summary>
    public static void SoftmaxRow(float* x, float* y, int n) => SoftmaxRow(x, y, n, false);

    /// <summary><see cref="SoftmaxRow(float*, float*, int)"/>; <paramref name="hw"/>: MXCSR FTZ + DAZ are set on this
    /// thread (<see cref="XnnFpu"/>), so the AVX-512 path runs XNNPACK's instructions without the FTZ / DAZ emulation.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void SoftmaxRow(float* x, float* y, int n, bool hw)
    {
        if (n <= 0) return;
        if (hw && Avx512F.IsSupported)
        {
            SoftmaxRow512Hw(x, y, n);
            return;
        }
        // Port note: XNNPACK runs with DAZ, emulated by flushing subnormal inputs; the max pass detects whether the row
        // has any, so rows without them (all real ones) skip the per-element flush.
        float max = RowMax(x, n, out bool subnormalInputs);
        if (AdvSimd.Arm64.IsSupported)
        {
            // aarch64: neonfma_rr1_p5_u16_acc2, then vmulc (FPCR.FZ: every result flushed).
            float nsum = subnormalInputs ? RaddStoreExpMinusMaxNeon<FtzInputOn>(x, y, n, max) : RaddStoreExpMinusMaxNeon<FtzInputOff>(x, y, n, max);
            float nscale = 1.0f / nsum;
            var vns = Vector128.Create(nscale);
            int j = 0;
            for (; j <= n - 4; j += 4) Ftz(AdvSimd.Multiply(Vector128.Load(y + j), vns)).Store(y + j);
            for (; j < n; j++) y[j] = Ftz(y[j] * nscale);
            return;
        }
        float sum = subnormalInputs
            ? (Avx512F.IsSupported ? RaddStoreExpMinusMax512<FtzInputOn>(x, y, n, max)
                : Avx2.IsSupported ? RaddStoreExpMinusMax256<FtzInputOn>(x, y, n, max) : RaddStoreExpMinusMax128<FtzInputOn>(x, y, n, max))
            : (Avx512F.IsSupported ? RaddStoreExpMinusMax512<FtzInputOff>(x, y, n, max)
                : Avx2.IsSupported ? RaddStoreExpMinusMax256<FtzInputOff>(x, y, n, max) : RaddStoreExpMinusMax128<FtzInputOff>(x, y, n, max));
        float scale = 1.0f / sum;
        int k = 0;
        if (Avx512F.IsSupported)
        {
            var vs = Vector512.Create(scale);
            for (; k <= n - 16; k += 16) Ftz(Avx512F.Multiply(Vector512.Load(y + k), vs)).Store(y + k);
        }
        else if (Avx.IsSupported)
        {
            var vs = Vector256.Create(scale);
            for (; k <= n - 8; k += 8) Ftz(Avx.Multiply(Vector256.Load(y + k), vs)).Store(y + k);
        }
        else
        {
            var vs = Vector128.Create(scale);
            for (; k <= n - 4; k += 4) Ftz(Sse.Multiply(Vector128.Load(y + k), vs)).Store(y + k);
        }
        for (; k < n; k++) y[k] = Ftz(y[k] * scale);
    }

    /// <summary>
    /// The AVX-512 softmax row under MXCSR FTZ + DAZ: rmax by vmaxps (DAZ: the max may be a subnormal or ±0 where the
    /// emulation returns the flushed value; x − max reads both as zero), exp(x − max) without the emulated flushes and
    /// the cutoff clamp (lanes below the cutoff are zeroed either way), y · (1 / sum).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SoftmaxRow512Hw(float* x, float* y, int n)
    {
        int i = 0;
        float max = float.NegativeInfinity;
        if (n >= 16)
        {
            // rmax avx512f_u64_acc4: four accumulators over blocks of 64, folded (0, 1), (2, 3), (0, 2), then blocks of
            // 16 into the first. (Without NaNs the max does not depend on the order; a NaN makes every output NaN.)
            var vm = Vector512.Create(float.NegativeInfinity);
            if (n >= 64)
            {
                Vector512<float> vm1 = vm, vm2 = vm, vm3 = vm;
                for (; i <= n - 64; i += 64)
                {
                    vm = Avx512F.Max(vm, Vector512.Load(x + i));
                    vm1 = Avx512F.Max(vm1, Vector512.Load(x + i + 16));
                    vm2 = Avx512F.Max(vm2, Vector512.Load(x + i + 32));
                    vm3 = Avx512F.Max(vm3, Vector512.Load(x + i + 48));
                }
                vm = Avx512F.Max(Avx512F.Max(vm, vm1), Avx512F.Max(vm2, vm3));
            }
            for (; i <= n - 16; i += 16) vm = Avx512F.Max(vm, Vector512.Load(x + i));
            // The lanes folded in registers (DAZ: a subnormal max reads as zero in x - max, like the flushed one).
            var m256 = Avx.Max(vm.GetLower(), vm.GetUpper());
            var m128 = Sse.Max(m256.GetLower(), m256.GetUpper());
            m128 = Sse.Max(m128, Sse.MoveHighToLow(m128, m128));
            max = Sse.MaxScalar(m128, Sse.Shuffle(m128, m128, 0x55)).ToScalar();
        }
        for (; i < n; i++) max = Math.Max(max, Ftz(x[i]));
        var vmax = Vector512.Create(max);
        var vacc0 = Vector512<float>.Zero;
        var vacc1 = Vector512<float>.Zero;
        i = 0;
        for (; i <= n - 64; i += 64)
        {
            var vf0 = ExpMinusMax512Hw(Vector512.Load(x + i), vmax);
            var vf1 = ExpMinusMax512Hw(Vector512.Load(x + i + 16), vmax);
            var vf2 = ExpMinusMax512Hw(Vector512.Load(x + i + 32), vmax);
            var vf3 = ExpMinusMax512Hw(Vector512.Load(x + i + 48), vmax);
            vf0.Store(y + i);
            vf1.Store(y + i + 16);
            vf2.Store(y + i + 32);
            vf3.Store(y + i + 48);
            vacc0 = Avx512F.Add(vacc0, vf0);
            vacc1 = Avx512F.Add(vacc1, vf1);
            vacc0 = Avx512F.Add(vacc0, vf2);
            vacc1 = Avx512F.Add(vacc1, vf3);
        }
        var vacc = Avx512F.Add(vacc0, vacc1);
        for (; i <= n - 16; i += 16)
        {
            var vf = ExpMinusMax512Hw(Vector512.Load(x + i), vmax);
            vf.Store(y + i);
            vacc = Avx512F.Add(vacc, vf);
        }
        if (i < n)
        {
            int rem = n - i;
            float* buf = stackalloc float[16];
            Tail(x + i, buf, rem, 16);
            var vf = ExpMinusMax512Hw(Vector512.Load(buf), vmax);
            vf.Store(buf);
            new Span<float>(buf, rem).CopyTo(new Span<float>(y + i, rem));
            var mask = Vector512.LessThan(Vector512.Create(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Vector512.Create(rem)).AsSingle();
            vacc = Vector512.ConditionalSelect(mask, Avx512F.Add(vacc, vf), vacc);
        }
        float sum = Reduce256(Avx.Add(vacc.GetLower(), vacc.GetUpper()));
        float scale = 1.0f / sum;
        var vs = Vector512.Create(scale);
        int k2 = 0;
        for (; k2 <= n - 16; k2 += 16) Avx512F.Multiply(Vector512.Load(y + k2), vs).Store(y + k2);
        for (; k2 < n; k2++) y[k2] = Ftz(y[k2] * scale);
    }

    /// <summary><see cref="ExpMinusMax512{TF}"/> under MXCSR FTZ + DAZ (no emulated flushes, no clamp).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> ExpMinusMax512Hw(Vector512<float> vi, Vector512<float> vmax)
    {
        var vmagic = Vector512.Create(F(0x4b40007f));
        var vx = Avx512F.Subtract(vi, vmax);
        var vn = Avx512F.FusedMultiplyAdd(vx, Vector512.Create(F(0x3fb8aa3b)), vmagic);
        var vs = Avx512F.ShiftLeftLogical(vn.AsInt32(), 23).AsSingle();
        vn = Avx512F.Subtract(vn, vmagic);
        var vt = Avx512F.FusedMultiplyAdd(vn, Vector512.Create(F(0xbf317200)), vx);
        vt = Avx512F.FusedMultiplyAdd(vn, Vector512.Create(F(0xb5bfbe8e)), vt);
        var vp = Avx512F.FusedMultiplyAdd(Vector512.Create(F(0x3c07cfce)), vt, Vector512.Create(F(0x3d2b9d0d)));
        vp = Avx512F.FusedMultiplyAdd(vp, vt, Vector512.Create(F(0x3e2aad40)));
        vp = Avx512F.FusedMultiplyAdd(vp, vt, Vector512.Create(F(0x3efffee3)));
        vp = Avx512F.FusedMultiplyAdd(vp, vt, Vector512.Create(F(0x3f7ffffb)));
        vt = Avx512F.Multiply(vt, vs);
        var vf = Avx512F.FusedMultiplyAdd(vt, vp, vs);
        return Vector512.ConditionalSelect(Vector512.LessThan(vx, Vector512.Create(F(0xc2aeac4f))), Vector512<float>.Zero, vf);
    }

    /// <summary>rmax with the inputs flushed (DAZ) only when the row has subnormals (reported in
    /// <paramref name="subnormal"/>): flushing changes the max only then.</summary>
    private static float RowMax(float* x, int n, out bool subnormal)
    {
        // One pass: the raw max and whether any input is subnormal; only then the DAZ max is recomputed.
        int i = 0;
        float max = float.NegativeInfinity;
        subnormal = false;
        if (n >= 16 && Avx512F.IsSupported)
        {
            var vm = Vector512.Create(float.NegativeInfinity);
            var fmin = Vector512.Create(FltMin);
            var any = Vector512<float>.Zero;
            for (; i <= n - 16; i += 16)
            {
                var v = Vector512.Load(x + i);
                vm = Avx512F.Max(vm, v);
                any |= Vector512.LessThan(Vector512.Abs(v), fmin) & ~Vector512.Equals(v, Vector512<float>.Zero);
            }
            subnormal = any != Vector512<float>.Zero;
            var m256 = Avx.Max(vm.GetLower(), vm.GetUpper());
            var m128 = Sse.Max(m256.GetLower(), m256.GetUpper());
            for (int k = 0; k < 4; k++) max = Math.Max(max, m128.GetElement(k));
        }
        else if (n >= 8 && Avx.IsSupported)
        {
            var vm = Vector256.Create(float.NegativeInfinity);
            var fmin = Vector256.Create(FltMin);
            var any = Vector256<float>.Zero;
            for (; i <= n - 8; i += 8)
            {
                var v = Vector256.Load(x + i);
                vm = Avx.Max(vm, v);
                any |= Vector256.LessThan(Vector256.Abs(v), fmin) & ~Vector256.Equals(v, Vector256<float>.Zero);
            }
            subnormal = any != Vector256<float>.Zero;
            var m128 = Sse.Max(vm.GetLower(), vm.GetUpper());
            for (int k = 0; k < 4; k++) max = Math.Max(max, m128.GetElement(k));
        }
        else if (n >= 4 && AdvSimd.Arm64.IsSupported)
        {
            var vm = Vector128.Create(float.NegativeInfinity);
            var fmin = Vector128.Create(FltMin);
            var any = Vector128<float>.Zero;
            for (; i <= n - 4; i += 4)
            {
                var v = Vector128.Load(x + i);
                vm = AdvSimd.Max(vm, v);
                any |= Vector128.LessThan(Vector128.Abs(v), fmin) & ~Vector128.Equals(v, Vector128<float>.Zero);
            }
            subnormal = any != Vector128<float>.Zero;
            max = AdvSimd.Arm64.MaxAcross(vm).ToScalar();
        }
        for (; i < n; i++)
        {
            if (x[i] != 0 && MathF.Abs(x[i]) < FltMin) subnormal = true;
            max = Math.Max(max, x[i]);
        }
        return subnormal ? RowMax(x, n) : max;
    }

    /// <summary>rmax (order-independent; DAZ: maxps sees subnormals as zero).</summary>
    private static float RowMax(float* x, int n)
    {
        int i = 0;
        float max = float.NegativeInfinity;
        if (n >= 16 && Avx512F.IsSupported)
        {
            var vm = Vector512.Create(float.NegativeInfinity);
            for (; i <= n - 16; i += 16) vm = Avx512F.Max(vm, Ftz(Vector512.Load(x + i)));
            var m256 = Avx.Max(vm.GetLower(), vm.GetUpper());
            var m128 = Sse.Max(m256.GetLower(), m256.GetUpper());
            for (int k = 0; k < 4; k++) max = Math.Max(max, m128.GetElement(k));
        }
        else if (n >= 8 && Avx.IsSupported)
        {
            var vm = Vector256.Create(float.NegativeInfinity);
            for (; i <= n - 8; i += 8) vm = Avx.Max(vm, Ftz(Vector256.Load(x + i)));
            var m128 = Sse.Max(vm.GetLower(), vm.GetUpper());
            for (int k = 0; k < 4; k++) max = Math.Max(max, m128.GetElement(k));
        }
        else if (n >= 4 && AdvSimd.Arm64.IsSupported)
        {
            var vm = Vector128.Create(float.NegativeInfinity);
            for (; i <= n - 4; i += 4) vm = AdvSimd.Max(vm, Ftz(Vector128.Load(x + i)));
            max = AdvSimd.Arm64.MaxAcross(vm).ToScalar();
        }
        for (; i < n; i++) max = Math.Max(max, Ftz(x[i]));
        return max;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> ExpMinusMax512<TF>(Vector512<float> vi, Vector512<float> vmax) where TF : IFtzInput
    {
        var vmagic = Vector512.Create(F(0x4b40007f));
        var vx = Avx512F.Subtract(TF.On ? Ftz(vi) : vi, vmax);
        // Port note: lanes below the cutoff are zeroed at the end; computing them on x = 0 instead avoids subnormal
        // intermediates (at the cutoff itself vt * vs is subnormal: denormal stalls without FTZ, which masked attention
        // rows hit on every lane). Lanes at or above the cutoff, and NaN, are unchanged.
        var vxc = Vector512.ConditionalSelect(Vector512.LessThan(vx, Vector512.Create(F(0xc2aeac4f))), Vector512<float>.Zero, vx);
        var vn = Avx512F.FusedMultiplyAdd(vxc, Vector512.Create(F(0x3fb8aa3b)), vmagic);
        var vs = Avx512F.ShiftLeftLogical(vn.AsInt32(), 23).AsSingle();
        vn = Avx512F.Subtract(vn, vmagic);
        var vt = Avx512F.FusedMultiplyAdd(vn, Vector512.Create(F(0xbf317200)), vxc);
        vt = Avx512F.FusedMultiplyAdd(vn, Vector512.Create(F(0xb5bfbe8e)), vt);
        var vp = Avx512F.FusedMultiplyAdd(Vector512.Create(F(0x3c07cfce)), vt, Vector512.Create(F(0x3d2b9d0d)));
        vp = Avx512F.FusedMultiplyAdd(vp, vt, Vector512.Create(F(0x3e2aad40)));
        vp = Avx512F.FusedMultiplyAdd(vp, vt, Vector512.Create(F(0x3efffee3)));
        vp = Avx512F.FusedMultiplyAdd(vp, vt, Vector512.Create(F(0x3f7ffffb)));
        vt = Ftz(Avx512F.Multiply(vt, vs));
        var vf = Ftz(Avx512F.FusedMultiplyAdd(vt, vp, vs));
        return Vector512.ConditionalSelect(Vector512.LessThan(vx, Vector512.Create(F(0xc2aeac4f))), Vector512<float>.Zero, vf);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> ExpMinusMax256<TF>(Vector256<float> vi, Vector256<float> vmax) where TF : IFtzInput
    {
        var vmagic = Vector256.Create(F(0x4b40007f));
        var vx = Avx.Subtract(TF.On ? Ftz(vi) : vi, vmax);
        // Port note: as in ExpMinusMax512, lanes below the cutoff are computed on x = 0 (no subnormal intermediates).
        var vxc = Vector256.ConditionalSelect(Vector256.LessThan(vx, Vector256.Create(F(0xc2aeac4f))), Vector256<float>.Zero, vx);
        var vn = Fma.MultiplyAdd(vxc, Vector256.Create(F(0x3fb8aa3b)), vmagic);
        var vs = Avx2.ShiftLeftLogical(vn.AsInt32(), 23).AsSingle();
        vn = Avx.Subtract(vn, vmagic);
        var vt = Fma.MultiplyAdd(vn, Vector256.Create(F(0xbf317200)), vxc);
        vt = Fma.MultiplyAdd(vn, Vector256.Create(F(0xb5bfbe8e)), vt);
        var vp = Fma.MultiplyAdd(Vector256.Create(F(0x3c07cfce)), vt, Vector256.Create(F(0x3d2b9d0d)));
        vp = Fma.MultiplyAdd(vp, vt, Vector256.Create(F(0x3e2aad40)));
        vp = Fma.MultiplyAdd(vp, vt, Vector256.Create(F(0x3efffee3)));
        vp = Fma.MultiplyAdd(vp, vt, Vector256.Create(F(0x3f7ffffb)));
        vt = Ftz(Avx.Multiply(vt, vs));
        var vf = Ftz(Fma.MultiplyAdd(vt, vp, vs));
        return Avx.AndNot(Avx.Compare(vx, Vector256.Create(F(0xc2aeac4f)), FloatComparisonMode.OrderedLessThanSignaling), vf);
    }

    /// <summary>xnn_f32_raddstoreexpminusmax_ukernel__avx512f_rr2_p5_u64_acc2: stores exp(x - max), returns the
    /// sum (two accumulators over 64-element blocks, one for the rest, _mm512_reduce_add_ps halving tree).</summary>
    private static float RaddStoreExpMinusMax512<TF>(float* x, float* y, int n, float max) where TF : IFtzInput
    {
        var vmax = Vector512.Create(max);
        var vacc0 = Vector512<float>.Zero;
        var vacc1 = Vector512<float>.Zero;
        int i = 0;
        for (; i <= n - 64; i += 64)
        {
            var vf0 = ExpMinusMax512<TF>(Vector512.Load(x + i), vmax);
            var vf1 = ExpMinusMax512<TF>(Vector512.Load(x + i + 16), vmax);
            var vf2 = ExpMinusMax512<TF>(Vector512.Load(x + i + 32), vmax);
            var vf3 = ExpMinusMax512<TF>(Vector512.Load(x + i + 48), vmax);
            vf0.Store(y + i);
            vf1.Store(y + i + 16);
            vf2.Store(y + i + 32);
            vf3.Store(y + i + 48);
            vacc0 = Avx512F.Add(vacc0, vf0);
            vacc1 = Avx512F.Add(vacc1, vf1);
            vacc0 = Avx512F.Add(vacc0, vf2);
            vacc1 = Avx512F.Add(vacc1, vf3);
        }
        var vacc = Avx512F.Add(vacc0, vacc1);
        for (; i <= n - 16; i += 16)
        {
            var vf = ExpMinusMax512<TF>(Vector512.Load(x + i), vmax);
            vf.Store(y + i);
            vacc = Avx512F.Add(vacc, vf);
        }
        if (i < n)
        {
            int rem = n - i;
            float* buf = stackalloc float[16];
            Tail(x + i, buf, rem, 16);
            var vf = ExpMinusMax512<TF>(Vector512.Load(buf), vmax);
            vf.Store(buf);
            new Span<float>(buf, rem).CopyTo(new Span<float>(y + i, rem));
            // _mm512_mask_add_ps: lanes past the tail keep the accumulator.
            var mask = Vector512.LessThan(Vector512.Create(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Vector512.Create(rem)).AsSingle();
            vacc = Vector512.ConditionalSelect(mask, Avx512F.Add(vacc, vf), vacc);
        }
        var a256 = Avx.Add(vacc.GetLower(), vacc.GetUpper());
        return Reduce256(a256);
    }

    /// <summary>The 256 -> 128 -> movehl -> movehdup halving reduction.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Reduce256(Vector256<float> a)
    {
        var a128 = Sse.Add(a.GetLower(), a.GetUpper());
        a128 = Sse.Add(a128, Sse.MoveHighToLow(a128, a128));
        a128 = Sse.AddScalar(a128, Sse3.MoveHighAndDuplicate(a128));
        return a128.ToScalar();
    }

    /// <summary>xnn_f32_raddstoreexpminusmax_ukernel__avx2_rr2_p5_u32_acc2.</summary>
    private static float RaddStoreExpMinusMax256<TF>(float* x, float* y, int n, float max) where TF : IFtzInput
    {
        var vmax = Vector256.Create(max);
        var vacc0 = Vector256<float>.Zero;
        var vacc1 = Vector256<float>.Zero;
        int i = 0;
        for (; i <= n - 32; i += 32)
        {
            var vf0 = ExpMinusMax256<TF>(Vector256.Load(x + i), vmax);
            var vf1 = ExpMinusMax256<TF>(Vector256.Load(x + i + 8), vmax);
            var vf2 = ExpMinusMax256<TF>(Vector256.Load(x + i + 16), vmax);
            var vf3 = ExpMinusMax256<TF>(Vector256.Load(x + i + 24), vmax);
            vf0.Store(y + i);
            vf1.Store(y + i + 8);
            vf2.Store(y + i + 16);
            vf3.Store(y + i + 24);
            vacc0 = Avx.Add(vacc0, vf0);
            vacc1 = Avx.Add(vacc1, vf1);
            vacc0 = Avx.Add(vacc0, vf2);
            vacc1 = Avx.Add(vacc1, vf3);
        }
        var vacc = Avx.Add(vacc0, vacc1);
        for (; i <= n - 8; i += 8)
        {
            var vf = ExpMinusMax256<TF>(Vector256.Load(x + i), vmax);
            vf.Store(y + i);
            vacc = Avx.Add(vacc, vf);
        }
        if (i < n)
        {
            int rem = n - i;
            float* buf = stackalloc float[8];
            Tail(x + i, buf, rem, 8);
            var vf = ExpMinusMax256<TF>(Vector256.Load(buf), vmax);
            vf.Store(buf);
            new Span<float>(buf, rem).CopyTo(new Span<float>(y + i, rem));
            var mask = Vector256.LessThan(Vector256.Create(0, 1, 2, 3, 4, 5, 6, 7), Vector256.Create(rem)).AsSingle();
            vacc = Avx.Add(vacc, Avx.And(vf, mask));
        }
        return Reduce256(vacc);
    }

    /// <summary>sse2_rr2_p5's exp(x - max): the avx2 kernel's algorithm with separate multiplies and adds.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> ExpMinusMax128<TF>(Vector128<float> vi, Vector128<float> vmax) where TF : IFtzInput
    {
        var vmagic = Vector128.Create(F(0x4b40007f));
        var vx = Sse.Subtract(TF.On ? Ftz(vi) : vi, vmax);
        var vlow = Sse.CompareLessThan(vx, Vector128.Create(F(0xc2aeac4f)));
        // Port note: as in ExpMinusMax512, lanes below the cutoff are computed on x = 0 (no subnormal intermediates).
        var vxc = Sse.AndNot(vlow, vx);
        var vn = Sse.Add(Sse.Multiply(vxc, Vector128.Create(F(0x3fb8aa3b))), vmagic);
        var vs = Sse2.ShiftLeftLogical(vn.AsInt32(), 23).AsSingle();
        vn = Sse.Subtract(vn, vmagic);
        var vt = Sse.Add(Sse.Multiply(vn, Vector128.Create(F(0xbf317200))), vxc);
        vt = Sse.Add(Sse.Multiply(vn, Vector128.Create(F(0xb5bfbe8e))), vt);
        var vp = Sse.Add(Sse.Multiply(Vector128.Create(F(0x3c07cfce)), vt), Vector128.Create(F(0x3d2b9d0d)));
        vp = Sse.Add(Sse.Multiply(vp, vt), Vector128.Create(F(0x3e2aad40)));
        vp = Sse.Add(Sse.Multiply(vp, vt), Vector128.Create(F(0x3efffee3)));
        vp = Sse.Add(Sse.Multiply(vp, vt), Vector128.Create(F(0x3f7ffffb)));
        vt = Ftz(Sse.Multiply(vt, vs));
        var vf = Ftz(Sse.Add(Ftz(Sse.Multiply(vt, vp)), vs));
        return Sse.AndNot(vlow, vf);
    }

    /// <summary>xnn_f32_raddstoreexpminusmax_ukernel__sse2_rr2_p5_u16_acc2: two accumulators over blocks of 16, one for
    /// blocks of 4, the tail of 1-3 added as movelh (lanes 0, 1) then addss (lane 0), and (0 + 2) + (1 + 3).</summary>
    private static float RaddStoreExpMinusMax128<TF>(float* x, float* y, int n, float max) where TF : IFtzInput
    {
        var vmax = Vector128.Create(max);
        var vacc0 = Vector128<float>.Zero;
        var vacc1 = Vector128<float>.Zero;
        int i = 0;
        for (; i <= n - 16; i += 16)
        {
            var vf0 = ExpMinusMax128<TF>(Vector128.Load(x + i), vmax);
            var vf1 = ExpMinusMax128<TF>(Vector128.Load(x + i + 4), vmax);
            var vf2 = ExpMinusMax128<TF>(Vector128.Load(x + i + 8), vmax);
            var vf3 = ExpMinusMax128<TF>(Vector128.Load(x + i + 12), vmax);
            vf0.Store(y + i);
            vf1.Store(y + i + 4);
            vf2.Store(y + i + 8);
            vf3.Store(y + i + 12);
            vacc0 = Sse.Add(vacc0, vf0);
            vacc1 = Sse.Add(vacc1, vf1);
            vacc0 = Sse.Add(vacc0, vf2);
            vacc1 = Sse.Add(vacc1, vf3);
        }
        var vacc = Sse.Add(vacc0, vacc1);
        for (; i <= n - 4; i += 4)
        {
            var vf = ExpMinusMax128<TF>(Vector128.Load(x + i), vmax);
            vf.Store(y + i);
            vacc = Sse.Add(vacc, vf);
        }
        if (i < n)
        {
            int rem = n - i;
            float* buf = stackalloc float[4];
            Tail(x + i, buf, rem, 4);
            var vf = ExpMinusMax128<TF>(Vector128.Load(buf), vmax);
            vf.Store(buf);
            new Span<float>(buf, rem).CopyTo(new Span<float>(y + i, rem));
            if ((rem & 2) != 0)
            {
                vacc = Sse.Add(vacc, Sse.MoveLowToHigh(vf, Vector128<float>.Zero));
                vf = Sse.MoveHighToLow(vf, vf);
            }
            if ((rem & 1) != 0) vacc = Sse.AddScalar(vacc, vf);
        }
        vacc = Sse.Add(vacc, Sse.MoveHighToLow(vacc, vacc));
        vacc = Sse.AddScalar(vacc, Sse.Shuffle(vacc, vacc, 0b10_11_00_01));
        return vacc.ToScalar();
    }

    /// <summary>neonfma_rr1_p5's exp(x - max) (one-step range reduction with -ln2), FPCR.FZ emulated.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> ExpMinusMaxNeon<TF>(Vector128<float> vi, Vector128<float> vmax) where TF : IFtzInput
    {
        var vmagic = Vector128.Create(F(0x4b40007f));
        var vx = Ftz(AdvSimd.Subtract(TF.On ? Ftz(vi) : vi, vmax));
        var vlow = AdvSimd.CompareLessThan(vx, Vector128.Create(F(0xc2aeac4f)));
        // Port note: as in ExpMinusMax512, lanes below the cutoff are computed on x = 0 (no subnormal intermediates).
        var vxc = AdvSimd.BitwiseClear(vx, vlow);
        var vn = AdvSimd.FusedMultiplyAdd(vmagic, vxc, Vector128.Create(F(0x3fb8aa3b)));
        var vs = Vector128.ShiftLeft(vn.AsInt32(), 23).AsSingle();
        vn = AdvSimd.Subtract(vn, vmagic);
        var vt = Ftz(AdvSimd.FusedMultiplyAdd(vxc, vn, Vector128.Create(F(0xbf317218))));
        var vp = AdvSimd.FusedMultiplyAdd(Vector128.Create(F(0x3d2b9d0d)), Vector128.Create(F(0x3c07cfce)), vt);
        vp = AdvSimd.FusedMultiplyAdd(Vector128.Create(F(0x3e2aad40)), vp, vt);
        vp = AdvSimd.FusedMultiplyAdd(Vector128.Create(F(0x3efffee3)), vp, vt);
        vp = AdvSimd.FusedMultiplyAdd(Vector128.Create(F(0x3f7ffffb)), vp, vt);
        vt = Ftz(AdvSimd.Multiply(vt, vs));
        var vf = Ftz(AdvSimd.FusedMultiplyAdd(vs, vp, vt));
        return AdvSimd.BitwiseClear(vf, vlow);
    }

    /// <summary>xnn_f32_raddstoreexpminusmax_ukernel__neonfma_rr1_p5_u16_acc2 (aarch64): two accumulators over blocks
    /// of 16 (summed), blocks of 4 into their sum, vaddvq (pairwise: (0 + 1) + (2 + 3)), then the tail's lanes 0 + 1
    /// (vaddv) and lane 2 added to the scalar.</summary>
    private static float RaddStoreExpMinusMaxNeon<TF>(float* x, float* y, int n, float max) where TF : IFtzInput
    {
        var vmax = Vector128.Create(max);
        var vacc0 = Vector128<float>.Zero;
        var vacc1 = Vector128<float>.Zero;
        int i = 0;
        for (; i <= n - 16; i += 16)
        {
            var vf0 = ExpMinusMaxNeon<TF>(Vector128.Load(x + i), vmax);
            var vf1 = ExpMinusMaxNeon<TF>(Vector128.Load(x + i + 4), vmax);
            var vf2 = ExpMinusMaxNeon<TF>(Vector128.Load(x + i + 8), vmax);
            var vf3 = ExpMinusMaxNeon<TF>(Vector128.Load(x + i + 12), vmax);
            vf0.Store(y + i);
            vf1.Store(y + i + 4);
            vf2.Store(y + i + 8);
            vf3.Store(y + i + 12);
            vacc0 = Ftz(AdvSimd.Add(vacc0, vf0));
            vacc1 = Ftz(AdvSimd.Add(vacc1, vf1));
            vacc0 = Ftz(AdvSimd.Add(vacc0, vf2));
            vacc1 = Ftz(AdvSimd.Add(vacc1, vf3));
        }
        var vacc = Ftz(AdvSimd.Add(vacc0, vacc1));
        for (; i <= n - 4; i += 4)
        {
            var vf = ExpMinusMaxNeon<TF>(Vector128.Load(x + i), vmax);
            vf.Store(y + i);
            vacc = Ftz(AdvSimd.Add(vacc, vf));
        }
        var p = Ftz(AdvSimd.Arm64.AddPairwise(vacc, vacc));
        float acc = Ftz(p.GetElement(0) + p.GetElement(1));
        if (i < n)
        {
            int rem = n - i;
            float* buf = stackalloc float[4];
            Tail(x + i, buf, rem, 4);
            var vf = ExpMinusMaxNeon<TF>(Vector128.Load(buf), vmax);
            vf.Store(buf);
            new Span<float>(buf, rem).CopyTo(new Span<float>(y + i, rem));
            int k = 0;
            if ((rem & 2) != 0)
            {
                acc = Ftz(acc + Ftz(buf[0] + buf[1]));
                k = 2;
            }
            if ((rem & 1) != 0) acc = Ftz(acc + buf[k]);
        }
        return acc;
    }
}

/// <summary>Whether XNNPACK's softmax kernels flush subnormal inputs (DAZ emulation) for the row at hand.</summary>
internal interface IFtzInput { static abstract bool On { get; } }
internal readonly struct FtzInputOn : IFtzInput { public static bool On => true; }
internal readonly struct FtzInputOff : IFtzInput { public static bool On => false; }
