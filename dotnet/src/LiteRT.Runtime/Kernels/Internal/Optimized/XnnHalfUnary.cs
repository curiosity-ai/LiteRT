// Ports of the XNNPACK f16 unary micro-kernels that the FP16 odml.swiglu lowering runs on x86 (OdmlComposites.Swiglu):
//   xnn_f16_vsigmoid_ukernel__avx2_rr1_p2_rcp_u32 (src/f16-vsigmoid/gen/f16-vsigmoid-avx2-rr1-p2-rcp-u32.c; the only
//       x86 f16 sigmoid, AVX2 + F16C),
//   xnn_f16_f32acc_vapproxgelu_ukernel__avx512f_rational_6_4_div_u32 and ..._f16c_rational_6_4_div_u16
//       (src/f16-vapproxgelu/gen/f16-f32acc-vapproxgelu-{avx512f,f16c}-rational-6-4-div.c: f32 arithmetic, with FMA on
//       AVX-512 and separate multiplies and adds on AVX), and on AVX512-FP16 CPUs
//       xnn_f16_vapproxgelu_ukernel__avx512fp16_rational_6_4_div_u32 (src/f16-vapproxgelu/gen/
//       f16-vapproxgelu-avx512fp16-rational-6-4-div.c: native f16 arithmetic, emulated),
//   xnn_f16_vgelu_ukernel__scalar_rational_6_4_div_u4 (src/f16-vgelu/gen/f16-vgelu-scalar-rational-6-4-div.c, x86 has
//       no other f16 GELU: every operation rounds to f16, xnn_fmadd_f16 as a float multiply and add rounded once),
// and the f16 binary multiply (f32 product of the halves, which is exact, rounded to f16). Without F16C XNNPACK has
// no f16 kernels and runs the ops in fp32 (Fp32Fallback, NarrowNoF16C; src/subgraph/rewrites/cvt_to_fp32.cc).
// The kernels read and write whole vectors; the port runs the vector body on a zero-padded copy of the tail, which
// gives the same per-element results.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using LiteRT.Runtime.Kernels.Internal;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

public static unsafe class XnnHalfUnary
{
    /// <summary>Whether XNNPACK has an f16 sigmoid on this machine (AVX2 with F16C, which every AVX2 CPU has).</summary>
    public static bool SigmoidSupported => Avx2.IsSupported && Fma.IsSupported;

    /// <summary>
    /// x86 without F16C (.NET exposes F16C only with AVX2): XNNPACK has no f16 micro-kernels there
    /// (xnn_is_f16_compatible_config), and its subgraph rewrite (src/subgraph/rewrites/cvt_to_fp32.cc,
    /// xnn_subgraph_fallback_from_fp16_to_fp32) runs the f16 ops in fp32: converts from f16 before them, fp32 values
    /// between them, and a convert to f16 (<see cref="NarrowNoF16C"/>) where an f16 value is needed.
    /// </summary>
    internal static bool Fp32Fallback => X86Base.IsSupported && !Avx2.IsSupported;

    /// <summary>
    /// XNNPACK's f32 -> f16 convert on x86 without F16C (src/f32-f16-vcvt/{avx,sse41,sse2}.c.in): round to nearest
    /// even like <c>(Half)x</c>, except that every NaN becomes 0x7E00 with its sign.
    /// </summary>
    internal static void NarrowNoF16C(float* x, ushort* y, long n)
    {
        for (long i = 0; i < n; i++) y[i] = NarrowNoF16C(x[i]);
    }

    /// <summary>One element of <see cref="NarrowNoF16C(float*, ushort*, long)"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static ushort NarrowNoF16C(float v) =>
        float.IsNaN(v) ? (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16 & 0x8000 | 0x7E00) : BitConverter.HalfToUInt16Bits((Half)v);

    private static float F(int bits) => BitConverter.Int32BitsToSingle(bits);

    /// <summary>y = sigmoid(x), xnn_f16_vsigmoid_ukernel__avx2_rr1_p2_rcp_u32 (the reference SigmoidOp without F16C).</summary>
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
            if (Avx512Fp16) ApproxGeluFp16(px, py, x.Length);
            else if (Avx512F.IsSupported) Blocks<ApproxGeluFmaK>(px, py, x.Length);
            else Blocks<ApproxGeluK>(px, py, x.Length);
        }
    }

    /// <summary>
    /// Whether the CPU has AVX512-FP16 (CPUID.(EAX=7, ECX=0):EDX[23], e.g. Sapphire Rapids), for which XNNPACK picks its
    /// native f16 kernels (src/configs/unary-elementwise-config.c: xnn_arch_x86_avx512fp16). .NET has no FP16
    /// intrinsics; the port emulates them (<see cref="ApproxGeluFp16"/>).
    /// </summary>
    internal static readonly bool Avx512Fp16 = Avx512F.IsSupported && Avx512BW.IsSupported && Avx512F.VL.IsSupported
        && (X86Base.CpuId(7, 0).Edx >> 23 & 1) != 0;

    /// <summary>
    /// xnn_f16_vapproxgelu_ukernel__avx512fp16_rational_6_4_div_u32 (src/f16-vapproxgelu/gen/
    /// f16-vapproxgelu-avx512fp16-rational-6-4-div.c), element by element: every operation in f16 (vmulph / vaddph /
    /// vfmadd*ph round once, and the FP16 instructions keep subnormals whatever MXCSR says), clamp 3.26367188
    /// (XNN_SIMD_HAS_NATIVE_FMA), and xnn_div_f16 = p · vrcpph(q) (<see cref="Rcpph"/>).
    /// </summary>
    private static void ApproxGeluFp16(Half* x, Half* y, int n)
    {
        int i = 0;
        for (; i + 16 <= n; i += 16)
            ApproxGeluFp16V(Vector256.Load((ushort*)x + i)).Store((ushort*)y + i);
        if (i < n) ApproxGeluFp16Scalar(x + i, y + i, n - i);
    }

    /// <summary>The scalar form of <see cref="ApproxGeluFp16"/> (tails; the reference of the vector form).</summary>
    internal static void ApproxGeluFp16Scalar(Half* x, Half* y, int n)
    {
        Half vmax = (Half)3.26367188e+00f, vnegMax = H16Sub((Half)0.0f, vmax);
        Half a1 = (Half)7.9763704538e-01f, a3 = (Half)1.4811584353e-01f, a5 = (Half)4.3507730588e-03f;
        Half b2 = (Half)3.5130375624e-01f, b4 = (Half)4.0821321309e-02f, one = (Half)1.0f, half = (Half)0.5f;
        for (int i = 0; i < n; i++)
        {
            Half xo = x[i];
            Half v = H16Min(vmax, xo);
            v = H16Max(vnegMax, v);
            Half v2 = H16Mul(v, v);
            Half p = H16Fma(v2, a5, a3);
            p = H16Fma(v2, p, a1);
            p = H16Mul(v, p);
            Half q = H16Fma(v2, b4, b2);
            q = H16Fma(v2, q, one);
            Half erf = H16Mul(p, Rcpph(q));
            y[i] = H16Mul(H16Mul(xo, half), H16Add(erf, one));
        }
    }

    /// <summary>
    /// 16 elements of <see cref="ApproxGeluFp16"/> in f32 / f64 vectors: each f16 operation is the exact f32 result
    /// (products of two halves, and sums: f32's 24 bits are more than 2 · 11 + 2, so its rounding is innocuous) rounded
    /// to f16 by <see cref="RoundH(Vector512{float})"/>; the fused multiply-adds are exact in f64 (see H16Fma) and
    /// rounded to f16 once (<see cref="RoundH(Vector512{double})"/>). NaN inputs give the input quieted (the scalar
    /// form's propagation), selected at the end.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<ushort> ApproxGeluFp16V(Vector256<ushort> h)
    {
        var hx = Avx512F.ConvertToVector512UInt32(h);
        var xo = HalfToSingle(hx);
        var vmax = Vector512.Create(3.26367188e+00f); // f16-representable: (Half)3.26367188f == 3.26367188f
        float a1 = (float)(Half)7.9763704538e-01f, a3 = (float)(Half)1.4811584353e-01f, a5 = (float)(Half)4.3507730588e-03f;
        float b2 = (float)(Half)3.5130375624e-01f, b4 = (float)(Half)4.0821321309e-02f;
        var v = Avx512F.Min(vmax, xo);   // vminph(max, x): x unless max < x
        v = Avx512F.Max(-vmax, v);       // vmaxph(-max, v)
        var v2 = RoundH(v * v);
        var p = FmaH(v2, Vector512.Create(a5), Vector512.Create(a3));
        p = FmaH(v2, p, Vector512.Create(a1));
        p = RoundH(v * p);
        var q = FmaH(v2, Vector512.Create(b4), Vector512.Create(b2));
        q = FmaH(v2, q, Vector512.Create(1.0f));
        var erf = RoundH(p * RcpphV(q));
        var y = RoundH(RoundH(xo * Vector512.Create(0.5f)) * RoundH(erf + Vector512.Create(1.0f)));
        var hy = SingleToHalf(y);
        // NaN inputs: the input quieted.
        var nan = Vector512.GreaterThan(hx & Vector512.Create(0x7FFFu), Vector512.Create(0x7C00u));
        hy = Vector512.ConditionalSelect(nan, hx | Vector512.Create(0x200u), hy);
        return Avx512F.ConvertToVector256UInt16(hy);
    }

    /// <summary>f16 bits (in 32-bit lanes) to f32, exactly (NaN payloads kept).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> HalfToSingle(Vector512<uint> h)
    {
        var sign = (h & Vector512.Create(0x8000u)) << 16;
        var e = (h >> 10) & Vector512.Create(0x1Fu);
        var m = h & Vector512.Create(0x3FFu);
        var normal = sign | ((e + Vector512.Create(112u)) << 23) | (m << 13);
        var special = sign | Vector512.Create(0x7F800000u) | (m << 13);
        var sub = (Avx512F.ConvertToVector512Single(m.AsInt32()) * Vector512.Create(5.96046448e-8f)).AsUInt32() | sign; // m · 2^-24
        var r = Vector512.ConditionalSelect(Vector512.Equals(e, Vector512.Create(31u)), special, normal);
        return Vector512.ConditionalSelect(Vector512.Equals(e, Vector512<uint>.Zero), sub, r).AsSingle();
    }

    /// <summary>f32 values that are f16-representable (or ±inf / NaN) to f16 bits in 32-bit lanes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<uint> SingleToHalf(Vector512<float> x)
    {
        var b = x.AsUInt32();
        var sign = (b >> 16) & Vector512.Create(0x8000u);
        var abs = b & Vector512.Create(0x7FFFFFFFu);
        var e = abs >> 23;
        var normal = ((e - Vector512.Create(112u)) << 10) | ((abs >> 13) & Vector512.Create(0x3FFu));
        var sub = Avx512F.ConvertToVector512UInt32(abs.AsSingle() * Vector512.Create(16777216f)); // exact: a multiple of 2^-24
        var r = Vector512.ConditionalSelect(Vector512.LessThan(e, Vector512.Create(113u)), sub, normal);
        r = Vector512.ConditionalSelect(Vector512.Equals(abs, Vector512.Create(0x7F800000u)), Vector512.Create(0x7C00u), r);
        var nan = Vector512.Create(0x7E00u) | ((abs >> 13) & Vector512.Create(0x3FFu));
        r = Vector512.ConditionalSelect(Vector512.GreaterThan(abs, Vector512.Create(0x7F800000u)), nan, r);
        return r | sign;
    }

    /// <summary>
    /// Rounds to the nearest f16 value (ties to even), as f32: |x| + 1.5 · 2^(e + 13) - 1.5 · 2^(e + 13) rounds |x| to
    /// a multiple of 2^(e - 10), f16's spacing in x's binade 2^e (e at least -14: the subnormal spacing 2^-24); above
    /// 65504 the result is infinite. The sign is put back (so -0 stays -0); NaN stays NaN.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> RoundH(Vector512<float> x)
    {
        var b = x.AsUInt32();
        var abs = b & Vector512.Create(0x7FFFFFFFu);
        var e = Vector512.Max(abs & Vector512.Create(0x7F800000u), Vector512.Create(113u << 23));
        var m = ((e + Vector512.Create(13u << 23)) | Vector512.Create(0x00400000u)).AsSingle();
        var r = (abs.AsSingle() + m) - m;
        r = Vector512.ConditionalSelect(Vector512.GreaterThan(r, Vector512.Create(65504f)), Vector512.Create(float.PositiveInfinity), r);
        r = Vector512.ConditionalSelect(Vector512.GreaterThan(abs, Vector512.Create(0x7F800000u)).AsSingle(), abs.AsSingle(), r);
        return (r.AsUInt32() | (b & Vector512.Create(0x80000000u))).AsSingle();
    }

    /// <summary><see cref="RoundH(Vector512{float})"/> in f64 (finite values here): spacing 2^(e - 10) from
    /// 1.5 · 2^(e + 42).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> RoundH(Vector512<double> x)
    {
        var b = x.AsUInt64();
        var abs = b & Vector512.Create(0x7FFFFFFFFFFFFFFFul);
        var e = Vector512.Max(abs & Vector512.Create(0x7FF0000000000000ul), Vector512.Create((ulong)(1023 - 14) << 52));
        var m = ((e + Vector512.Create(42ul << 52)) | Vector512.Create(0x0008000000000000ul)).AsDouble();
        var r = (abs.AsDouble() + m) - m;
        r = Vector512.ConditionalSelect(Vector512.GreaterThan(r, Vector512.Create(65504.0)), Vector512.Create(double.PositiveInfinity), r);
        return (r.AsUInt64() | (b & Vector512.Create(0x8000000000000000ul))).AsDouble();
    }

    /// <summary>f16 fma(a, b, c) rounded once (exact in f64 for this kernel's operands).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> FmaH(Vector512<float> a, Vector512<float> b, Vector512<float> c)
    {
        var lo = RoundH(Avx512F.ConvertToVector512Double(a.GetLower()) * Avx512F.ConvertToVector512Double(b.GetLower())
            + Avx512F.ConvertToVector512Double(c.GetLower()));
        var hi = RoundH(Avx512F.ConvertToVector512Double(a.GetUpper()) * Avx512F.ConvertToVector512Double(b.GetUpper())
            + Avx512F.ConvertToVector512Double(c.GetUpper()));
        return Vector512.Create(Avx512F.ConvertToVector256Single(lo), Avx512F.ConvertToVector256Single(hi));
    }

    /// <summary><see cref="Rcpph"/> for f16 values q in [1, 2^14) (this kernel's denominators; NaN lanes are replaced
    /// by the caller): the table's significand, the exponent negated.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> RcpphV(Vector512<float> q)
    {
        var b = q.AsUInt32();
        var m = ((b >> 13) & Vector512.Create(0x3FFu)).AsInt32();
        var e = (b >> 23) & Vector512.Create(0xFFu);   // f32 exponent (biased 127) of q
        var t = Vector512.Create(Avx2.GatherVector256(RcpphTable32, m.GetLower(), 4), Avx2.GatherVector256(RcpphTable32, m.GetUpper(), 4)).AsUInt32();
        // f16 exponent of the result: (t >> 10) + 15 - (e - 112); as f32: + 112.
        var re = (t >> 10) + Vector512.Create(15u + 112u + 112u) - e;
        return ((b & Vector512.Create(0x80000000u)) | (re << 23) | ((t & Vector512.Create(0x3FFu)) << 13)).AsSingle();
    }

    private static readonly int* RcpphTable32 = MakeRcpphTable32();

    private static int* MakeRcpphTable32()
    {
        int* t = (int*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc(1024 * 4, 64);
        for (int i = 0; i < 1024; i++) t[i] = RcpphTable[i];
        return t;
    }

    // AVX512-FP16 arithmetic on one element. The f32 product / sum of two halves rounds to f16 exactly once (f32 has
    // more than 2 · 11 + 2 bits); the fused multiply-add is exact in double for the operands here (|a · b| and |c|
    // within 2^±24 of each other) and rounds once. NaN operands: the first one, quieted (x86 propagation).
    private static Half H16Quiet(Half a) => BitConverter.UInt16BitsToHalf((ushort)(BitConverter.HalfToUInt16Bits(a) | 0x200));
    private static Half H16Mul(Half a, Half b) =>
        Half.IsNaN(a) ? H16Quiet(a) : Half.IsNaN(b) ? H16Quiet(b) : (Half)((float)a * (float)b);
    private static Half H16Add(Half a, Half b) =>
        Half.IsNaN(a) ? H16Quiet(a) : Half.IsNaN(b) ? H16Quiet(b) : (Half)((float)a + (float)b);
    private static Half H16Sub(Half a, Half b) =>
        Half.IsNaN(a) ? H16Quiet(a) : Half.IsNaN(b) ? H16Quiet(b) : (Half)((float)a - (float)b);
    private static Half H16Fma(Half a, Half b, Half c) =>
        Half.IsNaN(a) ? H16Quiet(a) : Half.IsNaN(b) ? H16Quiet(b) : Half.IsNaN(c) ? H16Quiet(c)
        : (Half)((double)a * (double)b + (double)c);
    // vminph / vmaxph: a when a < b (a > b), else b (so b where either is NaN).
    private static Half H16Min(Half a, Half b) => (float)a < (float)b ? a : b;
    private static Half H16Max(Half a, Half b) => (float)a > (float)b ? a : b;

    /// <summary>
    /// vrcpph: an approximate reciprocal that depends only on the significand for results in the normal range
    /// (table: the instruction's results for [1, 2), read on a Sapphire Rapids CPU), ±0 -> ±inf, ±inf -> ±0, NaN
    /// quieted. Port note: inputs whose reciprocal is subnormal or overflows (|q| > 2^14 or subnormal q) are not in the
    /// table; the kernel's q = 1 + x² · (…) never is, and they round the exact reciprocal instead.
    /// </summary>
    private static Half Rcpph(Half q)
    {
        ushort b = BitConverter.HalfToUInt16Bits(q);
        int e = b >> 10 & 31, m = b & 1023;
        ushort sign = (ushort)(b & 0x8000);
        if (e == 31) return m != 0 ? H16Quiet(q) : BitConverter.UInt16BitsToHalf(sign);
        if (e == 0 && m == 0) return BitConverter.UInt16BitsToHalf((ushort)(sign | 0x7C00));
        ushort r = RcpphTable[m];
        int re = (r >> 10) + 15 - e;
        if (e == 0 || re < 1 || re > 30) return (Half)(1.0 / (double)q);
        return BitConverter.UInt16BitsToHalf((ushort)(sign | re << 10 | r & 1023));
    }

    private static ReadOnlySpan<ushort> RcpphTable =>
    [
        0x3C00, 0x3BFE, 0x3BFC, 0x3BFA, 0x3BF8, 0x3BF6, 0x3BF4, 0x3BF2, 0x3BF0, 0x3BEE, 0x3BEC, 0x3BEA, 0x3BE8, 0x3BE6, 0x3BE4, 0x3BE2,
        0x3BE0, 0x3BDF, 0x3BDD, 0x3BDB, 0x3BD9, 0x3BD7, 0x3BD5, 0x3BD3, 0x3BD1, 0x3BCF, 0x3BCD, 0x3BCB, 0x3BCA, 0x3BC8, 0x3BC6, 0x3BC4,
        0x3BC2, 0x3BC0, 0x3BBE, 0x3BBC, 0x3BBA, 0x3BB9, 0x3BB7, 0x3BB5, 0x3BB3, 0x3BB1, 0x3BAF, 0x3BAE, 0x3BAC, 0x3BAA, 0x3BA8, 0x3BA6,
        0x3BA4, 0x3BA2, 0x3BA1, 0x3B9F, 0x3B9D, 0x3B9B, 0x3B99, 0x3B98, 0x3B96, 0x3B94, 0x3B92, 0x3B90, 0x3B8F, 0x3B8D, 0x3B8B, 0x3B89,
        0x3B87, 0x3B86, 0x3B84, 0x3B82, 0x3B80, 0x3B7F, 0x3B7D, 0x3B7B, 0x3B7A, 0x3B78, 0x3B76, 0x3B74, 0x3B73, 0x3B71, 0x3B6F, 0x3B6D,
        0x3B6C, 0x3B6A, 0x3B68, 0x3B66, 0x3B65, 0x3B63, 0x3B61, 0x3B60, 0x3B5E, 0x3B5C, 0x3B5B, 0x3B59, 0x3B57, 0x3B55, 0x3B54, 0x3B52,
        0x3B50, 0x3B4F, 0x3B4D, 0x3B4B, 0x3B4A, 0x3B48, 0x3B47, 0x3B45, 0x3B43, 0x3B42, 0x3B40, 0x3B3E, 0x3B3D, 0x3B3B, 0x3B39, 0x3B38,
        0x3B36, 0x3B34, 0x3B33, 0x3B31, 0x3B30, 0x3B2E, 0x3B2C, 0x3B2B, 0x3B29, 0x3B28, 0x3B26, 0x3B24, 0x3B23, 0x3B21, 0x3B20, 0x3B1E,
        0x3B1C, 0x3B1B, 0x3B19, 0x3B18, 0x3B16, 0x3B15, 0x3B13, 0x3B11, 0x3B10, 0x3B0E, 0x3B0D, 0x3B0B, 0x3B0A, 0x3B08, 0x3B07, 0x3B05,
        0x3B03, 0x3B02, 0x3B00, 0x3AFF, 0x3AFD, 0x3AFC, 0x3AFA, 0x3AF9, 0x3AF7, 0x3AF6, 0x3AF4, 0x3AF3, 0x3AF1, 0x3AF0, 0x3AEE, 0x3AED,
        0x3AEB, 0x3AEA, 0x3AE8, 0x3AE7, 0x3AE5, 0x3AE4, 0x3AE2, 0x3AE1, 0x3ADF, 0x3ADE, 0x3ADC, 0x3ADB, 0x3AD9, 0x3AD8, 0x3AD7, 0x3AD5,
        0x3AD4, 0x3AD2, 0x3AD1, 0x3ACF, 0x3ACE, 0x3ACC, 0x3ACB, 0x3ACA, 0x3AC8, 0x3AC7, 0x3AC5, 0x3AC4, 0x3AC2, 0x3AC1, 0x3ABF, 0x3ABE,
        0x3ABD, 0x3ABB, 0x3ABA, 0x3AB8, 0x3AB7, 0x3AB6, 0x3AB4, 0x3AB3, 0x3AB1, 0x3AB0, 0x3AAF, 0x3AAD, 0x3AAC, 0x3AAA, 0x3AA9, 0x3AA8,
        0x3AA6, 0x3AA5, 0x3AA3, 0x3AA2, 0x3AA1, 0x3A9F, 0x3A9E, 0x3A9D, 0x3A9B, 0x3A9A, 0x3A99, 0x3A97, 0x3A96, 0x3A94, 0x3A93, 0x3A92,
        0x3A90, 0x3A8F, 0x3A8E, 0x3A8C, 0x3A8B, 0x3A8A, 0x3A88, 0x3A87, 0x3A86, 0x3A84, 0x3A83, 0x3A82, 0x3A80, 0x3A7F, 0x3A7E, 0x3A7C,
        0x3A7B, 0x3A7A, 0x3A79, 0x3A77, 0x3A76, 0x3A75, 0x3A73, 0x3A72, 0x3A71, 0x3A6F, 0x3A6E, 0x3A6D, 0x3A6C, 0x3A6A, 0x3A69, 0x3A68,
        0x3A66, 0x3A65, 0x3A64, 0x3A63, 0x3A61, 0x3A60, 0x3A5F, 0x3A5E, 0x3A5C, 0x3A5B, 0x3A5A, 0x3A58, 0x3A57, 0x3A56, 0x3A55, 0x3A53,
        0x3A52, 0x3A51, 0x3A50, 0x3A4E, 0x3A4D, 0x3A4C, 0x3A4B, 0x3A4A, 0x3A48, 0x3A47, 0x3A46, 0x3A45, 0x3A43, 0x3A42, 0x3A41, 0x3A40,
        0x3A3E, 0x3A3D, 0x3A3C, 0x3A3B, 0x3A3A, 0x3A38, 0x3A37, 0x3A36, 0x3A35, 0x3A34, 0x3A32, 0x3A31, 0x3A30, 0x3A2F, 0x3A2E, 0x3A2C,
        0x3A2B, 0x3A2A, 0x3A29, 0x3A28, 0x3A26, 0x3A25, 0x3A24, 0x3A23, 0x3A22, 0x3A21, 0x3A1F, 0x3A1E, 0x3A1D, 0x3A1C, 0x3A1B, 0x3A1A,
        0x3A18, 0x3A17, 0x3A16, 0x3A15, 0x3A14, 0x3A13, 0x3A11, 0x3A10, 0x3A0F, 0x3A0E, 0x3A0D, 0x3A0C, 0x3A0B, 0x3A09, 0x3A08, 0x3A07,
        0x3A06, 0x3A05, 0x3A04, 0x3A03, 0x3A02, 0x3A00, 0x39FF, 0x39FE, 0x39FD, 0x39FC, 0x39FB, 0x39FA, 0x39F9, 0x39F7, 0x39F6, 0x39F5,
        0x39F4, 0x39F3, 0x39F2, 0x39F1, 0x39F0, 0x39EF, 0x39EE, 0x39EC, 0x39EB, 0x39EA, 0x39E9, 0x39E8, 0x39E7, 0x39E6, 0x39E5, 0x39E4,
        0x39E3, 0x39E1, 0x39E0, 0x39DF, 0x39DE, 0x39DD, 0x39DC, 0x39DB, 0x39DA, 0x39D9, 0x39D8, 0x39D7, 0x39D6, 0x39D5, 0x39D4, 0x39D3,
        0x39D1, 0x39D0, 0x39CF, 0x39CE, 0x39CD, 0x39CC, 0x39CB, 0x39CA, 0x39C9, 0x39C8, 0x39C7, 0x39C6, 0x39C5, 0x39C4, 0x39C3, 0x39C2,
        0x39C1, 0x39C0, 0x39BF, 0x39BE, 0x39BD, 0x39BC, 0x39BB, 0x39BA, 0x39B9, 0x39B7, 0x39B6, 0x39B5, 0x39B4, 0x39B3, 0x39B2, 0x39B1,
        0x39B0, 0x39AF, 0x39AE, 0x39AD, 0x39AC, 0x39AB, 0x39AA, 0x39A9, 0x39A8, 0x39A7, 0x39A6, 0x39A5, 0x39A4, 0x39A3, 0x39A2, 0x39A1,
        0x39A0, 0x399F, 0x399E, 0x399D, 0x399C, 0x399B, 0x399A, 0x3999, 0x3999, 0x3998, 0x3997, 0x3996, 0x3995, 0x3994, 0x3993, 0x3992,
        0x3991, 0x3990, 0x398F, 0x398E, 0x398D, 0x398C, 0x398B, 0x398A, 0x3989, 0x3988, 0x3987, 0x3986, 0x3985, 0x3984, 0x3983, 0x3982,
        0x3981, 0x3980, 0x397F, 0x397F, 0x397E, 0x397D, 0x397C, 0x397B, 0x397A, 0x3979, 0x3978, 0x3977, 0x3976, 0x3975, 0x3974, 0x3973,
        0x3972, 0x3971, 0x3971, 0x3970, 0x396F, 0x396E, 0x396D, 0x396C, 0x396B, 0x396A, 0x3969, 0x3968, 0x3967, 0x3966, 0x3966, 0x3965,
        0x3964, 0x3963, 0x3962, 0x3961, 0x3960, 0x395F, 0x395E, 0x395D, 0x395D, 0x395C, 0x395B, 0x395A, 0x3959, 0x3958, 0x3957, 0x3956,
        0x3955, 0x3954, 0x3954, 0x3953, 0x3952, 0x3951, 0x3950, 0x394F, 0x394E, 0x394D, 0x394D, 0x394C, 0x394B, 0x394A, 0x3949, 0x3948,
        0x3947, 0x3946, 0x3946, 0x3945, 0x3944, 0x3943, 0x3942, 0x3941, 0x3940, 0x393F, 0x393F, 0x393E, 0x393D, 0x393C, 0x393B, 0x393A,
        0x3939, 0x3939, 0x3938, 0x3937, 0x3936, 0x3935, 0x3934, 0x3934, 0x3933, 0x3932, 0x3931, 0x3930, 0x392F, 0x392E, 0x392E, 0x392D,
        0x392C, 0x392B, 0x392A, 0x3929, 0x3929, 0x3928, 0x3927, 0x3926, 0x3925, 0x3925, 0x3924, 0x3923, 0x3922, 0x3921, 0x3920, 0x3920,
        0x391F, 0x391E, 0x391D, 0x391C, 0x391B, 0x391B, 0x391A, 0x3919, 0x3918, 0x3917, 0x3917, 0x3916, 0x3915, 0x3914, 0x3913, 0x3913,
        0x3912, 0x3911, 0x3910, 0x390F, 0x390F, 0x390E, 0x390D, 0x390C, 0x390B, 0x390B, 0x390A, 0x3909, 0x3908, 0x3907, 0x3907, 0x3906,
        0x3905, 0x3904, 0x3903, 0x3903, 0x3902, 0x3901, 0x3900, 0x3900, 0x38FF, 0x38FE, 0x38FD, 0x38FC, 0x38FC, 0x38FB, 0x38FA, 0x38F9,
        0x38F9, 0x38F8, 0x38F7, 0x38F6, 0x38F5, 0x38F5, 0x38F4, 0x38F3, 0x38F2, 0x38F2, 0x38F1, 0x38F0, 0x38EF, 0x38EF, 0x38EE, 0x38ED,
        0x38EC, 0x38EC, 0x38EB, 0x38EA, 0x38E9, 0x38E9, 0x38E8, 0x38E7, 0x38E6, 0x38E6, 0x38E5, 0x38E4, 0x38E3, 0x38E3, 0x38E2, 0x38E1,
        0x38E0, 0x38E0, 0x38DF, 0x38DE, 0x38DD, 0x38DD, 0x38DC, 0x38DB, 0x38DA, 0x38DA, 0x38D9, 0x38D8, 0x38D7, 0x38D7, 0x38D6, 0x38D5,
        0x38D5, 0x38D4, 0x38D3, 0x38D2, 0x38D2, 0x38D1, 0x38D0, 0x38CF, 0x38CF, 0x38CE, 0x38CD, 0x38CD, 0x38CC, 0x38CB, 0x38CA, 0x38CA,
        0x38C9, 0x38C8, 0x38C8, 0x38C7, 0x38C6, 0x38C5, 0x38C5, 0x38C4, 0x38C3, 0x38C3, 0x38C2, 0x38C1, 0x38C0, 0x38C0, 0x38BF, 0x38BE,
        0x38BE, 0x38BD, 0x38BC, 0x38BC, 0x38BB, 0x38BA, 0x38B9, 0x38B9, 0x38B8, 0x38B7, 0x38B7, 0x38B6, 0x38B5, 0x38B5, 0x38B4, 0x38B3,
        0x38B2, 0x38B2, 0x38B1, 0x38B0, 0x38B0, 0x38AF, 0x38AE, 0x38AE, 0x38AD, 0x38AC, 0x38AC, 0x38AB, 0x38AA, 0x38AA, 0x38A9, 0x38A8,
        0x38A8, 0x38A7, 0x38A6, 0x38A6, 0x38A5, 0x38A4, 0x38A4, 0x38A3, 0x38A2, 0x38A2, 0x38A1, 0x38A0, 0x38A0, 0x389F, 0x389E, 0x389D,
        0x389D, 0x389C, 0x389B, 0x389B, 0x389A, 0x389A, 0x3899, 0x3898, 0x3898, 0x3897, 0x3896, 0x3896, 0x3895, 0x3894, 0x3894, 0x3893,
        0x3892, 0x3892, 0x3891, 0x3890, 0x3890, 0x388F, 0x388E, 0x388E, 0x388D, 0x388C, 0x388C, 0x388B, 0x388B, 0x388A, 0x3889, 0x3889,
        0x3888, 0x3887, 0x3887, 0x3886, 0x3885, 0x3885, 0x3884, 0x3883, 0x3883, 0x3882, 0x3882, 0x3881, 0x3880, 0x3880, 0x387F, 0x387E,
        0x387E, 0x387D, 0x387C, 0x387C, 0x387B, 0x387B, 0x387A, 0x3879, 0x3879, 0x3878, 0x3878, 0x3877, 0x3876, 0x3876, 0x3875, 0x3874,
        0x3874, 0x3873, 0x3873, 0x3872, 0x3871, 0x3871, 0x3870, 0x386F, 0x386F, 0x386E, 0x386E, 0x386D, 0x386C, 0x386C, 0x386B, 0x386B,
        0x386A, 0x3869, 0x3869, 0x3868, 0x3868, 0x3867, 0x3866, 0x3866, 0x3865, 0x3864, 0x3864, 0x3863, 0x3863, 0x3862, 0x3861, 0x3861,
        0x3860, 0x3860, 0x385F, 0x385E, 0x385E, 0x385D, 0x385D, 0x385C, 0x385C, 0x385B, 0x385A, 0x385A, 0x3859, 0x3859, 0x3858, 0x3857,
        0x3857, 0x3856, 0x3856, 0x3855, 0x3854, 0x3854, 0x3853, 0x3853, 0x3852, 0x3852, 0x3851, 0x3850, 0x3850, 0x384F, 0x384F, 0x384E,
        0x384D, 0x384D, 0x384C, 0x384C, 0x384B, 0x384B, 0x384A, 0x3849, 0x3849, 0x3848, 0x3848, 0x3847, 0x3847, 0x3846, 0x3845, 0x3845,
        0x3844, 0x3844, 0x3843, 0x3843, 0x3842, 0x3841, 0x3841, 0x3840, 0x3840, 0x383F, 0x383F, 0x383E, 0x383D, 0x383D, 0x383C, 0x383C,
        0x383B, 0x383B, 0x383A, 0x383A, 0x3839, 0x3838, 0x3838, 0x3837, 0x3837, 0x3836, 0x3836, 0x3835, 0x3835, 0x3834, 0x3833, 0x3833,
        0x3832, 0x3832, 0x3831, 0x3831, 0x3830, 0x3830, 0x382F, 0x382F, 0x382E, 0x382D, 0x382D, 0x382C, 0x382C, 0x382B, 0x382B, 0x382A,
        0x382A, 0x3829, 0x3829, 0x3828, 0x3828, 0x3827, 0x3826, 0x3826, 0x3825, 0x3825, 0x3824, 0x3824, 0x3823, 0x3823, 0x3822, 0x3822,
        0x3821, 0x3821, 0x3820, 0x381F, 0x381F, 0x381E, 0x381E, 0x381D, 0x381D, 0x381C, 0x381C, 0x381B, 0x381B, 0x381A, 0x381A, 0x3819,
        0x3819, 0x3818, 0x3818, 0x3817, 0x3817, 0x3816, 0x3815, 0x3815, 0x3814, 0x3814, 0x3813, 0x3813, 0x3812, 0x3812, 0x3811, 0x3811,
        0x3810, 0x3810, 0x380F, 0x380F, 0x380E, 0x380E, 0x380D, 0x380D, 0x380C, 0x380C, 0x380B, 0x380B, 0x380A, 0x380A, 0x3809, 0x3809,
        0x3808, 0x3808, 0x3807, 0x3807, 0x3806, 0x3806, 0x3805, 0x3805, 0x3804, 0x3804, 0x3803, 0x3803, 0x3802, 0x3802, 0x3801, 0x3800,
    ];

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

    /// <summary>y = a · b for f16 tensors (f16 vmul: the exact f32 product rounded to f16; where both are NaN the
    /// f16c kernel, vmulps, returns a quieted).</summary>
    public static void Multiply(ReadOnlySpan<Half> a, ReadOnlySpan<Half> b, Span<Half> y)
    {
        // Port note: the JIT may commute a * b, which picks b's NaN; the explicit test keeps a's.
        for (int i = 0; i < y.Length; i++) y[i] = Half.IsNaN(a[i]) ? H16Quiet(a[i]) : (Half)((float)a[i] * (float)b[i]);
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
