// XNNPACK's dynamically quantized FULLY_CONNECTED, which LiteRT's CPU path (the XNNPACK delegate, used by default)
// runs for float32 inputs with int8 / int4 / int2 per-channel (or per-tensor) weights:
//   tflite/delegates/xnnpack/xnnpack_delegate.cc VisitFullyConnectedNode (convert to qdint8, then fully connected
//   with qcint8 / qcint4 / qcint2 weights), and from XNNPACK (the commit LiteRT-LM pins, 3d9b1d60):
//   src/xnnpack/quantization.h xnn_qd8_asymmetric_quantization_params / xnn_f32_qd8_asymmetric_quantization_params,
//   src/operator-run.c xnn_compute_f32_qx8_convert, src/f32-rminmax/gen/f32-rminmax-{avx512f-u64,avx-u32,sse-u16}-acc4.c
//   (the row's min / max), src/f32-qs8-vcvt/scalar-lrintf.c.in (per-row quantization), and
//   the qd8-f32-qc{8,4}w GEMM epilogue of the x86 / ARM SIMD kernels (e.g. gen/*-avx512amx.c, *-avx512vnni.c):
//   out = fma(float(acc) * input_inv_scale, filter_scale[n], bias[n]), clamped to the activation range; the sse2 /
//   sse41 kernels (x86 without AVX2) multiply and add separately instead (Qd8.Epilogue).
// On AArch64 with dot products upstream runs int8 / int4 weights through KleidiAI instead (FullyConnectedQd8.UsesKai;
// KleidiAI 0ec849c4 kai/ukernels/matmul/pack/kai_lhs_quant_pack_qai8dxp_f32.c, matmul_clamp_f32_qai8dxp_qsi8cxp/
// kai_matmul_clamp_f32_qai8dxp{1x4,4x4}_qsi8cxp4x4_*_neon_dotprod.c, matmul_clamp_f32_qai8dxp_qsi4cxp/
// kai_matmul_clamp_f32_qai8dxp1x4_qsi4cxp4x4_1x4_neon_dotprod.c, kai_matmul_clamp_f32_qai8dxp4x8_qsi4cxp4x4_16x4x32_
// neon_dotprod_asm.S): the same exact sums and parameters, a different per-element rounding and an unfused epilogue.
// Port note: the builtin hybrid kernels (HybridOps.cs, FullyConnected4Bit) quantize activations differently; they are
// kept for InterpreterOptions.ExactRequantization = true, like the int8 requantization default.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using System.Runtime.InteropServices;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

/// <summary>Which f16 -> qs8 micro-kernel XNNPACK's fp16 -> qdint8 convert runs (<see cref="Qd8.QuantizeImageHalf"/>);
/// None: the input is float32 (xnn_compute_f32_qx8_convert). Avx512Fp16: the avx512skx convert with the
/// avx512fp16 rminmax (init_f16_rminmax_config picks it on AVX512-FP16 CPUs).</summary>
internal enum Qd8HalfConvert : byte { None, Avx512Skx, Scalar, NeonFp16, Avx512Fp16 }

/// <summary>Per-row qd8 activation quantization parameters (xnn_qd8_quantization_params).</summary>
internal static unsafe class Qd8
{
    /// <summary>
    /// Port of <c>xnn_f32_qd8_asymmetric_quantization_params</c>: the scale that maps [min(0, min), max(0, max)]
    /// onto [-128, 127], the nudged zero point, and the inverse scale the GEMM epilogue uses.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void QuantizationParams(float min, float max, out float scale, out int zeroPoint, out float invScale)
    {
        const float qmin = sbyte.MinValue, qmax = sbyte.MaxValue;
        // math_min_f32 / math_max_f32 (NaN: see MinF / MaxF).
        float rmin = MinF(0.0f, min);
        float rmax = MaxF(0.0f, max);
        scale = rmin == rmax ? 1.0f : (qmax - qmin) / (rmax - rmin);
        float descaledMin = rmin * scale;
        float descaledMax = rmax * scale;
        float zeroPointFromMinError = qmin + descaledMin;
        float zeroPointFromMaxError = qmax + descaledMax;
        float zp = zeroPointFromMinError + zeroPointFromMaxError > 0 ? qmin - descaledMin : qmax - descaledMax;
        zp = MaxF(zp, qmin);
        zp = MinF(zp, qmax);
        zeroPoint = (sbyte)(int)MathF.Round(zp, MidpointRounding.ToEven); // (int8_t) lrintf(zero_point)
        invScale = 1.0f / scale;
    }

    /// <summary>
    /// The clamp of XNNPACK's C qd8 GEMMs' output stage on x86: _mm*_max_ps(acc, min) then _mm*_min_ps(acc, max), so a
    /// NaN output (e.g. from a row whose maximum was NaN) becomes the lower bound (ARM: fmax / fmin keep it).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ClampEpilogue(float v, float min, float max) =>
        X86Base.IsSupported ? MinPs(MaxPs(v, min), max) : MathF.Min(MathF.Max(v, min), max);

    // XNNPACK's math_min_f32 / math_max_f32 (src/xnnpack/math.h): b < a ? b : a (b < a ? a : b) on x86; ARMv8 builds use
    // __builtin_fminf / fmaxf (a NaN operand gives the other one).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float MinF(float a, float b) => X86Base.IsSupported ? (b < a ? b : a) : float.MinNumber(a, b);
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float MaxF(float a, float b) => X86Base.IsSupported ? (b < a ? a : b) : float.MaxNumber(a, b);

    // minps / maxps on one lane: the second operand unless the first compares below (above) it, so b where either is NaN.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float MinPs(float a, float b) => a < b ? a : b;
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float MaxPs(float a, float b) => a > b ? a : b;

    /// <summary>
    /// Port of <c>xnn_compute_f32_qx8_convert</c> for one row: min / max (rminmax), the parameters, and
    /// <c>q = lrintf(clamp(x * scale, -128 - zp, 127 - zp)) + zp</c>, written as q + 128 (unsigned) and zero-padded
    /// to <paramref name="kp"/> for the u8 x s8 GEMM.
    /// </summary>
    public static void QuantizeRow(float* x, int n, byte* dst, int kp, out int zeroPoint, out float invScale)
    {
        MinMax(x, n, out float mn, out float mx);
        QuantizationParams(mn, mx, out float scale, out zeroPoint, out invScale);
        QuantizeWith(x, n, dst, scale, zeroPoint);
        for (int i = n; i < kp; i++) dst[i] = 0;
    }

    /// <summary>
    /// <see cref="QuantizeRow"/> for the per-row quantization of qd8 GEMM inputs, with a faster min / max: one pass in
    /// any order plus a NaN check, the exact-order <see cref="MinMax"/> only for rows that hold a NaN. Same bytes and
    /// parameters: without NaNs, every order gives the same maximum and minimum, except that the result may be a
    /// different member of a class that compares equal (±0, and under DAZ the subnormals), and
    /// <see cref="QuantizationParams"/> maps every member of such a class to the same scale and zero point (rmin =
    /// min(0, ·) is +0 for all of them; rmax − rmin, rmax · scale and the zero-point errors read rmax as zero).
    /// Port note: XNNPACK's rminmax reduction order only shows in which NaN survives.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeRowFast(float* x, int n, byte* dst, int kp, out int zeroPoint, out float invScale)
    {
        if (!Simd512.IsSupported || n < 16)
        {
            QuantizeRow(x, n, dst, kp, out zeroPoint, out invScale);
            return;
        }
        var v = Vector512.Load(x);
        var a = v;
        var b = v;
        var nan = Avx512F.CompareUnordered(v, v);
        int i = 16;
        for (; i + 16 <= n; i += 16)
        {
            v = Vector512.Load(x + i);
            a = Avx512F.Min(a, v);
            b = Avx512F.Max(b, v);
            nan |= Avx512F.CompareUnordered(v, v);
        }
        if (i < n)
        {
            // The last 16 elements again (min / max do not mind repeats).
            v = Vector512.Load(x + n - 16);
            a = Avx512F.Min(a, v);
            b = Avx512F.Max(b, v);
            nan |= Avx512F.CompareUnordered(v, v);
        }
        if (nan != Vector512<float>.Zero)
        {
            QuantizeRow(x, n, dst, kp, out zeroPoint, out invScale);
            return;
        }
        var a8 = Avx.Min(a.GetLower(), a.GetUpper());
        var b8 = Avx.Max(b.GetLower(), b.GetUpper());
        var a4 = Sse.Min(a8.GetLower(), a8.GetUpper());
        var b4 = Sse.Max(b8.GetLower(), b8.GetUpper());
        a4 = Sse.Min(a4, Sse.MoveHighToLow(a4, a4));
        b4 = Sse.Max(b4, Sse.MoveHighToLow(b4, b4));
        float mn = Sse.MinScalar(a4, Sse3.MoveHighAndDuplicate(a4)).ToScalar();
        float mx = Sse.MaxScalar(b4, Sse3.MoveHighAndDuplicate(b4)).ToScalar();
        QuantizationParams(mn, mx, out float scale, out zeroPoint, out invScale);
        // QuantizeWith's per-element operations; the last 16 elements are rewritten with the same bytes.
        var vs = Vector512.Create(scale);
        var vlo = Vector512.Create((float)(-128 - zeroPoint));
        var vhi = Vector512.Create((float)(127 - zeroPoint));
        var vz = Vector512.Create(zeroPoint + 128);
        for (i = 0; i + 16 <= n; i += 16)
            Avx512F.ConvertToVector128Byte(Avx512F.ConvertToVector512Int32(Avx512F.Max(Avx512F.Min(Vector512.Load(x + i) * vs, vhi), vlo)) + vz)
                .Store(dst + i);
        if (i < n)
            Avx512F.ConvertToVector128Byte(Avx512F.ConvertToVector512Int32(Avx512F.Max(Avx512F.Min(Vector512.Load(x + n - 16) * vs, vhi), vlo)) + vz)
                .Store(dst + n - 16);
        if (kp > n) new Span<byte>(dst + n, kp - n).Clear();
    }

    /// <summary>
    /// Whether XNNPACK's qd8-f32-qc*w epilogue is fused here: its avx512 / avxvnni / avx2 and NEON micro-kernels
    /// compute <c>fma(acc · inv_scale, filter_scale, bias)</c>, but the sse2 / sse41 kernels that x86 CPUs without AVX2
    /// get (src/configs/gemm-config.c) multiply and add separately (<c>_mm_mul_ps</c>, <c>_mm_add_ps</c>).
    /// </summary>
    public static readonly bool FusedEpilogue = !X86Base.IsSupported || Avx2.IsSupported;

    /// <summary>The qd8 epilogue's scale-and-bias step for one output (<see cref="FusedEpilogue"/>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Epilogue(float scaledAcc, float filterScale, float bias) =>
        FusedEpilogue ? MathF.FusedMultiplyAdd(scaledAcc, filterScale, bias) : scaledAcc * filterScale + bias;

    /// <summary>
    /// The epilogue of one output from its converted accumulator: <see cref="Epilogue(float, float, float)"/> of
    /// acc · inv_scale, or with <paramref name="armMr4"/> (<see cref="ArmMr4"/>) acc · (filter_scale · inv_scale) + bias.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Epilogue(float acc, float invScale, float filterScale, float bias, bool armMr4) =>
        armMr4 ? acc * (filterScale * invScale) + bias : Epilogue(acc * invScale, filterScale, bias);

    /// <summary>
    /// AArch64 with dot products (src/configs/gemm-config.c, Linux): the qd8-f32-qc8w GEMM / IGEMM micro-kernels for
    /// mr = 4 are 4x16c4__asm_aarch64_neondot_ld128, whose epilogue multiplies the converted accumulator by
    /// filter_scale · inv_scale and adds the bias separately; mr = 1 (an operator whose <paramref name="mrRows"/> is 1:
    /// the batch of a fully connected layer or a sub-convolution, the output pixels of an igemm) runs the C 1x16c4
    /// neondot kernels, fma(acc · inv_scale, filter_scale, bias) like x86.
    /// </summary>
    public static bool ArmMr4(long mrRows) => AdvSimd.Arm64.IsSupported && mrRows != 1;

    /// <summary>
    /// xnn_f32_rminmax: min / max of n values (±infinity for n = 0), XNNPACK's x86 kernel of this machine with its
    /// operand order (src/f32-rminmax/gen/f32-rminmax-{avx512f-u64,avx-u32,sse-u16}-acc4.c): four accumulators over
    /// blocks of four vectors, combined (0, 1), (2, 3), then (0, 2), single vectors, the tail broadcast (avx512f / avx)
    /// or in lane 0 (sse), and the horizontal reduction (avx512f: GCC's _mm512_reduce_min_ps; avx / sse:
    /// xnn_reduce_min_f32). vminps / vmaxps return the second operand where either is NaN, so these orders decide
    /// which NaN survives (a NaN in the running accumulator is dropped by the next element, one in the element kept).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MinMax(float* x, int n, out float mn, out float mx)
    {
        if (n <= 0) { mn = float.PositiveInfinity; mx = float.NegativeInfinity; return; }
        if (Simd512.IsSupported) { MinMax512(x, n, out mn, out mx); return; }
        if (Avx.IsSupported) { MinMaxAvx(x, n, out mn, out mx); return; }
        if (Sse.IsSupported) { MinMaxSse(x, n, out mn, out mx); return; }
        var span = new ReadOnlySpan<float>(x, n);
        mn = System.Numerics.Tensors.TensorPrimitives.Min(span);
        mx = System.Numerics.Tensors.TensorPrimitives.Max(span);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MinMax512(float* x, int n, out float mn, out float mx)
    {
        var a0 = Vector512.Create(float.PositiveInfinity);
        var b0 = Vector512.Create(float.NegativeInfinity);
        var a1 = a0; var a2 = a0; var a3 = a0;
        var b1 = b0; var b2 = b0; var b3 = b0;
        int i = 0;
        for (; i + 64 <= n; i += 64)
        {
            var v0 = Vector512.Load(x + i);
            var v1 = Vector512.Load(x + i + 16);
            var v2 = Vector512.Load(x + i + 32);
            var v3 = Vector512.Load(x + i + 48);
            a0 = Avx512F.Min(a0, v0); b0 = Avx512F.Max(b0, v0);
            a1 = Avx512F.Min(a1, v1); b1 = Avx512F.Max(b1, v1);
            a2 = Avx512F.Min(a2, v2); b2 = Avx512F.Max(b2, v2);
            a3 = Avx512F.Min(a3, v3); b3 = Avx512F.Max(b3, v3);
        }
        a0 = Avx512F.Min(a0, a1); b0 = Avx512F.Max(b0, b1);
        a2 = Avx512F.Min(a2, a3); b2 = Avx512F.Max(b2, b3);
        a0 = Avx512F.Min(a0, a2); b0 = Avx512F.Max(b0, b2);
        for (; i + 16 <= n; i += 16)
        {
            var v = Vector512.Load(x + i);
            a0 = Avx512F.Min(a0, v); b0 = Avx512F.Max(b0, v);
        }
        if (i < n)
        {
            TailFold(x + i, n - i, out float tn, out float tx, out bool nanN, out bool nanX);
            a0 = nanN ? Vector512.Create(tn) : Avx512F.Min(a0, Vector512.Create(tn));
            b0 = nanX ? Vector512.Create(tx) : Avx512F.Max(b0, Vector512.Create(tx));
        }
        // _mm512_reduce_min_ps (GCC): t3 = min(hi256, lo256), t6 = min(hi128(t3), lo128(t3)), t8 = min(t6, t6[2, 3, 0, 1]),
        // t10 = min(t8, t8[1, 0, 1, 0]); lane 0.
        var t3 = Avx.Min(a0.GetUpper(), a0.GetLower());
        var t6 = Sse.Min(t3.GetUpper(), t3.GetLower());
        var t8 = Sse.Min(t6, Sse.Shuffle(t6, t6, 0x4E));
        mn = Sse.Min(t8, Sse.Shuffle(t8, t8, 0x11)).ToScalar();
        var u3 = Avx.Max(b0.GetUpper(), b0.GetLower());
        var u6 = Sse.Max(u3.GetUpper(), u3.GetLower());
        var u8 = Sse.Max(u6, Sse.Shuffle(u6, u6, 0x4E));
        mx = Sse.Max(u8, Sse.Shuffle(u8, u8, 0x11)).ToScalar();
    }

    /// <summary>
    /// The broadcast tail of the avx512f / avx rminmax kernels (acc = min(acc, set1(x_j)) for each remaining x_j) as one
    /// vector step: minps returns its second operand unless the first compares below it, so folding the tail alone
    /// (tn = min(min(x_0, x_1), ...)) and then min(acc, tn) is the same, except that a NaN in the tail resets the
    /// running value (min(acc, NaN) = NaN, min(NaN, x) = x): then the result is the tail's fold alone.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void TailFold(float* t, int m, out float tn, out float tx, out bool nanN, out bool nanX)
    {
        tn = tx = t[0];
        bool nan = float.IsNaN(t[0]);
        for (int j = 1; j < m; j++)
        {
            float v = t[j];
            tn = MinPs(tn, v);
            tx = MaxPs(tx, v);
            nan |= float.IsNaN(v);
        }
        nanN = nanX = nan;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MinMaxAvx(float* x, int n, out float mn, out float mx)
    {
        var a0 = Vector256.Create(float.PositiveInfinity);
        var b0 = Vector256.Create(float.NegativeInfinity);
        var a1 = a0; var a2 = a0; var a3 = a0;
        var b1 = b0; var b2 = b0; var b3 = b0;
        int i = 0;
        for (; i + 32 <= n; i += 32)
        {
            var v0 = Vector256.Load(x + i);
            var v1 = Vector256.Load(x + i + 8);
            var v2 = Vector256.Load(x + i + 16);
            var v3 = Vector256.Load(x + i + 24);
            a0 = Avx.Min(a0, v0); b0 = Avx.Max(b0, v0);
            a1 = Avx.Min(a1, v1); b1 = Avx.Max(b1, v1);
            a2 = Avx.Min(a2, v2); b2 = Avx.Max(b2, v2);
            a3 = Avx.Min(a3, v3); b3 = Avx.Max(b3, v3);
        }
        a0 = Avx.Min(a0, a1); b0 = Avx.Max(b0, b1);
        a2 = Avx.Min(a2, a3); b2 = Avx.Max(b2, b3);
        a0 = Avx.Min(a0, a2); b0 = Avx.Max(b0, b2);
        for (; i + 8 <= n; i += 8)
        {
            var v = Vector256.Load(x + i);
            a0 = Avx.Min(a0, v); b0 = Avx.Max(b0, v);
        }
        if (i < n)
        {
            TailFold(x + i, n - i, out float tn, out float tx, out bool nanN, out bool nanX);
            a0 = nanN ? Vector256.Create(tn) : Avx.Min(a0, Vector256.Create(tn));
            b0 = nanX ? Vector256.Create(tx) : Avx.Max(b0, Vector256.Create(tx));
        }
        // xnn_reduce_min_f32 (avx): m = min(lo128, hi128); m = min(m, movehl(m, m)); min_ss(m, movehdup(m)).
        var m = Sse.Min(a0.GetLower(), a0.GetUpper());
        m = Sse.Min(m, Sse.MoveHighToLow(m, m));
        mn = Sse.MinScalar(m, Sse3.MoveHighAndDuplicate(m)).ToScalar();
        var h = Sse.Max(b0.GetLower(), b0.GetUpper());
        h = Sse.Max(h, Sse.MoveHighToLow(h, h));
        mx = Sse.MaxScalar(h, Sse3.MoveHighAndDuplicate(h)).ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MinMaxSse(float* x, int n, out float mn, out float mx)
    {
        var a0 = Vector128.Create(float.PositiveInfinity);
        var b0 = Vector128.Create(float.NegativeInfinity);
        var a1 = a0; var a2 = a0; var a3 = a0;
        var b1 = b0; var b2 = b0; var b3 = b0;
        int i = 0;
        for (; i + 16 <= n; i += 16)
        {
            var v0 = Sse.LoadVector128(x + i);
            var v1 = Sse.LoadVector128(x + i + 4);
            var v2 = Sse.LoadVector128(x + i + 8);
            var v3 = Sse.LoadVector128(x + i + 12);
            a0 = Sse.Min(a0, v0); b0 = Sse.Max(b0, v0);
            a1 = Sse.Min(a1, v1); b1 = Sse.Max(b1, v1);
            a2 = Sse.Min(a2, v2); b2 = Sse.Max(b2, v2);
            a3 = Sse.Min(a3, v3); b3 = Sse.Max(b3, v3);
        }
        a0 = Sse.Min(a0, a1); b0 = Sse.Max(b0, b1);
        a2 = Sse.Min(a2, a3); b2 = Sse.Max(b2, b3);
        a0 = Sse.Min(a0, a2); b0 = Sse.Max(b0, b2);
        for (; i + 4 <= n; i += 4)
        {
            var v = Sse.LoadVector128(x + i);
            a0 = Sse.Min(a0, v); b0 = Sse.Max(b0, v);
        }
        // The tail goes into lane 0 only (min_ss / max_ss).
        float l0 = a0.GetElement(0), h0 = b0.GetElement(0);
        for (; i < n; i++) { l0 = MinPs(l0, x[i]); h0 = MaxPs(h0, x[i]); }
        // xnn_reduce_min_f32 (sse2): m = min(a, movehl(a, a)); min_ss(m, m[1]).
        mn = MinPs(MinPs(l0, a0.GetElement(2)), MinPs(a0.GetElement(1), a0.GetElement(3)));
        mx = MaxPs(MaxPs(h0, b0.GetElement(2)), MaxPs(b0.GetElement(1), b0.GetElement(3)));
    }

    /// <summary><c>q = lrintf(clamp(x * scale, -128 - zp, 127 - zp)) + zp</c>, written as q + 128.</summary>
    /// <remarks>vcvtps2dq rounds half to even like lrintf (the default MXCSR mode); the clamped values fit a byte.</remarks>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeWith(float* x, int n, byte* dst, float scale, int zeroPoint)
    {
        float lo = -128 - zeroPoint, hi = 127 - zeroPoint;
        int i = 0;
        if (Simd512.IsSupported && n >= 16)
        {
            var vs = Vector512.Create(scale);
            var vlo = Vector512.Create(lo);
            var vhi = Vector512.Create(hi);
            var vz = Vector512.Create(zeroPoint + 128);
            for (; i + 16 <= n; i += 16)
            {
                var v = Avx512F.Max(Avx512F.Min(Vector512.Load(x + i) * vs, vhi), vlo);
                Avx512F.ConvertToVector128Byte(Avx512F.ConvertToVector512Int32(v) + vz).Store(dst + i);
            }
        }
        else if (Avx2.IsSupported && n >= 32)
        {
            var vs = Vector256.Create(scale);
            var vlo = Vector256.Create(lo);
            var vhi = Vector256.Create(hi);
            var vz = Vector256.Create(zeroPoint + 128);
            var order = Vector256.Create(0, 4, 1, 5, 2, 6, 3, 7);
            for (; i + 32 <= n; i += 32)
            {
                var q0 = Avx.ConvertToVector256Int32(Avx.Max(Avx.Min(Vector256.Load(x + i) * vs, vhi), vlo)) + vz;
                var q1 = Avx.ConvertToVector256Int32(Avx.Max(Avx.Min(Vector256.Load(x + i + 8) * vs, vhi), vlo)) + vz;
                var q2 = Avx.ConvertToVector256Int32(Avx.Max(Avx.Min(Vector256.Load(x + i + 16) * vs, vhi), vlo)) + vz;
                var q3 = Avx.ConvertToVector256Int32(Avx.Max(Avx.Min(Vector256.Load(x + i + 24) * vs, vhi), vlo)) + vz;
                var b = Avx2.PackUnsignedSaturate(Avx2.PackSignedSaturate(q0, q1), Avx2.PackSignedSaturate(q2, q3));
                Avx2.PermuteVar8x32(b.AsInt32(), order).AsByte().Store(dst + i);
            }
        }
        if (Avx2.IsSupported && n - i >= 8)
        {
            // Tails of 8 (and the Avx2 path's last 8..31): vcvtps2dq, then packs to the low 8 bytes.
            var vs = Vector256.Create(scale);
            var vlo = Vector256.Create(lo);
            var vhi = Vector256.Create(hi);
            var vz = Vector256.Create(zeroPoint + 128);
            for (; i + 8 <= n; i += 8)
            {
                var q = Avx.ConvertToVector256Int32(Avx.Max(Avx.Min(Vector256.Load(x + i) * vs, vhi), vlo)) + vz;
                var w = Sse2.PackSignedSaturate(q.GetLower(), q.GetUpper());
                *(ulong*)(dst + i) = Sse2.PackUnsignedSaturate(w, w).AsUInt64().ToScalar();
            }
        }
        else if (!Avx2.IsSupported && Vector256.IsHardwareAccelerated && n >= 32)
        {
            var vs = Vector256.Create(scale);
            var vlo = Vector256.Create(lo);
            var vhi = Vector256.Create(hi);
            var vz = Vector256.Create(zeroPoint + 128);
            for (; i + 32 <= n; i += 32)
            {
                // q + 128 is in [0, 255], so the truncating narrowings are exact.
                var w0 = Vector256.Narrow(Q(x + i, vs, vlo, vhi, vz), Q(x + i + 8, vs, vlo, vhi, vz));
                var w1 = Vector256.Narrow(Q(x + i + 16, vs, vlo, vhi, vz), Q(x + i + 24, vs, vlo, vhi, vz));
                Vector256.Narrow(w0.AsUInt16(), w1.AsUInt16()).Store(dst + i);
            }
        }
        for (; i < n; i++)
        {
            float v = MaxPs(MinPs(x[i] * scale, hi), lo);
            dst[i] = (byte)((int)MathF.Round(v, MidpointRounding.ToEven) + zeroPoint + 128);
        }
    }

    /// <summary>
    /// <see cref="QuantizeRow"/> of a whole conv input image (XNNPACK's per-batch convert, num_nonbatch_dims = 3),
    /// split across threads: per-chunk min / max (exact in any order), then every chunk quantized with the
    /// parameters of the whole range, so the bytes are those of the single-threaded call.
    /// </summary>
    public static void QuantizeImage(float* x, int n, byte* dst, CpuBackendContext ctx, out int zeroPoint, out float invScale)
    {
        int threads = ctx.EffectiveNumThreads;
        if (threads <= 1 || n < 1 << 16)
        {
            QuantizeRow(x, n, dst, n, out zeroPoint, out invScale);
            return;
        }
        float* mins = stackalloc float[threads];
        float* maxs = stackalloc float[threads];
        var mm = new MinMaxTask { X = x, N = n, Chunks = threads, Mins = mins, Maxs = maxs };
        ctx.ExecuteRanges(threads, threads, ref mm);
        float mn = mins[0], mx = maxs[0];
        for (int t = 1; t < threads; t++) { mn = MathF.Min(mn, mins[t]); mx = MathF.Max(mx, maxs[t]); }
        QuantizationParams(mn, mx, out float scale, out zeroPoint, out invScale);
        var qt = new QuantizeChunksTask { X = x, Dst = dst, N = n, Chunks = threads, Scale = scale, Zp = zeroPoint };
        ctx.ExecuteRanges(threads, threads, ref qt);
    }

    /// <summary>
    /// XNNPACK's fp16 -> qdint8 convert of one image under FORCE_FP16 (src/operator-run.c xnn_compute_f16_qx8_convert:
    /// the f16 rminmax, xnn_f16_qd8_asymmetric_quantization_params, the f16 -> qs8 micro-kernel of the config,
    /// src/configs/unary-elementwise-config.c init_f16_to_qs8_cvt_config) on <paramref name="x"/>, float32 data holding
    /// f16 values: the parameters of <see cref="QuantizationParams"/> (min / max of f16 values are exact in float32),
    /// but the kernel multiplies by the scale rounded to f16 (at least FLT_MIN on x86) while the epilogue keeps the
    /// unrounded inverse. x86: avx512skx (<see cref="QuantizeWith"/>'s steps: minps sends a NaN product to 127) or
    /// scalar_imagic (a NaN product with the sign bit set, e.g. 0 · inf when the f16 scale overflows, gives -128);
    /// AArch64 neonfp16arith: the product rounded to f16 (vmulq_f16), vcvtnq_s16_f16 (NaN -> 0, saturating), the zero
    /// point added with int16 saturation, vqmovn; XNNPACK runs with FPCR.FZ16, so the f16 rminmax and the multiply read
    /// subnormal f16 inputs as zero.
    /// The min / max are XNNPACK's f16 rminmax of the tier (<see cref="MinMaxHalf"/>); without NaN inputs every order
    /// gives the same values, so the port reduces in float32 (chunked across threads for large images).
    /// </summary>
    public static void QuantizeImageHalf(float* x, int n, byte* dst, CpuBackendContext ctx, Qd8HalfConvert cvt, out int zeroPoint, out float invScale)
    {
        int threads = ctx.EffectiveNumThreads;
        float mn, mx;
        if (HasNaN(x, n))
        {
            threads = 1;
            MinMaxHalf(x, n, cvt, out mn, out mx);
        }
        else if (threads <= 1 || n < 1 << 16)
        {
            threads = 1;
            MinMax(x, n, out mn, out mx);
        }
        else
        {
            float* mins = stackalloc float[threads];
            float* maxs = stackalloc float[threads];
            var mm = new MinMaxTask { X = x, N = n, Chunks = threads, Mins = mins, Maxs = maxs };
            ctx.ExecuteRanges(threads, threads, ref mm);
            mn = mins[0]; mx = maxs[0];
            for (int t = 1; t < threads; t++) { mn = MathF.Min(mn, mins[t]); mx = MathF.Max(mx, maxs[t]); }
        }
        if (cvt == Qd8HalfConvert.NeonFp16)
        {
            // FPCR.FZ16 (XnnFpu): vminq_f16 / vmaxq_f16 read f16 subnormal operands as zero.
            mn = FlushHalfSubnormal(mn);
            mx = FlushHalfSubnormal(mx);
        }
        QuantizationParams(mn, mx, out float scale, out zeroPoint, out invScale);
        float s16 = (float)(Half)scale;
        if (cvt == Qd8HalfConvert.NeonFp16)
        {
            QuantizeNeonFp16(x, n, dst, s16, zeroPoint);
            return;
        }
        float s = MathF.Max(1.17549435E-38f, s16);
        if (threads == 1) QuantizeWith(x, n, dst, s, zeroPoint);
        else
        {
            var qt = new QuantizeChunksTask { X = x, Dst = dst, N = n, Chunks = threads, Scale = s, Zp = zeroPoint };
            ctx.ExecuteRanges(threads, threads, ref qt);
        }
        if (cvt == Qd8HalfConvert.Scalar && (float.IsInfinity(s) || HasNaN(x, n)))
            for (int i = 0; i < n; i++)
            {
                float v = x[i] * s;
                if (float.IsNaN(v) && BitConverter.SingleToInt32Bits(v) < 0) dst[i] = 0; // -128 + 128
            }
    }

    /// <summary>
    /// XNNPACK's f16 rminmax micro-kernel of the convert's tier on f16 values held as float32 (init_f16_rminmax_config):
    /// avx512fp16_u128_acc4 (32 f16 lanes, four accumulators over blocks of 128, then blocks of 32, a masked tail and
    /// the vminph / vmaxph horizontal tree), avx512skx_u64_acc4 (cvtph2ps into 16 float lanes, four accumulators over
    /// blocks of 64, then 16, a masked tail, vminps / vmaxps tree), scalar_u2_acc2 on the AVX2 tier (min / max of the
    /// sign-complemented f16 bits as int16: a NaN with the sign bit set is the minimum, one without it the maximum),
    /// neonfp16arith_u32_acc4 on Arm64 (FMIN / FMAX propagate NaN). x86's vminps / vmaxps / vminph / vmaxph return their
    /// second operand where either is NaN, so the order decides which NaN survives, and whether one does.
    /// </summary>
    internal static void MinMaxHalf(float* x, int n, Qd8HalfConvert cvt, out float mn, out float mx)
    {
        switch (cvt)
        {
            case Qd8HalfConvert.Avx512Fp16: MinMaxLanes(x, n, 32, out mn, out mx); return;
            case Qd8HalfConvert.Avx512Skx: MinMaxLanes(x, n, 16, out mn, out mx); return;
            case Qd8HalfConvert.Scalar:
            {
                int kmin = SignComplement(0x7C00), kmax = SignComplement(0xFC00); // +inf, -inf
                for (int i = 0; i < n; i++)
                {
                    int k = SignComplement(BitConverter.HalfToUInt16Bits((Half)x[i]));
                    kmin = Math.Min(kmin, k);
                    kmax = Math.Max(kmax, k);
                }
                mn = (float)BitConverter.UInt16BitsToHalf((ushort)SignComplement((ushort)kmin));
                mx = (float)BitConverter.UInt16BitsToHalf((ushort)SignComplement((ushort)kmax));
                return;
            }
            default:
            {
                mn = float.PositiveInfinity;
                mx = float.NegativeInfinity;
                for (int i = 0; i < n; i++)
                {
                    float v = x[i];
                    mn = float.IsNaN(v) || float.IsNaN(mn) ? float.NaN : MathF.Min(mn, v);
                    mx = float.IsNaN(v) || float.IsNaN(mx) ? float.NaN : MathF.Max(mx, v);
                }
                return;
            }
        }
    }

    /// <summary>math_signcomplement_f16: the f16 bits as an int16 that orders like the value (NaNs beyond the infinities).</summary>
    private static short SignComplement(ushort a) => (short)((a & 0x7FFF) ^ -(((short)a < 0) ? 1 : 0));

    /// <summary>The avx512 rminmax kernels' lane structure for <paramref name="lanes"/> lanes (16: skx, 32: fp16).</summary>
    private static void MinMaxLanes(float* x, int n, int lanes, out float mn, out float mx)
    {
        int block = 4 * lanes;
        var a = new float[4, lanes];
        var b = new float[4, lanes];
        for (int k = 0; k < 4; k++)
            for (int l = 0; l < lanes; l++) { a[k, l] = float.PositiveInfinity; b[k, l] = float.NegativeInfinity; }
        int i = 0;
        for (; n - i >= block; i += block)
            for (int k = 0; k < 4; k++)
                for (int l = 0; l < lanes; l++)
                {
                    float v = x[i + k * lanes + l];
                    a[k, l] = MinPs(a[k, l], v);
                    b[k, l] = MaxPs(b[k, l], v);
                }
        var va = new float[lanes];
        var vb = new float[lanes];
        for (int l = 0; l < lanes; l++)
        {
            va[l] = MinPs(MinPs(a[0, l], a[1, l]), MinPs(a[2, l], a[3, l]));
            vb[l] = MaxPs(MaxPs(b[0, l], b[1, l]), MaxPs(b[2, l], b[3, l]));
        }
        for (; n - i >= lanes; i += lanes)
            for (int l = 0; l < lanes; l++)
            {
                va[l] = MinPs(va[l], x[i + l]);
                vb[l] = MaxPs(vb[l], x[i + l]);
            }
        for (int l = 0; i + l < n; l++) // masked tail: the inactive lanes keep the accumulator
        {
            va[l] = MinPs(va[l], x[i + l]);
            vb[l] = MaxPs(vb[l], x[i + l]);
        }
        // Horizontal tree: halves (low op high) down to 4 lanes, movehl (lanes l, l + 2 in 32-bit units), movehdup
        // (lane 0 op lane 1); in f16 lanes the 32-bit shuffles pair lanes (l, l + 4), (l, l + 2), then (0, 1).
        for (int w = lanes / 2; w >= 1; w /= 2)
            for (int l = 0; l < w; l++)
            {
                va[l] = MinPs(va[l], va[l + w]);
                vb[l] = MaxPs(vb[l], vb[l + w]);
            }
        mn = va[0];
        mx = vb[0];
    }

    private static bool HasNaN(float* x, int n)
    {
        int i = 0;
        if (Vector256.IsHardwareAccelerated)
            for (; i + 8 <= n; i += 8)
            {
                var v = Vector256.Load(x + i);
                if (!Vector256.EqualsAll(v, v)) return true;
            }
        for (; i < n; i++) if (float.IsNaN(x[i])) return true;
        return false;
    }

    /// <summary>An f16 subnormal (|v| below 2^-14) as a zero of its sign: FPCR.FZ16 on an f16 operand.</summary>
    private static float FlushHalfSubnormal(float v) => MathF.Abs(v) < 6.10351562e-5f ? MathF.CopySign(0.0f, v) : v;

    private static void QuantizeNeonFp16(float* x, int n, byte* dst, float s16, int zeroPoint)
    {
        for (int i = 0; i < n; i++)
        {
            // x and s16 are f16 values: their float32 product is exact, so one rounding to f16 is vmulq_f16's, which
            // reads a subnormal f16 operand as zero (FZ16; 0 · inf is then NaN).
            float p = (float)(Half)(FlushHalfSubnormal(x[i]) * s16);
            int q;
            if (float.IsNaN(p)) q = 0;
            else if (p >= 32767f) q = 32767;
            else if (p <= -32768f) q = -32768;
            else q = (int)MathF.Round(p, MidpointRounding.ToEven);
            q = Math.Clamp(q + zeroPoint, short.MinValue, short.MaxValue);
            dst[i] = (byte)(Math.Clamp(q, -128, 127) + 128);
        }
    }

    private struct MinMaxTask : IRangeTask
    {
        public float* X, Mins, Maxs;
        public int N, Chunks;
        public readonly void Run(long start, long end)
        {
            for (long t = start; t < end; t++)
            {
                int a = (int)((long)N * t / Chunks), b = (int)((long)N * (t + 1) / Chunks);
                MinMax(X + a, b - a, out Mins[t], out Maxs[t]);
            }
        }
    }

    private struct QuantizeChunksTask : IRangeTask
    {
        public float* X;
        public byte* Dst;
        public int N, Chunks, Zp;
        public float Scale;
        public readonly void Run(long start, long end)
        {
            for (long t = start; t < end; t++)
            {
                int a = (int)((long)N * t / Chunks), b = (int)((long)N * (t + 1) / Chunks);
                QuantizeWith(X + a, b - a, Dst + a, Scale, Zp);
            }
        }
    }

    /// <summary><c>lrintf(clamp(x * scale, lo, hi)) + zp + 128</c> for 8 floats (round half to even, like lrintf).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Q(float* x, Vector256<float> vs, Vector256<float> vlo, Vector256<float> vhi, Vector256<int> vz) =>
        Vector256.ConvertToInt32(Vector256.Round(Avx.Max(Avx.Min(Vector256.Load(x) * vs, vhi), vlo))) + vz;
}

/// <summary>
/// qd8-f32-qcNw output stage: <c>dot = Σ (q + 128)·w − (128 + zp)·Σ w = Σ (q − zp)·w</c>, then
/// <c>out = clamp(fma(float(dot) * inv_scale, filter_scale[n], bias[n]))</c>.
/// </summary>
internal unsafe struct Qd8Epilogue : IInt8Epilogue
{
    public float* Result;
    public int Ldc;
    public float* InvScales;
    public int* ZeroPoints;
    public int* RowSums;
    public float* FilterScales;
    public float* Bias;
    public float ActMin, ActMax;
    /// <summary>NaN outputs stay NaN (<see cref="FullyConnectedQd8.KeepsNaN"/>); else they become <see cref="ActMin"/>.</summary>
    public bool KeepNaN;
    /// <summary><see cref="Qd8.ArmMr4"/> of the batch.</summary>
    public bool ArmMr4;

    public readonly bool NeedsRowSums => false;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public readonly void Apply(int rows, int cols, int* acc, int m0, int n0, int* rowSums)
    {
        if (Simd512.IsSupported)
        {
            // 16 columns per register (masked for a last panel), the scalar loop's operations per element.
            var mask = Qd8Vec.Mask(cols);
            var rs = Avx512F.MaskLoad(RowSums + n0, mask, Vector512<int>.Zero);
            var fs = Avx512F.MaskLoad(FilterScales + n0, mask.AsSingle(), Vector512<float>.Zero);
            var b = Bias != null ? Avx512F.MaskLoad(Bias + n0, mask.AsSingle(), Vector512<float>.Zero) : Vector512<float>.Zero;
            var lo = Vector512.Create(ActMin);
            var hi = Vector512.Create(ActMax);
            for (int r = 0; r < rows; r++)
            {
                int row = m0 + r;
                var dot = Vector512.Load(acc + r * 16) - rs * Vector512.Create(ZeroPoints[row] + 128);
                var v = Vector512.FusedMultiplyAdd(Vector512.ConvertToSingle(dot) * Vector512.Create(InvScales[row]), fs, b);
                Qd8Vec.Store(Result + (long)row * Ldc + n0,
                    KeepNaN ? Vector512.Min(Vector512.Max(v, lo), hi) : Avx512F.Min(Avx512F.Max(v, lo), hi), mask, cols);
            }
            return;
        }
        for (int r = 0; r < rows; r++)
        {
            int row = m0 + r;
            float inv = InvScales[row];
            int off = ZeroPoints[row] + 128;
            float* res = Result + (long)row * Ldc + n0;
            int* ar = acc + r * 16;
            for (int j = 0; j < cols; j++)
            {
                int n = n0 + j;
                int dot = unchecked(ar[j] - RowSums[n] * off);
                float v = Qd8.Epilogue((float)dot, inv, FilterScales[n], Bias != null ? Bias[n] : 0.0f, ArmMr4);
                res[j] = KeepNaN ? MathF.Min(MathF.Max(v, ActMin), ActMax) : Qd8.ClampEpilogue(v, ActMin, ActMax);
            }
        }
    }
}

/// <summary>Masked 16-column helpers of the qd8 epilogues.</summary>
internal static unsafe class Qd8Vec
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<int> Mask(int cols) =>
        Vector512.LessThan(Vector512.Create(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Vector512.Create(cols));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Store(float* dst, Vector512<float> v, Vector512<int> mask, int cols)
    {
        if (cols == 16) v.Store(dst);
        else Avx512F.MaskStore(dst, mask.AsSingle(), v);
    }
}

/// <summary>The XNNPACK dynamically quantized FULLY_CONNECTED (see the file header).</summary>
internal static unsafe class FullyConnectedQd8
{
    public sealed class Data : IDisposable
    {
        public readonly HybridGemmData Gemm = new();
        public float[] FilterScales = [];
        public float[] InvScales = [];
        public int[] ZeroPoints = [];
        /// <summary>The output stage keeps NaN outputs (<see cref="KeepsNaN"/>); otherwise they become the lower bound.</summary>
        public bool KeepNaN;
        /// <summary>KleidiAI's qp8 arithmetic (<see cref="UsesKai"/>).</summary>
        public bool Kai;
        /// <summary>int4 weights on XNNPACK's own AArch64 kernels (qd8-f32-qc4w 1x16c4 / 4x16c4 neondot, 6x16 neon
        /// mlal-lane: C kernels whose epilogue is fused for every mr, unlike <see cref="Qd8.ArmMr4"/>'s assembly
        /// qc8w kernel). Reached with FORCE_FP16 (<see cref="FullyConnected"/>), where KleidiAI is not used.</summary>
        public bool Qc4w;

        public void Dispose() => Gemm.Dispose();
    }

    /// <summary>
    /// Whether upstream runs this node through KleidiAI: on AArch64 with dot products, src/subgraph.c
    /// xnn_subgraph_optimize_packed_lhs gives a fully connected node with a qdint8 input, fp32 output and qcint8 / qcint4
    /// weights the packed type qpint8 (xnn_init_qp8_f32_qc8w_gemm_config / _qc4w_: kai 1x4c4 / 16x4c4 mstep4 for qc8w,
    /// 1x4c8s2 / 16x4c8s2 mstep4 for qc4w; int2 has only SME2 kernels). The input is then packed by
    /// kai_lhs_quant_pack_qai8dxp_f32 (<see cref="FullyConnectedQb4w.QuantizeRowKai"/>: x · scale rounded half away from
    /// zero, where XNNPACK's convert uses lrintf), and every batch size runs kai_matmul_clamp_f32_qai8dxp*_qsi8cxp4x4 /
    /// _qsi4cxp4x4 (*_neon_dotprod): the exact int32 sum (plus rsum · -zp), then float · (rhs_scale · lhs_scale), then
    /// + bias, unfused (the <see cref="Qd8.ArmMr4"/> epilogue, also for one row).
    /// </summary>
    public static bool UsesKai(TfLiteType filterType) =>
        AdvSimd.Arm64.IsSupported && Dp.IsSupported && filterType is TfLiteType.Int8 or TfLiteType.Int4;

    /// <summary>
    /// Whether XNNPACK's qd8 GEMM for this filter type keeps a NaN output through its clamp: on Linux x86-64 with
    /// AVX512-VNNI the qc8w GEMM is the assembly kernel (qd8-f32-qc8w-gemm-*-minmax-asm-amd64-avx512vnni.S: vminps max,
    /// acc then vmaxps min, acc, the accumulator second); the C kernels of the other filter types and x86 tiers clamp
    /// with _mm*_max_ps(acc, min) first (<see cref="Qd8.ClampEpilogue"/>), and ARM's fmax / fmin keep NaNs.
    /// </summary>
    public static bool KeepsNaN(TfLiteType filterType) =>
        !X86Base.IsSupported || (filterType == TfLiteType.Int8 && Simd512.IsSupported && OperatingSystem.IsLinux()
            && X86Base.X64.IsSupported && (X86Base.CpuId(7, 0).Ecx >> 11 & 1) != 0);

    /// <summary>
    /// Whether the XNNPACK delegate would run this node dynamically quantized: float32 input, a constant int8 / int4 /
    /// int2 filter with affine (per-tensor or per-channel on dimension 0) quantization and zero zero points; int4
    /// needs an even input size and int2 a multiple of 4.
    /// </summary>
    public static bool Applies(TfLiteContext context, TfLiteTensor input, TfLiteTensor filter) =>
        !context.CpuBackendContext.ExactRequantization && Applies(input, filter);

    /// <summary><see cref="Applies(TfLiteContext, TfLiteTensor, TfLiteTensor)"/> in the default mode.</summary>
    public static bool Applies(TfLiteTensor input, TfLiteTensor filter)
    {
        if (input.Type != TfLiteType.Float32 || filter.Type is not (TfLiteType.Int8 or TfLiteType.Int4 or TfLiteType.Int2)) return false;
        if (!IsConstantTensor(filter) || filter.Dims.Length != 2 || filter.Sparsity != null) return false;
        if (filter.Quantization.Type != TfLiteQuantizationType.AffineQuantization && filter.Params.Scale == 0) return false;
        if (filter.Quantization.Type == TfLiteQuantizationType.BlockwiseQuantization) return false;
        int cols = filter.Dims[1];
        if (filter.Type == TfLiteType.Int4 && cols % 2 == 1) return false;
        if (filter.Type == TfLiteType.Int2 && cols % 4 != 0) return false;
        var a = filter.Quantization.Affine;
        if (a != null)
        {
            if (a.QuantizedDimension != 0 && a.Scale.Length > 1) return false;
            foreach (int z in a.ZeroPoint) if (z != 0) return false;
        }
        else if (filter.Params.ZeroPoint != 0) return false;
        return true;
    }

    /// <summary>Packs the (unpacked, int8) filter and its per-output-channel scales.</summary>
    public static void Prepare(TfLiteTensor int8Filter, Data d) => Prepare(int8Filter, int8Filter.Dims[0], int8Filter.Dims[1], d);

    /// <summary><see cref="Prepare(TfLiteTensor, Data)"/> for a filter read as [units, cols] (e.g. a 1x1 CONV_2D filter).</summary>
    public static void Prepare(TfLiteTensor int8Filter, int units, int cols, Data d)
    {
        var a = int8Filter.Quantization.Affine;
        d.FilterScales = new float[units];
        if (a != null && a.Scale.Length == units) a.Scale.AsSpan().CopyTo(d.FilterScales);
        else Array.Fill(d.FilterScales, a != null && a.Scale.Length > 0 ? a.Scale[0] : int8Filter.Params.Scale);
        d.Gemm.Packed.Pack((sbyte*)int8Filter.Data, units, cols, cols);
        d.Gemm.PackedSource = (nint)int8Filter.Data;
    }

    internal struct QuantizeRowsTask : IRangeTask
    {
        public float* X, Inv;
        public byte* Dst;
        public int* Zp;
        public int K, Kp;
        public bool Kai;
        public readonly void Run(long start, long end)
        {
            for (long r = start; r < end; r++)
            {
                byte* dst = Dst + r * Kp;
                if (Kai)
                {
                    // Signed q, then q + 128 for the u8 x s8 GEMM; the padding contributes nothing (zero weights).
                    FullyConnectedQb4w.QuantizeRowKai(X + r * K, K, (sbyte*)dst, out Zp[r], out Inv[r]);
                    for (int i = 0; i < K; i++) dst[i] ^= 0x80;
                    for (int i = K; i < Kp; i++) dst[i] = 0;
                }
                else Qd8.QuantizeRowFast(X + r * K, K, dst, Kp, out Zp[r], out Inv[r]);
            }
        }
    }

    public static void Eval(TfLiteContext c, TfLiteFullyConnectedParams p, TfLiteTensor input, TfLiteTensor? bias, TfLiteTensor output, Data d,
        TfLiteNode? node = null)
    {
        using var ftz = XnnFpu.Enter(); // XNNPACK's operators run with FTZ + DAZ
        var w = d.Gemm.Packed;
        int k = w.K, units = w.N;
        int rows = (int)(input.NumElements / k);
        d.Gemm.EnsureRows(rows, w.Kp);
        if (d.InvScales.Length < rows)
        {
            d.InvScales = new float[rows];
            d.ZeroPoints = new int[rows];
        }
        float* x = (float*)input.Data;
        fixed (float* inv0 = d.InvScales)
        fixed (int* zp0 = d.ZeroPoints)
        {
            // Rows are quantized independently (xnn_compute_f32_qx8_convert runs per batch in parallel too).
            var q = new QuantizeRowsTask { X = x, K = k, Kp = w.Kp, Dst = d.Gemm.QuantizedInput, Zp = zp0, Inv = inv0, Kai = d.Kai };
            var cpu = c.CpuBackendContext;
            int threads = cpu.EffectiveNumThreads;
            if (threads > 1 && rows >= 2 && (long)rows * k >= 1 << 15) cpu.ExecuteRanges(Math.Min(threads, rows), rows, ref q);
            else q.Run(0, rows);
        }
        XnnActivationRange(node, p.Activation, out float actMin, out float actMax);
        fixed (float* inv = d.InvScales)
        fixed (int* zp = d.ZeroPoints)
        fixed (int* rs = w.RowSums)
        fixed (float* fs = d.FilterScales)
        {
            var epi = new Qd8Epilogue
            {
                Result = (float*)output.Data, Ldc = units, InvScales = inv, ZeroPoints = zp, RowSums = rs, FilterScales = fs,
                Bias = bias != null ? (float*)bias.Data : null, ActMin = actMin, ActMax = actMax, KeepNaN = d.KeepNaN,
                ArmMr4 = d.Kai || (Qd8.ArmMr4(rows) && !d.Qc4w),
            };
            GemmInt8.Run(rows, units, d.Gemm.QuantizedInput, w.Kp, w, in epi, c.CpuBackendContext);
        }
    }
}
