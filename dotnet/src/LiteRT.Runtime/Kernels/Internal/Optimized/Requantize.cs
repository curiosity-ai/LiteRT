// AVX-512 vectorized MultiplyByQuantizedMultiplier, bit-exact with the scalar double-rounding
// version in QuantizationUtil (SaturatingRoundingDoublingHighMul + RoundingDivideByPOT).
// Multipliers must be non-negative (true for all TFLite quantized kernels).
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

public static class Requantize
{
    public static bool IsSupported => Avx512F.IsSupported && Avx512DQ.IsSupported && !QuantizationUtil.UseSingleRounding;

    /// <summary>Splits TFLite shifts into (left, right) shift amounts: left = max(shift, 0), right = max(-shift, 0).</summary>
    public static void SplitShifts(ReadOnlySpan<int> shifts, Span<int> left, Span<int> right)
    {
        for (int i = 0; i < shifts.Length; i++)
        {
            left[i] = shifts[i] > 0 ? shifts[i] : 0;
            right[i] = shifts[i] > 0 ? 0 : -shifts[i];
        }
    }

    private static Vector512<int> OddLanes { [MethodImpl(MethodImplOptions.AggressiveInlining)] get => Vector512.Create(0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1); }

    /// <summary>MultiplyByQuantizedMultiplier for 16 lanes with per-lane multiplier and shifts.</summary>
    /// <remarks>
    /// SaturatingRoundingDoublingHighMul(a, b) = trunc((a·b + nudge) / 2^31) with nudge = 2^30 for a·b ≥ 0 and
    /// 1 − 2^30 otherwise, which equals floor((a·b + 2^30) / 2^31) for every product (round half up), and
    /// the saturating case a = b = INT_MIN cannot occur because multipliers are non-negative. So each
    /// lane is (a·b + 2^30) >> 31, computed with two vpmuldq (even / odd lanes) instead of 64-bit multiplies.
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<int> Apply(Vector512<int> x, Vector512<int> multiplier, Vector512<int> leftShift, Vector512<int> rightShift)
    {
        x = Avx512F.ShiftLeftLogicalVariable(x, leftShift.AsUInt32());
        var half = Vector512.Create(1L << 30);
        var pe = Avx512F.Multiply(x, multiplier) + half;
        var po = Avx512F.Multiply(Avx512F.ShiftRightLogical(x.AsInt64(), 32).AsInt32(),
            Avx512F.ShiftRightLogical(multiplier.AsInt64(), 32).AsInt32()) + half;
        // Bits 31..62 of each product: low dword of (pe >> 31), high dword of (po << 1).
        var h = Vector512.ConditionalSelect(OddLanes, Avx512F.ShiftLeftLogical(po, 1).AsInt32(),
            Avx512F.ShiftRightLogical(pe, 31).AsInt32());
        return RoundingDivideByPOT(h, rightShift);
    }

    /// <summary>gemmlowp RoundingDivideByPOT with per-lane exponents.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<int> RoundingDivideByPOT(Vector512<int> x, Vector512<int> exponent)
    {
        var mask = Avx512F.ShiftLeftLogicalVariable(Vector512<int>.One, exponent.AsUInt32()) - Vector512<int>.One;
        var remainder = x & mask;
        // threshold = (mask >> 1) + (x < 0 ? 1 : 0)
        var threshold = Avx512F.ShiftRightArithmetic(mask, 1) + Avx512F.ShiftRightLogical(x.AsUInt32(), 31).AsInt32();
        return Avx512F.ShiftRightArithmeticVariable(x, exponent.AsUInt32()) - Vector512.GreaterThan(remainder, threshold);
    }

    /// <summary>
    /// Per-channel constants for <see cref="Apply(Vector512{int}, in Params)"/>: MultiplyByQuantizedMultiplier
    /// with both roundings folded into one 64-bit shift.
    /// </summary>
    /// <remarks>
    /// With p = x·m (|p| &lt; 2^62), SRDHM gives h = floor((p + 2^30) / 2^31) and RoundingDivideByPOT(h, e)
    /// (round half away from zero) is floor((h + 2^(e−1) − [h &lt; 0]) / 2^e) for e &gt; 0. Nested floor
    /// divisions by powers of two combine, so the result is
    /// (p + 2^30 + 2^(30+e) − [p &lt; −2^30]·2^31) >> (31 + e), and simply (p + 2^30) >> 31 for e = 0.
    /// The sum stays below 2^63 for e ≤ 31.
    /// </remarks>
    public struct Params
    {
        public Vector512<int> Mult, MultOdd, LeftShift;
        public Vector512<long> NudgeEven, NudgeOdd, NegEven, NegOdd;
        public Vector512<ulong> ShiftEven, ShiftOdd;
        public bool AnyLeftShift;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Params Prepare(Vector512<int> multiplier, Vector512<int> leftShift, Vector512<int> rightShift)
    {
        var lo = Vector512.Create(0xFFFFFFFFL);
        var ee = rightShift.AsInt64() & lo;
        var eo = Avx512F.ShiftRightLogical(rightShift.AsInt64(), 32);
        var half = Vector512.Create(1L << 30);
        var zero = Vector512<long>.Zero;
        var posE = Vector512.GreaterThan(ee, zero);
        var posO = Vector512.GreaterThan(eo, zero);
        var negE = posE & Vector512.Create(-(1L << 31));
        var negO = posO & Vector512.Create(-(1L << 31));
        // 2^30 + 2^(30+e) for e > 0, 2^30 for e = 0.
        var nE = half + (Avx512F.ShiftLeftLogicalVariable(half, ee.AsUInt64()) & posE);
        var nO = half + (Avx512F.ShiftLeftLogicalVariable(half, eo.AsUInt64()) & posO);
        return new Params
        {
            Mult = multiplier,
            MultOdd = Avx512F.ShiftRightLogical(multiplier.AsInt64(), 32).AsInt32(),
            LeftShift = leftShift,
            AnyLeftShift = leftShift != Vector512<int>.Zero,
            NudgeEven = nE, NudgeOdd = nO, NegEven = negE, NegOdd = negO,
            ShiftEven = (ee + Vector512.Create(31L)).AsUInt64(),
            ShiftOdd = (eo + Vector512.Create(31L)).AsUInt64(),
        };
    }

    /// <summary>MultiplyByQuantizedMultiplier for 16 lanes (bit-exact), constants from <see cref="Prepare"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<int> Apply(Vector512<int> x, in Params q)
    {
        if (q.AnyLeftShift) x = Avx512F.ShiftLeftLogicalVariable(x, q.LeftShift.AsUInt32());
        var pe = Avx512F.Multiply(x, q.Mult);
        var po = Avx512F.Multiply(Avx512F.ShiftRightLogical(x.AsInt64(), 32).AsInt32(), q.MultOdd);
        var lim = Vector512.Create(-(1L << 30));
        var te = pe + q.NudgeEven;
        var to = po + q.NudgeOdd;
        te = Vector512.ConditionalSelect(Vector512.LessThan(pe, lim), te + q.NegEven, te);
        to = Vector512.ConditionalSelect(Vector512.LessThan(po, lim), to + q.NegOdd, to);
        te = Avx512F.ShiftRightArithmeticVariable(te, q.ShiftEven);
        to = Avx512F.ShiftRightArithmeticVariable(to, q.ShiftOdd);
        // Low dwords: even lanes from te, odd lanes from to.
        return Avx512F.PermuteVar16x32x2(te.AsInt32(), Vector512.Create(0, 16, 2, 18, 4, 20, 6, 22, 8, 24, 10, 26, 12, 28, 14, 30), to.AsInt32());
    }

    /// <summary>
    /// ruy's x86 fixed-point multiplier (<see cref="RuyRequantEpilogue"/>) for 16 lanes, constants from
    /// <see cref="Prepare"/>: t = (p + 2^30) &gt;&gt; 31, then (t + 2^(e−1)) &gt;&gt; e for e &gt; 0, both rounding half up, are
    /// one shift (p + 2^30 + 2^(30+e)) &gt;&gt; (31 + e); ruy's overflow value 2^(31−e) (when t + 2^(e−1) &gt; INT32_MAX) is
    /// what that shift gives there too, since t &lt; 2^31 for multipliers below 2^31.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<int> ApplyRuy(Vector512<int> x, in Params q)
    {
        if (q.AnyLeftShift) x = Avx512F.ShiftLeftLogicalVariable(x, q.LeftShift.AsUInt32());
        var te = Avx512F.ShiftRightArithmeticVariable(Avx512F.Multiply(x, q.Mult) + q.NudgeEven, q.ShiftEven);
        var to = Avx512F.ShiftRightArithmeticVariable(
            Avx512F.Multiply(Avx512F.ShiftRightLogical(x.AsInt64(), 32).AsInt32(), q.MultOdd) + q.NudgeOdd, q.ShiftOdd);
        return Avx512F.PermuteVar16x32x2(te.AsInt32(), Vector512.Create(0, 16, 2, 18, 4, 20, 6, 22, 8, 24, 10, 26, 12, 28, 14, 30), to.AsInt32());
    }

    /// <summary>Requantizes 16 int32 accumulators: clamp(MBQM(acc + bias) + offset).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<int> Stage(Vector512<int> acc, Vector512<int> bias, in Params q,
        Vector512<int> offset, Vector512<int> min, Vector512<int> max)
    {
        var v = Apply(acc + bias, in q) + offset;
        return Vector512.Min(Vector512.Max(v, min), max);
    }

    /// <summary>Requantizes 16 int32 accumulators: clamp(MBQM(acc + bias) + offset).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<int> Stage(Vector512<int> acc, Vector512<int> bias, Vector512<int> mult, Vector512<int> ls, Vector512<int> rs,
        Vector512<int> offset, Vector512<int> min, Vector512<int> max)
    {
        var v = Apply(acc + bias, mult, ls, rs) + offset;
        return Vector512.Min(Vector512.Max(v, min), max);
    }

    // ------------------------------------------------------------------ fp32 requantization (XNNPACK)

    /// <summary>
    /// XNNPACK's <c>fp32</c> requantization (the qs8 / qc8w "minmax-fp32" GEMM, IGEMM and DWCONV
    /// micro-kernels): <c>out = cvt_rne(clamp((float)(acc + bias) · scale, min − zp, max − zp)) + zp</c>.
    /// </summary>
    /// <remarks>
    /// XNNPACK clamps only the upper bound in float and the lower bound after a saturating int16 add of
    /// the zero point; clamping both bounds in float gives the same result because the bounds are integers.
    /// <c>vcvtps2dq</c> rounds half to even (the default MXCSR mode), like <see cref="Fp32Scalar"/>.
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<int> StageFp32(Vector512<int> acc, Vector512<int> bias, Vector512<float> scale,
        Vector512<float> lo, Vector512<float> hi, Vector512<int> offset)
    {
        var f = Vector512.ConvertToSingle(acc + bias) * scale;
        f = Avx512F.Min(Avx512F.Max(f, lo), hi);
        return Avx512F.ConvertToVector512Int32(f) + offset;
    }

    /// <summary>
    /// <see cref="StageFp32"/> of four 16-lane accumulators stored as int8 to <paramref name="d0"/> .. <paramref name="d3"/>,
    /// the way XNNPACK's qs8 fp32 AVX-512 epilogue does it: min(·, <paramref name="hi"/>) in float (a value below the range
    /// converts to INT_MIN, which saturates to the bottom), packs with saturation, the zero point added as saturating
    /// int16, packs to int8, max(<paramref name="minB"/>). Same integers as clamping in float: the bounds are integers.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void StoreFp32x4(Vector512<int> a0, Vector512<int> a1, Vector512<int> a2, Vector512<int> a3, Vector512<int> bias,
        Vector512<float> scale, Vector512<float> hi, Vector512<short> zp16, Vector512<sbyte> minB, sbyte* d0, sbyte* d1, sbyte* d2, sbyte* d3)
    {
        var v0 = Avx512F.ConvertToVector512Int32(Avx512F.Min(Vector512.ConvertToSingle(a0 + bias) * scale, hi));
        var v1 = Avx512F.ConvertToVector512Int32(Avx512F.Min(Vector512.ConvertToSingle(a1 + bias) * scale, hi));
        var v2 = Avx512F.ConvertToVector512Int32(Avx512F.Min(Vector512.ConvertToSingle(a2 + bias) * scale, hi));
        var v3 = Avx512F.ConvertToVector512Int32(Avx512F.Min(Vector512.ConvertToSingle(a3 + bias) * scale, hi));
        var w01 = Avx512BW.AddSaturate(Avx512BW.PackSignedSaturate(v0, v1), zp16);
        var w23 = Avx512BW.AddSaturate(Avx512BW.PackSignedSaturate(v2, v3), zp16);
        var bytes = Avx512BW.Max(Avx512BW.PackSignedSaturate(w01, w23), minB);
        // Per 128-bit lane L: dwords (a0 .. a3, lanes 4L .. 4L + 3); regroup by accumulator.
        var v = Avx512F.PermuteVar16x32(bytes.AsInt32(), Vector512.Create(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
        v.GetLower().GetLower().AsSByte().Store(d0);
        v.GetLower().GetUpper().AsSByte().Store(d1);
        v.GetUpper().GetLower().AsSByte().Store(d2);
        v.GetUpper().GetUpper().AsSByte().Store(d3);
    }

    /// <summary>8-lane form of <see cref="StageFp32"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<int> StageFp32(Vector256<int> acc, Vector256<int> bias, Vector256<float> scale,
        Vector256<float> lo, Vector256<float> hi, Vector256<int> offset)
    {
        var f = Vector256.ConvertToSingle(acc + bias) * scale;
        f = Avx.Min(Avx.Max(f, lo), hi);
        return Avx.ConvertToVector256Int32(f) + offset;
    }

    /// <summary>Scalar form of <see cref="StageFp32"/> (same float operations, round half to even).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int Fp32Scalar(int acc, float scale, int outputOffset, int actMin, int actMax)
    {
        float f = (float)acc * scale;
        f = MathF.Min(MathF.Max(f, actMin - outputOffset), actMax - outputOffset);
        return (int)MathF.Round(f, MidpointRounding.ToEven) + outputOffset;
    }

    /// <summary>
    /// The uint8 (qu8) requantization of XNNPACK's micro-kernels for this machine: <see cref="Fp32Scalar"/> on x86
    /// (minmax-fp32 kernels), <see cref="RndnuScalar"/> on AArch64 (qu8 GEMM / IGEMM, DWCONV and VMUL are the
    /// minmax-rndnu neon kernels there: src/configs/gemm-config.c, dwconv-config.c, binary-elementwise-config.c).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int Qu8Scalar(int acc, float scale, int outputOffset, int actMin, int actMax) =>
        System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported
            ? RndnuScalar(acc, scale, outputOffset, actMin, actMax)
            : Fp32Scalar(acc, scale, outputOffset, actMin, actMax);

    /// <summary>
    /// XNNPACK's rndnu requantization (xnn_init_qu8_conv_minmax_rndnu_neon_params / xnn_init_qu8_mul_minmax_rndnu_neon_params
    /// and the neon kernels): multiplier = the scale's 24-bit significand &lt;&lt; 7, shift = 126 − exponent split into
    /// post = max(shift, 1) and pre = shift − post; vqshl(acc, −pre) (saturating left shift), vqdmulh (doubling high half,
    /// truncated, saturating), vrshl by −post (rounding right shift, half up), vqmovn to int16, vqadd of the zero point,
    /// vqmovun to uint8, then the clamp.
    /// </summary>
    public static int RndnuScalar(int acc, float scale, int outputOffset, int actMin, int actMax)
    {
        uint bits = BitConverter.SingleToUInt32Bits(scale);
        int multiplier = (int)(((bits & 0x007FFFFFu) | 0x00800000u) << 7);
        int shift = 127 + 31 - 32 - (int)(bits >> 23);
        int post = Math.Max(shift, 1), pre = shift - post;
        long a = Math.Clamp((long)acc << -pre, int.MinValue, int.MaxValue);
        long h = Math.Min((2 * a * multiplier) >> 32, int.MaxValue);
        long r = (h + (1L << (post - 1))) >> post;
        int v16 = (int)Math.Clamp(r, short.MinValue, short.MaxValue);
        v16 = Math.Clamp(v16 + outputOffset, short.MinValue, short.MaxValue);
        int u8 = Math.Clamp(v16, 0, 255);
        return Math.Min(Math.Max(u8, actMin), actMax);
    }

    /// <summary>XNNPACK's requantization scale, computed in float: <c>input_scale · filter_scale[c] / output_scale</c>.</summary>
    public static float Fp32Scale(float inputScale, float filterScale, float outputScale) => inputScale * filterScale / outputScale;

    /// <summary><see cref="Fp32Scale"/> for channels [<paramref name="c0"/>, c0 + dst.Length) of a per-tensor
    /// or per-channel quantized filter.</summary>
    public static void Fp32Scales(TfLiteTensor input, TfLiteTensor filter, TfLiteTensor output, int c0, Span<float> dst)
    {
        var fs = filter.Quantization.Affine?.Scale;
        for (int i = 0; i < dst.Length; i++)
            dst[i] = Fp32Scale(input.Params.Scale, fs != null && fs.Length > 1 ? fs[c0 + i] : filter.Params.Scale, output.Params.Scale);
    }

    // ------------------------------------------------------------------ AVX2 (8 lanes)

    /// <summary>True when the 8-lane AVX2 form (<see cref="Apply256"/>) is available.</summary>
    public static bool IsSupported256 => Avx2.IsSupported && !QuantizationUtil.UseSingleRounding;

    private static Vector256<int> OddLanes256 { [MethodImpl(MethodImplOptions.AggressiveInlining)] get => Vector256.Create(0, -1, 0, -1, 0, -1, 0, -1); }

    /// <summary>MultiplyByQuantizedMultiplier for 8 lanes (the algorithm of the first 512-bit <see cref="Apply(Vector512{int}, Vector512{int}, Vector512{int}, Vector512{int})"/>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<int> Apply256(Vector256<int> x, Vector256<int> multiplier, Vector256<int> leftShift, Vector256<int> rightShift)
    {
        x = Avx2.ShiftLeftLogicalVariable(x, leftShift.AsUInt32());
        var half = Vector256.Create(1L << 30);
        var pe = Avx2.Multiply(x, multiplier) + half;
        var po = Avx2.Multiply(Avx2.ShiftRightLogical(x.AsInt64(), 32).AsInt32(), Avx2.ShiftRightLogical(multiplier.AsInt64(), 32).AsInt32()) + half;
        var h = Vector256.ConditionalSelect(OddLanes256, Avx2.ShiftLeftLogical(po, 1).AsInt32(), Avx2.ShiftRightLogical(pe, 31).AsInt32());
        var mask = Avx2.ShiftLeftLogicalVariable(Vector256<int>.One, rightShift.AsUInt32()) - Vector256<int>.One;
        var remainder = h & mask;
        var threshold = Avx2.ShiftRightArithmetic(mask, 1) + Avx2.ShiftRightLogical(h.AsUInt32(), 31).AsInt32();
        return Avx2.ShiftRightArithmeticVariable(h, rightShift.AsUInt32()) - Vector256.GreaterThan(remainder, threshold);
    }

    /// <summary>clamp(MBQM(acc + bias) + offset) for 8 lanes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<int> Stage256(Vector256<int> acc, Vector256<int> bias, Vector256<int> mult, Vector256<int> ls, Vector256<int> rs,
        Vector256<int> offset, Vector256<int> min, Vector256<int> max)
    {
        var v = Apply256(acc + bias, mult, ls, rs) + offset;
        return Vector256.Min(Vector256.Max(v, min), max);
    }

    /// <summary>Narrows 8 int32 (already clamped to int8 range) to int8 and stores them.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe void StoreInt8x8(sbyte* dst, Vector256<int> v)
    {
        var w = Sse2.PackSignedSaturate(v.GetLower(), v.GetUpper());
        Unsafe.WriteUnaligned(dst, Sse2.PackSignedSaturate(w, w).AsInt64().ToScalar());
    }

    /// <summary>Saturating narrow of 16 int32 (already clamped to int8 range) to int8 and store.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe void StoreInt8(sbyte* dst, Vector512<int> v) =>
        Avx512F.ConvertToVector128SByteWithSaturation(v).Store(dst);
}
