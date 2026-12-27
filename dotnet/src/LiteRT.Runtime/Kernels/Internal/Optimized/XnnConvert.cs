// Port of XNNPACK's f32 -> qs8 / qu8 conversion as the TFLite XNNPACK delegate runs a float QUANTIZE (upstream's
// default CPU path): XNNPACK src/f32-qs8-vcvt/{avx512skx,avx2,avx,sse}.c.in, src/f32-qu8-vcvt/*.c.in (the kernel of
// every x86 tier computes the same per element), src/microparams-init.c (xnn_init_f32_qs8_cvt_scalar_params:
// scale = 1.0f / output scale), tflite/delegates/xnnpack/xnnpack_delegate.cc (QUANTIZE -> xnn_unary_convert).
// Each element: v = x · scale (DAZ), v = minps(v, 32767) (a NaN becomes 32767), cvtps2dq (round to nearest even;
// below -2^31: INT_MIN), packssdw, paddsw zero point, packsswb / packuswb.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

internal static unsafe class XnnConvert
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static short Sat16(long v) => (short)Math.Clamp(v, short.MinValue, short.MaxValue);

    /// <summary>One element of the vcvt kernels.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int QuantizeOne(float x, float scale, short zeroPoint, bool unsigned)
    {
        float v = XnnDenormals.Daz(x) * scale;
        v = v < 32767f ? v : 32767f;
        int i = v >= -2147483648f ? (int)MathF.Round(v, MidpointRounding.ToEven) : int.MinValue;
        int s = Sat16(Sat16(i) + (long)zeroPoint);
        return unsigned ? Math.Clamp(s, 0, 255) : Math.Clamp(s, -128, 127);
    }

    /// <summary>x[0, n) -> int8 (or uint8 with <paramref name="unsigned"/>) like XNNPACK's convert operator.</summary>
    public static void Quantize(float* x, byte* y, long n, float outputScale, int zeroPoint, bool unsigned, CpuBackendContext? ctx)
    {
        var t = new QuantizeTask { X = x, Y = y, Scale = 1.0f / outputScale, Zp = (short)zeroPoint, Unsigned = unsigned };
        int threads = (int)Math.Min(ctx?.EffectiveNumThreads ?? 1, n / 32768);
        if (threads > 1) ctx!.ExecuteRanges(threads, n, ref t);
        else t.Run(0, n);
    }

    /// <summary>
    /// Float16 x[0, n) (widened to float32, exactly) -> int8 / uint8 like XNNPACK's convert operator from fp16
    /// (src/operators/unary-elementwise-nc.c get_config / init_op). To qint8 on CPUs with F16C + AVX
    /// (xnn_is_f16_compatible_config) it runs the f16 -> qs8 micro-kernel (src/f16-qs8-vcvt,
    /// xnn_init_f16_qs8_cvt_scalar_params: the multiplier is 1 / output scale rounded to float16, at least FLT_MIN):
    /// avx512skx on AVX-512 CPUs (x · scale, minps(·, 32767), cvtps2dq, packssdw, paddsw zero point, packsswb: the
    /// float32 kernel's steps), scalar_imagic_u4 elsewhere (x · scale + 12582912, the bits as int32 clamped to those of
    /// 12582912 + (-128 - zp) and 12582912 + (127 - zp), minus 0x4B400000 - zp: a NaN with the sign bit set, e.g.
    /// 0 · inf, and -inf give -128). There is no fp16 -> quint8 kernel, and no f16 kernels without F16C: those run
    /// the reference kernel (src/reference/unary-elementwise.cc, quantize / round_float_to_int: v = x · (1 / scale)
    /// + zp in float32, NaN -> 0, nearbyint, clamped).
    /// Port note: .NET exposes F16C only with AVX2 (the tier keyed on here); the ARM kernels (neonv8 /
    /// neonfp16arith) are not reproduced, ARM runs the scalar form.
    /// </summary>
    public static void QuantizeHalf(float* x, byte* y, long n, float outputScale, int zeroPoint, bool unsigned, CpuBackendContext? ctx)
    {
        if (unsigned || !(Avx2.IsSupported || System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported))
        {
            float inv = 1.0f / outputScale, zp = zeroPoint;
            float qmin = unsigned ? 0 : -128, qmax = unsigned ? 255 : 127;
            for (long i = 0; i < n; i++)
            {
                float v = x[i] * inv + zp;
                v = float.IsNaN(v) ? 0.0f : MathF.Round(v, MidpointRounding.ToEven);
                v = v < qmin ? qmin : v;
                v = v > qmax ? qmax : v;
                y[i] = (byte)(int)v;
            }
            return;
        }
        float scale = MathF.Max(1.17549435E-38f, (float)(Half)(1.0f / outputScale));
        if (Simd512.IsSupported)
        {
            var t = new QuantizeTask { X = x, Y = y, Scale = scale, Zp = (short)zeroPoint, Unsigned = false };
            int threads = (int)Math.Min(ctx?.EffectiveNumThreads ?? 1, n / 32768);
            if (threads > 1) ctx!.ExecuteRanges(threads, n, ref t);
            else t.Run(0, n);
            return;
        }
        const float magic = 12582912.0f;
        int vmin = BitConverter.SingleToInt32Bits(magic + (-128 - zeroPoint));
        int vmax = BitConverter.SingleToInt32Bits(magic + (127 - zeroPoint));
        int bias = 0x4B400000 - zeroPoint;
        for (long i = 0; i < n; i++)
        {
            int v = BitConverter.SingleToInt32Bits(x[i] * scale + magic);
            y[i] = (byte)(Math.Min(Math.Max(v, vmin), vmax) - bias);
        }
    }

    private struct QuantizeTask : IRangeTask
    {
        public float* X;
        public byte* Y;
        public float Scale;
        public short Zp;
        public bool Unsigned;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Run(long start, long end)
        {
            float* x = X;
            byte* y = Y;
            long i = start;
            if (Sse2.IsSupported)
            {
                var vscale = Vector128.Create(Scale);
                var vmax = Vector128.Create(32767f);
                var vzp = Vector128.Create(Zp);
                for (; i + 16 <= end; i += 16)
                {
                    var a0 = Step(x + i, vscale, vmax);
                    var a1 = Step(x + i + 4, vscale, vmax);
                    var a2 = Step(x + i + 8, vscale, vmax);
                    var a3 = Step(x + i + 12, vscale, vmax);
                    var s0 = Sse2.AddSaturate(Sse2.PackSignedSaturate(a0, a1), vzp);
                    var s1 = Sse2.AddSaturate(Sse2.PackSignedSaturate(a2, a3), vzp);
                    var r = Unsigned ? Sse2.PackUnsignedSaturate(s0, s1) : Sse2.PackSignedSaturate(s0, s1).AsByte();
                    Sse2.Store(y + i, r);
                }
            }
            for (; i < end; i++) y[i] = (byte)QuantizeOne(x[i], Scale, Zp, Unsigned);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<int> Step(float* p, Vector128<float> vscale, Vector128<float> vmax)
        {
            var x = Sse.LoadVector128(p);
            // DAZ: |x| < FLT_MIN becomes a zero of its sign.
            var den = Sse.CompareLessThan(Sse.And(x, Vector128.Create(0x7FFFFFFF).AsSingle()), Vector128.Create(1.17549435E-38f));
            x = Sse.AndNot(Sse.And(den, Vector128.Create(0x7FFFFFFF).AsSingle()), x);
            var v = Sse.Multiply(x, vscale);
            return Sse2.ConvertToVector128Int32(Sse.Min(v, vmax)); // minps(v, max): a NaN v gives max
        }
    }
}
