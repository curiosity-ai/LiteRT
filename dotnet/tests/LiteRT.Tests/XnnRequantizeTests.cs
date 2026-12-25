// XNNPACK's qs8 / qu8 vcvt requantization (QuantizeKernel.XnnRequantize): the int16 SIMD loops and the threaded split equal
// a scalar transcription of xnn_init_qs8_cvt_scalar_params + the scalar micro-kernel on every input value.
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels.Ops;
using Xunit;

namespace LiteRT.Tests;

public unsafe class XnnRequantizeTests
{
    [Theory]
    [InlineData(true, 0.03f, 7, 0.09f, -11, 1)]
    [InlineData(true, 0.0123f, -77, 0.0711f, 33, 4)]
    [InlineData(true, 2.0f, 0, 1.0f / 64, 3, 4)]
    [InlineData(true, 1.0f / 16, 9, 16.0f, -128, 3)]
    [InlineData(false, 0.0123f, 177, 0.0711f, 33, 4)]
    [InlineData(false, 0.75f, 120, 0.01f, 128, 2)]
    [InlineData(false, 0.02f, 0, 0.007f, 255, 4)]
    public void MatchesScalarKernel(bool signed, float sIn, int zIn, float sOut, int zOut, int threads)
    {
        float ratio = sIn / sOut;
        QuantizeKernel.XnnCvtParams(ratio, zIn, zOut, out int m, out int shift, out int bias);
        // Scalar transcription of the parameter setup.
        uint bits = BitConverter.SingleToUInt32Bits(ratio);
        int sh = Math.Clamp((int)(bits >> 23) - 127 + 1, 0, 7);
        int mm = (int)Math.Round((double)BitConverter.UInt32BitsToSingle(bits + ((uint)(15 - sh) << 23)), MidpointRounding.ToEven);
        if (mm == 32768) { if (sh < 7) { mm = 16384; sh++; } else mm = 32767; }
        Assert.Equal(mm, m);
        Assert.Equal(sh, shift);
        const int n = 300_001; // odd: SIMD body, scalar tail and uneven task ranges
        var rng = new Random(n + zIn);
        var src = new byte[n];
        rng.NextBytes(src);
        var dst = new byte[n];
        using var ctx = new CpuBackendContext { MaxNumThreads = threads };
        fixed (byte* x = src) fixed (byte* y = dst)
        {
            var tin = new TfLiteTensor { Type = signed ? TfLiteType.Int8 : TfLiteType.UInt8, Data = x, Dims = [n], Bytes = n };
            tin.Params.ZeroPoint = zIn;
            var tout = new TfLiteTensor { Type = tin.Type, Data = y, Dims = [n], Bytes = n };
            tout.Params.ZeroPoint = zOut;
            QuantizeKernel.XnnRequantize(ctx, tin, tout, n, m, shift, bias);
        }
        int lo = signed ? -128 : 0, hi = signed ? 127 : 255;
        int vb = (zOut << 15) - (mm << sh) * zIn + 0x4000;
        for (int i = 0; i < n; i++)
        {
            int xv = signed ? (sbyte)src[i] : src[i];
            int want = Math.Clamp((vb + xv * (mm << sh)) >> 15, lo, hi);
            int got = signed ? (sbyte)dst[i] : dst[i];
            Assert.True(want == got, $"x = {xv}: {got} != {want}");
        }
    }
}
