// Ports of the integer paths of tflite/kernels/resize_bilinear.cc and resize_nearest_neighbor.cc:
//   tflite/kernels/internal/reference/resize_bilinear.h (ResizeBilinearInteger: int8 and int16),
//   tflite/kernels/internal/optimized/resize_bilinear.h (uint8: ResizeBilinear888Uint8, ResizeBilinearGenericSmallChannel),
//   tflite/kernels/internal/optimized/optimized_ops.h (ResizeNearestNeighbor, 8-bit),
//   and the XNNPACK delegate's int8 / uint8 RESIZE_BILINEAR (tflite/delegates/xnnpack/xnnpack_delegate.cc,
//   VisitResizeBilinearNode; XNNPACK src/subgraph/static-resize-bilinear-2d.c), see XnnResizeBilinear.cs.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.Arm;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe partial class ResizeKernel
{
    private static TfLiteStatus BilinearQuantized(TfLiteContext c, TfLiteTensor input, TfLiteTensor size, TfLiteTensor output,
        TfLiteResizeBilinearParams p)
    {
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], depth = input.Dims[3];
        int outH = output.Dims[1], outW = output.Dims[2];
        switch (input.Type)
        {
            case TfLiteType.UInt8:
                if (!c.CpuBackendContext.ExactRequantization && XnnTakesQuantized(input, size, output))
                    XnnResizeBilinear.RunQ8((byte*)input.Data, (byte*)output.Data, batches, inH, inW, depth, outH, outW,
                        p.AlignCorners, p.HalfPixelCenters, c.CpuBackendContext);
                else BilinearUint8(input.Data, output.Data, batches, inH, inW, depth, outH, outW, p.AlignCorners, p.HalfPixelCenters,
                    fuse: AdvSimd.Arm64.IsSupported && !c.CpuBackendContext.ExactRequantization);
                return TfLiteStatus.Ok;
            case TfLiteType.Int8:
                if (!c.CpuBackendContext.ExactRequantization && XnnTakesQuantized(input, size, output))
                    XnnResizeBilinear.RunQ8((sbyte*)input.Data, (sbyte*)output.Data, batches, inH, inW, depth, outH, outW,
                        p.AlignCorners, p.HalfPixelCenters, c.CpuBackendContext);
                else BilinearInteger((sbyte*)input.Data, (sbyte*)output.Data, batches, inH, inW, depth, outH, outW,
                    p.AlignCorners, p.HalfPixelCenters);
                return TfLiteStatus.Ok;
            case TfLiteType.Int16:
                BilinearInteger((short*)input.Data, (short*)output.Data, batches, inH, inW, depth, outH, outW,
                    p.AlignCorners, p.HalfPixelCenters);
                return TfLiteStatus.Ok;
            default:
                return UnsupportedType(input.Type, "RESIZE_BILINEAR");
        }
    }

    /// <summary>
    /// VisitResizeBilinearNode for int8 / uint8: a constant size and per-tensor quantization on input and output
    /// (CheckTensorFloat32OrQUInt8Type / CheckTensorFloatOrQUInt8Type). Port note: XNNPACK's define step also requires
    /// the output's scale and zero point to equal the input's (xnn_subgraph_check_quantization_parameter_matches);
    /// upstream then fails to prepare the delegate (AllocateTensors fails), where the port runs the builtin kernel.
    /// </summary>
    internal static bool XnnTakesQuantized(TfLiteTensor input, TfLiteTensor size, TfLiteTensor output)
    {
        if (!IsConstantTensor(size) || output.Type != input.Type) return false;
        if (!PerTensor(input) || !PerTensor(output)) return false;
        return input.Params.Scale == output.Params.Scale && input.Params.ZeroPoint == output.Params.ZeroPoint;

        static bool PerTensor(TfLiteTensor t) =>
            t.Quantization.Type == TfLiteQuantizationType.AffineQuantization
            && t.Quantization.Affine is { Scale.Length: 1, QuantizedDimension: 0 } a
            && (t.Type != TfLiteType.UInt8 || a.ZeroPoint.Length == 1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ComputeInterpolationValuesInteger(int value, int scale10, bool halfPixel, int inputSize,
        out int scaled, out int lower, out int upper)
    {
        scaled = halfPixel ? value * scale10 + scale10 / 2 - (1 << 9) : value * scale10;
        lower = Math.Max(scaled / (1 << 10), 0);
        upper = Math.Min((scaled + (1 << 10) - 1) / (1 << 10), inputSize - 1);
    }

    /// <summary>Port of reference_ops::ResizeBilinearInteger (int8, int16; TFLITE_SINGLE_ROUNDING off: the rounding
    /// offset takes the sign of the sum and the division truncates).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void BilinearInteger<T>(T* input, T* output, int batches, int inH, int inW, int depth, int outH, int outW,
        bool alignCorners, bool halfPixel) where T : unmanaged
    {
        int hs10 = ((1 << 10) * inH + outH / 2) / outH;
        int ws10 = ((1 << 10) * inW + outW / 2) / outW;
        if (alignCorners && outH > 1) hs10 = ((1 << 10) * (inH - 1) + (outH - 1) / 2) / (outH - 1);
        if (alignCorners && outW > 1) ws10 = ((1 << 10) * (inW - 1) + (outW - 1) / 2) / (outW - 1);
        T* o = output;
        for (int b = 0; b < batches; b++)
        {
            T* img = input + (long)b * inH * inW * depth;
            for (int y = 0; y < outH; y++)
            {
                ComputeInterpolationValuesInteger(y, hs10, halfPixel, inH, out int iy, out int y0, out int y1);
                long wy1 = iy - (1 << 10) * y0, wy0 = (1 << 10) - wy1;
                T* r0 = img + (long)y0 * inW * depth, r1 = img + (long)y1 * inW * depth;
                for (int x = 0; x < outW; x++, o += depth)
                {
                    ComputeInterpolationValuesInteger(x, ws10, halfPixel, inW, out int ix, out int x0, out int x1);
                    long wx1 = ix - (1 << 10) * x0, wx0 = (1 << 10) - wx1;
                    long w00 = wy0 * wx0, w10 = wy1 * wx0, w01 = wy0 * wx1, w11 = wy1 * wx1;
                    T* p00 = r0 + (long)x0 * depth, p10 = r1 + (long)x0 * depth, p01 = r0 + (long)x1 * depth, p11 = r1 + (long)x1 * depth;
                    for (int ch = 0; ch < depth; ch++)
                    {
                        // Each product is input · (wy · wx), which equals upstream's (input · wy) · wx in int64.
                        long sum = Ld(p00 + ch) * w00 + Ld(p10 + ch) * w10 + Ld(p01 + ch) * w01 + Ld(p11 + ch) * w11;
                        long round = sum > 0 ? 1 << 19 : -(1 << 19);
                        St(o + ch, (sum + round) / (1 << 20));
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static long Ld<T>(T* p) where T : unmanaged => typeof(T) == typeof(sbyte) ? *(sbyte*)p : *(short*)p;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void St<T>(T* p, long v) where T : unmanaged
    {
        if (typeof(T) == typeof(sbyte)) *(sbyte*)p = (sbyte)v;
        else *(short*)p = (short)v;
    }

    /// <summary>
    /// optimized_ops::ResizeBilinear (uint8): ResizeBilinear888Uint8 for an exact 8x half-pixel upsample of a multiple
    /// of 8 channels (output at least 8 x 8), else ResizeBilinearGenericSmallChannel (float weights). With
    /// <paramref name="fuse"/> (default mode on AArch64) the float loop is contracted as upstream's aarch64 build (clang,
    /// -ffp-contract=on) compiles it; exact mode keeps the x86 build's separate multiplies and adds.
    /// </summary>
    internal static void BilinearUint8(byte* input, byte* output, int batches, int inH, int inW, int depth, int outH, int outW,
        bool alignCorners, bool halfPixel, bool fuse = false)
    {
        if (!alignCorners && halfPixel && depth % 8 == 0)
        {
            int scale = outH / inH;
            if (outH >= 8 && outW >= 8 && inH * scale == outH && inW * scale == outW && scale == 8)
            {
                Bilinear888Uint8(input, output, batches, inH, inW, depth);
                return;
            }
        }
        float hs = alignCorners && outH > 1 ? (float)(inH - 1) / (outH - 1) : (float)inH / outH;
        float ws = alignCorners && outW > 1 ? (float)(inW - 1) / (outW - 1) : (float)inW / outW;
        if (fuse) BilinearGenericSmallChannelFused(input, output, batches, inH, inW, depth, outH, outW, hs, ws, halfPixel);
        else BilinearGenericSmallChannel(input, output, batches, inH, inW, depth, outH, outW, hs, ws, halfPixel);
    }

    /// <summary>
    /// ResizeBilinearGenericSmallChannel&lt;uint8_t&gt; as clang contracts it (fmuladd, the left product first):
    /// scaled = fma(v + 0.5, scale, −0.5) for half-pixel centers and
    /// fma(p3, s3, fma(p2, s2, fma(p0, s0, p1 · s1))) + 0.5.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void BilinearGenericSmallChannelFused(byte* input, byte* output, int batches, int inH, int inW, int depth,
        int outH, int outW, float hs, float ws, bool halfPixel)
    {
        byte* o = output;
        for (int b = 0; b < batches; b++)
        {
            byte* img = input + (long)b * inH * inW * depth;
            for (int y = 0; y < outH; y++)
            {
                FusedInterpolationValues(y, hs, halfPixel, inH, out float iy, out int y0, out int y1);
                for (int x = 0; x < outW; x++)
                {
                    FusedInterpolationValues(x, ws, halfPixel, inW, out float ix, out int x0, out int x1);
                    byte* p0 = img + ((long)y0 * inW + x0) * depth, p1 = img + ((long)y0 * inW + x1) * depth;
                    byte* p2 = img + ((long)y1 * inW + x0) * depth, p3 = img + ((long)y1 * inW + x1) * depth;
                    float dy = iy - y0, dx = ix - x0;
                    float s0 = (1 - dy) * (1 - dx), s1 = (1 - dy) * dx, s2 = dy * (1 - dx), s3 = dy * dx;
                    for (int d = 0; d < depth; d++)
                    {
                        float acc = MathF.FusedMultiplyAdd(p0[d], s0, p1[d] * s1);
                        acc = MathF.FusedMultiplyAdd(p2[d], s2, acc);
                        acc = MathF.FusedMultiplyAdd(p3[d], s3, acc);
                        *o++ = (byte)(int)(acc + 0.5f);
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FusedInterpolationValues(float value, float scale, bool halfPixel, int inputSize,
        out float scaled, out int lower, out int upper)
    {
        scaled = halfPixel ? MathF.FusedMultiplyAdd(value + 0.5f, scale, -0.5f) : value * scale;
        lower = Math.Max((int)MathF.Floor(scaled), 0);
        upper = Math.Min((int)MathF.Ceiling(scaled), inputSize - 1);
    }

    /// <summary>Port of optimized_ops::resize_bilinear::ResizeBilinearGenericSmallChannel&lt;uint8_t&gt;: four float
    /// products summed left to right plus 0.5, truncated (no contraction, as upstream's x86 build).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void BilinearGenericSmallChannel(byte* input, byte* output, int batches, int inH, int inW, int depth,
        int outH, int outW, float hs, float ws, bool halfPixel)
    {
        byte* o = output;
        for (int b = 0; b < batches; b++)
        {
            byte* img = input + (long)b * inH * inW * depth;
            for (int y = 0; y < outH; y++)
            {
                ComputeInterpolationValues(y, hs, halfPixel, inH, out float iy, out int y0, out int y1);
                for (int x = 0; x < outW; x++)
                {
                    ComputeInterpolationValues(x, ws, halfPixel, inW, out float ix, out int x0, out int x1);
                    byte* p0 = img + ((long)y0 * inW + x0) * depth, p1 = img + ((long)y0 * inW + x1) * depth;
                    byte* p2 = img + ((long)y1 * inW + x0) * depth, p3 = img + ((long)y1 * inW + x1) * depth;
                    float dy = iy - y0, dx = ix - x0;
                    float s0 = (1 - dy) * (1 - dx), s1 = (1 - dy) * dx, s2 = dy * (1 - dx), s3 = dy * dx;
                    for (int d = 0; d < depth; d++)
                        *o++ = (byte)(int)(p0[d] * s0 + p1[d] * s1 + p2[d] * s2 + p3[d] * s3 + 0.5f);
                }
            }
        }
    }

    /// <summary>
    /// Port of optimized_ops::resize_bilinear::ResizeBilinear888Uint8. Port note: upstream walks 8.8 fixed-point
    /// accumulators (pre-added 0.5) by per-pixel increments; every step is exact modulo 2^16 and the final value lies in
    /// [128, 65408], so each output equals (256·tl + 16·fy·(bl − tl) + 16·fx·(tr − tl) + fx·fy·(br − bl − tr + tl) + 128) &gt;&gt; 8
    /// with fx, fy the odd sixteenths 2p + 1 of the half-pixel grid (0 on the clamped margins), computed here directly.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Bilinear888Uint8(byte* input, byte* output, int batches, int inH, int inW, int depth)
    {
        int outH = inH * 8, outW = inW * 8;
        byte* o = output;
        for (int b = 0; b < batches; b++)
        {
            byte* img = input + (long)b * inH * inW * depth;
            for (int y = 0; y < outH; y++)
            {
                Sixteenths(y, inH, out int y0, out int y1, out int fy);
                byte* r0 = img + (long)y0 * inW * depth, r1 = img + (long)y1 * inW * depth;
                for (int x = 0; x < outW; x++, o += depth)
                {
                    Sixteenths(x, inW, out int x0, out int x1, out int fx);
                    byte* tl = r0 + (long)x0 * depth, tr = r0 + (long)x1 * depth, bl = r1 + (long)x0 * depth, br = r1 + (long)x1 * depth;
                    for (int d = 0; d < depth; d++)
                    {
                        int vtl = tl[d], vtr = tr[d], vbl = bl[d], vbr = br[d];
                        o[d] = (byte)((256 * vtl + 16 * fy * (vbl - vtl) + 16 * fx * (vtr - vtl) + fx * fy * (vbr - vbl - vtr + vtl) + 128) >> 8);
                    }
                }
            }
        }
    }

    /// <summary>Half-pixel source position of output index <paramref name="o"/> of an 8x upsample, in sixteenths.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Sixteenths(int o, int inSize, out int lo, out int hi, out int frac)
    {
        int p = Math.Clamp(2 * o - 7, 0, 16 * (inSize - 1));
        lo = p >> 4;
        frac = p & 15;
        hi = Math.Min(lo + 1, inSize - 1);
    }

    /// <summary>Port of optimized_ops::ResizeNearestNeighbor (8-bit, no align_corners / half_pixel_centers): source
    /// indices min((o · ((in &lt;&lt; 16) / out + 1)) &gt;&gt; 16, in − 1).</summary>
    private static void NearestFixedPoint8(TfLiteTensor input, TfLiteTensor output)
    {
        int batches = input.Dims[0];
        long inH = input.Dims[1], inW = input.Dims[2], depth = input.Dims[3];
        int outH = output.Dims[1], outW = output.Dims[2];
        long hs = (inH << 16) / outH + 1, ws = (inW << 16) / outW + 1;
        long rowOffset = inW * depth, batchOffset = inH * rowOffset;
        byte* inp = input.Data;
        byte* o = output.Data;
        for (int b = 0; b < batches; b++, inp += batchOffset)
            for (long y = 0; y < outH; y++)
            {
                byte* yp = inp + Math.Min((y * hs) >> 16, inH - 1) * rowOffset;
                for (long x = 0; x < outW; x++, o += depth)
                    Buffer.MemoryCopy(yp + Math.Min((x * ws) >> 16, inW - 1) * depth, o, depth, depth);
            }
    }
}
