// CPU kernels for the MediaPipe custom ops "Convolution2DTransposeBias", "MaxPoolingWithArgmax2D" and "MaxUnpooling2D"
// (raw TfLitePoolParams / TfLiteTransposeConvParams custom options). Upstream has no builtin kernel for them: its
// default CPU path runs them through the XNNPACK delegate (tflite/delegates/xnnpack/xnnpack_delegate.cc
// VisitMediaPipeDeconvolutionNode / VisitMediaPipeMaxPoolingNode / VisitMediaPipeUnpoolingNode), and the GPU delegate
// parses them (tflite/delegates/gpu/common/model_builder.cc). These kernels reproduce XNNPACK's semantics and checks,
// and its arithmetic: the deconvolution is TRANSPOSE_CONV's XNNPACK-order kernel (TransposeConvXnnF32.cs) for a static
// filter and bias, the argmax pooling compares under DAZ like xnn_f32_argmaxpool_ukernel_9p8x__sse2_c4
// (src/f32-argmaxpool/f32-argmaxpool-9p8x-sse2-c4.c).
// Port note: the port has no XNNPACK delegate, so BuiltinOpResolver registers these kernels (AddPerceptionOps replaces
// "MaxUnpooling2D" with the perception kernel, which takes flattened int32 indices instead).
using System.Buffers.Binary;
using System.Numerics.Tensors;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static class MediaPipeOps
{
    /// <summary>Registers the MediaPipe custom ops on <paramref name="resolver"/>.</summary>
    public static void AddMediaPipeOps(MutableOpResolver resolver)
    {
        resolver.AddCustom(MediaPipeTransposeConvKernel.CustomName, MediaPipeTransposeConvKernel.Register());
        resolver.AddCustom(MediaPipeMaxPoolingKernel.CustomName, MediaPipeMaxPoolingKernel.Register());
        resolver.AddCustom(MediaPipeUnpoolingKernel.CustomName, MediaPipeUnpoolingKernel.Register());
    }

    private static int I(ReadOnlySpan<byte> b, int k) => b.Length >= 4 * (k + 1) ? BinaryPrimitives.ReadInt32LittleEndian(b[(4 * k)..]) : 0;

    /// <summary>
    /// <c>SafeCopyCustomData</c> into a <c>TfLitePoolParams</c> initialised to {kTfLitePaddingUnknown}: padding,
    /// stride_width, stride_height, filter_width, filter_height, activation (missing fields stay zero).
    /// </summary>
    internal static TfLitePoolParams PoolParams(ReadOnlySpan<byte> b) => new()
    {
        Padding = (TfLitePadding)I(b, 0), StrideWidth = I(b, 1), StrideHeight = I(b, 2), FilterWidth = I(b, 3), FilterHeight = I(b, 4),
        Activation = (TfLiteFusedActivation)I(b, 5),
    };

    /// <summary><c>SafeCopyCustomData</c> into a <c>TfLiteTransposeConvParams</c>: padding, stride_width, stride_height.</summary>
    internal static TfLiteTransposeConvParams TransposeConvParams(ReadOnlySpan<byte> b) => new()
    {
        Padding = (TfLitePadding)I(b, 0), StrideWidth = I(b, 1), StrideHeight = I(b, 2),
    };

    /// <summary>CheckMediaPipePoolParams: positive strides / filters, filter == stride (non-overlapping windows).</summary>
    internal static void CheckPoolParams(TfLitePoolParams p)
    {
        EnsureMsg(p.StrideWidth > 0 && p.StrideHeight > 0, $"invalid stride {p.StrideHeight}x{p.StrideWidth}");
        EnsureMsg(p.FilterWidth > 0 && p.FilterHeight > 0, $"invalid filter {p.FilterHeight}x{p.FilterWidth}");
        EnsureMsg(p.FilterWidth == p.StrideWidth, $"filter width {p.FilterWidth} does not match stride width {p.StrideWidth}");
        EnsureMsg(p.FilterHeight == p.StrideHeight, $"filter height {p.FilterHeight} does not match stride height {p.StrideHeight}");
        EnsureMsg(p.Activation == TfLiteFusedActivation.None, $"unsupported fused activation {p.Activation}");
    }

    internal static void Check4DFloat(TfLiteTensor t)
    {
        EnsureTypesEq(t.Type, TfLiteType.Float32);
        EnsureEq(t.Dims.Length, 4);
    }
}

/// <summary>
/// "Convolution2DTransposeBias" (inputs: input NHWC, OHWI weights, bias; static output shape). XNNPACK
/// <c>CalculateTransposeConvPaddings</c>: VALID pads nothing; SAME takes TFLite's padding of the forward convolution
/// from the output size and requires it to reproduce the input size.
/// </summary>
public static unsafe class MediaPipeTransposeConvKernel
{
    public const string CustomName = "Convolution2DTransposeBias";

    private sealed class OpData : IDisposable
    {
        public TfLiteTransposeConvParams Params = new();
        public int PadTop, PadLeft;
        public TransposeConvKernel.XnnF32Deconvolution? Xnn;
        public void Dispose() => Xnn?.Dispose();
    }

    /// <summary>Strides and the top / left padding the last Prepare computed (FORCE_FP16's f16 deconvolution).</summary>
    internal static (int StrideH, int StrideW, int PadTop, int PadLeft) Geometry(TfLiteNode n)
    {
        var d = (OpData)n.UserData!;
        return (d.Params.StrideHeight, d.Params.StrideWidth, d.PadTop, d.PadLeft);
    }

    public static TfLiteRegistration Register() => new()
    {
        CustomName = CustomName,
        Init = (c, n, buffer) => new OpData { Params = MediaPipeOps.TransposeConvParams(buffer) },
        Free = (c, d) => (d as OpData)?.Dispose(),
        Prepare = (c, n) =>
        {
            var d = (OpData)n.UserData!;
            var p = d.Params;
            EnsureEq(NumInputs(n), 3);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var filter = GetInput(c, n, 1);
            var bias = GetInput(c, n, 2);
            var output = GetOutput(c, n, 0);
            MediaPipeOps.Check4DFloat(input);
            MediaPipeOps.Check4DFloat(filter);
            MediaPipeOps.Check4DFloat(output);
            EnsureTypesEq(bias.Type, TfLiteType.Float32);
            EnsureEq(bias.Dims.Length, 1);
            EnsureMsg(p.StrideWidth > 0 && p.StrideHeight > 0, $"invalid stride {p.StrideHeight}x{p.StrideWidth}");
            int oc = filter.Dims[0], kh = filter.Dims[1], kw = filter.Dims[2];
            EnsureEq(filter.Dims[3], input.Dims[3]);
            EnsureEq(bias.Dims[0], oc);
            EnsureEq(output.Dims[0], input.Dims[0]);
            EnsureEq(output.Dims[3], oc);
            int outH = output.Dims[1], outW = output.Dims[2];
            switch (p.Padding)
            {
                case TfLitePadding.Valid:
                    EnsureMsg(kh <= outH && kw <= outW, "output smaller than effective kernel dimensions unsupported with VALID padding");
                    d.PadTop = d.PadLeft = 0;
                    break;
                case TfLitePadding.Same:
                {
                    var pv = PaddingUtil.ComputePaddingHeightWidth(p.StrideHeight, p.StrideWidth, 1, 1, outH, outW, kh, kw,
                        TfLitePadding.Same, out int expH, out int expW);
                    EnsureMsg(expH == input.Dims[1] && expW == input.Dims[2],
                        $"inconsistent combination of parameters for TRANSPOSE_CONV: computed input size {expH}x{expW}, actual {input.Dims[1]}x{input.Dims[2]}");
                    EnsureMsg(kh >= p.StrideHeight && kw >= p.StrideWidth, "strides larger than effective kernel dimensions unsupported");
                    d.PadTop = pv.Height;
                    d.PadLeft = pv.Width;
                    break;
                }
                default:
                    throw new TfLiteException($"invalid padding mode ({(int)p.Padding})");
            }
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var d = (OpData)n.UserData!;
            var input = GetInput(c, n, 0);
            var filter = GetInput(c, n, 1);
            var bias = GetInput(c, n, 2);
            var output = GetOutput(c, n, 0);
            if (IsConstantOrPersistentTensor(filter) && IsConstantOrPersistentTensor(bias))
            {
                // The delegate defines xnn_define_deconvolution_2d (static filter and bias): XNNPACK's f32 deconvolution.
                d.Xnn ??= new TransposeConvKernel.XnnF32Deconvolution();
                d.Xnn.Run(c, (float*)input.Data, (float*)filter.Data, (float*)bias.Data, (float*)output.Data, input.Dims[0], input.Dims[1],
                    input.Dims[2], input.Dims[3], output.Dims[1], output.Dims[2], filter.Dims[0], filter.Dims[1], filter.Dims[2],
                    d.Params.StrideHeight, d.Params.StrideWidth, d.PadTop, d.PadLeft);
                return TfLiteStatus.Ok;
            }
            Deconvolve((float*)input.Data, (float*)filter.Data, (float*)bias.Data, (float*)output.Data, input.Dims[0], input.Dims[1],
                input.Dims[2], input.Dims[3], output.Dims[1], output.Dims[2], filter.Dims[0], filter.Dims[1], filter.Dims[2],
                d.Params.StrideHeight, d.Params.StrideWidth, d.PadTop, d.PadLeft);
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>Scatter form of the transposed convolution: out[iy·s − pad + ky, ix·s − pad + kx, o] += Σ_i in · w[o, ky, kx, i].</summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveOptimization)]
    internal static void Deconvolve(float* input, float* w, float* bias, float* output, int batches, int inH, int inW, int inC,
        int outH, int outW, int outC, int kh, int kw, int strideH, int strideW, int padTop, int padLeft)
    {
        for (long i = 0, total = (long)batches * outH * outW; i < total; i++)
            new ReadOnlySpan<float>(bias, outC).CopyTo(new Span<float>(output + i * outC, outC));
        for (int b = 0; b < batches; b++)
            for (int iy = 0; iy < inH; iy++)
                for (int ix = 0; ix < inW; ix++)
                {
                    var src = new ReadOnlySpan<float>(input + (((long)b * inH + iy) * inW + ix) * inC, inC);
                    for (int ky = 0; ky < kh; ky++)
                    {
                        int oy = iy * strideH - padTop + ky;
                        if ((uint)oy >= (uint)outH) continue;
                        for (int kx = 0; kx < kw; kx++)
                        {
                            int ox = ix * strideW - padLeft + kx;
                            if ((uint)ox >= (uint)outW) continue;
                            float* dst = output + (((long)b * outH + oy) * outW + ox) * outC;
                            for (int o = 0; o < outC; o++)
                                dst[o] += TensorPrimitives.Dot(src, new ReadOnlySpan<float>(w + (((long)o * kh + ky) * kw + kx) * inC, inC));
                        }
                    }
                }
    }
}

/// <summary>
/// "MaxPoolingWithArgmax2D" (xnn_define_argmax_pooling_2d): non-overlapping max pooling whose second output holds, as
/// int32 bits, the position of each maximum inside its window in XNNPACK's column-major order, kx · filter_height + ky
/// (the first one on ties). SAME padding splits ceil(in / pool) · pool − in like TensorFlow; padded positions never
/// win. Port note: upstream's GPU kernel numbers the window row-major (ky · filter_width + kx), so the index outputs
/// of the two upstream backends differ; each pairs with its own MaxUnpooling2D, and the port keeps both.
/// </summary>
public static unsafe class MediaPipeMaxPoolingKernel
{
    public const string CustomName = "MaxPoolingWithArgmax2D";

    public static TfLiteRegistration Register() => new()
    {
        CustomName = CustomName,
        Init = (c, n, buffer) => MediaPipeOps.PoolParams(buffer),
        Prepare = (c, n) =>
        {
            var p = (TfLitePoolParams)n.UserData!;
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 2);
            var input = GetInput(c, n, 0);
            var value = GetOutput(c, n, 0);
            var index = GetOutput(c, n, 1);
            MediaPipeOps.Check4DFloat(input);
            MediaPipeOps.Check4DFloat(value);
            EnsureEq(index.Dims.Length, 4);
            Ensure(index.Type is TfLiteType.Float32 or TfLiteType.Int32);
            MediaPipeOps.CheckPoolParams(p);
            EnsureMsg(p.Padding is TfLitePadding.Same or TfLitePadding.Valid, $"invalid padding mode ({(int)p.Padding})");
            int outH = p.Padding == TfLitePadding.Same ? (input.Dims[1] + p.StrideHeight - 1) / p.StrideHeight : input.Dims[1] / p.StrideHeight;
            int outW = p.Padding == TfLitePadding.Same ? (input.Dims[2] + p.StrideWidth - 1) / p.StrideWidth : input.Dims[2] / p.StrideWidth;
            int[] shape = [input.Dims[0], outH, outW, input.Dims[3]];
            for (int i = 0; i < 4; i++)
            {
                EnsureMsg(value.Dims[i] == shape[i], "MaxPoolingWithArgmax2D: unexpected output shape.");
                EnsureMsg(index.Dims[i] == shape[i], "MaxPoolingWithArgmax2D: unexpected index shape.");
            }
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var p = (TfLitePoolParams)n.UserData!;
            var input = GetInput(c, n, 0);
            var value = GetOutput(c, n, 0);
            var index = GetOutput(c, n, 1);
            int inH = input.Dims[1], inW = input.Dims[2], ch = input.Dims[3], outH = value.Dims[1], outW = value.Dims[2];
            int ph = p.FilterHeight, pw = p.FilterWidth;
            int padTop = p.Padding == TfLitePadding.Same ? Math.Max(0, outH * ph - inH) / 2 : 0;
            int padLeft = p.Padding == TfLitePadding.Same ? Math.Max(0, outW * pw - inW) / 2 : 0;
            float* x = (float*)input.Data, o = (float*)value.Data;
            int* idx = (int*)index.Data;
            for (int b = 0; b < input.Dims[0]; b++)
                for (int oy = 0; oy < outH; oy++)
                    for (int ox = 0; ox < outW; ox++)
                    {
                        long dst = (((long)b * outH + oy) * outW + ox) * ch;
                        for (int cc = 0; cc < ch; cc++)
                        {
                            // xnn_f32_argmaxpool_ukernel_9p8x__sse2_c4 under DAZ: the first tap, then per tap
                            // m = cmpgt(v, max) and max = maxps(v, max), both reading subnormals as zeros of their sign
                            // (so a subnormal maximum comes out as ±0).
                            float best = float.NegativeInfinity;
                            int bestK = -1;
                            for (int kx = 0; kx < pw; kx++)
                            {
                                int ix = ox * pw - padLeft + kx;
                                if ((uint)ix >= (uint)inW) continue;
                                for (int ky = 0; ky < ph; ky++)
                                {
                                    int iy = oy * ph - padTop + ky;
                                    if ((uint)iy >= (uint)inH) continue;
                                    float v = x[(((long)b * inH + iy) * inW + ix) * ch + cc];
                                    if (bestK < 0) { best = v; bestK = kx * ph + ky; continue; }
                                    float dv = XnnDenormals.Daz(v), db = XnnDenormals.Daz(best);
                                    if (dv > db) { best = dv; bestK = kx * ph + ky; }
                                    else best = db;
                                }
                            }
                            // The kernel always compares 9 taps per pass (missing ones repeat the first, padded ones a
                            // valid pixel), so every maximum goes through maxps at least once.
                            o[dst + cc] = XnnDenormals.Daz(best);
                            idx[dst + cc] = bestK;
                        }
                    }
            return TfLiteStatus.Ok;
        },
    };
}

/// <summary>
/// "MaxUnpooling2D" with MediaPipe semantics (xnn_define_unpooling_2d, VALID only): each input value goes to the
/// position of its window that the index (int32 bits, column-major as MaxPoolingWithArgmax2D writes them) names; the
/// rest is zero.
/// </summary>
public static unsafe class MediaPipeUnpoolingKernel
{
    public const string CustomName = "MaxUnpooling2D";

    public static TfLiteRegistration Register() => new()
    {
        CustomName = CustomName,
        Init = (c, n, buffer) => MediaPipeOps.PoolParams(buffer),
        Prepare = (c, n) =>
        {
            var p = (TfLitePoolParams)n.UserData!;
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var index = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            MediaPipeOps.Check4DFloat(input);
            MediaPipeOps.Check4DFloat(output);
            EnsureEq(index.Dims.Length, 4);
            Ensure(index.Type is TfLiteType.Float32 or TfLiteType.Int32);
            for (int i = 0; i < 4; i++) EnsureMsg(index.Dims[i] == input.Dims[i], "MaxUnpooling2D: index shape must match the input.");
            MediaPipeOps.CheckPoolParams(p);
            EnsureMsg(p.Padding == TfLitePadding.Valid, $"invalid padding mode ({(int)p.Padding})");
            EnsureEq(output.Dims[0], input.Dims[0]);
            EnsureEq(output.Dims[3], input.Dims[3]);
            EnsureMsg(output.Dims[1] >= input.Dims[1] * p.StrideHeight && output.Dims[2] >= input.Dims[2] * p.StrideWidth,
                "MaxUnpooling2D: output smaller than the unpooled input.");
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var p = (TfLitePoolParams)n.UserData!;
            var input = GetInput(c, n, 0);
            var index = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            int inH = input.Dims[1], inW = input.Dims[2], ch = input.Dims[3], outH = output.Dims[1], outW = output.Dims[2];
            int ph = p.FilterHeight, pw = p.FilterWidth;
            float* x = (float*)input.Data, o = (float*)output.Data;
            int* idx = (int*)index.Data;
            new Span<float>(o, checked((int)output.NumElements)).Clear();
            for (int b = 0; b < input.Dims[0]; b++)
                for (int iy = 0; iy < inH; iy++)
                    for (int ix = 0; ix < inW; ix++)
                    {
                        long src = (((long)b * inH + iy) * inW + ix) * ch;
                        for (int cc = 0; cc < ch; cc++)
                        {
                            int k = idx[src + cc];
                            // Port note: XNNPACK does not check the index; the port drops one outside the window.
                            if ((uint)k >= (uint)(ph * pw)) continue;
                            int oy = iy * ph + k % ph, ox = ix * pw + k / ph;
                            o[(((long)b * outH + oy) * outW + ox) * ch + cc] = x[src + cc];
                        }
                    }
            return TfLiteStatus.Ok;
        },
    };
}
