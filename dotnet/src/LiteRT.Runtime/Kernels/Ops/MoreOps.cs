// Ports of tflite/kernels/{transpose_conv,space_to_depth,depth_to_space,space_to_batch_nd,
// batch_to_space_nd,gather_nd,scatter_nd,one_hot,cumsum,topk_v2,where,reverse,
// dynamic_update_slice,embedding_lookup,add_n,broadcast_args,local_response_norm,atan2,
// matrix_diag,matrix_set_diag,reverse_sequence,segment_sum,unsorted_segment,bucketize}.cc.
using System.Numerics;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

/// <summary>Shared "output shape known at Prepare if inputs are constant, else dynamic" plumbing.</summary>
internal static class DynamicShape
{
    public static TfLiteStatus Prepare(TfLiteContext c, TfLiteTensor output, bool shapeInputsConstant, Func<int[]> shape)
    {
        if (shapeInputsConstant) return c.ResizeTensor(output, shape());
        SetTensorToDynamic(output);
        return TfLiteStatus.Ok;
    }

    public static TfLiteStatus EvalResize(TfLiteContext c, TfLiteTensor output, Func<int[]> shape) =>
        IsDynamicTensor(output) ? c.ResizeTensor(output, shape()) : TfLiteStatus.Ok;

    public static bool AllConstant(params TfLiteTensor?[] ts)
    {
        foreach (var t in ts) if (t != null && !IsConstantOrPersistentTensor(t)) return false;
        return true;
    }
}

// ------------------------------------------------------------------- TRANSPOSE_CONV (float)
public static unsafe partial class TransposeConvKernel
{
    private sealed class OpData
    {
        public TfLitePaddingValues Padding;
        public int[]? Mult, Shift;
        /// <summary>Default mode: XNNPACK's qs8-qc8w deconvolution fp32 requantization scales (null: exact mode).</summary>
        public float[]? Fp32Scales;
        public int ActMin, ActMax;
        public int[] Scratch = [];
        // optimized_ops::TransposeConvV2: HWOI weights packed as an [fh*fw*oc, ic] GEMM operand, col2im scratch.
        public Internal.Optimized.PackedMatrix? Packed;
        public nint PackedSource;
        public ScratchBuffer Col, Hwoi;
        // int8 path: HWOI int8 weights for GemmInt8, effective bias ((input_offset − 128) · Σ_ic w), int32 col.
        public Internal.Optimized.PackedInt8Matrix? PackedI8;
        public ScratchBuffer EffBias, ColI32;
        // Hybrid (float input, int8 filter): per-channel filter scales, quantized input images, int32 accumulators.
        public float[]? HybridScales;
        /// <summary>Default mode, delegated node: XNNPACK's qd8-f32-qc8w deconvolution; else transpose_conv.cc EvalHybrid.</summary>
        public bool XnnHybrid;
        public ScratchBuffer HybridInput, HybridAcc;
        /// <summary>The integer paths' subconvolutions (TransposeConvSubConv.cs).</summary>
        public SubConvPlan? SubConv;
        public ScratchBuffer SubConvInput;
        /// <summary>Default mode, delegated float node: XNNPACK's f32 deconvolution (TransposeConvXnnF32.cs).</summary>
        public bool XnnFloat;
        public XnnF32Plan? XnnF32;
        public void Dispose()
        {
            XnnF32?.Dispose();
            SubConv?.Dispose();
            SubConvInput.Free();
            HybridInput.Free();
            HybridAcc.Free();
            PackedI8?.Dispose();
            EffBias.Free();
            ColI32.Free();
            Packed?.Dispose();
            Col.Free();
            Hwoi.Free();
        }
    }

    private static int[] OutShape(TfLiteTensor shapeT) => ShapeHelpers.ReadInts(shapeT);

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new OpData(),
        Free = (c, d) => (d as OpData)?.Dispose(),
        Prepare = (c, n) =>
        {
            bool hasBias = n.Inputs.Length == 4 && n.Inputs[3] >= 0;
            Ensure(n.Inputs.Length == 3 || n.Inputs.Length == 4);
            EnsureEq(NumOutputs(n), 1);
            var outShape = GetInput(c, n, 0);
            var weights = GetInput(c, n, 1);
            var input = GetInput(c, n, 2);
            var output = GetOutput(c, n, 0);
            EnsureEq(NumDimensions(outShape), 1);
            EnsureEq(NumDimensions(input), 4);
            EnsureEq(NumDimensions(weights), 4);
            Ensure(outShape.Type is TfLiteType.Int32);
            bool int8 = input.Type == TfLiteType.Int8 && weights.Type == TfLiteType.Int8;
            bool hybrid = input.Type == TfLiteType.Float32 && weights.Type == TfLiteType.Int8;
            EnsureMsg(int8 || hybrid || (input.Type == TfLiteType.Float32 && weights.Type == TfLiteType.Float32),
                $"TRANSPOSE_CONV: {input.Type.GetName()} x {weights.Type.GetName()} is not supported yet by the C# port.");
            EnsureEq(input.Dims[3], weights.Dims[3]);
            var biasT = hasBias ? GetInput(c, n, 3) : null;
            if (biasT != null) EnsureEq(biasT.NumElements, (long)weights.Dims[0]);
            if (int8)
            {
                output.Type = TfLiteType.Int8;
                if (biasT != null) { EnsureTypesEq(biasT.Type, TfLiteType.Int32); EnsureEq(biasT.Params.ZeroPoint, 0); }
                var d = (OpData)n.UserData!;
                int oc = weights.Dims[0];
                d.Mult = new int[oc];
                d.Shift = new int[oc];
                var pp = (TfLiteTransposeConvParams)n.BuiltinData!;
                PopulateConvolutionQuantizationParams(input, weights, biasT, output, pp.Activation, out _, out _,
                    out d.ActMin, out d.ActMax, d.Mult, d.Shift, oc);
                // The XNNPACK delegate runs int8 TRANSPOSE_CONV (VisitTransposeConvNode: static output shape, qcint8
                // filter on dimension 0) as xnn_deconvolution2d_nhwc_qs8_qc8w: exact int32 sums requantized in fp32
                // with s_in · s_w[c] / s_out (compute_scale_params, which rejects scales >= 256).
                d.Fp32Scales = null;
                if (!c.CpuBackendContext.ExactRequantization && XnnTakes(pp, outShape, weights, biasT) &&
                    weights.Quantization.Affine is { } wa && (wa.Scale.Length == 1 || wa.QuantizedDimension == 0) &&
                    Array.TrueForAll(wa.ZeroPoint, z => z == 0))
                {
                    var fs = new float[oc];
                    Internal.Optimized.Requantize.Fp32Scales(input, weights, output, 0, fs);
                    if (Array.TrueForAll(fs, v => v < 256.0f)) d.Fp32Scales = fs;
                }
            }
            else if (hybrid)
            {
                // transpose_conv.cc Prepare (hybrid): per-tensor scales are expanded to one per output channel.
                output.Type = TfLiteType.Float32;
                if (biasT != null) EnsureTypesEq(biasT.Type, TfLiteType.Float32);
                var d = (OpData)n.UserData!;
                int oc = weights.Dims[0];
                var wa = weights.Quantization.Affine;
                EnsureMsg(wa != null && (wa.Scale.Length == 1 || wa.Scale.Length == oc), "TRANSPOSE_CONV: hybrid filters need per-tensor or per-channel scales.");
                d.HybridScales = wa!.Scale.Length == oc ? (float[])wa.Scale.Clone() : Enumerable.Repeat(wa.Scale[0], oc).ToArray();
                // The XNNPACK delegate runs it dynamically quantized (VisitTransposeConvNode: a qdint8 value per batch image,
                // a qcint8 filter, then xnn_define_deconvolution_2d), which the default mode reproduces.
                d.XnnHybrid = !c.CpuBackendContext.ExactRequantization && XnnTakes((TfLiteTransposeConvParams)n.BuiltinData!, outShape, weights, biasT) &&
                    Array.TrueForAll(wa.ZeroPoint, z => z == 0) && wa.Scale.Length > 0 && Array.TrueForAll(wa.Scale, v => v > 0 && float.IsNormal(v));
            }
            else
            {
                output.Type = TfLiteType.Float32;
                ((OpData)n.UserData!).XnnFloat = !c.CpuBackendContext.ExactRequantization
                    && XnnTakes((TfLiteTransposeConvParams)n.BuiltinData!, outShape, weights, biasT);
            }
            return DynamicShape.Prepare(c, output, IsConstantOrPersistentTensor(outShape), () => OutShape(outShape));
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteTransposeConvParams)n.BuiltinData!;
            var data = (OpData)n.UserData!;
            var outShape = GetInput(c, n, 0);
            var weights = GetInput(c, n, 1);
            var input = GetInput(c, n, 2);
            bool hasBias = n.Inputs.Length == 4 && n.Inputs[3] >= 0;
            var bias = hasBias ? GetInput(c, n, 3) : null;
            var output = GetOutput(c, n, 0);
            var s = IsDynamicTensor(output) ? c.ResizeTensor(output, OutShape(outShape)) : TfLiteStatus.Ok;
            if (s != TfLiteStatus.Ok) return s;
            int outH = output.Dims[1], outW = output.Dims[2], outC = output.Dims[3];
            int fh = weights.Dims[1], fw = weights.Dims[2], inC = weights.Dims[3];
            data.Padding = PaddingUtil.ComputePaddingHeightWidth(p.StrideHeight, p.StrideWidth, 1, 1, outH, outW, fh, fw,
                p.Padding, out int compH, out int compW);
            EnsureEq(compH, input.Dims[1]);
            EnsureEq(compW, input.Dims[2]);
            if (input.Type == TfLiteType.Int8)
            {
                EvalInt8(c, data, input, weights, bias, output, p);
                return TfLiteStatus.Ok;
            }
            if (weights.Type == TfLiteType.Int8)
            {
                EvalHybrid(c, data, input, weights, bias, output, p, n);
                return TfLiteStatus.Ok;
            }
            int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2];
            float* o = (float*)output.Data;
            if (data.XnnFloat)
            {
                XnnActivationRange(n, p.Activation, out float xmin, out float xmax);
                TransposeConvXnnF32(c, data, (float*)input.Data, (float*)weights.Data, bias != null ? (float*)bias.Data : null, o,
                    batches, inH, inW, inC, outH, outW, outC, fh, fw, p, xmin, xmax);
                return TfLiteStatus.Ok;
            }
            CalculateActivationRange(p.Activation, out float min, out float max);
            var epi = new ScatterArgs
            {
                Kind = ScatterEpilogue.Float, FBias = bias != null ? (float*)bias.Data : null, Min = min, Max = max,
            };
            TransposeConvV2(c, data, (float*)input.Data, (float*)weights.Data, IsConstantTensor(weights), o, batches, inH, inW, inC,
                outH, outW, outC, fh, fw, p, epi);
            return TfLiteStatus.Ok;
        },
    };
}

public static unsafe partial class TransposeConvKernel
{
    /// <summary>
    /// Port of optimized_ops::TransposeConvV2 (float): col[in_pixel, (y, x, oc)] = Σ_ic input · W_hwoi, one GEMM
    /// per batch, then Col2im scatter-adds each in-bounds tap into the output.
    /// </summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveOptimization)]
    private static void TransposeConvV2(TfLiteContext c, OpData d, float* input, float* weights, bool constWeights, float* output,
        int batches, int inH, int inW, int inC, int outH, int outW, int outC, int fh, int fw, TfLiteTransposeConvParams p,
        ScatterArgs epi)
    {
        int taps = fh * fw;
        int n = taps * outC;
        d.Packed ??= new Internal.Optimized.PackedMatrix();
        if (d.PackedSource != (nint)weights || !constWeights)
        {
            // OHWI -> HWOI rows of inC values.
            float* hwoi = d.Hwoi.Get<float>((long)n * inC);
            for (int oc = 0; oc < outC; oc++)
                for (int t = 0; t < taps; t++)
                    new ReadOnlySpan<float>(weights + ((long)oc * taps + t) * inC, inC).CopyTo(new Span<float>(hwoi + ((long)t * outC + oc) * inC, inC));
            d.Packed.PackRowMajorNK(hwoi, n, inC, inC);
            d.PackedSource = (nint)weights;
        }
        long rows = (long)inH * inW;
        float* col = d.Col.Get<float>(rows * n);
        SetGeometry(ref epi, d, col, inH, inW, outH, outW, outC, fh, fw, p);
        for (int b = 0; b < batches; b++)
        {
            Internal.Optimized.Gemm.Run((int)rows, n, inC, input + (long)b * rows * inC, inC, d.Packed, col, n, null,
                float.NegativeInfinity, float.PositiveInfinity, c.CpuBackendContext);
            epi.Acc = output + (long)b * outH * outW * outC;
            RunScatter(c.CpuBackendContext, ref epi);
        }
    }

    private static void SetGeometry(ref ScatterArgs a, OpData d, void* col, int inH, int inW, int outH, int outW, int outC, int fh, int fw,
        TfLiteTransposeConvParams p)
    {
        a.Col = col;
        a.InH = inH; a.InW = inW; a.OutH = outH; a.OutW = outW; a.OutC = outC; a.Fh = fh; a.Fw = fw;
        a.Sh = p.StrideHeight; a.Sw = p.StrideWidth; a.PadH = d.Padding.Height; a.PadW = d.Padding.Width;
    }

    /// <summary>
    /// The XNNPACK delegate's conditions for TRANSPOSE_CONV (VisitTransposeConvNode): static output shape and filter, a
    /// static bias if any, a fused activation it can express as an output range, and CalculateTransposeConvPaddings
    /// (VALID: the kernel fits the output; SAME: strides no larger than the kernel).
    /// </summary>
    private static bool XnnTakes(TfLiteTransposeConvParams p, TfLiteTensor outShape, TfLiteTensor weights, TfLiteTensor? bias)
    {
        if (!IsConstantTensor(outShape) || !IsConstantTensor(weights) || (bias != null && !IsConstantTensor(bias))) return false;
        if (p.Activation is not (TfLiteFusedActivation.None or TfLiteFusedActivation.Relu or TfLiteFusedActivation.ReluN1To1
            or TfLiteFusedActivation.Relu6)) return false;
        int[] os = OutShape(outShape);
        if (os.Length != 4 || weights.Dims.Length != 4) return false;
        int kh = weights.Dims[1], kw = weights.Dims[2];
        return p.Padding == TfLitePadding.Valid ? kh <= os[1] && kw <= os[2] : kh >= p.StrideHeight && kw >= p.StrideWidth;
    }

    /// <summary>
    /// Hybrid TRANSPOSE_CONV (float input, int8 filter). Default mode, delegated nodes: XNNPACK's qd8-f32-qc8w
    /// deconvolution: each batch image quantized like xnn_compute_f32_qx8_convert (Qd8.QuantizeImage), exact int32 sums
    /// Σ (q − zp)·w (missing taps read XNNPACK's zero-point buffer: they add nothing), then
    /// fma(float(Σ) · inv_scale, filter_scale[c], bias[c]) clamped to the activation range. Otherwise transpose_conv.cc
    /// EvalHybrid: tensor_utils::AsymmetricQuantizeFloats per batch image (NeonAsymmetricQuantizeFloats on x86:
    /// <see cref="HybridUtil.QuantizeRow(float*, int, byte*, int, bool, out float, out int)"/>) and reference_ops::HybridTransposeConv, which adds every tap
    /// as float((q − offset)·w) · scale[c] · scaling_factor in its loop order before the bias and the clamp.
    /// </summary>
    private static void EvalHybrid(TfLiteContext c, OpData d, TfLiteTensor input, TfLiteTensor weights, TfLiteTensor? bias,
        TfLiteTensor output, TfLiteTransposeConvParams p, TfLiteNode node)
    {
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], inC = input.Dims[3];
        int outC = weights.Dims[0], fh = weights.Dims[1], fw = weights.Dims[2];
        int outH = output.Dims[1], outW = output.Dims[2];
        int imageSize = inH * inW * inC;
        long outImage = (long)outH * outW * outC;
        float* x = (float*)input.Data;
        sbyte* w = (sbyte*)weights.Data;
        float* o = (float*)output.Data;
        float* bd = bias != null ? (float*)bias.Data : null;
        float[] scales = d.HybridScales!;
        float min, max;
        if (d.XnnHybrid) XnnActivationRange(node, p.Activation, out min, out max);
        else CalculateActivationRange(p.Activation, out min, out max);
        byte* q = d.HybridInput.Get<byte>(Math.Max(imageSize, 1));
        if (d.XnnHybrid)
        {
            using var ftz = Internal.Optimized.XnnFpu.Enter(); // XNNPACK's operators run with FTZ + DAZ
            int* acc = d.HybridAcc.Get<int>(Math.Max(outImage, 1));
            fixed (float* sc = scales)
            for (int b = 0; b < batches; b++)
            {
                Qd8.QuantizeImage(x + (long)b * imageSize, imageSize, q, c.CpuBackendContext, out int zp, out float inv);
                int i0 = 0;
                for (; i0 + 32 <= imageSize; i0 += 32) (Vector256.Load(q + i0) ^ Vector256.Create((byte)0x80)).Store(q + i0); // q + 128 -> q
                for (; i0 < imageSize; i0++) q[i0] ^= 0x80;
                var epi = new ScatterArgs
                {
                    Kind = ScatterEpilogue.Qd8, Acc = acc, Out = o + b * outImage, Inv = inv, Scales = sc, FBias = bd, Min = min, Max = max,
                    // XNNPACK's deconvolution: a sub-convolution (stride > 1, stride <= kernel) picks mr by the batch size,
                    // the igemm path by the output pixels.
                    ArmMr4 = Qd8.ArmMr4(Math.Max(p.StrideHeight, p.StrideWidth) > 1 && p.StrideWidth <= fw && p.StrideHeight <= fh
                        ? batches : (long)outH * outW),
                };
                if (ForceReference)
                    TransposeConvInt8Gemm(c, d, (sbyte*)q, w, IsConstantTensor(weights), 1, inH, inW, inC, outH, outW, outC, fh, fw, -zp, p, epi, 0);
                else
                    TransposeConvInt8SubConv(c, d, (sbyte*)q, w, IsConstantTensor(weights), 1, inH, inW, inC, outH, outW, outC, fh, fw, -zp, p,
                        in epi, 0);
            }
            return;
        }
        new Span<float>(o, checked((int)(batches * outImage))).Clear();
        // Default mode on AArch64: upstream's aarch64 build (clang, contraction on) fuses reference_ops::HybridTransposeConv's
        // `out += acc * scale * scaling_factor` into fma(acc * scale, scaling_factor, out); exact mode keeps the x86 build.
        bool fuse = AdvSimd.Arm64.IsSupported && !c.CpuBackendContext.ExactRequantization;
        for (int b = 0; b < batches; b++)
        {
            HybridUtil.QuantizeRow(x + (long)b * imageSize, imageSize, q, imageSize, asymmetric: true, out float sf, out int offset);
            float* ob = o + b * outImage;
            for (int iy = 0; iy < inH; iy++)
                for (int ix = 0; ix < inW; ix++)
                    for (int ic = 0; ic < inC; ic++)
                    {
                        int ox0 = ix * p.StrideWidth - d.Padding.Width, oy0 = iy * p.StrideHeight - d.Padding.Height;
                        int iv = (sbyte)(q[((long)iy * inW + ix) * inC + ic] ^ 0x80) - offset;
                        for (int ky = 0; ky < fh; ky++)
                            for (int kx = 0; kx < fw; kx++)
                            {
                                int oy = oy0 + ky, ox = ox0 + kx;
                                if ((uint)ox >= (uint)outW || (uint)oy >= (uint)outH) continue;
                                float* dst = ob + ((long)oy * outW + ox) * outC;
                                for (int oc = 0; oc < outC; oc++)
                                {
                                    int a = iv * w[(((long)oc * fh + ky) * fw + kx) * inC + ic];
                                    dst[oc] = fuse ? MathF.FusedMultiplyAdd(a * scales[oc], sf, dst[oc]) : dst[oc] + a * scales[oc] * sf;
                                }
                            }
                    }
        }
        long total = batches * outImage;
        for (long i = 0; i < total; i++)
        {
            float v = o[i];
            if (bd != null) v += bd[i % outC];
            o[i] = ActivationFunctionWithMinMax(v, min, max);
        }
    }

    /// <summary>out[p, c] = clamp(fma(float(acc[p, c]) · inv, scale[c], bias[c] or 0)), the qd8-f32-qc8w epilogue (mul + add without AVX2, Qd8.Epilogue).</summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveOptimization)]
    private static void Qd8Epilogue(int* acc, float* o, int pixels, int outC, float inv, float* scale, float* bias, float min, float max,
        bool armMr4)
    {
        var vinv = Vector512.Create(inv);
        var vmin = Vector512.Create(min);
        var vmax = Vector512.Create(max);
        bool v512 = Simd512.IsSupported;
        for (int px = 0; px < pixels; px++)
        {
            int* a = acc + (long)px * outC;
            float* d = o + (long)px * outC;
            int ch = 0;
            if (v512)
                for (; ch + 16 <= outC; ch += 16)
                {
                    var v = Vector512.FusedMultiplyAdd(Vector512.ConvertToSingle(Vector512.Load(a + ch)) * vinv, Vector512.Load(scale + ch),
                        bias != null ? Vector512.Load(bias + ch) : Vector512<float>.Zero);
                    Vector512.Min(Vector512.Max(v, vmin), vmax).Store(d + ch);
                }
            for (; ch < outC; ch++)
            {
                float v = Qd8.Epilogue((float)a[ch], inv, scale[ch], bias != null ? bias[ch] : 0f, armMr4);
                d[ch] = MathF.Min(MathF.Max(v, min), max);
            }
        }
    }

    /// <summary>reference_integer_ops::TransposeConv (int8, per-channel): int32 scatter, then requantize.</summary>
    /// <summary>Tests: run the reference int8 scatter instead of the GEMM path.</summary>
    [ThreadStatic] internal static bool ForceReference;

    /// <summary>
    /// The input-pixel GEMM path (int8 with AMX at one thread, and the hybrid XNNPACK-style kernel under
    /// ForceReference; see TransposeConvSubConv.cs for the default): int8 TransposeConvV2 (optimized_integer_ops): per-pixel tap sums Σ_ic (x + input_offset)·w from
    /// <see cref="Internal.Optimized.GemmInt8"/> (exact int32), scatter-added (integer addition: any order gives
    /// the reference int32 accumulator bit for bit).
    /// </summary>
    private static void TransposeConvInt8Gemm(TfLiteContext c, OpData d, sbyte* x, sbyte* w, bool constWeights, int batches,
        int inH, int inW, int inC, int outH, int outW, int outC, int fh, int fw, int inOff, TfLiteTransposeConvParams p,
        ScatterArgs epi, long outImageBytes)
    {
        int taps = fh * fw, n = taps * outC;
        d.PackedI8 ??= new Internal.Optimized.PackedInt8Matrix();
        int* eb = d.EffBias.Get<int>(n);
        if (d.PackedSource != (nint)w || !constWeights)
        {
            sbyte* hwoi = d.Hwoi.Get<sbyte>((long)n * inC);
            for (int oc = 0; oc < outC; oc++)
                for (int t = 0; t < taps; t++)
                    new ReadOnlySpan<sbyte>(w + ((long)oc * taps + t) * inC, inC).CopyTo(new Span<sbyte>(hwoi + ((long)t * outC + oc) * inC, inC));
            d.PackedI8.Pack(hwoi, n, inC, inC);
            d.PackedSource = (nint)w;
        }
        for (int j = 0; j < n; j++) eb[j] = unchecked((inOff - 128) * d.PackedI8.RowSums[j]);
        long rows = (long)inH * inW;
        int* col = d.ColI32.Get<int>(rows * n);
        SetGeometry(ref epi, d, col, inH, inW, outH, outW, outC, fh, fw, p);
        byte* out0 = (byte*)epi.Out;
        for (int b = 0; b < batches; b++)
        {
            var a = new Internal.Optimized.FlipA { Src = x + b * rows * inC, LdSrc = inC, K = inC, Kp = d.PackedI8.Kp, Xor = 0x80 };
            var gemmEpi = new Internal.Optimized.RawInt32Epilogue
            {
                Output = Internal.Optimized.RawInt32Epilogue.Kind.Int32, EffectiveBias = eb, RowCoef = 0, C = col, Ldc = n,
            };
            Internal.Optimized.GemmInt8.Run(checked((int)rows), n, in a, d.PackedI8, in gemmEpi, c.CpuBackendContext);
            epi.Out = out0 + b * outImageBytes;
            RunScatter(c.CpuBackendContext, ref epi);
        }
    }

    private static void EvalInt8(TfLiteContext c, OpData d, TfLiteTensor input, TfLiteTensor weights, TfLiteTensor? bias, TfLiteTensor output,
        TfLiteTransposeConvParams p)
    {
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], inC = input.Dims[3];
        int outC = weights.Dims[0], fh = weights.Dims[1], fw = weights.Dims[2];
        int outH = output.Dims[1], outW = output.Dims[2];
        long total = output.NumElements;
        long outImage = (long)outH * outW * outC;
        int inOff = -input.Params.ZeroPoint, outOff = output.Params.ZeroPoint;
        sbyte* x = (sbyte*)input.Data;
        sbyte* w = (sbyte*)weights.Data;
        // optimized_ops::Quantize: upstream's x86 builds run its NEON path (NEON_2_SSE) for the first outC / 8 · 8
        // channels, the scalar MultiplyByQuantizedMultiplier for the rest.
        fixed (int* mult = d.Mult, shift = d.Shift)
        fixed (float* fs = d.Fp32Scales)
        {
            var epi = new ScatterArgs
            {
                Kind = d.Fp32Scales != null ? ScatterEpilogue.Int8Fp32 : ScatterEpilogue.Int8Fixed,
                Out = output.Data, IBias = bias != null ? (int*)bias.Data : null, OutOff = outOff, ActMin = d.ActMin, ActMax = d.ActMax,
                Scales = fs, Mult = mult, Shift = shift, NeonChannels = outC / 8 * 8,
            };
            // Port note: with AMX at one thread the input-pixel GEMM (K = input channels, N = taps x output channels: wide
            // AMX tiles) plus the scatter is faster for int8 than the subconvolutions (N = output channels per phase):
            // [1,32,32,64] -> 32, 3x3 stride 2: 185 vs 202 us; elsewhere the subconvolutions win (no AMX: 229 -> 222 us
            // at T=1, 70 -> 60 at T=4; AMX T=4: 65 -> 60).
            if (!ForceReference && Internal.Optimized.AmxInt8.IsSupported && c.CpuBackendContext.EffectiveNumThreads == 1)
            {
                epi.Acc = d.HybridAcc.Get<int>(Math.Max(outImage, 1));
                TransposeConvInt8Gemm(c, d, x, w, IsConstantTensor(weights), batches, inH, inW, inC, outH, outW, outC, fh, fw, inOff, p,
                    epi, outImage);
                return;
            }
            if (!ForceReference)
            {
                TransposeConvInt8SubConv(c, d, x, w, IsConstantTensor(weights), batches, inH, inW, inC, outH, outW, outC, fh, fw, inOff, p,
                    in epi, outImage);
                return;
            }
            // reference_integer_ops::TransposeConv (int8, per-channel): int32 scatter, then requantize.
            if (d.Scratch.Length < total) d.Scratch = new int[total];
            var scratch = d.Scratch.AsSpan(0, (int)total);
            scratch.Clear();
            for (int b = 0; b < batches; b++)
                for (int iy = 0; iy < inH; iy++)
                    for (int ix = 0; ix < inW; ix++)
                        for (int ic = 0; ic < inC; ic++)
                        {
                            int oy0 = iy * p.StrideHeight - d.Padding.Height, ox0 = ix * p.StrideWidth - d.Padding.Width;
                            int iv = x[(((long)b * inH + iy) * inW + ix) * inC + ic] + inOff;
                            for (int ky = 0; ky < fh; ky++)
                            {
                                int oy = oy0 + ky;
                                if ((uint)oy >= (uint)outH) continue;
                                for (int kx = 0; kx < fw; kx++)
                                {
                                    int ox = ox0 + kx;
                                    if ((uint)ox >= (uint)outW) continue;
                                    long ob = (((long)b * outH + oy) * outW + ox) * outC;
                                    for (int oc = 0; oc < outC; oc++)
                                        scratch[(int)(ob + oc)] += iv * w[(((long)oc * fh + ky) * fw + kx) * inC + ic];
                                }
                            }
                        }
            epi.OutC = outC;
            epi.ScalarOnly = true;
            fixed (int* sp = scratch)
            {
                epi.Acc = sp;
                EpilogueRows(in epi, 0, checked((int)(total / outC)));
            }
        }
    }
}

// ------------------------------------------------------------------- SPACE_TO_DEPTH / DEPTH_TO_SPACE
public static unsafe class SpaceDepthKernels
{
    public static TfLiteRegistration RegisterSpaceToDepth() => new()
    {
        Prepare = (c, n) =>
        {
            int bs = ((TfLiteSpaceToDepthParams)n.BuiltinData!).BlockSize;
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            EnsureEq(NumDimensions(input), 4);
            Ensure(bs > 0);
            EnsureEq(input.Dims[1] % bs, 0);
            EnsureEq(input.Dims[2] % bs, 0);
            output.Type = input.Type;
            return c.ResizeTensor(output, [input.Dims[0], input.Dims[1] / bs, input.Dims[2] / bs, input.Dims[3] * bs * bs]);
        },
        Invoke = (c, n) =>
        {
            int bs = ((TfLiteSpaceToDepthParams)n.BuiltinData!).BlockSize;
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            int es = ShapeHelpers.ElementSize(input);
            int B = input.Dims[0], H = input.Dims[1], W = input.Dims[2], C = input.Dims[3];
            long chunk = (long)C * es;
            for (int b = 0; b < B; b++)
                for (int h = 0; h < H; h++)
                    for (int w = 0; w < W; w++)
                    {
                        int oh = h / bs, ow = w / bs, off = ((h % bs) * bs + (w % bs)) * C;
                        long dst = ((((long)b * (H / bs) + oh) * (W / bs) + ow) * (C * bs * bs) + off) * es;
                        Buffer.MemoryCopy(input.Data + (((long)b * H + h) * W + w) * chunk, output.Data + dst, chunk, chunk);
                    }
            return TfLiteStatus.Ok;
        },
    };

    public static TfLiteRegistration RegisterDepthToSpace() => new()
    {
        Prepare = (c, n) =>
        {
            int bs = ((TfLiteDepthToSpaceParams)n.BuiltinData!).BlockSize;
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            EnsureEq(NumDimensions(input), 4);
            Ensure(bs > 0);
            EnsureEq(input.Dims[3] % (bs * bs), 0);
            output.Type = input.Type;
            return c.ResizeTensor(output, [input.Dims[0], input.Dims[1] * bs, input.Dims[2] * bs, input.Dims[3] / (bs * bs)]);
        },
        Invoke = (c, n) =>
        {
            int bs = ((TfLiteDepthToSpaceParams)n.BuiltinData!).BlockSize;
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            int es = ShapeHelpers.ElementSize(input);
            int B = output.Dims[0], OH = output.Dims[1], OW = output.Dims[2], OC = output.Dims[3];
            int IH = input.Dims[1], IW = input.Dims[2], IC = input.Dims[3];
            long chunk = (long)OC * es;
            for (int b = 0; b < B; b++)
                for (int oh = 0; oh < OH; oh++)
                    for (int ow = 0; ow < OW; ow++)
                    {
                        int ih = oh / bs, iw = ow / bs, off = ((oh % bs) * bs + (ow % bs)) * OC;
                        long src = ((((long)b * IH + ih) * IW + iw) * IC + off) * es;
                        Buffer.MemoryCopy(input.Data + src, output.Data + (((long)b * OH + oh) * OW + ow) * chunk, chunk, chunk);
                    }
            return TfLiteStatus.Ok;
        },
    };
}

// ------------------------------------------------------------------- SPACE_TO_BATCH_ND / BATCH_TO_SPACE_ND
public static unsafe class SpaceBatchKernels
{
    // Port note: upstream supports 3-D (extended to 4-D) and 4-D inputs; same here.
    private static int[] SpaceToBatchShape(TfLiteTensor input, ReadOnlySpan<int> block, ReadOnlySpan<int> pads)
    {
        int rank = input.Dims.Length;
        Ensure(rank == 3 || rank == 4);
        int spatial = block.Length;
        EnsureEq(spatial, rank - 2);
        var shape = CopyDims(input);
        int outBatch = input.Dims[0];
        for (int i = 0; i < spatial; i++)
        {
            int padded = input.Dims[i + 1] + pads[2 * i] + pads[2 * i + 1];
            EnsureEq(padded % block[i], 0);
            shape[i + 1] = padded / block[i];
            outBatch *= block[i];
        }
        shape[0] = outBatch;
        return shape;
    }

    private static int[] BatchToSpaceShape(TfLiteTensor input, ReadOnlySpan<int> block, ReadOnlySpan<int> crops)
    {
        int rank = input.Dims.Length;
        Ensure(rank == 3 || rank == 4);
        int spatial = block.Length;
        EnsureEq(spatial, rank - 2);
        var shape = CopyDims(input);
        int prod = 1;
        for (int i = 0; i < spatial; i++)
        {
            prod *= block[i];
            shape[i + 1] = input.Dims[i + 1] * block[i] - crops[2 * i] - crops[2 * i + 1];
            Ensure(shape[i + 1] >= 0);
        }
        EnsureEq(input.Dims[0] % prod, 0);
        shape[0] = input.Dims[0] / prod;
        return shape;
    }

    public static TfLiteRegistration RegisterSpaceToBatch() => new()
    {
        Prepare = (c, n) =>
        {
            var input = GetInput(c, n, 0); var block = GetInput(c, n, 1); var pads = GetInput(c, n, 2);
            var output = GetOutput(c, n, 0);
            output.Type = input.Type;
            return DynamicShape.Prepare(c, output, DynamicShape.AllConstant(block, pads),
                () => SpaceToBatchShape(input, ShapeHelpers.ReadInts(block), ShapeHelpers.ReadInts(pads)));
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0); var blockT = GetInput(c, n, 1); var padsT = GetInput(c, n, 2);
            var output = GetOutput(c, n, 0);
            Span<int> block = ShapeHelpers.ReadInts(blockT, stackalloc int[8]);
            Span<int> pads = ShapeHelpers.ReadInts(padsT, stackalloc int[16]);
            var s = IsDynamicTensor(output) ? c.ResizeTensor(output, SpaceToBatchShape(input, block, pads)) : TfLiteStatus.Ok;
            if (s != TfLiteStatus.Ok) return s;
            int es = ShapeHelpers.ElementSize(input);
            bool r3 = input.Dims.Length == 3;
            int inB = input.Dims[0], inH = input.Dims[1], inW = r3 ? 1 : input.Dims[2], depth = input.Dims[^1];
            int bh = block[0], bw = r3 ? 1 : block[1];
            int padTop = pads[0], padLeft = r3 ? 0 : pads[2];
            int outB = output.Dims[0], outH = output.Dims[1], outW = r3 ? 1 : output.Dims[2];
            long chunk = (long)depth * es;
            // Pad value: zero point for quantized, else 0 (reference_ops::SpaceToBatchND).
            byte padByte = input.Type is TfLiteType.Int8 or TfLiteType.UInt8 ? (byte)output.Params.ZeroPoint : (byte)0;
            for (int ob = 0; ob < outB; ob++)
            {
                int ib = ob % inB;
                int sh = (ob / inB) / bw, sw = (ob / inB) % bw;
                for (int oh = 0; oh < outH; oh++)
                    for (int ow = 0; ow < outW; ow++)
                    {
                        byte* dst = output.Data + (((long)ob * outH + oh) * outW + ow) * chunk;
                        int ih = oh * bh + sh - padTop, iw = ow * bw + sw - padLeft;
                        if ((uint)ih < (uint)inH && (uint)iw < (uint)inW)
                            Buffer.MemoryCopy(input.Data + (((long)ib * inH + ih) * inW + iw) * chunk, dst, chunk, chunk);
                        else
                            new Span<byte>(dst, (int)chunk).Fill(padByte);
                    }
            }
            return TfLiteStatus.Ok;
        },
    };

    public static TfLiteRegistration RegisterBatchToSpace() => new()
    {
        Prepare = (c, n) =>
        {
            var input = GetInput(c, n, 0); var block = GetInput(c, n, 1); var crops = GetInput(c, n, 2);
            var output = GetOutput(c, n, 0);
            output.Type = input.Type;
            return DynamicShape.Prepare(c, output, DynamicShape.AllConstant(block, crops),
                () => BatchToSpaceShape(input, ShapeHelpers.ReadInts(block), ShapeHelpers.ReadInts(crops)));
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0); var blockT = GetInput(c, n, 1); var cropsT = GetInput(c, n, 2);
            var output = GetOutput(c, n, 0);
            Span<int> block = ShapeHelpers.ReadInts(blockT, stackalloc int[8]);
            Span<int> crops = ShapeHelpers.ReadInts(cropsT, stackalloc int[16]);
            var s = IsDynamicTensor(output) ? c.ResizeTensor(output, BatchToSpaceShape(input, block, crops)) : TfLiteStatus.Ok;
            if (s != TfLiteStatus.Ok) return s;
            int es = ShapeHelpers.ElementSize(input);
            bool r3 = input.Dims.Length == 3;
            int inB = input.Dims[0], inH = input.Dims[1], inW = r3 ? 1 : input.Dims[2], depth = input.Dims[^1];
            int bh = block[0], bw = r3 ? 1 : block[1];
            int cropTop = crops[0], cropLeft = r3 ? 0 : crops[2];
            int outB = output.Dims[0], outH = output.Dims[1], outW = r3 ? 1 : output.Dims[2];
            long chunk = (long)depth * es;
            for (int ib = 0; ib < inB; ib++)
            {
                int ob = ib % outB;
                int sh = (ib / outB) / bw, sw = (ib / outB) % bw;
                for (int ih = 0; ih < inH; ih++)
                {
                    int oh = ih * bh + sh - cropTop;
                    if ((uint)oh >= (uint)outH) continue;
                    for (int iw = 0; iw < inW; iw++)
                    {
                        int ow = iw * bw + sw - cropLeft;
                        if ((uint)ow >= (uint)outW) continue;
                        Buffer.MemoryCopy(input.Data + (((long)ib * inH + ih) * inW + iw) * chunk,
                            output.Data + (((long)ob * outH + oh) * outW + ow) * chunk, chunk, chunk);
                    }
                }
            }
            return TfLiteStatus.Ok;
        },
    };
}

// ------------------------------------------------------------------- GATHER_ND / SCATTER_ND
public static unsafe class GatherScatterNdKernels
{
    private static int[] GatherNdShape(TfLiteTensor p, TfLiteTensor idx)
    {
        int ir = idx.Dims.Length;
        Ensure(ir >= 1);
        int k = idx.Dims[^1];
        EnsureMsg(k <= p.Dims.Length, "Index innermost dimension length must be <= params rank.");
        var shape = new List<int>();
        for (int i = 0; i < ir - 1; i++) shape.Add(idx.Dims[i]);
        for (int i = k; i < p.Dims.Length; i++) shape.Add(p.Dims[i]);
        return shape.ToArray();
    }

    public static TfLiteRegistration RegisterGatherNd() => new()
    {
        Prepare = (c, n) =>
        {
            var p = GetInput(c, n, 0); var idx = GetInput(c, n, 1); var output = GetOutput(c, n, 0);
            Ensure(idx.Type is TfLiteType.Int32 or TfLiteType.Int64 or TfLiteType.Int16);
            output.Type = p.Type;
            return c.ResizeTensor(output, GatherNdShape(p, idx));
        },
        Invoke = (c, n) => StringOps.Dispatch(c, n, EvalGatherNd),
    };

    private static TfLiteStatus EvalGatherNd(TfLiteContext c, TfLiteNode n)
    {
        {
            var p = GetInput(c, n, 0); var idx = GetInput(c, n, 1); var output = GetOutput(c, n, 0);
            int es = ShapeHelpers.ElementSize(p);
            int k = idx.Dims[^1];
            long nIdx = idx.NumElements / Math.Max(k, 1);
            long slice = 1;
            for (int i = k; i < p.Dims.Length; i++) slice *= p.Dims[i];
            Span<long> strides = stackalloc long[Math.Max(p.Dims.Length, 1)];
            long st = 1;
            for (int d = p.Dims.Length - 1; d >= 0; d--) { strides[d] = st; st *= p.Dims[d]; }
            for (long i = 0; i < nIdx; i++)
            {
                long off = 0;
                for (int j = 0; j < k; j++)
                {
                    long v = idx.Type == TfLiteType.Int32 ? ((int*)idx.Data)[i * k + j]
                           : idx.Type == TfLiteType.Int64 ? ((long*)idx.Data)[i * k + j] : ((short*)idx.Data)[i * k + j];
                    EnsureMsg(v >= 0 && v < p.Dims[j], "gather_nd index out of bounds");
                    off += v * strides[j];
                }
                Buffer.MemoryCopy(p.Data + off * es, output.Data + i * slice * es, slice * es, slice * es);
            }
            return TfLiteStatus.Ok;
        }
    }

    public static TfLiteRegistration RegisterScatterNd() => new()
    {
        Prepare = (c, n) =>
        {
            var idx = GetInput(c, n, 0); var upd = GetInput(c, n, 1); var shape = GetInput(c, n, 2);
            var output = GetOutput(c, n, 0);
            Ensure(idx.Type is TfLiteType.Int32);
            output.Type = upd.Type;
            return DynamicShape.Prepare(c, output, IsConstantOrPersistentTensor(shape), () => ShapeHelpers.ReadInts(shape));
        },
        Invoke = (c, n) =>
        {
            var idx = GetInput(c, n, 0); var upd = GetInput(c, n, 1); var shapeT = GetInput(c, n, 2);
            var output = GetOutput(c, n, 0);
            var s = IsDynamicTensor(output) ? c.ResizeTensor(output, ShapeHelpers.ReadInts(shapeT)) : TfLiteStatus.Ok;
            if (s != TfLiteStatus.Ok) return s;
            int k = idx.Dims[^1];
            long nIdx = idx.NumElements / Math.Max(k, 1);
            long slice = 1;
            for (int i = k; i < output.Dims.Length; i++) slice *= output.Dims[i];
            long[] strides = ShapeHelpers.Strides(output.Dims);
            output.AsBytes().Clear();
            void Run<T>() where T : unmanaged, INumber<T>
            {
                T* o = (T*)output.Data; T* u = (T*)upd.Data;
                for (long i = 0; i < nIdx; i++)
                {
                    long off = 0;
                    for (int j = 0; j < k; j++)
                    {
                        int v = ((int*)idx.Data)[i * k + j];
                        EnsureMsg(v >= 0 && v < output.Dims[j], "scatter_nd index out of bounds");
                        off += v * strides[j];
                    }
                    for (long e = 0; e < slice; e++) o[off + e] += u[i * slice + e];
                }
            }
            switch (output.Type)
            {
                case TfLiteType.Float32: Run<float>(); break;
                case TfLiteType.Int32: Run<int>(); break;
                case TfLiteType.Int64: Run<long>(); break;
                case TfLiteType.Int8: Run<sbyte>(); break;
                case TfLiteType.UInt8: Run<byte>(); break;
                case TfLiteType.Bool: Run<byte>(); for (long i = 0; i < output.NumElements; i++) if (output.Data[i] != 0) output.Data[i] = 1; break;
                default: return UnsupportedType(output.Type, "SCATTER_ND");
            }
            return TfLiteStatus.Ok;
        },
    };
}

// ------------------------------------------------------------------- ONE_HOT
public static unsafe class OneHotKernel
{
    private static int[] Shape(TfLiteTensor indices, TfLiteTensor depth, int axisParam)
    {
        int d = (int)ShapeHelpers.ReadScalarInt(depth);
        EnsureMsg(d >= 0, "Depth must be non-negative.");
        int rank = indices.Dims.Length + 1;
        int axis = axisParam == -1 ? rank - 1 : axisParam;
        Ensure(axis >= 0 && axis < rank);
        var shape = new int[rank];
        for (int i = 0, j = 0; i < rank; i++) shape[i] = i == axis ? d : indices.Dims[j++];
        return shape;
    }

    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 4);
            var indices = GetInput(c, n, 0); var depth = GetInput(c, n, 1);
            var on = GetInput(c, n, 2); var off = GetInput(c, n, 3);
            var output = GetOutput(c, n, 0);
            Ensure(indices.Type is TfLiteType.Int32 or TfLiteType.Int64);
            EnsureTypesEq(on.Type, off.Type);
            output.Type = on.Type;
            int axis = ((TfLiteOneHotParams)n.BuiltinData!).Axis;
            return DynamicShape.Prepare(c, output, IsConstantOrPersistentTensor(depth), () => Shape(indices, depth, axis));
        },
        Invoke = (c, n) =>
        {
            var indices = GetInput(c, n, 0); var depth = GetInput(c, n, 1);
            var on = GetInput(c, n, 2); var off = GetInput(c, n, 3);
            var output = GetOutput(c, n, 0);
            int axisP = ((TfLiteOneHotParams)n.BuiltinData!).Axis;
            var s = IsDynamicTensor(output) ? c.ResizeTensor(output, Shape(indices, depth, axisP)) : TfLiteStatus.Ok;
            if (s != TfLiteStatus.Ok) return s;
            int es = ShapeHelpers.ElementSize(output);
            int rank = output.Dims.Length;
            int axis = axisP == -1 ? rank - 1 : axisP;
            int d = output.Dims[axis];
            long prefix = 1, suffix = 1;
            for (int i = 0; i < axis; i++) prefix *= output.Dims[i];
            for (int i = axis + 1; i < rank; i++) suffix *= output.Dims[i];
            byte* dst = output.Data;
            for (long i = 0; i < prefix; i++)
                for (int j = 0; j < d; j++)
                    for (long k = 0; k < suffix; k++)
                    {
                        long ii = i * suffix + k;
                        long idxv = indices.Type == TfLiteType.Int32 ? ((int*)indices.Data)[ii] : ((long*)indices.Data)[ii];
                        Buffer.MemoryCopy(idxv == j ? on.Data : off.Data, dst, es, es);
                        dst += es;
                    }
            return TfLiteStatus.Ok;
        },
    };
}

// ------------------------------------------------------------------- CUMSUM
public static unsafe class CumsumKernel
{
    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            var input = GetInput(c, n, 0); var axis = GetInput(c, n, 1); var output = GetOutput(c, n, 0);
            EnsureTypesEq(axis.Type, TfLiteType.Int32);
            EnsureEq(NumDimensions(axis), 0);
            Ensure(NumDimensions(input) >= 1);
            output.Type = input.Type;
            return c.ResizeTensor(output, CopyDims(input));
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteCumsumParams)n.BuiltinData!;
            var input = GetInput(c, n, 0); var output = GetOutput(c, n, 0);
            int axis = *(int*)GetInput(c, n, 1).Data;
            if (axis < 0) axis += input.Dims.Length;
            Ensure(axis >= 0 && axis < input.Dims.Length);
            switch (input.Type)
            {
                case TfLiteType.Float32: Cumsum<float>(input, output, axis, p); break;
                case TfLiteType.Int32: Cumsum<int>(input, output, axis, p); break;
                case TfLiteType.Int64: Cumsum<long>(input, output, axis, p); break;
                default: return UnsupportedType(input.Type, "CUMSUM");
            }
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>Port of optimized_ops::CumsumImpl.</summary>
    private static void Cumsum<T>(TfLiteTensor input, TfLiteTensor output, int axis, TfLiteCumsumParams p) where T : unmanaged, INumber<T>
    {
        long outer = 1, inner = 1;
        for (int i = 0; i < axis; i++) outer *= input.Dims[i];
        for (int i = axis + 1; i < input.Dims.Length; i++) inner *= input.Dims[i];
        int len = input.Dims[axis];
        T* src = (T*)input.Data; T* dst = (T*)output.Data;
        for (long o = 0; o < outer; o++)
            for (long k = 0; k < inner; k++)
            {
                T acc = T.Zero;
                for (int j = 0; j < len; j++)
                {
                    int jj = p.Reverse ? len - 1 - j : j;
                    long idx = (o * len + jj) * inner + k;
                    if (p.Exclusive) { dst[idx] = acc; acc = unchecked(acc + src[idx]); }
                    else { acc = unchecked(acc + src[idx]); dst[idx] = acc; }
                }
            }
    }
}

// ------------------------------------------------------------------- TOPK_V2
public static unsafe class TopKKernel
{
    private static int K(TfLiteTensor k) => (int)ShapeHelpers.ReadScalarInt(k);

    private static TfLiteStatus Resize(TfLiteContext c, TfLiteNode n)
    {
        var input = GetInput(c, n, 0);
        int k = K(GetInput(c, n, 1));
        Ensure(input.Dims.Length >= 1);
        EnsureMsg(k >= 0 && input.Dims[^1] >= k, "input must have at least k columns");
        var shape = CopyDims(input);
        shape[^1] = k;
        var s = c.ResizeTensor(GetOutput(c, n, 0), shape);
        if (s != TfLiteStatus.Ok) return s;
        return c.ResizeTensor(GetOutput(c, n, 1), (int[])shape.Clone());
    }

    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 2);
            var input = GetInput(c, n, 0); var k = GetInput(c, n, 1);
            EnsureEq(k.NumElements, 1L);
            var values = GetOutput(c, n, 0); var indices = GetOutput(c, n, 1);
            values.Type = input.Type;
            if (indices.Type == TfLiteType.NoType) indices.Type = TfLiteType.Int32;
            Ensure(indices.Type is TfLiteType.Int32 or TfLiteType.Int16 or TfLiteType.Int64);
            if (IsConstantOrPersistentTensor(k)) return Resize(c, n);
            SetTensorToDynamic(values);
            SetTensorToDynamic(indices);
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var values = GetOutput(c, n, 0); var indices = GetOutput(c, n, 1);
            if (IsDynamicTensor(values))
            {
                var s = Resize(c, n);
                if (s != TfLiteStatus.Ok) return s;
            }
            var input = GetInput(c, n, 0);
            int k = K(GetInput(c, n, 1));
            switch (input.Type)
            {
                case TfLiteType.Float32: TopK<float>(input, values, indices, k); break;
                case TfLiteType.Int32: TopK<int>(input, values, indices, k); break;
                case TfLiteType.Int64: TopK<long>(input, values, indices, k); break;
                case TfLiteType.Int8: TopK<sbyte>(input, values, indices, k); break;
                case TfLiteType.UInt8: TopK<byte>(input, values, indices, k); break;
                case TfLiteType.Int16: TopK<short>(input, values, indices, k); break;
                default: return UnsupportedType(input.Type, "TOPK_V2");
            }
            return TfLiteStatus.Ok;
        },
    };

    private static void TopK<T>(TfLiteTensor input, TfLiteTensor values, TfLiteTensor indices, int k) where T : unmanaged, INumber<T>
    {
        int row = input.Dims[^1];
        long rows = row == 0 ? 0 : input.NumElements / row;
        // Port note: index buffer is pooled and the comparer is a struct, so Eval does not allocate.
        int[] orderArr = System.Buffers.ArrayPool<int>.Shared.Rent(Math.Max(row, 1));
        var order = orderArr.AsSpan(0, row);
        T* src = (T*)input.Data; T* vo = (T*)values.Data;
        for (long r = 0; r < rows; r++)
        {
            T* rp = src + r * row;
            for (int i = 0; i < row; i++) order[i] = i;
            // compare_fun: value descending, NaN last, ties by smaller index (a total order, so the
            // unstable sort gives the same result as upstream's stable sort).
            order.Sort(new TopKComparer<T> { Row = rp });
            for (int i = 0; i < k; i++)
            {
                vo[r * k + i] = rp[order[i]];
                long oi = r * k + i;
                switch (indices.Type)
                {
                    case TfLiteType.Int32: ((int*)indices.Data)[oi] = order[i]; break;
                    case TfLiteType.Int64: ((long*)indices.Data)[oi] = order[i]; break;
                    default: ((short*)indices.Data)[oi] = (short)order[i]; break;
                }
            }
        }
        System.Buffers.ArrayPool<int>.Shared.Return(orderArr);
    }

    private struct TopKComparer<T> : IComparer<int> where T : unmanaged, INumber<T>
    {
        public T* Row;

        public readonly int Compare(int a, int b)
        {
            T va = Row[a], vb = Row[b];
            bool an = T.IsNaN(va), bn = T.IsNaN(vb);
            if (an != bn) return an ? 1 : -1;
            if (vb < va) return -1;
            if (va < vb) return 1;
            return a.CompareTo(b);
        }
    }
}

// ------------------------------------------------------------------- WHERE
public static unsafe class WhereKernel
{
    private static bool NonZero(TfLiteTensor t, long i) => t.Type switch
    {
        TfLiteType.Bool or TfLiteType.UInt8 or TfLiteType.Int8 => t.Data[i] != 0,
        TfLiteType.Int32 => ((int*)t.Data)[i] != 0,
        TfLiteType.Int64 => ((long*)t.Data)[i] != 0,
        TfLiteType.Float32 => ((float*)t.Data)[i] != 0,
        _ => throw new TfLiteException($"WHERE: unsupported condition type {t.Type.GetName()}"),
    };

    private static TfLiteStatus EvalImpl(TfLiteContext c, TfLiteNode n)
    {
        var cond = GetInput(c, n, 0); var output = GetOutput(c, n, 0);
        long total = cond.NumElements;
        int rank = cond.Dims.Length;
        int count = 0;
        for (long i = 0; i < total; i++) if (NonZero(cond, i)) count++;
        var s = c.ResizeTensor(output, [count, rank]);
        if (s != TfLiteStatus.Ok) return s;
        long* o = (long*)output.Data;
        long[] strides = ShapeHelpers.Strides(cond.Dims);
        int w = 0;
        for (long i = 0; i < total; i++)
        {
            if (!NonZero(cond, i)) continue;
            long rem = i;
            for (int d = 0; d < rank; d++) { o[(long)w * rank + d] = rem / strides[d]; rem %= strides[d]; }
            w++;
        }
        return TfLiteStatus.Ok;
    }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new NoopOpData(),
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 1);
            var cond = GetInput(c, n, 0); var output = GetOutput(c, n, 0);
            output.Type = TfLiteType.Int64;
            var d = (NoopOpData)n.UserData!;
            d.Noop = false;
            if (IsConstantOrPersistentTensor(cond))
            {
                SetTensorToPersistentRo(output);
                var s = EvalImpl(c, n);
                d.Noop = true;
                return s;
            }
            SetTensorToDynamic(output);
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) => ((NoopOpData)n.UserData!).Noop ? TfLiteStatus.Ok : EvalImpl(c, n),
    };
}

// ------------------------------------------------------------------- REVERSE_V2 / REVERSE_SEQUENCE
public static unsafe class ReverseKernels
{
    public static TfLiteRegistration RegisterReverseV2() => new()
    {
        Prepare = (c, n) =>
        {
            var input = GetInput(c, n, 0); var axis = GetInput(c, n, 1); var output = GetOutput(c, n, 0);
            EnsureEq(NumDimensions(axis), 1);
            Ensure(axis.Type is TfLiteType.Int32 or TfLiteType.Int64);
            output.Type = input.Type;
            return c.ResizeTensor(output, CopyDims(input));
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0); var output = GetOutput(c, n, 0);
            int rank = input.Dims.Length;
            var axisT = GetInput(c, n, 1);
            Span<int> axes = ShapeHelpers.ReadInts(axisT, stackalloc int[Math.Max((int)axisT.NumElements, 1)]);
            for (int k = 0; k < axes.Length; k++) { if (axes[k] < 0) axes[k] += rank; Ensure(axes[k] >= 0 && axes[k] < rank); }
            Span<int> start = stackalloc int[rank]; Span<int> step = stackalloc int[rank];
            Span<int> count = stackalloc int[rank];
            input.Dims.CopyTo(count);
            start.Clear(); step.Fill(1);
            foreach (int a in axes) { start[a] = input.Dims[a] - 1; step[a] = -1; }
            SliceKernel.StridedCopy(input, output, start, count, step);
            return TfLiteStatus.Ok;
        },
    };

    public static TfLiteRegistration RegisterReverseSequence() => new()
    {
        Prepare = (c, n) =>
        {
            var input = GetInput(c, n, 0); var lens = GetInput(c, n, 1); var output = GetOutput(c, n, 0);
            EnsureEq(NumDimensions(lens), 1);
            Ensure(lens.Type is TfLiteType.Int32 or TfLiteType.Int64);
            output.Type = input.Type;
            return c.ResizeTensor(output, CopyDims(input));
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteReverseSequenceParams)n.BuiltinData!;
            var input = GetInput(c, n, 0); var output = GetOutput(c, n, 0);
            var lensT = GetInput(c, n, 1);
            Span<int> lens = lensT.NumElements <= 256 ? stackalloc int[256] : new int[lensT.NumElements];
            lens = ShapeHelpers.ReadInts(lensT, lens);
            int rank = input.Dims.Length;
            int seqDim = p.SeqDim < 0 ? p.SeqDim + rank : p.SeqDim;
            int batchDim = p.BatchDim < 0 ? p.BatchDim + rank : p.BatchDim;
            Ensure(seqDim != batchDim && seqDim < rank && batchDim < rank);
            EnsureEq(lens.Length, input.Dims[batchDim]);
            int es = ShapeHelpers.ElementSize(input);
            Span<long> strides = stackalloc long[rank];
            ShapeHelpers.Strides(input.Dims, strides);
            long total = input.NumElements;
            Span<int> idx = stackalloc int[rank];
            for (long i = 0; i < total; i++)
            {
                int len = lens[idx[batchDim]];
                Ensure(len >= 0 && len <= input.Dims[seqDim]);
                long src = i;
                int sv = idx[seqDim];
                if (sv < len) src += (len - 1 - 2L * sv) * strides[seqDim];
                Buffer.MemoryCopy(input.Data + src * es, output.Data + i * es, es, es);
                for (int d = rank - 1; d >= 0; d--)
                {
                    if (++idx[d] < input.Dims[d]) break;
                    idx[d] = 0;
                }
            }
            return TfLiteStatus.Ok;
        },
    };
}

// ------------------------------------------------------------------- DYNAMIC_UPDATE_SLICE / EMBEDDING_LOOKUP / ADD_N
public static unsafe class UpdateLookupKernels
{
    public static TfLiteRegistration RegisterDynamicUpdateSlice() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 3);
            var operand = GetInput(c, n, 0); var update = GetInput(c, n, 1); var starts = GetInput(c, n, 2);
            var output = GetOutput(c, n, 0);
            EnsureTypesEq(operand.Type, update.Type);
            Ensure(starts.Type is TfLiteType.Int32 or TfLiteType.Int64);
            EnsureEq(NumDimensions(starts), 1);
            EnsureEq(starts.Dims[0], operand.Dims.Length);
            EnsureEq(update.Dims.Length, operand.Dims.Length);
            for (int i = 0; i < operand.Dims.Length; i++) Ensure(update.Dims[i] <= operand.Dims[i]);
            output.Type = operand.Type;
            return c.ResizeTensor(output, CopyDims(operand));
        },
        Invoke = (c, n) =>
        {
            var operand = GetInput(c, n, 0); var update = GetInput(c, n, 1); var output = GetOutput(c, n, 0);
            var startsT = GetInput(c, n, 2);
            Span<int> starts = ShapeHelpers.ReadInts(startsT, stackalloc int[Math.Max((int)startsT.NumElements, 1)]);
            int rank = operand.Dims.Length;
            // Start indices are clamped to [0, operand_dim - update_dim] (XLA semantics).
            for (int i = 0; i < rank; i++) starts[i] = Math.Clamp(starts[i], 0, operand.Dims[i] - update.Dims[i]);
            ShapeHelpers.CopyIfDifferent(operand, output);
            if (update.NumElements == 0) return TfLiteStatus.Ok;
            int es = ShapeHelpers.ElementSize(operand);
            Span<long> st = stackalloc long[Math.Max(rank, 1)];
            ShapeHelpers.Strides(operand.Dims, st);
            int last = rank - 1;
            long inner = rank == 0 ? 1 : update.Dims[last];
            long rows = update.NumElements / inner;
            Span<int> idx = stackalloc int[Math.Max(rank, 1)];
            for (long r = 0; r < rows; r++)
            {
                long off = 0;
                for (int d = 0; d < rank; d++) off += (starts[d] + (d == last ? 0 : idx[d])) * st[d];
                Buffer.MemoryCopy(update.Data + r * inner * es, output.Data + off * es, inner * es, inner * es);
                for (int d = last - 1; d >= 0; d--)
                {
                    if (++idx[d] < update.Dims[d]) break;
                    idx[d] = 0;
                }
            }
            return TfLiteStatus.Ok;
        },
        InplaceOperator = TfLiteInPlaceOp.Input0Shared,
    };

    // EMBEDDING_LOOKUP: port of tflite/kernels/embedding_lookup.cc (EvalSimple, EvalHybrid, EvalBlockwise,
    // EvalBlockwiseV2).
    public static TfLiteRegistration RegisterEmbeddingLookup() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var lookup = GetInput(c, n, 0); var value = GetInput(c, n, 1); var output = GetOutput(c, n, 0);
            EnsureEq(NumDimensions(lookup), 1);
            EnsureTypesEq(lookup.Type, TfLiteType.Int32);
            Ensure(NumDimensions(value) >= 2);
            if (value.Quantization.Type == TfLiteQuantizationType.BlockwiseQuantizationV2)
            {
                PackedInt.ValidateBlockwiseV2(c, value, value.Quantization.BlockwiseV2);
                Ensure(value.Type is TfLiteType.Int2 or TfLiteType.Int4 or TfLiteType.UInt4 or TfLiteType.Int8
                    or TfLiteType.UInt8 or TfLiteType.Int16);
                Ensure(output.Type is TfLiteType.Float32 or TfLiteType.Float16);
            }
            else if (value.Quantization.Affine is { } q)
            {
                if (value.Type is TfLiteType.UInt8 or TfLiteType.Int8 or TfLiteType.Int4 or TfLiteType.Int2 &&
                    output.Type == TfLiteType.Float32)
                    Ensure(q.ZeroPoint.Length > 0 && q.ZeroPoint[0] == 0); // EvalHybrid: symmetric only
                if (q.Scale.Length > 1)
                {
                    Ensure(value.Type is TfLiteType.UInt8 or TfLiteType.Int8 or TfLiteType.Int4 or TfLiteType.Int2);
                    Ensure(output.Type is TfLiteType.Float32 or TfLiteType.Float16);
                    EnsureEq(q.QuantizedDimension, 0);
                    EnsureEq(q.Scale.Length, value.Dims[0]);
                    Ensure(q.ZeroPoint.Length == value.Dims[0] || q.ZeroPoint.Length == 1);
                }
            }
            // ResizeLookupOutputTensor; the output type comes from the model.
            if (output.Type == TfLiteType.NoType) output.Type = value.Type;
            var shape = CopyDims(value);
            shape[0] = lookup.Dims[0];
            return c.ResizeTensor(output, shape);
        },
        Invoke = (c, n) =>
        {
            var lookup = GetInput(c, n, 0); var value = GetInput(c, n, 1); var output = GetOutput(c, n, 0);
            if (value.Quantization.Type == TfLiteQuantizationType.BlockwiseQuantizationV2)
                EmbeddingLookupBlockwiseV2(c, lookup, value, output);
            else if (value.Quantization.Type == TfLiteQuantizationType.BlockwiseQuantization)
                EmbeddingLookupBlockwise(c, lookup, value, output);
            else if (value.Type != output.Type && output.Type is TfLiteType.Float32 or TfLiteType.Float16)
                EmbeddingLookupHybrid(lookup, value, output);
            else
                EmbeddingLookupSimple(lookup, value, output);
            return TfLiteStatus.Ok;
        },
    };

    private static void ValidateLookupIndex(int idx, int rows) =>
        EnsureMsg(idx >= 0 && idx < rows, $"Embedding Lookup: index out of bounds. Got {idx}, and bounds are [0, {rows - 1}]");

    private static void EmbeddingLookupSimple(TfLiteTensor lookup, TfLiteTensor value, TfLiteTensor output)
    {
        int count = lookup.Dims[0];
        if (count == 0) return;
        int rows = value.Dims[0];
        Ensure(rows > 0);
        long rowBytes = value.Bytes / rows;
        for (int i = 0; i < count; i++)
        {
            int idx = ((int*)lookup.Data)[i];
            ValidateLookupIndex(idx, rows);
            if (rowBytes > 0) Buffer.MemoryCopy(value.Data + idx * rowBytes, output.Data + i * rowBytes, rowBytes, rowBytes);
        }
    }

    private static void StoreF(TfLiteTensor output, long i, float v)
    {
        if (output.Type == TfLiteType.Float16) ((Half*)output.Data)[i] = (Half)v;
        else ((float*)output.Data)[i] = v;
    }

    /// <summary>Unpack4Bit / Unpack2Bit: the value is shifted to the top of an int8 and the scale divided by 16 / 64.</summary>
    private static void UnpackSubByte(TfLiteType type, float scale, long count, long elemOffset, byte* value, TfLiteTensor output, long outOff)
    {
        if (type == TfLiteType.Int2)
        {
            float s0 = scale / 64;
            byte* v = value + (elemOffset >> 2);
            for (long j = 0; j < count; j++)
            {
                int b = v[j >> 2];
                int sh = (int)(j & 3) * 2;
                StoreF(output, outOff + j, (sbyte)(byte)((b << (6 - sh)) & 0xC0) * s0);
            }
        }
        else
        {
            float s0 = scale / 16;
            byte* v = value + (elemOffset >> 1);
            for (long j = 0; j < count; j++)
            {
                int b = v[j >> 1];
                StoreF(output, outOff + j, (sbyte)(byte)((j & 1) == 0 ? b << 4 : b & 0xF0) * s0);
            }
        }
    }

    private static void EmbeddingLookupHybrid(TfLiteTensor lookup, TfLiteTensor value, TfLiteTensor output)
    {
        int rows = value.Dims[0];
        long cols = value.NumElements / Math.Max(rows, 1);
        var q = value.Quantization.Affine;
        // Port note: upstream reads the table through an int8 pointer for every type (uint8 included).
        sbyte* v = (sbyte*)value.Data;
        bool sub = value.Type is TfLiteType.Int4 or TfLiteType.Int2;
        for (int i = 0; i < lookup.Dims[0]; i++)
        {
            int idx = ((int*)lookup.Data)[i];
            ValidateLookupIndex(idx, rows);
            long outOff = i * cols;
            float scale = value.Params.Scale;
            if (q is { Scale.Length: > 1 }) scale = q.Scale[idx];
            if (sub) UnpackSubByte(value.Type, scale, cols, idx * cols, value.Data, output, outOff);
            else
                for (long j = 0; j < cols; j++) StoreF(output, outOff + j, v[idx * cols + j] * scale);
        }
    }

    private static void EmbeddingLookupBlockwise(TfLiteContext c, TfLiteTensor lookup, TfLiteTensor value, TfLiteTensor output)
    {
        EnsureMsg(value.Type is TfLiteType.Int4 or TfLiteType.Int2, "Embedding Lookup: Blockwise embedding lookup only supports Int4 and Int2 data");
        EnsureMsg(output.Type is TfLiteType.Float32 or TfLiteType.Float16,
            "Embedding Lookup: Blockwise embedding lookup only supports Float32 and Float16 outputs");
        EnsureMsg(value.Dims.Length == 2, "Embedding Lookup: Blockwise embedding lookup only supports 2D data");
        int rows = value.Dims[0];
        long cols = value.Dims[1];
        var p = value.Quantization.Blockwise!;
        var scale = c.GetTensor(p.Scale);
        int bs = p.BlockSize;
        EnsureMsg(bs > 0 && cols % bs == 0, $"Embedding Lookup: lookup dimension {cols} must be divisible by blocksize {bs}");
        long blocks = cols / bs;
        for (int i = 0; i < lookup.Dims[0]; i++)
        {
            int idx = ((int*)lookup.Data)[i];
            ValidateLookupIndex(idx, rows);
            for (long j = 0; j < blocks; j++)
            {
                float sf = (float)((Half*)scale.Data)[idx * blocks + j];
                UnpackSubByte(value.Type, sf, bs, idx * cols + j * bs, value.Data, output, i * cols + j * bs);
            }
        }
    }

    private static void EmbeddingLookupBlockwiseV2(TfLiteContext c, TfLiteTensor lookup, TfLiteTensor value, TfLiteTensor output)
    {
        int lookupSize = lookup.Dims[0];
        if (lookupSize == 0) return;
        var p = value.Quantization.BlockwiseV2!;
        PackedInt.ValidateBlockwiseV2Buffers(c, value, p);
        Ensure(output.Data != null);
        int rank = value.Dims.Length;
        int rows = value.Dims[0];
        long cols = 1;
        for (int d = 1; d < rank; d++) cols *= value.Dims[d];
        var st = c.GetTensor(p.Scale);
        var zt = p.ZeroPoint != TfLiteConstants.OptionalTensor ? c.GetTensor(p.ZeroPoint) : null;
        Span<long> ss = stackalloc long[rank];
        Span<long> zs = stackalloc long[rank];
        Span<int> lineCoords = stackalloc int[rank];
        BlockStrides(st, ss);
        BlockStrides(zt, zs);
        int last = rank - 1;
        long lineSize = value.Dims[last];
        long lineBlock = p.BlockShape[last];
        long numLines = lineSize == 0 ? 0 : cols / lineSize;
        for (int i = 0; i < lookupSize; i++)
        {
            int idx = ((int*)lookup.Data)[i];
            ValidateLookupIndex(idx, rows);
            long valueOffset = idx * cols, outputOffset = i * cols;
            long rowBlock = idx / p.BlockShape[0];
            lineCoords.Clear();
            for (long line = 0; line < numLines; line++)
            {
                long si = rowBlock * ss[0], zi = rowBlock * zs[0];
                for (int d = 1; d < last; d++)
                {
                    long bc = lineCoords[d] / p.BlockShape[d];
                    si += bc * ss[d];
                    zi += bc * zs[d];
                }
                long lineOffset = line * lineSize;
                // DequantizeBlockwiseLine
                for (long start = 0; start < lineSize; start += lineBlock)
                {
                    float scale = PackedInt.ParamAsFloat(st, si);
                    float zp = zt == null ? 0f : PackedInt.ParamAsFloat(zt, zi);
                    long end = Math.Min(lineSize, start + lineBlock);
                    for (long k = start; k < end; k++)
                    {
                        long e = valueOffset + lineOffset + k;
                        float qv = value.Type switch
                        {
                            TfLiteType.Int8 => ((sbyte*)value.Data)[e],
                            TfLiteType.UInt8 => value.Data[e],
                            TfLiteType.Int16 => ((short*)value.Data)[e],
                            _ => PackedInt.Get(value.Data, value.Type, e),
                        };
                        StoreF(output, outputOffset + lineOffset + k, scale * (qv - zp));
                    }
                    si += ss[last];
                    zi += zs[last];
                }
                for (int d = last - 1; d >= 1; d--)
                {
                    if (++lineCoords[d] < value.Dims[d]) break;
                    lineCoords[d] = 0;
                }
            }
        }
    }

    private static void BlockStrides(TfLiteTensor? t, Span<long> s)
    {
        s.Clear();
        if (t == null) return;
        long stride = 1;
        for (int d = s.Length - 1; d >= 0; d--)
        {
            s[d] = t.Dims[d] == 1 ? 0 : stride;
            stride *= t.Dims[d];
        }
    }

    public static TfLiteRegistration RegisterAddN() => new()
    {
        Prepare = (c, n) =>
        {
            Ensure(NumInputs(n) >= 2);
            var first = GetInput(c, n, 0); var output = GetOutput(c, n, 0);
            for (int i = 1; i < n.Inputs.Length; i++)
            {
                var t = GetInput(c, n, i);
                Ensure(HaveSameShapes(first, t));
                EnsureTypesEq(first.Type, t.Type);
            }
            output.Type = first.Type;
            return c.ResizeTensor(output, CopyDims(first));
        },
        Invoke = (c, n) =>
        {
            var output = GetOutput(c, n, 0);
            void Run<T>() where T : unmanaged, INumber<T>
            {
                var o = output.AsSpan<T>();
                GetInput(c, n, 0).AsReadOnlySpan<T>().CopyTo(o);
                for (int i = 1; i < n.Inputs.Length; i++)
                    Elementwise.BroadcastBinary<T, AddOp<T>>(output.Dims, o, output.Dims, GetInput(c, n, i).AsReadOnlySpan<T>(),
                        output.Dims, o, default);
            }
            switch (output.Type)
            {
                case TfLiteType.Float32: Run<float>(); break;
                case TfLiteType.Int32: Run<int>(); break;
                default: return UnsupportedType(output.Type, "ADD_N");
            }
            return TfLiteStatus.Ok;
        },
    };

    public static TfLiteRegistration RegisterBroadcastArgs() => new()
    {
        Prepare = (c, n) =>
        {
            var s0 = GetInput(c, n, 0); var s1 = GetInput(c, n, 1); var output = GetOutput(c, n, 0);
            Ensure(s0.Type is TfLiteType.Int32 or TfLiteType.Int64);
            EnsureTypesEq(s0.Type, s1.Type);
            EnsureEq(NumDimensions(s0), 1);
            EnsureEq(NumDimensions(s1), 1);
            output.Type = s0.Type;
            return c.ResizeTensor(output, [Math.Max(s0.Dims[0], s1.Dims[0])]);
        },
        Invoke = (c, n) =>
        {
            int[] a = ShapeHelpers.ReadInts(GetInput(c, n, 0)), b = ShapeHelpers.ReadInts(GetInput(c, n, 1));
            var output = GetOutput(c, n, 0);
            int len = Math.Max(a.Length, b.Length);
            for (int i = 0; i < len; i++)
            {
                int da = i < len - a.Length ? 1 : a[i - (len - a.Length)];
                int db = i < len - b.Length ? 1 : b[i - (len - b.Length)];
                EnsureMsg(da == db || da == 1 || db == 1, "Shapes are not broadcastable.");
                int v = da == 1 ? db : da;
                if (output.Type == TfLiteType.Int32) ((int*)output.Data)[i] = v; else ((long*)output.Data)[i] = v;
            }
            return TfLiteStatus.Ok;
        },
    };
}

// ------------------------------------------------------------------- LOCAL_RESPONSE_NORMALIZATION / ATAN2
public static unsafe class LrnAtan2Kernels
{
    public static TfLiteRegistration RegisterLrn() => new()
    {
        Prepare = (c, n) =>
        {
            var input = GetInput(c, n, 0); var output = GetOutput(c, n, 0);
            EnsureEq(NumDimensions(input), 4);
            EnsureTypesEq(input.Type, TfLiteType.Float32);
            output.Type = TfLiteType.Float32;
            return c.ResizeTensor(output, CopyDims(input));
        },
        Invoke = (c, n) =>
        {
            // optimized_ops::LocalResponseNormalization (float).
            var p = (TfLiteLocalResponseNormParams)n.BuiltinData!;
            var input = GetInput(c, n, 0); var output = GetOutput(c, n, 0);
            int depth = input.Dims[3];
            long cols = input.NumElements / depth;
            float* src = (float*)input.Data; float* dst = (float*)output.Data;
            int range = p.Radius, dr = range * 2;
            Span<float> padded = depth + dr <= 1024 ? stackalloc float[depth + dr] : new float[depth + dr];
            padded.Clear();
            for (long r = 0; r < cols; r++)
            {
                float* x = src + r * depth; float* y = dst + r * depth;
                for (int i = 0; i < depth; i++) padded[range + i] = x[i] * x[i] * p.Alpha;
                float acc = 0;
                for (int i = 0; i < dr; i++) acc += padded[i];
                for (int i = 0; i < depth; i++)
                {
                    acc += padded[i + dr];
                    y[i] = p.Bias + acc;
                    acc -= padded[i];
                }
                for (int i = 0; i < depth; i++)
                {
                    float d = y[i];
                    y[i] = p.Beta == 1 ? x[i] * (1f / d) : p.Beta == 0.5f ? x[i] * (1f / MathF.Sqrt(d)) : x[i] * MathF.Pow(d, -p.Beta);
                }
            }
            return TfLiteStatus.Ok;
        },
    };

    public static TfLiteRegistration RegisterAtan2() => new()
    {
        Prepare = (c, n) =>
        {
            var y = GetInput(c, n, 0); var x = GetInput(c, n, 1); var output = GetOutput(c, n, 0);
            EnsureTypesEq(y.Type, x.Type);
            Ensure(HaveSameShapes(y, x));
            output.Type = y.Type;
            return c.ResizeTensor(output, CopyDims(y));
        },
        Invoke = (c, n) =>
        {
            var y = GetInput(c, n, 0); var x = GetInput(c, n, 1); var output = GetOutput(c, n, 0);
            long cnt = y.NumElements;
            switch (y.Type)
            {
                case TfLiteType.Float32:
                    for (long i = 0; i < cnt; i++) ((float*)output.Data)[i] = MathF.Atan2(((float*)y.Data)[i], ((float*)x.Data)[i]);
                    break;
                case TfLiteType.Float64:
                    for (long i = 0; i < cnt; i++) ((double*)output.Data)[i] = Math.Atan2(((double*)y.Data)[i], ((double*)x.Data)[i]);
                    break;
                default: return UnsupportedType(y.Type, "ATAN2");
            }
            return TfLiteStatus.Ok;
        },
    };
}

// ------------------------------------------------------------------- MATRIX_DIAG / MATRIX_SET_DIAG
public static unsafe class MatrixDiagKernels
{
    public static TfLiteRegistration RegisterMatrixDiag() => new()
    {
        Prepare = (c, n) =>
        {
            var input = GetInput(c, n, 0); var output = GetOutput(c, n, 0);
            Ensure(NumDimensions(input) >= 1);
            var shape = new int[input.Dims.Length + 1];
            input.Dims.CopyTo(shape, 0);
            shape[^1] = input.Dims[^1];
            output.Type = input.Type;
            return c.ResizeTensor(output, shape);
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0); var output = GetOutput(c, n, 0);
            int es = ShapeHelpers.ElementSize(input);
            int d = input.Dims[^1];
            long batches = input.NumElements / Math.Max(d, 1);
            output.AsBytes().Clear();
            for (long b = 0; b < batches; b++)
                for (int i = 0; i < d; i++)
                    Buffer.MemoryCopy(input.Data + (b * d + i) * es, output.Data + ((b * d + i) * d + i) * es, es, es);
            return TfLiteStatus.Ok;
        },
    };

    public static TfLiteRegistration RegisterMatrixSetDiag() => new()
    {
        Prepare = (c, n) =>
        {
            var input = GetInput(c, n, 0); var diag = GetInput(c, n, 1); var output = GetOutput(c, n, 0);
            Ensure(NumDimensions(input) >= 2);
            EnsureTypesEq(input.Type, diag.Type);
            output.Type = input.Type;
            return c.ResizeTensor(output, CopyDims(input));
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0); var diag = GetInput(c, n, 1); var output = GetOutput(c, n, 0);
            int es = ShapeHelpers.ElementSize(input);
            int rows = input.Dims[^2], cols = input.Dims[^1];
            int dl = Math.Min(rows, cols);
            long batches = input.NumElements / Math.Max((long)rows * cols, 1);
            ShapeHelpers.CopyIfDifferent(input, output);
            for (long b = 0; b < batches; b++)
                for (int i = 0; i < dl; i++)
                    Buffer.MemoryCopy(diag.Data + (b * dl + i) * es, output.Data + ((b * rows + i) * (long)cols + i) * es, es, es);
            return TfLiteStatus.Ok;
        },
    };
}

// ------------------------------------------------------------------- SEGMENT_SUM / UNSORTED_SEGMENT_* / BUCKETIZE
public static unsafe class SegmentKernels
{
    public enum Kind { Sum, Prod, Max, Min }

    public static TfLiteRegistration RegisterSegmentSum() => new()
    {
        Prepare = (c, n) =>
        {
            var data = GetInput(c, n, 0); var ids = GetInput(c, n, 1); var output = GetOutput(c, n, 0);
            EnsureTypesEq(ids.Type, TfLiteType.Int32);
            output.Type = data.Type;
            SetTensorToDynamic(output);
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var data = GetInput(c, n, 0); var ids = GetInput(c, n, 1); var output = GetOutput(c, n, 0);
            var seg = ids.AsReadOnlySpan<int>();
            EnsureEq(seg.Length, data.Dims[0]);
            // segment_sum.cc ResizeOutputTensor: ids start at 0 and increase by 0 or 1.
            int max = -1;
            for (int i = 0; i < seg.Length; i++)
            {
                if (i == 0) EnsureEq(seg[i], 0);
                else Ensure(seg[i] - (long)seg[i - 1] is 0 or 1);
                max = seg[i];
            }
            return Segments(c, data, seg, output, max + 1, Kind.Sum);
        },
    };

    public static TfLiteRegistration RegisterUnsorted(Kind kind) => new()
    {
        Prepare = (c, n) =>
        {
            var data = GetInput(c, n, 0); var ids = GetInput(c, n, 1); var num = GetInput(c, n, 2);
            var output = GetOutput(c, n, 0);
            EnsureTypesEq(ids.Type, TfLiteType.Int32);
            output.Type = data.Type;
            SetTensorToDynamic(output);
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var data = GetInput(c, n, 0); var ids = GetInput(c, n, 1); var num = GetInput(c, n, 2);
            var output = GetOutput(c, n, 0);
            int numSegments = (int)ShapeHelpers.ReadScalarInt(num);
            return Segments(c, data, ids.AsReadOnlySpan<int>(), output, numSegments, kind);
        },
    };

    private static TfLiteStatus Segments(TfLiteContext c, TfLiteTensor data, ReadOnlySpan<int> seg, TfLiteTensor output, int numSegments, Kind kind)
    {
        Ensure(seg.Length > 0 || data.Dims[0] == 0);
        EnsureEq(seg.Length, data.Dims[0]);
        long inner = seg.Length == 0 ? 0 : data.NumElements / seg.Length;
        var shape = CopyDims(data);
        shape[0] = numSegments;
        var s = c.ResizeTensor(output, shape);
        if (s != TfLiteStatus.Ok) return s;
        var segArr = seg.ToArray();
        void Run<T>() where T : unmanaged, INumber<T>, IMinMaxValue<T>
        {
            T* o = (T*)output.Data; T* d = (T*)data.Data;
            T init = kind switch { Kind.Prod => T.One, Kind.Max => T.MinValue, Kind.Min => T.MaxValue, _ => T.Zero };
            long total = (long)numSegments * inner;
            for (long i = 0; i < total; i++) o[i] = init;
            for (int i = 0; i < segArr.Length; i++)
            {
                int sid = segArr[i];
                if (sid < 0 || sid >= numSegments) continue;
                for (long k = 0; k < inner; k++)
                {
                    T v = d[i * inner + k];
                    ref T dst = ref o[sid * inner + k];
                    dst = kind switch
                    {
                        Kind.Sum => dst + v,
                        Kind.Prod => dst * v,
                        Kind.Max => v > dst ? v : dst,
                        _ => v < dst ? v : dst,
                    };
                }
            }
        }
        switch (data.Type)
        {
            case TfLiteType.Float32: Run<float>(); break;
            case TfLiteType.Int32: Run<int>(); break;
            default: return UnsupportedType(data.Type, "SEGMENT");
        }
        return TfLiteStatus.Ok;
    }

    public static TfLiteRegistration RegisterBucketize() => new()
    {
        Prepare = (c, n) =>
        {
            var input = GetInput(c, n, 0); var output = GetOutput(c, n, 0);
            var b = ((TfLiteBucketizeParams)n.BuiltinData!).Boundaries;
            for (int i = 1; i < b.Length; i++) EnsureMsg(b[i - 1] <= b[i], "Expected sorted boundaries");
            output.Type = TfLiteType.Int32;
            return c.ResizeTensor(output, CopyDims(input));
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0); var output = GetOutput(c, n, 0);
            var b = ((TfLiteBucketizeParams)n.BuiltinData!).Boundaries;
            long cnt = input.NumElements;
            int* o = (int*)output.Data;
            for (long i = 0; i < cnt; i++)
            {
                double v = input.Type switch
                {
                    TfLiteType.Float32 => ((float*)input.Data)[i],
                    TfLiteType.Float64 => ((double*)input.Data)[i],
                    TfLiteType.Int32 => ((int*)input.Data)[i],
                    TfLiteType.Int64 => ((long*)input.Data)[i],
                    _ => throw new TfLiteException($"BUCKETIZE: unsupported type {input.Type.GetName()}"),
                };
                // std::upper_bound(boundaries, value) - boundaries
                int lo = 0, hi = b.Length;
                while (lo < hi) { int mid = (lo + hi) >>> 1; if (v < b[mid]) hi = mid; else lo = mid + 1; }
                o[i] = lo;
            }
            return TfLiteStatus.Ok;
        },
    };
}
