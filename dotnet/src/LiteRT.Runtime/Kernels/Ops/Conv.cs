// Port of tflite/kernels/conv.cc (float32 path: im2col + GEMM, incl. grouped convolution).
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe class ConvKernel
{
    private sealed class OpData : IDisposable
    {
        public TfLitePaddingValues Padding;
        public int Groups = 1;
        public bool NeedIm2Col;
        public int Im2ColId = -1;
        public PackedMatrix[] Packed = [];
        public nint PackedSource;
        public QuantConv.Data? Quant;
        public HybridConv.Data? Hybrid;
        /// <summary>XNNPACK's dynamically quantized convolution (ConvQd8), the default for hybrid nodes it takes.</summary>
        public ConvQd8.Data? Qd8;
        public int[]? Int16Mult, Int16Shift;
        public int ActMin, ActMax;
        public bool Int16Acc32;
        // Grouped convolution with one input channel per group == depthwise convolution.
        public TfLiteTensor? DwFilter;
        public nint DwFilterSource;
        public TfLiteDepthwiseConvParams? DwParams;
        public QuantDepthwise.Data? DwQuant;
        public int DwMultiplier;
        /// <summary>Float convolution with few input channels (<see cref="DirectSmallC"/>): weights [taps, OutC32].</summary>
        public float[]? DirectW, DirectBias;
        public nint DirectSource;
        /// <summary>Exact mode, float: the whole-batch im2col buffer and <see cref="EigenGemm"/>'s scratch.</summary>
        public readonly NativeScratch ExactCol = new();
        public readonly EigenGemm.Workspace EigenScratch = new();
        public void Dispose()
        {
            ExactCol.Dispose();
            EigenScratch.Dispose();
            this.FreeDwFilter();
            foreach (var p in Packed) p.Dispose();
            Quant?.Dispose();
            Hybrid?.Dispose();
            Qd8?.Dispose();
        }
    }

    private static void FreeDwFilter(this OpData d)
    {
        if (d.DwFilter != null && d.DwFilter.Data != null) System.Runtime.InteropServices.NativeMemory.AlignedFree(d.DwFilter.Data);
        d.DwFilter = null;
        d.DwFilterSource = 0;
    }

    /// <summary>
    /// Port note: upstream runs grouped convolutions through the (reference) grouped GEMM path. A grouped
    /// convolution with one input channel per group is exactly a depthwise convolution (same per-channel
    /// arithmetic), so it is executed by the depthwise kernels with the filter transposed from
    /// [outC, kh, kw, 1] to [1, kh, kw, outC]; results are identical (bit-exact for int8).
    /// </summary>
    private static bool TryPrepareAsDepthwise(TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias, TfLiteTensor output,
        TfLiteConvParams p, OpData d, bool fastRequantization)
    {
        d.DwParams = null;
        if (d.Groups <= 1 || filter.Dims[3] != 1 || !IsConstantTensor(filter)) return false;
        bool f32 = input.Type == TfLiteType.Float32 && filter.Type == TfLiteType.Float32;
        bool i8 = input.Type == TfLiteType.Int8 && filter.Type == TfLiteType.Int8;
        if (!f32 && !i8) return false;
        int outC = filter.Dims[0], fh = filter.Dims[1], fw = filter.Dims[2];
        if (d.DwFilterSource != (nint)filter.Data)
        {
            d.FreeDwFilter();
            int es = f32 ? 4 : 1;
            byte* buf = (byte*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)Math.Max(outC * fh * fw * es, 64), 64);
            for (int oc = 0; oc < outC; oc++)
                for (int t = 0; t < fh * fw; t++)
                    Buffer.MemoryCopy(filter.Data + ((long)oc * fh * fw + t) * es, buf + ((long)t * outC + oc) * es, es, es);
            var q = filter.Quantization;
            if (q.Affine is { } a)
                q.Params = new TfLiteAffineQuantization { Scale = a.Scale, ZeroPoint = a.ZeroPoint, QuantizedDimension = 3 };
            d.DwFilter = new TfLiteTensor
            {
                Type = filter.Type, Dims = [1, fh, fw, outC], Data = buf, Bytes = (long)outC * fh * fw * es,
                AllocationType = TfLiteAllocationType.MmapRo, Params = filter.Params, Quantization = q,
            };
            d.DwFilterSource = (nint)filter.Data;
        }
        d.DwMultiplier = outC / input.Dims[3];
        d.DwParams = new TfLiteDepthwiseConvParams
        {
            Padding = p.Padding, StrideHeight = p.StrideHeight, StrideWidth = p.StrideWidth, DepthMultiplier = d.DwMultiplier,
            Activation = p.Activation, DilationHeightFactor = p.DilationHeightFactor, DilationWidthFactor = p.DilationWidthFactor,
        };
        if (i8)
        {
            output.Type = TfLiteType.Int8;
            d.DwQuant ??= new QuantDepthwise.Data();
            d.DwQuant.FilterSource = 0;
            QuantDepthwise.Prepare(input, d.DwFilter!, bias, output, d.DwParams, d.DwQuant, fastRequantization);
        }
        else output.Type = TfLiteType.Float32;
        return true;
    }

    /// <summary>
    /// The XNNPACK operator a default-mode float CONV_2D runs as: xnn_define_convolution_2d (src/subgraph/
    /// convolution-2d.c) defines a FULLY_CONNECTED node for a 1x1 kernel with one group, unit stride and no padding
    /// (TF SAME pads nothing there) when the group has more than 2 input + output channels; its GEMM then follows
    /// fully-connected-nc.c's micro-kernel choice (xnn_use_nr2 on x86 without AVX), not the convolution's.
    /// </summary>
    private static XnnGemmKind XnnKind(TfLiteTensor filter, TfLiteConvParams p, int groups) =>
        groups == 1 && filter.Dims[1] == 1 && filter.Dims[2] == 1 && p.StrideHeight == 1 && p.StrideWidth == 1 &&
        filter.Dims[3] + filter.Dims[0] > 2 ? XnnGemmKind.FullyConnected : XnnGemmKind.Convolution;

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new OpData(),
        Free = (c, d) => (d as OpData)?.Dispose(),
        Prepare = Prepare,
        Invoke = Eval,
    };

    private static TfLiteStatus Prepare(TfLiteContext context, TfLiteNode node)
    {
        var p = (TfLiteConvParams)node.BuiltinData!;
        var data = (OpData)node.UserData!;
        bool hasBias = node.Inputs.Length == 3 && node.Inputs[2] >= 0;
        Ensure(hasBias || node.Inputs.Length == 2 || node.Inputs.Length == 3);
        EnsureEq(node.Outputs.Length, 1);
        var output = GetOutput(context, node, 0);
        var input = GetInput(context, node, 0);
        var filter = GetInput(context, node, 1);
        EnsureEq(NumDimensions(input), 4);
        EnsureEq(NumDimensions(filter), 4);
        int inputChannel = input.Dims[3];
        int filterInputChannel = filter.Dims[3];
        Ensure(filterInputChannel > 0);
        EnsureEq(inputChannel % filterInputChannel, 0);
        data.Groups = inputChannel / filterInputChannel;
        EnsureEq(filter.Dims[0] % data.Groups, 0);

        var bias = hasBias ? GetInput(context, node, 2) : null;
        if (TryPrepareAsDepthwise(input, filter, bias, output, p, data, !context.CpuBackendContext.ExactRequantization && !PackedDispatch.UnpackedFilter))
        {
            data.Padding = PaddingUtil.ComputePaddingHeightWidth(p.StrideHeight, p.StrideWidth, p.DilationHeightFactor,
                p.DilationWidthFactor, input.Dims[1], input.Dims[2], filter.Dims[1], filter.Dims[2], p.Padding, out int dh, out int dw);
            node.Temporaries = [];
            return context.ResizeTensor(output, [input.Dims[0], dh, dw, filter.Dims[0]]);
        }
        if (input.Type == TfLiteType.Float32 && filter.Type is TfLiteType.Int8 or TfLiteType.Int4 &&
            ConvQd8.Applies(context, p, input, filter, bias, output, data.Groups))
        {
            data.Padding = PaddingUtil.ComputePaddingHeightWidth(p.StrideHeight, p.StrideWidth, p.DilationHeightFactor,
                p.DilationWidthFactor, input.Dims[1], input.Dims[2], filter.Dims[1], filter.Dims[2], p.Padding, out int qh, out int qw);
            data.Qd8 ??= new ConvQd8.Data();
            ConvQd8.Prepare(p, filter, data.Groups, data.Qd8);
            node.Temporaries = [];
            return context.ResizeTensor(output, [input.Dims[0], qh, qw, filter.Dims[0]]);
        }
        data.Qd8?.Dispose();
        data.Qd8 = null;
        if (input.Type == TfLiteType.Float32 && filter.Type is TfLiteType.Int8 or TfLiteType.Int4)
        {
            // Hybrid (dynamic-range quantized) convolution.
            output.Type = TfLiteType.Float32;
            if (bias != null) EnsureTypesEq(bias.Type, TfLiteType.Float32);
            data.Padding = PaddingUtil.ComputePaddingHeightWidth(p.StrideHeight, p.StrideWidth, p.DilationHeightFactor,
                p.DilationWidthFactor, input.Dims[1], input.Dims[2], filter.Dims[1], filter.Dims[2], p.Padding, out int hh, out int hw);
            data.Hybrid ??= new HybridConv.Data();
            HybridConv.Prepare(filter, data.Groups, data.Hybrid);
            node.Temporaries = [];
            return context.ResizeTensor(output, [input.Dims[0], hh, hw, filter.Dims[0]]);
        }
        if (input.Type != TfLiteType.Float32)
        {
            int ow0 = 0, oh0 = 0;
            data.Padding = PaddingUtil.ComputePaddingHeightWidth(p.StrideHeight, p.StrideWidth, p.DilationHeightFactor,
                p.DilationWidthFactor, input.Dims[1], input.Dims[2], filter.Dims[1], filter.Dims[2], p.Padding, out oh0, out ow0);
            var rs = context.ResizeTensor(output, [input.Dims[0], oh0, ow0, filter.Dims[0]]);
            if (rs != TfLiteStatus.Ok) return rs;
            if (input.Type == TfLiteType.Int16)
            {
                EnsureMsg(filter.Type == TfLiteType.Int8, $"CONV_2D int16 x {filter.Type.GetName()} is not supported yet by the C# port.");
                output.Type = TfLiteType.Int16;
                if (bias != null) Ensure(bias.Type is TfLiteType.Int32 or TfLiteType.Int64);
                int oc = filter.Dims[0];
                data.Int16Mult = new int[oc];
                data.Int16Shift = new int[oc];
                PopulateConvolutionQuantizationParams(input, filter, bias, output, p.Activation, out _, out _,
                    out data.ActMin, out data.ActMax, data.Int16Mult, data.Int16Shift, oc);
                data.Int16Acc32 = Int16Kernels.UseInt32Accumulator(bias, p.QuantizedBiasType);
                node.Temporaries = [];
                return TfLiteStatus.Ok;
            }
            data.Quant ??= new QuantConv.Data();
            QuantConv.Prepare(input, filter, bias, output, p, data.Groups, data.Quant,
                !context.CpuBackendContext.ExactRequantization && !PackedDispatch.UnpackedFilter,
                ruy: !context.CpuBackendContext.ExactRequantization && PackedDispatch.UnpackedFilter);
            node.Temporaries = [];
            return TfLiteStatus.Ok;
        }
        EnsureTypesEq(filter.Type, TfLiteType.Float32);
        output.Type = TfLiteType.Float32;
        if (bias != null)
        {
            EnsureTypesEq(bias.Type, TfLiteType.Float32);
            EnsureEq(bias.NumElements, (long)filter.Dims[0]);
        }

        int channelsOut = filter.Dims[0];
        int width = input.Dims[2], height = input.Dims[1];
        int filterWidth = filter.Dims[2], filterHeight = filter.Dims[1];
        int batches = input.Dims[0];
        data.Padding = PaddingUtil.ComputePaddingHeightWidth(p.StrideHeight, p.StrideWidth, p.DilationHeightFactor,
            p.DilationWidthFactor, height, width, filterHeight, filterWidth, p.Padding, out int outHeight, out int outWidth);

        // im2col is needed unless this is a plain 1x1, stride-1, non-grouped convolution.
        bool oneByOne = filterWidth == 1 && filterHeight == 1 && p.StrideWidth == 1 && p.StrideHeight == 1 &&
                        p.DilationWidthFactor == 1 && p.DilationHeightFactor == 1 && data.Groups == 1;
        data.NeedIm2Col = !oneByOne;
        bool direct = false;
        if (data.NeedIm2Col && DirectSmallC.Applies(input, filter, p, data.Groups) && IsConstantTensor(filter) &&
            (bias == null || IsConstantTensor(bias)))
        {
            if (data.DirectSource != (nint)filter.Data || data.DirectW == null)
            {
                DirectSmallC.Pack(filter, bias, out data.DirectW, out data.DirectBias);
                data.DirectSource = (nint)filter.Data;
            }
            direct = true;
            data.NeedIm2Col = false;
            node.Temporaries = [];
        }
        else if (data.NeedIm2Col)
        {
            if (data.Im2ColId < 0) context.AddTensors(1, out data.Im2ColId);
            node.Temporaries = [data.Im2ColId];
            var im2col = context.GetTensor(data.Im2ColId);
            im2col.Type = TfLiteType.Float32;
            im2col.AllocationType = TfLiteAllocationType.ArenaRw;
            int k = filterHeight * filterWidth * filterInputChannel;
            var shape = new[] { outHeight * outWidth, k };
            if (!im2col.Dims.AsSpan().SequenceEqual(shape)) context.ResizeTensor(im2col, shape);
            else if (im2col.Bytes == 0) context.ResizeTensor(im2col, shape);
        }
        else
        {
            node.Temporaries = [];
        }
        if (!direct) { data.DirectW = null; data.DirectSource = 0; }

        // Pack the filter per group.
        int cg = channelsOut / data.Groups;
        int kg = filterHeight * filterWidth * filterInputChannel;
        if (data.Packed.Length != data.Groups)
        {
            foreach (var pm in data.Packed) pm.Dispose();
            data.Packed = new PackedMatrix[data.Groups];
            for (int g = 0; g < data.Groups; g++) data.Packed[g] = new PackedMatrix();
            data.PackedSource = 0;
        }
        var xnn = context.CpuBackendContext.ExactRequantization ? XnnGemmKind.None : XnnKind(filter, p, data.Groups);
        if (IsConstantTensor(filter) && (data.PackedSource != (nint)filter.Data || data.Packed[0].Xnn != xnn))
        {
            for (int g = 0; g < data.Groups; g++)
                data.Packed[g].PackRowMajorNK((float*)filter.Data + (long)g * cg * kg, cg, kg, kg, xnn, filterInputChannel);
            data.PackedSource = (nint)filter.Data;
        }
        else if (!IsConstantTensor(filter))
        {
            data.PackedSource = 0;
        }

        return context.ResizeTensor(output, [batches, outHeight, outWidth, channelsOut]);
    }

    private static TfLiteStatus Eval(TfLiteContext context, TfLiteNode node)
    {
        var p = (TfLiteConvParams)node.BuiltinData!;
        var data = (OpData)node.UserData!;
        var input = GetInput(context, node, 0);
        var filter = GetInput(context, node, 1);
        bool hasBias = node.Inputs.Length == 3 && node.Inputs[2] >= 0;
        var bias = hasBias ? GetInput(context, node, 2) : null;
        var output = GetOutput(context, node, 0);

        if (data.DwParams != null)
        {
            if (input.Type == TfLiteType.Int8)
                QuantDepthwise.Eval(input, data.DwFilter!, bias, output, data.DwParams, data.Padding, data.DwMultiplier, data.DwQuant!,
                    context.CpuBackendContext);
            else
            {
                float dmin, dmax;
                if (context.CpuBackendContext.ExactRequantization) CalculateActivationRange(p.Activation, out dmin, out dmax);
                else XnnActivationRange(node, p.Activation, out dmin, out dmax);
                DepthwiseConvKernel.DepthwiseConvFloat(input, data.DwFilter!, bias, output, data.DwParams, data.Padding, data.DwMultiplier,
                    dmin, dmax, context.CpuBackendContext);
            }
            return TfLiteStatus.Ok;
        }
        if (data.Qd8 != null)
        {
            ConvQd8.Eval(context, p, data.Padding, input, filter, bias!, output, data.Qd8, node);
            return TfLiteStatus.Ok;
        }
        if (input.Type == TfLiteType.Float32 && filter.Type != TfLiteType.Float32)
        {
            HybridConv.Eval(context, p, data.Padding, input, filter, bias, output, data.Hybrid!);
            return TfLiteStatus.Ok;
        }
        if (input.Type == TfLiteType.Int16)
        {
            Int16Kernels.Conv(input, filter, bias, output, p, data.Padding, data.Int16Mult!, data.Int16Shift!, data.ActMin, data.ActMax,
                data.Int16Acc32);
            return TfLiteStatus.Ok;
        }
        if (input.Type != TfLiteType.Float32)
        {
            QuantConv.Eval(context, input, filter, output, p, data.Padding, data.Quant!);
            return TfLiteStatus.Ok;
        }
        if (context.CpuBackendContext.ExactRequantization)
        {
            EvalFloatExact(data, p, input, filter, bias, output, context.CpuBackendContext);
            return TfLiteStatus.Ok;
        }
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], inC = input.Dims[3];
        int fh = filter.Dims[1], fw = filter.Dims[2], fc = filter.Dims[3];
        int outH = output.Dims[1], outW = output.Dims[2], outC = output.Dims[3];
        int groups = data.Groups;
        int cg = outC / groups;
        int kg = fh * fw * fc;
        if (data.PackedSource == 0)
            for (int g = 0; g < groups; g++)
                data.Packed[g].PackRowMajorNK((float*)filter.Data + (long)g * cg * kg, cg, kg, kg, XnnKind(filter, p, groups), fc);

        XnnActivationRange(node, p.Activation, out float min, out float max);
        float* inData = (float*)input.Data;
        float* outData = (float*)output.Data;
        float* biasData = bias != null ? (float*)bias.Data : null;
        var ctx = context.CpuBackendContext;

        if (data.DirectW != null)
        {
            DirectSmallC.Eval(input, output, p, filter.Dims[1], filter.Dims[2], data.Padding, data.DirectW, data.DirectBias!, min, max, ctx);
            return TfLiteStatus.Ok;
        }
        if (!data.NeedIm2Col)
        {
            int m = batches * outH * outW;
            Gemm.Run(m, outC, inC, inData, inC, data.Packed[0], outData, outC, biasData, min, max, ctx, biasFirst: !ctx.ExactRequantization);
            return TfLiteStatus.Ok;
        }

        float* col = (float*)GetTemporary(context, node, 0).Data;
        int rows = outH * outW;
        for (int b = 0; b < batches; b++)
        {
            float* inB = inData + (long)b * inH * inW * inC;
            float* outB = outData + (long)b * rows * outC;
            for (int g = 0; g < groups; g++)
            {
                Im2Col(inB, inH, inW, inC, g * fc, fc, fh, fw, p.StrideHeight, p.StrideWidth,
                    p.DilationHeightFactor, p.DilationWidthFactor, data.Padding.Height, data.Padding.Width,
                    outH, outW, col, ctx);
                // Port note: outside exact mode the chains start at the bias (XNNPACK's IGEMM, upstream's default CPU
                // path; im2col's (ky, kx, ic) order is its indirection order and padded taps add zero).
                Gemm.Run(rows, cg, kg, col, kg, data.Packed[g], outB + g * cg, outC,
                    biasData != null ? biasData + g * cg : null, min, max, ctx, biasFirst: !ctx.ExactRequantization);
            }
        }
        return TfLiteStatus.Ok;
    }

    /// <summary>
    /// Exact mode, float: conv.cc EvalFloat as upstream's x86 builds run it with one thread (recommended_num_threads
    /// == 1 disables the multithreaded Eigen kernel, as do dilations): kGenericOptimized, optimized_ops::Conv, i.e.
    /// im2col over the whole batch (zeros in the padding) and cpu_backend_gemm (Eigen, <see cref="EigenGemm"/>) of the
    /// filter [out_c, k] with the patches [k, pixels], then BiasAndClamp; grouped convolutions run kReference
    /// (reference_ops::Conv).
    /// Port note: with more threads upstream runs multithreaded_ops::Conv (Eigen's SpatialConvolution / tensor
    /// contraction on its thread pool), whose block sizes and inner-dimension sharding depend on the thread count and
    /// Eigen's cost model; exact mode keeps the one-thread order for any thread count, so its results do not depend
    /// on it. The im2col-oversized fallback (kReference) is not reproduced.
    /// </summary>
    private static void EvalFloatExact(OpData data, TfLiteConvParams p, TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias,
        TfLiteTensor output, CpuBackendContext ctx)
    {
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], inC = input.Dims[3];
        int fh = filter.Dims[1], fw = filter.Dims[2], fc = filter.Dims[3];
        int outH = output.Dims[1], outW = output.Dims[2], outC = output.Dims[3];
        CalculateActivationRange(p.Activation, out float min, out float max);
        float* inData = (float*)input.Data, outData = (float*)output.Data, w = (float*)filter.Data;
        float* biasData = bias != null ? (float*)bias.Data : null;
        if (data.Groups != 1)
        {
            ReferenceConvFloat(inData, w, biasData, outData, batches, inH, inW, inC, fh, fw, fc, outH, outW, outC, data.Groups, p,
                data.Padding, min, max);
            return;
        }
        int k = fh * fw * fc;
        long rows = (long)outH * outW, pixels = batches * rows;
        bool needIm2Col = fh != 1 || fw != 1 || p.StrideHeight != 1 || p.StrideWidth != 1 || p.DilationHeightFactor != 1 ||
                          p.DilationWidthFactor != 1;
        float* gemmIn = inData;
        if (needIm2Col)
        {
            gemmIn = (float*)data.ExactCol.Ensure(pixels * k * sizeof(float));
            for (int b = 0; b < batches; b++)
                Im2Col(inData + (long)b * inH * inW * inC, inH, inW, inC, 0, inC, fh, fw, p.StrideHeight, p.StrideWidth,
                    p.DilationHeightFactor, p.DilationWidthFactor, data.Padding.Height, data.Padding.Width, outH, outW,
                    gemmIn + b * rows * k, ctx);
        }
        // cpu_backend_gemm then BiasAndClamp (applied per gebp tile).
        EigenGemm.Run(w, gemmIn, outData, outC, k, checked((int)pixels), data.EigenScratch, IsConstantTensor(filter), ctx, biasData, min, max);
        long total = pixels * outC;
        if (biasData == null)
        {
            for (long i = 0; i < total; i++) outData[i] = MathF.Max(MathF.Min(outData[i], max), min);
        }
    }

    /// <summary>reference_ops::Conv (float): per output, the in-image taps summed from 0 in (ky, kx, ic) order, then
    /// ActivationFunctionWithMinMax(total + bias).</summary>
    private static void ReferenceConvFloat(float* input, float* filter, float* bias, float* output, int batches, int inH, int inW,
        int inC, int fh, int fw, int fc, int outH, int outW, int outC, int groups, TfLiteConvParams p, TfLitePaddingValues pad,
        float min, float max)
    {
        int perGroup = outC / groups;
        for (int b = 0; b < batches; b++)
            for (int oy = 0; oy < outH; oy++)
                for (int ox = 0; ox < outW; ox++)
                {
                    int iy0 = oy * p.StrideHeight - pad.Height, ix0 = ox * p.StrideWidth - pad.Width;
                    for (int oc = 0; oc < outC; oc++)
                    {
                        int g = oc / perGroup;
                        float total = 0f;
                        for (int ky = 0; ky < fh; ky++)
                        {
                            int iy = iy0 + p.DilationHeightFactor * ky;
                            for (int kx = 0; kx < fw; kx++)
                            {
                                int ix = ix0 + p.DilationWidthFactor * kx;
                                if ((uint)iy >= (uint)inH || (uint)ix >= (uint)inW) continue;
                                float* xin = input + (((long)b * inH + iy) * inW + ix) * inC + g * fc;
                                float* wf = filter + (((long)oc * fh + ky) * fw + kx) * fc;
                                for (int ic = 0; ic < fc; ic++) total += xin[ic] * wf[ic];
                            }
                        }
                        float bv = bias != null ? bias[oc] : 0f;
                        output[(((long)b * outH + oy) * outW + ox) * outC + oc] = ActivationFunctionWithMinMax(total + bv, min, max);
                    }
                }
    }

    private struct Im2ColTask : IRangeTask
    {
        public int cCount, cStart, dilH, dilW, fh, fw, inC, inH, inW, k, outW, padH, padW, strideH, strideW;
        public float* col, input;
        public void Run(long start__, long end__) => Body((int)start__, (int)end__);

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private readonly void Body(int y0, int y1)
        {
            // Copy fields to locals so the JIT can enregister them (stores through pointers may alias `this`).
            var cCount = this.cCount;
            var cStart = this.cStart;
            var dilH = this.dilH;
            var dilW = this.dilW;
            var fh = this.fh;
            var fw = this.fw;
            var inC = this.inC;
            var inH = this.inH;
            var inW = this.inW;
            var k = this.k;
            var outW = this.outW;
            var padH = this.padH;
            var padW = this.padW;
            var strideH = this.strideH;
            var strideW = this.strideW;
            var col = this.col;
            var input = this.input;
            for (int oy = y0; oy < y1; oy++)
            {
                for (int ox = 0; ox < outW; ox++)
                {
                    float* dst = col + ((long)oy * outW + ox) * k;
                    int iy0 = oy * strideH - padH;
                    int ix0 = ox * strideW - padW;
                    bool rowContiguous = cCount == inC && dilW == 1 && ix0 >= 0 && ix0 + fw <= inW;
                    for (int ky = 0; ky < fh; ky++)
                    {
                        int iy = iy0 + ky * dilH;
                        if (rowContiguous)
                        {
                            // All fw taps of this filter row are adjacent in the input: one copy of fw*inC floats.
                            float* d0 = dst + ky * fw * cCount;
                            int len = fw * cCount;
                            if ((uint)iy < (uint)inH) CopyShort(input + ((long)iy * inW + ix0) * inC, d0, len);
                            else new Span<float>(d0, len).Clear();
                            continue;
                        }
                        for (int kx = 0; kx < fw; kx++)
                        {
                            int ix = ix0 + kx * dilW;
                            float* d = dst + (ky * fw + kx) * cCount;
                            if ((uint)iy < (uint)inH && (uint)ix < (uint)inW)
                            {
                                float* s = input + (((long)iy * inW + ix) * inC) + cStart;
                                if (cCount <= 4) for (int q = 0; q < cCount; q++) d[q] = s[q];
                                else new ReadOnlySpan<float>(s, cCount).CopyTo(new Span<float>(d, cCount));
                            }
                            else if (cCount <= 4) for (int q = 0; q < cCount; q++) d[q] = 0f;
                            else
                            {
                                new Span<float>(d, cCount).Clear();
                            }
                        }
                    }
                }
            }
        }
    }

    /// <summary>Copies a short float run without the call overhead of Memmove (masked AVX-512 tail).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void CopyShort(float* src, float* dst, int len)
    {
        if (!System.Runtime.Intrinsics.X86.Avx512F.IsSupported || len > 64)
        {
            new ReadOnlySpan<float>(src, len).CopyTo(new Span<float>(dst, len));
            return;
        }
        int i = 0;
        for (; i <= len - 16; i += 16) System.Runtime.Intrinsics.Vector512.Store(System.Runtime.Intrinsics.Vector512.Load(src + i), dst + i);
        if (i < len)
        {
            var m = DepthwiseConvKernel.PartialMask(len - i);
            System.Runtime.Intrinsics.X86.Avx512F.MaskStore(dst + i, m,
                System.Runtime.Intrinsics.X86.Avx512F.MaskLoad(src + i, m, System.Runtime.Intrinsics.Vector512<float>.Zero));
        }
    }

    /// <summary>Port of optimized_ops::Im2col / DilatedIm2col (zero padding for float).</summary>
    internal static void Im2Col(float* input, int inH, int inW, int inC, int cStart, int cCount,
        int fh, int fw, int strideH, int strideW, int dilH, int dilW, int padH, int padW,
        int outH, int outW, float* col, CpuBackendContext ctx)
    {
        int k = fh * fw * cCount;
        long work = (long)outH * outW * k;
        int threads = ctx.EffectiveNumThreads;
        var task = new Im2ColTask { cCount = cCount, cStart = cStart, col = col, dilH = dilH, dilW = dilW, fh = fh, fw = fw, inC = inC, inH = inH, inW = inW, input = input, k = k, outW = outW, padH = padH, padW = padW, strideH = strideH, strideW = strideW };
        if (threads <= 1 || work < 1 << 16 || outH < 2) { task.Run(0, outH); return; }
        int tasks = Math.Min(threads, outH);
        ctx.ExecuteRanges(tasks, outH, ref task);
    }
}

/// <summary>
/// Float CONV_2D with few input channels (the 3-channel stem convolution of image models), computed directly:
/// eight (or four) output pixels x 32 output channels per step, one broadcast input value per filter tap; pixels with
/// padded taps in groups of four through per-tap pointers.
/// </summary>
/// <remarks>
/// Port note: upstream's builtin float conv runs im2col + GEMM for these layers (XNNPACK has a dedicated HWC
/// kernel). With K = fh·fw·C ≤ 36 the im2col buffer costs about as much as the GEMM itself, so this path skips it.
/// The products are the same; the accumulation order differs (within the float tolerance).
/// </remarks>
internal static unsafe class DirectSmallC
{
    public static bool Applies(TfLiteTensor input, TfLiteTensor filter, TfLiteConvParams p, int groups) =>
        Avx512F.IsSupported && groups == 1 && input.Dims[3] <= 4 && p.DilationHeightFactor == 1 && p.DilationWidthFactor == 1 &&
        filter.Dims[1] * filter.Dims[2] * filter.Dims[3] <= 64 && input.Type == TfLiteType.Float32;

    public static void Pack(TfLiteTensor filter, TfLiteTensor? bias, out float[] packedW, out float[] packedBias)
    {
        int outC = filter.Dims[0], taps = filter.Dims[1] * filter.Dims[2] * filter.Dims[3];
        int outCp = (outC + 31) & ~31;
        var w = new float[taps * outCp];
        float* f = (float*)filter.Data;
        // OHWI -> [tap = (ky, kx, ic)][oc]
        for (int oc = 0; oc < outC; oc++)
            for (int t = 0; t < taps; t++) w[t * outCp + oc] = f[(long)oc * taps + t];
        var bv = new float[outCp];
        if (bias != null) new ReadOnlySpan<float>((float*)bias.Data, outC).CopyTo(bv);
        packedW = w;
        packedBias = bv;
    }

    private struct Args
    {
        public float* In, W, Bias, Out;
        public int InH, InW, InC, Fh, Fw, OutH, OutW, OutC, OutCp, Sh, Sw, PadH, PadW;
        public float Lo, Hi;
    }

    private struct RowsTask : IRangeTask
    {
        public Args A;
        public void Run(long start, long end) => Rows(in A, (int)start, (int)end);
    }

    /// <summary>The FMA chains of XNNPACK's IGEMM (bias first, taps in (ky, kx, ic) order), with its FTZ + DAZ.</summary>
    public static void Eval(TfLiteTensor input, TfLiteTensor output, TfLiteConvParams p, int fh, int fw, TfLitePaddingValues pad,
        float[] packedW, float[] packedBias, float lo, float hi, CpuBackendContext ctx)
    {
        using var ftz = XnnFpu.Enter();
        fixed (float* w = packedW) fixed (float* bv = packedBias)
        {
            var a = new Args
            {
                In = (float*)input.Data, W = w, Bias = bv, Out = (float*)output.Data,
                InH = input.Dims[1], InW = input.Dims[2], InC = input.Dims[3], Fh = fh, Fw = fw,
                OutH = output.Dims[1], OutW = output.Dims[2], OutC = output.Dims[3], OutCp = packedBias.Length,
                Sh = p.StrideHeight, Sw = p.StrideWidth, PadH = pad.Height, PadW = pad.Width, Lo = lo, Hi = hi,
            };
            int taps = packedW.Length / a.OutCp;
            int totalRows = input.Dims[0] * a.OutH;
            int threads = ctx.EffectiveNumThreads;
            long work = (long)totalRows * a.OutW * a.OutCp * taps;
            if (threads <= 1 || work < 1 << 16 || totalRows < 2) Rows(in a, 0, totalRows);
            else
            {
                var task = new RowsTask { A = a };
                ctx.ExecuteRanges(Math.Min(threads, totalRows), totalRows, ref task);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Rows(in Args a, int r0, int r1)
    {
        int inH = a.InH, inW = a.InW, inC = a.InC, fh = a.Fh, fw = a.Fw, outH = a.OutH, outW = a.OutW, outC = a.OutC, outCp = a.OutCp;
        int sh = a.Sh, sw = a.Sw, padH = a.PadH, padW = a.PadW;
        var lo = Vector512.Create(a.Lo);
        var hi = Vector512.Create(a.Hi);
        long px = (long)sw * inC;
        int* group = stackalloc int[4];
        float** ptrs = stackalloc float*[4 * fh * fw];
        float* zero = stackalloc float[4];
        for (int i = 0; i < 4; i++) zero[i] = 0f;
        for (int r = r0; r < r1; r++)
        {
            int b = r / outH, oy = r % outH;
            int iy0 = oy * sh - padH;
            int kys = 0, kye = fh;
            while (kys < fh && iy0 + kys < 0) kys++;
            while (kye > kys && iy0 + kye - 1 >= inH) kye--;
            float* inB = a.In + (long)b * inH * inW * inC;
            float* orow = a.Out + (long)r * outW * outC;
            // Outputs whose taps are all inside the image horizontally: ox in [oxa, oxb).
            int oxa = Math.Min(outW, (padW + sw - 1) / sw);
            int lastX = inW - fw + padW;
            int oxb = lastX < 0 ? oxa : Math.Max(oxa, Math.Min(outW, lastX / sw + 1));
            for (int cb = 0; cb < outCp; cb += 32)
            {
                var b0 = Vector512.Load(a.Bias + cb);
                var b1 = Vector512.Load(a.Bias + cb + 16);
                // Rows with vertically padded taps, and the pixels left and right of [oxa, oxb), run in groups of four
                // through per-tap pointers (padded taps multiply zeros, like XNNPACK's zero buffer: that only matters
                // for a -0 accumulator, possible under FTZ).
                bool vpad = kys != 0 || kye != fh;
                int fa = vpad ? 0 : oxa, fb = vpad ? 0 : oxa;
                if (!vpad)
                {
                    int ox = oxa;
                    if (outC - cb <= 16)
                    {
                        // At most 16 channels left: eight pixels x 16 channels per step (no FMAs on padding).
                        if (px == 6) ox = Run8x16<P6>(inB, a.W + cb, orow + cb, iy0, ox, oxb, kys, kye, fw * inC, inW, inC, sw, padW, outCp, outC, outC - cb, b0, lo, hi);
                        else if (px == 3) ox = Run8x16<P3>(inB, a.W + cb, orow + cb, iy0, ox, oxb, kys, kye, fw * inC, inW, inC, sw, padW, outCp, outC, outC - cb, b0, lo, hi);
                        else
                            for (; ox + 8 <= oxb; ox += 8)
                                Row8x16(inB, a.W + cb, orow + (long)ox * outC + cb, iy0, ox * sw - padW, kys, kye, fw * inC,
                                    inW, inC, outCp, outC, outC - cb, px, b0, lo, hi);
                    }
                    else if (px == 6) ox = Run8x32<P6>(inB, a.W + cb, orow + cb, iy0, ox, oxb, kys, kye, fw * inC, inW, inC, sw, padW, outCp, outC, outC - cb, b0, b1, lo, hi);
                    else if (px == 3) ox = Run8x32<P3>(inB, a.W + cb, orow + cb, iy0, ox, oxb, kys, kye, fw * inC, inW, inC, sw, padW, outCp, outC, outC - cb, b0, b1, lo, hi);
                    for (; ox + 4 <= oxb; ox += 4)
                    {
                        Vector512<float> c00 = b0, c01 = b1, c10 = b0, c11 = b1, c20 = b0, c21 = b1, c30 = b0, c31 = b1;
                        for (int ky = kys; ky < kye; ky++)
                        {
                            float* xr = inB + ((long)(iy0 + ky) * inW + ox * sw - padW) * inC;
                            float* wr = a.W + (long)ky * fw * inC * outCp + cb;
                            for (int t = 0; t < fw * inC; t++)
                            {
                                var w0 = Vector512.Load(wr + (long)t * outCp);
                                var w1 = Vector512.Load(wr + (long)t * outCp + 16);
                                // Tap t = kx·inC + ic reads x at (ix0 + kx)·inC + ic = xr[t] for the first pixel.
                                var x0 = Vector512.Create(xr[t]); c00 = Vector512.FusedMultiplyAdd(x0, w0, c00); c01 = Vector512.FusedMultiplyAdd(x0, w1, c01);
                                var x1 = Vector512.Create(xr[t + px]); c10 = Vector512.FusedMultiplyAdd(x1, w0, c10); c11 = Vector512.FusedMultiplyAdd(x1, w1, c11);
                                var x2 = Vector512.Create(xr[t + 2 * px]); c20 = Vector512.FusedMultiplyAdd(x2, w0, c20); c21 = Vector512.FusedMultiplyAdd(x2, w1, c21);
                                var x3 = Vector512.Create(xr[t + 3 * px]); c30 = Vector512.FusedMultiplyAdd(x3, w0, c30); c31 = Vector512.FusedMultiplyAdd(x3, w1, c31);
                            }
                        }
                        Store(orow + (long)ox * outC + cb, outC - cb, c00, c01, lo, hi);
                        Store(orow + (long)(ox + 1) * outC + cb, outC - cb, c10, c11, lo, hi);
                        Store(orow + (long)(ox + 2) * outC + cb, outC - cb, c20, c21, lo, hi);
                        Store(orow + (long)(ox + 3) * outC + cb, outC - cb, c30, c31, lo, hi);
                    }
                    fb = ox;
                }
                // The other pixels: [0, fa) and [fb, outW).
                int n = 0;
                for (int ox = 0; ; ox++)
                {
                    if (ox == fa) ox = fb;
                    if (ox >= outW) break;
                    group[n++] = ox;
                    if (n < 4) continue;
                    Group4(in a, inB, iy0, group, 4, ptrs, zero, a.W + cb, orow + cb, b0, b1, lo, hi, outC - cb);
                    n = 0;
                }
                if (n > 0) Group4(in a, inB, iy0, group, n, ptrs, zero, a.W + cb, orow + cb, b0, b1, lo, hi, outC - cb);
            }
        }
    }

    private interface IPixelStride { static abstract int Value { get; } }
    private struct P3 : IPixelStride { public static int Value => 3; }
    private struct P6 : IPixelStride { public static int Value => 6; }

    /// <summary>Eight-pixel blocks of [ox, oxb) x 32 channels, then a four-pixel block, with the pixel stride
    /// (stride · inC floats) a constant, so the eight broadcasts per tap use fixed displacements and the loop carries
    /// only two pointers; returns the first pixel not done.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int Run8x32<TP>(float* inB, float* w, float* orow, int iy0, int ox, int oxb, int kys, int kye, int rowTaps, int inW,
        int inC, int sw, int padW, int outCp, int outC, int cols, Vector512<float> b0, Vector512<float> b1, Vector512<float> lo,
        Vector512<float> hi) where TP : struct, IPixelStride
    {
        int P = TP.Value;
        for (; ox + 8 <= oxb; ox += 8)
        {
            Vector512<float> c00 = b0, c01 = b1, c10 = b0, c11 = b1, c20 = b0, c21 = b1, c30 = b0, c31 = b1;
            Vector512<float> c40 = b0, c41 = b1, c50 = b0, c51 = b1, c60 = b0, c61 = b1, c70 = b0, c71 = b1;
            for (int ky = kys; ky < kye; ky++)
            {
                float* x = inB + ((long)(iy0 + ky) * inW + ox * sw - padW) * inC;
                float* wp = w + (long)ky * rowTaps * outCp;
                float* xe = x + rowTaps;
                for (; x < xe; x++, wp += outCp)
                {
                    var w0 = Vector512.Load(wp);
                    var w1 = Vector512.Load(wp + 16);
                    var v = Vector512.Create(x[0]); c00 = Vector512.FusedMultiplyAdd(v, w0, c00); c01 = Vector512.FusedMultiplyAdd(v, w1, c01);
                    v = Vector512.Create(x[P]); c10 = Vector512.FusedMultiplyAdd(v, w0, c10); c11 = Vector512.FusedMultiplyAdd(v, w1, c11);
                    v = Vector512.Create(x[2 * P]); c20 = Vector512.FusedMultiplyAdd(v, w0, c20); c21 = Vector512.FusedMultiplyAdd(v, w1, c21);
                    v = Vector512.Create(x[3 * P]); c30 = Vector512.FusedMultiplyAdd(v, w0, c30); c31 = Vector512.FusedMultiplyAdd(v, w1, c31);
                    v = Vector512.Create(x[4 * P]); c40 = Vector512.FusedMultiplyAdd(v, w0, c40); c41 = Vector512.FusedMultiplyAdd(v, w1, c41);
                    v = Vector512.Create(x[5 * P]); c50 = Vector512.FusedMultiplyAdd(v, w0, c50); c51 = Vector512.FusedMultiplyAdd(v, w1, c51);
                    v = Vector512.Create(x[6 * P]); c60 = Vector512.FusedMultiplyAdd(v, w0, c60); c61 = Vector512.FusedMultiplyAdd(v, w1, c61);
                    v = Vector512.Create(x[7 * P]); c70 = Vector512.FusedMultiplyAdd(v, w0, c70); c71 = Vector512.FusedMultiplyAdd(v, w1, c71);
                }
            }
            float* d = orow + (long)ox * outC;
            Store(d, cols, c00, c01, lo, hi); d += outC;
            Store(d, cols, c10, c11, lo, hi); d += outC;
            Store(d, cols, c20, c21, lo, hi); d += outC;
            Store(d, cols, c30, c31, lo, hi); d += outC;
            Store(d, cols, c40, c41, lo, hi); d += outC;
            Store(d, cols, c50, c51, lo, hi); d += outC;
            Store(d, cols, c60, c61, lo, hi); d += outC;
            Store(d, cols, c70, c71, lo, hi);
        }
        if (ox + 4 <= oxb)
        {
            Vector512<float> c00 = b0, c01 = b1, c10 = b0, c11 = b1, c20 = b0, c21 = b1, c30 = b0, c31 = b1;
            for (int ky = kys; ky < kye; ky++)
            {
                float* x = inB + ((long)(iy0 + ky) * inW + ox * sw - padW) * inC;
                float* wp = w + (long)ky * rowTaps * outCp;
                float* xe = x + rowTaps;
                for (; x < xe; x++, wp += outCp)
                {
                    var w0 = Vector512.Load(wp);
                    var w1 = Vector512.Load(wp + 16);
                    var v = Vector512.Create(x[0]); c00 = Vector512.FusedMultiplyAdd(v, w0, c00); c01 = Vector512.FusedMultiplyAdd(v, w1, c01);
                    v = Vector512.Create(x[P]); c10 = Vector512.FusedMultiplyAdd(v, w0, c10); c11 = Vector512.FusedMultiplyAdd(v, w1, c11);
                    v = Vector512.Create(x[2 * P]); c20 = Vector512.FusedMultiplyAdd(v, w0, c20); c21 = Vector512.FusedMultiplyAdd(v, w1, c21);
                    v = Vector512.Create(x[3 * P]); c30 = Vector512.FusedMultiplyAdd(v, w0, c30); c31 = Vector512.FusedMultiplyAdd(v, w1, c31);
                }
            }
            float* d = orow + (long)ox * outC;
            Store(d, cols, c00, c01, lo, hi); d += outC;
            Store(d, cols, c10, c11, lo, hi); d += outC;
            Store(d, cols, c20, c21, lo, hi); d += outC;
            Store(d, cols, c30, c31, lo, hi);
            ox += 4;
        }
        return ox;
    }

    /// <summary><see cref="Run8x32{TP}"/> for at most 16 channels: eight-pixel blocks x 16 channels.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int Run8x16<TP>(float* inB, float* w, float* orow, int iy0, int ox, int oxb, int kys, int kye, int rowTaps, int inW,
        int inC, int sw, int padW, int outCp, int outC, int cols, Vector512<float> b0, Vector512<float> lo, Vector512<float> hi)
        where TP : struct, IPixelStride
    {
        int P = TP.Value;
        for (; ox + 8 <= oxb; ox += 8)
        {
            Vector512<float> c0 = b0, c1 = b0, c2 = b0, c3 = b0, c4 = b0, c5 = b0, c6 = b0, c7 = b0;
            for (int ky = kys; ky < kye; ky++)
            {
                float* x = inB + ((long)(iy0 + ky) * inW + ox * sw - padW) * inC;
                float* wp = w + (long)ky * rowTaps * outCp;
                float* xe = x + rowTaps;
                for (; x < xe; x++, wp += outCp)
                {
                    var wv = Vector512.Load(wp);
                    c0 = Vector512.FusedMultiplyAdd(Vector512.Create(x[0]), wv, c0);
                    c1 = Vector512.FusedMultiplyAdd(Vector512.Create(x[P]), wv, c1);
                    c2 = Vector512.FusedMultiplyAdd(Vector512.Create(x[2 * P]), wv, c2);
                    c3 = Vector512.FusedMultiplyAdd(Vector512.Create(x[3 * P]), wv, c3);
                    c4 = Vector512.FusedMultiplyAdd(Vector512.Create(x[4 * P]), wv, c4);
                    c5 = Vector512.FusedMultiplyAdd(Vector512.Create(x[5 * P]), wv, c5);
                    c6 = Vector512.FusedMultiplyAdd(Vector512.Create(x[6 * P]), wv, c6);
                    c7 = Vector512.FusedMultiplyAdd(Vector512.Create(x[7 * P]), wv, c7);
                }
            }
            float* d = orow + (long)ox * outC;
            Store16(d, cols, c0, lo, hi); d += outC;
            Store16(d, cols, c1, lo, hi); d += outC;
            Store16(d, cols, c2, lo, hi); d += outC;
            Store16(d, cols, c3, lo, hi); d += outC;
            Store16(d, cols, c4, lo, hi); d += outC;
            Store16(d, cols, c5, lo, hi); d += outC;
            Store16(d, cols, c6, lo, hi); d += outC;
            Store16(d, cols, c7, lo, hi);
        }
        return ox;
    }

    /// <summary>
    /// Up to four output pixels <paramref name="group"/>[0..n) of one row x 32 channels (a short group repeats its last
    /// pixel): the full chain of every pixel (bias, then every tap in (ky, kx, ic) order), taps outside the image reading
    /// zeros.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Group4(in Args a, float* inB, int iy0, int* group, int n, float** ptrs, float* zero, float* w, float* orow,
        Vector512<float> b0, Vector512<float> b1, Vector512<float> lo, Vector512<float> hi, int cols)
    {
        int fh = a.Fh, fw = a.Fw, inC = a.InC, inH = a.InH, inW = a.InW, outCp = a.OutCp;
        int taps = fh * fw;
        for (int q = 0; q < 4; q++)
        {
            int ix0 = group[Math.Min(q, n - 1)] * a.Sw - a.PadW;
            float** row = ptrs + q * taps;
            for (int ky = 0; ky < fh; ky++)
                for (int kx = 0; kx < fw; kx++)
                {
                    int iy = iy0 + ky, ix = ix0 + kx;
                    row[ky * fw + kx] = (uint)iy < (uint)inH && (uint)ix < (uint)inW ? inB + ((long)iy * inW + ix) * inC : zero;
                }
        }
        float** p0 = ptrs, p1 = ptrs + taps, p2 = ptrs + 2 * taps, p3 = ptrs + 3 * taps;
        Vector512<float> c00 = b0, c01 = b1, c10 = b0, c11 = b1, c20 = b0, c21 = b1, c30 = b0, c31 = b1;
        for (int t = 0; t < taps; t++)
        {
            float* x0p = p0[t], x1p = p1[t], x2p = p2[t], x3p = p3[t];
            float* wt = w + (long)t * inC * outCp;
            for (int ic = 0; ic < inC; ic++)
            {
                var w0 = Vector512.Load(wt + (long)ic * outCp);
                var w1 = Vector512.Load(wt + (long)ic * outCp + 16);
                var x0 = Vector512.Create(x0p[ic]); c00 = Vector512.FusedMultiplyAdd(x0, w0, c00); c01 = Vector512.FusedMultiplyAdd(x0, w1, c01);
                var x1 = Vector512.Create(x1p[ic]); c10 = Vector512.FusedMultiplyAdd(x1, w0, c10); c11 = Vector512.FusedMultiplyAdd(x1, w1, c11);
                var x2 = Vector512.Create(x2p[ic]); c20 = Vector512.FusedMultiplyAdd(x2, w0, c20); c21 = Vector512.FusedMultiplyAdd(x2, w1, c21);
                var x3 = Vector512.Create(x3p[ic]); c30 = Vector512.FusedMultiplyAdd(x3, w0, c30); c31 = Vector512.FusedMultiplyAdd(x3, w1, c31);
            }
        }
        long outC = a.OutC;
        Store(orow + group[0] * outC, cols, c00, c01, lo, hi);
        if (n > 1) Store(orow + group[1] * outC, cols, c10, c11, lo, hi);
        if (n > 2) Store(orow + group[2] * outC, cols, c20, c21, lo, hi);
        if (n > 3) Store(orow + group[3] * outC, cols, c30, c31, lo, hi);
    }

    /// <summary>Eight adjacent output pixels (all taps inside the image horizontally) x the first 16 channels of a block.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Row8x16(float* inB, float* w, float* dst, int iy0, int ix0, int kys, int kye, int rowTaps, int inW, int inC,
        int outCp, int outC, int n, long px, Vector512<float> bias, Vector512<float> lo, Vector512<float> hi)
    {
        Vector512<float> c0 = bias, c1 = bias, c2 = bias, c3 = bias, c4 = bias, c5 = bias, c6 = bias, c7 = bias;
        for (int ky = kys; ky < kye; ky++)
        {
            float* xr = inB + ((long)(iy0 + ky) * inW + ix0) * inC;
            float* wr = w + (long)ky * rowTaps * outCp;
            for (int t = 0; t < rowTaps; t++)
            {
                var wv = Vector512.Load(wr + (long)t * outCp);
                float* x = xr + t;
                c0 = Vector512.FusedMultiplyAdd(Vector512.Create(x[0]), wv, c0);
                c1 = Vector512.FusedMultiplyAdd(Vector512.Create(x[px]), wv, c1);
                c2 = Vector512.FusedMultiplyAdd(Vector512.Create(x[2 * px]), wv, c2);
                c3 = Vector512.FusedMultiplyAdd(Vector512.Create(x[3 * px]), wv, c3);
                c4 = Vector512.FusedMultiplyAdd(Vector512.Create(x[4 * px]), wv, c4);
                c5 = Vector512.FusedMultiplyAdd(Vector512.Create(x[5 * px]), wv, c5);
                c6 = Vector512.FusedMultiplyAdd(Vector512.Create(x[6 * px]), wv, c6);
                c7 = Vector512.FusedMultiplyAdd(Vector512.Create(x[7 * px]), wv, c7);
            }
        }
        Store16(dst, n, c0, lo, hi);
        Store16(dst + outC, n, c1, lo, hi);
        Store16(dst + 2L * outC, n, c2, lo, hi);
        Store16(dst + 3L * outC, n, c3, lo, hi);
        Store16(dst + 4L * outC, n, c4, lo, hi);
        Store16(dst + 5L * outC, n, c5, lo, hi);
        Store16(dst + 6L * outC, n, c6, lo, hi);
        Store16(dst + 7L * outC, n, c7, lo, hi);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store16(float* dst, int n, Vector512<float> v, Vector512<float> lo, Vector512<float> hi)
    {
        v = Avx512F.Min(hi, Avx512F.Max(lo, v));
        if (n >= 16) { v.Store(dst); return; }
        var idx = Vector512.Create(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        Avx512F.MaskStore(dst, Vector512.LessThan(idx, Vector512.Create(n)).AsSingle(), v);
    }

    /// <summary>Stores min(max(v, lo), hi) (std:: semantics) for the first <paramref name="n"/> (≥ 1) of 32 channels.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store(float* dst, int n, Vector512<float> v0, Vector512<float> v1, Vector512<float> lo, Vector512<float> hi)
    {
        v0 = Avx512F.Min(hi, Avx512F.Max(lo, v0));
        v1 = Avx512F.Min(hi, Avx512F.Max(lo, v1));
        if (n >= 32) { v0.Store(dst); v1.Store(dst + 16); return; }
        var idx = Vector512.Create(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        Avx512F.MaskStore(dst, Vector512.LessThan(idx, Vector512.Create(n)).AsSingle(), v0);
        if (n > 16) Avx512F.MaskStore(dst + 16, Vector512.LessThan(idx, Vector512.Create(n - 16)).AsSingle(), v1);
    }
}
