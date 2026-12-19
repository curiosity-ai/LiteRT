// Port of tflite/kernels/conv.cc (float32 path: im2col + GEMM, incl. grouped convolution).
using System.Runtime.CompilerServices;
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
        public int[]? Int16Mult, Int16Shift;
        public int ActMin, ActMax;
        public bool Int16Acc32;
        // Grouped convolution with one input channel per group == depthwise convolution.
        public TfLiteTensor? DwFilter;
        public nint DwFilterSource;
        public TfLiteDepthwiseConvParams? DwParams;
        public QuantDepthwise.Data? DwQuant;
        public int DwMultiplier;
        public void Dispose()
        {
            this.FreeDwFilter();
            foreach (var p in Packed) p.Dispose();
            Quant?.Dispose();
            Hybrid?.Dispose();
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
        if (TryPrepareAsDepthwise(input, filter, bias, output, p, data, !context.CpuBackendContext.ExactRequantization))
        {
            data.Padding = PaddingUtil.ComputePaddingHeightWidth(p.StrideHeight, p.StrideWidth, p.DilationHeightFactor,
                p.DilationWidthFactor, input.Dims[1], input.Dims[2], filter.Dims[1], filter.Dims[2], p.Padding, out int dh, out int dw);
            node.Temporaries = [];
            return context.ResizeTensor(output, [input.Dims[0], dh, dw, filter.Dims[0]]);
        }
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
            QuantConv.Prepare(input, filter, bias, output, p, data.Groups, data.Quant, !context.CpuBackendContext.ExactRequantization);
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
        if (data.NeedIm2Col)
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
        if (IsConstantTensor(filter) && data.PackedSource != (nint)filter.Data)
        {
            for (int g = 0; g < data.Groups; g++)
                data.Packed[g].PackRowMajorNK((float*)filter.Data + (long)g * cg * kg, cg, kg, kg);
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
                CalculateActivationRange(p.Activation, out float dmin, out float dmax);
                DepthwiseConvKernel.DepthwiseConvFloat(input, data.DwFilter!, bias, output, data.DwParams, data.Padding, data.DwMultiplier,
                    dmin, dmax, context.CpuBackendContext);
            }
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
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], inC = input.Dims[3];
        int fh = filter.Dims[1], fw = filter.Dims[2], fc = filter.Dims[3];
        int outH = output.Dims[1], outW = output.Dims[2], outC = output.Dims[3];
        int groups = data.Groups;
        int cg = outC / groups;
        int kg = fh * fw * fc;
        if (data.PackedSource == 0)
            for (int g = 0; g < groups; g++)
                data.Packed[g].PackRowMajorNK((float*)filter.Data + (long)g * cg * kg, cg, kg, kg);

        CalculateActivationRange(p.Activation, out float min, out float max);
        float* inData = (float*)input.Data;
        float* outData = (float*)output.Data;
        float* biasData = bias != null ? (float*)bias.Data : null;
        var ctx = context.CpuBackendContext;

        if (!data.NeedIm2Col)
        {
            int m = batches * outH * outW;
            Gemm.Run(m, outC, inC, inData, inC, data.Packed[0], outData, outC, biasData, min, max, ctx);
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
                Gemm.Run(rows, cg, kg, col, kg, data.Packed[g], outB + g * cg, outC,
                    biasData != null ? biasData + g * cg : null, min, max, ctx);
            }
        }
        return TfLiteStatus.Ok;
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
