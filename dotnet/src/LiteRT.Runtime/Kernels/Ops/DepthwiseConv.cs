// Port of tflite/kernels/depthwise_conv.cc (float32 path) and, for exact mode, optimized_ops::DepthwiseConv
// (tflite/kernels/internal/optimized/depthwiseconv_float.h; the default mode runs XNNPACK's order, XnnDepthwise).
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe class DepthwiseConvKernel
{
    private sealed class OpData { public TfLitePaddingValues Padding; public int DepthMultiplier; public QuantDepthwise.Data? Quant; public HybridDepthwise.Data? Hybrid; public int[]? Mult16, Shift16; public int ActMin, ActMax; }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new OpData(),
        Prepare = Prepare,
        Invoke = Eval,
    };

    private static TfLiteStatus Prepare(TfLiteContext context, TfLiteNode node)
    {
        var p = (TfLiteDepthwiseConvParams)node.BuiltinData!;
        var data = (OpData)node.UserData!;
        bool hasBias = node.Inputs.Length == 3 && node.Inputs[2] >= 0;
        Ensure(hasBias || node.Inputs.Length == 2 || node.Inputs.Length == 3);
        var input = GetInput(context, node, 0);
        var filter = GetInput(context, node, 1);
        EnsureEq(NumOutputs(node), 1);
        var output = GetOutput(context, node, 0);
        EnsureEq(NumDimensions(input), 4);
        EnsureEq(NumDimensions(filter), 4);
        Ensure(p.DilationHeightFactor > 0 && p.DilationHeightFactor <= short.MaxValue);
        Ensure(p.DilationWidthFactor > 0 && p.DilationWidthFactor <= short.MaxValue);
        Ensure(p.StrideWidth > 0 && p.StrideWidth <= short.MaxValue);
        Ensure(p.StrideHeight > 0 && p.StrideHeight <= short.MaxValue);
        Ensure(input.Dims[1] > 0 && input.Dims[2] > 0 && input.Dims[3] > 0);
        Ensure(filter.Dims[1] > 0 && filter.Dims[2] > 0 && filter.Dims[3] > 0);
        EnsureEq(filter.Dims[0], 1);
        bool quantized = input.Type != TfLiteType.Float32;
        bool hybrid = !quantized && filter.Type != TfLiteType.Float32;
        if (hybrid)
        {
            output.Type = TfLiteType.Float32;
            HybridDepthwise.Prepare(filter);
            data.Hybrid ??= new HybridDepthwise.Data();
        }
        else if (!quantized)
        {
            output.Type = TfLiteType.Float32;
            EnsureTypesEq(filter.Type, TfLiteType.Float32);
        }
        int inputChannels = input.Dims[3];
        int outputChannels = filter.Dims[3];
        EnsureEq(outputChannels % inputChannels, 0);
        data.DepthMultiplier = outputChannels / inputChannels;
        if (hasBias)
        {
            var bias = GetInput(context, node, 2);
            if (!quantized) EnsureTypesEq(bias.Type, TfLiteType.Float32);
            EnsureEq(NumDimensions(bias), 1);
            EnsureEq(filter.Dims[3], bias.Dims[0]);
        }
        if (input.Type == TfLiteType.Int16)
        {
            EnsureMsg(filter.Type == TfLiteType.Int8, $"DEPTHWISE_CONV_2D int16 x {filter.Type.GetName()} is not supported yet by the C# port.");
            output.Type = TfLiteType.Int16;
            var b16 = hasBias ? GetInput(context, node, 2) : null;
            if (b16 != null) EnsureTypesEq(b16.Type, TfLiteType.Int64);
            data.Mult16 = new int[outputChannels];
            data.Shift16 = new int[outputChannels];
            PopulateConvolutionQuantizationParams(input, filter, b16, output, p.Activation, out _, out _,
                out data.ActMin, out data.ActMax, data.Mult16, data.Shift16, outputChannels);
        }
        else if (quantized)
        {
            data.Quant ??= new QuantDepthwise.Data();
            QuantDepthwise.Prepare(input, filter, hasBias ? GetInput(context, node, 2) : null, output, p, data.Quant,
                !context.CpuBackendContext.ExactRequantization && !PackedDispatch.UnpackedFilter,
                builtinOptimized: !context.CpuBackendContext.ExactRequantization && PackedDispatch.UnpackedFilter);
        }
        data.Padding = PaddingUtil.ComputePaddingHeightWidth(p.StrideHeight, p.StrideWidth, p.DilationHeightFactor,
            p.DilationWidthFactor, input.Dims[1], input.Dims[2], filter.Dims[1], filter.Dims[2], p.Padding,
            out int outHeight, out int outWidth);
        return context.ResizeTensor(output, [input.Dims[0], outHeight, outWidth, outputChannels]);
    }

    private static TfLiteStatus Eval(TfLiteContext context, TfLiteNode node)
    {
        var p = (TfLiteDepthwiseConvParams)node.BuiltinData!;
        var data = (OpData)node.UserData!;
        var input = GetInput(context, node, 0);
        var filter = GetInput(context, node, 1);
        bool hasBias = node.Inputs.Length == 3 && node.Inputs[2] >= 0;
        var bias = hasBias ? GetInput(context, node, 2) : null;
        var output = GetOutput(context, node, 0);
        if (input.Type == TfLiteType.Float32 && filter.Type != TfLiteType.Float32)
        {
            HybridDepthwise.Eval(p, data.Padding, data.DepthMultiplier, input, filter, bias, output, data.Hybrid!, context.CpuBackendContext);
            return TfLiteStatus.Ok;
        }
        if (input.Type == TfLiteType.Int16)
        {
            Int16Kernels.Depthwise(input, filter, bias, output, p, data.Padding, data.DepthMultiplier, data.Mult16!, data.Shift16!,
                data.ActMin, data.ActMax);
            return TfLiteStatus.Ok;
        }
        if (input.Type != TfLiteType.Float32)
        {
            QuantDepthwise.Eval(input, filter, bias, output, p, data.Padding, data.DepthMultiplier, data.Quant!, context.CpuBackendContext);
            return TfLiteStatus.Ok;
        }
        float min, max;
        if (context.CpuBackendContext.ExactRequantization) CalculateActivationRange(p.Activation, out min, out max);
        else XnnActivationRange(node, p.Activation, out min, out max);
        DepthwiseConvFloat(input, filter, bias, output, p, data.Padding, data.DepthMultiplier, min, max, context.CpuBackendContext);
        return TfLiteStatus.Ok;
    }

    private struct DwArgs
    {
        public float* In, Filter, Bias, Out;
        public int InH, InW, InC, Fh, Fw, OutH, OutW, OutC;
        public int Sh, Sw, Dh, Dw, PadH, PadW, DepthMultiplier;
        public float ActMin, ActMax;
    }

    internal static void DepthwiseConvFloat(TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias, TfLiteTensor output,
        TfLiteDepthwiseConvParams p, TfLitePaddingValues pad, int depthMultiplier, float actMin, float actMax, CpuBackendContext ctx)
    {
        if (!ctx.ExactRequantization)
        {
            // Port note: upstream's default CPU path runs float depthwise convolutions through XNNPACK; outside exact
            // mode the port reproduces its chains (bias first, XNNPACK's tap order), see XnnDepthwise.
            Internal.Optimized.XnnDepthwise.Run((float*)input.Data, (float*)filter.Data, bias != null ? (float*)bias.Data : null,
                (float*)output.Data, input.Dims[0], input.Dims[1], input.Dims[2], input.Dims[3], filter.Dims[1], filter.Dims[2],
                output.Dims[1], output.Dims[2], output.Dims[3], p.StrideHeight, p.StrideWidth, p.DilationHeightFactor,
                p.DilationWidthFactor, pad.Height, pad.Width, depthMultiplier, actMin, actMax, ctx);
            return;
        }
        var a = new DwArgs
        {
            In = (float*)input.Data, Filter = (float*)filter.Data, Bias = bias != null ? (float*)bias.Data : null, Out = (float*)output.Data,
            InH = input.Dims[1], InW = input.Dims[2], InC = input.Dims[3], Fh = filter.Dims[1], Fw = filter.Dims[2],
            OutH = output.Dims[1], OutW = output.Dims[2], OutC = output.Dims[3],
            Sh = p.StrideHeight, Sw = p.StrideWidth, Dh = p.DilationHeightFactor, Dw = p.DilationWidthFactor,
            PadH = pad.Height, PadW = pad.Width, DepthMultiplier = depthMultiplier, ActMin = actMin, ActMax = actMax,
        };
        int totalRows = input.Dims[0] * a.OutH;
        long work = (long)totalRows * a.OutW * a.OutC * a.Fh * a.Fw;
        int threads = ctx.EffectiveNumThreads;
        if (threads <= 1 || work < 1 << 15 || totalRows < 2)
        {
            Rows(in a, 0, totalRows);
            return;
        }
        int tasks = Math.Min(threads * 2, totalRows);
        var task = new RowsTask { A = a };
        ctx.ExecuteRanges(tasks, totalRows, ref task);
    }

    private struct RowsTask : IRangeTask
    {
        public DwArgs A;
        public void Run(long start, long end) => Rows(in A, (int)start, (int)end);
    }

    private static Vector512<int> Iota16 { [MethodImpl(MethodImplOptions.AggressiveInlining)] get => Vector512.Create(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); }

    /// <summary>Float lane mask selecting the first <paramref name="n"/> (&lt; 16) lanes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector512<float> PartialMask(int n) => Vector512.LessThan(Iota16, Vector512.Create(n)).AsSingle();

    /// <summary>
    /// Exact mode: optimized_ops::DepthwiseConv (float, depthwiseconv_float.h DepthwiseConvImpl) per output: the
    /// accumulator starts at the bias (DepthwiseConvInitAccBuffer), then each in-image filter row adds its in-image
    /// taps in filter_x order (acc + input · filter: vmlaq_f32 is mulps + addps through NEON_2_SSE), then
    /// max(min, min(max, acc)). Rows run in parallel (the sums do not depend on the split).
    /// Port note: upstream reads a missing bias as a null pointer; the port starts at zero.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Rows(in DwArgs a, int start, int end)
    {
        float* inData = a.In, fData = a.Filter, bData = a.Bias, oData = a.Out;
        int inH = a.InH, inW = a.InW, inC = a.InC, fh = a.Fh, fw = a.Fw, outH = a.OutH, outW = a.OutW, outC = a.OutC;
        int sh = a.Sh, sw = a.Sw, dh = a.Dh, dw = a.Dw, padH = a.PadH, padW = a.PadW, dm = a.DepthMultiplier;
        float actMin = a.ActMin, actMax = a.ActMax;
        int wv = Vector<float>.Count;
        var lo = new Vector<float>(actMin);
        var hi = new Vector<float>(actMax);
        for (int r = start; r < end; r++)
        {
            int b = r / outH, oy = r % outH;
            float* inB = inData + (long)b * inH * inW * inC;
            int iy0 = oy * sh - padH;
            int kyStart = 0, kyEnd = fh;
            while (kyStart < fh && iy0 + dh * kyStart < 0) kyStart++;
            while (kyEnd > kyStart && iy0 + dh * (kyEnd - 1) >= inH) kyEnd--;
            float* dstRow = oData + ((long)b * outH + oy) * outW * outC;
            if (dm == 1)
            {
                int ox = 0;
                while (ox < outW)
                {
                    // Four outputs whose taps all lie inside the row run side by side (independent chains).
                    if (ox + 4 <= outW && ox * sw - padW >= 0 && (ox + 3) * sw - padW + dw * (fw - 1) < inW)
                    {
                        if (Vector512.IsHardwareAccelerated && outC >= 16)
                            DwFour512(inB, fData, bData, dstRow + (long)ox * outC, iy0, kyStart, kyEnd, ox * sw - padW, inW, inC, fw, outC,
                                sw, dh, dw, actMin, actMax);
                        else
                            DwFour(inB, fData, bData, dstRow + (long)ox * outC, iy0, kyStart, kyEnd, ox * sw - padW, inW, inC, fw, outC, sw,
                                dh, dw, lo, hi, actMin, actMax);
                        ox += 4;
                        continue;
                    }
                    if (Vector512.IsHardwareAccelerated && outC >= 16)
                    {
                        // Up to four outputs with taps outside the row (the image's left / right edge): side by side too,
                        // each skipping its out-of-row taps like the single-output path.
                        int n4 = Math.Min(4, outW - ox);
                        DwEdge512(inB, fData, bData, dstRow + (long)ox * outC, iy0, kyStart, kyEnd, ox * sw - padW, n4, inW, inC, fw,
                            outC, sw, dh, dw, actMin, actMax);
                        ox += n4;
                        continue;
                    }
                    int ix0 = ox * sw - padW;
                    int kxStart = 0, kxEnd = fw;
                    while (kxStart < fw && ix0 + dw * kxStart < 0) kxStart++;
                    while (kxEnd > kxStart && ix0 + dw * (kxEnd - 1) >= inW) kxEnd--;
                    float* dst = dstRow + (long)ox * outC;
                    if (Vector512.IsHardwareAccelerated && outC >= 16)
                    {
                        var lo16 = Vector512.Create(actMin);
                        var hi16 = Vector512.Create(actMax);
                        for (int c16 = 0; c16 < outC; c16 += 16)
                        {
                            // The last vector overlaps the previous one (the same per-channel sums are stored again).
                            int cc = Math.Min(c16, outC - 16);
                            var acc = bData != null ? Vector512.Load(bData + cc) : Vector512<float>.Zero;
                            for (int ky = kyStart; ky < kyEnd; ky++)
                            {
                                float* inRow = inB + (long)(iy0 + dh * ky) * inW * inC + cc;
                                float* fRow = fData + (long)ky * fw * outC + cc;
                                for (int kx = kxStart; kx < kxEnd; kx++)
                                    acc += Vector512.Load(inRow + (long)(ix0 + dw * kx) * inC) * Vector512.Load(fRow + (long)kx * outC);
                            }
                            Vector512.Max(lo16, Vector512.Min(hi16, acc)).Store(dst + cc);
                        }
                        ox++;
                        continue;
                    }
                    int c = 0;
                    for (; c < outC && outC >= wv; c += wv)
                    {
                        int cc = Math.Min(c, outC - wv);
                        var acc = bData != null ? Vector.Load(bData + cc) : Vector<float>.Zero;
                        for (int ky = kyStart; ky < kyEnd; ky++)
                        {
                            float* inRow = inB + (long)(iy0 + dh * ky) * inW * inC + cc;
                            float* fRow = fData + (long)ky * fw * outC + cc;
                            for (int kx = kxStart; kx < kxEnd; kx++)
                                acc += Vector.Load(inRow + (long)(ix0 + dw * kx) * inC) * Vector.Load(fRow + (long)kx * outC);
                        }
                        Vector.Max(lo, Vector.Min(hi, acc)).Store(dst + cc);
                    }
                    for (; c < outC; c++) dst[c] = Scalar(inB, fData, bData, c, c, iy0, ix0, kyStart, kyEnd, inW, inC, fw, outC, dh, dw, actMin, actMax);
                    ox++;
                }
            }
            else
            {
                for (int ox = 0; ox < outW; ox++)
                {
                    int ix0 = ox * sw - padW;
                    float* dst = dstRow + (long)ox * outC;
                    for (int ic = 0; ic < inC; ic++)
                        for (int m = 0; m < dm; m++)
                        {
                            int oc = ic * dm + m;
                            dst[oc] = Scalar(inB, fData, bData, ic, oc, iy0, ix0, kyStart, kyEnd, inW, inC, fw, outC, dh, dw, actMin, actMax);
                        }
                }
            }
        }
    }

    /// <summary>Four adjacent outputs (multiplier 1) whose taps are all inside the row: the same per-output sums.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DwFour(float* inB, float* fData, float* bData, float* dst, int iy0, int kyStart, int kyEnd, int ix0, int inW,
        int inC, int fw, int outC, int sw, int dh, int dw, Vector<float> lo, Vector<float> hi, float actMin, float actMax)
    {
        int wv = Vector<float>.Count;
        long px = (long)sw * inC;
        int c = 0;
        for (; c < outC && outC >= wv; c += wv)
        {
            // The last vector overlaps the previous one (the same per-channel sums are stored again).
            c = Math.Min(c, outC - wv);
            var bias = bData != null ? Vector.Load(bData + c) : Vector<float>.Zero;
            Vector<float> a0 = bias, a1 = bias, a2 = bias, a3 = bias;
            for (int ky = kyStart; ky < kyEnd; ky++)
            {
                float* inRow = inB + (long)(iy0 + dh * ky) * inW * inC + (long)ix0 * inC + c;
                float* fRow = fData + (long)ky * fw * outC + c;
                for (int kx = 0; kx < fw; kx++)
                {
                    var f = Vector.Load(fRow + (long)kx * outC);
                    float* p = inRow + (long)dw * kx * inC;
                    a0 += Vector.Load(p) * f;
                    a1 += Vector.Load(p + px) * f;
                    a2 += Vector.Load(p + 2 * px) * f;
                    a3 += Vector.Load(p + 3 * px) * f;
                }
            }
            Vector.Max(lo, Vector.Min(hi, a0)).Store(dst + c);
            Vector.Max(lo, Vector.Min(hi, a1)).Store(dst + outC + c);
            Vector.Max(lo, Vector.Min(hi, a2)).Store(dst + 2L * outC + c);
            Vector.Max(lo, Vector.Min(hi, a3)).Store(dst + 3L * outC + c);
        }
        for (; c < outC; c++)
        {
            float bv = bData != null ? bData[c] : 0f;
            float a0 = bv, a1 = bv, a2 = bv, a3 = bv;
            for (int ky = kyStart; ky < kyEnd; ky++)
            {
                float* inRow = inB + (long)(iy0 + dh * ky) * inW * inC + (long)ix0 * inC + c;
                float* fRow = fData + (long)ky * fw * outC + c;
                for (int kx = 0; kx < fw; kx++)
                {
                    float f = fRow[(long)kx * outC];
                    float* p = inRow + (long)dw * kx * inC;
                    a0 += p[0] * f;
                    a1 += p[px] * f;
                    a2 += p[2 * px] * f;
                    a3 += p[3 * px] * f;
                }
            }
            dst[c] = MathF.Max(actMin, MathF.Min(actMax, a0));
            dst[outC + c] = MathF.Max(actMin, MathF.Min(actMax, a1));
            dst[2L * outC + c] = MathF.Max(actMin, MathF.Min(actMax, a2));
            dst[3L * outC + c] = MathF.Max(actMin, MathF.Min(actMax, a3));
        }
    }

    /// <summary><see cref="DwFour"/> with 16-channel vectors (outC &gt;= 16; the last vector overlaps).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DwFour512(float* inB, float* fData, float* bData, float* dst, int iy0, int kyStart, int kyEnd, int ix0, int inW,
        int inC, int fw, int outC, int sw, int dh, int dw, float actMin, float actMax)
    {
        var lo = Vector512.Create(actMin);
        var hi = Vector512.Create(actMax);
        long px = (long)sw * inC;
        for (int c16 = 0; c16 < outC; c16 += 16)
        {
            int c = Math.Min(c16, outC - 16);
            var bias = bData != null ? Vector512.Load(bData + c) : Vector512<float>.Zero;
            Vector512<float> a0 = bias, a1 = bias, a2 = bias, a3 = bias;
            for (int ky = kyStart; ky < kyEnd; ky++)
            {
                float* inRow = inB + (long)(iy0 + dh * ky) * inW * inC + (long)ix0 * inC + c;
                float* fRow = fData + (long)ky * fw * outC + c;
                for (int kx = 0; kx < fw; kx++)
                {
                    var f = Vector512.Load(fRow + (long)kx * outC);
                    float* p = inRow + (long)dw * kx * inC;
                    a0 += Vector512.Load(p) * f;
                    a1 += Vector512.Load(p + px) * f;
                    a2 += Vector512.Load(p + 2 * px) * f;
                    a3 += Vector512.Load(p + 3 * px) * f;
                }
            }
            Vector512.Max(lo, Vector512.Min(hi, a0)).Store(dst + c);
            Vector512.Max(lo, Vector512.Min(hi, a1)).Store(dst + outC + c);
            Vector512.Max(lo, Vector512.Min(hi, a2)).Store(dst + 2L * outC + c);
            Vector512.Max(lo, Vector512.Min(hi, a3)).Store(dst + 3L * outC + c);
        }
    }

    /// <summary>
    /// <paramref name="n"/> (1..4) adjacent outputs (multiplier 1, outC &gt;= 16) some of whose taps lie outside the row:
    /// each output adds its in-row taps in filter_x order, the same per-output sums as the single-output path.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DwEdge512(float* inB, float* fData, float* bData, float* dst, int iy0, int kyStart, int kyEnd, int ix0, int n,
        int inW, int inC, int fw, int outC, int sw, int dh, int dw, float actMin, float actMax)
    {
        var lo = Vector512.Create(actMin);
        var hi = Vector512.Create(actMax);
        long px = (long)sw * inC;
        // Output j takes tap kx when 0 <= ix0 + j·sw + dw·kx < inW; outputs past n take none.
        uint w = (uint)inW;
        // With four outputs, taps kx in [kA, kB) are inside the row for all of them (kA = -1: none).
        int kA = -1, kB = -1;
        if (n == 4)
        {
            int lo0 = ix0 >= 0 ? 0 : (-ix0 + dw - 1) / dw;
            int last = inW - 1 - ix0 - 3 * sw; // ix0 + 3·sw + dw·kx <= inW - 1
            int hi0 = last < 0 ? 0 : Math.Min(fw, last / dw + 1);
            if (lo0 < hi0) { kA = lo0; kB = hi0; }
        }
        for (int c16 = 0; c16 < outC; c16 += 16)
        {
            int c = Math.Min(c16, outC - 16);
            var bias = bData != null ? Vector512.Load(bData + c) : Vector512<float>.Zero;
            Vector512<float> a0 = bias, a1 = bias, a2 = bias, a3 = bias;
            for (int ky = kyStart; ky < kyEnd; ky++)
            {
                float* inRow = inB + (long)(iy0 + dh * ky) * inW * inC + (long)ix0 * inC + c;
                float* fRow = fData + (long)ky * fw * outC + c;
                for (int kx = 0; kx < fw; kx++)
                {
                    if (kx == kA)
                    {
                        // Taps [kA, kB) are inside the row for all four outputs.
                        for (; kx < kB; kx++)
                        {
                            var fm = Vector512.Load(fRow + (long)kx * outC);
                            float* pm = inRow + (long)dw * kx * inC;
                            a0 += Vector512.Load(pm) * fm;
                            a1 += Vector512.Load(pm + px) * fm;
                            a2 += Vector512.Load(pm + 2 * px) * fm;
                            a3 += Vector512.Load(pm + 3 * px) * fm;
                        }
                        if (kx == fw) break;
                    }
                    var f = Vector512.Load(fRow + (long)kx * outC);
                    int ix = ix0 + dw * kx;
                    float* p = inRow + (long)dw * kx * inC;
                    if ((uint)ix < w) a0 += Vector512.Load(p) * f;
                    if (n > 1 && (uint)(ix + sw) < w) a1 += Vector512.Load(p + px) * f;
                    if (n > 2 && (uint)(ix + 2 * sw) < w) a2 += Vector512.Load(p + 2 * px) * f;
                    if (n > 3 && (uint)(ix + 3 * sw) < w) a3 += Vector512.Load(p + 3 * px) * f;
                }
            }
            Vector512.Max(lo, Vector512.Min(hi, a0)).Store(dst + c);
            if (n > 1) Vector512.Max(lo, Vector512.Min(hi, a1)).Store(dst + outC + c);
            if (n > 2) Vector512.Max(lo, Vector512.Min(hi, a2)).Store(dst + 2L * outC + c);
            if (n > 3) Vector512.Max(lo, Vector512.Min(hi, a3)).Store(dst + 3L * outC + c);
        }
    }

    private static float Scalar(float* inB, float* fData, float* bData, int ic, int oc, int iy0, int ix0, int kyStart, int kyEnd,
        int inW, int inC, int fw, int outC, int dh, int dw, float actMin, float actMax)
    {
        float acc = bData != null ? bData[oc] : 0f;
        for (int ky = kyStart; ky < kyEnd; ky++)
        {
            float* inRow = inB + (long)(iy0 + dh * ky) * inW * inC;
            for (int kx = 0; kx < fw; kx++)
            {
                int ix = ix0 + dw * kx;
                if ((uint)ix >= (uint)inW) continue;
                acc += inRow[(long)ix * inC + ic] * fData[((long)ky * fw + kx) * outC + oc];
            }
        }
        return MathF.Max(actMin, MathF.Min(actMax, acc));
    }
}
