// Port of tflite/kernels/depthwise_conv.cc (float32 path).
// Port note: the optimized kernel vectorizes over output channels (Vector<float>) and
// parallelizes over (batch, output row); accumulation order per output matches the
// reference kernel (filter_y, filter_x), so results equal reference_ops::DepthwiseConv
// up to FMA contraction.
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
        CalculateActivationRange(p.Activation, out float min, out float max);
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

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Rows(in DwArgs a, int start, int end)
    {
        float* inData = a.In, fData = a.Filter, bData = a.Bias, oData = a.Out;
        int inH = a.InH, inW = a.InW, inC = a.InC, fh = a.Fh, fw = a.Fw, outH = a.OutH, outW = a.OutW, outC = a.OutC;
        int sh = a.Sh, sw = a.Sw, dh = a.Dh, dw = a.Dw, padH = a.PadH, padW = a.PadW, dm = a.DepthMultiplier;
        float actMin = a.ActMin, actMax = a.ActMax;
        bool v512 = Simd512.IsSupported;
        var lo512 = Vector512.Create(actMin); var hi512 = Vector512.Create(actMax);
        var lo256 = Vector256.Create(actMin); var hi256 = Vector256.Create(actMax);
        for (int r = start; r < end; r++)
        {
            int b = r / outH, oy = r % outH;
            float* inB = inData + (long)b * inH * inW * inC;
            int iy0 = oy * sh - padH;
            // valid filter rows for this output row
            int kyStart = 0, kyEnd = fh;
            while (kyStart < fh && iy0 + dh * kyStart < 0) kyStart++;
            while (kyEnd > kyStart && iy0 + dh * (kyEnd - 1) >= inH) kyEnd--;
            int c3 = 0;
            if (dm == 1 && fh == 3 && fw == 3 && kyEnd > kyStart && v512)
            {
                // Filter rows outside the image read a row of zeros (top / bottom padding).
                float* zeros = kyStart == 0 && kyEnd == 3 ? null : ZeroRow((long)inW * inC + 16);
                c3 = Row3x3(inB, fData, bData, oData + ((long)b * outH + oy) * outW * outC, iy0, kyStart, kyEnd, zeros, inW, inC, outW, outC,
                    sw, dh, dw, padW, lo512, hi512);
                if (c3 == outC) continue;
            }
            else if (dm == 1 && v512 && Avx512F.IsSupported && outC >= 16)
            {
                c3 = RowAny(inB, fData, bData, oData + ((long)b * outH + oy) * outW * outC, iy0, kyStart, kyEnd, inW, inC, fw, outW, outC,
                    sw, dh, dw, padW, lo512, hi512);
                if (c3 == outC) continue;
            }
            for (int ox = 0; ox < outW; ox++)
            {
                float* dst = oData + (((long)b * outH + oy) * outW + ox) * outC;
                int ix0 = ox * sw - padW;
                int kxStart = 0, kxEnd = fw;
                while (kxStart < fw && ix0 + dw * kxStart < 0) kxStart++;
                while (kxEnd > kxStart && ix0 + dw * (kxEnd - 1) >= inW) kxEnd--;
                if (dm == 1)
                {
                    int c = c3;
                    if (v512)
                    {
                        for (; c <= outC - 16; c += 16)
                        {
                            var acc = Vector512<float>.Zero;
                            for (int ky = kyStart; ky < kyEnd; ky++)
                            {
                                float* irow = inB + ((long)(iy0 + dh * ky) * inW) * inC + c;
                                float* frow = fData + (long)ky * fw * outC + c;
                                for (int kx = kxStart; kx < kxEnd; kx++)
                                    acc = Vector512.FusedMultiplyAdd(Vector512.Load(irow + (long)(ix0 + dw * kx) * inC), Vector512.Load(frow + (long)kx * outC), acc);
                            }
                            if (bData != null) acc += Vector512.Load(bData + c);
                            acc = Vector512.ConditionalSelect(Vector512.LessThan(acc, lo512), lo512, acc);
                            acc = Vector512.ConditionalSelect(Vector512.LessThan(hi512, acc), hi512, acc);
                            acc.Store(dst + c);
                        }
                    }
                    if (v512 && Avx512F.IsSupported && c < outC)
                    {
                        // Remaining (< 16) channels: one masked 512-bit block instead of 8-wide + scalar tails.
                        var m = PartialMask(outC - c);
                        var acc = Vector512<float>.Zero;
                        for (int ky = kyStart; ky < kyEnd; ky++)
                        {
                            float* irow = inB + ((long)(iy0 + dh * ky) * inW) * inC + c;
                            float* frow = fData + (long)ky * fw * outC + c;
                            for (int kx = kxStart; kx < kxEnd; kx++)
                                acc = Vector512.FusedMultiplyAdd(Avx512F.MaskLoad(irow + (long)(ix0 + dw * kx) * inC, m, Vector512<float>.Zero),
                                    Avx512F.MaskLoad(frow + (long)kx * outC, m, Vector512<float>.Zero), acc);
                        }
                        if (bData != null) acc += Avx512F.MaskLoad(bData + c, m, Vector512<float>.Zero);
                        acc = Vector512.ConditionalSelect(Vector512.LessThan(acc, lo512), lo512, acc);
                        acc = Vector512.ConditionalSelect(Vector512.LessThan(hi512, acc), hi512, acc);
                        Avx512F.MaskStore(dst + c, m, acc);
                        c = outC;
                    }
                    for (; Vector256.IsHardwareAccelerated && c <= outC - 8; c += 8)
                    {
                        var acc = Vector256<float>.Zero;
                        for (int ky = kyStart; ky < kyEnd; ky++)
                        {
                            float* irow = inB + ((long)(iy0 + dh * ky) * inW) * inC + c;
                            float* frow = fData + (long)ky * fw * outC + c;
                            for (int kx = kxStart; kx < kxEnd; kx++)
                                acc = Vector256.MultiplyAddEstimate(Vector256.Load(irow + (long)(ix0 + dw * kx) * inC), Vector256.Load(frow + (long)kx * outC), acc);
                        }
                        if (bData != null) acc += Vector256.Load(bData + c);
                        acc = Vector256.ConditionalSelect(Vector256.LessThan(acc, lo256), lo256, acc);
                        acc = Vector256.ConditionalSelect(Vector256.LessThan(hi256, acc), hi256, acc);
                        acc.Store(dst + c);
                    }
                    // 128-bit (SSE / AdvSimd) channels.
                    for (; Vector128.IsHardwareAccelerated && c <= outC - 4; c += 4)
                    {
                        var acc = Vector128<float>.Zero;
                        for (int ky = kyStart; ky < kyEnd; ky++)
                        {
                            float* irow = inB + ((long)(iy0 + dh * ky) * inW) * inC + c;
                            float* frow = fData + (long)ky * fw * outC + c;
                            for (int kx = kxStart; kx < kxEnd; kx++)
                                acc = Vector128.MultiplyAddEstimate(Vector128.Load(irow + (long)(ix0 + dw * kx) * inC), Vector128.Load(frow + (long)kx * outC), acc);
                        }
                        if (bData != null) acc += Vector128.Load(bData + c);
                        var lo128 = Vector128.Create(actMin);
                        var hi128 = Vector128.Create(actMax);
                        acc = Vector128.ConditionalSelect(Vector128.LessThan(acc, lo128), lo128, acc);
                        acc = Vector128.ConditionalSelect(Vector128.LessThan(hi128, acc), hi128, acc);
                        acc.Store(dst + c);
                    }
                    for (; c < outC; c++)
                        dst[c] = Scalar(inB, fData, bData, c, c, iy0, ix0, kyStart, kyEnd, kxStart, kxEnd, inW, inC, fw, outC, dh, dw, actMin, actMax);
                }
                else
                {
                    int oc0 = 0;
                    if (Avx2.IsSupported && Fma.IsSupported)
                    {
                        // 8 output channels at a time; lane oc reads input channel oc / dm (gather).
                        for (; oc0 + 8 <= outC; oc0 += 8)
                        {
                            var idx = Vector256.Create(
                                (oc0 + 0) / dm, (oc0 + 1) / dm, (oc0 + 2) / dm, (oc0 + 3) / dm,
                                (oc0 + 4) / dm, (oc0 + 5) / dm, (oc0 + 6) / dm, (oc0 + 7) / dm);
                            var acc = Vector256<float>.Zero;
                            for (int ky = kyStart; ky < kyEnd; ky++)
                            {
                                float* irow = inB + (long)(iy0 + dh * ky) * inW * inC;
                                float* frow = fData + (long)ky * fw * outC + oc0;
                                for (int kx = kxStart; kx < kxEnd; kx++)
                                {
                                    var x = Avx2.GatherVector256(irow + (long)(ix0 + dw * kx) * inC, idx, 4);
                                    acc = Fma.MultiplyAdd(x, Vector256.Load(frow + (long)kx * outC), acc);
                                }
                            }
                            if (bData != null) acc += Vector256.Load(bData + oc0);
                            acc = Vector256.ConditionalSelect(Vector256.LessThan(acc, lo256), lo256, acc);
                            acc = Vector256.ConditionalSelect(Vector256.LessThan(hi256, acc), hi256, acc);
                            acc.Store(dst + oc0);
                        }
                    }
                    for (int oc = oc0; oc < outC; oc++)
                    {
                        int ic = oc / dm;
                            dst[oc] = Scalar(inB, fData, bData, ic, oc, iy0, ix0, kyStart, kyEnd, kxStart, kxEnd, inW, inC, fw, outC, dh, dw, actMin, actMax);
                        }
                }
            }
        }
    }

    /// <summary>
    /// Register-blocked 3x3 depthwise row (all 3 filter rows valid): for each 16-channel block the 9
    /// filter vectors stay in registers while sweeping the output row. Returns the number of channels
    /// processed (a multiple of 16); the caller handles the remainder.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int Row3x3(float* inB, float* fData, float* bData, float* dstRow, int iy0, int kyStart, int kyEnd, float* zeros,
        int inW, int inC, int outW, int outC, int sw, int dh, int dw, int padW, Vector512<float> lo, Vector512<float> hi)
    {
        int c = 0;
        long rowStride = (long)inW * inC;
        for (; c <= outC - 16; c += 16)
        {
            float* f = fData + c;
            var f0 = Vector512.Load(f); var f1 = Vector512.Load(f + outC); var f2 = Vector512.Load(f + 2 * outC);
            var f3 = Vector512.Load(f + 3 * outC); var f4 = Vector512.Load(f + 4 * outC); var f5 = Vector512.Load(f + 5 * outC);
            var f6 = Vector512.Load(f + 6 * outC); var f7 = Vector512.Load(f + 7 * outC); var f8 = Vector512.Load(f + 8 * outC);
            var bias = bData != null ? Vector512.Load(bData + c) : Vector512<float>.Zero;
            float* r0 = 0 >= kyStart ? inB + (long)iy0 * rowStride + c : zeros + c;
            float* r1 = 1 >= kyStart && 1 < kyEnd ? inB + (long)(iy0 + dh) * rowStride + c : zeros + c;
            float* r2 = 2 < kyEnd ? inB + (long)(iy0 + 2 * dh) * rowStride + c : zeros + c;
            long dx = (long)dw * inC;
            // Interior outputs (all 9 taps in the image): ox in [oxa, oxb).
            int oxa = Math.Min(outW, (padW + sw - 1) / sw);
            int oxb = Math.Max(oxa, Math.Min(outW, (inW - 1 - 2 * dw + padW) / sw + 1));
            if (inW - 1 - 2 * dw + padW < 0) oxb = oxa;
            for (int ox = 0; ox < outW; ox++)
            {
                if (ox == oxa)
                {
                    // Four outputs per step with independent FMA chains (one chain is latency-bound).
                    long px = (long)sw * inC;
                    if (sw == 1 && dw == 1)
                    {
                        // Stride 1: the 4 outputs read 6 input pixels per filter row; load each once.
                        for (; ox + 4 <= oxb; ox += 4)
                        {
                            long o = (long)(ox - padW) * inC;
                            var a0 = bias; var a1 = bias; var a2 = bias; var a3 = bias;
                            Slide(r0 + o, inC, f0, f1, f2, ref a0, ref a1, ref a2, ref a3);
                            Slide(r1 + o, inC, f3, f4, f5, ref a0, ref a1, ref a2, ref a3);
                            Slide(r2 + o, inC, f6, f7, f8, ref a0, ref a1, ref a2, ref a3);
                            float* d = dstRow + (long)ox * outC + c;
                            Clamp(a0, lo, hi).Store(d);
                            Clamp(a1, lo, hi).Store(d + outC);
                            Clamp(a2, lo, hi).Store(d + 2 * outC);
                            Clamp(a3, lo, hi).Store(d + 3 * outC);
                        }
                    }
                    if (sw == 2 && dw == 1)
                    {
                        // Stride 2: the 4 outputs read 9 input pixels per filter row; load each once.
                        for (; ox + 4 <= oxb; ox += 4)
                        {
                            long o = (long)(ox * 2 - padW) * inC;
                            var a0 = bias; var a1 = bias; var a2 = bias; var a3 = bias;
                            Slide2(r0 + o, inC, f0, f1, f2, ref a0, ref a1, ref a2, ref a3);
                            Slide2(r1 + o, inC, f3, f4, f5, ref a0, ref a1, ref a2, ref a3);
                            Slide2(r2 + o, inC, f6, f7, f8, ref a0, ref a1, ref a2, ref a3);
                            float* d = dstRow + (long)ox * outC + c;
                            Clamp(a0, lo, hi).Store(d);
                            Clamp(a1, lo, hi).Store(d + outC);
                            Clamp(a2, lo, hi).Store(d + 2 * outC);
                            Clamp(a3, lo, hi).Store(d + 3 * outC);
                        }
                    }
                    for (; ox + 4 <= oxb; ox += 4)
                    {
                        long o = (long)(ox * sw - padW) * inC;
                        var a0 = bias; var a1 = bias; var a2 = bias; var a3 = bias;
                        Tap(r0 + o, px, f0, ref a0, ref a1, ref a2, ref a3);
                        Tap(r0 + o + dx, px, f1, ref a0, ref a1, ref a2, ref a3);
                        Tap(r0 + o + 2 * dx, px, f2, ref a0, ref a1, ref a2, ref a3);
                        Tap(r1 + o, px, f3, ref a0, ref a1, ref a2, ref a3);
                        Tap(r1 + o + dx, px, f4, ref a0, ref a1, ref a2, ref a3);
                        Tap(r1 + o + 2 * dx, px, f5, ref a0, ref a1, ref a2, ref a3);
                        Tap(r2 + o, px, f6, ref a0, ref a1, ref a2, ref a3);
                        Tap(r2 + o + dx, px, f7, ref a0, ref a1, ref a2, ref a3);
                        Tap(r2 + o + 2 * dx, px, f8, ref a0, ref a1, ref a2, ref a3);
                        float* d = dstRow + (long)ox * outC + c;
                        Clamp(a0, lo, hi).Store(d);
                        Clamp(a1, lo, hi).Store(d + outC);
                        Clamp(a2, lo, hi).Store(d + 2 * outC);
                        Clamp(a3, lo, hi).Store(d + 3 * outC);
                    }
                    if (ox >= outW) break;
                }
                int ix0 = ox * sw - padW;
                Vector512<float> acc;
                if (ix0 >= 0 && ix0 + 2 * dw < inW)
                {
                    // One chain per filter row (three independent FMA chains instead of one of nine).
                    long o = (long)ix0 * inC;
                    var s0 = Vector512.Load(r0 + o) * f0;
                    var s1 = Vector512.Load(r1 + o) * f3;
                    var s2 = Vector512.Load(r2 + o) * f6;
                    s0 = Vector512.FusedMultiplyAdd(Vector512.Load(r0 + o + dx), f1, s0);
                    s1 = Vector512.FusedMultiplyAdd(Vector512.Load(r1 + o + dx), f4, s1);
                    s2 = Vector512.FusedMultiplyAdd(Vector512.Load(r2 + o + dx), f7, s2);
                    s0 = Vector512.FusedMultiplyAdd(Vector512.Load(r0 + o + 2 * dx), f2, s0);
                    s1 = Vector512.FusedMultiplyAdd(Vector512.Load(r1 + o + 2 * dx), f5, s1);
                    s2 = Vector512.FusedMultiplyAdd(Vector512.Load(r2 + o + 2 * dx), f8, s2);
                    acc = s0 + s1 + s2;
                }
                else
                {
                    // Edge outputs: the taps inside the row, one chain per filter row.
                    Vector512<float> s0 = default, s1 = default, s2 = default;
                    for (int kx = 0; kx < 3; kx++)
                    {
                        int ix = ix0 + dw * kx;
                        if ((uint)ix >= (uint)inW) continue;
                        long o = (long)ix * inC;
                        var g0 = kx == 0 ? f0 : kx == 1 ? f1 : f2;
                        var g1 = kx == 0 ? f3 : kx == 1 ? f4 : f5;
                        var g2 = kx == 0 ? f6 : kx == 1 ? f7 : f8;
                        s0 = Vector512.FusedMultiplyAdd(Vector512.Load(r0 + o), g0, s0);
                        s1 = Vector512.FusedMultiplyAdd(Vector512.Load(r1 + o), g1, s1);
                        s2 = Vector512.FusedMultiplyAdd(Vector512.Load(r2 + o), g2, s2);
                    }
                    acc = s0 + s1 + s2;
                }
                acc += bias;
                Clamp(acc, lo, hi).Store(dstRow + (long)ox * outC + c);
            }
        }
        return c;
    }

    /// <summary>
    /// Depthwise row for any filter size (filter rows [kyStart, kyEnd) inside the image): for each 16-channel block,
    /// outputs whose taps are all inside the row four at a time with independent FMA chains, the rest one at a time.
    /// Returns the channels processed (a multiple of 16).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int RowAny(float* inB, float* fData, float* bData, float* dstRow, int iy0, int kyStart, int kyEnd, int inW, int inC,
        int fw, int outW, int outC, int sw, int dh, int dw, int padW, Vector512<float> lo, Vector512<float> hi)
    {
        int c = 0;
        long rowStride = (long)inW * inC, px = (long)sw * inC, dx = (long)dw * inC;
        int span = (fw - 1) * dw;
        int oxa = Math.Min(outW, (padW + sw - 1) / sw);
        int lastX = inW - 1 - span + padW;
        int oxb = lastX < 0 ? oxa : Math.Max(oxa, Math.Min(outW, lastX / sw + 1));
        // Outputs [oxa, oxq) go four at a time per 16-channel block; the others (edges, leftovers) one pixel at a time
        // across up to four channel blocks, so their FMA chains stay independent (a single chain is latency-bound,
        // which dominates small maps such as 6x6 with a 5x5 filter).
        int oxq = oxa + (Math.Max(0, oxb - oxa) & ~3);
        int cEnd = outC & ~15;
        for (; c < cEnd; c += 16)
        {
            var bias = bData != null ? Vector512.Load(bData + c) : Vector512<float>.Zero;
            float* inC0 = inB + c;
            for (int ox = oxa; ox < oxq; ox += 4)
            {
                var a0 = bias; var a1 = bias; var a2 = bias; var a3 = bias;
                long o = (long)(ox * sw - padW) * inC;
                for (int ky = kyStart; ky < kyEnd; ky++)
                {
                    float* xr = inC0 + (long)(iy0 + dh * ky) * rowStride + o;
                    float* fr = fData + (long)ky * fw * outC + c;
                    for (int kx = 0; kx < fw; kx++)
                        Tap(xr + kx * dx, px, Vector512.Load(fr + (long)kx * outC), ref a0, ref a1, ref a2, ref a3);
                }
                float* d = dstRow + (long)ox * outC + c;
                Clamp(a0, lo, hi).Store(d);
                Clamp(a1, lo, hi).Store(d + outC);
                Clamp(a2, lo, hi).Store(d + 2 * outC);
                Clamp(a3, lo, hi).Store(d + 3 * outC);
            }
        }
        for (int ox = 0; ox < outW; ox++)
        {
            if (ox == oxa && oxq > oxa) ox = oxq;
            if (ox >= outW) break;
            int ix0 = ox * sw - padW;
            int kxs = 0, kxe = fw;
            while (kxs < fw && ix0 + dw * kxs < 0) kxs++;
            while (kxe > kxs && ix0 + dw * (kxe - 1) >= inW) kxe--;
            float* dst = dstRow + (long)ox * outC;
            int cc = 0;
            for (; cc + 64 <= cEnd; cc += 64)
            {
                Vector512<float> s0, s1, s2, s3;
                if (bData != null)
                {
                    s0 = Vector512.Load(bData + cc); s1 = Vector512.Load(bData + cc + 16);
                    s2 = Vector512.Load(bData + cc + 32); s3 = Vector512.Load(bData + cc + 48);
                }
                else s0 = s1 = s2 = s3 = Vector512<float>.Zero;
                for (int ky = kyStart; ky < kyEnd; ky++)
                {
                    float* xr = inB + (long)(iy0 + dh * ky) * rowStride + cc;
                    float* fr = fData + (long)ky * fw * outC + cc;
                    for (int kx = kxs; kx < kxe; kx++)
                    {
                        float* xp = xr + (long)(ix0 + dw * kx) * inC;
                        float* fp = fr + (long)kx * outC;
                        s0 = Vector512.FusedMultiplyAdd(Vector512.Load(xp), Vector512.Load(fp), s0);
                        s1 = Vector512.FusedMultiplyAdd(Vector512.Load(xp + 16), Vector512.Load(fp + 16), s1);
                        s2 = Vector512.FusedMultiplyAdd(Vector512.Load(xp + 32), Vector512.Load(fp + 32), s2);
                        s3 = Vector512.FusedMultiplyAdd(Vector512.Load(xp + 48), Vector512.Load(fp + 48), s3);
                    }
                }
                Clamp(s0, lo, hi).Store(dst + cc);
                Clamp(s1, lo, hi).Store(dst + cc + 16);
                Clamp(s2, lo, hi).Store(dst + cc + 32);
                Clamp(s3, lo, hi).Store(dst + cc + 48);
            }
            for (; cc < cEnd; cc += 16)
            {
                var acc = bData != null ? Vector512.Load(bData + cc) : Vector512<float>.Zero;
                for (int ky = kyStart; ky < kyEnd; ky++)
                {
                    float* xr = inB + (long)(iy0 + dh * ky) * rowStride + cc;
                    float* fr = fData + (long)ky * fw * outC + cc;
                    for (int kx = kxs; kx < kxe; kx++)
                        acc = Vector512.FusedMultiplyAdd(Vector512.Load(xr + (long)(ix0 + dw * kx) * inC), Vector512.Load(fr + (long)kx * outC), acc);
                }
                Clamp(acc, lo, hi).Store(dst + cc);
            }
        }
        return c;
    }

    private static float* s_zeros;
    private static long s_zeroCount;
    private static readonly object s_zeroLock = new();

    /// <summary>
    /// A read-only buffer of at least <paramref name="n"/> zero floats, shared by all depthwise kernels (grown once to
    /// the largest row; earlier buffers stay allocated since other threads may still read them).
    /// </summary>
    internal static float* ZeroRow(long n)
    {
        if (n <= Volatile.Read(ref s_zeroCount)) return s_zeros;
        lock (s_zeroLock)
        {
            if (n > s_zeroCount)
            {
                var p = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
                new Span<float>(p, checked((int)n)).Clear();
                s_zeros = p;
                Volatile.Write(ref s_zeroCount, n);
            }
            return s_zeros;
        }
    }

    /// <summary>One filter row (taps g0, g1, g2) of four stride-1 outputs: input pixels p[0..5] (stride inC).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Slide(float* p, long inC, Vector512<float> g0, Vector512<float> g1, Vector512<float> g2,
        ref Vector512<float> a0, ref Vector512<float> a1, ref Vector512<float> a2, ref Vector512<float> a3)
    {
        var x0 = Vector512.Load(p); var x1 = Vector512.Load(p + inC); var x2 = Vector512.Load(p + 2 * inC);
        var x3 = Vector512.Load(p + 3 * inC); var x4 = Vector512.Load(p + 4 * inC); var x5 = Vector512.Load(p + 5 * inC);
        a0 = Vector512.FusedMultiplyAdd(x0, g0, a0); a1 = Vector512.FusedMultiplyAdd(x1, g0, a1);
        a2 = Vector512.FusedMultiplyAdd(x2, g0, a2); a3 = Vector512.FusedMultiplyAdd(x3, g0, a3);
        a0 = Vector512.FusedMultiplyAdd(x1, g1, a0); a1 = Vector512.FusedMultiplyAdd(x2, g1, a1);
        a2 = Vector512.FusedMultiplyAdd(x3, g1, a2); a3 = Vector512.FusedMultiplyAdd(x4, g1, a3);
        a0 = Vector512.FusedMultiplyAdd(x2, g2, a0); a1 = Vector512.FusedMultiplyAdd(x3, g2, a1);
        a2 = Vector512.FusedMultiplyAdd(x4, g2, a2); a3 = Vector512.FusedMultiplyAdd(x5, g2, a3);
    }

    /// <summary>One filter row of four stride-2 outputs: input pixels p[0..8] (stride inC).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Slide2(float* p, long inC, Vector512<float> g0, Vector512<float> g1, Vector512<float> g2,
        ref Vector512<float> a0, ref Vector512<float> a1, ref Vector512<float> a2, ref Vector512<float> a3)
    {
        var x0 = Vector512.Load(p); var x1 = Vector512.Load(p + inC); var x2 = Vector512.Load(p + 2 * inC);
        a0 = Vector512.FusedMultiplyAdd(x0, g0, a0); a0 = Vector512.FusedMultiplyAdd(x1, g1, a0); a0 = Vector512.FusedMultiplyAdd(x2, g2, a0);
        var x3 = Vector512.Load(p + 3 * inC); var x4 = Vector512.Load(p + 4 * inC);
        a1 = Vector512.FusedMultiplyAdd(x2, g0, a1); a1 = Vector512.FusedMultiplyAdd(x3, g1, a1); a1 = Vector512.FusedMultiplyAdd(x4, g2, a1);
        var x5 = Vector512.Load(p + 5 * inC); var x6 = Vector512.Load(p + 6 * inC);
        a2 = Vector512.FusedMultiplyAdd(x4, g0, a2); a2 = Vector512.FusedMultiplyAdd(x5, g1, a2); a2 = Vector512.FusedMultiplyAdd(x6, g2, a2);
        var x7 = Vector512.Load(p + 7 * inC); var x8 = Vector512.Load(p + 8 * inC);
        a3 = Vector512.FusedMultiplyAdd(x6, g0, a3); a3 = Vector512.FusedMultiplyAdd(x7, g1, a3); a3 = Vector512.FusedMultiplyAdd(x8, g2, a3);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Tap(float* p, long px, Vector512<float> f, ref Vector512<float> a0, ref Vector512<float> a1,
        ref Vector512<float> a2, ref Vector512<float> a3)
    {
        a0 = Vector512.FusedMultiplyAdd(Vector512.Load(p), f, a0);
        a1 = Vector512.FusedMultiplyAdd(Vector512.Load(p + px), f, a1);
        a2 = Vector512.FusedMultiplyAdd(Vector512.Load(p + 2 * px), f, a2);
        a3 = Vector512.FusedMultiplyAdd(Vector512.Load(p + 3 * px), f, a3);
    }

    /// <summary>min(max(x, lo), hi) with std::max / std::min semantics (NaN propagates): vmaxps(lo, x) returns x
    /// unless lo &gt; x, vminps(hi, x) returns x unless hi &lt; x.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Clamp(Vector512<float> x, Vector512<float> lo, Vector512<float> hi) =>
        Avx512F.Min(hi, Avx512F.Max(lo, x));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Scalar(float* inB, float* fData, float* bData, int ic, int oc, int iy0, int ix0, int kyStart, int kyEnd,
        int kxStart, int kxEnd, int inW, int inC, int fw, int outC, int dh, int dw, float actMin, float actMax)
    {
        float total = 0f;
        for (int ky = kyStart; ky < kyEnd; ky++)
        {
            int iy = iy0 + dh * ky;
            for (int kx = kxStart; kx < kxEnd; kx++)
            {
                int ix = ix0 + dw * kx;
                total += inB[((long)iy * inW + ix) * inC + ic] * fData[((long)ky * fw + kx) * outC + oc];
            }
        }
        float bv = bData != null ? bData[oc] : 0f;
        return ActivationFunctionWithMinMax(total + bv, actMin, actMax);
    }
}
