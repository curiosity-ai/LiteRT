// Port of tflite/kernels/depthwise_conv.cc (float32 path).
// Port note: the optimized kernel vectorizes over output channels (Vector<float>) and
// parallelizes over (batch, output row); accumulation order per output matches the
// reference kernel (filter_y, filter_x), so results equal reference_ops::DepthwiseConv
// up to FMA contraction.
using System.Numerics;
using System.Runtime.CompilerServices;
using LiteRT.Runtime.Kernels.Internal;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe class DepthwiseConvKernel
{
    private sealed class OpData { public TfLitePaddingValues Padding; public int DepthMultiplier; }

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
        if (input.Type != TfLiteType.Float32)
            Fail($"DEPTHWISE_CONV_2D: type {input.Type.GetName()} is not supported yet by the C# port.");
        output.Type = TfLiteType.Float32;
        EnsureTypesEq(filter.Type, TfLiteType.Float32);
        EnsureEq(filter.Dims[0], 1);
        int inputChannels = input.Dims[3];
        int outputChannels = filter.Dims[3];
        EnsureEq(outputChannels % inputChannels, 0);
        data.DepthMultiplier = outputChannels / inputChannels;
        if (hasBias)
        {
            var bias = GetInput(context, node, 2);
            EnsureTypesEq(bias.Type, TfLiteType.Float32);
            EnsureEq(NumDimensions(bias), 1);
            EnsureEq(filter.Dims[3], bias.Dims[0]);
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
        CalculateActivationRange(p.Activation, out float min, out float max);
        DepthwiseConvFloat(input, filter, bias, output, p, data.Padding, data.DepthMultiplier, min, max, context.CpuBackendContext);
        return TfLiteStatus.Ok;
    }

    internal static void DepthwiseConvFloat(TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias, TfLiteTensor output,
        TfLiteDepthwiseConvParams p, TfLitePaddingValues pad, int depthMultiplier, float actMin, float actMax, CpuBackendContext ctx)
    {
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], inC = input.Dims[3];
        int fh = filter.Dims[1], fw = filter.Dims[2];
        int outH = output.Dims[1], outW = output.Dims[2], outC = output.Dims[3];
        float* inData = (float*)input.Data;
        float* fData = (float*)filter.Data;
        float* bData = bias != null ? (float*)bias.Data : null;
        float* oData = (float*)output.Data;
        int sh = p.StrideHeight, sw = p.StrideWidth, dh = p.DilationHeightFactor, dw = p.DilationWidthFactor;
        int padH = pad.Height, padW = pad.Width;
        int dm = depthMultiplier;

        void Rows(int start, int end)
        {
            int vl = Vector<float>.Count;
            var lo = new Vector<float>(actMin);
            var hi = new Vector<float>(actMax);
            for (int r = start; r < end; r++)
            {
                int b = r / outH, oy = r % outH;
                float* inB = inData + (long)b * inH * inW * inC;
                for (int ox = 0; ox < outW; ox++)
                {
                    float* dst = oData + (((long)b * outH + oy) * outW + ox) * outC;
                    int iy0 = oy * sh - padH;
                    int ix0 = ox * sw - padW;
                    if (dm == 1)
                    {
                        int c = 0;
                        for (; c <= outC - vl; c += vl)
                        {
                            var acc = Vector<float>.Zero;
                            for (int ky = 0; ky < fh; ky++)
                            {
                                int iy = iy0 + dh * ky;
                                if ((uint)iy >= (uint)inH) continue;
                                for (int kx = 0; kx < fw; kx++)
                                {
                                    int ix = ix0 + dw * kx;
                                    if ((uint)ix >= (uint)inW) continue;
                                    var iv = Unsafe.ReadUnaligned<Vector<float>>(inB + ((long)iy * inW + ix) * inC + c);
                                    var fv = Unsafe.ReadUnaligned<Vector<float>>(fData + ((long)ky * fw + kx) * outC + c);
                                    acc += iv * fv;
                                }
                            }
                            if (bData != null) acc += Unsafe.ReadUnaligned<Vector<float>>(bData + c);
                            acc = Vector.ConditionalSelect(Vector.LessThan(acc, lo), lo, acc);
                            acc = Vector.ConditionalSelect(Vector.LessThan(hi, acc), hi, acc);
                            Unsafe.WriteUnaligned(dst + c, acc);
                        }
                        for (; c < outC; c++) dst[c] = Scalar(c, c);
                    }
                    else
                    {
                        for (int ic = 0; ic < inC; ic++)
                            for (int m = 0; m < dm; m++)
                            {
                                int oc = m + ic * dm;
                                dst[oc] = Scalar(ic, oc);
                            }
                    }

                    float Scalar(int ic, int oc)
                    {
                        float total = 0f;
                        for (int ky = 0; ky < fh; ky++)
                        {
                            int iy = iy0 + dh * ky;
                            if ((uint)iy >= (uint)inH) continue;
                            for (int kx = 0; kx < fw; kx++)
                            {
                                int ix = ix0 + dw * kx;
                                if ((uint)ix >= (uint)inW) continue;
                                total += inB[((long)iy * inW + ix) * inC + ic] * fData[((long)ky * fw + kx) * outC + oc];
                            }
                        }
                        float bv = bData != null ? bData[oc] : 0f;
                        return ActivationFunctionWithMinMax(total + bv, actMin, actMax);
                    }
                }
            }
        }

        int totalRows = batches * outH;
        long work = (long)totalRows * outW * outC * fh * fw;
        int threads = ctx.EffectiveNumThreads;
        if (threads <= 1 || work < 1 << 16 || totalRows < 2) { Rows(0, totalRows); return; }
        int tasks = Math.Min(threads, totalRows);
        ctx.Execute(tasks, t => Rows(totalRows * t / tasks, totalRows * (t + 1) / tasks));
    }
}
