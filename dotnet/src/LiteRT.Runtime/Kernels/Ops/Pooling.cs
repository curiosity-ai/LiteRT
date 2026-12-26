// Port of tflite/kernels/pooling.cc (float32 average / max / L2 pooling).
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe class PoolingKernel
{
    private enum PoolType { Average, Max, L2 }

    private sealed class OpData
    {
        public TfLitePaddingValues Padding;
        /// <summary>Float AVERAGE_POOL_2D outside exact mode runs XNNPACK's operator (see <see cref="XnnAvgPool"/>).</summary>
        public bool Xnn;
        /// <summary>Float MAX_POOL_2D outside exact mode runs XNNPACK's operator (see <see cref="XnnMaxPool"/>).</summary>
        public bool XnnMax;
        /// <summary>1x1 average / max pools outside exact mode: the delegate defines a clamp, which XNNPACK elides
        /// (a copy) without an activation.</summary>
        public bool XnnCopy;
        /// <summary>XNNPACK splits the pool into a horizontal and a vertical pass through <see cref="ScratchIndex"/>.</summary>
        public bool Decompose, HorizontalFirst;
        public int ScratchIndex = -1;
    }

    /// <summary>A float pool that XNNPACK runs as a clamp node (1x1 window, default mode) and its bounds.</summary>
    internal static bool IsXnnClamp(TfLiteNode node, out float lo, out float hi)
    {
        lo = float.NegativeInfinity;
        hi = float.PositiveInfinity;
        if (node.UserData is not OpData { XnnCopy: true } || node.BuiltinData is not TfLitePoolParams p) return false;
        CalculateActivationRange(p.Activation, true, out lo, out hi);
        return true;
    }

    public static TfLiteRegistration RegisterAverage() => Make(PoolType.Average);
    public static TfLiteRegistration RegisterMax() => Make(PoolType.Max);
    public static TfLiteRegistration RegisterL2() => Make(PoolType.L2);

    private static TfLiteRegistration Make(PoolType type) => new()
    {
        Init = (c, n, b) => new OpData(),
        Prepare = (c, n) => Prepare(c, n, type),
        Invoke = (c, n) => Eval(c, n, type),
    };

    /// <summary>Port of pooling.cc <c>GenericPrepare</c>.</summary>
    private static TfLiteStatus Prepare(TfLiteContext context, TfLiteNode node, PoolType type)
    {
        var p = (TfLitePoolParams)node.BuiltinData!;
        var data = (OpData)node.UserData!;
        EnsureEq(NumInputs(node), 1);
        EnsureEq(NumOutputs(node), 1);
        var output = GetOutput(context, node, 0);
        var input = GetInput(context, node, 0);
        EnsureEq(NumDimensions(input), 4);
        EnsureTypesEq(input.Type, output.Type);
        int batches = input.Dims[0], height = input.Dims[1], width = input.Dims[2], channels = input.Dims[3];
        data.Padding = PaddingUtil.ComputePaddingHeightWidth(p.StrideHeight, p.StrideWidth, 1, 1, height, width,
            p.FilterHeight, p.FilterWidth, p.Padding, out int outHeight, out int outWidth);
        p.ComputedPadding = data.Padding;
        // Port note: upstream's default CPU path delegates float AVERAGE_POOL_2D / MAX_POOL_2D to XNNPACK (1x1 windows
        // become a clamp, a copy without an activation). Outside exact mode the port reproduces XNNPACK's operators,
        // including their separable decomposition; exact mode keeps the builtin kernels.
        // The delegate rejects pools whose stride exceeds the window (CheckPoolingParams): those run the builtin kernel.
        bool xnnMode = input.Type == TfLiteType.Float32 && !(context.CpuBackendContext?.ExactRequantization ?? true)
            && p.StrideHeight <= p.FilterHeight && p.StrideWidth <= p.FilterWidth;
        data.XnnCopy = xnnMode && type != PoolType.L2 && p.FilterHeight == 1 && p.FilterWidth == 1;
        data.XnnMax = xnnMode && type == PoolType.Max && !data.XnnCopy;
        data.Xnn = xnnMode && type == PoolType.Average && !data.XnnCopy;
        data.Decompose = (data.Xnn || data.XnnMax) && XnnAvgPool.ShouldDecompose(p.FilterHeight, p.FilterWidth, p.StrideHeight,
            p.StrideWidth, height, width, p.Padding == TfLitePadding.Same, out data.HorizontalFirst);
        if (data.Decompose)
        {
            if (data.ScratchIndex < 0) context.AddTensors(1, out data.ScratchIndex);
            node.Temporaries = [data.ScratchIndex];
            var scratch = context.GetTensor(data.ScratchIndex);
            scratch.Type = TfLiteType.Float32;
            scratch.AllocationType = TfLiteAllocationType.ArenaRw;
            int[] mid = data.HorizontalFirst ? [batches, height, outWidth, channels] : [batches, outHeight, width, channels];
            var st = context.ResizeTensor(scratch, mid);
            if (st != TfLiteStatus.Ok) return st;
        }
        else node.Temporaries = [];
        return context.ResizeTensor(output, [batches, outHeight, outWidth, channels]);
    }

    private static TfLiteStatus Eval(TfLiteContext context, TfLiteNode node, PoolType type)
    {
        var p = (TfLitePoolParams)node.BuiltinData!;
        var data = (OpData)node.UserData!;
        var input = GetInput(context, node, 0);
        var output = GetOutput(context, node, 0);
        if ((QuantRange.IsQuantized8(input.Type) || input.Type == TfLiteType.Int16) && type != PoolType.L2)
        {
            QuantPooling.Eval(type == PoolType.Max, input, output, p, data.Padding);
            return TfLiteStatus.Ok;
        }
        if (input.Type != TfLiteType.Float32)
            return UnsupportedType(input.Type, type switch { PoolType.Average => "AVERAGE_POOL_2D", PoolType.Max => "MAX_POOL_2D", _ => "L2_POOL_2D" });
        float min, max;
        if (data.Xnn || data.XnnMax) XnnActivationRange(node, p.Activation, out min, out max);
        else CalculateActivationRange(p.Activation, data.XnnCopy, out min, out max);
        if (data.XnnCopy)
        {
            EvalXnnClamp(input, output, p.Activation != TfLiteFusedActivation.None, min, max);
            return TfLiteStatus.Ok;
        }
        if (data.Xnn)
        {
            EvalXnnAverage(context, node, data, p, input, output, min, max);
            return TfLiteStatus.Ok;
        }
        if (data.XnnMax)
        {
            EvalXnnMax(context, data, p, input, output, min, max);
            return TfLiteStatus.Ok;
        }
        PoolFloat(type, input, output, p, data.Padding, min, max, context.CpuBackendContext);
        return TfLiteStatus.Ok;
    }

    /// <summary>A 1x1 pool as the delegate runs it: a copy without an activation, else XNNPACK's clamp under DAZ
    /// (vmaxps(min, x) then vminps(max, ·) on the flushed input; -0 and NaN pass).</summary>
    private static void EvalXnnClamp(TfLiteTensor input, TfLiteTensor output, bool clamp, float min, float max)
    {
        var src = input.AsSpan<float>();
        var dst = output.AsSpan<float>();
        if (!clamp) { src.CopyTo(dst); return; }
        for (int i = 0; i < src.Length; i++)
        {
            float x = XnnDenormals.Daz(src[i]);
            x = min > x ? min : x;
            dst[i] = max < x ? max : x;
        }
    }

    private static void EvalXnnMax(TfLiteContext context, OpData data, TfLitePoolParams p, TfLiteTensor input,
        TfLiteTensor output, float min, float max)
    {
        int b = input.Dims[0], h = input.Dims[1], w = input.Dims[2], c = input.Dims[3];
        int oh = output.Dims[1], ow = output.Dims[2];
        var ctx = context.CpuBackendContext;
        float* src = (float*)input.Data, dst = (float*)output.Data;
        int padTop = data.Padding.Height, padLeft = data.Padding.Width;
        if (!data.Decompose)
        {
            XnnMaxPool.Pool(src, dst, b, h, w, c, p.FilterHeight, p.FilterWidth, p.StrideHeight, p.StrideWidth,
                padTop, padLeft, oh, ow, min, max, ctx);
            return;
        }
        // decompose_separable_pooling_node (max pools too): pass 1 is unclamped, pass 2 keeps the activation.
        float* mid = (float*)context.GetTensor(data.ScratchIndex).Data;
        if (data.HorizontalFirst)
        {
            XnnMaxPool.Pool(src, mid, b, h, w, c, 1, p.FilterWidth, 1, p.StrideWidth, 0, padLeft, h, ow,
                float.NegativeInfinity, float.PositiveInfinity, ctx);
            XnnMaxPool.Pool(mid, dst, b, h, ow, c, p.FilterHeight, 1, p.StrideHeight, 1, padTop, 0, oh, ow, min, max, ctx);
        }
        else
        {
            XnnMaxPool.Pool(src, mid, b, h, w, c, p.FilterHeight, 1, p.StrideHeight, 1, padTop, 0, oh, w,
                float.NegativeInfinity, float.PositiveInfinity, ctx);
            XnnMaxPool.Pool(mid, dst, b, oh, w, c, 1, p.FilterWidth, 1, p.StrideWidth, 0, padLeft, oh, ow, min, max, ctx);
        }
    }

    private static void EvalXnnAverage(TfLiteContext context, TfLiteNode node, OpData data, TfLitePoolParams p,
        TfLiteTensor input, TfLiteTensor output, float min, float max)
    {
        using var ftz = XnnFpu.Enter(); // XNNPACK's operators run with FTZ + DAZ
        int b = input.Dims[0], h = input.Dims[1], w = input.Dims[2], c = input.Dims[3];
        int oh = output.Dims[1], ow = output.Dims[2];
        var ctx = context.CpuBackendContext;
        float* src = (float*)input.Data, dst = (float*)output.Data;
        int padTop = data.Padding.Height, padLeft = data.Padding.Width;
        if (!data.Decompose)
        {
            XnnAvgPool.Pool(src, dst, b, h, w, c, p.FilterHeight, p.FilterWidth, p.StrideHeight, p.StrideWidth,
                padTop, padLeft, oh, ow, min, max, ctx);
            return;
        }
        // decompose_separable_pooling_node: pass 1 is unclamped, pass 2 keeps the activation.
        float* mid = (float*)context.GetTensor(data.ScratchIndex).Data;
        if (data.HorizontalFirst)
        {
            XnnAvgPool.Pool(src, mid, b, h, w, c, 1, p.FilterWidth, 1, p.StrideWidth, 0, padLeft, h, ow,
                float.NegativeInfinity, float.PositiveInfinity, ctx);
            XnnAvgPool.Pool(mid, dst, b, h, ow, c, p.FilterHeight, 1, p.StrideHeight, 1, padTop, 0, oh, ow, min, max, ctx);
        }
        else
        {
            XnnAvgPool.Pool(src, mid, b, h, w, c, p.FilterHeight, 1, p.StrideHeight, 1, padTop, 0, oh, w,
                float.NegativeInfinity, float.PositiveInfinity, ctx);
            XnnAvgPool.Pool(mid, dst, b, oh, w, c, 1, p.FilterWidth, 1, p.StrideWidth, 0, padLeft, oh, ow, min, max, ctx);
        }
    }

    private struct PoolRowsTask : IRangeTask
    {
        public float actMax, actMin;
        public int depth, fhh, fww, inH, inW, outH, outW, sh, sw;
        public float* inData, oData;
        public TfLitePaddingValues pad;
        public PoolType type;
        public void Run(long start__, long end__) => Body((int)start__, (int)end__);

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private readonly void Body(int start, int end)
        {
            // Copy fields to locals so the JIT can enregister them (stores through pointers may alias `this`).
            var actMax = this.actMax;
            var actMin = this.actMin;
            var depth = this.depth;
            var fhh = this.fhh;
            var fww = this.fww;
            var inH = this.inH;
            var inW = this.inW;
            var outH = this.outH;
            var outW = this.outW;
            var sh = this.sh;
            var sw = this.sw;
            var inData = this.inData;
            var oData = this.oData;
            var pad = this.pad;
            var type = this.type;
            int vl = Vector<float>.Count;
            var lo = new Vector<float>(actMin);
            var hi = new Vector<float>(actMax);
            for (int r = start; r < end; r++)
            {
                int b = r / outH, oy = r % outH;
                for (int ox = 0; ox < outW; ox++)
                {
                    int inXOrigin = ox * sw - pad.Width;
                    int inYOrigin = oy * sh - pad.Height;
                    // Compute the boundaries of the filter region clamped so as to ensure
                    // that the filter window fits in the input array.
                    int fxStart = Math.Max(0, -inXOrigin);
                    int fxEnd = Math.Min(fww, inW - inXOrigin);
                    int fyStart = Math.Max(0, -inYOrigin);
                    int fyEnd = Math.Min(fhh, inH - inYOrigin);
                    float* dst = oData + (((long)b * outH + oy) * outW + ox) * depth;
                    float* src = inData + (((long)b * inH + inYOrigin) * inW + inXOrigin) * depth;
                    int count = (fxEnd - fxStart) * (fyEnd - fyStart);
                    int c = 0;
                    if (Vector512.IsHardwareAccelerated && depth >= 16)
                    {
                        // The last vector overlaps the previous one (the same per-channel results are stored again).
                        for (int c16 = 0; c16 < depth; c16 += 16)
                            Channels512(type, src + Math.Min(c16, depth - 16), dst + Math.Min(c16, depth - 16), fyStart, fyEnd, fxStart,
                                fxEnd, (long)inW * depth, depth, count, actMin, actMax);
                        continue;
                    }
                    for (; c < depth && depth >= vl; c += vl)
                    {
                        c = Math.Min(c, depth - vl);
                        Vector<float> acc = type == PoolType.Max ? new Vector<float>(float.MinValue)
                            : Vector<float>.Zero;
                        for (int fy = fyStart; fy < fyEnd; fy++)
                        {
                            int iy = inYOrigin + fy;
                            for (int fx = fxStart; fx < fxEnd; fx++)
                            {
                                int ix = inXOrigin + fx;
                                var v = Unsafe.ReadUnaligned<Vector<float>>(inData + (((long)b * inH + iy) * inW + ix) * depth + c);
                                acc = type switch
                                {
                                    PoolType.Max => Vector.ConditionalSelect(Vector.LessThan(acc, v), v, acc),
                                    PoolType.L2 => acc + v * v,
                                    _ => acc + v,
                                };
                            }
                        }
                        if (type == PoolType.Average) acc /= new Vector<float>(count);
                        else if (type == PoolType.L2) acc = Vector.SquareRoot(acc / new Vector<float>(count));
                        acc = Vector.ConditionalSelect(Vector.LessThan(acc, lo), lo, acc);
                        acc = Vector.ConditionalSelect(Vector.LessThan(hi, acc), hi, acc);
                        Unsafe.WriteUnaligned(dst + c, acc);
                    }
                    for (; c < depth; c++)
                    {
                        float acc = type == PoolType.Max ? float.MinValue : 0f;
                        for (int fy = fyStart; fy < fyEnd; fy++)
                        {
                            int iy = inYOrigin + fy;
                            for (int fx = fxStart; fx < fxEnd; fx++)
                            {
                                int ix = inXOrigin + fx;
                                float v = inData[(((long)b * inH + iy) * inW + ix) * depth + c];
                                acc = type switch
                                {
                                    PoolType.Max => acc < v ? v : acc,
                                    PoolType.L2 => acc + v * v,
                                    _ => acc + v,
                                };
                            }
                        }
                        if (type == PoolType.Average) acc /= count;
                        else if (type == PoolType.L2) acc = MathF.Sqrt(acc / count);
                        dst[c] = ActivationFunctionWithMinMax(acc, actMin, actMax);
                    }
                }
            }
        }
    }

    /// <summary>16 channels of one output: the same per-channel operations as the scalar loop, in the same order.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Channels512(PoolType type, float* src, float* dst, int fyStart, int fyEnd, int fxStart, int fxEnd, long rowStride,
        int depth, int count, float actMin, float actMax)
    {
        var acc = type == PoolType.Max ? Vector512.Create(float.MinValue)
            : Vector512<float>.Zero;
        for (int fy = fyStart; fy < fyEnd; fy++)
        {
            float* row = src + fy * rowStride;
            for (int fx = fxStart; fx < fxEnd; fx++)
            {
                var v = Vector512.Load(row + (long)fx * depth);
                acc = type switch
                {
                    PoolType.Max => Vector512.ConditionalSelect(Vector512.LessThan(acc, v), v, acc),
                    PoolType.L2 => acc + v * v,
                    _ => acc + v,
                };
            }
        }
        if (type == PoolType.Average) acc /= Vector512.Create((float)count);
        else if (type == PoolType.L2) acc = Vector512.Sqrt(acc / Vector512.Create((float)count));
        var lo = Vector512.Create(actMin);
        var hi = Vector512.Create(actMax);
        acc = Vector512.ConditionalSelect(Vector512.LessThan(acc, lo), lo, acc);
        acc = Vector512.ConditionalSelect(Vector512.LessThan(hi, acc), hi, acc);
        acc.Store(dst);
    }

    private static void PoolFloat(PoolType type, TfLiteTensor input, TfLiteTensor output, TfLitePoolParams p,
        TfLitePaddingValues pad, float actMin, float actMax, CpuBackendContext ctx)
    {
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], depth = input.Dims[3];
        int outH = output.Dims[1], outW = output.Dims[2];
        float* inData = (float*)input.Data;
        float* oData = (float*)output.Data;
        int sh = p.StrideHeight, sw = p.StrideWidth, fhh = p.FilterHeight, fww = p.FilterWidth;


        int totalRows = batches * outH;
        long work = (long)totalRows * outW * depth * fhh * fww;
        int threads = ctx.EffectiveNumThreads;
        var task = new PoolRowsTask { actMax = actMax, actMin = actMin, depth = depth, fhh = fhh, fww = fww, inData = inData, inH = inH, inW = inW, oData = oData, outH = outH, outW = outW, pad = pad, sh = sh, sw = sw, type = type };
        if (threads <= 1 || work < 1 << 16 || totalRows < 2) { task.Run(0, totalRows); return; }
        int tasks = Math.Min(threads, totalRows);
        ctx.ExecuteRanges(tasks, totalRows, ref task);
    }
}
