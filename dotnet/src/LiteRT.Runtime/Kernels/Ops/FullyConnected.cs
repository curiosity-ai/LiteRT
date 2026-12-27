// Port of tflite/kernels/fully_connected.cc (float32 path; int8 in QuantizedOps.cs, hybrid in HybridOps.cs,
// int4 / blockwise filters in FullyConnectedBlockwise.cs).
using System.Runtime.InteropServices;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe class FullyConnectedKernel
{
    private sealed class OpData : IDisposable
    {
        public readonly PackedMatrix Packed = new();
        /// <summary>Exact mode, float: scratch of <see cref="EigenGemm"/>.</summary>
        public readonly EigenGemm.Workspace EigenScratch = new();
        public bool PackedIsConstant;
        /// <summary>Float node the XNNPACK delegate takes (<see cref="XnnTakesFloat"/>); else the builtin kernel runs.</summary>
        public bool XnnFloat;
        /// <summary>The runtime weights are quasi-static (<see cref="TfLiteTensor.QuasiStatic"/>) and packed.</summary>
        public bool QuasiPacked;
        public nint PackedSource;
        public QuantGemmData? Quant;
        public HybridGemmData? Hybrid;
        /// <summary>XNNPACK's dynamically quantized path (FullyConnectedQd8), the default for hybrid nodes.</summary>
        public FullyConnectedQd8.Data? Qd8;
        /// <summary>XNNPACK's blockwise int4 path (FullyConnectedQb4w), the default for blockwise int4 filters.</summary>
        public FullyConnectedQb4w.Data? Qb4w;
        public bool Int16, Int16Acc32;
        public int ActMin, ActMax;
        public FullyConnected4Bit.Data? Op4Bit;
        public BlockwiseFullyConnected.Data? Blockwise;
        public SparseFullyConnected.Data? Sparse;
        public bool Shuffled, Int8ToFloat;
        public int OutputMultiplier, OutputShift;
        // int2 / int4 filters outside the 4-bit kernels are unpacked to int8 (upstream unpacks per Eval).
        public TfLiteTensor? Unpacked;
        public sbyte* UnpackedData;
        public long UnpackedCapacity;
        public nint UnpackedSource;
        public void Dispose()
        {
            Packed.Dispose();
            EigenScratch.Dispose();
            Quant?.Dispose();
            Hybrid?.Dispose();
            Qd8?.Dispose();
            Qb4w?.Dispose();
            Op4Bit?.Dispose();
            Blockwise?.Dispose();
            Sparse?.Dispose();
            if (UnpackedData != null) NativeMemory.AlignedFree(UnpackedData);
            UnpackedData = null;
            UnpackedCapacity = 0;
        }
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
        var p = (TfLiteFullyConnectedParams)node.BuiltinData!;
        var data = (OpData)node.UserData!;
        Ensure(node.Inputs.Length == 2 || node.Inputs.Length == 3);
        // Shuffled formats need a workspace to store the shuffled input activations.
        EnsureEq(node.Outputs.Length, p.WeightsFormat == TfLiteFullyConnectedWeightsFormat.Default ? 1 : 2);
        var input = GetInput(context, node, 0);
        var filter = GetInput(context, node, 1);
        var bias = node.Inputs.Length == 3 ? GetOptionalInputTensor(context, node, 2) : null;
        var output = GetOutput(context, node, 0);

        long inputSize = input.NumElements;
        if (FullyConnectedQb4w.Applies(context, p, input, filter, bias, output, out int qbBlockSize, out var qbScale))
        {
            data.Op4Bit?.Dispose();
            data.Op4Bit = null;
            data.Blockwise?.Dispose();
            data.Blockwise = null;
            data.Qb4w ??= new FullyConnectedQb4w.Data();
            FullyConnectedQb4w.Prepare(filter, qbBlockSize, qbScale!, data.Qb4w, FullyConnectedQb4w.Selected);
            return context.ResizeTensor(output, OutputShape(p, input, filter, (int)(inputSize / filter.Dims[1])));
        }
        data.Qb4w?.Dispose();
        data.Qb4w = null;
        data.Op4Bit = null;
        data.Blockwise = null;
        data.Sparse?.Dispose();
        data.Sparse = null;
        if (filter.Quantization.Type == TfLiteQuantizationType.BlockwiseQuantizationV2)
        {
            data.Blockwise = new BlockwiseFullyConnected.Data();
            int rows = BlockwiseFullyConnected.Prepare(context, node, p, input, filter, bias, output, data.Blockwise);
            return context.ResizeTensor(output, OutputShape(p, input, filter, rows));
        }
        EnsureNotNull(filter);
        bool isQuantizedFilter = filter.Type is TfLiteType.UInt8 or TfLiteType.Int8 or TfLiteType.Int4 or TfLiteType.Int2;
        bool isHybrid = isQuantizedFilter && input.Type == TfLiteType.Float32;
        if (!isHybrid)
            Ensure(p.Activation is TfLiteFusedActivation.None or TfLiteFusedActivation.Relu or TfLiteFusedActivation.ReluN1To1
                or TfLiteFusedActivation.Relu6);
        // The hybrid kernels and the int4 / int2 kernels don't apply filter zero points.
        if (isHybrid || filter.Type is TfLiteType.Int4 or TfLiteType.Int2)
            EnsureMsg(VerifyQuantizationZeroPoint(filter, 0), "Unsupported filter quantization zero-point value.");
        if (filter.Quantization.Type == TfLiteQuantizationType.BlockwiseQuantization)
            FullyConnected4Bit.CheckBlockwiseZeroPointsAreZero(context, filter);
        EnsureNumDims2(filter);
        if (p.KeepNumDims) Ensure(NumDimensions(input) >= 1);
        if (filter.Dims[1] == 0)
        {
            int[] os;
            if (p.KeepNumDims)
            {
                os = CopyDims(input);
                os[^1] = filter.Dims[0];
            }
            else
            {
                int bs = 1;
                for (int i = 0; i < input.Dims.Length - 1; i++) bs *= input.Dims[i];
                os = [bs, filter.Dims[0]];
            }
            return context.ResizeTensor(output, os);
        }
        int batchSize = (int)(inputSize / filter.Dims[1]);
        int numUnits = filter.Dims[0];
        if (bias != null) EnsureEq(bias.NumElements, (long)filter.Dims[0]);

        data.Shuffled = false;
        data.Int8ToFloat = false;
        if (input.Type is TfLiteType.UInt8 or TfLiteType.Int8 or TfLiteType.Int16 && output.Type is TfLiteType.Float32 or TfLiteType.Float16)
        {
            EnsureMsg(filter.Sparsity == null, "FullyConnected with int8 input and float output does not support sparse filters.");
            EnsureMsg(input.Type == TfLiteType.Int8 && filter.Type is TfLiteType.Int8 or TfLiteType.Int4 or TfLiteType.Int2,
                "FULLY_CONNECTED with float output needs int8 input and int8 / int4 / int2 weights.");
            if (bias != null) Ensure(bias.Type == output.Type || bias.Type == TfLiteType.Float32);
            EnsureEq((int)input.Quantization.Type, (int)TfLiteQuantizationType.AffineQuantization);
            var ia = input.Quantization.Affine;
            Ensure(ia != null && ia.Scale.Length == 1 && input.Params.Scale > 0 && float.IsFinite(input.Params.Scale));
            Ensure(ia!.ZeroPoint.Length <= 1);
            EnsureEq((int)filter.Quantization.Type, (int)TfLiteQuantizationType.AffineQuantization);
            var fa = filter.Quantization.Affine!;
            if (fa.Scale.Length > 1)
            {
                EnsureEq(fa.QuantizedDimension, 0);
                EnsureEq(fa.Scale.Length, filter.Dims[0]);
                foreach (float sc in fa.Scale) Ensure(sc > 0 && float.IsFinite(sc));
                EnsureMsg(VerifyQuantizationZeroPoint(filter, 0), "Unsupported filter quantization zero-point value.");
            }
            else
            {
                Ensure(fa.Scale[0] > 0 && float.IsFinite(fa.Scale[0]));
                Ensure(fa.ZeroPoint.Length <= 1);
            }
            EnsureMsg(p.Activation is TfLiteFusedActivation.None or TfLiteFusedActivation.Relu or TfLiteFusedActivation.ReluN1To1
                    or TfLiteFusedActivation.Relu6,
                "FullyConnected with int8 input and float output only supports NONE, RELU, RELU_N1_TO_1 and RELU6 activations.");
            if (PackedInt.IsPacked(filter.Type)) UnpackedFilter(filter, data);
            else data.Unpacked = null;
            data.Int8ToFloat = true;
            return context.ResizeTensor(output, OutputShape(p, input, filter, batchSize));
        }
        if (p.WeightsFormat == TfLiteFullyConnectedWeightsFormat.Shuffled4x16Int8 &&
            filter.Type is TfLiteType.UInt8 or TfLiteType.Int8 or TfLiteType.Int4 or TfLiteType.Int2 or TfLiteType.Int16)
        {
            EnsureTypesEq(input.Type, TfLiteType.UInt8);
            EnsureTypesEq(filter.Type, TfLiteType.UInt8);
            EnsureTypesEq(output.Type, TfLiteType.Int16);
            if (bias != null) EnsureTypesEq(bias.Type, TfLiteType.Int32);
            QuantizationUtil.QuantizeMultiplier(GetQuantizedConvolutionMultiplier(input, filter, bias, output),
                out data.OutputMultiplier, out data.OutputShift);
            CalculateActivationRangeQuantized(p.Activation, output, out data.ActMin, out data.ActMax);
            data.Shuffled = true;
            return context.ResizeTensor(output, OutputShape(p, input, filter, batchSize));
        }
        if (filter.Sparsity != null)
        {
            EnsureMsg(!PackedInt.IsPacked(filter.Type), "Sparse int4 / int2 FULLY_CONNECTED filters are not supported.");
            data.Sparse = new SparseFullyConnected.Data();
            SparseFullyConnected.Prepare(context, p, input, filter, bias, output, numUnits, data.Sparse);
            return context.ResizeTensor(output, OutputShape(p, input, filter, batchSize));
        }
        data.Qd8?.Dispose();
        data.Qd8 = null;
        if (isHybrid && FullyConnectedQd8.Applies(context, input, filter))
        {
            if (bias != null) EnsureTypesEq(bias.Type, TfLiteType.Float32);
            output.Type = TfLiteType.Float32;
            var int8Filter = PackedInt.IsPacked(filter.Type) ? UnpackedFilter(filter, data) : filter;
            // FORCE_FP16 (XnnFp16Plan): the node's f16 output datatype leaves its qdint8 input unpacked (qp8_f16_qc8w
            // has SME2 kernels only), and the fp32 rewrite does not revisit that: XNNPACK's own qd8 kernels.
            bool kai = FullyConnectedQd8.UsesKai(filter.Type) && node.Fp16 is not { Kind: XnnF16Kind.DynamicFullyConnected };
            data.Qd8 = new FullyConnectedQd8.Data
            {
                KeepNaN = FullyConnectedQd8.KeepsNaN(filter.Type), Kai = kai, Qc4w = filter.Type == TfLiteType.Int4,
            };
            FullyConnectedQd8.Prepare(int8Filter, data.Qd8);
            return context.ResizeTensor(output, OutputShape(p, input, filter, batchSize));
        }
        bool use4Bit = isHybrid && FullyConnected4Bit.Applies(input, filter, batchSize, numUnits);
        if (filter.Quantization.Type == TfLiteQuantizationType.BlockwiseQuantization)
        {
            EnsureMsg(filter.Type == TfLiteType.Int4, "FullyConnected only supports blockwise quantization for int4 filters.");
            EnsureMsg(use4Bit, "FullyConnected only supports blockwise quantized int4 filters that are constant, with float input, " +
                               "in the optimized kernel, with at least 4 output channels and an even input size of at least 32.");
            FullyConnected4Bit.CheckBlockwiseBlocks(context, filter);
        }
        else if (filter.Quantization.Type is not (TfLiteQuantizationType.NoQuantization or TfLiteQuantizationType.AffineQuantization))
        {
            throw new TfLiteException($"FullyConnected does not support {filter.Quantization.Type} quantization of its filter.");
        }
        if (use4Bit)
        {
            if (bias != null) EnsureTypesEq(bias.Type, TfLiteType.Float32);
            output.Type = TfLiteType.Float32;
            data.Op4Bit = new FullyConnected4Bit.Data();
            FullyConnected4Bit.Prepare(context, filter, batchSize, data.Op4Bit);
            return context.ResizeTensor(output, OutputShape(p, input, filter, batchSize));
        }
        if (PackedInt.IsPacked(filter.Type)) filter = UnpackedFilter(filter, data);
        else data.Unpacked = null;

        bool hybrid = input.Type == TfLiteType.Float32 && filter.Type is TfLiteType.Int8 or TfLiteType.UInt8;
        if (hybrid)
        {
            if (bias != null) EnsureTypesEq(bias.Type, TfLiteType.Float32);
            output.Type = TfLiteType.Float32;
            data.Hybrid ??= new HybridGemmData();
            HybridFullyConnected.Prepare(filter, data.Hybrid);
        }
        else if (input.Type == TfLiteType.Float32)
        {
            EnsureTypesEq(filter.Type, TfLiteType.Float32);
            if (bias != null) EnsureTypesEq(bias.Type, TfLiteType.Float32);
            output.Type = TfLiteType.Float32;
        }
        else if (input.Type == TfLiteType.Int16)
        {
            // 16x8: int16 activations, int8 weights (reference kernels).
            EnsureMsg(filter.Type == TfLiteType.Int8, $"FULLY_CONNECTED int16 x {filter.Type.GetName()} is not supported yet by the C# port.");
            output.Type = TfLiteType.Int16;
            if (bias != null) Ensure(bias.Type is TfLiteType.Int32 or TfLiteType.Int64);
            data.Int16 = true;
            data.Int16Acc32 = Int16Kernels.UseInt32Accumulator(bias, p.QuantizedBiasType);
            CalculateActivationRangeQuantized(p.Activation, output, out data.ActMin, out data.ActMax);
        }
        else
        {
            data.Quant ??= new QuantGemmData();
            QuantFullyConnected.Prepare(context, node, input, filter, bias, output, p, data.Quant);
        }

        data.XnnFloat = !context.CpuBackendContext.ExactRequantization && XnnTakesFloat(filter, bias, context.CpuBackendContext.XnnPackFlags);
        // Pack constant weights once (port of the ruy prepacked-weights cache).
        if (input.Type != TfLiteType.Float32 || hybrid) { }
        else if (IsConstantTensor(filter))
        {
            var xnn = data.XnnFloat ? XnnGemmKind.FullyConnected : XnnGemmKind.None;
            if (!data.PackedIsConstant || data.PackedSource != (nint)filter.Data || data.Packed.Xnn != xnn)
            {
                data.Packed.PackRowMajorNK((float*)filter.Data, numUnits, filter.Dims[1], filter.Dims[1], xnn);
                data.PackedIsConstant = true;
                data.PackedSource = (nint)filter.Data;
            }
        }
        else
        {
            data.PackedIsConstant = false;
            data.QuasiPacked = false;
            data.Packed.EnsureCapacity(numUnits, filter.Dims[1]);
        }

        return context.ResizeTensor(output, OutputShape(p, input, filter, batchSize));
    }

    private static int[] OutputShape(TfLiteFullyConnectedParams p, TfLiteTensor input, TfLiteTensor filter, int batchSize)
    {
        if (p.KeepNumDims)
        {
            EnsureEq(input.Dims[^1], filter.Dims[1]);
            var outSize = CopyDims(input);
            outSize[^1] = filter.Dims[0];
            return outSize;
        }
        return [batchSize, filter.Dims[0]];
    }

    private static void EnsureNotNull(TfLiteTensor t) => Ensure(t != null);

    /// <summary>EvalQuantized, float32 / float16 output: int64 accumulation, double rescale, float activation.</summary>
    private static void EvalInt8ToFloat(TfLiteFullyConnectedParams p, TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias,
        TfLiteTensor output)
    {
        var fa = filter.Quantization.Affine!;
        bool perChannel = fa.Scale.Length > 1;
        int filterZp = perChannel ? 0 : filter.Params.ZeroPoint;
        int inputZp = input.Params.ZeroPoint;
        double inputScale = input.Params.Scale;
        int depth = filter.Dims[0], accum = filter.Dims[1];
        long batches = output.NumElements / Math.Max(1, output.Dims[^1]);
        CalculateActivationRange(p.Activation, out float actMin, out float actMax);
        bool halfOut = output.Type == TfLiteType.Float16;
        bool halfBias = bias != null && bias.Type == TfLiteType.Float16;
        sbyte* x = (sbyte*)input.Data, w = (sbyte*)filter.Data;
        for (long b = 0; b < batches; b++)
        {
            sbyte* row = x + b * accum;
            for (int oc = 0; oc < depth; oc++)
            {
                sbyte* fr = w + (long)oc * accum;
                long acc = 0;
                for (int d = 0; d < accum; d++) acc += (long)(row[d] - inputZp) * (fr[d] - filterZp);
                double value = acc * inputScale * (double)(perChannel ? fa.Scale[oc] : fa.Scale[0]);
                if (bias != null) value += halfBias ? HalfUtil.F16ToFloat(((ushort*)bias.Data)[oc]) : ((float*)bias.Data)[oc];
                float result = ActivationFunctionWithMinMax((float)value, actMin, actMax);
                long oi = b * depth + oc;
                if (halfOut) ((ushort*)output.Data)[oi] = HalfUtil.FloatToF16(result);
                else ((float*)output.Data)[oi] = result;
            }
        }
    }

    /// <summary>fully_connected.cc VerifyQuantizationZeroPoint.</summary>
    private static bool VerifyQuantizationZeroPoint(TfLiteTensor t, int expected)
    {
        if (t.Quantization.Type == TfLiteQuantizationType.AffineQuantization && t.Quantization.Affine is { } a)
            foreach (int z in a.ZeroPoint)
                if (z != expected) return false;
        return true;
    }
    private static void EnsureNumDims2(TfLiteTensor t) => EnsureEq(NumDimensions(t), 2);

    /// <summary>An int8 view of an int2 / int4 filter (same shape and quantization), refreshed when the data changes.</summary>
    private static TfLiteTensor UnpackedFilter(TfLiteTensor filter, OpData d)
    {
        long count = filter.NumElements;
        if (count > d.UnpackedCapacity)
        {
            if (d.UnpackedData != null) NativeMemory.AlignedFree(d.UnpackedData);
            d.UnpackedData = (sbyte*)NativeMemory.AlignedAlloc((nuint)Math.Max(count, 1), 64);
            d.UnpackedCapacity = count;
            d.UnpackedSource = 0;
        }
        var v = d.Unpacked ??= new TfLiteTensor();
        v.Type = TfLiteType.Int8;
        v.Dims = filter.Dims;
        v.Bytes = count;
        v.Params = filter.Params;
        v.Quantization = filter.Quantization;
        v.Name = filter.Name;
        v.AllocationType = filter.AllocationType;
        v.Data = (byte*)d.UnpackedData;
        if (filter.Data != null && (d.UnpackedSource != (nint)filter.Data || !IsConstantTensor(filter)))
        {
            PackedInt.Unpack(filter, d.UnpackedData);
            d.UnpackedSource = (nint)filter.Data;
        }
        return v;
    }

    private static TfLiteStatus Eval(TfLiteContext context, TfLiteNode node)
    {
        var p = (TfLiteFullyConnectedParams)node.BuiltinData!;
        var data = (OpData)node.UserData!;
        var input = GetInput(context, node, 0);
        var filter = GetInput(context, node, 1);
        var bias = node.Inputs.Length == 3 ? GetOptionalInputTensor(context, node, 2) : null;
        var output = GetOutput(context, node, 0);
        if (output.NumElements == 0) return TfLiteStatus.Ok;
        if (data.Qb4w != null)
        {
            FullyConnectedQb4w.Eval(context, p, input, bias, output, data.Qb4w, node);
            return TfLiteStatus.Ok;
        }
        if (data.Blockwise != null)
        {
            BlockwiseFullyConnected.Eval(context, p, input, filter, bias, output, data.Blockwise);
            return TfLiteStatus.Ok;
        }
        if (data.Int8ToFloat)
        {
            if (data.Unpacked != null) filter = UnpackedFilter(filter, data);
            EvalInt8ToFloat(p, input, filter, bias, output);
            return TfLiteStatus.Ok;
        }
        if (data.Shuffled)
        {
            var workspace = GetOutput(context, node, 1);
            EnsureMsg(workspace.Type == TfLiteType.UInt8, "Unexpected data type");
            ShuffledFullyConnected.Eval(context, input, filter, bias, output, workspace, data.OutputMultiplier, data.OutputShift,
                data.ActMin, data.ActMax);
            return TfLiteStatus.Ok;
        }
        if (data.Sparse != null)
        {
            SparseFullyConnected.Eval(context, p, input, filter, bias, output, data.Sparse);
            return TfLiteStatus.Ok;
        }
        if (data.Op4Bit != null)
        {
            FullyConnected4Bit.Eval(context, p, input, filter, bias, output, data.Op4Bit);
            return TfLiteStatus.Ok;
        }
        if (data.Unpacked != null) filter = UnpackedFilter(filter, data);
        if (filter.Dims[1] == 0)
        {
            // Upstream: output is filled with the bias (or zeros).
            var o = output.AsSpan<float>();
            int units = filter.Dims[0];
            for (int i = 0; i < o.Length; i++) o[i] = bias != null ? ((float*)bias.Data)[i % units] : 0f;
            return TfLiteStatus.Ok;
        }
        if (data.Qd8 != null)
        {
            FullyConnectedQd8.Eval(context, p, input, bias, output, data.Qd8, node);
            return TfLiteStatus.Ok;
        }
        if (data.Hybrid != null && filter.Type != TfLiteType.Float32 && input.Type == TfLiteType.Float32)
        {
            HybridFullyConnected.Eval(context, p, input, filter, bias, output, data.Hybrid);
            return TfLiteStatus.Ok;
        }
        if (data.Int16)
        {
            Int16Kernels.FullyConnected(input, filter, bias, output, data.Int16Acc32, data.ActMin, data.ActMax);
            return TfLiteStatus.Ok;
        }
        if (input.Type != TfLiteType.Float32)
        {
            QuantFullyConnected.Eval(context, input, filter, bias, output, data.Quant!);
            return TfLiteStatus.Ok;
        }
        int k = filter.Dims[1];
        int n = filter.Dims[0];
        int m = (int)(input.NumElements / k);
        float min, max;
        if (!data.XnnFloat) CalculateActivationRange(p.Activation, out min, out max);
        else XnnActivationRange(node, p.Activation, out min, out max);
        if (!data.XnnFloat)
        {
            // optimized_ops::FullyConnected: cpu_backend_gemm, which x86 builds run on Eigen, then BiasAndClamp (or the
            // clamp alone).
            float* o = (float*)output.Data;
            float* bp = bias != null ? (float*)bias.Data : null;
            EigenGemm.Run((float*)filter.Data, (float*)input.Data, o, n, k, m, data.EigenScratch, IsConstantTensor(filter), context.CpuBackendContext,
                bp, min, max);
            long total = (long)m * n;
            if (bp == null)
            {
                for (long i = 0; i < total; i++) o[i] = MathF.Max(MathF.Min(o[i], max), min);
            }
            return TfLiteStatus.Ok;
        }
        if (!data.PackedIsConstant)
        {
            // Runtime weights run XNNPACK's dynamic FULLY_CONNECTED, which packs them on every run, except the outputs
            // of a DEQUANTIZE / DENSIFY of constants, which the delegate unpacks once and packs as static weights.
            if (!filter.QuasiStatic || !data.QuasiPacked || data.PackedSource != (nint)filter.Data)
            {
                data.Packed.PackRowMajorNK((float*)filter.Data, n, k, k, XnnGemmKind.FullyConnected);
                data.QuasiPacked = filter.QuasiStatic;
                data.PackedSource = (nint)filter.Data;
            }
        }
        // Port note: outside exact mode the FMA chains start at the bias like XNNPACK's f32 GEMM (upstream's default CPU
        // path); exact mode adds the bias after the chain like the builtin kernels.
        Gemm.Run(m, n, k, (float*)input.Data, k, data.Packed, (float*)output.Data, n,
            bias != null ? (float*)bias.Data : null, min, max, context.CpuBackendContext,
            biasFirst: true);
        return TfLiteStatus.Ok;
    }

    /// <summary>
    /// Whether the XNNPACK delegate takes a float FULLY_CONNECTED (VisitFullyConnectedNode): a runtime float filter or
    /// bias only with <see cref="XnnPackFlags.DynamicFullyConnected"/> (which upstream's default flags lack), unless it is
    /// quasi-static (the output of a DEQUANTIZE / DENSIFY of a constant). Nodes it leaves run the builtin kernel, as
    /// upstream's do.
    /// </summary>
    internal static bool XnnTakesFloat(TfLiteTensor filter, TfLiteTensor? bias, XnnPackFlags flags)
    {
        if ((flags & XnnPackFlags.DynamicFullyConnected) != 0) return true;
        static bool Static(TfLiteTensor t) => IsConstantTensor(t) || t.QuasiStatic;
        return Static(filter) && (bias == null || Static(bias));
    }
}

/// <summary>
/// Port of reference_ops::ShuffledFullyConnected / optimized_ops::ShuffledFullyConnected (non-NEON worker):
/// uint8 input, uint8 weights pre-shuffled in 4x16 blocks with their sign bit flipped, int16 output.
/// Only 1 or 4 batches are supported (as upstream). Rows are split across threads like the optimized kernel.
/// </summary>
internal static unsafe class ShuffledFullyConnected
{
    public static void Eval(TfLiteContext c, TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias, TfLiteTensor output,
        TfLiteTensor workspace, int multiplier, int shift, int actMin, int actMax)
    {
        int outputDepth = output.Dims[^1];
        int batches = (int)(output.NumElements / Math.Max(1, outputDepth));
        EnsureEq(filter.Dims[^2], outputDepth);
        int accumDepth = filter.Dims[^1];
        EnsureMsg(accumDepth % 16 == 0 && outputDepth % 4 == 0, "Shuffled FULLY_CONNECTED needs depths that are multiples of 16 and 4.");
        // Port note: upstream DCHECKs (and otherwise skips the op) for batch counts other than 1 and 4.
        EnsureMsg(batches is 1 or 4, "Shuffled FULLY_CONNECTED supports 1 or 4 batches only.");
        Ensure(workspace.Bytes >= (long)batches * accumDepth);
        byte* src = input.Data, ws = workspace.Data;
        if (batches == 1)
            for (int i = 0; i < accumDepth; i++) ws[i] = (byte)(src[i] ^ 0x80);
        else
        {
            byte* w = ws;
            for (int cc = 0; cc < accumDepth; cc += 16)
                for (int b = 0; b < 4; b++)
                    for (int j = 0; j < 16; j++) *w++ = (byte)(src[b * accumDepth + cc + j] ^ 0x80);
        }
        var t = new Task
        {
            Input = (sbyte*)ws, Weights = (sbyte*)filter.Data, Bias = bias != null ? (int*)bias.Data : null,
            Output = (short*)output.Data, Batches = batches, OutputDepth = outputDepth, AccumDepth = accumDepth,
            Multiplier = multiplier, Shift = shift, ActMin = actMin, ActMax = actMax,
        };
        int blocks = outputDepth / 4;
        int threads = Math.Max(1, Math.Min(c.CpuBackendContext.EffectiveNumThreads, (int)Math.Min(blocks,
            (long)blocks * 4 * accumDepth * batches / 65536 + 1)));
        c.CpuBackendContext.ExecuteRanges(threads, blocks, ref t);
    }

    private struct Task : IRangeTask
    {
        public sbyte* Input, Weights;
        public int* Bias;
        public short* Output;
        public int Batches, OutputDepth, AccumDepth, Multiplier, Shift, ActMin, ActMax;

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveOptimization)]
        public readonly void Run(long start, long end)
        {
            int* acc = stackalloc int[16];
            for (long blk = start; blk < end; blk++)
            {
                int c0 = (int)blk * 4;
                sbyte* w = Weights + (long)c0 * AccumDepth;
                sbyte* x = Input;
                for (int i = 0; i < 16; i++) acc[i] = 0;
                for (int d = 0; d < AccumDepth; d += 16)
                {
                    for (int i = 0; i < 4; i++)
                        for (int b = 0; b < Batches; b++)
                        {
                            int s = 0;
                            sbyte* xb = x + 16 * b;
                            sbyte* wi = w + 16 * i;
                            for (int j = 0; j < 16; j++) s += wi[j] * xb[j];
                            acc[i * 4 + b] += s;
                        }
                    w += 64;
                    x += 16 * Batches;
                }
                for (int i = 0; i < 4; i++)
                    for (int b = 0; b < Batches; b++)
                    {
                        int a = acc[i * 4 + b] + (Bias != null ? Bias[c0 + i] : 0);
                        a = QuantizationUtil.MultiplyByQuantizedMultiplier(a, Multiplier, Shift);
                        a = Math.Min(Math.Max(a, ActMin), ActMax);
                        Output[b * OutputDepth + c0 + i] = (short)a;
                    }
            }
        }
    }
}
