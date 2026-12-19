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
        public bool PackedIsConstant;
        public nint PackedSource;
        public QuantGemmData? Quant;
        public HybridGemmData? Hybrid;
        public bool Int16, Int16Acc32;
        public int ActMin, ActMax;
        public FullyConnected4Bit.Data? Op4Bit;
        public BlockwiseFullyConnected.Data? Blockwise;
        // int2 / int4 filters outside the 4-bit kernels are unpacked to int8 (upstream unpacks per Eval).
        public TfLiteTensor? Unpacked;
        public sbyte* UnpackedData;
        public long UnpackedCapacity;
        public nint UnpackedSource;
        public void Dispose()
        {
            Packed.Dispose();
            Quant?.Dispose();
            Hybrid?.Dispose();
            Op4Bit?.Dispose();
            Blockwise?.Dispose();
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
        EnsureEq(node.Outputs.Length, 1);
        var input = GetInput(context, node, 0);
        var filter = GetInput(context, node, 1);
        var bias = node.Inputs.Length == 3 ? GetOptionalInputTensor(context, node, 2) : null;
        var output = GetOutput(context, node, 0);

        long inputSize = input.NumElements;
        data.Op4Bit = null;
        data.Blockwise = null;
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

        // Pack constant weights once (port of the ruy prepacked-weights cache).
        if (input.Type != TfLiteType.Float32 || hybrid) { }
        else if (IsConstantTensor(filter))
        {
            if (!data.PackedIsConstant || data.PackedSource != (nint)filter.Data)
            {
                data.Packed.PackRowMajorNK((float*)filter.Data, numUnits, filter.Dims[1], filter.Dims[1]);
                data.PackedIsConstant = true;
                data.PackedSource = (nint)filter.Data;
            }
        }
        else
        {
            data.PackedIsConstant = false;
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
        if (data.Blockwise != null)
        {
            BlockwiseFullyConnected.Eval(context, p, input, filter, bias, output, data.Blockwise);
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
            QuantFullyConnected.Eval(context, input, filter, output, data.Quant!);
            return TfLiteStatus.Ok;
        }
        int k = filter.Dims[1];
        int n = filter.Dims[0];
        int m = (int)(input.NumElements / k);
        if (!data.PackedIsConstant)
            data.Packed.PackRowMajorNK((float*)filter.Data, n, k, k);
        CalculateActivationRange(p.Activation, out float min, out float max);
        Gemm.Run(m, n, k, (float*)input.Data, k, data.Packed, (float*)output.Data, n,
            bias != null ? (float*)bias.Data : null, min, max, context.CpuBackendContext);
        return TfLiteStatus.Ok;
    }
}
