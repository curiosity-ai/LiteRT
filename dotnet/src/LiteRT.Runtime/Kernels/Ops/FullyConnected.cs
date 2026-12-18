// Port of tflite/kernels/fully_connected.cc (float32 path; int8 in QuantizedOps.cs, hybrid in HybridOps.cs).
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
        public void Dispose()
        {
            Packed.Dispose();
            Quant?.Dispose();
            Hybrid?.Dispose();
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
        EnsureEq(NumDimensions(filter), 2);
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

        bool hybrid = input.Type == TfLiteType.Float32 && filter.Type is TfLiteType.Int8 or TfLiteType.UInt8 or TfLiteType.Int4;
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

        int[] outSize;
        if (p.KeepNumDims)
        {
            EnsureEq(input.Dims[^1], filter.Dims[1]);
            outSize = CopyDims(input);
            outSize[^1] = numUnits;
        }
        else
        {
            outSize = [batchSize, numUnits];
        }
        return context.ResizeTensor(output, outSize);
    }

    private static TfLiteStatus Eval(TfLiteContext context, TfLiteNode node)
    {
        var p = (TfLiteFullyConnectedParams)node.BuiltinData!;
        var data = (OpData)node.UserData!;
        var input = GetInput(context, node, 0);
        var filter = GetInput(context, node, 1);
        var bias = node.Inputs.Length == 3 ? GetOptionalInputTensor(context, node, 2) : null;
        var output = GetOutput(context, node, 0);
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
