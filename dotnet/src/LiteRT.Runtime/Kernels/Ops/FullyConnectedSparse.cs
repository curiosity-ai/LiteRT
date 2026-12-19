// Port of the sparse-weight paths of tflite/kernels/fully_connected.cc (SupportedSparsityFormat,
// VerifySparsity, CreateLedgerTensor / PopulateLedgerData, EvalSparseHybridImpl, the sparse branches of
// EvalFloat / EvalQuantized) and of the kernels they call:
// tflite/kernels/internal/optimized/sparse_ops/fully_connected.h (FullyConnectedSparseWeight,
// FullyConnectedSparseWeight1x4, FullyConnectedSparseWeight1x16) and
// tflite/kernels/internal/reference/portable_tensor_utils.cc
// (PortableSparseMatrixBatchVectorMultiplyAccumulate{,1x4,1x16}). On x86 upstream runs the portable
// versions of all of these (NEON_OR_PORTABLE; the SSE hybrid version computes the same integers), so the
// scalar loops below keep their accumulation order and are bit-exact with upstream.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using LiteRT.Runtime.Kernels.Internal;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal static unsafe class SparseFullyConnected
{
    private const int kDimMetadataSizeRandomSparse = 2;
    private const int kDimMetadataSizeBlockSparse = 3;

    internal sealed class Data : IDisposable
    {
        public bool Hybrid, Int8;
        // int8: per-channel multipliers (null for per-tensor, like the empty upstream vectors).
        public int[]? PerChannelMultiplier, PerChannelShift;
        public int OutputMultiplier, OutputShift, ActMin, ActMax;
        // hybrid
        public byte[] Ledger = [];
        public bool LedgerInitialized;
        public int[] RowSums = [];
        public bool ComputeRowSums;
        public float[]? PerChannelScale;
        public byte* Quantized; // BatchQuantizeFloats output stored as q + 128
        public long QuantizedCapacity;
        public float[] ScalingFactors = [];
        public int[] InputOffsets = [];

        public void Dispose()
        {
            if (Quantized != null) NativeMemory.AlignedFree(Quantized);
            Quantized = null;
            QuantizedCapacity = 0;
        }
    }

    /// <summary>fully_connected.cc SupportedSparsityFormat.</summary>
    public static bool SupportedSparsityFormat(TfLiteSparsity s)
    {
        var dm = s.DimMetadata;
        if (dm.Length < kDimMetadataSizeRandomSparse || dm.Length != s.TraversalOrder.Length) return false;
        if (dm[0].Sparse || !dm[1].Sparse) return false;
        int[] segments = dm[1].ArraySegments, indices = dm[1].ArrayIndices;
        if (segments.Length < 1) return false;
        if (segments.Length - 1 != dm[0].DenseSize || segments[0] != 0 || segments[^1] != indices.Length) return false;
        for (int i = 0; i + 1 < segments.Length; i++)
            if (segments[i] > segments[i + 1]) return false;
        return true;
    }

    /// <summary>fully_connected.cc VerifySparsity.</summary>
    public static bool VerifySparsity(int[] weightsShape, int[] inputShape, int[] outputShape, TfLiteSparsity? s)
    {
        if (s == null || !SupportedSparsityFormat(s)) return false;
        int w0Size = s.DimMetadata[0].DenseSize;
        int accumDepth = weightsShape[^1];
        long outputElements = FlatSize(outputShape);
        long inputElements = FlatSize(inputShape);
        long batches = FlatSizeSkipLast(outputShape);
        int outputDepth = outputShape[^1];
        EnsureEq(weightsShape[^2], outputDepth);
        long maxBatchIndex = batches - 1;
        long maxOutput = maxBatchIndex * outputDepth + w0Size;
        long maxBatchDepth = accumDepth * maxBatchIndex;
        if (outputElements < maxOutput) return false;
        int blockSize = s.DimMetadata.Length == kDimMetadataSizeBlockSparse ? s.DimMetadata[2].DenseSize : 1;
        if (blockSize < 1) return false;
        foreach (int index in s.DimMetadata[1].ArrayIndices)
            if (index < 0 || inputElements < maxBatchDepth + ((long)index + 1) * blockSize) return false;
        return true;
    }

    private static long FlatSize(int[] shape)
    {
        long n = 1;
        foreach (int d in shape) n *= d;
        return n;
    }

    private static long FlatSizeSkipLast(int[] shape)
    {
        long n = 1;
        for (int i = 0; i < shape.Length - 1; i++) n *= shape[i];
        return n;
    }

    /// <summary>Prepare-time work of the sparse paths (the parts of Prepare that differ from dense filters).</summary>
    public static void Prepare(TfLiteContext c, TfLiteFullyConnectedParams p, TfLiteTensor input, TfLiteTensor filter,
        TfLiteTensor? bias, TfLiteTensor output, int numUnits, Data d)
    {
        var s = filter.Sparsity!;
        d.Hybrid = input.Type == TfLiteType.Float32 && filter.Type is TfLiteType.Int8 or TfLiteType.UInt8 or TfLiteType.Int4 or TfLiteType.Int2;
        d.Int8 = input.Type is TfLiteType.Int8 or TfLiteType.UInt8 or TfLiteType.Int16;
        if (d.Hybrid)
        {
            // Port note: upstream reads every sparse hybrid filter as int8 with 16-wide blocks. The port
            // only accepts the filters that matches (others would be read out of bounds upstream).
            EnsureMsg(filter.Type == TfLiteType.Int8, "Sparse hybrid FULLY_CONNECTED supports int8 filters only.");
            if (bias != null) EnsureTypesEq(bias.Type, TfLiteType.Float32);
            output.Type = TfLiteType.Float32;
            // CreateLedgerTensor
            Ensure(SupportedSparsityFormat(s));
            var dm1 = s.DimMetadata[1];
            int ledgerSize = dm1.ArrayIndices.Length + dm1.ArraySegments.Length - 1;
            if (d.Ledger.Length != ledgerSize) d.Ledger = new byte[ledgerSize];
            d.LedgerInitialized = false;
            EnsureEq(s.DimMetadata[0].DenseSize, numUnits);
            EnsureMsg(s.DimMetadata.Length == kDimMetadataSizeBlockSparse && s.DimMetadata[2].DenseSize == 16 && filter.Dims[1] % 16 == 0,
                "Sparse hybrid FULLY_CONNECTED needs 1x16 blocks.");
            if (d.RowSums.Length != numUnits) d.RowSums = new int[numUnits];
            d.ComputeRowSums = true;
            d.PerChannelScale = filter.Quantization.Affine is { Scale.Length: > 1 } ? HybridUtil.PerChannelScales(filter) : null;
            return;
        }
        if (d.Int8)
        {
            EnsureMsg(input.Type == TfLiteType.Int8 && filter.Type == TfLiteType.Int8 && output.Type == TfLiteType.Int8,
                "Unsupported sparse fully-connected weight format.");
            EnsureEq((int)input.Quantization.Type, (int)TfLiteQuantizationType.AffineQuantization);
            EnsureEq((int)filter.Quantization.Type, (int)TfLiteQuantizationType.AffineQuantization);
            if (bias != null) EnsureTypesEq(bias.Type, TfLiteType.Int32);
            var affine = filter.Quantization.Affine!;
            if (affine.Scale.Length > 1)
            {
                EnsureEq(affine.QuantizedDimension, 0);
                EnsureEq(affine.Scale.Length, filter.Dims[0]);
                d.PerChannelMultiplier = new int[affine.Scale.Length];
                d.PerChannelShift = new int[affine.Scale.Length];
                for (int i = 0; i < affine.Scale.Length; i++)
                    QuantizationUtil.QuantizeMultiplier((double)input.Params.Scale * (double)affine.Scale[i] / (double)output.Params.Scale,
                        out d.PerChannelMultiplier[i], out d.PerChannelShift[i]);
            }
            else
            {
                d.PerChannelMultiplier = d.PerChannelShift = null;
                QuantizationUtil.QuantizeMultiplier(GetQuantizedConvolutionMultiplier(input, filter, bias, output),
                    out d.OutputMultiplier, out d.OutputShift);
            }
            CalculateActivationRangeQuantized(p.Activation, output, out d.ActMin, out d.ActMax);
            return;
        }
        EnsureTypesEq(filter.Type, TfLiteType.Float32);
        if (bias != null) EnsureTypesEq(bias.Type, TfLiteType.Float32);
        output.Type = TfLiteType.Float32;
    }

    public static void Eval(TfLiteContext c, TfLiteFullyConnectedParams p, TfLiteTensor input, TfLiteTensor filter,
        TfLiteTensor? bias, TfLiteTensor output, Data d)
    {
        var s = filter.Sparsity!;
        if (d.Hybrid)
        {
            EvalHybrid(c, p, input, filter, bias, output, d);
            return;
        }
        if (d.Int8)
        {
            EnsureMsg(filter.Params.ZeroPoint == 0,
                "Quantized and sparse fully-connected format supports symmetric weight quantization only.");
            EnsureMsg(SupportedSparsityFormat(s) && VerifySparsity(filter.Dims, input.Dims, output.Dims, s),
                "Invalid quantized and sparse fully-connected format.");
            EnsureMsg(s.DimMetadata.Length == kDimMetadataSizeBlockSparse && s.DimMetadata[2].DenseSize == 16,
                "Unsupported sparse fully-connected weight format.");
            FullyConnectedSparseWeight1x16(s, input, filter, bias, output, d);
            return;
        }
        EnsureMsg(SupportedSparsityFormat(s), "Unsupported sparse fully-connected weight format.");
        EnsureMsg(VerifySparsity(filter.Dims, input.Dims, output.Dims, s), "Invalid sparse fully-connected format.");
        CalculateActivationRange(p.Activation, out float min, out float max);
        if (s.DimMetadata.Length == kDimMetadataSizeRandomSparse)
            FullyConnectedSparseWeight(s, (float*)input.Data, filter.Dims, (float*)filter.Data,
                bias != null ? (float*)bias.Data : null, output.Dims, (float*)output.Data, min, max);
        else if (s.DimMetadata.Length == kDimMetadataSizeBlockSparse && s.DimMetadata[2].DenseSize == 4)
            FullyConnectedSparseWeight1x4(c, s, (float*)input.Data, filter.Dims, (float*)filter.Data,
                bias != null ? (float*)bias.Data : null, output.Dims, (float*)output.Data, min, max);
        else
            throw new TfLiteException("Unsupported sparse fully-connected weight format.");
    }

    // ---- float ----

    /// <summary>optimized_ops::FullyConnectedSparseWeight (random sparse, single-threaded upstream).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void FullyConnectedSparseWeight(TfLiteSparsity s, float* input, int[] weightsShape, float* weights,
        float* bias, int[] outputShape, float* output, float min, float max)
    {
        long outputElements = FlatSize(outputShape);
        int outputDepth = outputShape[^1];
        long batches = FlatSizeSkipLast(outputShape);
        int accumDepth = weightsShape[^1];
        int w0Size = s.DimMetadata[0].DenseSize;
        fixed (int* seg = s.DimMetadata[1].ArraySegments)
        fixed (int* ind = s.DimMetadata[1].ArrayIndices)
        {
            new Span<float>(output, (int)outputElements).Clear();
            for (long b = 0; b < batches; b++)
                for (int i0 = 0; i0 < w0Size; i0++)
                    for (int pw1 = seg[i0]; pw1 < seg[i0 + 1]; pw1++)
                        output[b * outputDepth + i0] += weights[pw1] * input[b * accumDepth + ind[pw1]];
        }
        for (long b = 0; b < batches; b++)
            for (int i = 0; i < outputDepth; i++)
            {
                float total = output[b * outputDepth + i];
                float bv = bias != null ? bias[i] : 0;
                output[b * outputDepth + i] = ActivationFunctionWithMinMax(total + bv, min, max);
            }
    }

    private struct Sparse1x4Task : IRangeTask
    {
        public float* Matrix, Input, Bias, Output;
        public int* Segments, Indices;
        public int Rows, Cols;
        public float Min, Max;
        public void Run(long start, long end)
        {
            int b0 = (int)start, nb = (int)(end - start);
            SparseMatrixBatchVectorMultiplyAccumulate1x4(Matrix, Segments, Indices, Rows, Cols,
                Input + (long)b0 * Cols, nb, Output + (long)b0 * Rows);
            for (long b = start; b < end; b++)
                for (int i = 0; i < Rows; i++)
                {
                    float total = Output[b * Rows + i];
                    float bv = Bias != null ? Bias[i] : 0;
                    Output[b * Rows + i] = ActivationFunctionWithMinMax(total + bv, Min, Max);
                }
        }
    }

    /// <summary>optimized_ops::FullyConnectedSparseWeight1x4 (threaded over batches).</summary>
    public static void FullyConnectedSparseWeight1x4(TfLiteContext c, TfLiteSparsity s, float* input, int[] weightsShape,
        float* weights, float* bias, int[] outputShape, float* output, float min, float max)
    {
        long outputElements = FlatSize(outputShape);
        new Span<float>(output, (int)outputElements).Clear();
        int batches = (int)FlatSizeSkipLast(outputShape);
        int threads = Math.Max(1, Math.Min(batches, c.CpuBackendContext.EffectiveNumThreads));
        fixed (int* seg = s.DimMetadata[1].ArraySegments)
        fixed (int* ind = s.DimMetadata[1].ArrayIndices)
        {
            var t = new Sparse1x4Task
            {
                Matrix = weights, Input = input, Bias = bias, Output = output, Segments = seg, Indices = ind,
                Rows = weightsShape[0], Cols = weightsShape[1], Min = min, Max = max,
            };
            c.CpuBackendContext.ExecuteRanges(threads, batches, ref t);
        }
    }

    /// <summary>PortableSparseMatrixBatchVectorMultiplyAccumulate1x4.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SparseMatrixBatchVectorMultiplyAccumulate1x4(float* matrix, int* segments, int* indices, int mRows,
        int mCols, float* vector, int nBatch, float* result)
    {
        const int kBlockSize = 4;
        for (int batch = 0; batch < nBatch; batch++)
        {
            float* m = matrix;
            float* v = vector + (long)batch * mCols;
            for (int row = 0; row < mRows; row++)
            {
                float dot = 0f;
                for (int i = segments[row]; i < segments[row + 1]; i++)
                {
                    float* vb = v + indices[i] * kBlockSize;
                    dot += m[0] * vb[0];
                    dot += m[1] * vb[1];
                    dot += m[2] * vb[2];
                    dot += m[3] * vb[3];
                    m += kBlockSize;
                }
                result[(long)batch * mRows + row] += dot;
            }
        }
    }

    // ---- int8 ----

    /// <summary>optimized_ops::FullyConnectedSparseWeight1x16 (single-threaded upstream).</summary>
    private static void FullyConnectedSparseWeight1x16(TfLiteSparsity s, TfLiteTensor input, TfLiteTensor filter,
        TfLiteTensor? bias, TfLiteTensor output, Data d)
    {
        long outputElements = output.NumElements;
        new Span<sbyte>(output.Data, (int)outputElements).Clear();
        int batches = (int)FlatSizeSkipLast(output.Dims);
        EnsureEq(filter.Dims[1], input.Dims[^1]);
        fixed (int* seg = s.DimMetadata[1].ArraySegments)
        fixed (int* ind = s.DimMetadata[1].ArrayIndices)
        fixed (int* pcm = d.PerChannelMultiplier)
        fixed (int* pcs = d.PerChannelShift)
            SparseMatrixBatchVectorMultiplyAccumulate1x16((sbyte*)filter.Data, seg, ind, filter.Dims[0], filter.Dims[1],
                (sbyte*)input.Data, bias != null ? (int*)bias.Data : null, batches, -input.Params.ZeroPoint,
                d.OutputMultiplier, d.OutputShift, d.PerChannelMultiplier != null ? pcm : null,
                d.PerChannelShift != null ? pcs : null, output.Params.ZeroPoint, d.ActMin, d.ActMax, (sbyte*)output.Data);
    }

    /// <summary>PortableSparseMatrixBatchVectorMultiplyAccumulate1x16.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SparseMatrixBatchVectorMultiplyAccumulate1x16(sbyte* matrix, int* segments, int* indices, int mRows,
        int mCols, sbyte* vector, int* biasVector, int nBatch, int inputOffset, int outputMultiplier, int outputShift,
        int* perChannelScale, int* perChannelShift, int outputOffset, int actMin, int actMax, sbyte* result)
    {
        const int kBlockSize = 16;
        for (int batch = 0; batch < nBatch; batch++)
        {
            sbyte* m = matrix;
            sbyte* v = vector + (long)batch * mCols;
            for (int row = 0; row < mRows; row++)
            {
                int dot = 0;
                for (int i = segments[row]; i < segments[row + 1]; i++)
                {
                    sbyte* vb = v + indices[i] * kBlockSize;
                    for (int cc = 0; cc < kBlockSize; cc++)
                    {
                        int w = m[cc];
                        dot += w * vb[cc];
                        dot += w * inputOffset;
                    }
                    m += kBlockSize;
                }
                int bv = biasVector != null ? biasVector[row] : 0;
                dot = QuantizationUtil.MultiplyByQuantizedMultiplier(dot + bv,
                    perChannelScale != null ? perChannelScale[row] : outputMultiplier,
                    perChannelShift != null ? perChannelShift[row] : outputShift);
                dot += outputOffset;
                result[(long)batch * mRows + row] = (sbyte)ActivationFunctionWithMinMax(dot, actMin, actMax);
            }
        }
    }

    // ---- hybrid ----

    /// <summary>fully_connected.cc PopulateLedgerData.</summary>
    private static void PopulateLedgerData(TfLiteSparsity s, byte[] ledger)
    {
        int[] segments = s.DimMetadata[1].ArraySegments, indices = s.DimMetadata[1].ArrayIndices;
        int o = 0;
        for (int i = 0; i < segments.Length - 1; i++)
        {
            int start = segments[i], end = segments[i + 1];
            if (end - start > byte.MaxValue) throw new TfLiteException("FULLY_CONNECTED: too many sparse blocks in a row.");
            ledger[o++] = (byte)(end - start);
            for (int j = start; j < end; j++)
            {
                if (indices[j] < 0 || indices[j] > byte.MaxValue) throw new TfLiteException("FULLY_CONNECTED: sparse block index out of range.");
                ledger[o++] = (byte)indices[j];
            }
        }
    }

    private static void EvalHybrid(TfLiteContext c, TfLiteFullyConnectedParams p, TfLiteTensor input, TfLiteTensor filter,
        TfLiteTensor? bias, TfLiteTensor output, Data d)
    {
        if (!d.LedgerInitialized)
        {
            PopulateLedgerData(filter.Sparsity!, d.Ledger);
            d.LedgerInitialized = true;
        }
        int batches = (int)FlatSizeSkipLast(output.Dims);
        int outputDepth = output.Dims[^1];
        int inputDepth = filter.Dims[1];
        EnsureEq(input.Dims[^1], inputDepth);
        EnsureEq(filter.Dims[0], outputDepth);
        if (p.AsymmetricQuantizeInputs && d.ComputeRowSums)
        {
            const int kBlockSize = 16;
            int li = 0;
            sbyte* row = (sbyte*)filter.Data;
            for (int r = 0; r < filter.Dims[0]; r++)
            {
                int sum = 0;
                int blocks = d.Ledger[li++];
                for (int i = 0; i < blocks; i++, li++)
                    for (int cc = 0; cc < kBlockSize; cc++) sum += *row++;
                d.RowSums[r] = sum;
            }
            d.ComputeRowSums = false;
        }
        long need = (long)batches * inputDepth;
        if (need > d.QuantizedCapacity)
        {
            if (d.Quantized != null) NativeMemory.AlignedFree(d.Quantized);
            d.Quantized = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(need, 64), 64);
            d.QuantizedCapacity = need;
        }
        if (d.ScalingFactors.Length < batches)
        {
            d.ScalingFactors = new float[batches];
            d.InputOffsets = new int[batches];
        }
        int threads = Math.Max(1, Math.Min(batches, c.CpuBackendContext.EffectiveNumThreads));
        fixed (byte* ledger = d.Ledger)
        fixed (int* rowSums = d.RowSums)
        fixed (float* pcs = d.PerChannelScale)
        fixed (float* sf = d.ScalingFactors)
        fixed (int* offs = d.InputOffsets)
        {
            var t = new SparseHybridTask
            {
                Input = (float*)input.Data, Filter = (sbyte*)filter.Data, Bias = bias != null ? (float*)bias.Data : null,
                Output = (float*)output.Data, Ledger = ledger, RowSums = rowSums,
                PerChannelScale = d.PerChannelScale != null ? pcs : null, ScalingFactors = sf, InputOffsets = offs,
                Quantized = d.Quantized, InputDepth = inputDepth, OutputDepth = outputDepth, FilterScale = filter.Params.Scale,
                Asymmetric = p.AsymmetricQuantizeInputs, Activation = p.Activation,
            };
            c.CpuBackendContext.ExecuteRanges(threads, batches, ref t);
        }
    }

    /// <summary>EvalSparseHybridImpl for batches [start, end).</summary>
    private struct SparseHybridTask : IRangeTask
    {
        public float* Input, Bias, Output, PerChannelScale, ScalingFactors;
        public sbyte* Filter;
        public byte* Ledger, Quantized;
        public int* RowSums, InputOffsets;
        public int InputDepth, OutputDepth;
        public float FilterScale;
        public bool Asymmetric;
        public TfLiteFusedActivation Activation;

        public void Run(long start, long end)
        {
            int batchSize = (int)(end - start);
            float* input = Input + start * InputDepth;
            float* output = Output + start * OutputDepth;
            if (Bias != null)
                for (int b = 0; b < batchSize; b++)
                    new ReadOnlySpan<float>(Bias, OutputDepth).CopyTo(new Span<float>(output + (long)b * OutputDepth, OutputDepth));
            else new Span<float>(output, batchSize * OutputDepth).Clear();
            if (HybridUtil.IsZeroVector(input, (long)batchSize * InputDepth))
            {
                LstmEvalFloat.ApplyActivationToVector(output, batchSize * OutputDepth, Activation, output);
                return;
            }
            float* sf = ScalingFactors + start;
            int* off = InputOffsets + start;
            byte* q = Quantized + start * InputDepth;
            for (int b = 0; b < batchSize; b++)
            {
                HybridUtil.QuantizeRow(input + (long)b * InputDepth, InputDepth, q + (long)b * InputDepth, InputDepth, Asymmetric,
                    out sf[b], out int o);
                off[b] = Asymmetric ? o : 0;
            }
            if (PerChannelScale == null)
                for (int b = 0; b < batchSize; b++) sf[b] *= FilterScale;
            if (Asymmetric)
            {
                float* op = output;
                for (int b = 0; b < batchSize; b++)
                {
                    float scaledZp = sf[b] * off[b];
                    for (int row = 0; row < OutputDepth; row++)
                    {
                        float scale = scaledZp;
                        if (PerChannelScale != null) scale *= PerChannelScale[row];
                        *op++ -= scale * RowSums[row];
                    }
                }
            }
            SparseMatrixBatchVectorMultiplyAccumulate(Filter, Ledger, OutputDepth, InputDepth, q, sf, batchSize, output,
                PerChannelScale);
            LstmEvalFloat.ApplyActivationToVector(output, batchSize * OutputDepth, Activation, output);
        }
    }

    /// <summary>
    /// PortableSparseMatrixBatchVectorMultiplyAccumulate (int8 × int8 with a ledger). The vectors hold the
    /// quantized values as q + 128 (see <see cref="HybridUtil.QuantizeRow"/>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SparseMatrixBatchVectorMultiplyAccumulate(sbyte* matrix, byte* ledger, int mRows, int mCols,
        byte* vectors, float* scalingFactors, int nBatch, float* result, float* perChannelScale)
    {
        const int kBlockSize = 16;
        for (int batch = 0; batch < nBatch; batch++, vectors += mCols)
        {
            float batchScale = scalingFactors[batch];
            byte* lp = ledger;
            sbyte* rowPtr = matrix;
            for (int row = 0; row < mRows; row++)
            {
                int dot = 0;
                int blocks = *lp++;
                for (int i = 0; i < blocks; i++)
                {
                    byte* vb = vectors + *lp++ * kBlockSize;
                    for (int cc = 0; cc < kBlockSize; cc++) dot += rowPtr[cc] * (vb[cc] - 128);
                    rowPtr += kBlockSize;
                }
                float scale = batchScale;
                if (perChannelScale != null) scale *= perChannelScale[row];
                result[(long)batch * mRows + row] += dot * scale;
            }
        }
    }
}
