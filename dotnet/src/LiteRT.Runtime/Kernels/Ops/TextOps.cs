// Ports of the legacy text / lookup kernels:
//   tflite/kernels/hashtable_lookup.cc        HASHTABLE_LOOKUP
//   tflite/kernels/skip_gram.cc               SKIP_GRAM
//   tflite/kernels/lsh_projection.cc          LSH_PROJECTION
//   tflite/kernels/embedding_lookup_sparse.cc EMBEDDING_LOOKUP_SPARSE
using LiteRT.Runtime.Kernels.Internal;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe class TextKernels
{
    // ---------------------------------------------------------------- HASHTABLE_LOOKUP
    public static TfLiteRegistration RegisterHashtableLookup() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 3);
            EnsureEq(NumOutputs(n), 2);
            var lookup = GetInput(c, n, 0);
            EnsureEq(NumDimensions(lookup), 1);
            EnsureTypesEq(lookup.Type, TfLiteType.Int32);
            var key = GetInput(c, n, 1);
            EnsureEq(NumDimensions(key), 1);
            EnsureTypesEq(key.Type, TfLiteType.Int32);
            var value = GetInput(c, n, 2);
            Ensure(NumDimensions(value) >= 1);
            EnsureEq(key.Dims[0], value.Dims[0]);
            if (value.Type == TfLiteType.String) EnsureEq(NumDimensions(value), 1);
            var output = GetOutput(c, n, 0);
            EnsureTypesEq(value.Type, output.Type);
            var hits = GetOutput(c, n, 1);
            EnsureTypesEq(hits.Type, TfLiteType.UInt8);
            if (output.Type != TfLiteType.String)
            {
                // kernel_utils::ResizeLookupOutputTensor
                var shape = CopyDims(value);
                shape[0] = lookup.Dims[0];
                var s = c.ResizeTensor(output, shape);
                if (s != TfLiteStatus.Ok) return s;
            }
            return c.ResizeTensor(hits, [lookup.Dims[0]]);
        },
        Invoke = (c, n) =>
        {
            var output = GetOutput(c, n, 0);
            var hits = GetOutput(c, n, 1);
            var lookup = GetInput(c, n, 0);
            var key = GetInput(c, n, 1);
            var value = GetInput(c, n, 2);
            int numRows = value.Dims[0];
            int lookupSize = lookup.Dims[0];
            bool str = output.Type == TfLiteType.String;
            var buf = str ? new DynamicBuffer() : null;
            if (lookupSize == 0)
            {
                buf?.WriteToTensorAsVector(output);
                return TfLiteStatus.Ok;
            }
            Ensure(numRows > 0);
            long rowBytes = value.Bytes / numRows;
            var keys = new ReadOnlySpan<int>(key.Data, numRows);
            for (int i = 0; i < lookupSize; i++)
            {
                int target = ((int*)lookup.Data)[i];
                // std::lower_bound over the sorted keys.
                int lo = 0, hi = numRows;
                while (lo < hi)
                {
                    int mid = (lo + hi) >>> 1;
                    if (keys[mid] < target) lo = mid + 1; else hi = mid;
                }
                int idx = lo != numRows && keys[lo] == target ? lo : -1;
                if (idx < 0)
                {
                    if (str) buf!.AddString([]);
                    else if (rowBytes > 0) new Span<byte>(output.Data + i * rowBytes, (int)rowBytes).Clear();
                    hits.Data[i] = 0;
                }
                else
                {
                    if (str)
                    {
                        Ensure(value.Bytes >= sizeof(int) && StringUtil.GetStringCount(value) >= numRows);
                        buf!.AddString(StringUtil.GetString(value, idx));
                    }
                    else if (rowBytes > 0) Buffer.MemoryCopy(value.Data + idx * rowBytes, output.Data + i * rowBytes, rowBytes, rowBytes);
                    hits.Data[i] = 1;
                }
            }
            buf?.WriteToTensorAsVector(output);
            return TfLiteStatus.Ok;
        },
    };

    // ---------------------------------------------------------------- SKIP_GRAM
    public static TfLiteRegistration RegisterSkipGram() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 1);
            EnsureTypesEq(GetInput(c, n, 0).Type, TfLiteType.String);
            EnsureTypesEq(GetOutput(c, n, 0).Type, TfLiteType.String);
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteSkipGramParams)n.BuiltinData!;
            var input = GetInput(c, n, 0);
            var str = StringUtil.GetString(input, 0);
            // C isspace in the "C" locale.
            static bool IsSpace(byte b) => b is (byte)' ' or (byte)'\t' or (byte)'\n' or (byte)'\v' or (byte)'\f' or (byte)'\r';
            var words = new List<(int Start, int Len)>();
            int prev = 0;
            // Port note: like upstream, the scan starts at index 1.
            for (int i = 1; i < str.Length; i++)
            {
                if (IsSpace(str[i]))
                {
                    if (i > prev && !IsSpace(str[prev])) words.Add((prev, i - prev));
                    prev = i + 1;
                }
            }
            if (str.Length > prev) words.Add((prev, str.Length - prev));
            var buf = new DynamicBuffer();
            var output = GetOutput(c, n, 0);
            if (words.Count < p.NgramSize)
            {
                buf.WriteToTensorAsVector(output);
                return TfLiteStatus.Ok;
            }
            var stack = new int[p.NgramSize];
            int stackIdx = 1;
            int numWords = words.Count;
            var gram = new List<byte[]>();
            while (stackIdx >= 0)
            {
                bool step = stackIdx < p.NgramSize && stack[stackIdx] + 1 < numWords &&
                            (stackIdx == 0 || stack[stackIdx] - stack[stackIdx - 1] <= p.MaxSkipSize);
                if (step)
                {
                    stack[stackIdx]++;
                    stackIdx++;
                    if (stackIdx < p.NgramSize) stack[stackIdx] = stack[stackIdx - 1];
                }
                else
                {
                    bool include = stackIdx > 0 && (p.IncludeAllNgrams ? stackIdx <= p.NgramSize : stackIdx == p.NgramSize);
                    if (include)
                    {
                        gram.Clear();
                        for (int i = 0; i < stackIdx; i++) gram.Add(str.Slice(words[stack[i]].Start, words[stack[i]].Len).ToArray());
                        buf.AddJoinedString(gram, " "u8);
                    }
                    stackIdx--;
                }
            }
            buf.WriteToTensorAsVector(output);
            return TfLiteStatus.Ok;
        },
    };

    // ---------------------------------------------------------------- LSH_PROJECTION
    public static TfLiteRegistration RegisterLshProjection() => new()
    {
        Prepare = (c, n) =>
        {
            var p = (TfLiteLSHProjectionParams)n.BuiltinData!;
            Ensure(NumInputs(n) == 2 || NumInputs(n) == 3);
            EnsureEq(NumOutputs(n), 1);
            var hash = GetInput(c, n, 0);
            EnsureEq(NumDimensions(hash), 2);
            Ensure(hash.Dims[1] <= 32);
            var input = GetInput(c, n, 1);
            Ensure(NumDimensions(input) >= 1);
            Ensure(input.Dims[0] >= 1);
            if (NumInputs(n) == 3)
            {
                var weight = GetInput(c, n, 2);
                EnsureEq(NumDimensions(weight), 1);
                EnsureEq(weight.Dims[0], input.Dims[0]);
            }
            var output = GetOutput(c, n, 0);
            return p.Type switch
            {
                TfLiteLshProjectionType.Sparse => c.ResizeTensor(output, [hash.Dims[0]]),
                TfLiteLshProjectionType.Dense => c.ResizeTensor(output, [hash.Dims[0] * hash.Dims[1]]),
                _ => TfLiteStatus.Error,
            };
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteLSHProjectionParams)n.BuiltinData!;
            var output = GetOutput(c, n, 0);
            int* o = (int*)output.Data;
            var hash = GetInput(c, n, 0);
            var input = GetInput(c, n, 1);
            var weight = NumInputs(n) == 2 ? null : GetInput(c, n, 2);
            int numHash = hash.Dims[0], numBits = hash.Dims[1];
            float* seeds = (float*)hash.Data;
            switch (p.Type)
            {
                case TfLiteLshProjectionType.Dense:
                    for (int i = 0; i < numHash; i++)
                        for (int j = 0; j < numBits; j++)
                            *o++ = RunningSignBit(input, weight, seeds[i * numBits + j]);
                    break;
                case TfLiteLshProjectionType.Sparse:
                    for (int i = 0; i < numHash; i++)
                    {
                        int signature = 0;
                        for (int j = 0; j < numBits; j++)
                            signature = (signature << 1) | RunningSignBit(input, weight, seeds[i * numBits + j]);
                        *o++ = signature + i * (1 << numBits);
                    }
                    break;
                default:
                    return TfLiteStatus.Error;
            }
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>lsh_projection.cc RunningSignBit: sign of Σ w_i · Fingerprint64(seed ‖ item_i).</summary>
    private static int RunningSignBit(TfLiteTensor input, TfLiteTensor? weight, float seed)
    {
        double score = 0.0;
        int items = input.Dims[0];
        int itemBytes = (int)(input.Bytes / items);
        Span<byte> key = itemBytes + sizeof(float) <= 256 ? stackalloc byte[itemBytes + sizeof(float)] : new byte[itemBytes + sizeof(float)];
        System.Runtime.InteropServices.MemoryMarshal.Write(key, in seed);
        byte* ip = input.Data;
        float* w = weight != null ? (float*)weight.Data : null;
        for (int i = 0; i < items; i++)
        {
            new ReadOnlySpan<byte>(ip, itemBytes).CopyTo(key[sizeof(float)..]);
            long signature = (long)Farmhash.Fingerprint64(key);
            double running = signature;
            ip += itemBytes;
            if (w == null) score += running;
            else score += w[i] * running;
        }
        return score > 0 ? 1 : 0;
    }

    // ---------------------------------------------------------------- EMBEDDING_LOOKUP_SPARSE
    public static TfLiteRegistration RegisterEmbeddingLookupSparse() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 5);
            EnsureEq(NumOutputs(n), 1);
            var ids = GetInput(c, n, 0);
            EnsureEq(NumDimensions(ids), 1);
            EnsureTypesEq(ids.Type, TfLiteType.Int32);
            var indices = GetInput(c, n, 1);
            EnsureEq(NumDimensions(indices), 2);
            EnsureTypesEq(indices.Type, TfLiteType.Int32);
            var shape = GetInput(c, n, 2);
            EnsureEq(NumDimensions(shape), 1);
            EnsureTypesEq(shape.Type, TfLiteType.Int32);
            var weights = GetInput(c, n, 3);
            EnsureEq(NumDimensions(weights), 1);
            EnsureTypesEq(weights.Type, TfLiteType.Float32);
            EnsureEq(indices.Dims[0], ids.Dims[0]);
            EnsureEq(indices.Dims[0], weights.Dims[0]);
            var value = GetInput(c, n, 4);
            Ensure(NumDimensions(value) >= 2);
            var output = GetOutput(c, n, 0);
            EnsureTypesEq(output.Type, TfLiteType.Float32);
            output.AllocationType = TfLiteAllocationType.Dynamic;
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteEmbeddingLookupSparseParams)n.BuiltinData!;
            var output = GetOutput(c, n, 0);
            var ids = GetInput(c, n, 0);
            var indices = GetInput(c, n, 1);
            var denseShape = GetInput(c, n, 2);
            var weights = GetInput(c, n, 3);
            var value = GetInput(c, n, 4);
            long valuesSize = value.NumElements;
            int lookupRank = indices.Dims[1];
            int embeddingRank = NumDimensions(value);
            int numLookups = ids.Dims[0];
            int numRows = value.Dims[0];
            int outputRank = (lookupRank - 1) + (embeddingRank - 1);
            EnsureEq(denseShape.Dims[0], lookupRank);
            Span<int> outShape = stackalloc int[outputRank];
            int k = 0;
            long embeddingSize = 1, lookupSize = 1;
            int* ds = (int*)denseShape.Data;
            for (int i = 0; i < lookupRank - 1; i++, k++)
            {
                lookupSize = checked(lookupSize * ds[i]);
                outShape[k] = ds[i];
            }
            for (int i = 1; i < embeddingRank; i++, k++)
            {
                embeddingSize = checked(embeddingSize * value.Dims[i]);
                outShape[k] = value.Dims[i];
            }
            var st = c.ResizeTensorLike(output, outShape);
            if (st != TfLiteStatus.Ok) return st;
            long outputSize = checked(lookupSize * embeddingSize);
            output.Realloc(checked(outputSize * sizeof(float)));
            float* o = (float*)output.Data;
            float* w = (float*)weights.Data;
            float* v = (float*)value.Data;
            new Span<float>(o, (int)outputSize).Clear();
            int* idsP = (int*)ids.Data, idxP = (int*)indices.Data;
            long currentOffset = 0;
            float totalWeight = 0, squaresWeight = 0;
            int numElements = 0;
            for (int i = 0; i < numLookups; i++)
            {
                int idx = idsP[i];
                EnsureMsg(idx < numRows && idx >= 0,
                    $"Embedding Lookup Sparse: index out of bounds. Got {idx}, and bounds are [0, {numRows - 1}]");
                int exampleOffset = i * lookupRank;
                int bucket = 0, stride = 1;
                for (int kk = lookupRank - 2; kk >= 0; kk--)
                {
                    bucket += idxP[exampleOffset + kk] * stride;
                    stride *= ds[kk];
                }
                long outputOffset = bucket * embeddingSize;
                if (outputOffset != currentOffset)
                {
                    FinalizeAggregation(p.Combiner, numElements, totalWeight, squaresWeight, embeddingSize, o + currentOffset);
                    numElements = 0;
                    totalWeight = 0;
                    squaresWeight = 0;
                    currentOffset = outputOffset;
                }
                ++numElements;
                long embOffset = idx * embeddingSize;
                float wi = w[i];
                squaresWeight += wi * wi;
                totalWeight += wi;
                for (long kk = 0; kk < embeddingSize; kk++)
                {
                    if (currentOffset + kk < 0 || currentOffset + kk >= outputSize) continue;
                    if (embOffset + kk < 0 || embOffset + kk >= valuesSize) continue;
                    o[currentOffset + kk] += v[embOffset + kk] * wi;
                }
            }
            FinalizeAggregation(p.Combiner, numElements, totalWeight, squaresWeight, embeddingSize, o + currentOffset);
            return TfLiteStatus.Ok;
        },
    };

    private static void FinalizeAggregation(TfLiteCombinerType combiner, int numElements, float totalWeight, float squaresWeight,
        long embeddingSize, float* output)
    {
        if (combiner == TfLiteCombinerType.Sum || numElements <= 0) return;
        float multiplier = combiner switch
        {
            TfLiteCombinerType.Mean => totalWeight,
            TfLiteCombinerType.Sqrtn => MathF.Sqrt(squaresWeight),
            _ => 1.0f,
        };
        for (long k = 0; k < embeddingSize; k++) output[k] /= multiplier;
    }
}
