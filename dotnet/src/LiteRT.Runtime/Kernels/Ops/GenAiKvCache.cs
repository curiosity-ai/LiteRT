// Port of tflite/experimental/genai/kvcache.cc (Register_KV_CACHE: the custom op "odml.update_kv_cache"),
// tflite/experimental/genai/external_kvcache.cc (Register_EXTERNAL_KV_CACHE: "odml.update_external_kv_cache") and
// genai_ops.cc (GenAIOpsRegisterer).
//
// Upstream's resolvers do not register these ops (the builtin resolver has no kernel for them and the XNNPACK delegate
// does not claim them): a model with them needs GenAIOpsRegisterer, so the port registers them only in
// GenAIOps.Register, not in BuiltinOpResolver.
//
// odml.update_kv_cache keeps the caches itself: a CacheBuffer resource per cache (ids 42 / 43, shared by every op of
// the interpreter, sized by the first op prepared: [batch, num_layers, kv_cache_max, heads, head dim]), whose layer
// block the op's outputs point at (kTfLiteCustom). Each op has its own first slot index; when an input reaches past the
// cache's span the cache is shifted (memmove) to make room, dropping the oldest entries.
//
// Port notes: upstream reads the custom options with flexbuffers::GetRoot even when there are none (it then reads the
// bytes before the null pointer and crashes); the port takes the defaults. Where upstream writes past a layer's block
// (a jump of more than kv_cache_max slots past the cache's span, which skips the shift but still moves the span, or a
// layer index past the cache buffer's layers; for the external cache, a negative position) the port reports an error
// instead of writing out of bounds. The cache
// buffers are kept in their own resource map (InterpreterResources.CacheBuffers).
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Resource;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

/// <summary>Port of genai_ops.cc.</summary>
public static class GenAIOps
{
    /// <summary>Port of <c>GenAIOpsRegisterer</c>: adds odml.update_kv_cache, odml.scaled_dot_product_attention and
    /// odml.update_external_kv_cache to <paramref name="resolver"/>. Port note: the SDPA entry is the port's
    /// (OdmlSdpaCustomKernel: XNNPACK's lowering in the default mode, the genai reference kernel in exact mode), which
    /// BuiltinOpResolver already registers.</summary>
    public static void Register(MutableOpResolver resolver)
    {
        resolver.AddCustom(KvCacheKernel.CustomName, KvCacheKernel.Register());
        resolver.AddCustom(OdmlSdpaCustomKernel.CustomName, OdmlSdpaCustomKernel.Register());
        resolver.AddCustom(ExternalKvCacheKernel.CustomName, ExternalKvCacheKernel.Register());
    }
}

/// <summary>Port of kvcache.cc (namespace llm).</summary>
public static unsafe class KvCacheKernel
{
    public const string CustomName = "odml.update_kv_cache";

    private const int kPositionTensor = 0, kKeyTensor = 1, kValueTensor = 2;
    private const int kFullKeyTensor = 0, kFullValueTensor = 1;
    private const int kRequiredNumDimensions = 4;
    private const int kDefaultMaxNumCacheEntries = 2048;
    private const int kDefaultNumTransformerLayers = 32;
    private const int kDefaultTransformerLayerId = 0;
    internal const int KVCACHE_KEY_RESOURCE = 42;
    internal const int KVCACHE_VALUE_RESOURCE = 43;

    private sealed class OpData
    {
        public int NumLayers = -1;
        public int LayerIndex = -1;
        public int MaxNumEntries = -1;
        public int FirstSlotIndex = -1;
        // The key and value cache buffers, which this op doesn't own.
        public CacheBuffer? KeyCacheBuffer;
        public CacheBuffer? ValueCacheBuffer;
        public bool IsInitialized;
        public byte* KeyCachePtr;
        public byte* ValueCachePtr;
    }

    public static TfLiteRegistration Register() => new()
    {
        CustomName = CustomName,
        Init = (c, n, buffer) => new OpData(),
        Prepare = Prepare,
        Invoke = Eval,
    };

    private static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n)
    {
        EnsureEq(NumInputs(n), 3);
        EnsureEq(NumOutputs(n), 2);
        var d = (OpData)n.UserData!;

        if (!d.IsInitialized)
        {
            var map = FlexBuffers.GetRoot(n.CustomInitialData.ToArray()).AsMap();
            int maxNumEntries = map["kv_cache_max"].AsInt32();
            int numLayers = map["num_layers"].AsInt32();
            int layerIndex = map["layer_index"].AsInt32();
            d.MaxNumEntries = maxNumEntries > 0 ? maxNumEntries : kDefaultMaxNumCacheEntries;
            d.NumLayers = numLayers > 0 ? numLayers : kDefaultNumTransformerLayers;
            d.LayerIndex = layerIndex > 0 ? layerIndex : kDefaultTransformerLayerId;
            d.FirstSlotIndex = 0;
            d.IsInitialized = true;
        }

        var position = GetInput(c, n, kPositionTensor);
        var key = GetInput(c, n, kKeyTensor);
        var value = GetInput(c, n, kValueTensor);
        EnsureTypesEq(position.Type, TfLiteType.Int64);
        EnsureTypesEq(key.Type, TfLiteType.Float32);
        EnsureTypesEq(value.Type, TfLiteType.Float32);
        // Ensure Positions correspond to KV sequence length.
        Ensure(NumDimensions(position) == 1);
        Ensure(NumDimensions(key) > 1 && position.Dims[0] == key.Dims[1]);
        // Support only (B, S, N, H) for now.
        Ensure(NumDimensions(key) == kRequiredNumDimensions);
        // Enforce Batch == 1 for now.
        Ensure(key.Dims[0] == 1);
        Ensure(HaveSameShapes(key, value));

        // Create the key and value caches. Currently statically sized.
        var kfull = GetOutput(c, n, kFullKeyTensor);
        var vfull = GetOutput(c, n, kFullValueTensor);
        // Custom data pointer to the resource cache buffer.
        kfull.AllocationType = TfLiteAllocationType.Custom;
        vfull.AllocationType = TfLiteAllocationType.Custom;
        kfull.Type = TfLiteType.Float32;
        vfull.Type = TfLiteType.Float32;

        var inputDims = key.Dims;
        var kcacheDims = (int[])inputDims.Clone();
        var vcacheDims = (int[])inputDims.Clone();
        kcacheDims[1] = d.MaxNumEntries;
        vcacheDims[1] = d.MaxNumEntries;
        // Batch, number of layers, sequence length, num heads, head dim.
        int[] cacheBufferDims = [inputDims[0], d.NumLayers, d.MaxNumEntries, inputDims[2], inputDims[3]];

        var resources = c.Subgraph.Resources.CacheBuffers;
        d.KeyCacheBuffer = GetOrCreate(resources, KVCACHE_KEY_RESOURCE, cacheBufferDims);
        d.ValueCacheBuffer = GetOrCreate(resources, KVCACHE_VALUE_RESOURCE, cacheBufferDims);

        // Get the pointers to the individual caches for a layer.
        long elementsInOneEntry = (long)key.Dims[2] * key.Dims[3];
        long elementsInOneBlock = d.MaxNumEntries * elementsInOneEntry;
        // Port note: upstream does not check that the layer's block lies in the (shared) cache buffers.
        long blockEnd = sizeof(float) * (d.LayerIndex + 1L) * elementsInOneBlock;
        EnsureMsg(blockEnd <= d.KeyCacheBuffer.GetSize() && blockEnd <= d.ValueCacheBuffer.GetSize(),
            "The layer's block is outside the KV cache buffers.");
        byte* kPtr = (byte*)d.KeyCacheBuffer.GetBuffer() + sizeof(float) * d.LayerIndex * elementsInOneBlock;
        byte* vPtr = (byte*)d.ValueCacheBuffer.GetBuffer() + sizeof(float) * d.LayerIndex * elementsInOneBlock;

        long kcacheDimsFlatSize = (long)kcacheDims[0] * kcacheDims[1] * kcacheDims[2] * kcacheDims[3];
        long vcacheDimsFlatSize = (long)vcacheDims[0] * vcacheDims[1] * vcacheDims[2] * vcacheDims[3];
        long kfullFlatSize = FlatSize(kfull.Dims), vfullFlatSize = FlatSize(vfull.Dims);
        // Some testing utils don't fully set the output tensor shape.
        if (kfullFlatSize > 1 && vfullFlatSize > 1)
        {
            EnsureEq(kfullFlatSize, kcacheDimsFlatSize);
            EnsureEq(vfullFlatSize, vcacheDimsFlatSize);
        }
        EnsureEq(elementsInOneBlock, kcacheDimsFlatSize);
        EnsureEq(elementsInOneBlock, vcacheDimsFlatSize);

        kfull.BorrowData(kPtr);
        vfull.BorrowData(vPtr);
        d.KeyCachePtr = kPtr;
        d.ValueCachePtr = vPtr;

        var status = c.ResizeTensor(kfull, kcacheDims);
        if (status != TfLiteStatus.Ok) return status;
        return c.ResizeTensor(vfull, vcacheDims);
    }

    private static CacheBuffer GetOrCreate(Dictionary<int, CacheBuffer> resources, int id, int[] dims)
    {
        if (resources.TryGetValue(id, out var buffer)) return buffer;
        buffer = new CacheBuffer();
        buffer.Initialize(dims);
        resources[id] = buffer;
        return buffer;
    }

    private static long FlatSize(int[] dims)
    {
        long size = 1;
        foreach (int dim in dims) size *= dim;
        return size;
    }

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n)
    {
        var position = GetInput(c, n, kPositionTensor);
        var key = GetInput(c, n, kKeyTensor);
        var value = GetInput(c, n, kValueTensor);
        var kfull = GetOutput(c, n, kFullKeyTensor);
        var vfull = GetOutput(c, n, kFullValueTensor);
        var d = (OpData)n.UserData!;

        float* keyCachePtr = d.KeyCacheBuffer!.GetBuffer();
        float* valueCachePtr = d.ValueCacheBuffer!.GetBuffer();
        int layerIndex = d.LayerIndex;
        long maxNumEntries = d.MaxNumEntries;

        // Compute some constants for various pieces of the cache.
        long numSlotsNeeded = key.Dims[1];
        long elementsInOneEntry = (long)key.Dims[2] * key.Dims[3];
        long elementsInOneBlock = d.MaxNumEntries * elementsInOneEntry;
        long numBytesPerTensor = sizeof(float) * elementsInOneEntry;

        // Get the pointers to the individual caches for a layer.
        byte* kPtr = (byte*)keyCachePtr + sizeof(float) * layerIndex * elementsInOneBlock;
        byte* vPtr = (byte*)valueCachePtr + sizeof(float) * layerIndex * elementsInOneBlock;

        // 0. Ensure output ptr is pointing to the cache data.
        Ensure(kPtr == d.KeyCachePtr);
        Ensure(vPtr == d.ValueCachePtr);
        Ensure(kPtr == kfull.Data);
        Ensure(vPtr == vfull.Data);

        // 1. Determine which slots the inputs take up, and which slots are in the existing span of the cache.
        long inputFirstIdx = ((long*)position.Data)[0];
        long inputLastIdx = inputFirstIdx + numSlotsNeeded - 1;
        long cacheFirstSlotIdx = d.FirstSlotIndex;
        long cacheLastSlotIdx = cacheFirstSlotIdx + d.MaxNumEntries - 1;

        // Compute if a shift is needed.
        long slotsToShift = Math.Min(Math.Max(0L, inputLastIdx - cacheLastSlotIdx), maxNumEntries);

        // first_slot := the first cache entry that we will write to in the output.
        long firstSlot = inputFirstIdx - d.FirstSlotIndex;
        if (firstSlot < 0)
        {
            c.ReportError($"Can not specify a position before this cache's first slot index of {d.FirstSlotIndex}");
            return TfLiteStatus.Error;
        }

        // 3. If we need more slots, make room in the cache by writing over oldest entries.
        if (slotsToShift > 0 && slotsToShift < maxNumEntries)
        {
            long bytesOffset = sizeof(float) * elementsInOneEntry * slotsToShift;
            long sizeBytesToShift = sizeof(float) * elementsInOneEntry * (maxNumEntries - slotsToShift);
            // TODO(b/333893996) upstream: this is O(cache_size) data motion.
            Buffer.MemoryCopy(kPtr + bytesOffset, kPtr, sizeBytesToShift, sizeBytesToShift);
            Buffer.MemoryCopy(vPtr + bytesOffset, vPtr, sizeBytesToShift, sizeBytesToShift);
        }

        // Update the first slot this cache now covers.
        d.FirstSlotIndex = (int)(d.FirstSlotIndex + slotsToShift);

        // Recompute the first slot in case any shifting occurred.
        firstSlot = inputFirstIdx - d.FirstSlotIndex;
        long bytesOffsetForCache = firstSlot * numBytesPerTensor;
        // Port note: upstream writes past the layer's block here (see the file header).
        if (bytesOffsetForCache + key.Bytes > sizeof(float) * elementsInOneBlock ||
            bytesOffsetForCache + value.Bytes > sizeof(float) * elementsInOneBlock)
        {
            c.ReportError($"Position {inputFirstIdx} is past the end of the KV cache (first slot index {d.FirstSlotIndex}).");
            return TfLiteStatus.Error;
        }

        // 4. Put the key and value in their respective caches.
        Buffer.MemoryCopy(key.Data, kPtr + bytesOffsetForCache, key.Bytes, key.Bytes);
        Buffer.MemoryCopy(value.Data, vPtr + bytesOffsetForCache, value.Bytes, value.Bytes);

        // Update counts.
        long currentNumEntries = Math.Min(firstSlot + numSlotsNeeded, maxNumEntries);
        d.KeyCacheBuffer.SetNumEntries(layerIndex, currentNumEntries);
        d.ValueCacheBuffer.SetNumEntries(layerIndex, currentNumEntries);
        return TfLiteStatus.Ok;
    }
}

/// <summary>Port of external_kvcache.cc (namespace llm).</summary>
public static unsafe class ExternalKvCacheKernel
{
    public const string CustomName = "odml.update_external_kv_cache";

    private const int kKeyTensor = 0, kValueTensor = 1, kPositionTensor = 2, kKeySliceTensor = 3, kValueSliceTensor = 4;
    private const int kRequiredNumDimensions = 4;

    public static TfLiteRegistration Register() => new()
    {
        CustomName = CustomName,
        Prepare = Prepare,
        Invoke = Eval,
    };

    private static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n)
    {
        // k_cache, v_cache, position, k_slice, v_slice -> updated k_cache, v_cache.
        EnsureEq(NumInputs(n), 5);
        EnsureEq(NumOutputs(n), 2);
        var kCache = GetInput(c, n, kKeyTensor);
        var vCache = GetInput(c, n, kValueTensor);
        var position = GetInput(c, n, kPositionTensor);
        var kSlice = GetInput(c, n, kKeySliceTensor);
        var vSlice = GetInput(c, n, kValueSliceTensor);
        var updatedKCache = GetOutput(c, n, kKeyTensor);
        var updatedVCache = GetOutput(c, n, kValueTensor);

        EnsureTypesEq(kCache.Type, TfLiteType.Float32);
        EnsureTypesEq(vCache.Type, TfLiteType.Float32);
        EnsureTypesEq(position.Type, TfLiteType.Int32);
        EnsureTypesEq(kSlice.Type, TfLiteType.Float32);
        EnsureTypesEq(vSlice.Type, TfLiteType.Float32);
        EnsureTypesEq(updatedKCache.Type, TfLiteType.Float32);
        EnsureTypesEq(updatedVCache.Type, TfLiteType.Float32);

        Ensure(HaveSameShapes(kCache, vCache));
        Ensure(HaveSameShapes(kSlice, vSlice));
        Ensure(HaveSameShapes(updatedKCache, updatedVCache));
        Ensure(HaveSameShapes(kCache, updatedKCache));

        // Support only (B, S, N, H) for now.
        Ensure(NumDimensions(kSlice) == kRequiredNumDimensions);
        Ensure(NumDimensions(kCache) == kRequiredNumDimensions);
        // Ensure Positions correspond to KV sequence length.
        Ensure(NumDimensions(position) == 1);
        Ensure(position.Dims[0] == kSlice.Dims[1]);
        // Enforce Batch == 1 for now.
        Ensure(kSlice.Dims[0] == 1);
        return TfLiteStatus.Ok;
    }

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n)
    {
        var kCache = GetInput(c, n, kKeyTensor);
        var vCache = GetInput(c, n, kValueTensor);
        var position = GetInput(c, n, kPositionTensor);
        var kSlice = GetInput(c, n, kKeySliceTensor);
        var vSlice = GetInput(c, n, kValueSliceTensor);
        var updatedKCache = GetOutput(c, n, kKeyTensor);
        var updatedVCache = GetOutput(c, n, kValueTensor);

        // Note: for the best performance these copies should be avoided by giving the input and the output the same
        // (custom) allocation.
        if (kCache.Data != updatedKCache.Data) Buffer.MemoryCopy(kCache.Data, updatedKCache.Data, kCache.Bytes, kCache.Bytes);
        if (vCache.Data != updatedVCache.Data) Buffer.MemoryCopy(vCache.Data, updatedVCache.Data, vCache.Bytes, vCache.Bytes);

        // Copy the new slice to the updated cache.
        int elementsInOneEntry = kCache.Dims[2] * kCache.Dims[3];
        int cacheSize = kCache.Dims[1];
        int lastUpdatePosition = -1;
        int* positions = (int*)position.Data;
        float* kOut = (float*)updatedKCache.Data, vOut = (float*)updatedVCache.Data;
        float* kIn = (float*)kSlice.Data, vIn = (float*)vSlice.Data;
        long entryBytes = elementsInOneEntry * sizeof(float);
        for (long i = 0; i < position.Bytes / sizeof(int); ++i)
        {
            int updatePosition = positions[i];
            // The positions are assumed to be in increasing order: a decrease shows exhaustion of the update slices.
            if (updatePosition < lastUpdatePosition) break;
            lastUpdatePosition = updatePosition;
            Ensure(updatePosition < cacheSize);
            // Port note: upstream does not reject a negative position (it writes before the cache).
            Ensure(updatePosition >= 0);
            long cacheOffset = (long)updatePosition * elementsInOneEntry;
            long updateOffset = i * elementsInOneEntry;
            Ensure((cacheOffset + elementsInOneEntry) * sizeof(float) <= kCache.Bytes);
            Buffer.MemoryCopy(kIn + updateOffset, kOut + cacheOffset, entryBytes, entryBytes);
            Buffer.MemoryCopy(vIn + updateOffset, vOut + cacheOffset, entryBytes, entryBytes);
        }
        return TfLiteStatus.Ok;
    }
}
