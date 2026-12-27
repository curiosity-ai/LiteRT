// Port of tflite/experimental/resource/{resource_base.h,resource_variable.{h,cc},cache_buffer.{h,cc},
// initialization_status.{h,cc}} and the resource bookkeeping of tflite/core/subgraph.h.
using System.Runtime.InteropServices;

namespace LiteRT.Runtime.Resource;

/// <summary>Port of <c>ResourceVariable</c>: a dynamically allocated tensor shared via an id.</summary>
public sealed unsafe class ResourceVariable : IDisposable
{
    private readonly TfLiteTensor _tensor = new() { Name = "ResourceVariable", AllocationType = TfLiteAllocationType.Dynamic };

    public bool IsInitialized { get; private set; }
    public TfLiteTensor Tensor => _tensor;

    /// <summary>Port of <c>ResourceVariable::AssignFrom</c>.</summary>
    public TfLiteStatus AssignFrom(TfLiteTensor src)
    {
        // Reuse the buffer when the size is unchanged, otherwise reallocate (upstream frees + reallocs).
        if (_tensor.Data == null || _tensor.Bytes != src.Bytes)
        {
            _tensor.FreeData();
            _tensor.Realloc(src.Bytes);
        }
        _tensor.Type = src.Type;
        _tensor.Params = src.Params;
        _tensor.Quantization = src.Quantization;
        _tensor.Dims = (int[])src.Dims.Clone();
        _tensor.Bytes = src.Bytes;
        if (src.Bytes > 0) Buffer.MemoryCopy(src.Data, _tensor.Data, src.Bytes, src.Bytes);
        IsInitialized = true;
        return TfLiteStatus.Ok;
    }

    public void Dispose() => _tensor.FreeData();
}

/// <summary>
/// Port of <c>resource::CacheBuffer</c>: the float storage of a transformer's key (or value) cache,
/// [batch, num layers, seq length, num heads, head dim], zero-initialized, with the number of used entries per layer.
/// </summary>
public sealed unsafe class CacheBuffer : IDisposable
{
    private int[] _dims = [];
    private long[] _numEntries = [];
    private float* _buffer;

    /// <summary>Port of <c>CacheBuffer::Initialize</c>.</summary>
    public TfLiteStatus Initialize(ReadOnlySpan<int> shape)
    {
        _dims = shape.ToArray();
        long count = 1;
        foreach (int d in _dims) count *= d;
        if (_buffer != null) NativeMemory.AlignedFree(_buffer);
        _buffer = (float*)NativeMemory.AlignedAlloc((nuint)Math.Max(1, count * sizeof(float)), TfLiteConstants.DefaultTensorAlignment);
        NativeMemory.Clear(_buffer, (nuint)(count * sizeof(float)));
        _numEntries = new long[_dims[1]];
        IsInitialized = true;
        return TfLiteStatus.Ok;
    }

    public bool IsInitialized { get; private set; }
    public float* GetBuffer() => _buffer;
    public long GetSize()
    {
        long count = 1;
        foreach (int d in _dims) count *= d;
        return sizeof(float) * count;
    }

    public long GetNumEntries(int idx) => _numEntries[idx];

    public void SetNumEntries(int idx, long count)
    {
        System.Diagnostics.Debug.Assert(count <= _dims[2]);
        _numEntries[idx] = count;
    }

    public void Dispose()
    {
        if (_buffer != null) NativeMemory.AlignedFree(_buffer);
        _buffer = null;
    }
}

/// <summary>State that upstream keeps per interpreter and hands to every subgraph by pointer.</summary>
public sealed class InterpreterResources : IDisposable
{
    /// <summary><c>resource::ResourceMap</c>.</summary>
    public Dictionary<int, ResourceVariable> Variables { get; } = [];
    /// <summary><c>resource::ResourceIDMap</c>: (container, shared_name) → id.</summary>
    public Dictionary<(string Container, string SharedName), int> ResourceIds { get; } = [];
    /// <summary>Hashtable resources (upstream keeps them in the same ResourceMap, typed kHashTable).</summary>
    public Dictionary<int, StaticHashtable> Hashtables { get; } = [];
    /// <summary>The <c>CacheBuffer</c> resources of the genai KV-cache op. Port note: upstream keeps them in the same
    /// ResourceMap as the variables (ids 42 / 43); a separate map keeps the types apart.</summary>
    public Dictionary<int, CacheBuffer> CacheBuffers { get; } = [];
    /// <summary><c>resource::InitializationStatusMap</c>: subgraph indices already run by CALL_ONCE.</summary>
    public HashSet<int> InitializedSubgraphs { get; } = [];

    /// <summary>Port of <c>CreateResourceVariableIfNotAvailable</c>.</summary>
    public ResourceVariable GetOrCreateVariable(int id)
    {
        if (!Variables.TryGetValue(id, out var v)) Variables[id] = v = new ResourceVariable();
        return v;
    }

    public ResourceVariable? GetVariable(int id) => Variables.GetValueOrDefault(id);

    public void Dispose()
    {
        foreach (var v in Variables.Values) v.Dispose();
        Variables.Clear();
        foreach (var b in CacheBuffers.Values) b.Dispose();
        CacheBuffers.Clear();
    }
}
