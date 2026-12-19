// Port of tflite/experimental/resource/{resource_base.h,resource_variable.{h,cc},
// initialization_status.{h,cc}} and the resource bookkeeping of tflite/core/subgraph.h.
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

/// <summary>State that upstream keeps per interpreter and hands to every subgraph by pointer.</summary>
public sealed class InterpreterResources : IDisposable
{
    /// <summary><c>resource::ResourceMap</c>.</summary>
    public Dictionary<int, ResourceVariable> Variables { get; } = [];
    /// <summary><c>resource::ResourceIDMap</c>: (container, shared_name) → id.</summary>
    public Dictionary<(string Container, string SharedName), int> ResourceIds { get; } = [];
    /// <summary>Hashtable resources (upstream keeps them in the same ResourceMap, typed kHashTable).</summary>
    public Dictionary<int, StaticHashtable> Hashtables { get; } = [];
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
    }
}
