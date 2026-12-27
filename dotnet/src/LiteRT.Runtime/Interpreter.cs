// Port of tflite/core/interpreter.{h,cc} and tflite/core/signature_runner.{h,cc}.
namespace LiteRT.Runtime;

public sealed class Interpreter : IDisposable
{
    private readonly List<Subgraph> _subgraphs = [];
    private readonly Resource.InterpreterResources _resources = new();
    private readonly IErrorReporter _errorReporter;
    private readonly CpuBackendContext _cpuBackendContext = new();
    private List<SignatureDef> _signatureDefs = [];
    private readonly Dictionary<string, SignatureRunner> _signatureRunners = [];

    internal Interpreter(IErrorReporter errorReporter) => _errorReporter = errorReporter;

    /// <summary>The model this interpreter was built from (kept alive for MmapRo tensors).</summary>
    public FlatBufferModel? Model { get; internal set; }

    public IErrorReporter ErrorReporter => _errorReporter;

    internal void AddSubgraphs(int count)
    {
        for (int i = 0; i < count; i++)
            _subgraphs.Add(new Subgraph(_errorReporter, _subgraphs, _cpuBackendContext, _subgraphs.Count, _resources));
    }

    internal void SetSignatureDefs(List<SignatureDef> defs) => _signatureDefs = defs;

    public int SubgraphsSize => _subgraphs.Count;

    private InterpreterOptions? _options;

    /// <summary>Port of <c>Interpreter::ApplyOptions</c>: a copy of <paramref name="options"/> applies to every subgraph.
    /// Call before AllocateTensors.</summary>
    public TfLiteStatus ApplyOptions(InterpreterOptions? options)
    {
        if (options == null) return TfLiteStatus.Ok;
        if (options.XnnPackFlags is XnnPackFlags flags && XnnPackFlagsSupport.Check(Model, flags) is string reason)
        {
            _errorReporter.Report(reason);
            return TfLiteStatus.Error;
        }
        _options = options.Clone();
        if (_options.ExactRequantization is bool exact) _cpuBackendContext.ExactRequantization = exact;
        if (_options.XnnPackFlags is XnnPackFlags xnnFlags) _cpuBackendContext.XnnPackFlags = xnnFlags;
        foreach (var s in _subgraphs) s.SetOptions(_options);
        return TfLiteStatus.Ok;
    }

    public InterpreterOptions? Options => _options;

    /// <summary>Port of <c>Interpreter::SetProfiler</c>: every subgraph reports to <paramref name="profiler"/>
    /// (null disables profiling).</summary>
    public void SetProfiler(Profiling.Profiler? profiler)
    {
        foreach (var s in _subgraphs) s.SetProfiler(profiler);
    }

    /// <summary>Port of <c>Interpreter::GetProfiler</c>.</summary>
    public Profiling.Profiler? GetProfiler() => _subgraphs.Count > 0 ? _subgraphs[0].Profiler : null;
    public Subgraph Subgraph(int index) => _subgraphs[index];
    public Subgraph PrimarySubgraph => _subgraphs[0];

    public IReadOnlyList<int> Inputs => PrimarySubgraph.Inputs;
    public IReadOnlyList<int> Outputs => PrimarySubgraph.Outputs;
    public IReadOnlyList<int> Variables => PrimarySubgraph.Variables;
    public int TensorsSize => PrimarySubgraph.Tensors.Count;
    public int NodesSize => PrimarySubgraph.NodeCount;
    public IReadOnlyList<int> ExecutionPlan => PrimarySubgraph.ExecutionPlan;

    public TfLiteTensor Tensor(int index) => PrimarySubgraph.Tensor(index);
    public TfLiteTensor InputTensor(int i) => PrimarySubgraph.Tensor(Inputs[i]);
    public TfLiteTensor OutputTensor(int i) => PrimarySubgraph.Tensor(Outputs[i]);

    public string? GetInputName(int i) => InputTensor(i).Name;
    public string? GetOutputName(int i) => OutputTensor(i).Name;

    public TfLiteStatus AllocateTensors() => PrimarySubgraph.AllocateTensors();

    public TfLiteStatus Invoke()
    {
        var s = PrimarySubgraph.Invoke();
        if (s == TfLiteStatus.Ok && !AllowBufferHandleOutput)
        {
            var outputs = PrimarySubgraph.Outputs;
            for (int i = 0; i < outputs.Count; i++)
            {
                int o = outputs[i];
                if (o == TfLiteConstants.OptionalTensor) continue;
                s = PrimarySubgraph.EnsureTensorDataIsReadable(o);
                if (s != TfLiteStatus.Ok) return s;
            }
        }
        return s;
    }

    // ---- Delegates (port of Interpreter::ModifyGraphWithDelegate and the buffer-handle API) ----

    /// <summary>When false (default), Invoke copies delegate-owned outputs back to CPU memory.</summary>
    public bool AllowBufferHandleOutput { get; set; }

    /// <summary>Port of <c>Interpreter::ModifyGraphWithDelegate</c>: applies the delegate to every subgraph.</summary>
    public TfLiteStatus ModifyGraphWithDelegate(TfLiteDelegate @delegate)
    {
        var all = new int[_subgraphs.Count];
        for (int i = 0; i < all.Length; i++) all[i] = i;
        return ModifyGraphWithDelegate(@delegate, all);
    }

    /// <summary>
    /// Port of <c>Interpreter::ModifyGraphWithDelegate(delegate, active_subgraph_indices)</c>
    /// (ModifyGraphWithDelegateImpl): applies the delegate only to the given subgraphs. The whole list is validated
    /// before any subgraph is modified; duplicates are ignored and subgraphs are visited in model order. Callee subgraphs
    /// are not added.
    /// </summary>
    /// <remarks>Port note: upstream also skips validation subgraphs and subgraphs marked delegation-skippable, which the
    /// port does not have.</remarks>
    public TfLiteStatus ModifyGraphWithDelegate(TfLiteDelegate @delegate, IReadOnlyList<int> activeSubgraphIndices)
    {
        if (activeSubgraphIndices.Count == 0)
        {
            _errorReporter.Report("Active subgraph indices must not be empty.");
            return TfLiteStatus.ApplicationError;
        }
        var active = new bool[_subgraphs.Count];
        foreach (int index in activeSubgraphIndices)
        {
            if (index < 0 || index >= _subgraphs.Count)
            {
                _errorReporter.Report($"Active subgraph index {index} is out of range.");
                return TfLiteStatus.ApplicationError;
            }
            active[index] = true;
        }
        var status = TfLiteStatus.Ok;
        for (int i = 0; i < _subgraphs.Count; i++)
        {
            if (!active[i]) continue;
            status = _subgraphs[i].ModifyGraphWithDelegate(@delegate);
            if (status != TfLiteStatus.Ok) break;
        }
        // Delegate-specific errors can be recovered from by restoring the interpreter to its original state.
        if (status == TfLiteStatus.DelegateError)
        {
            var r = RemoveAllDelegates();
            if (r != TfLiteStatus.Ok) return r;
        }
        return status;
    }

    /// <summary>Port of <c>Interpreter::RemoveAllDelegates</c>.</summary>
    public TfLiteStatus RemoveAllDelegates()
    {
        foreach (var sg in _subgraphs)
        {
            var s = sg.RemoveAllDelegates();
            if (s != TfLiteStatus.Ok) return s;
        }
        return TfLiteStatus.Ok;
    }

    public TfLiteStatus EnsureTensorDataIsReadable(int tensorIndex) => PrimarySubgraph.EnsureTensorDataIsReadable(tensorIndex);

    /// <summary>Port of <c>Interpreter::SetBufferHandle</c>.</summary>
    public TfLiteStatus SetBufferHandle(int tensorIndex, int bufferHandle, TfLiteDelegate @delegate)
    {
        if (tensorIndex < 0 || tensorIndex >= PrimarySubgraph.Tensors.Count) return TfLiteStatus.Error;
        var t = PrimarySubgraph.Tensor(tensorIndex);
        if (t.Delegate != null && t.Delegate != @delegate)
        {
            _errorReporter.Report("Setting buffer handle for a tensor that belongs to another delegate.");
            return TfLiteStatus.Error;
        }
        t.Delegate = @delegate;
        if (t.BufferHandle != TfLiteConstants.NullBufferHandle && t.BufferHandle != bufferHandle)
            @delegate.FreeBufferHandle(PrimarySubgraph.Context, ref t.BufferHandle);
        t.BufferHandle = bufferHandle;
        return TfLiteStatus.Ok;
    }

    /// <summary>Port of <c>Interpreter::GetBufferHandle</c>.</summary>
    public (int BufferHandle, TfLiteDelegate? Delegate) GetBufferHandle(int tensorIndex)
    {
        var t = PrimarySubgraph.Tensor(tensorIndex);
        return (t.BufferHandle, t.Delegate);
    }

    public TfLiteStatus ResizeInputTensor(int tensorIndex, ReadOnlySpan<int> dims) => PrimarySubgraph.ResizeInputTensor(tensorIndex, dims);
    public TfLiteStatus ResizeInputTensorStrict(int tensorIndex, ReadOnlySpan<int> dims) => PrimarySubgraph.ResizeInputTensorStrict(tensorIndex, dims);
    public TfLiteStatus ResetVariableTensors() => PrimarySubgraph.ResetVariableTensors();

    /// <summary>Port of <c>Interpreter::SetNumThreads</c>. -1 lets the runtime choose.</summary>
    public TfLiteStatus SetNumThreads(int numThreads)
    {
        if (numThreads < -1) return TfLiteStatus.Error;
        _cpuBackendContext.MaxNumThreads = numThreads;
        return TfLiteStatus.Ok;
    }

    public void Cancel()
    {
        foreach (var s in _subgraphs) s.Cancel();
    }

    // ---- Signatures ----
    public IReadOnlyList<SignatureDef> SignatureDefs => _signatureDefs;
    public IEnumerable<string> SignatureKeys => _signatureDefs.Select(d => d.SignatureKey);

    /// <summary>Port of <c>Interpreter::GetSignatureRunner</c>. A null key selects the first signature,
    /// or the primary subgraph if the model has no signatures.</summary>
    public SignatureRunner? GetSignatureRunner(string? signatureKey)
    {
        string key = signatureKey ?? (_signatureDefs.Count > 0 ? _signatureDefs[0].SignatureKey : "<placeholder signature>");
        if (_signatureRunners.TryGetValue(key, out var r)) return r;
        SignatureDef? def = _signatureDefs.FirstOrDefault(d => d.SignatureKey == key);
        if (def == null)
        {
            if (signatureKey != null || _signatureDefs.Count > 0) return null;
            // Placeholder signature over the primary subgraph (upstream kPlaceholderSignatureDefKey).
            def = new SignatureDef { SignatureKey = key, SubgraphIndex = 0 };
            foreach (int i in Inputs) def.Inputs.Add((Tensor(i).Name ?? $"input_{i}", i));
            foreach (int o in Outputs) def.Outputs.Add((Tensor(o).Name ?? $"output_{o}", o));
        }
        r = new SignatureRunner(def, _subgraphs[def.SubgraphIndex]);
        _signatureRunners[key] = r;
        return r;
    }

    public (long arena, long persistentArena) GetMemoryAllocInfo() => PrimarySubgraph.GetMemoryAllocInfo();

    public void Dispose()
    {
        foreach (var s in _subgraphs) s.Dispose();
        _resources.Dispose();
        _cpuBackendContext.Dispose();
    }
}

/// <summary>
/// Port of <c>SignatureRunner</c>. <see cref="InputNames"/> / <see cref="OutputNames"/> are upstream's
/// <c>input_names()</c> / <c>output_names()</c> (the keys of the SignatureDef's std::map, so sorted by name);
/// <see cref="SubgraphInputNames"/> / <see cref="SubgraphOutputNames"/> are <c>subgraph_input_names()</c> /
/// <c>subgraph_output_names()</c>, in the order of the subgraph's inputs and outputs, which is the order of the
/// index-based accessors (<see cref="InputTensor(int)"/>, <see cref="InputCount"/>, ...), as LiteRtCompiledModelT
/// uses them.
/// </summary>
public sealed class SignatureRunner
{
    private readonly SignatureDef _def;
    private readonly Subgraph _subgraph;

    internal SignatureRunner(SignatureDef def, Subgraph subgraph)
    {
        _def = def;
        _subgraph = subgraph;
    }

    public string SignatureKey => _def.SignatureKey;
    public Subgraph Subgraph => _subgraph;
    public IReadOnlyList<string> InputNames => _inputNames ??= SortedNames(_def.Inputs);
    public IReadOnlyList<string> OutputNames => _outputNames ??= SortedNames(_def.Outputs);
    private string[]? _inputNames, _outputNames;

    /// <summary>Port of <c>subgraph_input_names()</c>: the signature name of each subgraph input, in subgraph order.
    /// Port note: upstream leaves a null name for a subgraph input the SignatureDef does not list; the port uses the
    /// tensor's name (or "") like LiteRT's model loader (model_load.cc UnpackSignatures).</summary>
    public IReadOnlyList<string> SubgraphInputNames => _subgraphInputNames ??= SubgraphNames(_def.Inputs, _subgraph.Inputs);
    /// <summary>Port of <c>subgraph_output_names()</c>.</summary>
    public IReadOnlyList<string> SubgraphOutputNames => _subgraphOutputNames ??= SubgraphNames(_def.Outputs, _subgraph.Outputs);
    private string[]? _subgraphInputNames, _subgraphOutputNames;

    /// <summary>The number of subgraph inputs (<c>subgraph_input_names().size()</c>).</summary>
    public int InputCount => _subgraph.Inputs.Count;
    public int OutputCount => _subgraph.Outputs.Count;

    private static string[] SortedNames(List<(string Name, int TensorIndex)> entries)
    {
        var names = entries.Select(e => e.Name).Distinct().ToArray();
        Array.Sort(names, StringComparer.Ordinal);
        return names;
    }

    private string[] SubgraphNames(List<(string Name, int TensorIndex)> entries, IReadOnlyList<int> tensors)
    {
        var names = new string[tensors.Count];
        for (int i = 0; i < names.Length; i++)
        {
            int k = entries.FindIndex(e => e.TensorIndex == tensors[i]);
            names[i] = k >= 0 ? entries[k].Name : _subgraph.Tensor(tensors[i]).Name ?? "";
        }
        return names;
    }

    public TfLiteTensor? InputTensor(string name) =>
        _def.Inputs.FindIndex(i => i.Name == name) is int k and >= 0 ? _subgraph.Tensor(_def.Inputs[k].TensorIndex) : null;

    public TfLiteTensor? OutputTensor(string name) =>
        _def.Outputs.FindIndex(i => i.Name == name) is int k and >= 0 ? _subgraph.Tensor(_def.Outputs[k].TensorIndex) : null;

    /// <summary>The tensor of the subgraph's <paramref name="i"/>-th input (<c>input_tensor(subgraph_input_names()[i])</c>).</summary>
    public TfLiteTensor InputTensor(int i) => _subgraph.Tensor(_subgraph.Inputs[i]);
    public int InputTensorIndex(int i) => _subgraph.Inputs[i];
    public int OutputTensorIndex(int i) => _subgraph.Outputs[i];
    public TfLiteTensor OutputTensor(int i) => _subgraph.Tensor(_subgraph.Outputs[i]);

    public TfLiteStatus ResizeInputTensor(string name, ReadOnlySpan<int> dims)
    {
        int k = _def.Inputs.FindIndex(i => i.Name == name);
        return k < 0 ? TfLiteStatus.Error : _subgraph.ResizeInputTensor(_def.Inputs[k].TensorIndex, dims);
    }

    public TfLiteStatus AllocateTensors() => _subgraph.AllocateTensors();

    /// <summary>Port of <c>SignatureRunner::SetAllowBufferHandleOutput</c>.</summary>
    public bool AllowBufferHandleOutput { get; set; }

    /// <summary>Port of <c>SignatureRunner::Invoke</c>: outputs are made CPU-readable unless buffer handles are allowed.</summary>
    public TfLiteStatus Invoke()
    {
        var s = _subgraph.Invoke();
        if (s != TfLiteStatus.Ok || AllowBufferHandleOutput) return s;
        var outputs = _def.Outputs;
        for (int i = 0; i < outputs.Count; i++)
        {
            s = _subgraph.EnsureTensorDataIsReadable(outputs[i].TensorIndex);
            if (s != TfLiteStatus.Ok) return s;
        }
        return s;
    }
}
