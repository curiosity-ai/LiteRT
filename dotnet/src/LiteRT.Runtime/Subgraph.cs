// Port of tflite/core/subgraph.{h,cc} (CPU path; delegates are not yet ported).
using LiteRT.Runtime.Memory;
using LiteRT.Schema.Tflite;

namespace LiteRT.Runtime;

public sealed unsafe class Subgraph : IGraphInfo, IDisposable
{
    private enum State { Uninvokable, Invokable, InvokableAndImmutable }

    private readonly List<TfLiteTensor> _tensors = [];
    private readonly List<(TfLiteNode node, TfLiteRegistration reg)> _nodes = [];
    private List<int> _executionPlan = [];
    private List<int> _inputs = [];
    private List<int> _outputs = [];
    private List<int> _variables = [];
    private readonly TfLiteContext _context;
    private IMemoryPlanner? _memoryPlanner;
    private State _state = State.Uninvokable;
    private bool _consistent = true;
    private bool _hasDynamicTensors;
    private bool _tensorResizedSinceOpInvoke;
    private int _nextExecutionPlanIndexToPrepare;
    private int _nextExecutionPlanIndexToPlanAllocation;
    private readonly IErrorReporter _errorReporter;
    private readonly List<Subgraph> _subgraphs;
    private volatile bool _cancelled;
    private readonly Dictionary<int, (nint Data, long Bytes)> _customAllocations = [];
    private bool _disposed;

    internal Subgraph(IErrorReporter errorReporter, List<Subgraph> subgraphs, CpuBackendContext cpuBackendContext, int subgraphIndex,
        Resource.InterpreterResources? resources = null)
    {
        Resources = resources ?? new Resource.InterpreterResources();
        _errorReporter = errorReporter;
        _subgraphs = subgraphs;
        CpuBackendContext = cpuBackendContext;
        SubgraphIndex = subgraphIndex;
        _context = new TfLiteContext(this);
    }

    public int SubgraphIndex { get; }

    private Profiling.Profiler? _profiler;
    private string[]? _opNames;

    /// <summary>Port of <c>Subgraph::SetProfiler</c> (wrapped in a SubgraphAwareProfiler).</summary>
    public void SetProfiler(Profiling.Profiler? profiler) =>
        _profiler = profiler == null ? null : new Profiling.SubgraphAwareProfiler(profiler, SubgraphIndex);

    public Profiling.Profiler? Profiler => (_profiler as Profiling.SubgraphAwareProfiler)?.Inner;

    private string OpNameOf(int nodeIndex, TfLiteRegistration reg)
    {
        if (_opNames == null || _opNames.Length < _nodes.Count) Array.Resize(ref _opNames, _nodes.Count);
        return _opNames[nodeIndex] ??= reg.OpName;
    }
    /// <summary>Resources, resource ids and CALL_ONCE status shared by all subgraphs of an interpreter.</summary>
    internal Resource.InterpreterResources Resources { get; }
    public string Name { get; set; } = "";
    public TfLiteContext Context => _context;
    public CpuBackendContext CpuBackendContext { get; }
    public int RecommendedNumThreads => CpuBackendContext.MaxNumThreads;
    internal IReadOnlyList<Subgraph> Subgraphs => _subgraphs;
    internal List<TfLiteTensor> TensorsInternal => _tensors;
    /// <summary>ShouldPreserveAllTensors (also settable directly, as before InterpreterOptions existed).</summary>
    public bool PreserveAllTensors
    {
        get => _preserveAllTensors || (_options?.PreserveAllTensors ?? false);
        set => _preserveAllTensors = value;
    }
    private bool _preserveAllTensors;
    private InterpreterOptions? _options;
    private int[]? _tensorToLastOpIndex;

    /// <summary>Port of <c>Subgraph::SetOptions</c>.</summary>
    public void SetOptions(InterpreterOptions? options)
    {
        _options = options;
        if (options is { DynamicAllocationForLargeTensors: > 0 })
            OptimizeMemoryForLargeTensors(options.DynamicAllocationForLargeTensors); // cannot be reversed
    }

    public InterpreterOptions? Options => _options;
    public bool ShouldReleaseDynamicTensors => _options?.EnsureDynamicTensorsAreReleased ?? false;
    public bool ShouldOptimizeMemoryForLargeTensors => (_options?.DynamicAllocationForLargeTensors ?? 0) > 0;

    /// <summary>
    /// Port of <c>Subgraph::OptimizeMemoryForLargeTensors</c>: large arena tensors (except graph inputs) become
    /// dynamic. Must run before AllocateTensors.
    /// </summary>
    public void OptimizeMemoryForLargeTensors(int largeTensorsThresholdInBytes)
    {
        for (int i = 0; i < _tensors.Count; i++)
        {
            var t = _tensors[i];
            if (t.Bytes >= largeTensorsThresholdInBytes && t.AllocationType == TfLiteAllocationType.ArenaRw && !_inputs.Contains(i))
            {
                t.AllocationType = TfLiteAllocationType.Dynamic;
                t.Data = null;
            }
        }
    }

    /// <summary>Port of <c>MayAllocateOpOutput</c>: allocates the node's unallocated dynamic outputs.</summary>
    private void MayAllocateOpOutput(TfLiteNode node)
    {
        if (!ShouldOptimizeMemoryForLargeTensors) return;
        foreach (int ti in node.Outputs)
        {
            if (ti == TfLiteConstants.OptionalTensor) continue;
            var t = _tensors[ti];
            if (t.Data == null && t.AllocationType == TfLiteAllocationType.Dynamic) t.Realloc(t.Bytes);
        }
    }

    /// <summary>Port of <c>InitializeTensorReleaseMap</c>: the last execution-plan node that reads or writes each tensor.</summary>
    private void InitializeTensorReleaseMap()
    {
        if (!ShouldReleaseDynamicTensors) { _tensorToLastOpIndex = null; return; }
        var map = new int[_tensors.Count];
        Array.Fill(map, -1);
        foreach (int nodeIndex in _executionPlan)
        {
            var node = _nodes[nodeIndex].node;
            foreach (int ti in node.Inputs) if (ti >= 0 && ti < map.Length) map[ti] = nodeIndex;
            foreach (int ti in node.Outputs) if (ti >= 0 && ti < map.Length) map[ti] = nodeIndex;
        }
        _tensorToLastOpIndex = map;
    }

    /// <summary>Port of <c>MaybeReleaseDynamicTensors</c>.</summary>
    private void MaybeReleaseDynamicTensors(TfLiteNode node, int nodeIndex)
    {
        if (!ShouldReleaseDynamicTensors || _tensorToLastOpIndex is not { } map) return;
        ReleaseIfLast(node.Inputs, nodeIndex, map);
        ReleaseIfLast(node.Outputs, nodeIndex, map);
    }

    private void ReleaseIfLast(int[] tensors, int nodeIndex, int[] map)
    {
        foreach (int ti in tensors)
        {
            if (ti < 0 || ti >= _tensors.Count) continue;
            var t = _tensors[ti];
            if (t.AllocationType != TfLiteAllocationType.Dynamic || t.Type is TfLiteType.String or TfLiteType.Resource ||
                _inputs.Contains(ti) || _outputs.Contains(ti))
                continue;
            if (ti < map.Length && map[ti] == nodeIndex && t.Data != null) t.FreeData();
        }
    }

    public IReadOnlyList<TfLiteTensor> Tensors => _tensors;
    public TfLiteTensor Tensor(int index) => _tensors[index];
    public IReadOnlyList<int> Inputs => _inputs;
    public IReadOnlyList<int> Outputs => _outputs;
    public IReadOnlyList<int> Variables => _variables;
    public IReadOnlyList<int> ExecutionPlan => _executionPlan;
    public int NodeCount => _nodes.Count;
    public (TfLiteNode node, TfLiteRegistration registration) NodeAndRegistration(int nodeIndex) => _nodes[nodeIndex];
    public bool HasDynamicTensors => _hasDynamicTensors;

    // ---- IGraphInfo ----
    int IGraphInfo.NumTensors => _tensors.Count;
    TfLiteTensor IGraphInfo.Tensor(int index) => _tensors[index];
    int IGraphInfo.NumExecutionNodes => _executionPlan.Count;
    int IGraphInfo.NumTotalNodes => _nodes.Count;
    int IGraphInfo.NodeIndex(int i) => _executionPlan[i];
    TfLiteNode IGraphInfo.Node(int i) => _nodes[_executionPlan[i]].node;
    TfLiteRegistration IGraphInfo.Registration(int i) => _nodes[_executionPlan[i]].reg;

    public void SetInputs(IEnumerable<int> inputs) { _inputs = CheckTensorIndices("inputs", inputs); }
    public void SetOutputs(IEnumerable<int> outputs) { _outputs = CheckTensorIndices("outputs", outputs); }
    public void SetVariables(IEnumerable<int> variables) { _variables = CheckTensorIndices("variables", variables); }

    private List<int> CheckTensorIndices(string label, IEnumerable<int> indices)
    {
        var list = indices.ToList();
        foreach (int i in list)
        {
            if (i == TfLiteConstants.OptionalTensor) continue;
            if (i < 0 || i >= _tensors.Count)
                throw new TfLiteException($"Invalid tensor index {i} in {label}. The subgraph has {_tensors.Count} tensors");
        }
        return list;
    }

    internal void ReportError(string message) => _errorReporter.Report(message);

    public TfLiteStatus AddTensors(int tensorsToAdd, out int firstNewTensorIndex)
    {
        firstNewTensorIndex = _tensors.Count;
        for (int i = 0; i < tensorsToAdd; i++) _tensors.Add(new TfLiteTensor());
        return TfLiteStatus.Ok;
    }

    /// <summary>Port of <c>BytesRequired</c> (util.cc).</summary>
    public static long BytesRequired(TfLiteType type, ReadOnlySpan<int> dims)
    {
        long count = 1;
        foreach (int d in dims)
        {
            if (d < 0) throw new TfLiteException("BytesRequired: negative dimension.");
            count = checked(count * d);
        }
        return type switch
        {
            TfLiteType.Int4 or TfLiteType.UInt4 => count / 2 + count % 2,
            TfLiteType.Int2 => count / 4 + (count % 4 != 0 ? 1 : 0),
            TfLiteType.String or TfLiteType.Resource or TfLiteType.Variant => 0,
            _ => type.SizeOf() == 0
                ? throw new TfLiteException($"Type {type.GetName()} is unsupported")
                : checked(count * type.SizeOf()),
        };
    }

    private static TfLiteQuantizationParams GetLegacyQuantization(in TfLiteQuantization q)
    {
        if (q.Type != TfLiteQuantizationType.AffineQuantization || q.Affine is not { } a || a.Scale.Length != 1)
            return default;
        return new TfLiteQuantizationParams { Scale = a.Scale[0], ZeroPoint = a.ZeroPoint.Length > 0 ? a.ZeroPoint[0] : 0 };
    }

    /// <summary>
    /// Port of <c>tensor_external_buffer_ids_</c> / <c>GetExternalTensorBufferIdentifiers</c>: tensor index → id of the
    /// <c>ExternalBuffer</c> that holds its constant data (bound by LiteRT's CompiledModel; see ExternalWeightLoader).
    /// </summary>
    public Dictionary<int, uint> ExternalTensorBufferIds { get; } = [];

    /// <summary>Port of <c>SetTensorParametersReadOnly</c>.</summary>
    public void SetTensorParametersReadOnly(int tensorIndex, TfLiteType type, string? name, int[] dims,
        TfLiteQuantization quantization, byte* buffer, long bytes, object? allocation, TfLiteSparsity? sparsity = null,
        uint externalBufferId = 0)
    {
        if (externalBufferId != 0) ExternalTensorBufferIds[tensorIndex] = externalBufferId;
        if (_state == State.InvokableAndImmutable)
            throw new TfLiteException("SetTensorParametersReadOnly is disallowed when graph is immutable.");
        if (type != TfLiteType.String && type != TfLiteType.Resource && type != TfLiteType.Variant && sparsity == null)
        {
            long required = BytesRequired(type, dims);
            if (required > bytes) throw new TfLiteException($"Tensor {tensorIndex} buffer too small ({bytes} < {required}).");
        }
        // Port note: upstream copies unaligned read-only buffers to aligned heap memory; the port
        // always loads model bytes 64-byte aligned and the converter aligns buffers to 16 bytes,
        // so unaligned buffers are tolerated (all kernels use unaligned-safe loads).
        var t = _tensors[tensorIndex];
        if (!(type == t.Type && t.Dims.AsSpan().SequenceEqual(dims))) _state = State.Uninvokable;
        t.FreeData();
        t.Type = type;
        t.Name = name;
        t.Dims = dims;
        t.Params = GetLegacyQuantization(quantization);
        t.Quantization = quantization;
        t.Sparsity = sparsity;
        t.Data = buffer;
        t.Bytes = bytes;
        t.AllocationType = TfLiteAllocationType.MmapRo;
        t.AllocationOwner = allocation;
        t.IsVariable = false;
    }

    /// <summary>Port of <c>SetTensorParametersReadWrite</c>.</summary>
    public void SetTensorParametersReadWrite(int tensorIndex, TfLiteType type, string? name, int[] dims,
        TfLiteQuantization quantization, bool isVariable = false, int[]? dimsSignature = null, uint externalBufferId = 0)
    {
        if (externalBufferId != 0) ExternalTensorBufferIds[tensorIndex] = externalBufferId;
        if (_state == State.InvokableAndImmutable)
            throw new TfLiteException("SetTensorParametersReadWrite is disallowed when graph is immutable.");
        long required = 0;
        bool varLen = type is TfLiteType.String or TfLiteType.Resource or TfLiteType.Variant;
        if (!varLen) required = BytesRequired(type, dims);
        var alloc = TfLiteAllocationType.ArenaRw;
        if (varLen)
        {
            if (isVariable) throw new TfLiteException("String variable tensor isn't supported.");
            alloc = TfLiteAllocationType.Dynamic;
        }
        else if (isVariable)
        {
            alloc = TfLiteAllocationType.ArenaRwPersistent;
        }
        var t = _tensors[tensorIndex];
        t.FreeData();
        t.Type = type;
        t.Name = name;
        t.Dims = dims;
        t.Params = GetLegacyQuantization(quantization);
        t.Quantization = quantization;
        t.Data = null;
        t.Bytes = required;
        t.AllocationType = alloc;
        t.AllocationOwner = null;
        t.IsVariable = isVariable;
        t.DimsSignature = dimsSignature ?? (int[])dims.Clone();
    }

    /// <summary>Port of <c>AddNodeWithParameters</c>.</summary>
    public int AddNodeWithParameters(int[] inputs, int[] outputs, int[] intermediates,
        ReadOnlyMemory<byte> initData, bool hasInitData, object? builtinData, TfLiteRegistration registration)
    {
        if (_state == State.InvokableAndImmutable)
            throw new TfLiteException("AddNodeWithParameters is disallowed when graph is immutable.");
        _state = State.Uninvokable;
        CheckTensorIndices("node inputs", inputs);
        CheckTensorIndices("node outputs", outputs);
        if (builtinData != null)
        {
            foreach (int i in inputs)
                if (i != TfLiteConstants.OptionalTensor && Array.IndexOf(outputs, i) >= 0)
                    throw new TfLiteException($"Tensor {i} is both input and output.");
        }
        var node = new TfLiteNode
        {
            Inputs = inputs,
            Outputs = outputs,
            Intermediates = intermediates,
            Temporaries = [],
            BuiltinData = builtinData,
        };
        if (registration.BuiltinCode == BuiltinOperator.Custom) node.CustomInitialData = initData;
        if (registration.Init != null)
        {
            try
            {
                node.UserData = registration.Init(_context, node, hasInitData ? initData.Span : default);
            }
            catch (TfLiteException e)
            {
                ReportError(e.Message);
                throw new TfLiteException("Failed to initialize kernel.");
            }
        }
        node.MightHaveSideEffect = OpMightHaveSideEffect(node, registration);
        int index = _nodes.Count;
        _nodes.Add((node, registration));
        _executionPlan.Add(index);
        return index;
    }

    private bool OpMightHaveSideEffect(TfLiteNode node, TfLiteRegistration reg)
    {
        bool AnyResource(int[] idx)
        {
            foreach (int i in idx)
                if (i >= 0 && i < _tensors.Count && _tensors[i].Type == TfLiteType.Resource) return true;
            return false;
        }
        return AnyResource(node.Inputs) || AnyResource(node.Outputs) ||
               reg.BuiltinCode is BuiltinOperator.If or BuiltinOperator.While or BuiltinOperator.CallOnce;
    }

    private bool HasDynamicTensorImpl(List<TfLiteTensor> tensors, IEnumerable<int> indices)
    {
        foreach (int i in indices)
            if (i != TfLiteConstants.OptionalTensor && tensors[i].AllocationType == TfLiteAllocationType.Dynamic)
            {
                _dynamicTensorIndex = i;
                return true;
            }
        return false;
    }

    /// <summary>Upstream <c>dynamic_tensor_index_</c>: the last dynamic tensor found (for diagnostics).</summary>
    private int _dynamicTensorIndex = -1;

    /// <summary>Port of <c>Subgraph::AllocateTensors</c>.</summary>
    public TfLiteStatus AllocateTensors()
    {
        var profiler = _profiler;
        if (profiler == null) return AllocateTensorsImpl();
        uint h = profiler.BeginEvent("AllocateTensors", Profiling.ProfileEventType.Default, 0);
        try { return AllocateTensorsImpl(); }
        finally { profiler.EndEvent(h); }
    }

    private TfLiteStatus AllocateTensorsImpl()
    {
        if (!_consistent)
        {
            ReportError("AllocateTensors() called on inconsistent model.");
            return TfLiteStatus.Error;
        }
        // Restore delegation state if applicable.
        var redo = RedoAllDelegates();
        if (redo != TfLiteStatus.Ok) return redo;
        bool noReallocations = _state != State.Uninvokable && !HasDynamicTensorImpl(_tensors, _inputs);
        if (noReallocations)
        {
            if (_memoryPlanner != null && !_memoryPlanner.HasNonPersistentMemory)
                _memoryPlanner.AcquireNonPersistentMemory();
            try
            {
                foreach (int idx in _customAllocations.Keys)
                {
                    if (_tensors[idx].AllocationType != TfLiteAllocationType.Custom) throw new TfLiteException("Custom allocation lost.");
                    VerifyCustomAllocation(idx);
                }
            }
            catch (TfLiteException e)
            {
                ReportError(e.Message);
                return TfLiteStatus.Error;
            }
            return TfLiteStatus.Ok;
        }
        _nextExecutionPlanIndexToPrepare = 0;
        _nextExecutionPlanIndexToPlanAllocation = 0;
        try
        {
            _memoryPlanner?.ResetAllocations();
            var status = PrepareOpsAndTensors();
            if (status != TfLiteStatus.Ok) return status;
        }
        catch (TfLiteException e)
        {
            ReportError(e.Message);
            return e.Status;
        }
        _state = State.Invokable;
        ResetVariableTensors();
        InitializeTensorReleaseMap();
        return TfLiteStatus.Ok;
    }

    /// <summary>Port of <c>ResetVariableTensors</c>: zero (or zero-point) fill variable tensors.</summary>
    public TfLiteStatus ResetVariableTensors()
    {
        foreach (var t in _tensors)
        {
            if (!t.IsVariable) continue;
            if (t.AllocationType == TfLiteAllocationType.ArenaRwPersistent)
            {
                if (t.Data == null) return TfLiteStatus.Error;
                byte fill = (t.Type == TfLiteType.Int8 || t.Type == TfLiteType.UInt8) ? (byte)t.Params.ZeroPoint : (byte)0;
                new Span<byte>(t.Data, checked((int)t.Bytes)).Fill(fill);
            }
        }
        return TfLiteStatus.Ok;
    }

    private TfLiteStatus OpPrepare(TfLiteRegistration reg, TfLiteNode node)
    {
        if (reg.Prepare == null)
        {
            if (reg.BuiltinCode == BuiltinOperator.Custom && reg.Invoke == null)
            {
                ReportError($"Encountered unresolved custom op: {reg.CustomName ?? "UnknownOp"}.");
                return TfLiteStatus.UnresolvedOps;
            }
            return TfLiteStatus.Ok;
        }
        return reg.Prepare(_context, node);
    }

    private TfLiteStatus OpInvoke(TfLiteRegistration reg, TfLiteNode node)
    {
        if (reg.Invoke == null) return TfLiteStatus.Error;
        return reg.Invoke(_context, node);
    }

    private void ReportOpError(TfLiteNode node, TfLiteRegistration reg, int nodeIndex, string message) =>
        ReportError($"Node number {nodeIndex} ({reg.OpName}) {message}.");

    private TfLiteStatus PrepareOpsStartingAt(int first, List<int> plan, ref int lastPrepared)
    {
        if (first == 0) _hasDynamicTensors = HasDynamicTensorImpl(_tensors, _outputs);
        for (int idx = first; idx < plan.Count; idx++)
        {
            int nodeIndex = plan[idx];
            var (node, reg) = _nodes[nodeIndex];
            TfLiteStatus s;
            try
            {
                s = OpPrepare(reg, node);
            }
            catch (TfLiteException e)
            {
                ReportError(e.Message);
                s = e.Status == TfLiteStatus.Ok ? TfLiteStatus.Error : e.Status;
            }
            if (s != TfLiteStatus.Ok && s != TfLiteStatus.OutputShapeNotKnown)
            {
                ReportOpError(node, reg, nodeIndex, "failed to prepare");
                return s;
            }
            lastPrepared = idx;
            if (HasDynamicTensorImpl(_tensors, node.Outputs) || s == TfLiteStatus.OutputShapeNotKnown)
            {
                _hasDynamicTensors = true;
                return TfLiteStatus.Ok;
            }
        }
        return TfLiteStatus.Ok;
    }

    /// <summary>Default mode with XNNPACK's FORCE_FP16 flag: the f16 plan of the delegate's nodes (built before the
    /// first Prepare).</summary>
    private XnnFp16Plan? _fp16Plan;

    internal XnnFp16Plan? Fp16Plan => _fp16Plan;

    /// <summary>The partitions the XNNPACK delegate would form from <paramref name="nodes"/> (FORCE_FP16 plan).</summary>
    internal TfLiteStatus PartitionForFp16(IReadOnlyList<int> nodes, List<NodeSubset> subsets) => PartitionGraph(nodes, subsets);

    internal void ReplaceRegistrationForFp16(int nodeIndex, TfLiteRegistration registration) =>
        _nodes[nodeIndex] = (_nodes[nodeIndex].node, registration);

    /// <summary>The model's "reduced_precision_support" metadata allows FP16 inference and accumulation (see
    /// <see cref="ReducedPrecision"/>).</summary>
    internal bool ReducedPrecisionFp16;

    /// <summary>Whether the XNNPACK delegate runs this subgraph's float32 nodes in f16 (Subgraph::Create's enable_fp16):
    /// FORCE_FP16, or (xnn_is_f16_native_supported: Arm64 with FEAT_FP16) the model's reduced-precision metadata.</summary>
    internal bool XnnFp16Enabled =>
        (_context.CpuBackendContext.XnnPackFlags & XnnPackFlags.ForceFp16) != 0 ||
        ReducedPrecisionFp16 && Kernels.Internal.Optimized.XnnF16Native.DefaultTier == Kernels.Internal.Optimized.XnnF16Tier.Arm64Fp16;

    private TfLiteStatus PrepareOpsAndTensors()
    {
        if (_fp16Plan == null && XnnFp16Enabled && !_context.CpuBackendContext.ExactRequantization)
        {
            try { _fp16Plan = XnnFp16Plan.Build(this); }
            catch (TfLiteException e)
            {
                ReportError(e.Message);
                return TfLiteStatus.Error;
            }
        }
        int lastPrepared = 0; // upstream initialises last_exec_plan_index_prepared to 0
        var s = PrepareOpsStartingAt(_nextExecutionPlanIndexToPrepare, _executionPlan, ref lastPrepared);
        if (s != TfLiteStatus.Ok) return s;
        _nextExecutionPlanIndexToPrepare = lastPrepared + 1;
        if (_memoryPlanner == null)
        {
            _memoryPlanner = new ArenaPlanner(this, PreserveAllTensors, TfLiteConstants.DefaultTensorAlignment);
            _memoryPlanner.PlanAllocations();
        }
        _memoryPlanner.ExecuteAllocations(_nextExecutionPlanIndexToPlanAllocation, lastPrepared);
        if (_customAllocations.Count > 0)
        {
            // Outputs of the ops just prepared; inputs only when preparing from the start.
            for (int pi = _nextExecutionPlanIndexToPlanAllocation; pi <= lastPrepared && pi < _executionPlan.Count; pi++)
                foreach (int o in _nodes[_executionPlan[pi]].node.Outputs) VerifyCustomAllocation(o);
            if (_nextExecutionPlanIndexToPlanAllocation == 0)
                foreach (int i in _inputs) VerifyCustomAllocation(i);
        }
        _nextExecutionPlanIndexToPlanAllocation = lastPrepared + 1;
        FuseInt8Luts();
        FuseXnnClamps();
        return TfLiteStatus.Ok;
    }

    /// <summary>Tests: keep int8 MUL(x, LOGISTIC(x)) unfused.</summary>
    [ThreadStatic] internal static bool DisableLutFusion;

    /// <summary>MUL nodes replaced by a 256-entry table of their (single) int8 input, and the LOGISTIC / TANH nodes
    /// whose only consumer they absorbed.</summary>
    private readonly Dictionary<int, (byte[] Lut, int Input)> _fusedLuts = [];
    private readonly HashSet<int> _absorbedNodes = [];

    /// <summary>Number of MUL nodes currently run as a fused lookup table (tests).</summary>
    internal int FusedLutCount => _fusedLuts.Count;

    /// <summary>
    /// Port of XNNPACK's subgraph rewrite <c>rewrite_subgraph_for_unary_lut</c> (ynnpack/subgraph/fusion_lut.h; the
    /// default CPU path upstream) for its main case: an int8 MUL of x and LOGISTIC(x) or TANH(x) (swish, ...) depends on
    /// the single int8 tensor x, so it becomes one 256-entry table lookup. The table holds what the MUL kernel itself
    /// computes for every x and the activation's own table value, so outputs are the same bits as running both nodes.
    /// Port note: applied when the activation output has no other reader, is not a graph output and all tensors are
    /// not preserved; its node is then not run (profiling shows only the MUL).
    /// </summary>
    private void FuseInt8Luts()
    {
        _fusedLuts.Clear();
        _absorbedNodes.Clear();
        if (DisableLutFusion || PreserveAllTensors) return;
        int prepared = Math.Min(_nextExecutionPlanIndexToPrepare, _executionPlan.Count);
        Dictionary<int, int>? producer = null, readers = null;
        for (int pi = 0; pi < prepared; pi++)
        {
            var (node, reg) = _nodes[_executionPlan[pi]];
            if (reg.BuiltinCode != BuiltinOperator.Mul || node.Delegate != null || node.Inputs.Length != 2 || node.Outputs.Length != 1) continue;
            var o = _tensors[node.Outputs[0]];
            if (o.Type != TfLiteType.Int8 || node.UserData is not Kernels.Ops.BinaryOpData { Quant: { } q }) continue;
            if (producer == null)
            {
                producer = [];
                readers = [];
                foreach (int ni in _executionPlan)
                {
                    var nd = _nodes[ni].node;
                    foreach (int t in nd.Outputs) producer[t] = ni;
                    foreach (int t in nd.Inputs) if (t >= 0) readers![t] = readers.GetValueOrDefault(t) + 1;
                }
                foreach (int t in _outputs) readers![t] = readers.GetValueOrDefault(t) + 1000;
            }
            for (int side = 0; side < 2; side++)
            {
                int act = node.Inputs[side], x = node.Inputs[1 - side];
                if (act == x || !producer.TryGetValue(act, out int an) || _absorbedNodes.Contains(an)) continue;
                var (anode, areg) = _nodes[an];
                if (areg.BuiltinCode is not (BuiltinOperator.Logistic or BuiltinOperator.Tanh) || anode.Delegate != null ||
                    anode.Inputs.Length != 1 || anode.Inputs[0] != x || readers!.GetValueOrDefault(act) != 1) continue;
                var at = _tensors[act];
                var xt = _tensors[x];
                if (at.IsVariable || at.Type != TfLiteType.Int8 || xt.Type != TfLiteType.Int8 || xt.NumElements != o.NumElements ||
                    at.NumElements != o.NumElements) continue;
                if (Kernels.Ops.ActivationsKernel.Int8Lut(anode) is not { } actLut) continue;
                _fusedLuts[_executionPlan[pi]] = (BuildMulLut(q, actLut, side), x);
                _absorbedNodes.Add(an);
                break;
            }
        }
    }

    /// <summary>Clamp nodes merged into the bounds of the node that produces their input (default mode): node index ->
    /// (input tensor, absorbing node). They copy their input when that node applied the bounds.</summary>
    private readonly Dictionary<int, (int Input, int Absorber)> _xnnClampCopies = [];

    /// <summary>Number of clamp nodes currently merged into their producer (tests).</summary>
    internal int XnnFusedClampCount => _xnnClampCopies.Count;

    /// <summary>
    /// Port of XNNPACK's <c>optimize_common_subgraphs_merge_clamps</c> (src/subgraph.c), which the delegate's subgraph
    /// gets on upstream's default CPU path: a float clamp node (RELU, RELU6, RELU_N1_TO_1, a 1x1 pool, MAXIMUM / MINIMUM
    /// with a static scalar; <see cref="Kernels.Ops.XnnClamps.IsClampNode"/>) whose input has no other reader (nor is a
    /// graph output) and is produced by a node with output bounds (<c>has_clamp</c>: CONV_2D, DEPTHWISE_CONV_2D,
    /// FULLY_CONNECTED, TRANSPOSE_CONV, AVERAGE_POOL_2D, MAX_POOL_2D) is folded into those bounds and elided; chains of
    /// clamps fold into the same producer. The producers' epilogues clamp in their own operand order (the pools and
    /// the sse GEMMs: maxps(acc, min), so a -0 against a zero bound becomes +0 and a NaN the bound; the clamp node:
    /// vmaxps(min, x)), so zero signs and NaNs can change.
    /// Port note: the producer applies the merged bounds when it runs XNNPACK's operator
    /// (<see cref="Kernels.KernelUtil.XnnActivationRange"/>); the elided node then copies its input (the producer's
    /// output, already clamped), otherwise it runs. A clamp merged into a clamp (XNNPACK merges those too) gives the same
    /// bits as both, so clamp producers are left alone. Not applied in exact mode or when all tensors are preserved.
    /// </summary>
    private void FuseXnnClamps()
    {
        foreach (int ni in _executionPlan) _nodes[ni].node.XnnFusedClamp = false;
        _xnnClampCopies.Clear();
        if (PreserveAllTensors || _context.CpuBackendContext.ExactRequantization) return;
        int prepared = Math.Min(_nextExecutionPlanIndexToPrepare, _executionPlan.Count);
        Dictionary<int, int>? producer = null, readers = null, absorber = null;
        for (int pi = 0; pi < prepared; pi++)
        {
            int ni = _executionPlan[pi];
            var (node, reg) = _nodes[ni];
            if (!Kernels.Ops.XnnClamps.IsClampNode(_context, node, reg, out int input, out float lo, out float hi)) continue;
            if (producer == null)
            {
                producer = [];
                readers = [];
                absorber = [];
                foreach (int n2 in _executionPlan)
                {
                    var nd = _nodes[n2].node;
                    foreach (int t in nd.Outputs) producer[t] = n2;
                    foreach (int t in nd.Inputs) if (t >= 0) readers[t] = readers.GetValueOrDefault(t) + 1;
                }
                foreach (int t in _outputs) readers[t] = readers.GetValueOrDefault(t) + 1000;
            }
            if (readers!.GetValueOrDefault(input) != 1 || _tensors[input].IsVariable || !producer.TryGetValue(input, out int pn)) continue;
            int target = absorber!.TryGetValue(pn, out int a) ? a : pn;
            var (pnode, preg) = _nodes[target];
            if (pnode.Delegate != null || pnode.Outputs.Length < 1 || _tensors[pnode.Outputs[0]].Type != TfLiteType.Float32) continue;
            TfLiteFusedActivation? act = pnode.BuiltinData switch
            {
                TfLiteConvParams p when preg.BuiltinCode == BuiltinOperator.Conv2D => p.Activation,
                TfLiteDepthwiseConvParams p when preg.BuiltinCode == BuiltinOperator.DepthwiseConv2D => p.Activation,
                TfLiteFullyConnectedParams p when preg.BuiltinCode == BuiltinOperator.FullyConnected => p.Activation,
                TfLiteTransposeConvParams p when preg.BuiltinCode == BuiltinOperator.TransposeConv => p.Activation,
                TfLitePoolParams p when preg.BuiltinCode is BuiltinOperator.AveragePool2D or BuiltinOperator.MaxPool2D => p.Activation,
                _ => null,
            };
            if (act == null) continue;
            // The delegate takes a float FULLY_CONNECTED with runtime weights or bias only with DYNAMIC_FULLY_CONNECTED.
            if (preg.BuiltinCode == BuiltinOperator.FullyConnected && pnode.Inputs.Length >= 2 && pnode.Inputs[1] >= 0
                && _tensors[pnode.Inputs[1]].Type == TfLiteType.Float32
                && !Kernels.Ops.FullyConnectedKernel.XnnTakesFloat(_tensors[pnode.Inputs[1]],
                    pnode.Inputs.Length > 2 && pnode.Inputs[2] >= 0 ? _tensors[pnode.Inputs[2]] : null, _context.CpuBackendContext.XnnPackFlags)) continue;
            // The delegate takes convolutions only with static (or quasi-static) filters.
            if (preg.BuiltinCode is BuiltinOperator.Conv2D or BuiltinOperator.DepthwiseConv2D or BuiltinOperator.TransposeConv
                && (pnode.Inputs.Length < 2 || pnode.Inputs[1] < 0
                    || !(Kernels.KernelUtil.IsConstantTensor(_tensors[pnode.Inputs[1]]) || _tensors[pnode.Inputs[1]].QuasiStatic))) continue;
            float min, max;
            if (pnode.XnnFusedClamp) { min = pnode.XnnFusedMin; max = pnode.XnnFusedMax; }
            else Kernels.KernelUtil.CalculateActivationRange(act.Value, true, out min, out max);
            Kernels.Ops.XnnClamps.Merge(ref min, ref max, lo, hi);
            pnode.XnnFusedClamp = true;
            pnode.XnnFusedMin = min;
            pnode.XnnFusedMax = max;
            absorber[ni] = target;
            _xnnClampCopies[ni] = (input, target);
        }
    }

    /// <summary>The MUL kernel run on all 256 x values against act[x] (input <paramref name="actSide"/>).</summary>
    private static byte[] BuildMulLut(Kernels.Ops.QuantArithParams q, byte[] act, int actSide)
    {
        var xs = new byte[256];
        var ys = new byte[256];
        var outs = new byte[256];
        for (int v = 0; v < 256; v++) { xs[v] = (byte)v; ys[v] = act[v]; }
        fixed (byte* px = xs) fixed (byte* py = ys) fixed (byte* po = outs)
        {
            TfLiteTensor T(byte* d) => new() { Type = TfLiteType.Int8, Dims = [256], Bytes = 256, Data = d };
            var tx = T(px);
            var ty = T(py);
            Kernels.Ops.QuantArith.Eval(Kernels.Ops.QuantArith.Op.Mul, q, actSide == 1 ? tx : ty, actSide == 1 ? ty : tx, T(po));
        }
        return outs;
    }

    /// <summary>Port of <c>Subgraph::Invoke</c>.</summary>
    public TfLiteStatus Invoke()
    {
        // TFLITE_SCOPED_TAGGED_DEFAULT_PROFILE(profiler_, "Invoke")
        var profiler = _profiler;
        if (profiler == null) return InvokeImpl();
        uint h = profiler.BeginEvent("Invoke", Profiling.ProfileEventType.Default, 0);
        try { return InvokeImpl(); }
        finally { profiler.EndEvent(h); }
    }

    private TfLiteStatus InvokeImpl()
    {
        if (!_consistent)
        {
            ReportError("Invoke called on model that is not consistent.");
            return TfLiteStatus.Error;
        }
        if (_state == State.Uninvokable)
        {
            ReportError("Invoke called on model that is not ready.");
            return TfLiteStatus.Error;
        }
        if (_memoryPlanner != null && !_memoryPlanner.HasNonPersistentMemory)
        {
            ReportError("Non-persistent memory is not available.");
            return TfLiteStatus.Error;
        }
        _cancelled = false;
        _fp16Plan?.BeginInvoke();
        try
        {
            for (int planIndex = 0; planIndex < _executionPlan.Count; planIndex++)
            {
                if (planIndex == _nextExecutionPlanIndexToPrepare)
                {
                    var ps = PrepareOpsAndTensors();
                    if (ps != TfLiteStatus.Ok) return ps;
                    if (_nextExecutionPlanIndexToPrepare < planIndex) throw new TfLiteException("Prepare went backwards.");
                }
                int nodeIndex = _executionPlan[planIndex];
                var (node, reg) = _nodes[nodeIndex];
                for (int i = 0; i < node.Inputs.Length; ++i)
                {
                    int ti = node.Inputs[i];
                    if (ti == TfLiteConstants.OptionalTensor) continue;
                    var t = _tensors[ti];
                    if (t.Delegate != null && t.Delegate != node.Delegate && t.DataIsStale)
                    {
                        var rs = EnsureTensorDataIsReadable(ti);
                        if (rs != TfLiteStatus.Ok) return rs;
                    }
                    if (t.Data == null && t.Bytes > 0 && t.AllocationType != TfLiteAllocationType.NonCpu)
                    {
                        if (reg.BuiltinCode == BuiltinOperator.Reshape && i == 1 && t.Dims.Length != 1) continue;
                        ReportError($"Input tensor {ti} lacks data");
                        return TfLiteStatus.Error;
                    }
                }
                if (_absorbedNodes.Count > 0 && _absorbedNodes.Contains(nodeIndex)) continue;
                MayAllocateOpOutput(node);
                if (_cancelled)
                {
                    ReportError("Client requested cancel during Invoke()");
                    return TfLiteStatus.Cancelled;
                }
                _tensorResizedSinceOpInvoke = false;
                TfLiteStatus s;
                var profiler = _profiler;
                uint opEvent = profiler != null
                    ? profiler.BeginEvent(OpNameOf(nodeIndex, reg), Profiling.ProfileEventType.OperatorInvokeEvent, nodeIndex)
                    : 0;
                try
                {
                    if (_fusedLuts.Count > 0 && _fusedLuts.TryGetValue(nodeIndex, out var fused))
                    {
                        Kernels.Ops.QuantActivations.ApplyLut(fused.Lut, _tensors[fused.Input], _tensors[node.Outputs[0]], _context.CpuBackendContext);
                        s = TfLiteStatus.Ok;
                    }
                    else if (_xnnClampCopies.Count > 0 && _xnnClampCopies.TryGetValue(nodeIndex, out var merged)
                             && _nodes[merged.Absorber].node.XnnFusedApplied)
                    {
                        // A clamp merged into its producer's bounds (FuseXnnClamps), which the producer applied.
                        var src = _tensors[merged.Input];
                        var dst = _tensors[node.Outputs[0]];
                        if (src.Data != dst.Data) System.Buffer.MemoryCopy(src.Data, dst.Data, dst.Bytes, Math.Min(src.Bytes, dst.Bytes));
                        s = TfLiteStatus.Ok;
                    }
                    else
                    {
                        node.XnnFusedApplied = false;
                        s = OpInvoke(reg, node);
                    }
                }
                catch (TfLiteException e)
                {
                    ReportError(e.Message);
                    s = e.Status == TfLiteStatus.Ok ? TfLiteStatus.Error : e.Status;
                }
                finally
                {
                    profiler?.EndEvent(opEvent);
                }
                if (s != TfLiteStatus.Ok)
                {
                    ReportOpError(node, reg, nodeIndex, "failed to invoke");
                    return s == TfLiteStatus.Cancelled ? s : TfLiteStatus.Error;
                }
                if (_tensorResizedSinceOpInvoke && HasDynamicTensorImpl(_tensors, node.Outputs))
                {
                    _nextExecutionPlanIndexToPrepare = planIndex + 1;
                    if (_nextExecutionPlanIndexToPlanAllocation > _nextExecutionPlanIndexToPrepare)
                    {
                        _nextExecutionPlanIndexToPlanAllocation = _nextExecutionPlanIndexToPrepare;
                        _memoryPlanner?.ResetAllocationsAfter(_nextExecutionPlanIndexToPlanAllocation - 1);
                    }
                }
                // Release dynamic tensor memory if configured by the user.
                MaybeReleaseDynamicTensors(node, nodeIndex);
            }
        }
        catch (TfLiteException e)
        {
            ReportError(e.Message);
            return TfLiteStatus.Error;
        }
        return TfLiteStatus.Ok;
    }

    public void Cancel() => _cancelled = true;

    /// <summary>Port of <c>Subgraph::ResizeTensor</c> (the context callback).</summary>
    public TfLiteStatus ResizeTensor(TfLiteTensor tensor, int[] newSize)
    {
        bool canReuse = false;
        if (tensor.Data != null && tensor.Dims.AsSpan().SequenceEqual(newSize))
        {
            canReuse = tensor.Type is TfLiteType.String or TfLiteType.Resource or TfLiteType.Variant ||
                       BytesRequired(tensor.Type, tensor.Dims) == tensor.Bytes;
        }
        if (canReuse)
        {
            tensor.Dims = newSize;
            return TfLiteStatus.Ok;
        }
        return ResizeTensorImpl(tensor, newSize);
    }

    /// <summary>
    /// <see cref="ResizeTensor"/> to a copy of <paramref name="dims"/>, without allocating when the
    /// tensor already has that shape and size (the steady state of control-flow and dynamic kernels).
    /// </summary>
    public TfLiteStatus ResizeTensorLike(TfLiteTensor tensor, ReadOnlySpan<int> dims)
    {
        if (tensor.Data != null && tensor.Dims.AsSpan().SequenceEqual(dims) &&
            (tensor.Type is TfLiteType.String or TfLiteType.Resource or TfLiteType.Variant ||
             BytesRequired(tensor.Type, dims) == tensor.Bytes))
            return TfLiteStatus.Ok;
        return ResizeTensor(tensor, dims.ToArray());
    }

    /// <summary>Port of <c>ResizeTensorImpl</c>.</summary>
    internal TfLiteStatus ResizeTensorImpl(TfLiteTensor tensor, int[] newSize)
    {
        switch (tensor.AllocationType)
        {
            case TfLiteAllocationType.ArenaRw:
            case TfLiteAllocationType.Dynamic:
            case TfLiteAllocationType.ArenaRwPersistent:
            case TfLiteAllocationType.PersistentRo:
            case TfLiteAllocationType.Custom:
            case TfLiteAllocationType.NonCpu:
                _tensorResizedSinceOpInvoke |= !tensor.Dims.AsSpan().SequenceEqual(newSize);
                if (tensor.Type is not (TfLiteType.String or TfLiteType.Resource or TfLiteType.Variant))
                {
                    long bytes = BytesRequired(tensor.Type, newSize);
                    // TfLiteTensorResizeMaybeCopy: only dynamic / persistent-ro memory is reallocated here.
                    if (tensor.AllocationType is TfLiteAllocationType.Dynamic or TfLiteAllocationType.PersistentRo)
                        tensor.Realloc(bytes);
                    tensor.Bytes = bytes;
                }
                tensor.Dims = newSize;
                if (tensor.AllocationType is TfLiteAllocationType.ArenaRw or TfLiteAllocationType.ArenaRwPersistent)
                    tensor.Data = null;
                return TfLiteStatus.Ok;
            default:
                ReportError("Attempting to resize a fixed-size tensor.");
                return TfLiteStatus.Error;
        }
    }

    /// <summary>Port of <c>ResizeInputTensor</c>.</summary>
    public TfLiteStatus ResizeInputTensor(int tensorIndex, ReadOnlySpan<int> dims)
    {
        bool delegatesApplied = _delegatesApplied.Count > 0;
        bool graphIsImmutable = _state == State.InvokableAndImmutable;
        if (graphIsImmutable && !delegatesApplied)
        {
            ReportError("ResizeInputTensor is disallowed when graph is immutable.");
            return TfLiteStatus.Error;
        }
        if (tensorIndex < 0 || tensorIndex >= _tensors.Count) return TfLiteStatus.Error;
        var t = _tensors[tensorIndex];
        if (t.Data != null && t.Dims.AsSpan().SequenceEqual(dims)) return TfLiteStatus.Ok;
        if (graphIsImmutable)
        {
            // Undo delegation if it resulted in the graph being immutable.
            var u = UndoAllDelegates();
            if (u != TfLiteStatus.Ok) return u;
        }
        _state = State.Uninvokable;
        return ResizeTensorImpl(t, dims.ToArray());
    }

    /// <summary>Port of <c>ResizeInputTensorStrict</c>.</summary>
    public TfLiteStatus ResizeInputTensorStrict(int tensorIndex, ReadOnlySpan<int> dims)
    {
        var t = _tensors[tensorIndex];
        if (t.Dims.Length != dims.Length) return TfLiteStatus.Error;
        var sig = t.DimsSignature ?? t.Dims;
        for (int i = 0; i < dims.Length; i++)
        {
            if (sig[i] != -1 && sig[i] != dims[i])
            {
                ReportError($"Attempting to resize dimension {i} of tensor {tensorIndex} with value {sig[i]} to {dims[i]}. " +
                            "ResizeInputTensorStrict only allows mutating unknown dimensions identified by -1.");
                return TfLiteStatus.Error;
            }
        }
        return ResizeInputTensor(tensorIndex, dims);
    }

    /// <summary>
    /// Port of <c>Subgraph::SetCustomAllocationForTensor</c>: the tensor uses caller-owned memory
    /// (kTfLiteCustom) instead of the arena. The size is checked after ops are prepared.
    /// </summary>
    public TfLiteStatus SetCustomAllocationForTensor(int tensorIndex, byte* data, long bytes, bool skipAlignCheck = false)
    {
        var t = _tensors[tensorIndex];
        if (t.AllocationType is not (TfLiteAllocationType.ArenaRw or TfLiteAllocationType.ArenaRwPersistent
                or TfLiteAllocationType.Custom or TfLiteAllocationType.NonCpu) || data == null)
        {
            ReportError($"SetCustomAllocationForTensor: tensor {tensorIndex} cannot use a custom allocation.");
            return TfLiteStatus.Error;
        }
        if (!skipAlignCheck && (nint)data % TfLiteConstants.DefaultTensorAlignment != 0)
        {
            ReportError($"SetCustomAllocationForTensor: allocation for tensor {tensorIndex} is not {TfLiteConstants.DefaultTensorAlignment}-byte aligned.");
            return TfLiteStatus.Error;
        }
        _customAllocations[tensorIndex] = ((nint)data, bytes);
        t.AllocationType = TfLiteAllocationType.Custom;
        t.BorrowData(data);
        return TfLiteStatus.Ok;
    }

    /// <summary>Port of <c>VerifyCustomAllocationForTensor</c>.</summary>
    private void VerifyCustomAllocation(int tensorIndex)
    {
        if (tensorIndex == TfLiteConstants.OptionalTensor) return;
        var t = _tensors[tensorIndex];
        if (t.AllocationType != TfLiteAllocationType.Custom) return;
        if (!_customAllocations.TryGetValue(tensorIndex, out var a)) return; // custom tensors owned by control-flow kernels
        if (a.Bytes < t.Bytes) throw new TfLiteException($"Custom allocation is too small for tensor idx: {tensorIndex}");
    }

    /// <summary>Port of <c>Subgraph::GetInputTensorsCount</c>.</summary>
    internal int[] GetInputTensorsCount()
    {
        var count = new int[_tensors.Count];
        foreach (int nodeIndex in _executionPlan)
            foreach (int i in _nodes[nodeIndex].node.Inputs)
                if (i != TfLiteConstants.OptionalTensor) count[i]++;
        foreach (int o in _outputs) if (o != TfLiteConstants.OptionalTensor) count[o]++;
        return count;
    }

    /// <summary>Port of <c>Subgraph::RemoveUnusedInputs</c>: unused inputs become optional.</summary>
    internal void RemoveUnusedInputs()
    {
        var count = GetInputTensorsCount();
        for (int k = 0; k < _inputs.Count; k++)
        {
            int ti = _inputs[k];
            if (ti == TfLiteConstants.OptionalTensor) continue;
            if (count[ti] == 0)
            {
                _tensors[ti].Bytes = 0;
                _inputs[k] = TfLiteConstants.OptionalTensor;
            }
        }
    }

    /// <summary>Port of <c>Subgraph::ReleaseMemory</c>.</summary>
    public TfLiteStatus ReleaseMemory()
    {
        _state = State.Uninvokable;
        ReleaseNonPersistentMemory();
        foreach (var list in new[] { _inputs, _outputs })
            foreach (int ti in list)
            {
                if (ti == TfLiteConstants.OptionalTensor) continue;
                var t = _tensors[ti];
                if (t.AllocationType == TfLiteAllocationType.Dynamic && t.Data != null) t.FreeData();
            }
        return TfLiteStatus.Ok;
    }

    public TfLiteStatus ReleaseNonPersistentMemory()
    {
        _memoryPlanner?.ReleaseNonPersistentMemory();
        return TfLiteStatus.Ok;
    }

    // ------------------------------------------------------------------ delegates
    private readonly List<TfLiteDelegate> _delegatesApplied = [];
    private List<int> _preDelegationExecutionPlan = [];
    private bool _delegatesUndone;
    private bool _delegateContext;

    /// <summary>Delegates applied to this subgraph, in order (<c>delegates_applied_</c>).</summary>
    public IReadOnlyList<TfLiteDelegate> DelegatesApplied => _delegatesApplied;
    public bool HasDelegates => _delegatesApplied.Count > 0;

    /// <summary>Upstream <c>DisableDelegateClustering</c> / <c>DisableDelegateNodeFusion</c> (InterpreterOptions). Port note:
    /// settable on the subgraph too; clustering is disabled when either the subgraph or its options disable it.</summary>
    public bool DisableDelegateClustering
    {
        get => _disableDelegateClustering || (_options?.DisableDelegateClustering ?? false);
        set => _disableDelegateClustering = value;
    }
    private bool _disableDelegateClustering;
    public bool DisableDelegateNodeFusion { get; set; }

    /// <summary>Port of <c>IsFullyDelegated</c>.</summary>
    public bool IsFullyDelegated
    {
        get
        {
            foreach (int n in _executionPlan)
                if (_nodes[n].node.Delegate == null) return false;
            return true;
        }
    }

    private void RequireDelegateContext(string fn)
    {
        // Port of the ForbiddenContextFunction stubs: delegate-only functions outside a delegate's Prepare.
        if (!_delegateContext) throw new TfLiteException($"The function {fn} is forbidden if not calling in delegate.");
    }

    /// <summary><c>context->GetExecutionPlan</c> (delegate context): a copy of the node indices in execution order.</summary>
    internal int[] GetExecutionPlanForDelegate()
    {
        RequireDelegateContext("GetExecutionPlan");
        return _executionPlan.ToArray();
    }

    internal (TfLiteNode node, TfLiteRegistration registration) GetNodeAndRegistrationForDelegate(int nodeIndex)
    {
        if (nodeIndex < 0 || nodeIndex >= _nodes.Count) throw new TfLiteException($"Node index {nodeIndex} out of range.");
        return _nodes[nodeIndex];
    }

    private TfLiteStatus PartitionGraph(IReadOnlyList<int> nodesToReplace, List<NodeSubset> subsets)
    {
        // Tensor preservation requires node fusion to be disabled.
        bool disableFusion = PreserveAllTensors || DisableDelegateNodeFusion;
        return GraphPartitioning.PartitionGraphIntoIndependentNodeSubsets(this, nodesToReplace, subsets,
            greedily: !DisableDelegateClustering, controlEdges: null, disableNodeFusion: disableFusion);
    }

    /// <summary>Port of <c>ReplaceNodeSubsetsWithDelegateKernels</c>.</summary>
    internal TfLiteStatus ReplaceNodeSubsetsWithDelegateKernels(TfLiteRegistration registration, IReadOnlyList<int> nodesToReplace,
        TfLiteDelegate @delegate)
    {
        RequireDelegateContext("ReplaceNodeSubsetsWithDelegateKernels");
        // Annotate the registration as DELEGATE op.
        registration = registration.Clone();
        registration.BuiltinCode = BuiltinOperator.Delegate;
        if (nodesToReplace.Count == 0) return TfLiteStatus.Ok;
        var subsets = new List<NodeSubset>();
        if (PartitionGraph(nodesToReplace, subsets) == TfLiteStatus.Error) return TfLiteStatus.Error;
        _executionPlan = [];
        foreach (var subset in subsets)
        {
            switch (subset.Type)
            {
                case NodeSubset.SubsetType.TfNonPartition:
                    _executionPlan.AddRange(subset.Nodes);
                    break;
                case NodeSubset.SubsetType.TfPartition:
                {
                    var p = new TfLiteDelegateParams
                    {
                        Delegate = @delegate, NodesToReplace = subset.Nodes.ToArray(),
                        InputTensors = subset.InputTensors.ToArray(), OutputTensors = subset.OutputTensors.ToArray(),
                    };
                    // Port note: upstream passes the TfLiteDelegateParams to the kernel's init as its buffer; here the
                    // kernel reads them from node.BuiltinData (set before Init runs).
                    int nodeIndex;
                    try
                    {
                        nodeIndex = AddDelegateNode(p, registration);
                    }
                    catch (TfLiteException e)
                    {
                        ReportError(e.Message);
                        return TfLiteStatus.Error;
                    }
                    foreach (int ti in subset.OutputTensors)
                    {
                        var t = _tensors[ti];
                        if (t.Delegate != null && t.Delegate != @delegate)
                        {
                            ReportError($"Tensor {ti} is already owned by another delegate.");
                            return TfLiteStatus.Error;
                        }
                        t.Delegate = @delegate;
                    }
                    _nodes[nodeIndex].node.Delegate = @delegate;
                    break;
                }
                default:
                    return TfLiteStatus.Error;
            }
        }
        return TfLiteStatus.Ok;
    }

    private int AddDelegateNode(TfLiteDelegateParams p, TfLiteRegistration registration)
    {
        // AddNodeWithParameters with the subset's inputs / outputs and the params as builtin data. The node is
        // appended to the node list; ReplaceNodeSubsetsWithDelegateKernels has already reset the execution plan,
        // and AddNodeWithParameters appends the new node to it in subset order.
        bool wasImmutable = _state == State.InvokableAndImmutable;
        if (wasImmutable) _state = State.Uninvokable;
        var node = new TfLiteNode { Inputs = p.InputTensors, Outputs = p.OutputTensors, BuiltinData = p };
        if (registration.Init != null) node.UserData = registration.Init(_context, node, default);
        int index = _nodes.Count;
        _nodes.Add((node, registration));
        _executionPlan.Add(index);
        _state = State.Uninvokable;
        return index;
    }

    /// <summary>Port of <c>PreviewDelegatePartitioning</c>: the delegate params each claimed subset would get.</summary>
    internal TfLiteStatus PreviewDelegatePartitioning(IReadOnlyList<int> nodesToReplace, out List<TfLiteDelegateParams> partitions)
    {
        RequireDelegateContext("PreviewDelegatePartitioning");
        partitions = [];
        if (nodesToReplace.Count == 0) return TfLiteStatus.Ok;
        var subsets = new List<NodeSubset>();
        if (PartitionGraph(nodesToReplace, subsets) == TfLiteStatus.Error) return TfLiteStatus.Error;
        foreach (var subset in subsets)
            if (subset.Type == NodeSubset.SubsetType.TfPartition)
                partitions.Add(new TfLiteDelegateParams
                {
                    Delegate = null!, NodesToReplace = subset.Nodes.ToArray(),
                    InputTensors = subset.InputTensors.ToArray(), OutputTensors = subset.OutputTensors.ToArray(),
                });
        return TfLiteStatus.Ok;
    }

    /// <summary>Port of <c>EnsureTensorDataIsReadable</c>: copies a stale delegate buffer back to CPU memory.</summary>
    public TfLiteStatus EnsureTensorDataIsReadable(int tensorIndex)
    {
        if (tensorIndex < 0 || tensorIndex >= _tensors.Count) return TfLiteStatus.Error;
        var t = _tensors[tensorIndex];
        if (!t.DataIsStale) return TfLiteStatus.Ok;
        if (t.Delegate == null || t.BufferHandle == TfLiteConstants.NullBufferHandle) return TfLiteStatus.Error;
        var s = t.Delegate.CopyFromBufferHandle(_context, t.BufferHandle, t);
        t.DataIsStale = false;
        return s;
    }

    /// <summary>Port of <c>ModifyGraphWithDelegate</c>.</summary>
    public TfLiteStatus ModifyGraphWithDelegate(TfLiteDelegate? @delegate)
    {
        var profiler = _profiler;
        uint h = profiler?.BeginEvent("ModifyGraphWithDelegate", Profiling.ProfileEventType.Default, 0) ?? 0;
        try { return ModifyGraphWithDelegateImpl(@delegate); }
        catch (TfLiteException e)
        {
            ReportError(e.Message);
            return TfLiteStatus.Error;
        }
        finally { profiler?.EndEvent(h); }
    }

    private TfLiteStatus ResetDelegationIfNotOk(TfLiteStatus status)
    {
        if (status == TfLiteStatus.Ok) return TfLiteStatus.Ok;
        var r = RemoveAllDelegates();
        if (r != TfLiteStatus.Ok) return r;
        ReportError("Restored original execution plan after delegate application failure.");
        return TfLiteStatus.DelegateError;
    }

    private TfLiteStatus ModifyGraphWithDelegateImpl(TfLiteDelegate? @delegate)
    {
        if (@delegate == null)
        {
            ReportError("Null delegate.");
            return TfLiteStatus.DelegateError;
        }
        // STEP 1: verify & prepare the graph for delegation.
        var st = RedoAllDelegates();
        if (st != TfLiteStatus.Ok) return st;
        bool supportsDynamic = (@delegate.Flags & TfLiteDelegateFlags.AllowDynamicTensors) != 0;
        bool hintFully = (@delegate.Flags & TfLiteDelegateFlags.HintFullyDelegatedToSingleDelegate) != 0;
        var preState = _state;
        if (_state == State.InvokableAndImmutable)
        {
            _state = State.Uninvokable;
        }
        else if (!supportsDynamic && !hintFully)
        {
            int lastPrepared = 0;
            st = PrepareOpsStartingAt(0, _executionPlan, ref lastPrepared);
            if (st != TfLiteStatus.Ok) return st;
            if (_hasDynamicTensors)
            {
                st = EnsureMemoryAllocations();
                if (st != TfLiteStatus.Ok) return st;
                ReportError("Attempting to use a delegate that only supports static-sized tensors with a graph that has dynamic-sized " +
                            $"tensors (tensor#{_dynamicTensorIndex} is a dynamic-sized tensor).");
                return TfLiteStatus.ApplicationError;
            }
        }
        if (_delegatesApplied.Count == 0) _preDelegationExecutionPlan = [.. _executionPlan];

        // STEP 2: the delegate replaces applicable nodes with delegate kernels.
        _delegateContext = true;
        TfLiteStatus status;
        try { status = @delegate.Prepare(_context); }
        catch (TfLiteException e)
        {
            ReportError(e.Message);
            status = TfLiteStatus.DelegateError;
        }
        finally { _delegateContext = false; }
        st = ResetDelegationIfNotOk(status);
        if (st != TfLiteStatus.Ok) return st;
        if (hintFully && !IsFullyDelegated)
        {
            ReportError("Hint fully delegated to single delegate is set, but the graph is not fully delegated.");
            return TfLiteStatus.ApplicationError;
        }

        // STEP 3: leave the graph consistent for the delegate & previous state.
        if (!supportsDynamic)
        {
            if (!hintFully)
            {
                _state = State.Uninvokable;
                st = ResetDelegationIfNotOk(EnsureMemoryAllocations());
                if (st != TfLiteStatus.Ok) return st;
            }
            _state = State.InvokableAndImmutable;
        }
        else if (preState == State.InvokableAndImmutable)
        {
            int lastPrepared = 0;
            st = ResetDelegationIfNotOk(PrepareOpsStartingAt(0, _executionPlan, ref lastPrepared));
            if (st != TfLiteStatus.Ok) return st;
            if (_hasDynamicTensors)
            {
                RemoveAllDelegates();
                ReportError("Cannot allow dynamic tensors due to previous delegation, resetting to original execution plan.");
                return TfLiteStatus.ApplicationError;
            }
            st = ResetDelegationIfNotOk(EnsureMemoryAllocations());
            if (st != TfLiteStatus.Ok) return st;
            _state = State.InvokableAndImmutable;
        }
        else if (preState == State.Invokable)
        {
            st = ResetDelegationIfNotOk(EnsureMemoryAllocations());
            if (st != TfLiteStatus.Ok) return st;
        }
        _delegatesApplied.Add(@delegate);
        return status;
    }

    /// <summary>Port of <c>EnsureMemoryAllocations</c>.</summary>
    private TfLiteStatus EnsureMemoryAllocations()
    {
        if (_memoryPlanner != null)
        {
            _state = State.Uninvokable;
            _memoryPlanner.PlanAllocations();
        }
        var s = AllocateTensorsImpl();
        if (s != TfLiteStatus.Ok) return s;
        return _state == State.Invokable ? TfLiteStatus.Ok : TfLiteStatus.Error;
    }

    /// <summary>Port of <c>UndoAllDelegates</c>: restores the pre-delegation execution plan.</summary>
    public TfLiteStatus UndoAllDelegates()
    {
        if (_preDelegationExecutionPlan.Count == 0) return TfLiteStatus.Ok;
        foreach (int n in _executionPlan)
        {
            var (node, reg) = _nodes[n];
            if (node.Delegate == null) continue;
            reg.Free?.Invoke(_context, node.UserData);
            node.UserData = null;
        }
        _executionPlan = _preDelegationExecutionPlan;
        _preDelegationExecutionPlan = [];
        // Port note: upstream also undoes FP16GraphPartitionHelper's fp16 -> fp32 input remapping here; the port's
        // delegates do not remap node inputs.
        foreach (var t in _tensors)
        {
            if (t.Delegate == null) continue;
            if (t.BufferHandle != TfLiteConstants.NullBufferHandle) t.Delegate.FreeBufferHandle(_context, ref t.BufferHandle);
            t.Delegate = null;
            t.DataIsStale = false;
        }
        _state = State.Uninvokable;
        _delegatesUndone = true;
        return TfLiteStatus.Ok;
    }

    /// <summary>Port of <c>RedoAllDelegates</c>.</summary>
    public TfLiteStatus RedoAllDelegates()
    {
        if (!_delegatesUndone) return TfLiteStatus.Ok;
        _delegatesUndone = false;
        var toApply = _delegatesApplied.ToList();
        _delegatesApplied.Clear();
        foreach (var d in toApply)
        {
            var s = ModifyGraphWithDelegateImpl(d);
            if (s != TfLiteStatus.Ok) return s;
        }
        return TfLiteStatus.Ok;
    }

    /// <summary>Port of <c>RemoveAllDelegates</c>.</summary>
    public TfLiteStatus RemoveAllDelegates()
    {
        var s = UndoAllDelegates();
        if (s != TfLiteStatus.Ok) return s;
        _delegatesApplied.Clear();
        _delegatesUndone = false;
        return EnsureMemoryAllocations();
    }

    public (long arena, long persistentArena) GetMemoryAllocInfo() => _memoryPlanner?.GetAllocInfo() ?? (0, 0);

    /// <summary>Marks a fully-built subgraph as inconsistent (e.g. builder error).</summary>
    internal void MarkInconsistent() => _consistent = false;

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var (node, reg) in _nodes)
            reg.Free?.Invoke(_context, node.UserData);
        foreach (var t in _tensors)
        {
            if (t.Delegate != null && t.BufferHandle != TfLiteConstants.NullBufferHandle)
                t.Delegate.FreeBufferHandle(_context, ref t.BufferHandle);
            t.FreeData();
        }
        _memoryPlanner?.Dispose();
        _fp16Plan?.Dispose();
    }
}

/// <summary>Port of <c>ErrorReporter</c>.</summary>
public interface IErrorReporter
{
    void Report(string message);
}

/// <summary>Collects errors and forwards them to stderr (port of <c>StderrReporter</c>).</summary>
public sealed class DefaultErrorReporter : IErrorReporter
{
    private readonly List<string> _messages = [];
    public bool WriteToStderr { get; set; }
    public IReadOnlyList<string> Messages => _messages;
    public string? LastMessage => _messages.Count > 0 ? _messages[^1] : null;

    public void Report(string message)
    {
        lock (_messages) _messages.Add(message);
        if (WriteToStderr) Console.Error.WriteLine(message);
    }

    public void Clear() { lock (_messages) _messages.Clear(); }
}
