// Port of litert/cc/litert_compiled_model.h / litert/runtime/compiled_model.cc (CPU path, GPU accelerator).
// Host buffers that are 64-byte aligned and large enough are bound zero-copy as custom tensor
// allocations (like upstream's SetCustomAllocationForTensor path); other buffers are copied
// through a model-owned staging allocation.
using System.Diagnostics;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;

namespace LiteRT;

public sealed unsafe class CompiledModel : IDisposable
{
    private readonly Model _model;
    private readonly Interpreter _interpreter;
    private readonly DefaultErrorReporter _errors = new();
    private readonly SignatureRunner[] _runners;
    // Runners of the selected signatures (all of them without a selection): the only ones allocated.
    private readonly SignatureRunner[] _activeRunners;
    // Port of active_subgraph_indices_ / selected_signature_keys_ (InitializeActiveSubgraphs).
    private int[] _activeSubgraphIndices = [];
    private readonly HashSet<string> _selectedSignatureKeys = new(StringComparer.Ordinal);
    private bool _needsAllocate = true;
    // Per (subgraph, tensor index): the memory currently bound as a custom allocation.
    private readonly Dictionary<(Subgraph, int), (nint Ptr, long Bytes)> _bound = [];
    private readonly Dictionary<(Subgraph, int), (nint Ptr, long Capacity)> _staging = [];
    private readonly ExternalWeightLoader? _externalWeights;

    private readonly LiteRT.Gpu.GpuDelegate? _gpu;
    private readonly Profiler? _profiler;
    private readonly Environment _env;
    // Tensors bound to OpenCL tensor buffers through GPU-delegate buffer handles: tensor index -> cl_mem.
    private readonly Dictionary<int, nint> _deviceBound = [];

    private CompiledModel(Environment env, Model model, Options options)
    {
        _env = env;
        _model = model;
        var acc = options.HardwareAccelerators;
        if ((acc & ~(HardwareAccelerator.Cpu | HardwareAccelerator.Gpu)) != 0)
            throw new LiteRtException(LiteRtStatus.ErrorUnsupported, $"Accelerator {acc} is not available; the port supports CPU and GPU.");
        bool wantGpu = (acc & HardwareAccelerator.Gpu) != 0, cpuFallback = (acc & HardwareAccelerator.Cpu) != 0 || acc == HardwareAccelerator.None;
        if (wantGpu && options.Gpu.BufferStorageType == GpuOptions.StorageType.Texture2D)
            throw new LiteRtException(LiteRtStatus.ErrorUnsupported, "GPU texture storage is not implemented; use buffers.");
        // The selected signatures (RuntimeOptions::SetSelectedSignatures). Port note: upstream also prunes the model to
        // them before applying compiler plugins (NPU), which the port does not have.
        var selectedKeys = options.Runtime.SelectedSignatureKeys;
        // "Add" mode shape specializations. They are resolved here because they depend on the magic numbers of the
        // model, which ReplaceMagicNumbersIfAny replaces. Port note: upstream first rejects models compiled for NPU
        // (dispatch ops), which the port cannot load anyway.
        List<SubgraphWithSpecializedShapes>? specializations = null;
        if (options.Compiler.HasShapeSpecializations)
        {
            MagicNumberConfigs? configs = env.FindOption(EnvironmentOptions.Tag.MagicNumberConfigs, out var configsOption)
                ? configsOption as MagicNumberConfigs : null;
            specializations = ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, configs, options.Compiler.ShapeSpecializations);
            // A new signature that is not selected could never be used. Checked here, before the model is changed and
            // the interpreter is built.
            foreach (var specialization in specializations)
            {
                string key = specialization.Subgraph.SignatureKey;
                if (selectedKeys.Count > 0 && !selectedKeys.Contains(key))
                    throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument,
                        $"Shape specialization '{key}' adds a signature that is not selected. Add it to the selected signatures or " +
                        "remove the shape specialization.");
            }
            if (specializations.Count == 0) specializations = null;
        }
        // Port of InitializeModel's ReplaceMagicNumbersIfAny: the magic numbers of the environment's configs are
        // replaced in the model's flatbuffer before the interpreter is built from it.
        MagicNumberUtils.ReplaceMagicNumbersIfAny(env, model);
        // The XNNPACK flags (CpuOptions::SetXNNPackFlags) that the port does not reproduce for this model.
        if (options.Cpu.XnnPackFlags is uint xnnFlags && XnnPackFlagsSupport.Check(model.FlatBuffer, (XnnPackFlags)xnnFlags) is string unsupported)
            throw new LiteRtException(LiteRtStatus.ErrorUnsupported, unsupported);
        try
        {
            var resolver = new BuiltinOpResolver();
            foreach (var k in options.CustomOpKernels)
                resolver.AddCustom(k.OpName, CustomOpDispatcher.Create(k), k.OpVersion, k.OpVersion);
            // compiled_model.cc passes the runtime options' compress_quantization_zero_points to the InterpreterBuilder.
            var builder = new InterpreterBuilder(model.FlatBuffer, resolver, _errors,
                new InterpreterOptions { CompressQuantizationZeroPoints = options.Runtime.CompressQuantizationZeroPoints ?? false })
                .SetNumThreads(options.Cpu.NumThreads);
            if (specializations != null) builder.SetSubgraphSpecializations(specializations.Select(sp => sp.Subgraph));
            _interpreter = builder.Build();
            Check(_interpreter.ApplyOptions(new InterpreterOptions
            {
                ExactRequantization = options.Cpu.ExactRequantization,
                DisableDelegateClustering = options.Runtime.DisableDelegateClustering ?? false,
                XnnPackFlags = (XnnPackFlags?)options.Cpu.XnnPackFlags,
            }), "ApplyOptions");
            // compiled_model.cc: with enable_profiling the compiled model creates its profiler (GetOrCreateProfiler, a
            // buffer of 512 * 1024 events), and InitializeRuntime attaches it to the interpreter.
            if (options.Runtime.EnableProfiling == true)
            {
                _profiler = new Profiler(512 * 1024, this);
                _interpreter.SetProfiler(_profiler);
            }
            try
            {
                // InitializeRuntime: the active subgraphs, once the interpreter is built.
                InitializeActiveSubgraphs(selectedKeys);
                // Constants stored in external weight files are bound before the first AllocateTensors.
                _externalWeights = ExternalWeightLoader.Create(model, options);
                _externalWeights?.Bind(_interpreter);
            }
            catch
            {
                _externalWeights?.Dispose();
                _interpreter.Dispose();
                throw;
            }
            if (wantGpu) _gpu = ApplyGpu(options.Gpu, cpuFallback);
        }
        catch (TfLiteException e)
        {
            throw new LiteRtException(LiteRtStatus.ErrorRuntimeFailure, e.Message + Details());
        }
        if (specializations != null)
        {
            try
            {
                CheckSpecializationsFullyDelegated(specializations);
                AppendSignaturesWithSpecializedShapes(model, specializations);
            }
            catch
            {
                _gpu?.Dispose();
                _externalWeights?.Dispose();
                _interpreter.Dispose();
                throw;
            }
        }
        _runners = new SignatureRunner[model.NumSignatures];
        var activeRunners = new List<SignatureRunner>();
        for (int i = 0; i < model.NumSignatures; i++)
        {
            var sig = model.GetSignature(i);
            _runners[i] = _interpreter.GetSignatureRunner(sig.Key == Model.DefaultSignatureKey ? null : sig.Key)
                          ?? throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Signature '{sig.Key}' not found.");
            if (IsSignatureActive(sig.Key)) activeRunners.Add(_runners[i]);
        }
        _activeRunners = [.. activeRunners];
        AllocateIfNeeded();
    }

    /// <summary>
    /// Port of <c>LiteRtCompiledModelT::InitializeActiveSubgraphs</c>: without selected signatures every subgraph is
    /// active; otherwise the subgraphs of the selected signatures (a model without SignatureDefs selects its main
    /// subgraph with <see cref="Model.DefaultSignatureKey"/>). Unknown keys are rejected.
    /// </summary>
    /// <remarks>Port note: upstream also activates the callees of selected subgraphs that hold NPU dispatch ops (the
    /// call graph is only recorded for NPU); the port has no dispatch ops. Callees of control-flow ops are prepared by
    /// their callers either way.</remarks>
    private void InitializeActiveSubgraphs(IReadOnlyList<string> selectedKeys)
    {
        _selectedSignatureKeys.Clear();
        int numSubgraphs = _interpreter.SubgraphsSize;
        if (selectedKeys.Count == 0)
        {
            _activeSubgraphIndices = new int[numSubgraphs];
            for (int i = 0; i < numSubgraphs; i++) _activeSubgraphIndices[i] = i;
            return;
        }
        var roots = new SortedSet<int>();
        var defs = _interpreter.SignatureDefs;
        bool hasSignatureDefs = defs.Count > 0;
        foreach (string signatureKey in selectedKeys)
        {
            int subgraphIndex = -1;
            if (!hasSignatureDefs && signatureKey == Model.DefaultSignatureKey) subgraphIndex = 0;
            else
            {
                // Interpreter::GetSubgraphIndexFromSignature.
                foreach (var def in defs)
                    if (def.SignatureKey == signatureKey)
                    {
                        subgraphIndex = def.SubgraphIndex;
                        break;
                    }
            }
            if (subgraphIndex < 0)
                throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, $"Unknown selected signature key: {signatureKey}.");
            if (subgraphIndex >= numSubgraphs)
                throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument,
                    $"Selected signature '{signatureKey}' references invalid subgraph index {subgraphIndex}.");
            _selectedSignatureKeys.Add(signatureKey);
            roots.Add(subgraphIndex);
        }
        _activeSubgraphIndices = [.. roots];
    }

    private bool IsSignatureActive(string signatureKey) =>
        _selectedSignatureKeys.Count == 0 || _selectedSignatureKeys.Contains(signatureKey);

    /// <summary>Port of <c>LiteRtCompiledModelT::ValidateSignatureIsActive</c>.</summary>
    private void ValidateSignatureIsActive(string signatureKey)
    {
        if (!IsSignatureActive(signatureKey))
            throw new LiteRtException(LiteRtStatus.ErrorNotFound,
                $"Signature '{signatureKey}' was not selected when the compiled model was created.");
    }

    /// <summary>The indices of the subgraphs this compiled model prepares (upstream <c>active_subgraph_indices_</c>),
    /// in model order.</summary>
    internal IReadOnlyList<int> ActiveSubgraphIndices => _activeSubgraphIndices;

    /// <summary>Port of <c>CheckSpecializationsFullyDelegated</c>: a new signature whose composite decompositions use
    /// a specialized magic number must be fully delegated (only an accelerator that implements the composite ops may
    /// run it; on the CPU the decomposition would run with the source's shapes).</summary>
    private void CheckSpecializationsFullyDelegated(List<SubgraphWithSpecializedShapes> specializations)
    {
        foreach (var specialization in specializations)
        {
            if (!specialization.FullyDelegatedOnly) continue;
            string key = specialization.Subgraph.SignatureKey;
            var runner = _interpreter.GetSignatureRunner(key);
            if (runner == null || !runner.Subgraph.IsFullyDelegated)
                throw new LiteRtException(LiteRtStatus.ErrorUnsupported,
                    $"Shape specialization '{key}' has a composite op whose decomposition depends on the specialized shape, so it " +
                    "must be fully delegated to an accelerator that implements the composite op (e.g. GPU).");
        }
    }

    /// <summary>Port of <c>LiteRtCompiledModelT::AppendSignaturesWithSpecializedShapes</c>: the new signatures report
    /// the shapes they have in the interpreter (allocated first where the new input shapes must reach the outputs).</summary>
    private void AppendSignaturesWithSpecializedShapes(Model model, List<SubgraphWithSpecializedShapes> specializations)
    {
        foreach (var specialization in specializations)
        {
            var spec = specialization.Subgraph;
            var runner = _interpreter.GetSignatureRunner(spec.SignatureKey)
                ?? throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"No signature runner of shape specialization '{spec.SignatureKey}'");
            // New input shapes only reach the outputs once the tensors are allocated, even if the model does not mark
            // the outputs as dynamic.
            if (spec.InputDims.Count == 0 && !OutputShapesNeedAllocation(runner)) continue;
            if (runner.AllocateTensors() != TfLiteStatus.Ok)
                throw new LiteRtException(LiteRtStatus.ErrorRuntimeFailure,
                    $"Failed to allocate tensors of shape specialization '{spec.SignatureKey}'{Details()}");
        }
        ShapeSpecializationUtils.AppendSignaturesWithSpecializedShapes(model, specializations, (key, name, isInput) =>
        {
            var runner = _interpreter.GetSignatureRunner(key);
            var tensor = runner == null ? null : isInput ? runner.InputTensor(name) : runner.OutputTensor(name);
            return tensor?.Dims is { } dims ? (int[])dims.Clone()
                : throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"No tensor '{name}' in signature '{key}'");
        });
    }

    // OutputShapesNeedAllocation: whether the shapes of the runner's outputs are only known once its tensors are
    // allocated.
    private static bool OutputShapesNeedAllocation(SignatureRunner runner)
    {
        for (int i = 0; i < runner.OutputCount; i++)
        {
            var tensor = runner.OutputTensor(i);
            if (tensor == null || tensor.Dims.Length == 0) return true;
            foreach (int d in tensor.DimsSignature ?? []) if (d < 0) return true;
        }
        return false;
    }

    /// <summary>
    /// The GPU accelerator: the GPU delegate takes the supported partition, the CPU kernels run the rest (as the
    /// interpreter-based upstream runtime does). Without a usable GPU, or for graphs the static-shape delegate
    /// refuses, the model stays on the CPU when CPU is also requested and fails otherwise.
    /// </summary>
    private LiteRT.Gpu.GpuDelegate? ApplyGpu(GpuOptions o, bool cpuFallback)
    {
        // The delegate runs on the environment's OpenCL context, shared with OpenCL tensor buffers.
        string? failure = null;
        LiteRT.Gpu.Cl.GpuEnvironment? shared = null;
        if (LiteRT.Gpu.Cl.GpuEnvironment.IsOpenClAvailable)
        {
            try { shared = _env.GetGpuEnvironment(allowNonGpuDevices: true); }
            catch (LiteRT.Gpu.Cl.GpuException) { }
        }
        if (shared == null || (!shared.Device.Info.IsGpu && !o.AllowNonGpuDevices))
        {
            failure = "No OpenCL GPU device is available.";
            shared = null;
        }
        var options = GpuDelegateOptionsFor(o);
        var gpu = shared != null ? new LiteRT.Gpu.GpuDelegate(options, shared) : new LiteRT.Gpu.GpuDelegate(options);
        if (failure == null)
        {
            var s = _interpreter.ModifyGraphWithDelegate(gpu, _activeSubgraphIndices);
            if (s != TfLiteStatus.Ok) failure = $"The GPU delegate was not applied ({s}).{Details()}";
            else if (gpu.DelegatedNodes.Count == 0) failure = "No operation of the model is supported by the GPU accelerator.";
        }
        _errors.Clear();
        if (failure == null) return gpu;
        gpu.Dispose();
        if (cpuFallback) return null;
        _interpreter.Dispose();
        _externalWeights?.Dispose();
        throw new LiteRtException(LiteRtStatus.ErrorUnsupported, failure);
    }

    /// <summary>
    /// The GPU delegate options for <see cref="GpuOptions"/>. Precision: Fp32 is is_precision_loss_allowed = 0 (F32),
    /// Fp16 is is_precision_loss_allowed = 1 (F16), Fp16WithFp32Accum puts MAX_PRECISION second (F32_F16: half
    /// storage and arithmetic, float accumulation in the convolution-like kernels, which is what upstream's option
    /// asks for), Default keeps TfLiteGpuDelegateOptionsV2Default (MAX_PRECISION first: F32). Precisions the device
    /// cannot run (no cl_khr_fp16) are raised to F32 as cl/api.cc GetPrecision does. Port note: upstream's LiteRT GPU
    /// accelerator hands the setting to ML Drift (not in this repository); the port maps it onto the OpenCL delegate's
    /// inference priorities.
    /// </summary>
    internal static LiteRT.Gpu.GpuDelegateOptions GpuDelegateOptionsFor(GpuOptions o)
    {
        var d = new LiteRT.Gpu.GpuDelegateOptions { AllowNonGpuDevices = o.AllowNonGpuDevices };
        switch (o.Precision)
        {
            case GpuOptions.PrecisionType.Fp32: d.IsPrecisionLossAllowed = 0; break;
            case GpuOptions.PrecisionType.Fp16: d.IsPrecisionLossAllowed = 1; break;
            case GpuOptions.PrecisionType.Fp16WithFp32Accum:
                d.InferencePriority1 = LiteRT.Gpu.Tasks.GpuInferencePriority.MinLatency;
                d.InferencePriority2 = LiteRT.Gpu.Tasks.GpuInferencePriority.MaxPrecision;
                break;
        }
        return d;
    }

    /// <summary>Whether the GPU accelerator runs part of the model, and how many of its nodes.</summary>
    public bool IsGpuAccelerated => _gpu != null;
    public int GpuDelegatedNodeCount => _gpu?.DelegatedNodes.Count ?? 0;

    /// <summary>The GPU accelerator's calculation precision (null when the GPU does not run part of the model).</summary>
    internal LiteRT.Gpu.Tasks.CalculationsPrecision? GpuPrecision => _gpu?.Precision;

    /// <summary>Port of <c>CompiledModel::Create</c>.</summary>
    public static CompiledModel Create(Environment env, Model model, Options? options = null) =>
        new(env, model, options ?? Options.Create());

    public static CompiledModel Create(Environment env, Model model, HardwareAccelerator accelerators)
    {
        var o = Options.Create();
        o.HardwareAccelerators = accelerators;
        return new CompiledModel(env, model, o);
    }

    public Model Model => _model;

    /// <summary>Port of <c>CompiledModel::GetProfiler</c> (<c>LiteRtCompiledModelGetProfiler</c>): the profiler the
    /// compiled model owns, attached to its interpreter; null unless it was created with
    /// <c>RuntimeOptions.SetEnableProfiling(true)</c> (upstream hands out a null handle then).</summary>
    public Profiler? GetProfiler() => _profiler;

    /// <summary>The underlying interpreter (advanced use).</summary>
    public Interpreter Interpreter => _interpreter;

    public long LastInferenceDurationNanoseconds { get; private set; }

    private string Details() => _errors.Messages.Count > 0 ? "\n" + string.Join("\n", _errors.Messages) : "";

    private void Check(TfLiteStatus s, string what)
    {
        if (s != TfLiteStatus.Ok)
        {
            string msg = $"{what} failed ({s}).{Details()}";
            _errors.Clear();
            throw new LiteRtException(LiteRtStatus.ErrorRuntimeFailure, msg);
        }
    }

    private void AllocateIfNeeded()
    {
        if (!_needsAllocate) return;
        foreach (var r in _activeRunners.DistinctBy(r => r.Subgraph)) Check(r.AllocateTensors(), "AllocateTensors");
        _needsAllocate = false;
    }

    private static RankedTensorType TypeOf(TfLiteTensor t) => new((ElementType)t.Type, new Layout((int[])t.Dims.Clone()));

    private SignatureRunner Runner(int signatureIndex)
    {
        if ((uint)signatureIndex >= (uint)_runners.Length)
            throw new LiteRtException(LiteRtStatus.ErrorIndexOOB, $"Signature index {signatureIndex} out of range.");
        // Every API that reaches a signature's runner checks that the signature was selected (GetSignatureRunner,
        // ValidateSignatureIsActive).
        if (_selectedSignatureKeys.Count > 0) ValidateSignatureIsActive(_model.GetSignature(signatureIndex).Key);
        return _runners[signatureIndex];
    }

    /// <summary>
    /// Port of <c>CompiledModel::GetInputTensorType(signature_index, input_index)</c>: the type of the model's signature
    /// input (FetchSignatureInputTensorTypeByIndex), not the interpreter's current shape: a dynamic dimension stays -1
    /// after a resize. <see cref="GetInputTensorLayout"/> gives the current shape.
    /// </summary>
    public RankedTensorType GetInputTensorType(int signatureIndex, int inputIndex) => _model.GetInputTensorType(signatureIndex, inputIndex);

    /// <summary>Port of <c>CompiledModel::GetOutputTensorType(signature_index, output_index)</c>: the model's type (see
    /// <see cref="GetInputTensorType(int, int)"/>); <see cref="GetOutputTensorLayouts"/> gives the current shapes.</summary>
    public RankedTensorType GetOutputTensorType(int signatureIndex, int outputIndex) => _model.GetOutputTensorType(signatureIndex, outputIndex);

    /// <summary>Port of <c>CompiledModel::GetInputTensorType(signature_index, input_name)</c>: by the signature's input
    /// names, then by the graph tensor names.</summary>
    public RankedTensorType GetInputTensorType(int signatureIndex, string inputName) => _model.GetInputTensorType(signatureIndex, inputName);

    /// <summary>Port of <c>CompiledModel::GetOutputTensorType(signature_index, output_name)</c>: by the signature's output
    /// names only (unlike Model::GetOutputTensorType, no graph tensor name fallback).</summary>
    public RankedTensorType GetOutputTensorType(int signatureIndex, string outputName)
    {
        var names = ModelSignature(signatureIndex).OutputNames;
        for (int i = 0; i < names.Count; i++)
            if (names[i] == outputName) return _model.GetOutputTensorType(signatureIndex, i);
        throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Output tensor not found: {outputName}");
    }

    /// <summary>Port of <c>CompiledModel::GetInputTensorType(input_name)</c> (default signature).</summary>
    public RankedTensorType GetInputTensorType(string inputName, int signatureIndex = 0) => GetInputTensorType(signatureIndex, inputName);

    /// <summary>Port of <c>CompiledModel::GetOutputTensorType(output_name)</c> (default signature).</summary>
    public RankedTensorType GetOutputTensorType(string outputName, int signatureIndex = 0) => GetOutputTensorType(signatureIndex, outputName);

    /// <summary>
    /// Port of <c>CompiledModel::GetInputTensorLayout</c> (LiteRtCompiledModelT::GetInputTensorLayout): the input's
    /// current shape, reflecting the latest <see cref="ResizeInputTensor(int, int, ReadOnlySpan{int})"/>; a tensor without
    /// dims reports its shape signature.
    /// </summary>
    public Layout GetInputTensorLayout(int signatureIndex, int inputIndex)
    {
        var r = Runner(signatureIndex);
        if ((uint)inputIndex >= (uint)r.InputCount) throw new LiteRtException(LiteRtStatus.ErrorIndexOOB, "Input index out of range");
        var t = r.InputTensor(inputIndex);
        var dims = t.Dims.Length == 0 && t.DimsSignature is { Length: > 0 } signature ? signature : t.Dims;
        return new Layout((int[])dims.Clone());
    }

    /// <summary>
    /// Port of <c>CompiledModel::GetOutputTensorLayouts</c> (LiteRtCompiledModelT::GetOutputTensorShapes): the current
    /// shapes of the signature's outputs, after allocating the tensors when a resize is pending or
    /// <paramref name="updateAllocation"/> asks for it.
    /// </summary>
    public IReadOnlyList<Layout> GetOutputTensorLayouts(int signatureIndex, bool updateAllocation = false)
    {
        var r = Runner(signatureIndex);
        if (_needsAllocate) AllocateIfNeeded();
        else if (updateAllocation) Check(r.AllocateTensors(), "AllocateTensors");
        var layouts = new Layout[r.OutputCount];
        for (int i = 0; i < layouts.Length; i++) layouts[i] = new Layout((int[])r.OutputTensor(i).Dims.Clone());
        return layouts;
    }

    /// <summary>Port of <c>CompiledModel::GetSignatureKeys</c>: the keys of the model's signatures, in order.</summary>
    public IReadOnlyList<string> GetSignatureKeys() => _model.Signatures.Select(s => s.Key).ToArray();

    /// <summary>Port of <c>CompiledModel::GetSignatureInputNames(signature_key)</c>.</summary>
    public IReadOnlyList<string> GetSignatureInputNames(string signatureKey) => _model.GetSignature(signatureKey).InputNames;

    /// <summary>Port of <c>CompiledModel::GetSignatureOutputNames(signature_key)</c>.</summary>
    public IReadOnlyList<string> GetSignatureOutputNames(string signatureKey) => _model.GetSignature(signatureKey).OutputNames;

    /// <summary>Port of <c>CompiledModel::CreateInputBuffers</c>.</summary>
    public TensorBuffer[] CreateInputBuffers(int signatureIndex = 0)
    {
        AllocateIfNeeded();
        var r = Runner(signatureIndex);
        return Enumerable.Range(0, r.InputCount).Select(i => TensorBuffer.CreateManaged(TypeOf(r.InputTensor(i)))).ToArray();
    }

    /// <summary>Port of <c>CompiledModel::CreateOutputBuffers</c>.</summary>
    public TensorBuffer[] CreateOutputBuffers(int signatureIndex = 0)
    {
        AllocateIfNeeded();
        var r = Runner(signatureIndex);
        return Enumerable.Range(0, r.OutputCount).Select(i => TensorBuffer.CreateManaged(TypeOf(r.OutputTensor(i)))).ToArray();
    }

    /// <summary>Port of <c>CompiledModel::GetInputTensorType(signature_key, input_name)</c>.</summary>
    public RankedTensorType GetInputTensorType(string signatureKey, string inputName) =>
        GetInputTensorType(_model.GetSignatureIndex(signatureKey), inputName);

    /// <summary>Port of <c>CompiledModel::GetOutputTensorType(signature_key, output_name)</c>.</summary>
    public RankedTensorType GetOutputTensorType(string signatureKey, string outputName) =>
        GetOutputTensorType(_model.GetSignatureIndex(signatureKey), outputName);

    /// <summary>Port of <c>CompiledModel::CreateInputBuffer(signature_key, input_name)</c> (CreateInputOutputBuffer): the
    /// model's element type with the input's current layout.</summary>
    public TensorBuffer CreateInputBuffer(string signatureKey, string inputName) =>
        CreateInputBuffer(_model.GetSignatureIndex(signatureKey), inputName);

    /// <summary>Port of <c>CompiledModel::CreateInputBuffer(input_name)</c> (default signature).</summary>
    public TensorBuffer CreateInputBuffer(string inputName) => CreateInputBuffer(0, inputName);

    private TensorBuffer CreateInputBuffer(int signatureIndex, string inputName)
    {
        var type = GetInputTensorType(signatureIndex, inputName);
        int index = FindInputIndex(signatureIndex, inputName);
        return TensorBuffer.CreateManaged(new RankedTensorType(type.ElementType, GetInputTensorLayout(signatureIndex, index)));
    }

    /// <summary>Port of <c>CompiledModel::CreateOutputBuffer(signature_key, output_name)</c> (CreateInputOutputBuffer): the
    /// model's element type with the output's current layout (allocating first when the model's shape is rank 0 or
    /// dynamic, so Prepare computes it).</summary>
    public TensorBuffer CreateOutputBuffer(string signatureKey, string outputName) =>
        CreateOutputBuffer(_model.GetSignatureIndex(signatureKey), outputName);

    /// <summary>Port of <c>CompiledModel::CreateOutputBuffer(output_name)</c> (default signature).</summary>
    public TensorBuffer CreateOutputBuffer(string outputName) => CreateOutputBuffer(0, outputName);

    private TensorBuffer CreateOutputBuffer(int signatureIndex, string outputName)
    {
        var type = GetOutputTensorType(signatureIndex, outputName);
        int index = FindOutputIndex(signatureIndex, outputName);
        var dims = type.Layout.Dimensions;
        bool needsAllocationUpdate = dims.Length == 0 || Array.IndexOf(dims, -1) >= 0;
        var layouts = GetOutputTensorLayouts(signatureIndex, needsAllocationUpdate);
        return TensorBuffer.CreateManaged(new RankedTensorType(type.ElementType, layouts[index]));
    }

    public TensorBuffer[] CreateInputBuffers(string signatureKey) => CreateInputBuffers(_model.GetSignatureIndex(signatureKey));
    public TensorBuffer[] CreateOutputBuffers(string signatureKey) => CreateOutputBuffers(_model.GetSignatureIndex(signatureKey));

    /// <summary>
    /// Port of <c>CompiledModel::ResizeInputTensor</c> (LiteRtCompiledModelT::ResizeInputTensorImpl, strict mode): the new
    /// shape must have the shape signature's rank, keep its static dimensions and the input must have a dynamic one.
    /// </summary>
    public void ResizeInputTensor(int signatureIndex, int inputIndex, ReadOnlySpan<int> dims) =>
        ResizeInputTensorImpl(signatureIndex, inputIndex, dims, strictMode: true);

    public void ResizeInputTensor(int inputIndex, ReadOnlySpan<int> dims) => ResizeInputTensor(0, inputIndex, dims);

    /// <summary>Port of <c>CompiledModel::ResizeInputTensor(signature_index, input_name, dims)</c>.</summary>
    public void ResizeInputTensor(int signatureIndex, string inputName, ReadOnlySpan<int> dims) =>
        ResizeInputTensor(signatureIndex, FindInputIndex(signatureIndex, inputName), dims);

    /// <summary>Port of <c>CompiledModel::ResizeInputTensor(signature_name, input_name, dims)</c>.</summary>
    public void ResizeInputTensor(string signatureKey, string inputName, ReadOnlySpan<int> dims) =>
        ResizeInputTensor(_model.GetSignatureIndex(signatureKey), inputName, dims);

    /// <summary>Port of <c>CompiledModel::ResizeInputTensor(input_name, dims)</c> (default signature).</summary>
    public void ResizeInputTensor(string inputName, ReadOnlySpan<int> dims) => ResizeInputTensor(0, inputName, dims);

    /// <summary>Port of <c>CompiledModel::ResizeInputTensorNonStrict</c>: any shape, like tflite's ResizeInputTensor.</summary>
    public void ResizeInputTensorNonStrict(int signatureIndex, int inputIndex, ReadOnlySpan<int> dims) =>
        ResizeInputTensorImpl(signatureIndex, inputIndex, dims, strictMode: false);

    public void ResizeInputTensorNonStrict(int inputIndex, ReadOnlySpan<int> dims) => ResizeInputTensorNonStrict(0, inputIndex, dims);

    public void ResizeInputTensorNonStrict(int signatureIndex, string inputName, ReadOnlySpan<int> dims) =>
        ResizeInputTensorNonStrict(signatureIndex, FindInputIndex(signatureIndex, inputName), dims);

    public void ResizeInputTensorNonStrict(string signatureKey, string inputName, ReadOnlySpan<int> dims) =>
        ResizeInputTensorNonStrict(_model.GetSignatureIndex(signatureKey), inputName, dims);

    public void ResizeInputTensorNonStrict(string inputName, ReadOnlySpan<int> dims) => ResizeInputTensorNonStrict(0, inputName, dims);

    private void ResizeInputTensorImpl(int signatureIndex, int inputIndex, ReadOnlySpan<int> dims, bool strictMode)
    {
        if ((uint)signatureIndex >= (uint)_runners.Length)
            throw new LiteRtException(LiteRtStatus.ErrorIndexOOB, "Signature index is out of range of signature keys");
        ValidateSignatureIsActive(_model.GetSignature(signatureIndex).Key);
        var r = _runners[signatureIndex];
        if ((uint)inputIndex >= (uint)r.InputCount) throw new LiteRtException(LiteRtStatus.ErrorIndexOOB, "Input index out of range");
        var tensor = r.InputTensor(inputIndex);
        if (dims.IsEmpty) throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "New shape must not be empty.");
        foreach (int d in dims)
            if (d < 0) throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Dimensions must be nonnegative.");
        // Fast path: nothing to do if the runtime shape already matches the request.
        if (dims.SequenceEqual(tensor.Dims)) return;
        var signatureShape = tensor.DimsSignature is { Length: > 0 } sig ? sig : tensor.Dims;
        if (strictMode)
        {
            if (signatureShape.Length != dims.Length)
                throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "New shape rank does not match current shape rank.");
            bool hasDynamicShape = false;
            for (int i = 0; i < dims.Length; i++)
            {
                if (signatureShape[i] == -1) hasDynamicShape = true;
                else if (signatureShape[i] != dims[i])
                    throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "New shape is not compatible with current shape.");
            }
            if (!hasDynamicShape) throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Tensor does not have a dynamic shape.");
        }
        // Bound buffers may be too small for the new shapes: park them in (unbounded) staging memory
        // until the next Run binds buffers of the right size (upstream: ClearCustomAllocations).
        foreach (var key in _bound.Keys.Where(k => k.Item1 == r.Subgraph).ToList()) MoveToStaging(key.Item1, key.Item2);
        if (r.Subgraph.ResizeInputTensor(r.InputTensorIndex(inputIndex), dims) != TfLiteStatus.Ok)
        {
            _errors.Clear();
            throw new LiteRtException(LiteRtStatus.ErrorRuntimeFailure, "Failed to resize input tensor");
        }
        _needsAllocate = true;
    }

    /// <summary>Port of <c>CompiledModel::Run(signature_index, inputs, outputs)</c>.</summary>
    public void Run(int signatureIndex, IReadOnlyList<TensorBuffer> inputs, IReadOnlyList<TensorBuffer> outputs) =>
        RunCore(signatureIndex, inputs, outputs, async: false);

    private void RunCore(int signatureIndex, IReadOnlyList<TensorBuffer> inputs, IReadOnlyList<TensorBuffer> outputs, bool async)
    {
        var r = Runner(signatureIndex);
        // LiteRtCompiledModelT::Run's profiler events: buffer registration, then (after the invoke) the buffer sync.
        var profiler = _profiler;
        uint eventHandle = uint.MaxValue;
        if (profiler is { IsProfiling: true })
        {
            profiler.SetCurrentEventSource(ProfiledEventSource.LiteRt);
            eventHandle = profiler.BeginEvent("LiteRT::Run[buffer registration]", LiteRT.Runtime.Profiling.ProfileEventType.Default, 0, 0);
        }
        if (inputs.Count != r.InputCount)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, $"Expected {r.InputCount} inputs, got {inputs.Count}.");
        if (outputs.Count != r.OutputCount)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, $"Expected {r.OutputCount} outputs, got {outputs.Count}.");
        // Automatic shape detection for input tensors (LiteRtCompiledModelT::RegisterBuffer): an input buffer whose
        // layout differs from a dynamic input's shape resizes it; any other mismatch is an error.
        for (int i = 0; i < inputs.Count; i++)
        {
            var t = r.InputTensor(i);
            var bufferShape = inputs[i].TensorType.Layout.Dimensions;
            if (InputTensorNeedsResize(t, bufferShape)) AutoResizeInput(r, i, bufferShape);
            else if (!t.Dims.AsSpan().SequenceEqual(bufferShape))
                throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Input tensor shape mismatch");
        }
        AllocateIfNeeded();
        long startTicks = Stopwatch.GetTimestamp();
        // Bind buffers (no-op when they are already bound from the previous Run).
        bool rebound = false;
        bool anyDeviceOutput = false;
        for (int i = 0; i < inputs.Count; i++)
        {
            rebound |= Bind(r, r.InputTensorIndex(i), inputs[i], isInput: true);
            BindDevice(r, r.InputTensorIndex(i), inputs[i], isInput: true);
        }
        for (int i = 0; i < outputs.Count; i++)
        {
            rebound |= Bind(r, r.OutputTensorIndex(i), outputs[i], isInput: false);
            anyDeviceOutput |= BindDevice(r, r.OutputTensorIndex(i), outputs[i], isInput: false);
        }
        r.AllowBufferHandleOutput = anyDeviceOutput;
        if (profiler is { IsProfiling: true } && eventHandle != uint.MaxValue)
        {
            profiler.SetCurrentEventSource(ProfiledEventSource.LiteRt);
            profiler.EndEvent(eventHandle);
        }
        if (rebound) Check(r.AllocateTensors(), "AllocateTensors");
        if (_staging.Count > 0)
            foreach (var key in _staging.Keys.ToList())
                if (key.Item1 == r.Subgraph && _bound.TryGetValue(key, out var p) && p == (_staging[key].Ptr, long.MaxValue)) MoveToStaging(key.Item1, key.Item2);
        // CPU consumers wait for the producers of their input buffers. (Indexed loops: foreach over an
        // IReadOnlyList boxes its enumerator, and Run must not allocate.)
        for (int i = 0; i < inputs.Count; i++)
            if (inputs[i].HasEvent) inputs[i].GetEvent().Wait();
        for (int i = 0; i < inputs.Count; i++)
        {
            var t = r.InputTensor(i);
            if (inputs[i].Size < t.Bytes)
                throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, $"Input buffer {i} is too small ({inputs[i].Size} < {t.Bytes}).");
            if (inputs[i].ClMemory != 0)
            {
                // Device-bound inputs are read by the GPU partition; others are copied to the tensor.
                if (!_deviceBound.ContainsKey(r.InputTensorIndex(i)) && t.Bytes > 0) inputs[i].Read(t.AsBytes());
                continue;
            }
            if (t.Bytes > 0 && t.Data != inputs[i].Pointer) Buffer.MemoryCopy(inputs[i].Pointer, t.Data, t.Bytes, t.Bytes);
        }
        profiler?.TriggerHook(ProfilerHookType.RuntimeStart);
        try
        {
            Check(r.Invoke(), "Invoke");
        }
        finally
        {
            profiler?.TriggerHook(ProfilerHookType.RuntimeStop);
        }
        if (profiler is { IsProfiling: true })
        {
            profiler.SetCurrentEventSource(ProfiledEventSource.LiteRt);
            eventHandle = profiler.BeginEvent("LiteRT::Run[Buffer sync]", LiteRT.Runtime.Profiling.ProfileEventType.Default, 0, 0);
        }
        for (int i = 0; i < outputs.Count; i++)
        {
            var t = r.OutputTensor(i);
            if (outputs[i].Size < t.Bytes)
                throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, $"Output buffer {i} is too small ({outputs[i].Size} < {t.Bytes}).");
            if (outputs[i].ClMemory != 0)
            {
                if (!_deviceBound.ContainsKey(r.OutputTensorIndex(i)) && t.Bytes > 0) outputs[i].Write<byte>(t.AsBytes());
            }
            else if (t.Bytes > 0 && t.Data != outputs[i].Pointer) Buffer.MemoryCopy(t.Data, outputs[i].Pointer, outputs[i].Size, t.Bytes);
            if (!outputs[i].TensorType.Layout.Equals(new Layout(t.Dims))) outputs[i].Reshape(TypeOf(t));
        }
        // A synchronous run waits on events attached to the outputs (LiteRtCompiledModelT::Run).
        if (!async)
            for (int i = 0; i < outputs.Count; i++)
                if (outputs[i].HasEvent) outputs[i].GetEvent().Wait();
        if (profiler is { IsProfiling: true } && eventHandle != uint.MaxValue)
        {
            profiler.SetCurrentEventSource(ProfiledEventSource.LiteRt);
            profiler.EndEvent(eventHandle);
        }
        LastInferenceDurationNanoseconds = (long)(Stopwatch.GetElapsedTime(startTicks).TotalMilliseconds * 1e6);
    }

    public void Run(IReadOnlyList<TensorBuffer> inputs, IReadOnlyList<TensorBuffer> outputs) => Run(0, inputs, outputs);

    // A separate method: a lambda capturing RunCore's locals would allocate its closure on every Run.
    private void AutoResizeInput(SignatureRunner r, int inputIndex, ReadOnlySpan<int> shape)
    {
        foreach (var key in _bound.Keys.Where(k => k.Item1 == r.Subgraph).ToList()) MoveToStaging(key.Item1, key.Item2);
        if (r.Subgraph.ResizeInputTensor(r.InputTensorIndex(inputIndex), shape) == TfLiteStatus.Ok) _needsAllocate = true;
        else _errors.Clear(); // upstream logs "Automatic resize failed" and goes on
    }

    /// <summary>
    /// Port of <c>LiteRtCompiledModelT::InputTensorNeedsResize</c>: false when the shapes match (or either is empty),
    /// true when the input has dynamic dimensions the new shape is compatible with; throws otherwise.
    /// </summary>
    private static bool InputTensorNeedsResize(TfLiteTensor tensor, ReadOnlySpan<int> newShape)
    {
        var current = tensor.Dims;
        if (current.Length == 0 || newShape.IsEmpty) return false;
        if (newShape.SequenceEqual(current)) return false;
        string name = tensor.Name ?? "<unnamed>";
        if (tensor.DimsSignature is not { Length: > 0 } signature)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, $"Cannot auto-resize tensor {name}: no dims_signature exists");
        if (Array.IndexOf(signature, -1) < 0)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, $"Cannot auto-resize tensor {name}: no dynamic dimensions found");
        if (signature.Length != newShape.Length)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument,
                $"Cannot auto-resize tensor {name}: rank mismatch (current: {signature.Length}, new: {newShape.Length})");
        for (int i = 0; i < signature.Length; i++)
        {
            if (signature[i] != -1)
            {
                if (signature[i] != newShape[i])
                    throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument,
                        $"Cannot auto-resize tensor {name}: static dimension mismatch at index {i} (current: {signature[i]}, new: {newShape[i]})");
            }
            else if (newShape[i] < 0)
                throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument,
                    $"Cannot auto-resize tensor {name}: invalid dimension size {newShape[i]} at index {i}");
        }
        return true;
    }

    /// <summary>
    /// Port of <c>CompiledModel::RunAsync</c>. On the CPU the model runs synchronously (after waiting for the
    /// input buffers' events); the return value is upstream's <c>async</c> out-parameter: true when an output
    /// buffer carries an event the caller must wait on.
    /// </summary>
    public bool RunAsync(int signatureIndex, IReadOnlyList<TensorBuffer> inputs, IReadOnlyList<TensorBuffer> outputs)
    {
        RunCore(signatureIndex, inputs, outputs, async: true);
        bool async = false;
        foreach (var b in outputs) async |= b.HasEvent;
        return async;
    }

    public bool RunAsync(IReadOnlyList<TensorBuffer> inputs, IReadOnlyList<TensorBuffer> outputs) => RunAsync(0, inputs, outputs);

    // ------------------------------------------------------------------ buffer requirements

    /// <summary>
    /// Port of <c>CompiledModel::GetInputBufferRequirements</c>. CPU tensors accept host memory of the tensor's
    /// size with the default 64-byte alignment and no strides (LiteRtCompiledModelT::GetTensorBufferRequirements).
    /// </summary>
    public TensorBufferRequirements GetInputBufferRequirements(int signatureIndex, int inputIndex) =>
        Requirements(Runner(signatureIndex).InputTensor(inputIndex));

    public TensorBufferRequirements GetInputBufferRequirements(int signatureIndex, string inputName) =>
        GetInputBufferRequirements(signatureIndex, FindInputIndex(signatureIndex, inputName));

    /// <summary>Port of <c>CompiledModel::GetInputBufferRequirements(signature_key, input_name)</c>.</summary>
    public TensorBufferRequirements GetInputBufferRequirements(string signatureKey, string inputName) =>
        GetInputBufferRequirements(_model.GetSignatureIndex(signatureKey), inputName);

    public TensorBufferRequirements GetInputBufferRequirements(int inputIndex) => GetInputBufferRequirements(0, inputIndex);

    public TensorBufferRequirements GetInputBufferRequirements(string inputName) => GetInputBufferRequirements(0, inputName);

    /// <summary>Port of <c>CompiledModel::GetOutputBufferRequirements</c>.</summary>
    public TensorBufferRequirements GetOutputBufferRequirements(int signatureIndex, int outputIndex) =>
        Requirements(Runner(signatureIndex).OutputTensor(outputIndex));

    public TensorBufferRequirements GetOutputBufferRequirements(int signatureIndex, string outputName) =>
        GetOutputBufferRequirements(signatureIndex, FindOutputIndex(signatureIndex, outputName));

    /// <summary>Port of <c>CompiledModel::GetOutputBufferRequirements(signature_name, output_name)</c>.</summary>
    public TensorBufferRequirements GetOutputBufferRequirements(string signatureKey, string outputName) =>
        GetOutputBufferRequirements(_model.GetSignatureIndex(signatureKey), outputName);

    public TensorBufferRequirements GetOutputBufferRequirements(int outputIndex) => GetOutputBufferRequirements(0, outputIndex);

    public TensorBufferRequirements GetOutputBufferRequirements(string outputName) => GetOutputBufferRequirements(0, outputName);

    /// <summary>
    /// Host memory; with the GPU accelerator, float32 tensors also accept OpenCL buffers (bound on the device when the
    /// GPU partition reads / writes the tensor, copied otherwise). Host memory stays first, so default buffers are host
    /// buffers.
    /// </summary>
    private TensorBufferRequirements Requirements(TfLiteTensor t) =>
        _gpu != null && t.Type == TfLiteType.Float32
            ? TensorBufferRequirements.Create([TensorBufferType.HostMemory, TensorBufferType.OpenClBuffer], t.Bytes)
            : TensorBufferRequirements.Create([TensorBufferType.HostMemory], t.Bytes);

    /// <summary>Port of <c>CompiledModel::FindInputIndex</c>: the index of the model signature's input named
    /// <paramref name="inputName"/> (the model's signatures list the subgraph's inputs in order, like the runner's
    /// indices).</summary>
    private int FindInputIndex(int signatureIndex, string inputName) =>
        IndexOf(ModelSignature(signatureIndex).InputNames, inputName, "input");

    /// <summary>Port of <c>CompiledModel::FindOutputIndex</c>.</summary>
    private int FindOutputIndex(int signatureIndex, string outputName) =>
        IndexOf(ModelSignature(signatureIndex).OutputNames, outputName, "output");

    private Signature ModelSignature(int signatureIndex) =>
        (uint)signatureIndex < (uint)_model.NumSignatures ? _model.GetSignature(signatureIndex)
            : throw new LiteRtException(LiteRtStatus.ErrorIndexOOB, $"Signature index {signatureIndex} out of range.");

    private static int IndexOf(IReadOnlyList<string> names, string name, string what)
    {
        for (int i = 0; i < names.Count; i++) if (names[i] == name) return i;
        throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Failed to find {what}: {name}");
    }

    public void Run(string signatureKey, IReadOnlyList<TensorBuffer> inputs, IReadOnlyList<TensorBuffer> outputs) =>
        Run(_model.GetSignatureIndex(signatureKey), inputs, outputs);

    /// <summary>Port of the name-keyed <c>Run(signature_key, input_map, output_map)</c>.</summary>
    public void Run(string signatureKey, IReadOnlyDictionary<string, TensorBuffer> inputs, IReadOnlyDictionary<string, TensorBuffer> outputs)
    {
        int si = _model.GetSignatureIndex(signatureKey);
        var r = Runner(si);
        var signature = _model.GetSignature(si);
        // Port note: the ordered lists are cached per signature so a decode loop's Run does not allocate; they are
        // cleared afterwards so the model does not keep the caller's buffers alive.
        _namedRunLists ??= new (TensorBuffer[], TensorBuffer[])[_model.NumSignatures];
        ref var lists = ref _namedRunLists[si];
        if (lists.Item1 == null)
            lists = (new TensorBuffer[r.InputCount], new TensorBuffer[r.OutputCount]);
        var (ins, outs) = lists;
        try
        {
            for (int i = 0; i < ins.Length; i++)
                ins[i] = inputs.TryGetValue(signature.InputNames[i], out var b) ? b
                    : throw new LiteRtException(LiteRtStatus.ErrorMissingInputTensor, $"Missing input '{signature.InputNames[i]}'.");
            for (int i = 0; i < outs.Length; i++)
                outs[i] = outputs.TryGetValue(signature.OutputNames[i], out var b) ? b
                    : throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, $"Missing output '{signature.OutputNames[i]}'.");
            Run(si, ins, outs);
        }
        finally
        {
            Array.Clear(ins);
            Array.Clear(outs);
        }
    }

    private (TensorBuffer[], TensorBuffer[])[]? _namedRunLists;

    /// <summary>
    /// Makes <paramref name="buffer"/> the tensor's storage when possible (zero-copy). Returns true when
    /// a binding changed (AllocateTensors must then re-validate the custom allocations).
    /// </summary>
    private bool Bind(SignatureRunner r, int tensorIndex, TensorBuffer buffer, bool isInput)
    {
        var sg = r.Subgraph;
        var t = sg.Tensor(tensorIndex);
        var key = (sg, tensorIndex);
        bool known = _bound.ContainsKey(key);
        bool bindable = (t.AllocationType == TfLiteAllocationType.ArenaRw || (known && t.AllocationType == TfLiteAllocationType.Custom))
                        && !t.IsVariable
                        && (isInput ? !sg.Outputs.Contains(tensorIndex) : !sg.Inputs.Contains(tensorIndex))
                        && buffer.ClMemory == 0 && (nint)buffer.Pointer % 64 == 0 && buffer.Size >= t.Bytes;
        if (bindable)
        {
            if (known && _bound[key] == ((nint)buffer.Pointer, buffer.Size)) return false;
            Check(sg.SetCustomAllocationForTensor(tensorIndex, buffer.Pointer, buffer.Size), "SetCustomAllocationForTensor");
            _bound[key] = ((nint)buffer.Pointer, buffer.Size);
            return true;
        }
        if (!known) return false; // stays in the arena; data is copied
        return MoveToStaging(sg, tensorIndex);
    }

    /// <summary>
    /// Binds an OpenCL tensor buffer to a float32 tensor of the primary subgraph that only the GPU partition reads
    /// (input) or that the GPU partition produces (output), through a GPU-delegate buffer handle: the partition then
    /// reads / writes the device buffer directly. Any other buffer clears a previous device binding. Returns true when
    /// the tensor is device-bound after the call.
    /// </summary>
    private bool BindDevice(SignatureRunner r, int tensorIndex, TensorBuffer buffer, bool isInput)
    {
        var sg = r.Subgraph;
        bool wanted = buffer.ClMemory != 0 && _gpu != null && ReferenceEquals(buffer.ClEnvironment, _gpu.Environment)
                      && ReferenceEquals(sg, _interpreter.PrimarySubgraph) && sg.Tensor(tensorIndex).Type == TfLiteType.Float32
                      && buffer.Size >= sg.Tensor(tensorIndex).Bytes && (isInput ? OnlyGpuReads(sg, tensorIndex) : GpuProduces(sg, tensorIndex));
        bool bound = _deviceBound.TryGetValue(tensorIndex, out var cur);
        if (wanted && bound && cur == buffer.ClMemory) return true;
        if (bound)
        {
            Check(_interpreter.SetBufferHandle(tensorIndex, TfLiteConstants.NullBufferHandle, _gpu!), "SetBufferHandle");
            sg.Tensor(tensorIndex).DataIsStale = false;
            _deviceBound.Remove(tensorIndex);
        }
        if (!wanted) return false;
        int handle = _gpu!.RegisterBuffer(buffer.ClMemory, buffer.Size);
        Check(_interpreter.SetBufferHandle(tensorIndex, handle, _gpu), "SetBufferHandle");
        _deviceBound[tensorIndex] = buffer.ClMemory;
        return true;
    }

    private bool OnlyGpuReads(Subgraph sg, int tensorIndex)
    {
        bool any = false;
        foreach (int n in sg.ExecutionPlan)
        {
            var node = sg.NodeAndRegistration(n).node;
            if (Array.IndexOf(node.Inputs, tensorIndex) < 0) continue;
            if (node.Delegate != _gpu) return false;
            any = true;
        }
        return any && !sg.Outputs.Contains(tensorIndex);
    }

    private bool GpuProduces(Subgraph sg, int tensorIndex)
    {
        foreach (int n in sg.ExecutionPlan)
        {
            var node = sg.NodeAndRegistration(n).node;
            if (Array.IndexOf(node.Outputs, tensorIndex) >= 0) return node.Delegate == _gpu;
        }
        return false;
    }

    /// <summary>
    /// Points a previously bound tensor at model-owned memory (its old buffer may be gone). Staging is
    /// registered with an unbounded size and grown to the tensor size before every use.
    /// </summary>
    private bool MoveToStaging(Subgraph sg, int tensorIndex)
    {
        var key = (sg, tensorIndex);
        long need = Math.Max(sg.Tensor(tensorIndex).Bytes, 64);
        _staging.TryGetValue(key, out var st);
        if (st.Ptr == 0 || st.Capacity < need)
        {
            if (st.Ptr != 0) System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)st.Ptr);
            st = ((nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)need, 64), need);
            _staging[key] = st;
        }
        if (_bound.TryGetValue(key, out var cur) && cur == (st.Ptr, long.MaxValue)) return false;
        Check(sg.SetCustomAllocationForTensor(tensorIndex, (byte*)st.Ptr, long.MaxValue), "SetCustomAllocationForTensor");
        _bound[key] = (st.Ptr, long.MaxValue);
        return true;
    }

    public bool IsFullyAccelerated() => true;

    public void Dispose()
    {
        _profiler?.TriggerHook(ProfilerHookType.StopAndProcess);
        _interpreter.Dispose();
        _gpu?.Dispose();
        _externalWeights?.Dispose();
        foreach (var p in _staging.Values) if (p.Ptr != 0) System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)p.Ptr);
        _staging.Clear();
    }
}
