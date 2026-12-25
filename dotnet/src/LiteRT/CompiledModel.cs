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
    private bool _needsAllocate = true;
    // Per (subgraph, tensor index): the memory currently bound as a custom allocation.
    private readonly Dictionary<(Subgraph, int), (nint Ptr, long Bytes)> _bound = [];
    private readonly Dictionary<(Subgraph, int), (nint Ptr, long Capacity)> _staging = [];
    private readonly ExternalWeightLoader? _externalWeights;

    private readonly LiteRT.Gpu.GpuDelegate? _gpu;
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
        // "Add" mode shape specializations. They are resolved here because they depend on the magic numbers of the
        // model, which ReplaceMagicNumbersIfAny replaces. Port note: upstream first rejects models compiled for NPU
        // (dispatch ops), which the port cannot load anyway, and new signatures that are not selected
        // (RuntimeOptions::SetSelectedSignatures, not ported).
        List<SubgraphWithSpecializedShapes>? specializations = null;
        if (options.Compiler.HasShapeSpecializations)
        {
            MagicNumberConfigs? configs = env.FindOption(EnvironmentOptions.Tag.MagicNumberConfigs, out var configsOption)
                ? configsOption as MagicNumberConfigs : null;
            specializations = ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, configs, options.Compiler.ShapeSpecializations);
            if (specializations.Count == 0) specializations = null;
        }
        // Port of InitializeModel's ReplaceMagicNumbersIfAny: the magic numbers of the environment's configs are
        // replaced in the model's flatbuffer before the interpreter is built from it.
        MagicNumberUtils.ReplaceMagicNumbersIfAny(env, model);
        try
        {
            var resolver = new BuiltinOpResolver();
            foreach (var k in options.CustomOpKernels)
                resolver.AddCustom(k.OpName, CustomOpDispatcher.Create(k), k.OpVersion, k.OpVersion);
            var builder = new InterpreterBuilder(model.FlatBuffer, resolver, _errors).SetNumThreads(options.Cpu.NumThreads);
            if (specializations != null) builder.SetSubgraphSpecializations(specializations.Select(sp => sp.Subgraph));
            _interpreter = builder.Build();
            _interpreter.ApplyOptions(new InterpreterOptions { ExactRequantization = options.Cpu.ExactRequantization });
            // Constants stored in external weight files are bound before the first AllocateTensors.
            try
            {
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
        for (int i = 0; i < model.NumSignatures; i++)
        {
            var sig = model.GetSignature(i);
            _runners[i] = _interpreter.GetSignatureRunner(sig.Key == Model.DefaultSignatureKey ? null : sig.Key)
                          ?? throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Signature '{sig.Key}' not found.");
        }
        AllocateIfNeeded();
    }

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
        var gpu = shared != null
            ? new LiteRT.Gpu.GpuDelegate(new LiteRT.Gpu.GpuDelegateOptions { AllowNonGpuDevices = o.AllowNonGpuDevices }, shared)
            : new LiteRT.Gpu.GpuDelegate(new LiteRT.Gpu.GpuDelegateOptions { AllowNonGpuDevices = o.AllowNonGpuDevices });
        if (failure == null)
        {
            var s = _interpreter.ModifyGraphWithDelegate(gpu);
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

    /// <summary>Whether the GPU accelerator runs part of the model, and how many of its nodes.</summary>
    public bool IsGpuAccelerated => _gpu != null;
    public int GpuDelegatedNodeCount => _gpu?.DelegatedNodes.Count ?? 0;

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
        foreach (var r in _runners.DistinctBy(r => r.Subgraph)) Check(r.AllocateTensors(), "AllocateTensors");
        _needsAllocate = false;
    }

    private static RankedTensorType TypeOf(TfLiteTensor t) => new((ElementType)t.Type, new Layout((int[])t.Dims.Clone()));

    private SignatureRunner Runner(int signatureIndex) =>
        (uint)signatureIndex < (uint)_runners.Length ? _runners[signatureIndex]
            : throw new LiteRtException(LiteRtStatus.ErrorIndexOOB, $"Signature index {signatureIndex} out of range.");

    public RankedTensorType GetInputTensorType(int signatureIndex, int inputIndex) => TypeOf(Runner(signatureIndex).InputTensor(inputIndex));
    public RankedTensorType GetOutputTensorType(int signatureIndex, int outputIndex) => TypeOf(Runner(signatureIndex).OutputTensor(outputIndex));

    public RankedTensorType GetInputTensorType(string inputName, int signatureIndex = 0) => TypeOf(NamedInput(signatureIndex, inputName));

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

    private TfLiteTensor NamedInput(string signatureKey, string inputName) => NamedInput(_model.GetSignatureIndex(signatureKey), inputName);

    private TfLiteTensor NamedOutput(string signatureKey, string outputName) => NamedOutput(_model.GetSignatureIndex(signatureKey), outputName);

    /// <summary>The input named <paramref name="inputName"/> by the model's signature (CompiledModel::GetInputTensorType
    /// by name: the signature names first, then the graph tensor names).</summary>
    private TfLiteTensor NamedInput(int signatureIndex, string inputName)
    {
        var r = Runner(signatureIndex);
        var names = ModelSignature(signatureIndex).InputNames;
        for (int i = 0; i < names.Count; i++) if (names[i] == inputName) return r.InputTensor(i);
        for (int i = 0; i < r.InputCount; i++) if (r.InputTensor(i).Name == inputName) return r.InputTensor(i);
        throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Input '{inputName}' not found in signature '{r.SignatureKey}'.");
    }

    private TfLiteTensor NamedOutput(int signatureIndex, string outputName)
    {
        var r = Runner(signatureIndex);
        var names = ModelSignature(signatureIndex).OutputNames;
        for (int i = 0; i < names.Count; i++) if (names[i] == outputName) return r.OutputTensor(i);
        for (int i = 0; i < r.OutputCount; i++) if (r.OutputTensor(i).Name == outputName) return r.OutputTensor(i);
        throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Output '{outputName}' not found in signature '{r.SignatureKey}'.");
    }

    /// <summary>Port of <c>CompiledModel::GetInputTensorType(signature_key, input_name)</c>.</summary>
    public RankedTensorType GetInputTensorType(string signatureKey, string inputName)
    {
        AllocateIfNeeded();
        return TypeOf(NamedInput(signatureKey, inputName));
    }

    /// <summary>Port of <c>CompiledModel::GetOutputTensorType(signature_key, output_name)</c>.</summary>
    public RankedTensorType GetOutputTensorType(string signatureKey, string outputName)
    {
        AllocateIfNeeded();
        return TypeOf(NamedOutput(signatureKey, outputName));
    }

    /// <summary>Port of <c>CompiledModel::CreateInputBuffer(signature_key, input_name)</c>.</summary>
    public TensorBuffer CreateInputBuffer(string signatureKey, string inputName) => TensorBuffer.CreateManaged(GetInputTensorType(signatureKey, inputName));

    /// <summary>Port of <c>CompiledModel::CreateOutputBuffer(signature_key, output_name)</c>.</summary>
    public TensorBuffer CreateOutputBuffer(string signatureKey, string outputName) => TensorBuffer.CreateManaged(GetOutputTensorType(signatureKey, outputName));

    public TensorBuffer[] CreateInputBuffers(string signatureKey) => CreateInputBuffers(_model.GetSignatureIndex(signatureKey));
    public TensorBuffer[] CreateOutputBuffers(string signatureKey) => CreateOutputBuffers(_model.GetSignatureIndex(signatureKey));

    /// <summary>Port of <c>CompiledModel::ResizeInputTensor</c>.</summary>
    public void ResizeInputTensor(int signatureIndex, int inputIndex, ReadOnlySpan<int> dims)
    {
        var r = Runner(signatureIndex);
        if ((uint)inputIndex >= (uint)r.InputCount) throw new LiteRtException(LiteRtStatus.ErrorIndexOOB, "Input index out of range");
        // Bound buffers may be too small for the new shapes: park them in (unbounded) staging memory
        // until the next Run binds buffers of the right size.
        foreach (var key in _bound.Keys.Where(k => k.Item1 == r.Subgraph).ToList()) MoveToStaging(key.Item1, key.Item2);
        Check(r.Subgraph.ResizeInputTensor(r.InputTensorIndex(inputIndex), dims), "ResizeInputTensor");
        _needsAllocate = true;
    }

    public void ResizeInputTensor(int inputIndex, ReadOnlySpan<int> dims) => ResizeInputTensor(0, inputIndex, dims);

    /// <summary>Port of <c>CompiledModel::Run(signature_index, inputs, outputs)</c>.</summary>
    public void Run(int signatureIndex, IReadOnlyList<TensorBuffer> inputs, IReadOnlyList<TensorBuffer> outputs) =>
        RunCore(signatureIndex, inputs, outputs, async: false);

    private void RunCore(int signatureIndex, IReadOnlyList<TensorBuffer> inputs, IReadOnlyList<TensorBuffer> outputs, bool async)
    {
        var r = Runner(signatureIndex);
        if (inputs.Count != r.InputCount)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, $"Expected {r.InputCount} inputs, got {inputs.Count}.");
        if (outputs.Count != r.OutputCount)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, $"Expected {r.OutputCount} outputs, got {outputs.Count}.");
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
        Check(r.Invoke(), "Invoke");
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
        LastInferenceDurationNanoseconds = (long)(Stopwatch.GetElapsedTime(startTicks).TotalMilliseconds * 1e6);
    }

    public void Run(IReadOnlyList<TensorBuffer> inputs, IReadOnlyList<TensorBuffer> outputs) => Run(0, inputs, outputs);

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
        throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"No {what} named '{name}'.");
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
        _interpreter.Dispose();
        _gpu?.Dispose();
        _externalWeights?.Dispose();
        foreach (var p in _staging.Values) if (p.Ptr != 0) System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)p.Ptr);
        _staging.Clear();
    }
}
