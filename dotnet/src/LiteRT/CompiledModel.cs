// Port of litert/cc/litert_compiled_model.h / litert/runtime/compiled_model.cc (CPU path).
// Port note: buffers are copied into / out of the interpreter's arena on Run. Upstream binds
// host buffers zero-copy via custom tensor allocations; tracked in to-do.md.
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

    private CompiledModel(Model model, Options options)
    {
        _model = model;
        if ((options.HardwareAccelerators & HardwareAccelerator.Cpu) == 0 && options.HardwareAccelerators != HardwareAccelerator.None)
            throw new LiteRtException(LiteRtStatus.ErrorUnsupported, $"Accelerator {options.HardwareAccelerators} is not available yet; only CPU is supported.");
        try
        {
            _interpreter = new InterpreterBuilder(model.FlatBuffer, new BuiltinOpResolver(), _errors)
                .SetNumThreads(options.Cpu.NumThreads).Build();
        }
        catch (TfLiteException e)
        {
            throw new LiteRtException(LiteRtStatus.ErrorRuntimeFailure, e.Message + Details());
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

    /// <summary>Port of <c>CompiledModel::Create</c>.</summary>
    public static CompiledModel Create(Environment env, Model model, Options? options = null) =>
        new(model, options ?? Options.Create());

    public static CompiledModel Create(Environment env, Model model, HardwareAccelerator accelerators)
    {
        var o = Options.Create();
        o.HardwareAccelerators = accelerators;
        return new CompiledModel(model, o);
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

    public RankedTensorType GetInputTensorType(string inputName, int signatureIndex = 0) =>
        TypeOf(Runner(signatureIndex).InputTensor(inputName) ?? throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Input '{inputName}' not found."));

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

    public TensorBuffer[] CreateInputBuffers(string signatureKey) => CreateInputBuffers(_model.GetSignatureIndex(signatureKey));
    public TensorBuffer[] CreateOutputBuffers(string signatureKey) => CreateOutputBuffers(_model.GetSignatureIndex(signatureKey));

    /// <summary>Port of <c>CompiledModel::ResizeInputTensor</c>.</summary>
    public void ResizeInputTensor(int signatureIndex, int inputIndex, ReadOnlySpan<int> dims)
    {
        var r = Runner(signatureIndex);
        var name = r.InputNames[inputIndex];
        Check(r.ResizeInputTensor(name, dims), "ResizeInputTensor");
        _needsAllocate = true;
    }

    public void ResizeInputTensor(int inputIndex, ReadOnlySpan<int> dims) => ResizeInputTensor(0, inputIndex, dims);

    /// <summary>Port of <c>CompiledModel::Run(signature_index, inputs, outputs)</c>.</summary>
    public void Run(int signatureIndex, IReadOnlyList<TensorBuffer> inputs, IReadOnlyList<TensorBuffer> outputs)
    {
        var r = Runner(signatureIndex);
        if (inputs.Count != r.InputCount)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, $"Expected {r.InputCount} inputs, got {inputs.Count}.");
        if (outputs.Count != r.OutputCount)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, $"Expected {r.OutputCount} outputs, got {outputs.Count}.");
        AllocateIfNeeded();
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < inputs.Count; i++)
        {
            var t = r.InputTensor(i);
            if (inputs[i].Size < t.Bytes)
                throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, $"Input buffer {i} is too small ({inputs[i].Size} < {t.Bytes}).");
            if (t.Bytes > 0) Buffer.MemoryCopy(inputs[i].Pointer, t.Data, t.Bytes, t.Bytes);
        }
        Check(r.Invoke(), "Invoke");
        for (int i = 0; i < outputs.Count; i++)
        {
            var t = r.OutputTensor(i);
            if (outputs[i].Size < t.Bytes)
                throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, $"Output buffer {i} is too small ({outputs[i].Size} < {t.Bytes}).");
            if (t.Bytes > 0) Buffer.MemoryCopy(t.Data, outputs[i].Pointer, outputs[i].Size, t.Bytes);
            if (!outputs[i].TensorType.Layout.Equals(new Layout(t.Dims))) outputs[i].Reshape(TypeOf(t));
        }
        LastInferenceDurationNanoseconds = (long)(sw.Elapsed.TotalMilliseconds * 1e6);
    }

    public void Run(IReadOnlyList<TensorBuffer> inputs, IReadOnlyList<TensorBuffer> outputs) => Run(0, inputs, outputs);

    public void Run(string signatureKey, IReadOnlyList<TensorBuffer> inputs, IReadOnlyList<TensorBuffer> outputs) =>
        Run(_model.GetSignatureIndex(signatureKey), inputs, outputs);

    /// <summary>Port of the name-keyed <c>Run(signature_key, input_map, output_map)</c>.</summary>
    public void Run(string signatureKey, IReadOnlyDictionary<string, TensorBuffer> inputs, IReadOnlyDictionary<string, TensorBuffer> outputs)
    {
        int si = _model.GetSignatureIndex(signatureKey);
        var r = Runner(si);
        var ins = r.InputNames.Select(n => inputs.TryGetValue(n, out var b) ? b
            : throw new LiteRtException(LiteRtStatus.ErrorMissingInputTensor, $"Missing input '{n}'.")).ToList();
        var outs = r.OutputNames.Select(n => outputs.TryGetValue(n, out var b) ? b
            : throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, $"Missing output '{n}'.")).ToList();
        Run(si, ins, outs);
    }

    public bool IsFullyAccelerated() => true;

    public void Dispose() => _interpreter.Dispose();
}
