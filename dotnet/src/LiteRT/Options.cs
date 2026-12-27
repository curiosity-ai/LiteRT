// Port of litert/cc/litert_options.h, litert/cc/options/litert_cpu_options.h, litert_gpu_options.h,
// litert_compiler_options.h and litert_runtime_options.h (with the checks of litert/c/options/litert_compiler_options.cc
// and litert_runtime_options.cc); ScopedWeightSection / ScopedWeightSource from litert/cc/internal/scoped_weight_source.h.
using Microsoft.Win32.SafeHandles;

namespace LiteRT;

/// <summary>
/// Port of <c>litert::ScopedWeightSection</c>: a contiguous region inside a scoped file that backs a single external
/// buffer group.
/// </summary>
public readonly record struct ScopedWeightSection(ulong Offset, ulong Length);

/// <summary>Port of <c>litert::ScopedWeightSource</c>: a file handle and the group sections sliced from it.</summary>
internal sealed class ScopedWeightSource(SafeFileHandle file, Dictionary<string, ScopedWeightSection> sections)
{
    public SafeFileHandle File { get; } = file;
    public Dictionary<string, ScopedWeightSection> Sections { get; } = sections;
    public bool Empty => Sections.Count == 0;
}

/// <summary>Port of <c>litert::CpuOptions</c>.</summary>
public sealed class CpuOptions
{
    /// <summary>Number of threads; -1 lets the runtime choose (all logical cores).</summary>
    public int NumThreads { get; set; } = -1;

    /// <summary>
    /// Port note (no upstream option): true requantizes int8 convolution / fully-connected outputs bit-exactly like
    /// upstream's builtin kernels; false (default) uses XNNPACK's faster fp32 requantization, which upstream's
    /// default CPU path uses (see <c>LiteRT.Runtime.InterpreterOptions.ExactRequantization</c>).
    /// </summary>
    public bool ExactRequantization { get; set; } = LiteRT.Runtime.CpuBackendContext.DefaultExactRequantization;

    private uint? _xnnPackFlags;

    /// <summary>
    /// Port of <c>CpuOptions::SetXNNPackFlags</c>: the XNNPACK delegate flags (<see cref="LiteRT.Runtime.XnnPackFlags"/>)
    /// replacing the delegate's defaults (<see cref="LiteRT.Runtime.XnnPackFlags.Default"/>: QS8 | QU8), so add to those
    /// as LiteRT-LM does. The default mode follows them where the port reproduces them: DYNAMIC_FULLY_CONNECTED (a float
    /// FULLY_CONNECTED with runtime weights runs XNNPACK's arithmetic instead of the builtin kernel's), FORCE_FP16 on
    /// x86-64 and Arm64 with FEAT_FP16 (the float32 operators run XNNPACK's f16 subgraph) and the flags without numeric
    /// effect. CompiledModel creation fails with <see cref="LiteRtStatus.ErrorUnsupported"/> for the others where they
    /// matter (FORCE_FP16 with float32 operators upstream's delegate fails on or the port does not cover, QS8 / QU8
    /// cleared with such tensors, ...;
    /// <see cref="LiteRT.Runtime.XnnPackFlagsSupport.Check"/>).
    /// </summary>
    public void SetXNNPackFlags(uint flags) => _xnnPackFlags = flags;

    /// <summary>Port of <c>CpuOptions::GetXNNPackFlags</c>: the flags set, 0 when none were.</summary>
    public uint GetXNNPackFlags() => _xnnPackFlags ?? 0;

    internal uint? XnnPackFlags => _xnnPackFlags;
}

/// <summary>Port of <c>litert::GpuOptions</c> (the options the port's OpenCL accelerator reads).</summary>
public sealed class GpuOptions
{
    /// <summary>Upstream <c>GpuOptions::Precision</c>.</summary>
    public enum PrecisionType { Default = 0, Fp16 = 1, Fp32 = 2, Fp16WithFp32Accum = 3 }

    /// <summary>Upstream <c>GpuOptions::BufferStorageType</c>.</summary>
    public enum StorageType { Default = 0, Buffer = 1, Texture2D = 2 }

    /// <summary>
    /// Calculation precision: Fp16 stores and computes in half (F16), Fp16WithFp32Accum stores in half and accumulates
    /// convolutions / fully connected / depthwise / transposed convolutions / matmuls in float (F32_F16), Fp32 and
    /// Default compute in float. Devices without cl_khr_fp16 run Fp16 settings in float. Port note: see
    /// <c>CompiledModel.GpuDelegateOptionsFor</c> for the mapping onto the OpenCL delegate (upstream: ML Drift).
    /// </summary>
    public PrecisionType Precision { get; set; }

    /// <summary>Tensor storage. Port note: only buffers are implemented; <c>Texture2D</c> is rejected.</summary>
    public StorageType BufferStorageType { get; set; }

    /// <summary>Port extension: use a non-GPU OpenCL device (e.g. pocl) when no GPU is present.</summary>
    public bool AllowNonGpuDevices { get; set; }
}

/// <summary>Port of <c>LiteRtCompilerOptionsPartitionStrategy</c>.</summary>
public enum CompilerPartitionStrategy
{
    /// <summary>The naive cutting algorithm.</summary>
    Default = 0,
    /// <summary>Weakly connected components (experimental).</summary>
    WeaklyConnected = 1,
    /// <summary>Groups selected ops across independent branches without introducing cycles.</summary>
    Acyclic = 2,
}

/// <summary>
/// Port of <c>litert::CompilerOptions</c> (litert/cc/options/litert_compiler_options.h, the checks of
/// litert/c/options/litert_compiler_options.cc). Port note: upstream serializes the options to TOML and the runtime
/// parses them back; the port keeps the values: the input-shape refinements as upstream's encoded entries
/// ("signature@d0:d1:...", "signature@name@d0:d1:..."), the shape specializations parsed.
/// </summary>
/// <remarks>Only the "Add" mode shape specializations take effect in the port. The partition options and the
/// input-shape refinements are read by compiler plugins (NPU JIT / apply_plugin) only, which the port does not have;
/// like upstream with a CPU / GPU accelerator set, they are ignored.</remarks>
public sealed class CompilerOptions
{
    private readonly List<ShapeSpecializationEntry> _shapeSpecializations = [];
    private readonly List<string> _positionalInputShapes = [];
    private readonly List<string> _tensorInputShapes = [];
    private readonly List<string> _signatureInputShapes = [];
    private CompilerPartitionStrategy? _partitionStrategy;
    private bool? _dummyOption;
    private ulong? _maxPartitions;
    private bool? _rejectPartialCompilation;

    /// <summary>Port of <c>CompilerOptions::Create</c>.</summary>
    public static CompilerOptions Create() => new();

    internal IReadOnlyList<ShapeSpecializationEntry> ShapeSpecializations => _shapeSpecializations;

    /// <summary>Upstream <c>positional_input_shapes</c> entries, "signature@d0:d1:...".</summary>
    internal IReadOnlyList<string> PositionalInputShapes => _positionalInputShapes;

    /// <summary>Upstream <c>tensor_input_shapes</c> entries, "signature@tensor_name@d0:d1:...".</summary>
    internal IReadOnlyList<string> TensorInputShapes => _tensorInputShapes;

    /// <summary>Upstream <c>signature_input_shapes</c> entries, "signature@input_name@d0:d1:...".</summary>
    internal IReadOnlyList<string> SignatureInputShapes => _signatureInputShapes;

    /// <summary>Port of <c>HasShapeSpecializations</c>.</summary>
    public bool HasShapeSpecializations => _shapeSpecializations.Count > 0;

    private static bool HasInvalidTomlChars(string s) => s.AsSpan().IndexOfAny("\"'\\\n\r") >= 0;

    private static LiteRtException InvalidArgument() => new(LiteRtStatus.ErrorInvalidArgument, "Invalid argument");

    private static LiteRtException NotFound() => new(LiteRtStatus.ErrorNotFound, "Not found");

    // Upstream FormatDims: "d0:d1:..." (empty for a 0-D scalar).
    private static string FormatDims(ReadOnlySpan<int> dims)
    {
        var sb = new System.Text.StringBuilder();
        for (int i = 0; i < dims.Length; i++)
        {
            if (i > 0) sb.Append(':');
            sb.Append(dims[i].ToString(System.Globalization.CultureInfo.InvariantCulture));
        }
        return sb.ToString();
    }

    /// <summary>Port of <c>SetPartitionStrategy</c>: one of the defined strategies.</summary>
    public void SetPartitionStrategy(CompilerPartitionStrategy partitionStrategy)
    {
        if (partitionStrategy is not (CompilerPartitionStrategy.Default or CompilerPartitionStrategy.WeaklyConnected or CompilerPartitionStrategy.Acyclic))
            throw InvalidArgument();
        _partitionStrategy = partitionStrategy;
    }

    /// <summary>Port of <c>GetPartitionStrategy</c>: <see cref="LiteRtStatus.ErrorNotFound"/> when not set.</summary>
    public CompilerPartitionStrategy GetPartitionStrategy() => _partitionStrategy ?? throw NotFound();

    /// <summary>Port of <c>SetDummyOption</c> (for testing).</summary>
    public void SetDummyOption(bool dummyOption) => _dummyOption = dummyOption;

    /// <summary>Port of <c>GetDummyOption</c>: <see cref="LiteRtStatus.ErrorNotFound"/> when not set.</summary>
    public bool GetDummyOption() => _dummyOption ?? throw NotFound();

    /// <summary>Port of <c>SetMaxPartitions</c>: the maximum number of partitions allowed.</summary>
    public void SetMaxPartitions(ulong maxPartitions) => _maxPartitions = maxPartitions;

    /// <summary>Port of <c>GetMaxPartitions</c>: <see cref="LiteRtStatus.ErrorNotFound"/> when not set.</summary>
    public ulong GetMaxPartitions() => _maxPartitions ?? throw NotFound();

    /// <summary>Port of <c>SetRejectPartialCompilation</c>: when true, compiler-plugin partitioning fails if any op in
    /// a partitioned subgraph is not selected by the plugin.</summary>
    public void SetRejectPartialCompilation(bool rejectPartialCompilation) => _rejectPartialCompilation = rejectPartialCompilation;

    /// <summary>Port of <c>GetRejectPartialCompilation</c>: <see cref="LiteRtStatus.ErrorNotFound"/> when not set.</summary>
    public bool GetRejectPartialCompilation() => _rejectPartialCompilation ?? throw NotFound();

    /// <summary>Port of <c>AddPositionalInputShape(dims)</c>: a positional input shape override of the default
    /// signature. Call once per input, in input order. Each dimension is &gt; 0, or -1 to stay dynamic; an empty span is
    /// a 0-D scalar.</summary>
    public void AddPositionalInputShape(ReadOnlySpan<int> dims) => AddPositionalInputShape("", dims);

    /// <summary>Port of <c>AddPositionalInputShape(signature_key, dims)</c> (<c>LrtAddCompilerOptionsPositionalInputShape</c>):
    /// an empty <paramref name="signatureKey"/> targets the default (first) signature, or the main subgraph.</summary>
    public void AddPositionalInputShape(string signatureKey, ReadOnlySpan<int> dims)
    {
        string sig = signatureKey ?? "";
        if (HasInvalidTomlChars(sig) || sig.Contains('@')) throw InvalidArgument();
        _positionalInputShapes.Add(sig + "@" + FormatDims(dims));
    }

    /// <summary>Port of <c>AddTensorInputShape(tensor_name, dims)</c>: an override addressed by internal tensor name in
    /// the default signature. For one input, the last call wins.</summary>
    public void AddTensorInputShape(string tensorName, ReadOnlySpan<int> dims) => AddTensorInputShape("", tensorName, dims);

    /// <summary>Port of <c>AddTensorInputShape(signature_key, tensor_name, dims)</c>
    /// (<c>LrtAddCompilerOptionsTensorInputShape</c>).</summary>
    public void AddTensorInputShape(string signatureKey, string tensorName, ReadOnlySpan<int> dims) =>
        _tensorInputShapes.Add(NamedInputShapeEntry(signatureKey, tensorName, dims));

    /// <summary>Port of <c>AddSignatureInputShape(input_name, dims)</c>: an override addressed by signature input name in
    /// the default signature.</summary>
    public void AddSignatureInputShape(string inputName, ReadOnlySpan<int> dims) => AddSignatureInputShape("", inputName, dims);

    /// <summary>Port of <c>AddSignatureInputShape(signature_key, input_name, dims)</c>
    /// (<c>LrtAddCompilerOptionsSignatureInputShape</c>): call once per signature to refine several signatures.</summary>
    public void AddSignatureInputShape(string signatureKey, string inputName, ReadOnlySpan<int> dims) =>
        _signatureInputShapes.Add(NamedInputShapeEntry(signatureKey, inputName, dims));

    private static string NamedInputShapeEntry(string signatureKey, string name, ReadOnlySpan<int> dims)
    {
        if (string.IsNullOrEmpty(name)) throw InvalidArgument();
        string sig = signatureKey ?? "";
        if (HasInvalidTomlChars(sig) || sig.Contains('@') || HasInvalidTomlChars(name)) throw InvalidArgument();
        return sig + "@" + name + "@" + FormatDims(dims);
    }

    /// <summary>
    /// Port of <c>AddShapeSpecializationInputShape</c> (<c>LrtAddCompilerOptionsShapeSpecializationInputShape</c>): the
    /// new signature <paramref name="newSignatureKey"/>, a copy of <paramref name="sourceSignatureKey"/> (empty: the
    /// first signature) with input <paramref name="inputName"/> fixed to <paramref name="dims"/> (all &gt; 0). Call once
    /// per input to fix; inputs not listed keep their shape.
    /// </summary>
    public void AddShapeSpecializationInputShape(string sourceSignatureKey, string newSignatureKey, string inputName, ReadOnlySpan<int> dims)
    {
        string src = sourceSignatureKey ?? "";
        if (string.IsNullOrEmpty(newSignatureKey) || string.IsNullOrEmpty(inputName) || HasInvalidTomlChars(src) || src.Contains('@') ||
            HasInvalidTomlChars(newSignatureKey) || newSignatureKey.Contains('@') || HasInvalidTomlChars(inputName))
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Invalid shape specialization.");
        foreach (int d in dims)
            if (d <= 0) throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Invalid shape specialization.");
        _shapeSpecializations.Add(new ShapeSpecializationEntry(src, newSignatureKey, inputName, dims.ToArray()));
    }

    /// <summary>Port of <c>AddShapeSpecialization</c>: several inputs of one specialization at once (added one at a
    /// time: after a failure, the inputs before the failing one may already have been added).</summary>
    public void AddShapeSpecialization(string sourceSignatureKey, string newSignatureKey, IReadOnlyList<(string Name, int[] Dims)> inputShapes)
    {
        if (inputShapes.Count == 0)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "A shape specialization needs at least one input");
        foreach (var (name, dims) in inputShapes) AddShapeSpecializationInputShape(sourceSignatureKey, newSignatureKey, name, dims);
    }
}

/// <summary>Port of <c>LiteRtErrorReporterMode</c>.</summary>
public enum ErrorReporterMode
{
    /// <summary>No error reporting.</summary>
    None = 0,
    /// <summary>The stderr error reporter.</summary>
    Stderr = 1,
    /// <summary>A buffer error reporter that collects errors for later retrieval.</summary>
    Buffer = 2,
}

/// <summary>
/// Port of <c>litert::RuntimeOptions</c> (litert/cc/options/litert_runtime_options.h, the checks of
/// litert/c/options/litert_runtime_options.cc). Port note: upstream serializes the options to TOML and CompiledModel
/// parses them back; the port keeps the values.
/// </summary>
public sealed class RuntimeOptions
{
    private bool? _enableProfiling;
    private ErrorReporterMode? _errorReporterMode;
    private bool? _compressQuantizationZeroPoints;
    private bool? _disableDelegateClustering;
    private string[] _selectedSignatureKeys = [];

    /// <summary>Port of <c>RuntimeOptions::Create</c>.</summary>
    public static RuntimeOptions Create() => new();

    private static LiteRtException NotFound() => new(LiteRtStatus.ErrorNotFound, "Not found");

    /// <summary>Port of <c>SetEnableProfiling</c>.</summary>
    /// <remarks>A CompiledModel created with it owns a <see cref="Profiler"/> (upstream's GetOrCreateProfiler, 512 Ki
    /// events) attached to its interpreter: <see cref="CompiledModel.GetProfiler"/>.</remarks>
    public void SetEnableProfiling(bool enableProfiling) => _enableProfiling = enableProfiling;

    /// <summary>Port of <c>GetEnableProfiling</c>: <see cref="LiteRtStatus.ErrorNotFound"/> when not set.</summary>
    public bool GetEnableProfiling() => _enableProfiling ?? throw NotFound();

    /// <summary>Port of <c>SetErrorReporterMode</c>.</summary>
    /// <remarks>Port note: the port always collects the interpreter's errors and puts them in the exception that
    /// reports a failure; the value is kept but has no effect.</remarks>
    public void SetErrorReporterMode(ErrorReporterMode errorReporterMode) => _errorReporterMode = errorReporterMode;

    /// <summary>Port of <c>GetErrorReporterMode</c>: <see cref="LiteRtStatus.ErrorNotFound"/> when not set.</summary>
    public ErrorReporterMode GetErrorReporterMode() => _errorReporterMode ?? throw NotFound();

    /// <summary>Port of <c>SetCompressQuantizationZeroPoints</c>: identical per-channel quantization zero points may be
    /// stored once.</summary>
    /// <remarks>A CompiledModel created with it builds its interpreter with
    /// <c>InterpreterOptions.CompressQuantizationZeroPoints</c> (compiled_model.cc).</remarks>
    public void SetCompressQuantizationZeroPoints(bool compressZeroPoints) => _compressQuantizationZeroPoints = compressZeroPoints;

    /// <summary>Port of <c>GetCompressQuantizationZeroPoints</c>: <see cref="LiteRtStatus.ErrorNotFound"/> when not set.</summary>
    public bool GetCompressQuantizationZeroPoints() => _compressQuantizationZeroPoints ?? throw NotFound();

    /// <summary>Port of <c>SetDisableDelegateClustering</c>: delegates (the GPU accelerator) partition the graph
    /// without clustering independent nodes.</summary>
    public void SetDisableDelegateClustering(bool disableDelegateClustering) => _disableDelegateClustering = disableDelegateClustering;

    /// <summary>Port of <c>GetDisableDelegateClustering</c>: <see cref="LiteRtStatus.ErrorNotFound"/> when not set.</summary>
    public bool GetDisableDelegateClustering() => _disableDelegateClustering ?? throw NotFound();

    /// <summary>
    /// Port of <c>SetSelectedSignatures</c> (<c>LrtSetRuntimeOptionsSelectedSignatures</c>): the signature keys
    /// identifying the root subgraphs that the compiled model prepares for execution. Must be non-empty, and each key
    /// must be non-empty and unique. The keys are copied. A compiled model created with them rejects every other
    /// signature (<see cref="LiteRtStatus.ErrorNotFound"/>) and does not allocate or prepare its subgraph.
    /// </summary>
    public void SetSelectedSignatures(IEnumerable<string> signatureKeys)
    {
        ArgumentNullException.ThrowIfNull(signatureKeys);
        var keys = signatureKeys.ToArray();
        if (keys.Length == 0) throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Invalid argument");
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var key in keys)
            if (string.IsNullOrEmpty(key) || !seen.Add(key)) throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Invalid argument");
        _selectedSignatureKeys = keys;
    }

    /// <summary>Upstream <c>selected_signature_keys</c>: empty when no signature was selected.</summary>
    internal IReadOnlyList<string> SelectedSignatureKeys => _selectedSignatureKeys;

    internal bool? DisableDelegateClustering => _disableDelegateClustering;
    internal bool? CompressQuantizationZeroPoints => _compressQuantizationZeroPoints;
    internal bool? EnableProfiling => _enableProfiling;
}

/// <summary>Port of <c>litert::Options</c>.</summary>
public sealed class Options
{
    public HardwareAccelerator HardwareAccelerators { get; set; } = HardwareAccelerator.Cpu;
    public CpuOptions Cpu { get; } = new();
    public GpuOptions Gpu { get; } = new();
    /// <summary>Port of <c>Options::GetCompilerOptions</c>.</summary>
    public CompilerOptions Compiler { get; } = new();
    /// <summary>Port of <c>Options::GetRuntimeOptions</c>.</summary>
    public RuntimeOptions Runtime { get; } = new();

    public static Options Create() => new();

    private readonly List<CustomOpKernel> _customOps = [];

    /// <summary>Port of <c>Options::AddCustomOpKernel</c>.</summary>
    public void AddCustomOpKernel(CustomOpKernel kernel) => _customOps.Add(kernel);

    internal IReadOnlyList<CustomOpKernel> CustomOpKernels => _customOps;

    /// <summary>
    /// Port of <c>Options::SetWeightInMemoryMap</c>: client-owned in-memory weights, group name → contiguous bytes,
    /// for the model's external buffer groups. They are looked up before the scoped file and the group's file path.
    /// </summary>
    /// <remarks>Port note: the map and its memory must stay unchanged while compiled models created with these options
    /// live (upstream keeps a pointer to the client's map); the memory is pinned for the compiled model's lifetime.</remarks>
    public void SetWeightInMemoryMap(IReadOnlyDictionary<string, ReadOnlyMemory<byte>>? map) => WeightInMemoryMap = map;

    internal IReadOnlyDictionary<string, ReadOnlyMemory<byte>>? WeightInMemoryMap { get; private set; }

    /// <summary>
    /// Port of <c>Options::SetExternalWeightScopedFile</c>: registers a file that contains external buffer groups, and
    /// the section (offset, length) of each group in it.
    /// </summary>
    /// <remarks>Port note: upstream moves its <c>ScopedFile</c> into the options; the port takes the file's handle and
    /// does not own it. The handle must stay open until <see cref="CompiledModel.Create(Environment, Model, Options?)"/>
    /// has mapped the sections; the compiled model's mappings stay valid after the handle is closed.</remarks>
    public void SetExternalWeightScopedFile(SafeFileHandle scopedFile, IReadOnlyDictionary<string, ScopedWeightSection> sections)
    {
        if (scopedFile is null || scopedFile.IsInvalid || scopedFile.IsClosed)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Scoped file handle must be valid");
        if (sections.Count == 0)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "At least one external buffer group must be provided");
        foreach (var (name, section) in sections)
            if (section.Length == 0)
                throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Section length must be positive for group " + name);
        ScopedWeightSource = new ScopedWeightSource(scopedFile, new Dictionary<string, ScopedWeightSection>(sections));
    }

    internal ScopedWeightSource? ScopedWeightSource { get; private set; }
}
