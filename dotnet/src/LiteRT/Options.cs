// Port of litert/cc/litert_options.h, litert/cc/options/litert_cpu_options.h and litert_gpu_options.h;
// ScopedWeightSection / ScopedWeightSource from litert/cc/internal/scoped_weight_source.h.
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
}

/// <summary>Port of <c>litert::GpuOptions</c> (the options the port's OpenCL accelerator reads).</summary>
public sealed class GpuOptions
{
    /// <summary>Upstream <c>GpuOptions::Precision</c>.</summary>
    public enum PrecisionType { Default = 0, Fp16 = 1, Fp32 = 2, Fp16WithFp32Accum = 3 }

    /// <summary>Upstream <c>GpuOptions::BufferStorageType</c>.</summary>
    public enum StorageType { Default = 0, Buffer = 1, Texture2D = 2 }

    /// <summary>
    /// Calculation precision. Port note: the port's kernels compute in fp32 for every setting (fp16 storage and
    /// arithmetic are not implemented yet), which is upstream's <c>Fp32</c> behavior.
    /// </summary>
    public PrecisionType Precision { get; set; }

    /// <summary>Tensor storage. Port note: only buffers are implemented; <c>Texture2D</c> is rejected.</summary>
    public StorageType BufferStorageType { get; set; }

    /// <summary>Port extension: use a non-GPU OpenCL device (e.g. pocl) when no GPU is present.</summary>
    public bool AllowNonGpuDevices { get; set; }
}

/// <summary>
/// Port of <c>litert::CompilerOptions</c> (litert/cc/options/litert_compiler_options.h): the "Add" mode shape
/// specializations. Port note: upstream serializes the options to TOML (<c>shape_specializations</c> entries
/// "source@new@input@d0:d1:...") and CompiledModel parses them back; the port keeps the entries. The other compiler
/// options (partition / dummy-weight / input-shape refinements for compiler plugins) are not ported.
/// </summary>
public sealed class CompilerOptions
{
    private readonly List<ShapeSpecializationEntry> _shapeSpecializations = [];

    internal IReadOnlyList<ShapeSpecializationEntry> ShapeSpecializations => _shapeSpecializations;

    /// <summary>Port of <c>HasShapeSpecializations</c>.</summary>
    public bool HasShapeSpecializations => _shapeSpecializations.Count > 0;

    private static bool HasInvalidTomlChars(string s) => s.AsSpan().IndexOfAny("\"'\\\n\r") >= 0;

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

/// <summary>Port of <c>litert::Options</c>.</summary>
public sealed class Options
{
    public HardwareAccelerator HardwareAccelerators { get; set; } = HardwareAccelerator.Cpu;
    public CpuOptions Cpu { get; } = new();
    public GpuOptions Gpu { get; } = new();
    /// <summary>Port of <c>Options::GetCompilerOptions</c>.</summary>
    public CompilerOptions Compiler { get; } = new();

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
