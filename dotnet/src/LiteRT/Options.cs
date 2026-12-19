// Port of litert/cc/litert_options.h, litert/cc/options/litert_cpu_options.h and litert_gpu_options.h.
namespace LiteRT;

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

/// <summary>Port of <c>litert::Options</c>.</summary>
public sealed class Options
{
    public HardwareAccelerator HardwareAccelerators { get; set; } = HardwareAccelerator.Cpu;
    public CpuOptions Cpu { get; } = new();
    public GpuOptions Gpu { get; } = new();

    public static Options Create() => new();

    private readonly List<CustomOpKernel> _customOps = [];

    /// <summary>Port of <c>Options::AddCustomOpKernel</c>.</summary>
    public void AddCustomOpKernel(CustomOpKernel kernel) => _customOps.Add(kernel);

    internal IReadOnlyList<CustomOpKernel> CustomOpKernels => _customOps;
}
