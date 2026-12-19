// Port of litert/cc/litert_options.h and litert/cc/options/litert_cpu_options.h.
namespace LiteRT;

/// <summary>Port of <c>litert::CpuOptions</c>.</summary>
public sealed class CpuOptions
{
    /// <summary>Number of threads; -1 lets the runtime choose (all logical cores).</summary>
    public int NumThreads { get; set; } = -1;
}

/// <summary>Port of <c>litert::Options</c>.</summary>
public sealed class Options
{
    public HardwareAccelerator HardwareAccelerators { get; set; } = HardwareAccelerator.Cpu;
    public CpuOptions Cpu { get; } = new();

    public static Options Create() => new();

    private readonly List<CustomOpKernel> _customOps = [];

    /// <summary>Port of <c>Options::AddCustomOpKernel</c>.</summary>
    public void AddCustomOpKernel(CustomOpKernel kernel) => _customOps.Add(kernel);

    internal IReadOnlyList<CustomOpKernel> CustomOpKernels => _customOps;
}
