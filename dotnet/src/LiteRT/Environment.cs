// Port of litert/cc/litert_environment.h.
namespace LiteRT;

/// <summary>Port of <c>litert::Environment</c>: process-level runtime state shared by compiled models.</summary>
public sealed class Environment : IDisposable
{
    private Environment() { }

    public static Environment Create() => new();

    private HardwareAccelerator? _supported;

    /// <summary>Accelerators available: CPU, and GPU when an OpenCL GPU device is present.</summary>
    public HardwareAccelerator SupportedAccelerators => _supported ??= DetectAccelerators();

    private static HardwareAccelerator DetectAccelerators()
    {
        var a = HardwareAccelerator.Cpu;
        using var gpu = LiteRT.Gpu.Cl.GpuEnvironment.TryCreate();
        if (gpu != null) a |= HardwareAccelerator.Gpu;
        return a;
    }

    public void Dispose() { }
}
