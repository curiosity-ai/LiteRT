// Port of litert/cc/litert_environment.h.
namespace LiteRT;

/// <summary>Port of <c>litert::Environment</c>: process-level runtime state shared by compiled models.</summary>
public sealed class Environment : IDisposable
{
    private Environment() { }

    public static Environment Create() => new();

    /// <summary>Accelerators available in this build (CPU only until the GPU phase lands).</summary>
    public HardwareAccelerator SupportedAccelerators => HardwareAccelerator.Cpu;

    public void Dispose() { }
}
