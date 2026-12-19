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

    private LiteRT.Gpu.Cl.GpuEnvironment? _gpu;
    private readonly object _gpuLock = new();

    /// <summary>
    /// The OpenCL environment shared by this environment's OpenCL tensor buffers and GPU-accelerated compiled models
    /// (upstream: the GPU environment held by LiteRtEnvironment). Created on first use.
    /// </summary>
    internal LiteRT.Gpu.Cl.GpuEnvironment GetGpuEnvironment(bool allowNonGpuDevices = false)
    {
        lock (_gpuLock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_gpu == null && !LiteRT.Gpu.Cl.GpuEnvironment.IsOpenClAvailable) throw new LiteRT.Gpu.Cl.GpuException("OpenCL is not available.");
            return _gpu ??= LiteRT.Gpu.Cl.GpuEnvironment.Create(allowNonGpuDevices);
        }
    }

    internal bool HasGpuEnvironment => _gpu != null;

    private bool _disposed;

    public void Dispose()
    {
        lock (_gpuLock)
        {
            _disposed = true;
            _gpu?.Dispose();
            _gpu = null;
        }
    }
}
