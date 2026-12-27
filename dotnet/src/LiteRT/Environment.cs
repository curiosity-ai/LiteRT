// Port of litert/cc/litert_environment.h and the options of litert/core/environment{,_options}.cc.
namespace LiteRT;

/// <summary>Port of <c>litert::Environment</c>: process-level runtime state shared by compiled models.</summary>
public sealed class Environment : IDisposable
{
    // LiteRtEnvironmentOptionsT: one value per tag, the first one set (SetOption without overwrite).
    private readonly List<EnvironmentOptions.Option> _options = [];

    private Environment() { }

    public static Environment Create() => new();

    /// <summary>Port of <c>Environment::Create(const EnvironmentOptions&amp;)</c>. Port note: the options are kept for
    /// <see cref="GetOptions"/> and read by the runtime where the port implements them (the magic number options, read
    /// by <see cref="CompiledModel.Create(Environment, Model, Options?)"/>); the NPU, dispatch, compiler cache and
    /// non-OpenCL GPU options have no effect.</summary>
    public static Environment Create(EnvironmentOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        var env = new Environment();
        foreach (var option in options.GetOptions())
        {
            if (option.Tag == EnvironmentOptions.Tag.RuntimeAbiVersion)
                throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "kLiteRtEnvOptionTagRuntimeAbiVersion cannot be set by caller.");
            ArgumentNullException.ThrowIfNull(option.Value);
            if (!env.FindOption(option.Tag, out _)) env._options.Add(option);
        }
        return env;
    }

    /// <summary>Port of <c>Environment::Create(Span&lt;const Option&gt;)</c>.</summary>
    public static Environment Create(IEnumerable<EnvironmentOptions.Option> options) => Create(new EnvironmentOptions(options));

    /// <summary>Port of <c>Environment::GetOptions</c>.</summary>
    public EnvironmentOptions GetOptions() => new(_options);

    /// <summary>Port of <c>LiteRtEnvironmentT::GetOption</c> (<c>FindOption</c>).</summary>
    internal bool FindOption(EnvironmentOptions.Tag tag, [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out object? value)
    {
        foreach (var option in _options)
        {
            if (option.Tag == tag)
            {
                value = option.Value;
                return true;
            }
        }
        value = null;
        return false;
    }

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
