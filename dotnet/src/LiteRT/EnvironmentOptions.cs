// Port of litert/cc/litert_environment_options.h, the option tags of litert/c/litert_environment_options.h, and the
// magic number option structures (LiteRtMagicNumberConfig(s), LiteRtMagicNumberVerification(s)) with their C++
// helpers in litert/cc/options/litert_magic_number_options.h.
// Port notes: an option's value is a managed object (upstream: a LiteRtVariant / LiteRtAny holding a scalar, a string
// or a pointer). The magic number options hold a MagicNumberConfigs / MagicNumberVerifications object where upstream
// holds a pointer to the C structure; strings are .NET strings, so they need not outlive anything.
namespace LiteRT;

/// <summary>Port of <c>LiteRtMagicNumberConfig</c>: replace <see cref="MagicNumber"/> (a prime greater than 10) and its
/// multiples by <see cref="TargetNumber"/> (times the same factor) in the signatures whose key starts with
/// <see cref="SignaturePrefix"/> (every signature when null or empty).</summary>
public record struct MagicNumberConfig(long MagicNumber, long TargetNumber, string? SignaturePrefix);

/// <summary>Port of <c>LiteRtMagicNumberVerification</c>: after the magic numbers are replaced, signature
/// <see cref="Signature"/> must equal <see cref="TestSignature"/> in all aspects (number of tensors and ops, their
/// shapes and shape parameters), or, if <see cref="IsSuperset"/>, contain all ops of the test signature in the same
/// order with operands of the same shapes.</summary>
public record struct MagicNumberVerification(string Signature, string TestSignature, bool IsSuperset);

/// <summary>Port of <c>LiteRtMagicNumberConfigs</c>, the value of <see cref="EnvironmentOptions.Tag.MagicNumberConfigs"/>.
/// </summary>
public sealed class MagicNumberConfigs
{
    private readonly MagicNumberConfig[] _configs;

    public MagicNumberConfigs(IEnumerable<MagicNumberConfig> configs) => _configs = [.. configs];

    private MagicNumberConfigs(int count) => _configs = new MagicNumberConfig[count];

    /// <summary>Port of <c>litert::options::CreateMagicNumberConfigs</c>: room for <paramref name="numConfigs"/> configs,
    /// to be filled through <see cref="Configs"/>.</summary>
    public static MagicNumberConfigs Create(int numConfigs) =>
        numConfigs > 0 ? new MagicNumberConfigs(numConfigs)
            : throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Magic number configs allocation size overflow");

    /// <summary><c>num_configs</c>.</summary>
    public long NumConfigs => _configs.Length;

    /// <summary><c>configs</c>.</summary>
    public Span<MagicNumberConfig> Configs => _configs;
}

/// <summary>Port of <c>LiteRtMagicNumberVerifications</c>, the value of
/// <see cref="EnvironmentOptions.Tag.MagicNumberVerifications"/>.</summary>
public sealed class MagicNumberVerifications
{
    private readonly MagicNumberVerification[] _verifications;

    public MagicNumberVerifications(IEnumerable<MagicNumberVerification> verifications) => _verifications = [.. verifications];

    private MagicNumberVerifications(int count) => _verifications = new MagicNumberVerification[count];

    /// <summary>Port of <c>litert::options::CreateMagicNumberVerifications</c>.</summary>
    public static MagicNumberVerifications Create(int numVerifications) =>
        numVerifications > 0 ? new MagicNumberVerifications(numVerifications)
            : throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Magic number verifications allocation size overflow");

    /// <summary><c>num_verifications</c>.</summary>
    public long NumVerifications => _verifications.Length;

    /// <summary><c>verifications</c>.</summary>
    public Span<MagicNumberVerification> Verifications => _verifications;
}

/// <summary>Port of <c>litert::EnvironmentOptions</c>: the options a LiteRT <see cref="Environment"/> is created
/// with.</summary>
public sealed class EnvironmentOptions
{
    /// <summary>Port of <c>EnvironmentOptions::Tag</c> (values of <c>LiteRtEnvOptionTag</c>).</summary>
    public enum Tag
    {
        CompilerPluginLibraryDir = 0,
        DispatchLibraryDir = 1,
        OpenClDeviceId = 2,
        OpenClPlatformId = 3,
        OpenClContext = 4,
        OpenClCommandQueue = 5,
        EglDisplay = 6,
        EglContext = 7,
        WebGpuDevice = 8,
        WebGpuQueue = 9,
        MetalDevice = 10,
        MetalCommandQueue = 11,
        VulkanEnvironment = 12,
        CallbackOnGpuEnvDestroy = 14,
        CallbackUserDataOnGpuEnvDestroy = 15,
        /// <summary>A <see cref="LiteRT.MagicNumberConfigs"/>: the magic numbers that compiled models replace.</summary>
        MagicNumberConfigs = 16,
        /// <summary>A <see cref="LiteRT.MagicNumberVerifications"/>: signatures checked after the replacement.</summary>
        MagicNumberVerifications = 17,
        CompilerCacheDir = 18,
        WebGpuInstance = 19,
        WebGpuProcs = 20,
        RuntimeLibraryDir = 22,
        SystemRuntimeHandle = 23,
        /// <summary>Bitmask of <see cref="HardwareAccelerator"/>s to auto-register.</summary>
        AutoRegisterAccelerators = 24,
        MinLoggerSeverity = 25,
        CompilerCacheMaxConfigsPerModel = 26,
        CompilerCacheMaxTotalSize = 27,
        Context = 28,
        WebGpuFlushCallback = 29,
        SystemGpuAcceleratorHandle = 30,
        /// <summary><c>kLiteRtEnvOptionTagRuntimeAbiVersion</c>: set by the runtime, not by callers.</summary>
        RuntimeAbiVersion = 31,
        VulkanInstance = 32,
        VulkanPhysicalDevice = 33,
        VulkanDevice = 34,
        VulkanQueue = 35,
        VulkanQueueFamilyIndex = 36,
        MlDriftCustomOpRegistry = 37,
    }

    /// <summary>Port of <c>EnvironmentOptions::Option</c>.</summary>
    public readonly record struct Option(Tag Tag, object Value);

    private readonly List<Option> _options;

    public EnvironmentOptions(IEnumerable<Option> options) => _options = [.. options];

    public EnvironmentOptions() => _options = [];

    /// <summary>Port of <c>EnvironmentOptions::GetOptions</c>.</summary>
    public IReadOnlyList<Option> GetOptions() => _options;

    /// <summary>Port of <c>EnvironmentOptions::GetOption</c>: the value of the first option with
    /// <paramref name="tag"/>; throws <see cref="LiteRtStatus.ErrorNotFound"/> when there is none.</summary>
    public object GetOption(Tag tag) =>
        TryGetOption(tag, out var value) ? value
            : throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Option was not set for this environment: {tag}");

    /// <summary><see cref="GetOption"/> without the exception.</summary>
    public bool TryGetOption(Tag tag, [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out object? value)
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
}
