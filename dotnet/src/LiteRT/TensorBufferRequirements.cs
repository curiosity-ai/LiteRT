// Port of litert/cc/litert_tensor_buffer_requirements.h.
namespace LiteRT;

/// <summary>Port of <c>litert::TensorBufferRequirements</c>: the buffer types, size, strides and alignment a
/// compiled model accepts for one of its inputs or outputs.</summary>
public sealed class TensorBufferRequirements
{
    /// <summary><c>kHostMemoryBufferAlignment</c>.</summary>
    public const int HostMemoryBufferAlignment = 64;

    private readonly TensorBufferType[] _types;
    private readonly uint[] _strides;

    private TensorBufferRequirements(TensorBufferType[] types, long bufferSize, uint[] strides, long alignment)
    {
        _types = types;
        BufferSize = bufferSize;
        _strides = strides;
        Alignment = alignment;
    }

    /// <summary>Port of <c>TensorBufferRequirements::Create</c> (host-memory alignment).</summary>
    public static TensorBufferRequirements Create(ReadOnlySpan<TensorBufferType> bufferTypes, long bufferSize,
        ReadOnlySpan<uint> strides = default) =>
        CreateWithAlignment(bufferTypes, bufferSize, HostMemoryBufferAlignment, strides);

    /// <summary>Port of <c>TensorBufferRequirements::CreateWithAlignment</c>.</summary>
    public static TensorBufferRequirements CreateWithAlignment(ReadOnlySpan<TensorBufferType> bufferTypes, long bufferSize,
        long alignment, ReadOnlySpan<uint> strides = default)
    {
        if (bufferTypes.IsEmpty || alignment == 0 || (alignment & (alignment - 1)) != 0)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Invalid parameters to create TensorBufferRequirements");
        return new TensorBufferRequirements(bufferTypes.ToArray(), bufferSize, strides.ToArray(), alignment);
    }

    /// <summary>Port of <c>SupportedType(index)</c>.</summary>
    public TensorBufferType SupportedType(int index) =>
        index >= 0 && index < _types.Length ? _types[index]
            : throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Index out of bounds for supported types");

    public IReadOnlyList<TensorBufferType> SupportedTypes => _types;
    public long BufferSize { get; }
    /// <summary>Strides of the buffer (empty when not specified).</summary>
    public ReadOnlySpan<uint> Strides => _strides;
    public long Alignment { get; }

    /// <summary>Port of <c>Join</c>: common buffer types, the larger size and alignment; strides must match.</summary>
    public static TensorBufferRequirements Join(TensorBufferRequirements a, TensorBufferRequirements b)
    {
        if (!a._strides.AsSpan().SequenceEqual(b._strides))
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Can't join requirements due to incompatible strides");
        var types = new List<TensorBufferType>();
        foreach (var t1 in a._types)
            foreach (var t2 in b._types)
                if (t1 == t2) { types.Add(t1); break; }
        if (types.Count == 0)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument,
                "Can't join requirements due to incompatible supported tensor buffer types");
        return new TensorBufferRequirements([.. types], Math.Max(a.BufferSize, b.BufferSize), a._strides,
            Math.Max(a.Alignment, b.Alignment));
    }
}
