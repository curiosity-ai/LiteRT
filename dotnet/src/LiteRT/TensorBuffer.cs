// Port of litert/cc/litert_tensor_buffer.h (host-memory buffer types).
using System.Runtime.InteropServices;

namespace LiteRT;

/// <summary>Port of <c>litert::TensorBufferType</c> (host memory types only for now).</summary>
public enum TensorBufferType
{
    Unknown = 0,
    HostMemory = 1,
}

/// <summary>
/// Port of <c>litert::TensorBuffer</c>: a typed buffer bound to model inputs/outputs.
/// Managed buffers own 64-byte aligned unmanaged memory.
/// </summary>
public sealed unsafe class TensorBuffer : IDisposable
{
    private byte* _data;
    private readonly bool _owned;
    private int _disposed;

    private TensorBuffer(RankedTensorType type, byte* data, long size, bool owned)
    {
        TensorType = type;
        _data = data;
        Size = size;
        _owned = owned;
    }

    public RankedTensorType TensorType { get; private set; }
    public TensorBufferType BufferType => TensorBufferType.HostMemory;
    public long Size { get; private set; }
    public long PackedSize => TensorType.Bytes;

    /// <summary>Port of <c>TensorBuffer::CreateManagedHostMemory</c>.</summary>
    public static TensorBuffer CreateManaged(RankedTensorType type, long? bufferSize = null)
    {
        long size = bufferSize ?? type.Bytes;
        byte* p = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(size, 1), 64);
        new Span<byte>(p, checked((int)size)).Clear();
        return new TensorBuffer(type, p, size, true);
    }

    /// <summary>Port of <c>TensorBuffer::CreateFromHostMemory</c>. The caller keeps the memory alive.</summary>
    public static TensorBuffer CreateFromHostMemory(RankedTensorType type, void* hostMemory, long size) =>
        new(type, (byte*)hostMemory, size, false);

    internal byte* Pointer => _data;

    /// <summary>Port of <c>TensorBuffer::Lock</c>: a view over the buffer contents.</summary>
    public Span<byte> AsBytes() => new(_data, checked((int)Size));

    public Span<T> AsSpan<T>() where T : unmanaged => MemoryMarshal.Cast<byte, T>(AsBytes());

    /// <summary>Port of <c>TensorBuffer::Write&lt;T&gt;</c>.</summary>
    public void Write<T>(ReadOnlySpan<T> data) where T : unmanaged
    {
        var bytes = MemoryMarshal.AsBytes(data);
        if (bytes.Length > Size)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, $"Data ({bytes.Length} bytes) larger than buffer ({Size} bytes).");
        bytes.CopyTo(AsBytes());
    }

    /// <summary>Port of <c>TensorBuffer::Read&lt;T&gt;</c>.</summary>
    public void Read<T>(Span<T> data) where T : unmanaged
    {
        var dst = MemoryMarshal.AsBytes(data);
        AsBytes()[..Math.Min(dst.Length, (int)Size)].CopyTo(dst);
    }

    public T[] ToArray<T>() where T : unmanaged => AsSpan<T>().ToArray();

    internal void Reshape(RankedTensorType type)
    {
        if (type.Bytes > Size) throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Buffer too small for new shape.");
        TensorType = type;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        if (_owned && _data != null) NativeMemory.AlignedFree(_data);
        _data = null;
    }
}
