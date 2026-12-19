// Port of litert/cc/litert_tensor_buffer.h (host-memory buffer types).
using System.Runtime.InteropServices;

namespace LiteRT;

/// <summary>Port of <c>litert::TensorBufferType</c> (values of <c>LiteRtTensorBufferType</c>). The CPU runtime
/// creates and accepts host memory only; the other types exist for API parity (GPU / NPU phases).</summary>
public enum TensorBufferType
{
    Unknown = 0,
    HostMemory = 1,
    Ahwb = 2,
    Ion = 3,
    DmaBuf = 4,
    FastRpc = 5,
    GlBuffer = 6,
    GlTexture = 7,
    OpenClBuffer = 10,
    OpenClBufferFp16 = 11,
    OpenClTexture = 12,
    OpenClTextureFp16 = 13,
    OpenClBufferPacked = 14,
    OpenClImageBuffer = 15,
    OpenClImageBufferFp16 = 16,
    WebGpuBuffer = 20,
    WebGpuBufferFp16 = 21,
    WebGpuTexture = 22,
    WebGpuTextureFp16 = 23,
    WebGpuImageBuffer = 24,
    WebGpuImageBufferFp16 = 25,
    WebGpuBufferPacked = 26,
    MetalBuffer = 30,
    MetalBufferFp16 = 31,
    MetalTexture = 32,
    MetalTextureFp16 = 33,
    MetalBufferPacked = 34,
    VulkanBuffer = 40,
    VulkanBufferFp16 = 41,
    VulkanTexture = 42,
    VulkanTextureFp16 = 43,
    VulkanImageBuffer = 44,
    VulkanImageBufferFp16 = 45,
    VulkanBufferPacked = 46,
    UserCustomBuffer = 100,
    UserCustomBufferEnd = 199,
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

    private Event? _event;

    /// <summary>Port of <c>TensorBuffer::HasEvent</c>.</summary>
    public bool HasEvent => _event != null;

    /// <summary>Port of <c>TensorBuffer::GetEvent</c>.</summary>
    public Event GetEvent() => _event ?? throw new LiteRtException(LiteRtStatus.ErrorRuntimeFailure, "Tensor buffer has no event.");

    /// <summary>Port of <c>TensorBuffer::SetEvent</c>: the buffer takes ownership of the event.</summary>
    public void SetEvent(Event e)
    {
        if (!ReferenceEquals(_event, e)) _event?.Dispose();
        _event = e;
    }

    /// <summary>Port of <c>TensorBuffer::ClearEvent</c>.</summary>
    public void ClearEvent()
    {
        _event?.Dispose();
        _event = null;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        ClearEvent();
        if (_owned && _data != null) NativeMemory.AlignedFree(_data);
        _data = null;
    }
}
