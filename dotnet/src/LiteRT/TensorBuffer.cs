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
/// <remarks>Port note: upstream's <c>TensorBuffer</c> is a reference-counted handle of a <c>LiteRtTensorBuffer</c>;
/// here each <see cref="TensorBuffer"/> object is one handle and <see cref="Duplicate"/> makes another one of the same
/// underlying buffer (memory, tensor type, event). The memory is released when the last handle is disposed.</remarks>
public sealed unsafe class TensorBuffer : IDisposable
{
    /// <summary>The underlying buffer (<c>LiteRtTensorBufferT</c>), shared by the duplicated handles.</summary>
    private sealed class Core
    {
        public byte* Data;
        public bool Owned;
        public int RefCount = 1;
        public LiteRT.Gpu.Cl.ClBuffer? Cl;
        public LiteRT.Gpu.Cl.GpuEnvironment? ClEnv;
        public RankedTensorType TensorType;
        public long Size;
        public Event? Event;

        public void Release()
        {
            if (Interlocked.Decrement(ref RefCount) != 0) return;
            Event?.Dispose();
            Event = null;
            if (Owned && Data != null) NativeMemory.AlignedFree(Data);
            Data = null;
            Cl?.Dispose();
            Cl = null;
        }
    }

    private readonly Core _core;
    private int _disposed;

    private TensorBuffer(Core core) => _core = core;

    private TensorBuffer(RankedTensorType type, byte* data, long size, bool owned)
        : this(new Core { TensorType = type, Data = data, Size = size, Owned = owned })
    {
    }

    public RankedTensorType TensorType => _core.TensorType;
    public TensorBufferType BufferType => _core.Cl != null ? TensorBufferType.OpenClBuffer : TensorBufferType.HostMemory;

    /// <summary>
    /// Port of <c>TensorBuffer::Duplicate</c>: another handle of the same underlying buffer (same memory, tensor type
    /// and event). Disposing one handle leaves the others valid.
    /// </summary>
    public TensorBuffer Duplicate()
    {
        if (Volatile.Read(ref _disposed) != 0) throw new ObjectDisposedException(nameof(TensorBuffer));
        Interlocked.Increment(ref _core.RefCount);
        return new TensorBuffer(_core);
    }

    /// <summary>Port of <c>TensorBuffer::Get</c>: the underlying buffer, the same object for every duplicated handle
    /// (compare with <see cref="object.ReferenceEquals"/>).</summary>
    public object Get() => _core;

    /// <summary>
    /// Port of <c>TensorBuffer::CreateManaged(env, buffer_type, tensor_type, size)</c>: host memory, or an OpenCL
    /// buffer (<see cref="TensorBufferType.OpenClBuffer"/>) in the environment's OpenCL context holding the tensor's
    /// bytes in TfLite order. OpenCL buffers are accessed with <see cref="Write{T}"/> / <see cref="Read{T}"/>
    /// (upstream: Lock maps the buffer); bound to a GPU-accelerated compiled model they are read and written on the
    /// device.
    /// </summary>
    public static TensorBuffer CreateManaged(Environment env, TensorBufferType bufferType, RankedTensorType type, long? bufferSize = null)
    {
        switch (bufferType)
        {
            case TensorBufferType.HostMemory:
                return CreateManaged(type, bufferSize);
            case TensorBufferType.OpenClBuffer:
            {
                long size = bufferSize ?? type.Bytes;
                LiteRT.Gpu.Cl.GpuEnvironment gpu;
                try { gpu = env.GetGpuEnvironment(allowNonGpuDevices: true); }
                catch (LiteRT.Gpu.Cl.GpuException e) { throw new LiteRtException(LiteRtStatus.ErrorUnsupported, $"OpenCL is not available: {e.Message}"); }
                var b = new TensorBuffer(type, null, size, false);
                b._core.ClEnv = gpu;
                b._core.Cl = new LiteRT.Gpu.Cl.ClBuffer(gpu.Context, size);
                b.ClearDevice();
                return b;
            }
            default:
                throw new LiteRtException(LiteRtStatus.ErrorUnsupported, $"Tensor buffer type {bufferType} is not supported.");
        }
    }

    private void ClearDevice()
    {
        var zeros = new byte[checked((int)Size)];
        _core.Cl!.Write<byte>(_core.ClEnv!.Queue, zeros);
    }

    /// <summary>Port of <c>TensorBuffer::Clear</c>: sets every byte of the buffer to zero.</summary>
    public void Clear()
    {
        if (_core.Cl != null) ClearDevice();
        else AsBytes().Clear();
    }

    /// <summary>The OpenCL memory object of an OpenCL buffer (0 for host buffers).</summary>
    internal nint ClMemory => _core.Cl?.Handle ?? 0;
    internal LiteRT.Gpu.Cl.GpuEnvironment? ClEnvironment => _core.ClEnv;

    private void RequireHost(string what)
    {
        if (_core.Cl != null)
            throw new LiteRtException(LiteRtStatus.ErrorUnsupported, $"{what} needs host memory; use Read / Write on an OpenCL buffer.");
    }
    public long Size => _core.Size;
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

    internal byte* Pointer => _disposed != 0 ? null : _core.Data;

    /// <summary>Port of <c>TensorBuffer::Lock</c>: a view over the buffer contents.</summary>
    public Span<byte> AsBytes()
    {
        RequireHost("AsBytes");
        return new(Pointer, checked((int)Size));
    }

    public Span<T> AsSpan<T>() where T : unmanaged => MemoryMarshal.Cast<byte, T>(AsBytes());

    /// <summary>Port of <c>TensorBuffer::Write&lt;T&gt;</c>.</summary>
    public void Write<T>(ReadOnlySpan<T> data) where T : unmanaged
    {
        var bytes = MemoryMarshal.AsBytes(data);
        if (bytes.Length > Size)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, $"Data ({bytes.Length} bytes) larger than buffer ({Size} bytes).");
        if (_core.Cl != null)
        {
            if (bytes.Length > 0) fixed (byte* p = bytes) _core.ClEnv!.Queue.EnqueueWriteBuffer(_core.Cl.Handle, bytes.Length, p);
            return;
        }
        bytes.CopyTo(AsBytes());
    }

    /// <summary>Port of <c>TensorBuffer::Read&lt;T&gt;</c>.</summary>
    public void Read<T>(Span<T> data) where T : unmanaged
    {
        var dst = MemoryMarshal.AsBytes(data);
        if (_core.Cl != null)
        {
            int n = (int)Math.Min(dst.Length, Size);
            if (n > 0) fixed (byte* p = dst) _core.ClEnv!.Queue.EnqueueReadBuffer(_core.Cl.Handle, n, p);
            return;
        }
        AsBytes()[..Math.Min(dst.Length, (int)Size)].CopyTo(dst);
    }

    public T[] ToArray<T>() where T : unmanaged
    {
        if (_core.Cl == null) return AsSpan<T>().ToArray();
        var r = new T[Size / sizeof(T)];
        Read<T>(r);
        return r;
    }

    internal void Reshape(RankedTensorType type)
    {
        if (type.Bytes > Size) throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Buffer too small for new shape.");
        _core.TensorType = type;
    }

    /// <summary>Port of <c>TensorBuffer::HasEvent</c>.</summary>
    public bool HasEvent => _core.Event != null;

    /// <summary>Port of <c>TensorBuffer::GetEvent</c>.</summary>
    public Event GetEvent() => _core.Event ?? throw new LiteRtException(LiteRtStatus.ErrorRuntimeFailure, "Tensor buffer has no event.");

    /// <summary>Port of <c>TensorBuffer::SetEvent</c>: the buffer takes ownership of the event.</summary>
    public void SetEvent(Event e)
    {
        if (!ReferenceEquals(_core.Event, e)) _core.Event?.Dispose();
        _core.Event = e;
    }

    /// <summary>Port of <c>TensorBuffer::ClearEvent</c>.</summary>
    public void ClearEvent()
    {
        _core.Event?.Dispose();
        _core.Event = null;
    }

    /// <summary>Releases this handle; the underlying buffer is released with its last handle.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _core.Release();
    }
}
