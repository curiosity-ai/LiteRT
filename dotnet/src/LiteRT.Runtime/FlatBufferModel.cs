// Port of tflite/core/model_builder.h (FlatBufferModel) and tflite/allocation.h.
using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using LiteRT.Schema.FlatBuffers;
using LiteRT.Schema.Tflite;

namespace LiteRT.Runtime;

/// <summary>
/// An immutable .tflite model held in unmanaged memory (either memory-mapped from a file or a
/// 64-byte aligned copy), so constant tensors can point directly at their buffers.
/// </summary>
public sealed unsafe class FlatBufferModel : IDisposable
{
    private byte* _data;
    private readonly long _length;
    private readonly MemoryMappedFile? _mmf;
    private readonly MemoryMappedViewAccessor? _view;
    private readonly bool _ownsNative;
    private int _disposed;

    private FlatBufferModel(byte* data, long length, MemoryMappedFile? mmf, MemoryMappedViewAccessor? view, bool ownsNative)
    {
        _data = data;
        _length = length;
        _mmf = mmf;
        _view = view;
        _ownsNative = ownsNative;
        if (length < 8 || length > int.MaxValue)
            throw new InvalidDataException("Model size is invalid (must be between 8 bytes and 2 GiB for the flatbuffer root).");
        Model = FlatBufferRoot.GetRoot<Model>(_data, (int)length);
    }

    /// <summary>Port of <c>FlatBufferModel::BuildFromFile</c> (memory-mapped, like MMAPAllocation).</summary>
    public static FlatBufferModel BuildFromFile(string path)
    {
        var info = new FileInfo(path);
        if (!info.Exists) throw new FileNotFoundException("Model file not found.", path);
        var mmf = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        var view = mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        byte* p = null;
        view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
        p += view.PointerOffset;
        return new FlatBufferModel(p, info.Length, mmf, view, false);
    }

    /// <summary>Port of <c>FlatBufferModel::BuildFromBuffer</c>; copies into aligned native memory.</summary>
    public static FlatBufferModel BuildFromBuffer(ReadOnlySpan<byte> buffer)
    {
        byte* p = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(buffer.Length, 1), 64);
        buffer.CopyTo(new Span<byte>(p, buffer.Length));
        return new FlatBufferModel(p, buffer.Length, null, null, true);
    }

    public Model Model { get; }
    public byte* BasePointer => _data;
    public long Length => _length;
    public ReadOnlySpan<byte> Bytes => new(_data, (int)_length);

    public bool HasTfliteIdentifier => FlatBufferRoot.HasIdentifier(Bytes, "TFL3"u8);

    /// <summary>Returns the model metadata entry with the given name (e.g. "min_runtime_version").</summary>
    public ReadOnlySpan<byte> GetMetadata(string name)
    {
        var md = Model.Metadata;
        for (int i = 0; i < md.Length; i++)
        {
            if (md[i].Name == name)
            {
                var b = Model.Buffers[(int)md[i].Buffer];
                return GetBufferData(b);
            }
        }
        return default;
    }

    /// <summary>Returns a buffer's bytes, honouring the offset/size encoding used for &gt;2GB models.</summary>
    public ReadOnlySpan<byte> GetBufferData(Schema.Tflite.Buffer buffer)
    {
        if (buffer.IsNull) return default;
        ulong offset = buffer.Offset;
        if (offset > 1)
        {
            ulong size = buffer.Size;
            if (offset + size > (ulong)_length) throw new InvalidDataException("Buffer offset/size out of range.");
            return new ReadOnlySpan<byte>(_data + offset, checked((int)size));
        }
        return buffer.Data;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        if (_ownsNative) NativeMemory.AlignedFree(_data);
        if (_view != null)
        {
            _view.SafeMemoryMappedViewHandle.ReleasePointer();
            _view.Dispose();
        }
        _mmf?.Dispose();
        _data = null;
    }
}
