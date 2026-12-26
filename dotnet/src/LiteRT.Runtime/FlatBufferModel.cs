// Port of tflite/core/model_builder.h (FlatBufferModel) and tflite/allocation.h.
using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using LiteRT.Schema.FlatBuffers;
using LiteRT.Schema.Tflite;

namespace LiteRT.Runtime;

/// <summary>
/// A .tflite model held in unmanaged memory (either memory-mapped copy-on-write from a file or a 64-byte aligned copy),
/// so constant tensors can point directly at their buffers. Only the magic number replacement of the LiteRT
/// CompiledModel writes to it.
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
        var view = CreateCopyOnWriteView(mmf, 0, 0);
        byte* p = null;
        view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
        p += view.PointerOffset;
        return new FlatBufferModel(p, info.Length, mmf, view, false);
    }

    // Port note: the file is mapped copy-on-write (pages are shared with the page cache until written to), like
    // LiteRT's model loading: the magic number replacement of the LiteRT CompiledModel writes the new shapes into the
    // model's flatbuffer in place (litert/runtime/magic_number_utils.cc). The file itself is never written.
    private static MemoryMappedViewAccessor CreateCopyOnWriteView(MemoryMappedFile mmf, long offset, long length)
    {
        try
        {
            return mmf.CreateViewAccessor(offset, length, MemoryMappedFileAccess.CopyOnWrite);
        }
        catch
        {
            mmf.Dispose();
            throw;
        }
    }

    /// <summary>
    /// A model stored at <paramref name="offset"/> in a larger file (port of
    /// <c>BuildFromAllocation(MMAPAllocation(path, offset, length))</c>, which LiteRT-LM uses for the sections of a
    /// .litertlm file): the range is memory-mapped, and buffer offsets in the model are relative to its start.
    /// </summary>
    public static FlatBufferModel BuildFromFile(string path, long offset, long length)
    {
        var info = new FileInfo(path);
        if (!info.Exists) throw new FileNotFoundException("Model file not found.", path);
        if (offset < 0 || length < 0 || offset > info.Length || length > info.Length - offset)
            throw new ArgumentOutOfRangeException(nameof(offset), $"The range [{offset}, {offset + length}) is outside the {info.Length}-byte file.");
        var mmf = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        var view = CreateCopyOnWriteView(mmf, offset, length);
        byte* p = null;
        view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
        p += view.PointerOffset;
        return new FlatBufferModel(p, length, mmf, view, false);
    }

    /// <summary><see cref="BuildFromFile(string, long, long)"/> followed by the model verifier.</summary>
    public static FlatBufferModel VerifyAndBuildFromFile(string path, long offset, long length) =>
        VerifyOrDispose(BuildFromFile(path, offset, length));

    /// <summary>Port of <c>FlatBufferModel::BuildFromBuffer</c>; copies into aligned native memory.</summary>
    public static FlatBufferModel BuildFromBuffer(ReadOnlySpan<byte> buffer)
    {
        byte* p = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(buffer.Length, 1), 64);
        buffer.CopyTo(new Span<byte>(p, buffer.Length));
        return new FlatBufferModel(p, buffer.Length, null, null, true);
    }

    /// <summary>
    /// Port of <c>FlatBufferModel::BuildFromBuffer(const char* caller_owned_buffer, size_t buffer_size)</c> without a
    /// copy: the model reads <paramref name="data"/> in place, so the caller keeps the memory alive (and unchanged)
    /// until the model is disposed.
    /// </summary>
    public static FlatBufferModel BuildFromBuffer(byte* data, long length)
    {
        if (data == null) throw new ArgumentNullException(nameof(data));
        return new FlatBufferModel(data, length, null, null, false);
    }

    /// <summary><see cref="BuildFromBuffer(byte*, long)"/> followed by the model verifier (port of
    /// <c>FlatBufferModel::VerifyAndBuildFromBuffer</c> on caller-owned memory).</summary>
    public static FlatBufferModel VerifyAndBuildFromBuffer(byte* data, long length)
    {
        if (length < 8) throw new InvalidDataException("The model is not a valid Flatbuffer buffer (too small).");
        return VerifyOrDispose(BuildFromBuffer(data, length));
    }

    /// <summary>Port of <c>FlatBufferModel::VerifyAndBuildFromFile</c>: rejects malformed files.</summary>
    public static FlatBufferModel VerifyAndBuildFromFile(string path)
    {
        var m = BuildFromFile(path);
        return VerifyOrDispose(m);
    }

    /// <summary>Port of <c>FlatBufferModel::VerifyAndBuildFromBuffer</c>.</summary>
    public static FlatBufferModel VerifyAndBuildFromBuffer(ReadOnlySpan<byte> buffer)
    {
        if (buffer.Length < 8) throw new InvalidDataException("The model is not a valid Flatbuffer buffer (too small).");
        return VerifyOrDispose(BuildFromBuffer(buffer));
    }

    private static FlatBufferModel VerifyOrDispose(FlatBufferModel m)
    {
        if (m.Verify(out var error)) return m;
        m.Dispose();
        throw new InvalidDataException($"The model is not a valid Flatbuffer buffer: {error}");
    }

    /// <summary>
    /// Port of <c>VerifyModel</c> (model_builder.cc): the generated FlatBuffers verifier for the
    /// TFL3 root, plus the offset/size checks for buffers stored outside the flatbuffer.
    /// </summary>
    public bool Verify(out string? error)
    {
        var v = new Verifier(_data, _length);
        long root = v.VerifyRoot("TFL3"u8);
        if (root < 0 || !Model.Verify(v, root))
        {
            error = v.Error ?? "verification failed";
            return false;
        }
        var buffers = Model.Buffers;
        for (int i = 0; i < buffers.Length; i++)
        {
            var b = buffers[i];
            if (b.Offset > 1 && (b.Offset > (ulong)_length || b.Size > (ulong)_length - b.Offset))
            {
                error = $"buffer {i} offset/size out of range";
                return false;
            }
        }
        error = null;
        return true;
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
