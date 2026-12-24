// Port of weight_loader/external_weight_loader_litert.cc (CPU host access: ResolveWeightSource, MapWeightSlice,
// ValidateScopedSlice, ResolveGroupPath) and LiteRtCompiledModelT::RestoreExternalWeightsForCpu
// (litert/runtime/compiled_model.cc).
// Port notes:
// - Every group is mapped read-only once (upstream's shared group mapping): a file named by the group as a whole, a
//   scoped file's group as its section. Slices are bounds-checked against the group and the tensor's byte size.
// - In-memory groups (Options.SetWeightInMemoryMap) are pinned for the loader's lifetime instead of borrowed.
// - Only the external buffers that tensors reference are resolved (like upstream's ParseFlatBuffer), when the
//   loader binds them.
using System.Buffers;
using System.IO.MemoryMappedFiles;
using LiteRT.Runtime;

namespace LiteRT;

internal sealed unsafe class ExternalWeightLoader : IDisposable
{
    private readonly List<(MemoryMappedFile? File, MemoryMappedViewAccessor View)> _maps = [];
    private readonly List<MemoryHandle> _pins = [];
    private MemoryMappedFile? _scopedMapping;

    private readonly Model _model;
    private readonly ScopedWeightSource? _scopedSource;
    private readonly IReadOnlyDictionary<string, ReadOnlyMemory<byte>>? _inMemory;
    // Group index -> (base pointer, size, kind) once resolved.
    private readonly Dictionary<uint, (nint Ptr, long Size, SourceKind Kind)> _groups = [];

    private enum SourceKind { HostMemory, ScopedFile, FilePath }

    private ExternalWeightLoader(Model model, Options? options)
    {
        _model = model;
        _scopedSource = options?.ScopedWeightSource is { Empty: false } s ? s : null;
        _inMemory = options?.WeightInMemoryMap;
    }

    /// <summary>
    /// The loader of <paramref name="model"/>'s external weights, with the scoped file and in-memory weights of
    /// <paramref name="options"/>; null when the model has no external buffers.
    /// </summary>
    public static ExternalWeightLoader? Create(Model model, Options? options = null)
    {
        var m = model.FlatBuffer.Model;
        if (!m.HasExternalBuffers || m.ExternalBuffers.Length == 0) return null;
        return new ExternalWeightLoader(model, options);
    }

    /// <summary>
    /// RestoreExternalWeightsForCpu: points every tensor that references an external buffer at its bytes and marks it
    /// kTfLiteMmapRo (immutable constant data, never arena-allocated).
    /// </summary>
    public void Bind(Interpreter interpreter)
    {
        var m = _model.FlatBuffer.Model;
        var buffers = m.ExternalBuffers;
        var lookup = new Dictionary<uint, int>();
        for (int i = 0; i < buffers.Length; i++) lookup.TryAdd(buffers[i].Id, i);
        for (int s = 0; s < interpreter.SubgraphsSize; s++)
        {
            var sg = interpreter.Subgraph(s);
            foreach (var (tensorIndex, id) in sg.ExternalTensorBufferIds)
            {
                if (!lookup.TryGetValue(id, out int bi))
                    throw new LiteRtException(LiteRtStatus.ErrorRuntimeFailure,
                        $"Failed to get external weight for buffer id {id} (tensor {tensorIndex})");
                var b = buffers[bi];
                var (ptr, size, kind) = ResolveGroup(b.Group);
                nint data = MapWeightSlice(b.Offset, b.Length, ptr, size, kind);
                var t = sg.Tensor(tensorIndex);
                if ((long)b.Length < t.Bytes)
                    throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument,
                        $"External buffer {id} holds {b.Length} bytes; tensor {tensorIndex} needs {t.Bytes}.");
                t.Data = (byte*)data;
                t.AllocationType = TfLiteAllocationType.MmapRo;
            }
        }
    }

    /// <summary>Port of <c>MapWeightSlice</c> (+ <c>ValidateScopedSlice</c>) for host access.</summary>
    private static nint MapWeightSlice(ulong offset, ulong length, nint groupBase, long groupSize, SourceKind kind)
    {
        ulong size = (ulong)groupSize;
        switch (kind)
        {
            case SourceKind.HostMemory:
                if (offset > size || length > size - offset)
                    throw new LiteRtException(LiteRtStatus.ErrorIndexOOB, "Weight slice out of range for host memory group");
                break;
            case SourceKind.ScopedFile:
                if (size < offset)
                    throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "External weight offset exceeds scoped section length");
                if (length > size - offset)
                    throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "External weight slice out of range for scoped section");
                break;
            default:
                if (offset > size || length > size - offset)
                    throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument,
                        $"External weight slice [{offset}, +{length}) is outside its {size}-byte file.");
                break;
        }
        return groupBase + (nint)offset;
    }

    /// <summary>Port of <c>ResolveWeightSource</c>: the in-memory map first, then the scoped file's section, then the
    /// group's file path (relative to the model's directory).</summary>
    private (nint Ptr, long Size, SourceKind Kind) ResolveGroup(uint groupId)
    {
        if (_groups.TryGetValue(groupId, out var g)) return g;
        var m = _model.FlatBuffer.Model;
        string? name = m.HasExternalBufferGroups && groupId < m.ExternalBufferGroups.Length ? m.ExternalBufferGroups[(int)groupId].Name : null;
        if (name != null && _inMemory != null && _inMemory.TryGetValue(name, out var memory))
        {
            var pin = memory.Pin();
            _pins.Add(pin);
            g = ((nint)pin.Pointer, memory.Length, SourceKind.HostMemory);
        }
        else if (name != null && _scopedSource != null && _scopedSource.Sections.TryGetValue(name, out var section))
        {
            g = MapScopedSection(section);
        }
        else
        {
            if (name == null)
                throw new LiteRtException(LiteRtStatus.ErrorFailedPrecondition, $"Missing external buffer group {groupId}");
            string path = Path.IsPathRooted(name) || string.IsNullOrEmpty(_model.Directory) ? name : Path.Combine(_model.Directory, name);
            g = MapFile(path, groupId);
        }
        _groups[groupId] = g;
        return g;
    }

    private (nint, long, SourceKind) MapScopedSection(ScopedWeightSection section)
    {
        var file = _scopedSource!.File;
        if (file.IsInvalid || file.IsClosed)
            throw new LiteRtException(LiteRtStatus.ErrorFailedPrecondition, "Scoped weight source is not available");
        ulong fileSize = (ulong)RandomAccess.GetLength(file);
        if (section.Offset > fileSize || section.Length > fileSize - section.Offset)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Scoped weight section exceeds file size");
        _scopedMapping ??= MemoryMappedFile.CreateFromFile(file, null, 0, MemoryMappedFileAccess.Read, HandleInheritability.None, leaveOpen: true);
        var view = _scopedMapping.CreateViewAccessor((long)section.Offset, (long)section.Length, MemoryMappedFileAccess.Read);
        byte* p = null;
        view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
        p += view.PointerOffset;
        _maps.Add((null, view));
        return ((nint)p, (long)section.Length, SourceKind.ScopedFile);
    }

    private (nint, long, SourceKind) MapFile(string path, uint groupId)
    {
        if (!File.Exists(path))
            throw new LiteRtException(LiteRtStatus.ErrorFileIO, $"External weight file '{path}' (group {groupId}) not found.");
        long size = new FileInfo(path).Length;
        byte* p = null;
        if (size > 0)
        {
            var mmf = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
            var view = mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
            p += view.PointerOffset;
            _maps.Add((mmf, view));
        }
        return ((nint)p, size, SourceKind.FilePath);
    }

    public void Dispose()
    {
        foreach (var (file, view) in _maps)
        {
            view.SafeMemoryMappedViewHandle.ReleasePointer();
            view.Dispose();
            file?.Dispose();
        }
        _maps.Clear();
        _scopedMapping?.Dispose();
        _scopedMapping = null;
        foreach (var pin in _pins) pin.Dispose();
        _pins.Clear();
        _groups.Clear();
    }
}
