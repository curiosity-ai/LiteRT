// Port of weight_loader/external_weight_loader_litert.cc (CPU host access) and
// LiteRtCompiledModelT::RestoreExternalWeightsForCpu (litert/runtime/compiled_model.cc).
// Port note: each ExternalBufferGroup file is memory-mapped read-only once (upstream maps per group or per slice
// depending on the platform); slices are bounds-checked against the file size and the tensor's byte size.
using System.IO.MemoryMappedFiles;
using LiteRT.Runtime;

namespace LiteRT;

internal sealed unsafe class ExternalWeightLoader : IDisposable
{
    private readonly List<(MemoryMappedFile File, MemoryMappedViewAccessor View)> _maps = [];
    private readonly Dictionary<uint, (nint Ptr, long Length)> _buffers = [];

    private ExternalWeightLoader() { }

    /// <summary>Maps every external buffer of <paramref name="model"/>; null when the model has none.</summary>
    public static ExternalWeightLoader? Create(Model model)
    {
        var m = model.FlatBuffer.Model;
        if (!m.HasExternalBuffers || m.ExternalBuffers.Length == 0) return null;
        var loader = new ExternalWeightLoader();
        try
        {
            var groups = m.ExternalBufferGroups;
            var groupBase = new Dictionary<uint, (nint Ptr, long Size)>();
            var buffers = m.ExternalBuffers;
            for (int i = 0; i < buffers.Length; i++)
            {
                var b = buffers[i];
                if (!groupBase.TryGetValue(b.Group, out var g))
                {
                    if (!m.HasExternalBufferGroups || b.Group >= groups.Length)
                        throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Missing external buffer group {b.Group}");
                    string name = groups[(int)b.Group].Name ?? "";
                    string path = Path.IsPathRooted(name) || string.IsNullOrEmpty(model.Directory) ? name : Path.Combine(model.Directory, name);
                    if (!File.Exists(path))
                        throw new LiteRtException(LiteRtStatus.ErrorFileIO, $"External weight file '{path}' (group {b.Group}) not found.");
                    long size = new FileInfo(path).Length;
                    byte* p = null;
                    if (size > 0)
                    {
                        var mmf = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
                        var view = mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
                        view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
                        p += view.PointerOffset;
                        loader._maps.Add((mmf, view));
                    }
                    g = ((nint)p, size);
                    groupBase[b.Group] = g;
                }
                if (b.Offset > (ulong)g.Size || b.Length > (ulong)g.Size - b.Offset)
                    throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument,
                        $"External buffer {b.Id}: slice [{b.Offset}, +{b.Length}) is outside its {g.Size}-byte file.");
                loader._buffers[b.Id] = (g.Ptr + (nint)b.Offset, (long)b.Length);
            }
            return loader;
        }
        catch
        {
            loader.Dispose();
            throw;
        }
    }

    /// <summary>
    /// RestoreExternalWeightsForCpu: points every tensor that references an external buffer at the mapped bytes
    /// and marks it kTfLiteMmapRo (immutable constant data, never arena-allocated).
    /// </summary>
    public void Bind(Interpreter interpreter)
    {
        for (int s = 0; s < interpreter.SubgraphsSize; s++)
        {
            var sg = interpreter.Subgraph(s);
            foreach (var (tensorIndex, id) in sg.ExternalTensorBufferIds)
            {
                if (!_buffers.TryGetValue(id, out var buf))
                    throw new LiteRtException(LiteRtStatus.ErrorRuntimeFailure,
                        $"Failed to get external weight for buffer id {id} (tensor {tensorIndex})");
                var t = sg.Tensor(tensorIndex);
                if (buf.Length < t.Bytes)
                    throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument,
                        $"External buffer {id} holds {buf.Length} bytes; tensor {tensorIndex} needs {t.Bytes}.");
                t.Data = (byte*)buf.Ptr;
                t.AllocationType = TfLiteAllocationType.MmapRo;
            }
        }
    }

    public void Dispose()
    {
        foreach (var (file, view) in _maps)
        {
            view.SafeMemoryMappedViewHandle.ReleasePointer();
            view.Dispose();
            file.Dispose();
        }
        _maps.Clear();
        _buffers.Clear();
    }
}
