// Port of litert/cc/litert_model.h (Model / Signature / Tensor metadata); model metadata: litert/c/litert_model.cc
// (LiteRtGetModelMetadata / LiteRtAddModelMetadata), litert/core/model/model.h (FindMetadata / PushMetadata),
// model_load.cc (the metadata entries of the flatbuffer) and litert/python/litert_model (MetadataKeys).
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using LiteRT.Runtime;
using Fb = LiteRT.Schema.Tflite;

namespace LiteRT;

/// <summary>Port of <c>litert::Signature</c>.</summary>
public sealed class Signature
{
    internal Signature(string key, int subgraphIndex, IReadOnlyList<(string Name, int Index)> inputs,
        IReadOnlyList<(string Name, int Index)> outputs)
    {
        Key = key;
        SubgraphIndex = subgraphIndex;
        Inputs = inputs;
        Outputs = outputs;
    }

    public string Key { get; }
    public int SubgraphIndex { get; }
    internal IReadOnlyList<(string Name, int Index)> Inputs { get; }
    internal IReadOnlyList<(string Name, int Index)> Outputs { get; }

    /// <summary>
    /// For a signature appended by a shape specialization (ShapeSpecializationUtils.AppendSignaturesWithSpecializedShapes):
    /// the types of its inputs and outputs, which differ from the tensors of <see cref="SubgraphIndex"/> (its source's
    /// subgraph). Null for the model's own signatures. Port note: upstream gives such a signature a subgraph of its own
    /// in LiteRtModelT, holding copies of the source's input and output tensors with the new shapes; the port's model
    /// is the flatbuffer, so the signature keeps the source's tensor indices and its own types.
    /// </summary>
    internal RankedTensorType[]? InputTypes { get; init; }
    internal RankedTensorType[]? OutputTypes { get; init; }
    public IReadOnlyList<string> InputNames => _inputNames ??= Inputs.Select(i => i.Name).ToArray();
    public IReadOnlyList<string> OutputNames => _outputNames ??= Outputs.Select(i => i.Name).ToArray();
    private string[]? _inputNames, _outputNames;
}

/// <summary>Port of <c>litert::Model</c>: an immutable, loaded .tflite model.</summary>
public sealed class Model : IDisposable
{
    internal FlatBufferModel FlatBuffer { get; }
    private readonly List<Signature> _signatures = [];

    private Model(FlatBufferModel fb)
    {
        FlatBuffer = fb;
        try { Unpack(fb); }
        catch
        {
            fb.Dispose();
            throw;
        }
    }

    // model_load.cc UnpackModel's signatures.
    private void Unpack(FlatBufferModel fb)
    {
        if (!fb.HasTfliteIdentifier)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidFlatbuffer, "Not a TFLite flatbuffer (missing TFL3 identifier).");
        var m = fb.Model;
        var defs = m.SignatureDefs;
        for (int i = 0; i < defs.Length; i++) _signatures.Add(UnpackSignature(m, defs[i]));
        if (_signatures.Count == 0 && m.Subgraphs.Length > 0)
        {
            // Upstream synthesises a default signature over the main subgraph (MakeDefaultSignature).
            var sg = m.Subgraphs[0];
            var ins = new List<(string, int)>();
            foreach (int t in sg.Inputs) ins.Add((sg.Tensors[t].Name ?? $"input_{t}", t));
            var outs = new List<(string, int)>();
            foreach (int t in sg.Outputs) outs.Add((sg.Tensors[t].Name ?? $"output_{t}", t));
            _signatures.Add(new Signature(DefaultSignatureKey, 0, ins, outs));
        }
        UnpackMetadata(fb);
    }

    // model_load.cc: every metadata entry's buffer (ReadBuffer: appended data when offset != 0, else the inline data)
    // is pushed under its name ("" without one); PushMetadata refuses a key that is already there, so the first entry
    // of a repeated name wins. A buffer index out of range (GetTflBuffer: InvalidArgument) or an appended range outside
    // the model (InvalidFlatbuffer) refuses the model. Port note: upstream copies each value into a buffer the model
    // owns; here a loaded value is a view of the model's memory, which lives as long as the model.
    private unsafe void UnpackMetadata(FlatBufferModel fb)
    {
        var m = fb.Model;
        var md = m.Metadata;
        var buffers = m.Buffers;
        for (int i = 0; i < md.Length; i++)
        {
            var entry = md[i];
            string name = entry.Name ?? "";
            uint id = entry.Buffer;
            if (id >= (uint)buffers.Length)
                throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Buffer index out of range");
            var b = buffers[(int)id];
            MetadataValue value;
            if (b.Offset != 0)
            {
                ulong offset = b.Offset, size = b.Size;
                if (offset > (ulong)fb.Length || size > (ulong)fb.Length - offset)
                    throw new LiteRtException(LiteRtStatus.ErrorInvalidFlatbuffer,
                        $"flatbuffer model has invalid external buffer range: offset {offset}, size {size}, allocation size {fb.Length}");
                value = new MetadataValue(null, (long)offset, checked((int)size));
            }
            else
            {
                var data = b.Data;
                value = data.IsEmpty ? default
                    : new MetadataValue(null, (long)((byte*)Unsafe.AsPointer(ref MemoryMarshal.GetReference(data)) - fb.BasePointer), data.Length);
            }
            _metadata.TryAdd(name, value);
        }
    }

    /// <summary>A metadata value: bytes the model owns (<see cref="AddMetadata"/>) or a range of the
    /// model's flatbuffer.</summary>
    private readonly record struct MetadataValue(byte[]? Owned, long Offset, int Length);

    private readonly Dictionary<string, MetadataValue> _metadata = new(StringComparer.Ordinal);

    // Upstream passes the key's c_str(), so a key ends at its first NUL.
    private static string CKey(string key)
    {
        ArgumentNullException.ThrowIfNull(key);
        int nul = key.IndexOf('\0');
        return nul < 0 ? key : key[..nul];
    }

    /// <summary>
    /// Port of <c>Model::Metadata(metadata_key)</c>: the metadata buffer stored under <paramref name="key"/> (a view
    /// valid while the model lives). Throws <see cref="LiteRtException"/> with <see cref="LiteRtStatus.ErrorNotFound"/>
    /// ("Metadata key not found") when there is none.
    /// </summary>
    public ReadOnlySpan<byte> Metadata(string key) =>
        TryGetMetadata(key, out var value) ? value : throw new LiteRtException(LiteRtStatus.ErrorNotFound, "Metadata key not found");

    /// <summary>Like <see cref="Metadata"/>, without the exception: false when the key has no metadata.</summary>
    public unsafe bool TryGetMetadata(string key, out ReadOnlySpan<byte> value)
    {
        if (!_metadata.TryGetValue(CKey(key), out var v)) { value = default; return false; }
        value = v.Owned ?? (v.Length == 0 ? default : new ReadOnlySpan<byte>(FlatBuffer.BasePointer + v.Offset, v.Length));
        return true;
    }

    /// <summary>The metadata keys, sorted bytewise as upstream's Python <c>Model.metadata_keys()</c> sorts them
    /// (<c>std::sort</c> over the keys' UTF-8 bytes).</summary>
    public IReadOnlyList<string> MetadataKeys
    {
        get
        {
            var keys = _metadata.Keys.ToArray();
            Array.Sort(keys, static (a, b) => System.Text.Encoding.UTF8.GetBytes(a).AsSpan().SequenceCompareTo(System.Text.Encoding.UTF8.GetBytes(b)));
            return keys;
        }
    }

    /// <summary>
    /// Port of <c>LiteRtAddModelMetadata</c> (<c>LiteRtModelT::PushMetadata</c>): stores a copy of
    /// <paramref name="value"/> under <paramref name="key"/>. Throws <see cref="LiteRtException"/> with
    /// <see cref="LiteRtStatus.ErrorAlreadyExists"/> when the key is already there.
    /// </summary>
    public void AddMetadata(string key, ReadOnlySpan<byte> value)
    {
        if (!_metadata.TryAdd(CKey(key), new MetadataValue(value.ToArray(), 0, value.Length)))
            throw new LiteRtException(LiteRtStatus.ErrorAlreadyExists, $"Metadata '{CKey(key)}' already exists");
    }

    /// <summary>
    /// Port of model_load.cc's UnpackSignatures for one SignatureDef: the signature's inputs and outputs are those of
    /// its subgraph, in the subgraph's order (not the SignatureDef's), each named by its SignatureDef alias, or by the
    /// tensor's name when the SignatureDef does not list it (or gives an empty name).
    /// </summary>
    private static Signature UnpackSignature(Fb.Model m, Fb.SignatureDef def)
    {
        if (def.SubgraphIndex >= (uint)m.Subgraphs.Length)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Signature does not refer to a valid subgraph index.");
        var sg = m.Subgraphs[(int)def.SubgraphIndex];
        int[] sgInputs = sg.Inputs.ToArray(), sgOutputs = sg.Outputs.ToArray();
        if (def.Inputs.Length > sgInputs.Length || def.Outputs.Length > sgOutputs.Length)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidFlatbuffer, "Signature declares more inputs/outputs than the subgraph");
        var tensors = sg.Tensors;
        Dictionary<int, string> Aliases(LiteRT.Schema.FlatBuffers.TableVector<Fb.TensorMap> maps, string what)
        {
            var aliases = new Dictionary<int, string>(maps.Length);
            for (int k = 0; k < maps.Length; k++)
            {
                var map = maps[k];
                if (map.TensorIndex >= (uint)tensors.Length)
                    throw new LiteRtException(LiteRtStatus.ErrorInvalidFlatbuffer, $"Signature {what} does not refer to a valid tensor index.");
                int t = (int)map.TensorIndex;
                aliases[t] = !string.IsNullOrEmpty(map.Name) ? map.Name : tensors[t].Name ?? "";
            }
            return aliases;
        }
        var inputAliases = Aliases(def.Inputs, "input");
        var outputAliases = Aliases(def.Outputs, "output");
        var ins = new List<(string, int)>(sgInputs.Length);
        foreach (int t in sgInputs) ins.Add((inputAliases.TryGetValue(t, out var n) ? n : tensors[t].Name ?? "", t));
        var outs = new List<(string, int)>(sgOutputs.Length);
        foreach (int t in sgOutputs) outs.Add((outputAliases.TryGetValue(t, out var n) ? n : tensors[t].Name ?? "", t));
        return new Signature(def.SignatureKey ?? "", (int)def.SubgraphIndex, ins, outs);
    }

    /// <summary>Upstream <c>kDefaultSignatureKey</c>.</summary>
    public const string DefaultSignatureKey = "<placeholder signature>";

    public static Model CreateFromFile(string path) =>
        new(Verified(() => FlatBufferModel.VerifyAndBuildFromFile(path))) { Directory = Path.GetDirectoryName(Path.GetFullPath(path)) };

    // Upstream's loader reports a buffer that fails the flatbuffer verifier, or an appended buffer range outside the
    // model, as kLiteRtStatusErrorInvalidFlatbuffer (flatbuffer_tools.cc CreateFromBuffer, model_load.cc ReadBuffer).
    private static FlatBufferModel Verified(Func<FlatBufferModel> build)
    {
        try { return build(); }
        catch (InvalidDataException e) { throw new LiteRtException(LiteRtStatus.ErrorInvalidFlatbuffer, e.Message); }
    }

    /// <summary>Directory of the model file (upstream <c>model_directory_</c>): relative external weight paths resolve against it.</summary>
    public string? Directory { get; private init; }
    /// <summary>A model stored in the byte range [offset, offset + length) of a file (e.g. a .litertlm section).</summary>
    public static Model CreateFromFile(string path, long offset, long length) =>
        new(Verified(() => FlatBufferModel.VerifyAndBuildFromFile(path, offset, length))) { Directory = Path.GetDirectoryName(Path.GetFullPath(path)) };

    public static Model CreateFromBuffer(ReadOnlySpan<byte> buffer)
    {
        try { return new(FlatBufferModel.VerifyAndBuildFromBuffer(buffer)); }
        catch (InvalidDataException e) { throw new LiteRtException(LiteRtStatus.ErrorInvalidFlatbuffer, e.Message); }
    }

    public IReadOnlyList<Signature> Signatures => _signatures;
    public int NumSignatures => _signatures.Count;
    public Signature GetSignature(int index) => _signatures[index];

    public Signature GetSignature(string key) =>
        _signatures.FirstOrDefault(s => s.Key == key) ?? throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Signature not found: {key}");

    public int GetSignatureIndex(string key)
    {
        for (int i = 0; i < _signatures.Count; i++)
            if (_signatures[i].Key == key) return i;
        throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Signature not found: {key}");
    }

    /// <summary>Port of <c>Model::GetSignatureKeys</c>.</summary>
    public IReadOnlyList<string> GetSignatureKeys() => _signatures.Select(s => s.Key).ToArray();

    /// <summary>Port of <c>Model::GetSignatureInputNames</c>: in the order of the signature subgraph's inputs.</summary>
    public IReadOnlyList<string> GetSignatureInputNames(int signatureIndex = 0) => SignatureAt(signatureIndex).InputNames;

    public IReadOnlyList<string> GetSignatureInputNames(string signatureKey) => GetSignature(signatureKey).InputNames;

    /// <summary>Port of <c>Model::GetSignatureOutputNames</c>: in the order of the signature subgraph's outputs.</summary>
    public IReadOnlyList<string> GetSignatureOutputNames(int signatureIndex = 0) => SignatureAt(signatureIndex).OutputNames;

    public IReadOnlyList<string> GetSignatureOutputNames(string signatureKey) => GetSignature(signatureKey).OutputNames;

    /// <summary>Port of <c>Model::GetInputTensorType(signature_index, input_index)</c>: the type of a signature input
    /// as the flatbuffer declares it (no compilation needed).</summary>
    public RankedTensorType GetInputTensorType(int signatureIndex, int inputIndex)
    {
        var sig = SignatureAt(signatureIndex);
        if ((uint)inputIndex >= (uint)sig.Inputs.Count) throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Input index out of bounds");
        return sig.InputTypes?[inputIndex] ?? TensorTypeOf(sig.SubgraphIndex, sig.Inputs[inputIndex].Index);
    }

    /// <summary>Port of <c>Model::GetInputTensorType(signature_index, input_name)</c>: by signature name, then (like
    /// upstream, for callers that used that behaviour) by graph tensor name.</summary>
    public RankedTensorType GetInputTensorType(int signatureIndex, string inputName)
    {
        var sig = SignatureAt(signatureIndex);
        for (int i = 0; i < sig.Inputs.Count; i++)
            if (sig.Inputs[i].Name == inputName) return sig.InputTypes?[i] ?? TensorTypeOf(sig.SubgraphIndex, sig.Inputs[i].Index);
        for (int i = 0; i < sig.Inputs.Count; i++)
            if (TensorName(sig.SubgraphIndex, sig.Inputs[i].Index) == inputName)
                return sig.InputTypes?[i] ?? TensorTypeOf(sig.SubgraphIndex, sig.Inputs[i].Index);
        throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Input tensor not found: {inputName}");
    }

    /// <summary>Port of <c>Model::GetInputTensorType(signature_key, input_name)</c>.</summary>
    public RankedTensorType GetInputTensorType(string signatureKey, string inputName) =>
        GetInputTensorType(GetSignatureIndex(signatureKey), inputName);

    /// <summary>Port of <c>Model::GetOutputTensorType(signature_key, output_name)</c>.</summary>
    public RankedTensorType GetOutputTensorType(string signatureKey, string outputName) =>
        GetOutputTensorType(GetSignatureIndex(signatureKey), outputName);

    private string TensorName(int subgraph, int tensor) => FlatBuffer.Model.Subgraphs[subgraph].Tensors[tensor].Name ?? "";

    /// <summary>Port of <c>Model::GetOutputTensorType(signature_index, output_index)</c>.</summary>
    public RankedTensorType GetOutputTensorType(int signatureIndex, int outputIndex)
    {
        var sig = SignatureAt(signatureIndex);
        if ((uint)outputIndex >= (uint)sig.Outputs.Count) throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Output index out of bounds");
        return sig.OutputTypes?[outputIndex] ?? TensorTypeOf(sig.SubgraphIndex, sig.Outputs[outputIndex].Index);
    }

    /// <summary>Port of <c>Model::GetOutputTensorType(signature_index, output_name)</c>.</summary>
    public RankedTensorType GetOutputTensorType(int signatureIndex, string outputName)
    {
        var sig = SignatureAt(signatureIndex);
        for (int i = 0; i < sig.Outputs.Count; i++)
            if (sig.Outputs[i].Name == outputName) return sig.OutputTypes?[i] ?? TensorTypeOf(sig.SubgraphIndex, sig.Outputs[i].Index);
        for (int i = 0; i < sig.Outputs.Count; i++)
            if (TensorName(sig.SubgraphIndex, sig.Outputs[i].Index) == outputName)
                return sig.OutputTypes?[i] ?? TensorTypeOf(sig.SubgraphIndex, sig.Outputs[i].Index);
        throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Output tensor not found: {outputName}");
    }

    private Signature SignatureAt(int index) =>
        (uint)index < (uint)_signatures.Count ? _signatures[index]
            : throw new LiteRtException(LiteRtStatus.ErrorIndexOOB, $"Signature index {index} out of range.");

    /// <summary>Port of <c>LiteRtModelT::FindSignature</c>: the signature with <paramref name="key"/>, or null.</summary>
    internal Signature? FindSignature(string key) => _signatures.FirstOrDefault(s => s.Key == key);

    /// <summary>Appends <paramref name="signature"/> (<c>EmplaceSignature</c>; shape specializations).</summary>
    internal void AppendSignature(Signature signature) => _signatures.Add(signature);

    internal RankedTensorType TensorTypeOf(int subgraph, int tensor)
    {
        var t = FlatBuffer.Model.Subgraphs[subgraph].Tensors[tensor];
        return new RankedTensorType((ElementType)TfLiteTypeExtensions.FromSchema(t.Type), new Layout(LayoutDimensions(t)));
    }

    /// <summary>
    /// The dimensions of a tensor's LiteRtTensorT layout (flatbuffer_tools.cc AsDynamicShape): a ranked tensor
    /// (<c>has_rank</c>) whose shape signature has a dynamic dimension reports the shape signature (-1 for that
    /// dimension), any other the flatbuffer shape (1 for a dynamic dimension of a tensor without has_rank). Port note:
    /// the static dimensions are read from the shape, which the magic number replacement updates in place (upstream
    /// updates the layout itself); before a replacement they equal the shape signature's.
    /// </summary>
    internal static int[] LayoutDimensions(Fb.Tensor t)
    {
        var dims = t.Shape.ToArray();
        if (!t.HasRank) return dims;
        var signature = t.ShapeSignature;
        bool dynamic = false;
        foreach (int d in signature) dynamic |= d < 0;
        if (!dynamic || signature.Length != dims.Length) return dynamic ? signature.ToArray() : dims;
        for (int i = 0; i < dims.Length; i++)
            if (signature[i] < 0) dims[i] = -1;
        return dims;
    }

    /// <summary>Port of <c>LiteRtModelT::FlatbufferModified</c>: whether the magic number replacement of a compiled
    /// model wrote to the model's flatbuffer (its shapes then differ from the file's).</summary>
    internal bool FlatbufferModified { get; private set; }

    internal void MarkFlatbufferModified() => FlatbufferModified = true;

    public void Dispose() => FlatBuffer.Dispose();
}
