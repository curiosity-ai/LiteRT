// Port of litert/cc/litert_model.h (Model / Signature / Tensor metadata).
using LiteRT.Runtime;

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
        if (!fb.HasTfliteIdentifier)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidFlatbuffer, "Not a TFLite flatbuffer (missing TFL3 identifier).");
        var m = fb.Model;
        var defs = m.SignatureDefs;
        for (int i = 0; i < defs.Length; i++)
        {
            var d = defs[i];
            var ins = new List<(string, int)>();
            for (int k = 0; k < d.Inputs.Length; k++) ins.Add((d.Inputs[k].Name ?? "", (int)d.Inputs[k].TensorIndex));
            var outs = new List<(string, int)>();
            for (int k = 0; k < d.Outputs.Length; k++) outs.Add((d.Outputs[k].Name ?? "", (int)d.Outputs[k].TensorIndex));
            _signatures.Add(new Signature(d.SignatureKey ?? "", (int)d.SubgraphIndex, ins, outs));
        }
        if (_signatures.Count == 0)
        {
            // Upstream synthesises a default signature over the main subgraph.
            var sg = m.Subgraphs[0];
            var ins = new List<(string, int)>();
            foreach (int t in sg.Inputs) ins.Add((sg.Tensors[t].Name ?? $"input_{t}", t));
            var outs = new List<(string, int)>();
            foreach (int t in sg.Outputs) outs.Add((sg.Tensors[t].Name ?? $"output_{t}", t));
            _signatures.Add(new Signature(DefaultSignatureKey, 0, ins, outs));
        }
    }

    /// <summary>Upstream <c>kDefaultSignatureKey</c>.</summary>
    public const string DefaultSignatureKey = "<placeholder signature>";

    public static Model CreateFromFile(string path) =>
        new(FlatBufferModel.VerifyAndBuildFromFile(path)) { Directory = Path.GetDirectoryName(Path.GetFullPath(path)) };

    /// <summary>Directory of the model file (upstream <c>model_directory_</c>): relative external weight paths resolve against it.</summary>
    public string? Directory { get; private init; }
    /// <summary>A model stored in the byte range [offset, offset + length) of a file (e.g. a .litertlm section).</summary>
    public static Model CreateFromFile(string path, long offset, long length) =>
        new(FlatBufferModel.VerifyAndBuildFromFile(path, offset, length)) { Directory = Path.GetDirectoryName(Path.GetFullPath(path)) };

    public static Model CreateFromBuffer(ReadOnlySpan<byte> buffer) => new(FlatBufferModel.VerifyAndBuildFromBuffer(buffer));

    public IReadOnlyList<Signature> Signatures => _signatures;
    public int NumSignatures => _signatures.Count;
    public Signature GetSignature(int index) => _signatures[index];

    public Signature GetSignature(string key) =>
        _signatures.FirstOrDefault(s => s.Key == key) ?? throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Signature '{key}' not found.");

    public int GetSignatureIndex(string key)
    {
        for (int i = 0; i < _signatures.Count; i++)
            if (_signatures[i].Key == key) return i;
        throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Signature '{key}' not found.");
    }

    /// <summary>Port of <c>Model::GetInputTensorType(signature_index, input_index)</c>: the type of a signature input
    /// as the flatbuffer declares it (no compilation needed).</summary>
    public RankedTensorType GetInputTensorType(int signatureIndex, int inputIndex)
    {
        var sig = SignatureAt(signatureIndex);
        if ((uint)inputIndex >= (uint)sig.Inputs.Count) throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Input index out of bounds");
        return sig.InputTypes?[inputIndex] ?? TensorTypeOf(sig.SubgraphIndex, sig.Inputs[inputIndex].Index);
    }

    /// <summary>Port of <c>Model::GetInputTensorType(signature_index, input_name)</c>.</summary>
    public RankedTensorType GetInputTensorType(int signatureIndex, string inputName)
    {
        var sig = SignatureAt(signatureIndex);
        for (int i = 0; i < sig.Inputs.Count; i++)
            if (sig.Inputs[i].Name == inputName) return sig.InputTypes?[i] ?? TensorTypeOf(sig.SubgraphIndex, sig.Inputs[i].Index);
        throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Input '{inputName}' not found.");
    }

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
        throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Output '{outputName}' not found.");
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
        return new RankedTensorType((ElementType)TfLiteTypeExtensions.FromSchema(t.Type), new Layout(t.Shape.ToArray()));
    }

    /// <summary>Port of <c>LiteRtModelT::FlatbufferModified</c>: whether the magic number replacement of a compiled
    /// model wrote to the model's flatbuffer (its shapes then differ from the file's).</summary>
    internal bool FlatbufferModified { get; private set; }

    internal void MarkFlatbufferModified() => FlatbufferModified = true;

    public void Dispose() => FlatBuffer.Dispose();
}
