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
    public IReadOnlyList<string> InputNames => Inputs.Select(i => i.Name).ToList();
    public IReadOnlyList<string> OutputNames => Outputs.Select(i => i.Name).ToList();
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
        int i = _signatures.FindIndex(s => s.Key == key);
        return i >= 0 ? i : throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Signature '{key}' not found.");
    }

    public void Dispose() => FlatBuffer.Dispose();
}
