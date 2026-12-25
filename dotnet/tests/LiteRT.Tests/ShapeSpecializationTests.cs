// Ports of litert/runtime/shape_specialization_utils_test.cc (ShapeSpecializationUtils) and
// litert/cc/litert_compiled_model_shape_specialization_test.cc ("Add" mode shape specializations through
// CompiledModel), on upstream's model_magic_test.tflite, magic_number_composite.tflite and
// simple_add_dynamic_shape{,_signature}.tflite.
// Not ported: AppendCopiesQuantization (the port's signature types carry no quantization parameters; the interpreter's
// tensors keep them) and RejectsModelCompiledForNpu (no NPU-compiled model support). Upstream's in-memory edits of a tensor's layout are
// writes to the model's flatbuffer here, and "a subgraph of its own" becomes "types of its own".
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using LiteRT.Runtime;
using Xunit;
using ShapeEntry = LiteRT.ShapeSpecializationEntry;

namespace LiteRT.Tests;

public sealed class ShapeSpecializationTests
{
    private static string TestModel(string name) => Path.Combine(AppContext.BaseDirectory, "testdata", "upstream", name);

    // Magic numbers of model_magic_test.tflite: the context length (all signatures) and the prefill length ("prefill").
    private const long ContextMagicNumber = 8209;
    private const long PrefillMagicNumber = 4099;
    private const long ContextLength = 8192;
    private const long PrefillLength = 4096;
    // Magic number of magic_number_composite.tflite, used by input "x" (1 x 131 x 8) and inside the decomposition of a
    // composite op; its composite op "odml.cache_update" has the attribute cache_size 2 * 4099.
    private const long CompositeMagicNumber = 131;
    private const long CompositeAttributeMagicNumber = 4099;

    private static readonly MagicNumberConfigs Configs = new([new(ContextMagicNumber, ContextLength, null), new(PrefillMagicNumber, PrefillLength, "prefill")]);

    private static LiteRtStatus StatusOf(Action action) => Assert.Throws<LiteRtException>(action).Status;

    private static ReadOnlySpan<int> Dims(Model model, Signature signature, int tensor) =>
        MagicNumberUtils.LayoutDims(model.FlatBuffer.Model.Subgraphs[signature.SubgraphIndex].Tensors[tensor]);

    private static int[] DimsWith(ReadOnlySpan<int> layout, long magicNumber, long target)
    {
        var dims = layout.ToArray();
        for (int i = 0; i < dims.Length; i++)
            if (dims[i] > 0 && dims[i] % magicNumber == 0) dims[i] = (int)(dims[i] / magicNumber * target);
        return dims;
    }

    private static int[] FakeShapeOf(string signatureKey, string name, bool isInput) => [7, isInput ? 1 : 2];

    /// <summary>Entries that clone "prefill" as <paramref name="newKey"/> for <paramref name="prefillLength"/>: one per
    /// signature input whose shape has the prefill magic number.</summary>
    private static List<ShapeEntry> PrefillEntries(Model model, string newKey, long prefillLength)
    {
        var prefill = model.GetSignature("prefill");
        var entries = new List<ShapeEntry>();
        foreach (var (name, index) in prefill.Inputs)
        {
            // The context length keeps its configured target.
            var dims = DimsWith(Dims(model, prefill, index), ContextMagicNumber, ContextLength);
            bool hasPrefillDim = false;
            for (int i = 0; i < dims.Length; i++)
                if (dims[i] % PrefillMagicNumber == 0)
                {
                    dims[i] = (int)(dims[i] / PrefillMagicNumber * prefillLength);
                    hasPrefillDim = true;
                }
            if (hasPrefillDim) entries.Add(new ShapeEntry("prefill", newKey, name, dims));
        }
        Assert.NotEmpty(entries);
        return entries;
    }

    private static Model MagicModel() => Model.CreateFromFile(TestModel("model_magic_test.tflite"));

    // ------------------------------------------------------------------ shape_specialization_utils_test.cc

    [Fact]
    public void RetargetsMagicNumber()
    {
        using var model = MagicModel();
        var result = ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, Configs, PrefillEntries(model, "prefill_128", 128));
        Assert.Single(result);
        Assert.False(result[0].FullyDelegatedOnly);
        var prefill = model.GetSignature("prefill");
        var spec = result[0].Subgraph;
        Assert.Equal(prefill.SubgraphIndex, spec.SourceSubgraphIndex);
        Assert.Equal("prefill_128", spec.SignatureKey);
        Assert.Equal("prefill", spec.SourceSignatureKey);
        Assert.Empty(spec.InputDims);
        // The overrides are those of the configured magic numbers, except for the target of the prefill length.
        MagicNumberReplacement[] replacements = [new(ContextMagicNumber, ContextLength, AppliedToModel: true), new(PrefillMagicNumber, 128)];
        var expected = MagicNumberUtils.ComputeMagicNumberOverrides(model, prefill.SubgraphIndex, replacements);
        Assert.NotEmpty(expected.TensorDims);
        AssertSameDims(expected.TensorDims, spec.TensorDims);
        AssertSameConstants(expected.ConstantOverrides, spec.ConstantOverrides);
    }

    private static void AssertSameDims(List<(int TensorIndex, int[] Dims)> expected, List<(int TensorIndex, int[] Dims)> actual)
    {
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++)
        {
            Assert.Equal(expected[i].TensorIndex, actual[i].TensorIndex);
            Assert.Equal(expected[i].Dims, actual[i].Dims);
        }
    }

    private static void AssertSameConstants(List<(int TensorIndex, byte[] Bytes)> expected, List<(int TensorIndex, byte[] Bytes)> actual)
    {
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++)
        {
            Assert.Equal(expected[i].TensorIndex, actual[i].TensorIndex);
            Assert.Equal(expected[i].Bytes, actual[i].Bytes);
        }
    }

    private static bool SameDims(List<(int TensorIndex, int[] Dims)> a, List<(int TensorIndex, int[] Dims)> b) =>
        a.Count == b.Count && a.Zip(b).All(p => p.First.TensorIndex == p.Second.TensorIndex && p.First.Dims.SequenceEqual(p.Second.Dims));

    [Fact]
    public void KeepsOrderOfSpecializations()
    {
        using var model = MagicModel();
        var entries = PrefillEntries(model, "prefill_128", 128);
        entries.AddRange(PrefillEntries(model, "prefill_1280", 1280));
        var result = ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, Configs, entries);
        Assert.Equal(2, result.Count);
        Assert.Equal("prefill_128", result[0].Subgraph.SignatureKey);
        Assert.Equal("prefill_1280", result[1].Subgraph.SignatureKey);
        Assert.False(SameDims(result[0].Subgraph.TensorDims, result[1].Subgraph.TensorDims));
    }

    [Fact]
    public void ConfiguredTargetsNeedNoOverrides()
    {
        // The new signature is patched like its source when the magic numbers of the model are replaced.
        using var model = MagicModel();
        var result = ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, Configs, PrefillEntries(model, "prefill_copy", PrefillLength));
        Assert.Single(result);
        Assert.Empty(result[0].Subgraph.TensorDims);
        Assert.Empty(result[0].Subgraph.ConstantOverrides);
        Assert.Empty(result[0].Subgraph.InputDims);
        Assert.False(result[0].FullyDelegatedOnly);
    }

    [Fact]
    public void RejectsUnregisteredMagicNumber()
    {
        using var model = MagicModel();
        // Without configs the prefill length is a plain static dimension.
        Assert.Equal(LiteRtStatus.ErrorUnsupported,
            StatusOf(() => ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, null, PrefillEntries(model, "prefill_128", 128))));
        // The same when the config is registered for other signatures only.
        var decodeOnly = new MagicNumberConfigs([new(PrefillMagicNumber, PrefillLength, "decode")]);
        Assert.Equal(LiteRtStatus.ErrorUnsupported,
            StatusOf(() => ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, decodeOnly, PrefillEntries(model, "prefill_128", 128))));
    }

    [Fact]
    public void RejectsMagicNumberAsItsOwnTarget()
    {
        // Asking for the shapes stored in the model would silently give those of the configured targets instead.
        using var model = MagicModel();
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() =>
            ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, Configs, PrefillEntries(model, "prefill_raw", PrefillMagicNumber))));
    }

    [Fact]
    public void RejectsInvalidEntries()
    {
        using var model = MagicModel();
        var valid = PrefillEntries(model, "prefill_128", 128);
        void Rejected(List<ShapeEntry> entries) => Assert.Equal(LiteRtStatus.ErrorInvalidArgument,
            StatusOf(() => ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, Configs, entries)));

        Rejected([.. valid.Select(e => e with { SourceSignatureKey = "no_such_signature" })]);
        Rejected([.. valid.Select(e => e with { NewSignatureKey = "decode" })]);
        Rejected([valid[0] with { InputName = "no_such_input" }, .. valid.Skip(1)]);
        Rejected([valid[0] with { Dims = [.. valid[0].Dims, 1] }, .. valid.Skip(1)]);
        Rejected([valid[0] with { Dims = [-1, .. valid[0].Dims.Skip(1)] }, .. valid.Skip(1)]);
        // The same input twice.
        Rejected([.. valid, valid[0]]);
        Rejected([.. valid.Select(e => e with { NewSignatureKey = "" })]);
        // Inputs of one new signature from two source signatures.
        Rejected([.. valid, valid[0] with { SourceSignatureKey = "decode" }]);
    }

    [Fact]
    public void RejectsInconsistentTargets()
    {
        // The same magic number cannot have two targets in one specialization.
        using var model = MagicModel();
        var entries = PrefillEntries(model, "prefill_128", 128);
        var other = PrefillEntries(model, "prefill_128", 256);
        if (entries.Count < 2) return; // Needs two inputs with the prefill magic number.
        entries[^1] = other[^1];
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument,
            StatusOf(() => ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, Configs, entries)));
    }

    [Fact]
    public void AppendsSignaturesToModel()
    {
        using var model = MagicModel();
        var entries = PrefillEntries(model, "prefill_128", 128);
        entries.AddRange(PrefillEntries(model, "prefill_1280", 1280));
        var result = ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, Configs, entries);
        int numSignatures = model.NumSignatures;
        int prefillIndex = model.GetSignatureIndex("prefill");
        var sourceInputType = model.GetInputTensorType(prefillIndex, 0);
        ShapeSpecializationUtils.AppendSignaturesWithSpecializedShapes(model, result, FakeShapeOf);
        Assert.Equal(numSignatures + 2, model.NumSignatures);
        var prefill = model.GetSignature("prefill");
        string[] newKeys = ["prefill_128", "prefill_1280"];
        for (int i = 0; i < 2; i++)
        {
            var added = model.GetSignature(numSignatures + i);
            Assert.Equal(newKeys[i], added.Key);
            Assert.Equal(prefill.InputNames, added.InputNames);
            Assert.Equal(prefill.OutputNames, added.OutputNames);
            // Its tensors have the source's element types and the shapes of `shapeOf`.
            for (int j = 0; j < prefill.InputNames.Count; j++)
            {
                var type = model.GetInputTensorType(numSignatures + i, j);
                Assert.Equal(model.GetInputTensorType(prefillIndex, j).ElementType, type.ElementType);
                Assert.Equal([7, 1], type.Layout.Dimensions);
                Assert.Equal(type, model.GetInputTensorType(numSignatures + i, prefill.InputNames[j]));
            }
            for (int j = 0; j < prefill.OutputNames.Count; j++)
            {
                var type = model.GetOutputTensorType(numSignatures + i, j);
                Assert.Equal(model.GetOutputTensorType(prefillIndex, j).ElementType, type.ElementType);
                Assert.Equal([7, 2], type.Layout.Dimensions);
            }
        }
        // The source keeps its shapes.
        Assert.Equal(sourceInputType.Layout.Dimensions, model.GetInputTensorType(prefillIndex, 0).Layout.Dimensions);
        // The new keys are now taken.
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument,
            StatusOf(() => ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, Configs, entries)));
    }

    /// <summary>A failure leaves the model as it was, also when it comes after signatures that could be added.</summary>
    [Fact]
    public void AppendFailureKeepsModel()
    {
        using var model = MagicModel();
        var entries = PrefillEntries(model, "prefill_128", 128);
        entries.AddRange(PrefillEntries(model, "prefill_1280", 1280));
        var result = ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, Configs, entries);
        int numSignatures = model.NumSignatures;

        // No shape for the outputs of the second signature.
        Assert.Equal(LiteRtStatus.ErrorNotFound, StatusOf(() => ShapeSpecializationUtils.AppendSignaturesWithSpecializedShapes(model, result,
            (key, _, isInput) => key == "prefill_1280" && !isInput ? throw new LiteRtException(LiteRtStatus.ErrorNotFound, "No shape") : [7])));
        Assert.Equal(numSignatures, model.NumSignatures);

        // A shape whose rank is too high.
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => ShapeSpecializationUtils.AppendSignaturesWithSpecializedShapes(model, result,
            (key, _, _) => Enumerable.Repeat(7, key == "prefill_1280" ? 8 + 1 : 1).ToArray())));
        Assert.Equal(numSignatures, model.NumSignatures);

        // The same new key twice.
        var sameKey = new List<SubgraphWithSpecializedShapes>
        {
            result[0],
            new() { Subgraph = Clone(result[1].Subgraph, result[0].Subgraph.SignatureKey) },
        };
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => ShapeSpecializationUtils.AppendSignaturesWithSpecializedShapes(model, sameKey, FakeShapeOf)));
        Assert.Equal(numSignatures, model.NumSignatures);

        // An empty new key.
        var emptyKey = new List<SubgraphWithSpecializedShapes> { result[0], new() { Subgraph = Clone(result[1].Subgraph, "") } };
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => ShapeSpecializationUtils.AppendSignaturesWithSpecializedShapes(model, emptyKey, FakeShapeOf)));
        Assert.Equal(numSignatures, model.NumSignatures);
    }

    private static InterpreterBuilder.SubgraphSpecialization Clone(InterpreterBuilder.SubgraphSpecialization s, string key) => new()
    {
        SourceSubgraphIndex = s.SourceSubgraphIndex, SignatureKey = key, SourceSignatureKey = s.SourceSignatureKey,
        InputDims = s.InputDims, TensorDims = s.TensorDims, ConstantOverrides = s.ConstantOverrides,
    };

    private static Model CompositeModel() => Model.CreateFromBuffer(File.ReadAllBytes(TestModel("magic_number_composite.tflite")));

    [Fact]
    public void MagicNumberInDecompositionNeedsFullDelegation()
    {
        using var model = CompositeModel();
        // The second magic number is used by an attribute of a composite op, which all instances share. It keeps its
        // configured target, so it is no obstacle.
        var configs = new MagicNumberConfigs([new(CompositeMagicNumber, 128, null), new(CompositeAttributeMagicNumber, 4096, null)]);
        var result = ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, configs, [new("serving_default", "serving_64", "x", [1, 64, 8])]);
        Assert.Single(result);
        Assert.True(result[0].FullyDelegatedOnly);
    }

    [Fact]
    public void EmptySourceKeyIsFirstSignature()
    {
        using var model = CompositeModel();
        var configs = new MagicNumberConfigs([new(CompositeMagicNumber, 128, null)]);
        // Both entries name "serving_default".
        var result = ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, configs,
            [new("", "serving_64", "x", [1, 64, 8]), new("serving_default", "serving_64", "scale", [8])]);
        Assert.Single(result);
        Assert.Equal("serving_default", result[0].Subgraph.SourceSignatureKey);
        Assert.NotEmpty(result[0].Subgraph.TensorDims);
    }

    /// <summary>The composite model with the first dimension of input "x" (1 x 131 x 8) replaced by
    /// <paramref name="dim"/>, written to its flatbuffer.</summary>
    private static Model CompositeModelWithFirstDim(int dim)
    {
        var model = CompositeModel();
        var signature = model.GetSignature("serving_default");
        // Input 0 is "x": signature inputs are in the subgraph's order.
        Assert.Equal("x", signature.InputNames[0]);
        int x = signature.Inputs[0].Index;
        var shape = model.FlatBuffer.Model.Subgraphs[signature.SubgraphIndex].Tensors[x].Shape;
        Unsafe.AsRef(in MemoryMarshal.GetReference(shape)) = dim;
        Assert.Equal(dim, Dims(model, signature, x)[0]);
        return model;
    }

    [Fact]
    public void DynamicAndMagicDimsInOneInput()
    {
        using var model = CompositeModelWithFirstDim(-1);
        var configs = new MagicNumberConfigs([new(CompositeMagicNumber, 128, null)]);
        var result = ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, configs, [new("serving_default", "serving_64", "x", [2, 64, 8])]);
        Assert.Single(result);
        var spec = result[0].Subgraph;
        Assert.Single(spec.InputDims);
        Assert.Equal(0, spec.InputDims[0].Position);
        Assert.Equal([2, 64, 8], spec.InputDims[0].Dims);
        // The magic number got its new target in the rest of the subgraph.
        Assert.NotEmpty(spec.TensorDims);
        Assert.True(result[0].FullyDelegatedOnly);
        // The magic dimension is checked like that of a static input.
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, configs,
            [new("serving_default", "serving_raw", "x", [2, (int)CompositeMagicNumber, 8])])));
    }

    [Fact]
    public void RejectsDimThatIsNoMultiple()
    {
        // The first dimension is twice the magic number, so it stays even.
        using var model = CompositeModelWithFirstDim(2 * (int)CompositeMagicNumber);
        var configs = new MagicNumberConfigs([new(CompositeMagicNumber, 128, null)]);
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, configs,
            [new("serving_default", "serving_odd", "x", [127, 128, 8])])));
    }

    [Fact]
    public void IgnoresSmallMagicNumber()
    {
        // Magic numbers are greater than 10: 2 is not one, so the last dimension of input "x", 8, is a plain dimension
        // and not 4 times a magic number.
        using var model = CompositeModel();
        var configs = new MagicNumberConfigs([new(2, 4, null)]);
        Assert.Equal(LiteRtStatus.ErrorUnsupported, StatusOf(() => ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, configs,
            [new("serving_default", "serving_wide", "x", [1, (int)CompositeMagicNumber, 16])])));
    }

    [Fact]
    public void DynamicInputUsesInputDims()
    {
        using var model = Model.CreateFromFile(TestModel("simple_add_dynamic_shape_signature.tflite"));
        // Both inputs are ? x 128 x 4.
        var result = ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, null,
            [new("serving_default", "batch_2", "arg0", [2, 128, 4]), new("serving_default", "batch_2", "arg1", [2, 128, 4])]);
        Assert.Single(result);
        var spec = result[0].Subgraph;
        Assert.Equal(2, spec.InputDims.Count);
        Assert.Equal((0, [2, 128, 4]), (spec.InputDims[0].Position, spec.InputDims[0].Dims), new DimsComparer());
        Assert.Equal((1, [2, 128, 4]), (spec.InputDims[1].Position, spec.InputDims[1].Dims), new DimsComparer());
        Assert.Empty(spec.TensorDims);
        Assert.False(result[0].FullyDelegatedOnly);
    }

    private sealed class DimsComparer : IEqualityComparer<(int, int[])>
    {
        public bool Equals((int, int[]) x, (int, int[]) y) => x.Item1 == y.Item1 && x.Item2.SequenceEqual(y.Item2);
        public int GetHashCode((int, int[]) obj) => obj.Item1;
    }

    [Fact]
    public void RejectsInvalidDynamicEntries()
    {
        using var model = Model.CreateFromFile(TestModel("simple_add_dynamic_shape_signature.tflite"));
        // Every dynamic input needs a shape.
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() =>
            ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, null, [new("serving_default", "batch_2", "arg0", [2, 128, 4])])));
        // A static dimension that is not a magic number cannot change.
        Assert.Equal(LiteRtStatus.ErrorUnsupported, StatusOf(() =>
            ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, null, [new("serving_default", "batch_2", "arg0", [2, 64, 4])])));
    }

    [Fact]
    public void RejectsModelWithoutSignatures()
    {
        using var model = Model.CreateFromFile(TestModel("simple_add_dynamic_shape.tflite"));
        // The only signature is the placeholder of the model's main subgraph.
        var placeholder = model.GetSignature(0);
        Assert.Equal(Model.DefaultSignatureKey, placeholder.Key);
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, null,
            [new(placeholder.Key, "batch_2", placeholder.InputNames[0], [2, 128, 4])])));
        // An empty source key does not name the placeholder either.
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => ShapeSpecializationUtils.BuildSubgraphsWithSpecializedShapes(model, null,
            [new("", "batch_2", placeholder.InputNames[0], [2, 128, 4])])));
    }

    // ------------------------------------------------------------------ litert_compiler_options_test.cc

    [Fact]
    public void AddShapeSpecializationValidatesItsArguments()
    {
        var options = new CompilerOptions();
        options.AddShapeSpecialization("decode", "decode_128", [("tokens", [1, 128]), ("positions", [1, 128])]);
        options.AddShapeSpecializationInputShape("decode", "decode_512", "tokens", [1, 512]);
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => options.AddShapeSpecialization("decode", "decode_0", [])));
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => options.AddShapeSpecialization("decode", "", [("tokens", [1, 128])])));
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => options.AddShapeSpecialization("decode", "d", [("tokens", [1, -1])])));
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => options.AddShapeSpecialization("de@code", "d", [("tokens", [1])])));
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => options.AddShapeSpecialization("decode", "d", [("to\"kens", [1])])));
        // "decode@decode_128@tokens@1:128", "decode@decode_128@positions@1:128", "decode@decode_512@tokens@1:512".
        Assert.Equal(
            [new ShapeEntry("decode", "decode_128", "tokens", [1, 128]), new ShapeEntry("decode", "decode_128", "positions", [1, 128]),
             new ShapeEntry("decode", "decode_512", "tokens", [1, 512])],
            options.ShapeSpecializations.ToArray(), new EntryComparer());
    }

    private sealed class EntryComparer : IEqualityComparer<ShapeEntry>
    {
        public bool Equals(ShapeEntry? x, ShapeEntry? y) => x!.SourceSignatureKey == y!.SourceSignatureKey &&
            x.NewSignatureKey == y.NewSignatureKey && x.InputName == y.InputName && x.Dims.SequenceEqual(y.Dims);
        public int GetHashCode(ShapeEntry obj) => obj.InputName.GetHashCode();
    }

    // ------------------------------------------------------------------ litert_compiled_model_shape_specialization_test.cc

    // Small lengths keep the memory of the test low.
    private const long CompiledContextLength = 1280;
    private const long CompiledPrefillLength = 256;
    private const long ShortPrefillLength = 128;

    private static Environment MagicEnvironment(params MagicNumberConfig[] configs) =>
        Environment.Create([new(EnvironmentOptions.Tag.MagicNumberConfigs, new MagicNumberConfigs(configs))]);

    private static MagicNumberConfig[] MagicModelConfigs(long prefillLength) =>
        [new(ContextMagicNumber, CompiledContextLength, null), new(PrefillMagicNumber, prefillLength, "prefill")];

    /// <summary>Reads a test model into memory: replacing magic numbers writes to the model.</summary>
    private static Model ReadModel(string name) => Model.CreateFromBuffer(File.ReadAllBytes(TestModel(name)));

    private static List<(string Name, int[] Dims)> InputShapes(CompiledModel compiled, string signatureKey)
    {
        int index = compiled.Model.GetSignatureIndex(signatureKey);
        var names = compiled.GetSignatureInputNames(signatureKey);
        return [.. names.Select((n, i) => (n, compiled.GetInputTensorLayout(index, i).Dimensions))];
    }

    /// <summary>The names and dims of the inputs (or outputs) of a signature as the model's signature reports them.</summary>
    private static List<(string Name, int[] Dims)> SignatureShapes(CompiledModel compiled, string signatureKey, bool inputs)
    {
        var model = compiled.Model;
        int index = model.GetSignatureIndex(signatureKey);
        var signature = model.GetSignature(index);
        return inputs
            ? [.. signature.InputNames.Select(n => (n, model.GetInputTensorType(index, n).Layout.Dimensions))]
            : [.. signature.OutputNames.Select(n => (n, model.GetOutputTensorType(index, n).Layout.Dimensions))];
    }

    private static void AssertShapes(List<(string Name, int[] Dims)> expected, List<(string Name, int[] Dims)> actual)
    {
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++)
        {
            Assert.Equal(expected[i].Name, actual[i].Name);
            Assert.Equal(expected[i].Dims, actual[i].Dims);
        }
    }

    private static bool SameShapes(List<(string Name, int[] Dims)> a, List<(string Name, int[] Dims)> b) =>
        a.Count == b.Count && a.Zip(b).All(p => p.First.Name == p.Second.Name && p.First.Dims.SequenceEqual(p.Second.Dims));

    /// <summary>The same deterministic contents for buffers of the same type (zero is valid for token ids).</summary>
    private static void Fill(TensorBuffer buffer)
    {
        var bytes = new byte[buffer.PackedSize];
        if (buffer.TensorType.ElementType == ElementType.Float32)
        {
            var floats = MemoryMarshal.Cast<byte, float>(bytes);
            for (int i = 0; i < floats.Length; i++) floats[i] = i % 7 * 0.25f - 0.5f;
        }
        buffer.Write<byte>(bytes);
    }

    private static List<byte[]> RunSignature(CompiledModel compiled, string signatureKey)
    {
        var inputs = compiled.CreateInputBuffers(signatureKey);
        var outputs = compiled.CreateOutputBuffers(signatureKey);
        foreach (var input in inputs) Fill(input);
        compiled.Run(signatureKey, inputs, outputs);
        var results = outputs.Select(o => o.ToArray<byte>()).ToList();
        foreach (var b in inputs.Concat(outputs)) b.Dispose();
        return results;
    }

    private static Options CpuOptions() => new() { HardwareAccelerators = HardwareAccelerator.Cpu };

    [Fact]
    public void AddsStaticSignature()
    {
        // Reference: "prefill" with the short prefill length replaced in place.
        using var referenceModel = ReadModel("model_magic_test.tflite");
        using var reference = CompiledModel.Create(MagicEnvironment(MagicModelConfigs(ShortPrefillLength)), referenceModel, CpuOptions());
        var shortShapes = InputShapes(reference, "prefill");

        // "prefill" keeps the configured prefill length and "prefill_short" is added for the short one.
        using var model = ReadModel("model_magic_test.tflite");
        var options = CpuOptions();
        options.Compiler.AddShapeSpecialization("prefill", "prefill_short", shortShapes);
        using var compiled = CompiledModel.Create(MagicEnvironment(MagicModelConfigs(CompiledPrefillLength)), model, options);

        // The new signature comes after those of the model.
        Assert.Equal(reference.Model.NumSignatures + 1, compiled.Model.NumSignatures);
        Assert.Equal(reference.Model.NumSignatures, compiled.Model.GetSignatureIndex("prefill_short"));
        Assert.Equal(reference.GetSignatureInputNames("prefill"), compiled.GetSignatureInputNames("prefill_short"));

        // It has the requested shapes, and its source keeps its own.
        var addedShapes = InputShapes(compiled, "prefill_short");
        AssertShapes(shortShapes, addedShapes);
        var sourceShapes = InputShapes(compiled, "prefill");
        Assert.False(SameShapes(sourceShapes, shortShapes));

        // Their signatures report the same.
        AssertShapes(shortShapes, SignatureShapes(compiled, "prefill_short", inputs: true));
        AssertShapes(sourceShapes, SignatureShapes(compiled, "prefill", inputs: true));
        AssertShapes(SignatureShapes(reference, "prefill", inputs: false), SignatureShapes(compiled, "prefill_short", inputs: false));

        // It computes what the reference computes.
        var expectedOutputs = RunSignature(reference, "prefill");
        var outputs = RunSignature(compiled, "prefill_short");
        Assert.NotEmpty(outputs);
        Assert.Equal(expectedOutputs, outputs);

        // The source still runs, with larger outputs.
        var sourceOutputs = RunSignature(compiled, "prefill");
        Assert.NotEqual(expectedOutputs, sourceOutputs);
    }

    [Fact]
    public void AddsStaticSignatureOfDynamicOne()
    {
        var options = CpuOptions();
        // "serving_default" adds "arg0" and "arg1", both ? x 128 x 4.
        List<(string Name, int[] Dims)> shapes = [("arg0", [2, 128, 4]), ("arg1", [2, 128, 4])];
        options.Compiler.AddShapeSpecialization("serving_default", "batch_2", shapes);
        using var model = Model.CreateFromFile(TestModel("simple_add_dynamic_shape_signature.tflite"));
        using var compiled = CompiledModel.Create(Environment.Create(), model, options);

        AssertShapes(shapes, InputShapes(compiled, "batch_2"));
        // Its signature reports the static shapes, while its source stays dynamic.
        AssertShapes(shapes, SignatureShapes(compiled, "batch_2", inputs: true));
        var outputShapes = SignatureShapes(compiled, "batch_2", inputs: false);
        Assert.Single(outputShapes);
        Assert.Equal([2, 128, 4], outputShapes[0].Dims);
        var sourceShapes = SignatureShapes(compiled, "serving_default", inputs: true);
        Assert.Equal(2, sourceShapes.Count);
        Assert.Equal([-1, 128, 4], sourceShapes[0].Dims);

        // Both inputs are filled alike, so the output is twice the input.
        var inputs = compiled.CreateInputBuffers("batch_2");
        var outputs = compiled.CreateOutputBuffers("batch_2");
        Assert.Equal(2, inputs.Length);
        Assert.Single(outputs);
        Fill(inputs[0]);
        Fill(inputs[1]);
        compiled.Run("batch_2", inputs, outputs);
        const int numElements = 2 * 128 * 4;
        Assert.Equal(numElements * sizeof(float), outputs[0].PackedSize);
        var input = inputs[0].ToArray<float>();
        var output = outputs[0].ToArray<float>();
        for (int i = 0; i < numElements; i++) Assert.Equal(2 * input[i], output[i]);
        foreach (var b in inputs.Concat(outputs)) b.Dispose();
    }

    [Fact]
    public void NewSignatureMustBeSelected()
    {
        List<(string Name, int[] Dims)> shapes = [("arg0", [2, 128, 4]), ("arg1", [2, 128, 4])];

        // Selecting only the source leaves the new signature without any use.
        {
            var options = CpuOptions();
            options.Compiler.AddShapeSpecialization("serving_default", "batch_2", shapes);
            options.Runtime.SetSelectedSignatures(["serving_default"]);
            using var model = Model.CreateFromFile(TestModel("simple_add_dynamic_shape_signature.tflite"));
            Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => CompiledModel.Create(Environment.Create(), model, options).Dispose()));
            // The model was not changed.
            Assert.Equal(1, model.NumSignatures);
        }

        // The new signature can be selected by its key, even without its source.
        {
            var options = CpuOptions();
            options.Compiler.AddShapeSpecialization("serving_default", "batch_2", shapes);
            options.Runtime.SetSelectedSignatures(["batch_2"]);
            using var model = Model.CreateFromFile(TestModel("simple_add_dynamic_shape_signature.tflite"));
            using var compiled = CompiledModel.Create(Environment.Create(), model, options);
            AssertShapes(shapes, InputShapes(compiled, "batch_2"));
            Assert.Single(RunSignature(compiled, "batch_2"));
            Assert.Equal(LiteRtStatus.ErrorNotFound, StatusOf(() => RunSignature(compiled, "serving_default")));
        }
    }

    [Fact]
    public void InvalidSpecializationFailsCreate()
    {
        var options = CpuOptions();
        options.Compiler.AddShapeSpecialization("no_such_signature", "prefill_short", [("tokens", [1, 128])]);
        using var model = ReadModel("model_magic_test.tflite");
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument,
            StatusOf(() => CompiledModel.Create(MagicEnvironment(MagicModelConfigs(CompiledPrefillLength)), model, options).Dispose()));
    }

    /// <summary>A decomposition is shared by all instances of a subgraph, so a new signature that would need a different
    /// one must not execute it. On CPU it would.</summary>
    [Fact]
    public void DecompositionWithMagicNumberNeedsFullDelegation()
    {
        var options = CpuOptions();
        options.Compiler.AddShapeSpecialization("serving_default", "serving_64", [("x", [1, 64, 8])]);
        using var model = ReadModel("magic_number_composite.tflite");
        Assert.Equal(LiteRtStatus.ErrorUnsupported,
            StatusOf(() => CompiledModel.Create(MagicEnvironment(new MagicNumberConfig(CompositeMagicNumber, 128, null)), model, options).Dispose()));
    }
}
