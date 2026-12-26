// Port of the ComputeMagicNumberOverrides cases of litert/runtime/magic_number_utils_test.cc: on upstream's
// model_magic_test.tflite and magic_number_composite.tflite, and on the small models the upstream test builds in memory
// (ComputeMagicNumberOverridesInMemoryTest, DecompositionTest), which tools/golden/make_specialization_test_models.py
// writes as flatbuffers (testdata/specialization/overrides_*, decomposition_*).
using System.Runtime.InteropServices;
using LiteRT.Schema.Tflite;
using Xunit;

namespace LiteRT.Tests;

public sealed class MagicNumberOverridesTests
{
    private static string Upstream(string name) => Path.Combine(AppContext.BaseDirectory, "testdata", "upstream", name);
    private static string Small(string name) => Path.Combine(AppContext.BaseDirectory, "testdata", "specialization", name + ".tflite");

    private const long ContextMagicNumber = 8209;
    private const long PrefillMagicNumber = 4099;
    private const long DecodeBatchMagicNumber = 11;

    private static Model LoadModel() => Model.CreateFromFile(Upstream("model_magic_test.tflite"));

    private static int SignatureSubgraph(Model model, string key) => model.GetSignature(key).SubgraphIndex;

    private static MagicNumberOverrides Compute(Model model, int subgraph, params MagicNumberReplacement[] replacements) =>
        MagicNumberUtils.ComputeMagicNumberOverrides(model, subgraph, replacements);

    private static LiteRtStatus StatusOf(Action action) => Assert.Throws<LiteRtException>(action).Status;

    // SubgraphSnapshot / TakeSnapshot: the dims and, for constants, the contents of every tensor of a subgraph.
    // Port note: the flatbuffer keeps the buffer of a constant whose shape shrank (see MagicNumberUtils), so contents
    // are its leading bytes that fit the tensor's shape, as upstream's resized copy holds.
    private sealed record Snapshot(Dictionary<int, int[]> Dims, Dictionary<int, byte[]> Constants);

    private static Snapshot TakeSnapshot(Model model, int subgraphIndex)
    {
        var fb = model.FlatBuffer;
        var subgraph = fb.Model.Subgraphs[subgraphIndex];
        var dims = new Dictionary<int, int[]>();
        var constants = new Dictionary<int, byte[]>();
        for (int t = 0; t < subgraph.Tensors.Length; t++)
        {
            var tensor = subgraph.Tensors[t];
            dims[t] = MagicNumberUtils.LayoutDims(tensor).ToArray();
            if (tensor.Buffer == 0) continue;
            var data = fb.GetBufferData(fb.Model.Buffers[(int)tensor.Buffer]);
            if (data.IsEmpty) continue;
            ulong size = (ulong)data.Length;
            try { size = Math.Min(size, MagicNumberUtils.TensorByteSize(tensor.Type, dims[t])); }
            catch (LiteRtException) { }
            constants[t] = data[..(int)size].ToArray();
        }
        return new Snapshot(dims, constants);
    }

    // ApplyOverrides: every override must be of a tensor of the snapshot, the only one for it, and a change.
    private static Snapshot ApplyOverrides(Snapshot snapshot, MagicNumberOverrides overrides)
    {
        var dims = new Dictionary<int, int[]>(snapshot.Dims);
        var constants = new Dictionary<int, byte[]>(snapshot.Constants);
        var seen = new HashSet<int>();
        foreach (var (index, d) in overrides.TensorDims)
        {
            Assert.True(snapshot.Dims.TryGetValue(index, out var old) && !old.SequenceEqual(d) && seen.Add(index),
                $"unexpected dims override of tensor {index}");
            dims[index] = d;
        }
        seen.Clear();
        foreach (var (index, bytes) in overrides.ConstantOverrides)
        {
            Assert.True(snapshot.Constants.TryGetValue(index, out var old) && !old.SequenceEqual(bytes) && seen.Add(index),
                $"unexpected constant override of tensor {index}");
            constants[index] = bytes;
        }
        return new Snapshot(dims, constants);
    }

    private static int CountMismatches(Snapshot expected, Snapshot actual)
    {
        int mismatches = expected.Dims.Count != actual.Dims.Count ? 1 : 0;
        foreach (var (index, d) in expected.Dims)
            if (!actual.Dims.TryGetValue(index, out var a) || !a.SequenceEqual(d)) mismatches++;
        mismatches += expected.Constants.Count != actual.Constants.Count ? 1 : 0;
        foreach (var (index, bytes) in expected.Constants)
            if (!actual.Constants.TryGetValue(index, out var a) || !a.AsSpan().SequenceEqual(bytes)) mismatches++;
        return mismatches;
    }

    private static Environment Env(params MagicNumberConfig[] configs) =>
        Environment.Create([new(EnvironmentOptions.Tag.MagicNumberConfigs, new MagicNumberConfigs(configs))]);

    [Fact]
    public void ComputeMagicNumberOverrides_MatchesReplacingInPlace()
    {
        using var model = LoadModel();
        int prefill = SignatureSubgraph(model, "prefill"), decode = SignatureSubgraph(model, "decode");
        var prefillBefore = TakeSnapshot(model, prefill);
        var decodeBefore = TakeSnapshot(model, decode);
        var prefillOverrides = Compute(model, prefill, new(ContextMagicNumber, 8192), new(PrefillMagicNumber, 4096));
        var decodeOverrides = Compute(model, decode, new(ContextMagicNumber, 8192), new(DecodeBatchMagicNumber, 10));
        Assert.NotEmpty(prefillOverrides.TensorDims);
        Assert.NotEmpty(prefillOverrides.ConstantOverrides);
        Assert.NotEmpty(decodeOverrides.TensorDims);
        Assert.NotEmpty(decodeOverrides.ConstantOverrides);
        Assert.False(prefillOverrides.CompositeDecompositionsHaveMagicNumbers);
        Assert.False(decodeOverrides.CompositeDecompositionsHaveMagicNumbers);

        // Computing the overrides leaves the model alone.
        Assert.Equal(0, CountMismatches(prefillBefore, TakeSnapshot(model, prefill)));
        Assert.Equal(0, CountMismatches(decodeBefore, TakeSnapshot(model, decode)));
        Assert.False(model.FlatbufferModified);

        // Replacing the same magic numbers in place gives the overridden subgraphs.
        var env = Env(new(ContextMagicNumber, 8192, null), new(PrefillMagicNumber, 4096, "prefill"),
            new(DecodeBatchMagicNumber, 10, "decode"));
        Assert.True(MagicNumberUtils.ReplaceMagicNumbersIfAny(env, model) > 0);
        Assert.Equal(0, CountMismatches(ApplyOverrides(prefillBefore, prefillOverrides), TakeSnapshot(model, prefill)));
        Assert.Equal(0, CountMismatches(ApplyOverrides(decodeBefore, decodeOverrides), TakeSnapshot(model, decode)));
    }

    [Fact]
    public void ComputeMagicNumberOverrides_SeveralTargets()
    {
        using var model = LoadModel();
        int prefill = SignatureSubgraph(model, "prefill");
        var o128 = Compute(model, prefill, new MagicNumberReplacement(PrefillMagicNumber, 128));
        var o512 = Compute(model, prefill, new MagicNumberReplacement(PrefillMagicNumber, 512));
        // The same tensors change, to different shapes.
        Assert.Equal(o128.TensorDims.Count, o512.TensorDims.Count);
        Assert.NotEmpty(o128.TensorDims);
        for (int i = 0; i < o128.TensorDims.Count; i++)
        {
            Assert.Equal(o128.TensorDims[i].TensorIndex, o512.TensorDims[i].TensorIndex);
            Assert.NotEqual(o128.TensorDims[i].Dims, o512.TensorDims[i].Dims);
        }
    }

    [Fact]
    public void ComputeMagicNumberOverrides_NoMagicNumber()
    {
        using var model = LoadModel();
        var overrides = Compute(model, SignatureSubgraph(model, "prefill"), new MagicNumberReplacement(DecodeBatchMagicNumber, 10));
        Assert.Empty(overrides.TensorDims);
        Assert.Empty(overrides.ConstantOverrides);
    }

    [Fact]
    public void ComputeMagicNumberOverrides_InvalidReplacement()
    {
        using var model = LoadModel();
        int prefill = SignatureSubgraph(model, "prefill");
        // Magic numbers are greater than 10, targets positive.
        foreach (var r in new MagicNumberReplacement[]
                 {
                     new(0, 128), new(1, 128), new(7, 128), new(10, 128), new(-PrefillMagicNumber, 128), new(PrefillMagicNumber, 0),
                     new(PrefillMagicNumber, -1),
                 })
            Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => Compute(model, prefill, r)));
    }

    [Fact]
    public void ComputeMagicNumberOverrides_TargetOverflows()
    {
        using var model = LoadModel();
        int prefill = SignatureSubgraph(model, "prefill");
        // The replaced value does not fit a tensor dimension.
        foreach (long target in new[] { (long)int.MaxValue + 1, long.MaxValue })
            Assert.Equal(LiteRtStatus.ErrorInvalidArgument,
                StatusOf(() => Compute(model, prefill, new MagicNumberReplacement(PrefillMagicNumber, target))));
    }

    // The target of the first replacement is a multiple of the second magic number, which must not apply to it: not in
    // the same value, and not when a shape parameter is used by several ops.
    [Fact]
    public void TargetIsNotReplacedAgain()
    {
        using var model = LoadModel();
        int prefill = SignatureSubgraph(model, "prefill");
        var before = TakeSnapshot(model, prefill);
        const long prefillTarget = 2 * ContextMagicNumber, contextTarget = 8192;
        var overrides = Compute(model, prefill, new(PrefillMagicNumber, prefillTarget), new(ContextMagicNumber, contextTarget));
        int numPrefill = 0, numContext = 0;
        long Replaced(long value)
        {
            if (value % PrefillMagicNumber == 0 && value != 0)
            {
                ++numPrefill;
                return value / PrefillMagicNumber * prefillTarget;
            }
            if (value % ContextMagicNumber == 0 && value != 0)
            {
                ++numContext;
                return value / ContextMagicNumber * contextTarget;
            }
            return value;
        }
        foreach (var (index, dims) in overrides.TensorDims)
        {
            var old = before.Dims[index];
            Assert.Equal(old.Length, dims.Length);
            for (int i = 0; i < dims.Length; i++) Assert.Equal(Replaced(old[i]), dims[i]);
        }
        Assert.True(numPrefill > 0);
        Assert.True(numContext > 0);

        // Shape parameters keep their size; a constant whose own shape changed is cut instead.
        numPrefill = numContext = 0;
        var tensors = model.FlatBuffer.Model.Subgraphs[prefill].Tensors;
        foreach (var (index, bytes) in overrides.ConstantOverrides)
        {
            var old = before.Constants[index];
            if (tensors[index].Type != TensorType.Int32 || bytes.Length != old.Length) continue;
            var oldValues = MemoryMarshal.Cast<byte, int>(old);
            var newValues = MemoryMarshal.Cast<byte, int>(bytes);
            for (int i = 0; i < newValues.Length; i++) Assert.Equal(Replaced(oldValues[i]), newValues[i]);
        }
        Assert.True(numPrefill > 0);
        Assert.True(numContext > 0);

        // Replacing in place does the same.
        Assert.True(MagicNumberUtils.ReplaceMagicNumbersIfAny(
            Env(new(PrefillMagicNumber, prefillTarget, "prefill"), new(ContextMagicNumber, contextTarget, null)), model) > 0);
        Assert.Equal(0, CountMismatches(ApplyOverrides(before, overrides), TakeSnapshot(model, prefill)));
    }

    // ------------------------------------------------------------------ ComputeMagicNumberOverridesInMemoryTest
    private const long Magic = 131, OtherMagic = 257;

    private static T[] ValuesOf<T>(byte[] bytes) where T : unmanaged => MemoryMarshal.Cast<byte, T>(bytes).ToArray();

    [Fact]
    public void SharedShapeParameter()
    {
        using var model = Model.CreateFromFile(Small("overrides_shared_shape_parameter"));
        // Used by two RESHAPEs; the target of the first replacement is a multiple of the second magic number.
        var overrides = Compute(model, 0, new(Magic, 2 * OtherMagic), new(OtherMagic, 256));
        Assert.Empty(overrides.TensorDims);
        Assert.Single(overrides.ConstantOverrides);
        Assert.Equal(0, overrides.ConstantOverrides[0].TensorIndex);
        Assert.Equal([1, (int)(2 * OtherMagic), 256], ValuesOf<int>(overrides.ConstantOverrides[0].Bytes));
    }

    [Fact]
    public void NegativeMultiples()
    {
        using var model = Model.CreateFromFile(Small("overrides_negative_multiples"));
        var overrides = Compute(model, 0, new MagicNumberReplacement(Magic, 128));
        Assert.Single(overrides.ConstantOverrides);
        Assert.Equal([-1L, -128, -3 * 128], ValuesOf<long>(overrides.ConstantOverrides[0].Bytes));
    }

    [Theory]
    [InlineData("overrides_int64_pos")]
    [InlineData("overrides_int64_neg")]
    public void Int64ParameterOverflows(string name)
    {
        using var model = Model.CreateFromFile(Small(name));
        // The multiplication itself overflows, for positive and negative factors.
        foreach (long target in new[] { long.MaxValue, long.MaxValue / 2 + 1 })
            Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => Compute(model, 0, new MagicNumberReplacement(Magic, target))));
        // The largest target that fits.
        Compute(model, 0, new MagicNumberReplacement(Magic, long.MaxValue / 2));
    }

    [Theory]
    [InlineData("overrides_int32_pos")]
    [InlineData("overrides_int32_neg")]
    public void Int32ParameterOverflows(string name)
    {
        using var model = Model.CreateFromFile(Small(name));
        // Twice the target is just above the largest, or below the smallest, int32.
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument,
            StatusOf(() => Compute(model, 0, new MagicNumberReplacement(Magic, int.MaxValue / 2 + 2))));
    }

    [Fact]
    public void DynamicDimension()
    {
        using var model = Model.CreateFromFile(Small("overrides_dynamic_dimension"));
        // No dims can be set on a tensor that still has a dynamic dimension.
        var overrides = Compute(model, 0, new MagicNumberReplacement(Magic, 128));
        Assert.Single(overrides.TensorDims);
        Assert.Equal(1, overrides.TensorDims[0].TensorIndex);
        Assert.Equal([1, 128], overrides.TensorDims[0].Dims);
    }

    [Fact]
    public void UnloadedExternalConstant()
    {
        using var model = Model.CreateFromFile(Small("overrides_unloaded_external_constant"));
        // A constant in an external buffer has no bytes until the buffer is loaded: its new contents cannot be given.
        Assert.Equal(LiteRtStatus.ErrorUnsupported, StatusOf(() => Compute(model, 0, new MagicNumberReplacement(Magic, 128))));
        // Nothing is asked of it if its shape has no magic number.
        Compute(model, 0, new MagicNumberReplacement(OtherMagic, 128));
    }

    [Fact]
    public void NoReplacements()
    {
        using var model = Model.CreateFromFile(Small("overrides_no_replacements"));
        var overrides = Compute(model, 0);
        Assert.Empty(overrides.TensorDims);
        Assert.Empty(overrides.ConstantOverrides);
    }

    // ------------------------------------------------------------------ DecompositionTest
    private static bool DecompositionFlag(string name, MagicNumberReplacement replacement)
    {
        using var model = Model.CreateFromFile(Small(name));
        return Compute(model, 0, replacement).CompositeDecompositionsHaveMagicNumbers;
    }

    [Fact]
    public void ActivationShapeIsNotReported() =>
        // The shapes of a decomposition follow from the inputs of the composite op.
        Assert.False(DecompositionFlag("decomposition_activation", new(Magic, 128)));

    [Fact]
    public void ConstantShapeIsReported() => Assert.True(DecompositionFlag("decomposition_constant", new(Magic, 128)));

    [Fact]
    public void ShapeParameterIsReported()
    {
        Assert.True(DecompositionFlag("decomposition_shape_parameter", new(Magic, 128)));
        // The model gets this one for all instances.
        Assert.False(DecompositionFlag("decomposition_shape_parameter", new(Magic, 128, AppliedToModel: true)));
    }

    // ------------------------------------------------------------------ ComputeMagicNumberOverridesCompositeTest
    // magic_number_composite.tflite: odml.rms_norm, whose decomposition has a shape parameter with 131, and
    // odml.cache_update, whose attribute cache_size is a multiple of 4099.
    private const long DecompositionMagicNumber = 131, AttributeMagicNumber = 4099, UnusedMagicNumber = 8209;

    private static Model CompositeModel() => Model.CreateFromFile(Upstream("magic_number_composite.tflite"));

    [Fact]
    public void Composite_NoMagicNumber()
    {
        using var model = CompositeModel();
        var overrides = Compute(model, 0, new MagicNumberReplacement(UnusedMagicNumber, 64));
        Assert.False(overrides.CompositeDecompositionsHaveMagicNumbers);
        Assert.Empty(overrides.TensorDims);
        Assert.Empty(overrides.ConstantOverrides);
    }

    [Fact]
    public void Composite_RejectsMagicNumberInCompositeAttribute()
    {
        using var model = CompositeModel();
        Assert.Equal(LiteRtStatus.ErrorUnsupported, StatusOf(() => Compute(model, 0, new MagicNumberReplacement(AttributeMagicNumber, 64))));
    }

    [Fact]
    public void Composite_AcceptsMagicNumberAppliedToModelInCompositeAttribute()
    {
        using var model = CompositeModel();
        // The attribute is the same for all instances if the model gets the replacement too.
        Assert.False(Compute(model, 0, new MagicNumberReplacement(AttributeMagicNumber, 64, AppliedToModel: true))
            .CompositeDecompositionsHaveMagicNumbers);
    }

    [Fact]
    public void Composite_CompositeAttributeOverflows()
    {
        using var model = CompositeModel();
        // cache_size is twice the magic number, so the multiplication overflows.
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument,
            StatusOf(() => Compute(model, 0, new MagicNumberReplacement(AttributeMagicNumber, long.MaxValue))));
    }

    [Fact]
    public void Composite_ReportsMagicNumberInDecompositionShapeParameter()
    {
        using var model = CompositeModel();
        var overrides = Compute(model, 0, new MagicNumberReplacement(DecompositionMagicNumber, 64));
        Assert.True(overrides.CompositeDecompositionsHaveMagicNumbers);
        // The tensors of the main subgraph are overridden; the decomposition itself cannot be.
        Assert.NotEmpty(overrides.TensorDims);
        foreach (var (_, dims) in overrides.TensorDims) Assert.Equal([1, 64, 8], dims);
        Assert.Empty(overrides.ConstantOverrides);
    }
}
