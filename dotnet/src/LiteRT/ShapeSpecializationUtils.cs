// Port of litert/runtime/shape_specialization_utils.{h,cc}: "Add" mode shape specializations, the new signatures that
// CompilerOptions.AddShapeSpecialization asks for (LiteRtCompilerOptionsT::shape_specializations), resolved against the
// model (BuildSubgraphsWithSpecializedShapes) and appended to it once the interpreter has built them
// (AppendSignaturesWithSpecializedShapes).
// Port notes:
// - The model is the flatbuffer (Model): a source signature's tensors are read there, with MagicNumberUtils.LayoutDims
//   as their LiteRtTensorT layout. Every tensor counts as ranked (the flatbuffer path of the port has no unranked
//   tensor type), so the unranked-input check and CheckTensorWithShape's tensor-type check never fail.
// - AppendSignaturesWithSpecializedShapes gives each new signature its own input / output types instead of a
//   LiteRtSubgraphT with copies of the source's tensors (see Signature.InputTypes); quantization parameters stay with
//   the interpreter's tensors (the port's model types carry none), so HasSupportedQuantization is not ported.
using LiteRT.Runtime;

namespace LiteRT;

/// <summary>Port of <c>LiteRtCompilerOptionsShapeSpecializationEntry</c>: the new shape of one input of one new
/// signature.</summary>
internal sealed record ShapeSpecializationEntry(string SourceSignatureKey, string NewSignatureKey, string InputName, int[] Dims);

/// <summary>Port of <c>litert::internal::SubgraphWithSpecializedShapes</c>: the "Add" mode specialization that makes
/// one new signature.</summary>
internal sealed class SubgraphWithSpecializedShapes
{
    /// <summary>In the form the interpreter builder takes.</summary>
    public InterpreterBuilder.SubgraphSpecialization Subgraph { get; init; } = new();

    /// <summary>Whether the new signature is only correct when fully delegated: a magic number is used inside the
    /// decomposition of a composite op, which cannot be specialized and so must never be executed.</summary>
    public bool FullyDelegatedOnly { get; set; }
}

internal static class ShapeSpecializationUtils
{
    // LITERT_TENSOR_MAX_RANK.
    private const int TensorMaxRank = 8;

    private static LiteRtException Fail(LiteRtStatus status, string newKey, string message, string subject = "") =>
        new(status, $"Shape specialization '{newKey}': {message}{subject}");

    private static LiteRtException Invalid(string newKey, string message, string subject = "") =>
        Fail(LiteRtStatus.ErrorInvalidArgument, newKey, message, subject);

    /// <summary>The signature <paramref name="key"/> names, the first of the model if it is empty, or null; never the
    /// placeholder of a model without signatures.</summary>
    private static Signature? FindSourceSignature(Model model, string key)
    {
        Signature? signature = key.Length == 0
            ? (model.Signatures.Count > 0 ? model.Signatures[0] : null)
            : model.FindSignature(key);
        // A model without signatures only has a placeholder, which the interpreter would drop once a real signature is
        // added.
        return signature != null && signature.Key == Model.DefaultSignatureKey ? null : signature;
    }

    private static ReadOnlySpan<int> Layout(Model model, Signature signature, int tensorIndex) =>
        MagicNumberUtils.LayoutDims(model.FlatBuffer.Model.Subgraphs[signature.SubgraphIndex].Tensors[tensorIndex]);

    private static bool HasStaticShape(ReadOnlySpan<int> dims)
    {
        foreach (int d in dims)
            if (d < 0) return false;
        return true;
    }

    // The magic numbers of the source signature with the targets they get in one new signature.
    private sealed class MagicNumberTargets
    {
        // In the order the magic numbers are replaced. A target that differs from the configured one is not
        // AppliedToModel.
        public List<MagicNumberReplacement> Replacements = [];
        // Whether a dimension seen so far fixes the target, by replacement.
        public List<bool> Fixed = [];
        // Whether a target differs from the configured one.
        public bool AnyNewTarget;
    }

    // FindMagicNumber: the replacement whose magic number dim is a multiple of (the first one wins), or Count.
    private static int FindMagicNumber(List<MagicNumberReplacement> replacements, long dim)
    {
        if (dim <= 0) return replacements.Count;
        int i = 0;
        for (; i < replacements.Count; i++)
            if (replacements[i].MagicNumber > 10 && dim % replacements[i].MagicNumber == 0) break;
        return i;
    }

    // CheckNewStaticDim.
    private static void CheckNewStaticDim(string newKey, string inputName, long sourceDim, long newDim, MagicNumberTargets targets)
    {
        int r = FindMagicNumber(targets.Replacements, sourceDim);
        if (r == targets.Replacements.Count)
        {
            if (sourceDim != newDim)
                throw Fail(LiteRtStatus.ErrorUnsupported, newKey,
                    "only dynamic and registered magic number dimensions can change, unlike those of input ", inputName);
            return;
        }
        var replacement = targets.Replacements[r];
        long factor = sourceDim / replacement.MagicNumber;
        long target = newDim / factor;
        if (newDim % factor != 0 || (targets.Fixed[r] && replacement.TargetNumber != target))
            throw Invalid(newKey, "a magic number gets inconsistent targets from input ", inputName);
        targets.Fixed[r] = true;
        if (replacement.TargetNumber == target) return;
        // Replacing a magic number with itself changes nothing, so the new signature would get the configured target
        // instead.
        if (target == replacement.MagicNumber)
            throw Invalid(newKey, "a magic number cannot be its own target, as for input ", inputName);
        // Only this new signature gets the target.
        targets.Replacements[r] = replacement with { TargetNumber = target, AppliedToModel = false };
        targets.AnyNewTarget = true;
    }

    // CheckNewInputShape: returns whether the input has a dynamic dimension, which the entry then makes static.
    private static bool CheckNewInputShape(string newKey, ShapeSpecializationEntry input, ReadOnlySpan<int> layout,
        MagicNumberTargets targets)
    {
        if (layout.Length != input.Dims.Length) throw Invalid(newKey, "different rank for input ", input.InputName);
        bool hasDynamicDim = false;
        for (int axis = 0; axis < input.Dims.Length; axis++)
        {
            if (input.Dims[axis] <= 0) throw Invalid(newKey, "non-static shape for input ", input.InputName);
            if (layout[axis] < 0)
            {
                hasDynamicDim = true;
                continue;
            }
            CheckNewStaticDim(newKey, input.InputName, layout[axis], input.Dims[axis], targets);
        }
        return hasDynamicDim;
    }

    // BuildSubgraphWithSpecializedShapes: the entries that share one new signature key.
    private static SubgraphWithSpecializedShapes BuildSubgraphWithSpecializedShapes(Model model, MagicNumberConfigs? configs,
        List<ShapeSpecializationEntry> inputs)
    {
        string newKey = inputs[0].NewSignatureKey;
        if (newKey.Length == 0) throw Invalid(newKey, "the new signature key is empty");
        if (model.FindSignature(newKey) != null) throw Invalid(newKey, "the model already has a signature with this key");
        var signature = FindSourceSignature(model, inputs[0].SourceSignatureKey)
            ?? throw Invalid(newKey, "no source signature ", inputs[0].SourceSignatureKey);
        // All inputs must name it, by its key or as the first signature.
        foreach (var input in inputs)
            if (!ReferenceEquals(FindSourceSignature(model, input.SourceSignatureKey), signature))
                throw Invalid(newKey, "inputs name different source signatures");
        string sourceKey = signature.Key;
        var subgraphInputs = model.FlatBuffer.Model.Subgraphs[signature.SubgraphIndex].Inputs;

        var result = new SubgraphWithSpecializedShapes();
        var spec = result.Subgraph;
        spec.SourceSubgraphIndex = signature.SubgraphIndex;
        spec.SignatureKey = newKey;
        spec.SourceSignatureKey = sourceKey;

        var targets = new MagicNumberTargets();
        if (configs != null) targets.Replacements = MagicNumberUtils.GetMagicNumberReplacements(configs, sourceKey);
        targets.Fixed = [.. Enumerable.Repeat(false, targets.Replacements.Count)];
        // By position in the inputs of the subgraph.
        var inputHasNewShape = new bool[subgraphInputs.Length];

        foreach (var input in inputs)
        {
            int tensor = -1;
            foreach (var (name, index) in signature.Inputs)
                if (name == input.InputName) { tensor = index; break; }
            int inputPosition = tensor < 0 ? -1 : subgraphInputs.IndexOf(tensor);
            if (tensor < 0 || inputPosition < 0) throw Invalid(newKey, "the source signature has no input ", input.InputName);
            if (inputHasNewShape[inputPosition]) throw Invalid(newKey, "more than one shape for input ", input.InputName);
            inputHasNewShape[inputPosition] = true;
            bool hasDynamicDim = CheckNewInputShape(newKey, input, Layout(model, signature, tensor), targets);
            if (hasDynamicDim) spec.InputDims.Add((inputPosition, (int[])input.Dims.Clone()));
        }

        // The new signature must be static.
        foreach (var (name, index) in signature.Inputs)
        {
            int inputPosition = subgraphInputs.IndexOf(index);
            if ((inputPosition < 0 || !inputHasNewShape[inputPosition]) && !HasStaticShape(Layout(model, signature, index)))
                throw Invalid(newKey, "no shape for dynamic input ", name);
        }

        // With the configured targets, the new signature is patched like its source when the magic numbers of the model
        // are replaced.
        if (targets.AnyNewTarget)
        {
            var overrides = MagicNumberUtils.ComputeMagicNumberOverrides(model, signature.SubgraphIndex,
                System.Runtime.InteropServices.CollectionsMarshal.AsSpan(targets.Replacements));
            spec.TensorDims = overrides.TensorDims;
            spec.ConstantOverrides = overrides.ConstantOverrides;
            result.FullyDelegatedOnly = overrides.CompositeDecompositionsHaveMagicNumbers;
        }
        return result;
    }

    /// <summary>
    /// Port of <c>BuildSubgraphsWithSpecializedShapes</c>: resolves <paramref name="entries"/>, each the new shape of
    /// one input of one new signature, against <paramref name="model"/>, which must not have had its magic numbers
    /// replaced yet. A dimension can be specialized if it is dynamic, or a multiple of a magic number of
    /// <paramref name="configs"/> (may be null) for the source signature. The new signature must be static. An empty
    /// source key names the first signature. Returns one entry per new signature, in the order they are added.
    /// </summary>
    internal static List<SubgraphWithSpecializedShapes> BuildSubgraphsWithSpecializedShapes(Model model, MagicNumberConfigs? configs,
        IReadOnlyList<ShapeSpecializationEntry> entries)
    {
        // Group the entries by new signature key, keeping the order of first use.
        var groups = new List<List<ShapeSpecializationEntry>>();
        foreach (var entry in entries)
        {
            var group = groups.FirstOrDefault(g => g[0].NewSignatureKey == entry.NewSignatureKey);
            if (group == null) groups.Add(group = []);
            group.Add(entry);
        }
        var results = new List<SubgraphWithSpecializedShapes>(groups.Count);
        foreach (var group in groups) results.Add(BuildSubgraphWithSpecializedShapes(model, configs, group));
        return results;
    }

    /// <summary>Port of <c>SpecializedShapeFn</c>: the shape input (or output) <c>name</c> of new signature
    /// <c>signatureKey</c> has where it is executed.</summary>
    internal delegate int[] SpecializedShapeFn(string signatureKey, string name, bool isInput);

    /// <summary>
    /// Port of <c>AppendSignaturesWithSpecializedShapes</c>: appends, for each specialization, a signature with the new
    /// key and the input / output names of its source, whose types have the shapes <paramref name="shapeOf"/> returns.
    /// Everything that can fail is done before <paramref name="model"/> is changed.
    /// </summary>
    internal static void AppendSignaturesWithSpecializedShapes(Model model, IReadOnlyList<SubgraphWithSpecializedShapes> specializations,
        SpecializedShapeFn shapeOf)
    {
        var newSignatures = new List<Signature>(specializations.Count);
        foreach (var specialization in specializations)
        {
            var spec = specialization.Subgraph;
            string key = spec.SignatureKey;
            if (key.Length == 0) throw Invalid(key, "the new signature key is empty");
            bool keyIsTaken = model.FindSignature(key) != null || newSignatures.Any(s => s.Key == key);
            if (keyIsTaken) throw Invalid(key, "there already is a signature with this key");
            var source = model.FindSignature(spec.SourceSignatureKey)
                ?? throw new LiteRtException(LiteRtStatus.ErrorNotFound, $"Signature '{spec.SourceSignatureKey}' not found.");
            var inputTypes = new RankedTensorType[source.Inputs.Count];
            for (int i = 0; i < inputTypes.Length; i++)
                inputTypes[i] = TypeWithShape(model, source, key, source.Inputs[i].Index, shapeOf(key, source.Inputs[i].Name, true));
            var outputTypes = new RankedTensorType[source.Outputs.Count];
            for (int i = 0; i < outputTypes.Length; i++)
                outputTypes[i] = TypeWithShape(model, source, key, source.Outputs[i].Index, shapeOf(key, source.Outputs[i].Name, false));
            newSignatures.Add(new Signature(key, source.SubgraphIndex, source.Inputs, source.Outputs)
            {
                InputTypes = inputTypes, OutputTypes = outputTypes,
            });
        }
        foreach (var signature in newSignatures) model.AppendSignature(signature);
    }

    // CheckTensorWithShape + AddTensorWithShape: the source tensor's element type with dims.
    private static RankedTensorType TypeWithShape(Model model, Signature source, string newKey, int tensor, int[] dims)
    {
        if (dims.Length > TensorMaxRank) throw Invalid(newKey, "the rank is too high for ",
            model.FlatBuffer.Model.Subgraphs[source.SubgraphIndex].Tensors[tensor].Name ?? "");
        var type = model.TensorTypeOf(source.SubgraphIndex, tensor);
        return new RankedTensorType(type.ElementType, new Layout((int[])dims.Clone()));
    }
}
