// Port of litert/runtime/magic_number_utils.{h,cc}: ReplaceMagicNumbersIfAny (the magic number configs of the
// environment, applied to the model's flatbuffer in place before a compiled model is built from it, and the
// verifications against the model's test signatures) and GetMagicNumberReplacements.
// Port notes:
// - Upstream replaces in the LiteRtModelT graph and, in step, in its flatbuffer; the port's model is the flatbuffer
//   (read through LiteRT.Schema), so the replacement writes there only. A tensor's dims are its LiteRtTensorT layout
//   (the shape, or the shape signature of a ranked tensor with a dynamic dimension); changed dims are written to the
//   flatbuffer's shape, as upstream does. The values replaced so far are remembered by their address in the
//   flatbuffer (upstream: the address of the layout's dimension, of the shape parameter, of the attribute).
// - ResizeConstantBufferToTensorShape: upstream cuts the LiteRtModelT copy of a constant whose shape shrank to its new
//   size; the flatbuffer keeps the larger buffer, which TFLite (and the port's interpreter) accepts. The port keeps
//   the checks (a buffer smaller than the new shape, a dynamic dimension, an unsupported element type fail).
// - Optional inputs (-1) are not inputs of the op, like LiteRtOpT's.
// - ComputeMagicNumberOverrides and the shape specializations built from it (shape_specialization_utils.cc, the
//   "shape_specializations" compiler options) are not ported. ABSL / LITERT_LOG logging is not ported.
// - MakeModelBufferWritable / ScopedModelBufferWrites: files are mapped copy-on-write (FlatBufferModel), and buffers
//   in memory are writable, so nothing is needed before a write.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using LiteRT.Runtime;
using LiteRT.Schema.Tflite;

namespace LiteRT;

/// <summary>Port of <c>litert::internal::MagicNumberReplacement</c>.</summary>
internal readonly record struct MagicNumberReplacement(long MagicNumber, long TargetNumber, bool AppliedToModel);

internal static unsafe class MagicNumberUtils
{
    // Composite ops which may include magic numbers in the composite attributes.
    private static readonly string[] CompositeOpsWhichMayHaveMagicNumbers = ["odml.cache_update"];

    private const int MaxCompositeDepth = 16;

    // LITERT_RETURN_IF_ERROR(bool): kLiteRtStatusErrorUnknown.
    private static void Ensure(bool condition)
    {
        if (!condition) throw new LiteRtException(LiteRtStatus.ErrorUnknown, "Magic number check failed.");
    }

    private static LiteRtException InvalidArgument(string message) => new(LiteRtStatus.ErrorInvalidArgument, message);

    // GetInputIndexOfMagicNumber: the input of an op which may contain magic numbers (the shape of RESHAPE, the limit
    // of RANGE, ...), or -1.
    private static int GetInputIndexOfMagicNumber(BuiltinOperator op) => op switch
    {
        BuiltinOperator.Fill => 0,
        BuiltinOperator.Reshape or BuiltinOperator.BroadcastTo or BuiltinOperator.Range => 1,
        BuiltinOperator.Slice => 2,
        _ => -1,
    };

    // GetMagicNumberFactor: the factor of magic_number that divides value, or 0.
    private static long GetMagicNumberFactor(long value, long magicNumber)
    {
        long factor = value / magicNumber;
        return factor * magicNumber == value ? factor : 0;
    }

    // ElementByteSize / TensorByteSize.
    private static long ElementByteSize(TensorType type) => type switch
    {
        TensorType.Bool or TensorType.Int8 or TensorType.Uint8 or TensorType.Float8E4M3Fn or TensorType.Float8E5M2 => 1,
        TensorType.Int16 or TensorType.Uint16 or TensorType.Float16 or TensorType.Bfloat16 => 2,
        TensorType.Int32 or TensorType.Uint32 or TensorType.Float32 => 4,
        TensorType.Int64 or TensorType.Uint64 or TensorType.Float64 or TensorType.Complex64 => 8,
        TensorType.Complex128 => 16,
        _ => throw new LiteRtException(LiteRtStatus.ErrorUnsupported, "Unsupported element type for magic-number constant buffer resize"),
    };

    private static ulong TensorByteSize(TensorType type, ReadOnlySpan<int> dims)
    {
        ulong numElements = 1;
        foreach (int d in dims)
        {
            if (d < 0) throw new LiteRtException(LiteRtStatus.ErrorUnsupported, "Dynamic dimension in magic-number constant buffer");
            ulong dim = (ulong)d;
            if (dim != 0 && numElements > ulong.MaxValue / dim) throw InvalidArgument("Constant tensor byte size overflow");
            numElements *= dim;
        }
        switch (type)
        {
            case TensorType.Int2:
                return (numElements + 3) / 4;
            case TensorType.Int4:
            case TensorType.Uint4:
                return (numElements + 1) / 2;
            default:
            {
                ulong size = (ulong)ElementByteSize(type);
                if (size != 0 && numElements > ulong.MaxValue / size) throw InvalidArgument("Constant tensor byte size overflow");
                return numElements * size;
            }
        }
    }

    // TryApplyingReplacements<T>: `value` with the first replacement whose magic number divides it applied.
    private static long TryApplyingReplacements(long value, long min, long max, ReadOnlySpan<MagicNumberReplacement> replacements)
    {
        foreach (var r in replacements)
        {
            long factor = GetMagicNumberFactor(value, r.MagicNumber);
            if (factor == 0) continue;
            // |factor| < 2^60 as magic numbers are greater than 10, so it can be negated.
            long limit = long.MaxValue / r.TargetNumber;
            if (factor <= limit && factor >= -limit)
            {
                long replaced = r.TargetNumber * factor;
                if (replaced <= max && replaced >= min) return replaced;
            }
            throw InvalidArgument("Magic number target overflows");
        }
        return value;
    }

    // ValidateReplacements.
    private static void ValidateReplacements(ReadOnlySpan<MagicNumberReplacement> replacements)
    {
        foreach (var r in replacements)
            if (r.MagicNumber <= 10 || r.TargetNumber <= 0) throw InvalidArgument("Invalid magic number replacement");
    }

    /// <summary>Port of <c>GetMagicNumberReplacements</c>: the replacements the configs ask for in signature
    /// <paramref name="signatureKey"/>, in the order of the configs.</summary>
    internal static List<MagicNumberReplacement> GetMagicNumberReplacements(MagicNumberConfigs configs, string signatureKey)
    {
        var replacements = new List<MagicNumberReplacement>();
        foreach (var config in configs.Configs)
            if (signatureKey.StartsWith(config.SignaturePrefix ?? "", StringComparison.Ordinal))
                replacements.Add(new MagicNumberReplacement(config.MagicNumber, config.TargetNumber, AppliedToModel: true));
        return replacements;
    }

    // The model being updated: its flatbuffer and the decoded schema root.
    private sealed class Pass(FlatBufferModel fb)
    {
        public readonly FlatBufferModel Fb = fb;
        public readonly Schema.Tflite.Model Root = fb.Model;
        // Visited: the addresses of the values replaced so far, in all signatures.
        public readonly HashSet<nint> Replaced = [];
    }

    private static nint Address<T>(ReadOnlySpan<T> span, int index) where T : unmanaged =>
        (nint)Unsafe.AsPointer(ref Unsafe.Add(ref MemoryMarshal.GetReference(span), index));

    // The dims of a tensor's LiteRtTensorT layout (AsDynamicShape): the shape signature of a ranked tensor with a
    // dynamic dimension, else the shape.
    internal static ReadOnlySpan<int> LayoutDims(Tensor tensor)
    {
        if (tensor.HasRank)
        {
            var signature = tensor.ShapeSignature;
            foreach (int d in signature)
                if (d < 0) return signature;
        }
        return tensor.Shape;
    }

    // The op's inputs / outputs without the optional (-1) ones, like LiteRtOpT's.
    private static List<int> Operands(ReadOnlySpan<int> indices)
    {
        var list = new List<int>(indices.Length);
        foreach (int i in indices)
            if (i != -1) list.Add(i);
        return list;
    }

    private static BuiltinOperator OpCode(Schema.Tflite.Model root, Operator op)
    {
        var codes = root.OperatorCodes;
        Ensure(op.OpcodeIndex < (uint)codes.Length);
        return InterpreterBuilder.GetBuiltinCode(codes[(int)op.OpcodeIndex]);
    }

    // UpdateMagicNumberInDimensions: replaces the magic numbers in the dims of `tensor`, in the flatbuffer's shape.
    // Returns the number of dimensions updated.
    private static int UpdateMagicNumberInDimensions(Pass pass, ReadOnlySpan<MagicNumberReplacement> replacements, Tensor tensor)
    {
        var dims = LayoutDims(tensor);
        var shape = tensor.Shape;
        int numUpdated = 0;
        Span<int> newDims = dims.Length <= 16 ? stackalloc int[dims.Length] : new int[dims.Length];
        Span<bool> changed = dims.Length <= 16 ? stackalloc bool[dims.Length] : new bool[dims.Length];
        for (int i = 0; i < dims.Length; i++)
        {
            newDims[i] = dims[i];
            changed[i] = false;
            Ensure(i < shape.Length);
            if (pass.Replaced.Contains(Address(shape, i))) continue;
            int newDim = (int)TryApplyingReplacements(dims[i], int.MinValue, int.MaxValue, replacements);
            if (newDim == dims[i]) continue;
            newDims[i] = newDim;
            changed[i] = true;
            ++numUpdated;
        }
        if (numUpdated == 0) return 0;
        for (int i = 0; i < dims.Length; i++)
        {
            if (!changed[i]) continue;
            nint at = Address(shape, i);
            *(int*)at = newDims[i];
            pass.Replaced.Add(at);
        }
        // ResizeConstantBufferToTensorShape (see the port note): a constant must still hold its new shape.
        if (tensor.Buffer != 0 && tensor.Buffer < (uint)pass.Root.Buffers.Length)
        {
            long size = pass.Fb.GetBufferData(pass.Root.Buffers[(int)tensor.Buffer]).Length;
            if (size != 0 && (ulong)size < TensorByteSize(tensor.Type, newDims))
                throw InvalidArgument("Magic-number constant buffer is smaller than updated tensor shape");
        }
        return numUpdated;
    }

    // UpdateMagicNumber<T>: replaces the magic numbers among the elements of [data, data + count) that are not in
    // `replaced`. Returns the number of elements updated.
    private static int UpdateMagicNumber<T>(Pass pass, ReadOnlySpan<MagicNumberReplacement> replacements, byte* data, long size)
        where T : unmanaged
    {
        int numUpdated = 0;
        for (; size >= sizeof(T); data += sizeof(T), size -= sizeof(T))
        {
            if (pass.Replaced.Contains((nint)data)) continue;
            long value = typeof(T) == typeof(int) ? Unsafe.ReadUnaligned<int>(data) : Unsafe.ReadUnaligned<long>(data);
            long newValue = typeof(T) == typeof(int)
                ? TryApplyingReplacements(value, int.MinValue, int.MaxValue, replacements)
                : TryApplyingReplacements(value, long.MinValue, long.MaxValue, replacements);
            if (newValue == value) continue;
            pass.Replaced.Add((nint)data);
            if (typeof(T) == typeof(int)) Unsafe.WriteUnaligned(data, (int)newValue);
            else Unsafe.WriteUnaligned(data, newValue);
            ++numUpdated;
        }
        return numUpdated;
    }

    // UpdateMagicNumberInParam: replaces the magic numbers in the shape parameter `tensorIndex` of `subgraph` (int32
    // or int64). Returns the number of elements updated.
    private static int UpdateMagicNumberInParam(Pass pass, ReadOnlySpan<MagicNumberReplacement> replacements, SubGraph subgraph, int tensorIndex)
    {
        var tensors = subgraph.Tensors;
        Ensure((uint)tensorIndex < (uint)tensors.Length);
        var param = tensors[tensorIndex];
        var buffers = pass.Root.Buffers;
        Ensure(param.Buffer < (uint)buffers.Length);
        var buffer = buffers[(int)param.Buffer];
        Ensure(!buffer.IsNull);
        byte* data;
        long size;
        if (buffer.HasData)
        {
            var bytes = buffer.Data;
            data = (byte*)Unsafe.AsPointer(ref MemoryMarshal.GetReference(bytes));
            size = bytes.Length;
        }
        else if (buffer.Offset > 1)
        {
            Ensure(buffer.Offset + buffer.Size <= (ulong)pass.Fb.Length);
            data = pass.Fb.BasePointer + buffer.Offset;
            size = (long)buffer.Size;
        }
        else
        {
            return 0;
        }
        if (data == null) return 0;
        return param.Type switch
        {
            TensorType.Int32 => UpdateMagicNumber<int>(pass, replacements, data, size),
            TensorType.Int64 => UpdateMagicNumber<long>(pass, replacements, data, size),
            _ => 0,
        };
    }

    // GetStableHLOCompositeOptions.
    private static StableHLOCompositeOptions GetCompositeOptions(Schema.Tflite.Model root, Operator op)
    {
        Ensure(OpCode(root, op) == BuiltinOperator.StablehloComposite);
        var opts = op.BuiltinOptions2AsStableHLOCompositeOptions;
        Ensure(!opts.IsNull);
        return opts;
    }

    // IsOpRequiredToUpdateCompositeAttributes.
    private static bool IsOpRequiredToUpdateCompositeAttributes(Schema.Tflite.Model root, Operator op)
    {
        var opts = op.BuiltinOptions2AsStableHLOCompositeOptions;
        if (opts.IsNull) return false;
        string name = opts.Name ?? "";
        foreach (var n in CompositeOpsWhichMayHaveMagicNumbers)
            if (name == n) return true;
        return false;
    }

    // UpdateMagicNumberInCompositeAttributes: replaces the magic numbers among the int attributes of a composite op,
    // in the flatbuffer. Returns the number of elements updated.
    private static int UpdateMagicNumberInCompositeAttributes(Pass pass, ReadOnlySpan<MagicNumberReplacement> replacements, Operator op)
    {
        var opts = GetCompositeOptions(pass.Root, op);
        var attributes = opts.CompositeAttributes;
        if (attributes.IsEmpty) throw InvalidArgument("Invalid composite attributes");
        byte* data = (byte*)Unsafe.AsPointer(ref MemoryMarshal.GetReference(attributes));
        int length = attributes.Length;
        FlexBuffers.Reference[] keys, values;
        try
        {
            var root = FlexBuffers.GetRoot(data, length);
            if (!root.IsMap) throw InvalidArgument("Invalid composite attributes");
            // Values are read by position: a lookup by key is a binary search, which could miss an attribute if the
            // keys of a malformed map are not sorted.
            (keys, values) = FlexBuffers.GetMapEntries(data, length, root);
            if (values.Length != keys.Length) throw InvalidArgument("Invalid composite attributes");
            for (int k = 0; k < keys.Length; k++)
            {
                // Validated before anything is written.
                if (values[k].IsIntOrUint) values[k].AsInt64();
                keys[k].AsKeyString();
            }
        }
        catch (FormatException)
        {
            throw InvalidArgument("Invalid composite attributes");
        }
        int numUpdated = 0;
        for (int k = 0; k < keys.Length; k++)
        {
            var value = values[k];
            // Stands for the address of the value, which flexbuffers does not give.
            nint valueKey = (nint)(data + k);
            if (!value.IsIntOrUint || pass.Replaced.Contains(valueKey)) continue;
            long oldValue = value.AsInt64();
            long newValue = TryApplyingReplacements(oldValue, long.MinValue, long.MaxValue, replacements);
            if (newValue == oldValue) continue;
            // Upstream ignores whether the new value fits the attribute's width (MutateInt's result).
            value.MutateInt(newValue);
            pass.Replaced.Add(valueKey);
            ++numUpdated;
        }
        return numUpdated;
    }

    // GetDecompositionSubgraphIndex.
    private static int GetDecompositionSubgraphIndex(Schema.Tflite.Model root, Operator op)
    {
        var opts = GetCompositeOptions(root, op);
        int index = opts.DecompositionSubgraphIndex;
        Ensure(index >= 0 && index < root.Subgraphs.Length);
        return index;
    }

    // ReplaceMagicNumbersInSubgraph (replacing in the model): the magic numbers of `subgraphIndex` and of the
    // decompositions of its composite ops. Returns the number of values updated.
    private static int ReplaceMagicNumbersInSubgraph(Pass pass, ReadOnlySpan<MagicNumberReplacement> replacements, int subgraphIndex, int depth)
    {
        if (depth > MaxCompositeDepth) throw InvalidArgument("Composite ops are nested too deeply");
        var subgraph = pass.Root.Subgraphs[subgraphIndex];
        int updatedTensors = 0;
        var tensors = subgraph.Tensors;
        for (int t = 0; t < tensors.Length; t++)
            updatedTensors += UpdateMagicNumberInDimensions(pass, replacements, tensors[t]);

        var ops = subgraph.Operators;
        for (int i = 0; i < ops.Length; i++)
        {
            var op = ops[i];
            var code = OpCode(pass.Root, op);
            if (code == BuiltinOperator.StablehloComposite)
            {
                // Update subgraphs of this composite op.
                int decompIndex = GetDecompositionSubgraphIndex(pass.Root, op);
                updatedTensors += ReplaceMagicNumbersInSubgraph(pass, replacements, decompIndex, depth + 1);
                if (IsOpRequiredToUpdateCompositeAttributes(pass.Root, op))
                    updatedTensors += UpdateMagicNumberInCompositeAttributes(pass, replacements, op);
                continue;
            }
            // Update shape parameters if any.
            int magicParamIndex = GetInputIndexOfMagicNumber(code);
            if (magicParamIndex == -1) continue;
            var inputs = Operands(op.Inputs);
            Ensure(magicParamIndex < inputs.Count);
            updatedTensors += UpdateMagicNumberInParam(pass, replacements, subgraph, inputs[magicParamIndex]);
        }
        return updatedTensors;
    }

    // UpdateMagicNumbersInModel.
    private static int UpdateMagicNumbersInModel(MagicNumberConfigs configs, Model model, Pass pass)
    {
        int total = 0;
        foreach (var signature in model.Signatures)
        {
            var replacements = GetMagicNumberReplacements(configs, signature.Key);
            if (replacements.Count == 0) continue;
            var span = CollectionsMarshal.AsSpan(replacements);
            ValidateReplacements(span);
            Ensure(signature.SubgraphIndex >= 0 && signature.SubgraphIndex < pass.Root.Subgraphs.Length);
            total += ReplaceMagicNumbersInSubgraph(pass, span, signature.SubgraphIndex, depth: 0);
        }
        return total;
    }

    // VerifyShapeSame.
    private static void VerifyShapeSame(SubGraph subgraph1, int t1, SubGraph subgraph2, int t2)
    {
        Ensure((uint)t1 < (uint)subgraph1.Tensors.Length && (uint)t2 < (uint)subgraph2.Tensors.Length);
        var tensor1 = subgraph1.Tensors[t1];
        var tensor2 = subgraph2.Tensors[t2];
        Ensure(LayoutDims(tensor1).SequenceEqual(LayoutDims(tensor2)));
        Ensure(tensor1.Type == tensor2.Type);
        Ensure(tensor1.Shape.SequenceEqual(tensor2.Shape));
    }

    // VerifyDataSame.
    private static void VerifyDataSame(Pass pass, SubGraph subgraph1, int t1, SubGraph subgraph2, int t2)
    {
        Ensure((uint)t1 < (uint)subgraph1.Tensors.Length && (uint)t2 < (uint)subgraph2.Tensors.Length);
        var tensor1 = subgraph1.Tensors[t1];
        var tensor2 = subgraph2.Tensors[t2];
        Ensure(tensor1.Type == tensor2.Type);
        var buffers = pass.Root.Buffers;
        Ensure(tensor1.Buffer < (uint)buffers.Length && tensor2.Buffer < (uint)buffers.Length);
        var b1 = buffers[(int)tensor1.Buffer];
        var b2 = buffers[(int)tensor2.Buffer];
        Ensure(!b1.IsNull && !b2.IsNull);
        if (!b1.HasData)
        {
            Ensure(!b2.HasData);
            return;
        }
        Ensure(b2.HasData && b1.Data.SequenceEqual(b2.Data));
    }

    // VerifyOpSame.
    private static void VerifyOpSame(Pass pass, SubGraph subgraph1, Operator op1, SubGraph subgraph2, Operator op2)
    {
        var code1 = OpCode(pass.Root, op1);
        Ensure(code1 == OpCode(pass.Root, op2));
        var inputs1 = Operands(op1.Inputs);
        var inputs2 = Operands(op2.Inputs);
        var outputs1 = Operands(op1.Outputs);
        var outputs2 = Operands(op2.Outputs);
        Ensure(inputs1.Count == inputs2.Count);
        Ensure(outputs1.Count == outputs2.Count);
        for (int j = 0; j < inputs1.Count; j++) VerifyShapeSame(subgraph1, inputs1[j], subgraph2, inputs2[j]);
        for (int j = 0; j < outputs1.Count; j++) VerifyShapeSame(subgraph1, outputs1[j], subgraph2, outputs2[j]);

        if (code1 == BuiltinOperator.StablehloComposite)
        {
            int decomp1 = GetDecompositionSubgraphIndex(pass.Root, op1);
            int decomp2 = GetDecompositionSubgraphIndex(pass.Root, op2);
            VerifySubgraphSame(pass, decomp1, decomp2);
            return;
        }

        int magicParamIndex = GetInputIndexOfMagicNumber(code1);
        if (magicParamIndex < 0) return;
        Ensure(magicParamIndex < inputs1.Count);
        VerifyDataSame(pass, subgraph1, inputs1[magicParamIndex], subgraph2, inputs2[magicParamIndex]);
    }

    private static bool OpSame(Pass pass, SubGraph subgraph1, Operator op1, SubGraph subgraph2, Operator op2)
    {
        try
        {
            VerifyOpSame(pass, subgraph1, op1, subgraph2, op2);
            return true;
        }
        catch (LiteRtException)
        {
            return false;
        }
    }

    // VerifySubgraphSame.
    private static void VerifySubgraphSame(Pass pass, int index1, int index2)
    {
        var subgraph1 = pass.Root.Subgraphs[index1];
        var subgraph2 = pass.Root.Subgraphs[index2];
        Ensure(subgraph1.Tensors.Length == subgraph2.Tensors.Length);
        Ensure(subgraph1.Inputs.Length == subgraph2.Inputs.Length);
        Ensure(subgraph1.Outputs.Length == subgraph2.Outputs.Length);
        Ensure(subgraph1.Operators.Length == subgraph2.Operators.Length);
        for (int i = 0; i < subgraph1.Tensors.Length; i++) VerifyShapeSame(subgraph1, i, subgraph2, i);
        for (int i = 0; i < subgraph1.Operators.Length; i++)
            VerifyOpSame(pass, subgraph1, subgraph1.Operators[i], subgraph2, subgraph2.Operators[i]);
    }

    // VerifySubgraphSuperset: subgraph1 is a superset of subgraph2, assuming that the order of the ops of subgraph1
    // is the order of those of subgraph2.
    private static void VerifySubgraphSuperset(Pass pass, int index1, int index2)
    {
        var subgraph1 = pass.Root.Subgraphs[index1];
        var subgraph2 = pass.Root.Subgraphs[index2];
        var ops1 = subgraph1.Operators;
        var ops2 = subgraph2.Operators;
        Ensure(subgraph1.Tensors.Length >= subgraph2.Tensors.Length);
        Ensure(subgraph1.Inputs.Length == subgraph2.Inputs.Length);
        Ensure(subgraph1.Outputs.Length == subgraph2.Outputs.Length);
        Ensure(ops1.Length >= ops2.Length);
        Ensure(ops2.Length != 0);

        int maxMismatchesAllowed = ops1.Length - ops2.Length;
        int i1 = 0, i2 = 0;
        while (i1 < ops1.Length && i2 < ops2.Length && maxMismatchesAllowed >= 0)
        {
            if (OpSame(pass, subgraph1, ops1[i1], subgraph2, ops2[i2])) ++i2; // Matched.
            else --maxMismatchesAllowed; // Allow mismatch.
            ++i1; // Advance i1 regardless of match or mismatch.
        }
        if (i2 == ops2.Length && maxMismatchesAllowed >= 0) return;
        throw new LiteRtException(LiteRtStatus.ErrorNotFound, "Not all ops in test signature are in the signature.");
    }

    private static Signature? FindSignature(Model model, string key)
    {
        foreach (var s in model.Signatures)
            if (s.Key == key) return s;
        return null;
    }

    // VerifyWithTestSignatures.
    private static void VerifyWithTestSignatures(Model model, Pass pass, MagicNumberVerifications verifications)
    {
        foreach (var verification in verifications.Verifications)
        {
            var signature = verification.Signature is null ? null : FindSignature(model, verification.Signature);
            Ensure(signature != null);
            var test = verification.TestSignature is null ? null : FindSignature(model, verification.TestSignature);
            Ensure(test != null);
            int count = pass.Root.Subgraphs.Length;
            Ensure(signature!.SubgraphIndex < count && test!.SubgraphIndex < count);
            if (verification.IsSuperset) VerifySubgraphSuperset(pass, signature.SubgraphIndex, test!.SubgraphIndex);
            else VerifySubgraphSame(pass, signature.SubgraphIndex, test!.SubgraphIndex);
        }
    }

    /// <summary>Port of <c>ReplaceMagicNumbersIfAny</c>: replaces the magic numbers of <paramref name="model"/> as the
    /// magic number configs of <paramref name="env"/> ask, then runs its verifications. Returns the number of values
    /// changed.</summary>
    internal static int ReplaceMagicNumbersIfAny(Environment env, Model model)
    {
        if (!env.FindOption(EnvironmentOptions.Tag.MagicNumberConfigs, out var configsOption)) return 0;
        var configs = configsOption as MagicNumberConfigs
            ?? throw InvalidArgument("The magic number configs option must hold a MagicNumberConfigs.");
        if (configs.NumConfigs == 0) return 0; // "Magic number configs are empty."

        MagicNumberVerifications? verifications = null;
        if (env.FindOption(EnvironmentOptions.Tag.MagicNumberVerifications, out var verificationsOption))
        {
            verifications = verificationsOption as MagicNumberVerifications
                ?? throw InvalidArgument("The magic number verifications option must hold a MagicNumberVerifications.");
            if (verifications.NumVerifications == 0) verifications = null; // "Magic number verifications are empty."
        }

        var pass = new Pass(model.FlatBuffer);
        int total;
        try
        {
            total = UpdateMagicNumbersInModel(configs, model, pass);
        }
        catch
        {
            // Every write to the FlatBuffer counts as an update, and a failed pass may have written some before
            // failing.
            model.MarkFlatbufferModified();
            throw;
        }
        if (total > 0) model.MarkFlatbufferModified();
        if (verifications != null) VerifyWithTestSignatures(model, pass, verifications);
        return total;
    }
}
