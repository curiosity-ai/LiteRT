// Port of tflite/core/interpreter_builder_specialization_test.cc: InterpreterBuilder.SetSubgraphSpecializations (Add and
// Replace modes, tensor_dims, constant_overrides). Upstream's models (multi_signatures.bin, no_signatures*.bin) are
// linked from tflite/testdata; BuildExternalConstantModel's model is testdata/specialization/external_constant_add.tflite
// (tools/golden/make_specialization_test_models.py).
// Port note: a failed build throws TfLiteException (upstream: kTfLiteError and no interpreter). Not ported: the
// GetTensorBufferIdentifiers checks (the port has no tensor buffer identifiers for delegates).
using System.Runtime.InteropServices;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using Xunit;
using Specialization = LiteRT.Runtime.InterpreterBuilder.SubgraphSpecialization;

namespace LiteRT.Tests;

public sealed class InterpreterBuilderSpecializationTests : IDisposable
{
    private static string Upstream(string name) => Path.Combine(AppContext.BaseDirectory, "testdata", "upstream", name);
    private static readonly string MultiSignatures = Upstream("multi_signatures.bin");
    private static readonly string NoSignatures = Upstream("no_signatures.bin");
    private static readonly string NoSignaturesNoTensorNames = Upstream("no_signatures_no_tensor_names.bin");
    private static readonly string ExternalConstant =
        Path.Combine(AppContext.BaseDirectory, "testdata", "specialization", "external_constant_add.tflite");

    private FlatBufferModel? _model;
    private Interpreter? _interpreter;

    private Interpreter I => _interpreter!;

    private bool Build(string path, params Specialization[] specs)
    {
        _interpreter?.Dispose();
        _interpreter = null;
        _model?.Dispose();
        _model = FlatBufferModel.BuildFromFile(path);
        try
        {
            _interpreter = new InterpreterBuilder(_model, new BuiltinOpResolver(), new DefaultErrorReporter())
                .SetSubgraphSpecializations(specs).Build();
            return true;
        }
        catch (TfLiteException)
        {
            return false;
        }
    }

    public void Dispose()
    {
        _interpreter?.Dispose();
        _model?.Dispose();
    }

    private static Specialization Spec(int source, string key = "", string sourceKey = "", (int, int[])[]? inputDims = null,
        (int, int[])[]? tensorDims = null, (int, byte[])[]? constants = null) => new()
    {
        SourceSubgraphIndex = source, SignatureKey = key, SourceSignatureKey = sourceKey,
        InputDims = [.. inputDims ?? []], TensorDims = [.. tensorDims ?? []], ConstantOverrides = [.. constants ?? []],
    };

    private static int[] Dims(TfLiteTensor? t) => t!.Dims;

    private static Span<float> F(TfLiteTensor? t) => MemoryMarshal.Cast<byte, float>(t!.AsBytes());

    [Fact]
    public void EmptyListIsNoop()
    {
        Assert.True(Build(MultiSignatures));
        Assert.Equal(2, I.SubgraphsSize);
        Assert.Equal(["add", "sub"], I.SignatureKeys);
    }

    [Fact]
    public void AddCreatesStaticSignatureAndKeepsSource()
    {
        Assert.True(Build(MultiSignatures, Spec(0, "add_4", inputDims: [(0, [4])])));
        Assert.Equal(3, I.SubgraphsSize);
        Assert.Equal(["add", "sub", "add_4"], I.SignatureKeys);
        var clone = I.GetSignatureRunner("add_4")!;
        Assert.Equal(["x"], clone.InputNames);
        Assert.Equal(["output_0"], clone.OutputNames);
        // Resized before AllocateTensors, like a user ResizeInputTensor call.
        Assert.Equal([4], Dims(clone.InputTensor("x")));
        Assert.Equal(TfLiteStatus.Ok, clone.AllocateTensors());
        Assert.Equal([4], Dims(clone.OutputTensor("output_0")));
        for (int i = 0; i < 4; i++) F(clone.InputTensor("x"))[i] = i;
        Assert.Equal(TfLiteStatus.Ok, clone.Invoke());
        Assert.Equal([2f, 3, 4, 5], F(clone.OutputTensor("output_0")).ToArray());

        // The source is untouched: still resizable to another shape.
        var source = I.GetSignatureRunner("add")!;
        Assert.Equal(TfLiteStatus.Ok, source.ResizeInputTensor("x", [2]));
        Assert.Equal(TfLiteStatus.Ok, source.AllocateTensors());
        Assert.Equal([2], Dims(source.OutputTensor("output_0")));
        // The clone keeps its own shape.
        Assert.Equal([4], Dims(clone.InputTensor("x")));
    }

    [Fact]
    public unsafe void CloneSharesWeightsWithSource()
    {
        Assert.True(Build(MultiSignatures, Spec(0, "add_4", inputDims: [(0, [4])])));
        var source = I.Subgraph(0);
        var clone = I.Subgraph(2);
        Assert.Equal(source.Tensors.Count, clone.Tensors.Count);
        int shared = 0;
        for (int i = 0; i < source.Tensors.Count; i++)
        {
            var s = source.Tensor(i);
            var c = clone.Tensor(i);
            if (s.AllocationType != TfLiteAllocationType.MmapRo) continue;
            Assert.Equal(TfLiteAllocationType.MmapRo, c.AllocationType);
            Assert.True(c.Data == s.Data);
            ++shared;
        }
        Assert.True(shared > 0);
    }

    [Fact]
    public void MultipleClonesFromOneSource()
    {
        Assert.True(Build(MultiSignatures,
            Spec(0, "add_2", inputDims: [(0, [2])]),
            Spec(0, "add_8", inputDims: [(0, [8])]),
            Spec(1, "sub_3", "sub", inputDims: [(0, [3])])));
        Assert.Equal(5, I.SubgraphsSize);
        Assert.Equal(["add", "sub", "add_2", "add_8", "sub_3"], I.SignatureKeys);
        Assert.Equal([2], Dims(I.GetSignatureRunner("add_2")!.InputTensor("x")));
        Assert.Equal([8], Dims(I.GetSignatureRunner("add_8")!.InputTensor("x")));
        var sub3 = I.GetSignatureRunner("sub_3")!;
        Assert.Equal([3], Dims(sub3.InputTensor("x")));
        Assert.Equal(TfLiteStatus.Ok, sub3.AllocateTensors());
        for (int i = 0; i < 3; i++) F(sub3.InputTensor("x"))[i] = 10 + i;
        Assert.Equal(TfLiteStatus.Ok, sub3.Invoke());
        Assert.Equal([7f, 8, 9], F(sub3.OutputTensor("output_0")).ToArray());
    }

    [Fact]
    public void ReplaceResizesSourceInPlace()
    {
        Assert.True(Build(MultiSignatures, Spec(0, inputDims: [(0, [3])])));
        Assert.Equal(2, I.SubgraphsSize);
        Assert.Equal(["add", "sub"], I.SignatureKeys);
        var add = I.GetSignatureRunner("add")!;
        Assert.Equal([3], Dims(add.InputTensor("x")));
        Assert.Equal(TfLiteStatus.Ok, add.AllocateTensors());
        Assert.Equal([3], Dims(add.OutputTensor("output_0")));
    }

    [Fact]
    public void ModelWithoutSignaturesUsesTensorNames()
    {
        Assert.True(Build(NoSignatures, Spec(0, "main_2", inputDims: [(0, [2]), (1, [2])])));
        Assert.Equal(2, I.SubgraphsSize);
        Assert.Equal(["main_2"], I.SignatureKeys);
        var runner = I.GetSignatureRunner("main_2")!;
        Assert.Equal(["x1", "x2"], runner.InputNames);
        Assert.Equal(["Identity"], runner.OutputNames);
        Assert.Equal([2], Dims(runner.InputTensor("x1")));
        Assert.Equal([2], Dims(runner.InputTensor("x2")));
        Assert.Equal(TfLiteStatus.Ok, runner.AllocateTensors());
    }

    [Fact]
    public void ModelWithoutTensorNamesUsesPlaceholderNames()
    {
        Assert.True(Build(NoSignaturesNoTensorNames, Spec(0, "main_2", inputDims: [(0, [2]), (1, [2])])));
        var runner = I.GetSignatureRunner("main_2")!;
        // Unnamed tensors get the placeholder names of Interpreter::CreatePlaceholderSignatureDef.
        Assert.Equal(["input0", "input1"], runner.InputNames);
        Assert.Equal(["output0"], runner.OutputNames);
        Assert.Equal([2], Dims(runner.InputTensor("input0")));
        Assert.Equal([2], Dims(runner.InputTensor("input1")));
        Assert.Equal(TfLiteStatus.Ok, runner.AllocateTensors());
    }

    [Fact]
    public void RejectsDuplicateKey()
    {
        Assert.False(Build(MultiSignatures, Spec(0, "x4", inputDims: [(0, [4])]), Spec(1, "x4", inputDims: [(0, [4])])));
        Assert.Null(_interpreter);
    }

    [Fact]
    public void RejectsKeyCollidingWithModelSignature() => Assert.False(Build(MultiSignatures, Spec(0, "sub", inputDims: [(0, [4])])));

    [Fact]
    public void RejectsBadSourceIndex() => Assert.False(Build(MultiSignatures, Spec(5, "x", inputDims: [(0, [4])])));

    [Fact]
    public void RejectsBadInputPosition() => Assert.False(Build(MultiSignatures, Spec(0, "x", inputDims: [(3, [4])])));

    [Fact]
    public void RejectsUnknownSourceSignature() => Assert.False(Build(MultiSignatures, Spec(0, "x", "nope", inputDims: [(0, [4])])));

    [Fact]
    public void RejectsSourceSignatureOfOtherSubgraph() =>
        Assert.False(Build(MultiSignatures, Spec(0, "x", "sub", inputDims: [(0, [4])])));

    private static byte[] FloatBytes(params float[] values) => MemoryMarshal.AsBytes(values.AsSpan()).ToArray();

    // ------------------------------------------------------------------ SpecializationOverridesTest

    private (int Input, int Output, int Constant, int ConstantElements) OverrideIndices()
    {
        Assert.True(Build(MultiSignatures));
        var add = I.Subgraph(0);
        Assert.Single(add.Inputs);
        Assert.Single(add.Outputs);
        int constant = -1, elements = 0;
        for (int i = 0; i < add.Tensors.Count; i++)
        {
            var t = add.Tensor(i);
            if (t.AllocationType == TfLiteAllocationType.MmapRo && t.Type == TfLiteType.Float32 && t.Bytes > 0)
            {
                Assert.Equal(-1, constant); // a single float constant
                constant = i;
                elements = (int)(t.Bytes / sizeof(float));
            }
        }
        Assert.NotEqual(-1, constant);
        return (add.Inputs[0], add.Outputs[0], constant, elements);
    }

    // Runs signature `key` on {1, 2} and returns the two outputs.
    private float[] RunOnOneTwo(string key)
    {
        var runner = I.GetSignatureRunner(key);
        if (runner == null) return [];
        if (runner.ResizeInputTensor("x", [2]) != TfLiteStatus.Ok) return [];
        if (runner.AllocateTensors() != TfLiteStatus.Ok) return [];
        F(runner.InputTensor("x"))[0] = 1;
        F(runner.InputTensor("x"))[1] = 2;
        if (runner.Invoke() != TfLiteStatus.Ok) return [];
        return F(runner.OutputTensor("output_0"))[..2].ToArray();
    }

    [Fact]
    public unsafe void ConstantOverrideAffectsCloneOnly()
    {
        var (_, _, constant, elements) = OverrideIndices();
        Assert.True(Build(MultiSignatures, Spec(0, "add_10", inputDims: [(0, [2])],
            constants: [(constant, FloatBytes(Enumerable.Repeat(10f, elements).ToArray()))])));
        Assert.Equal([11f, 12], RunOnOneTwo("add_10"));
        Assert.Equal([3f, 4], RunOnOneTwo("add"));
        var sourceConstant = I.Subgraph(0).Tensor(constant);
        var cloneConstant = I.Subgraph(2).Tensor(constant);
        // The clone owns a private copy that delegates still see as a constant.
        Assert.Equal(TfLiteAllocationType.MmapRo, cloneConstant.AllocationType);
        Assert.True(cloneConstant.Data != sourceConstant.Data);
        Assert.Equal(Dims(sourceConstant), Dims(cloneConstant));
    }

    [Fact]
    public void ConstantOverrideWithNewDims()
    {
        var (_, _, constant, _) = OverrideIndices();
        Assert.True(Build(MultiSignatures, Spec(0, "add_vec", inputDims: [(0, [2])], tensorDims: [(constant, [2])],
            constants: [(constant, FloatBytes(10f, 20f))])));
        Assert.Equal([2], Dims(I.Subgraph(2).Tensor(constant)));
        Assert.Equal([11f, 22], RunOnOneTwo("add_vec"));
        Assert.Equal([3f, 4], RunOnOneTwo("add"));
    }

    [Fact]
    public void TensorDimsAreSetWithoutPrepare()
    {
        var (input, output, _, _) = OverrideIndices();
        // Without tensor_dims the output keeps the shape stored in the model until the kernels' Prepare runs.
        Assert.True(Build(MultiSignatures, Spec(0, "add_4", inputDims: [(0, [4])])));
        Assert.NotEqual([4], Dims(I.Subgraph(2).Tensor(output)));

        Assert.True(Build(MultiSignatures, Spec(0, "add_4", tensorDims: [(input, [4]), (output, [4])])));
        var clone = I.Subgraph(2);
        Assert.Equal([4], Dims(clone.Tensor(input)));
        Assert.Equal([4], Dims(clone.Tensor(output)));
        // The source keeps the model's shapes.
        Assert.NotEqual([4], Dims(I.Subgraph(0).Tensor(output)));

        var runner = I.GetSignatureRunner("add_4")!;
        Assert.Equal(TfLiteStatus.Ok, runner.AllocateTensors());
        Assert.Equal([4], Dims(runner.OutputTensor("output_0")));
        for (int i = 0; i < 4; i++) F(runner.InputTensor("x"))[i] = i;
        Assert.Equal(TfLiteStatus.Ok, runner.Invoke());
        Assert.Equal([2f, 3, 4, 5], F(runner.OutputTensor("output_0")).ToArray());
    }

    [Fact]
    public void ReplaceOverridesSourceInPlace()
    {
        var (_, _, constant, elements) = OverrideIndices();
        Assert.True(Build(MultiSignatures, Spec(0, constants: [(constant, FloatBytes(Enumerable.Repeat(10f, elements).ToArray()))])));
        Assert.Equal(2, I.SubgraphsSize);
        Assert.Equal([11f, 12], RunOnOneTwo("add"));
    }

    [Fact]
    public void RejectsTensorIndexOutOfRange()
    {
        OverrideIndices();
        Assert.False(Build(MultiSignatures, Spec(0, "x", tensorDims: [(999, [4])])));
        Assert.False(Build(MultiSignatures, Spec(0, "x", constants: [(999, FloatBytes(1f))])));
    }

    [Fact]
    public void RejectsConstantOverrideOfNonConstant()
    {
        var (input, _, _, _) = OverrideIndices();
        Assert.False(Build(MultiSignatures, Spec(0, "x", constants: [(input, FloatBytes(1f))])));
    }

    [Fact]
    public void RejectsConstantOverrideTooSmallForDims()
    {
        var (_, _, constant, _) = OverrideIndices();
        Assert.False(Build(MultiSignatures, Spec(0, "x", tensorDims: [(constant, [3])], constants: [(constant, FloatBytes(1f, 2f))])));
    }

    [Fact]
    public void RejectsReshapingConstantWithoutContents()
    {
        var (_, _, constant, _) = OverrideIndices();
        Assert.False(Build(MultiSignatures, Spec(0, "x", tensorDims: [(constant, [7])])));
    }

    [Fact]
    public void ConstantOverrideUpdatesByteSize()
    {
        // The model buffer of a constant may be larger than its shape requires; the override must not keep that size
        // for its own, smaller buffer.
        var (_, _, constant, elements) = OverrideIndices();
        Assert.True(Build(MultiSignatures, Spec(0, "add_10", constants: [(constant, FloatBytes(Enumerable.Repeat(10f, elements).ToArray()))])));
        Assert.Equal(elements * sizeof(float), I.Subgraph(2).Tensor(constant).Bytes);
    }

    // ------------------------------------------------------------------ SpecializationExternalConstantTest

    private const int ConstantIndex = 1;

    [Fact]
    public void ConstantOverrideReplacesExternal()
    {
        Assert.True(Build(ExternalConstant, Spec(0, "clone", constants: [(ConstantIndex, FloatBytes(10f, 20f))])));
        var source = I.Subgraph(0);
        var clone = I.Subgraph(1);
        // The source still expects its constant from the external buffer; the clone has its own contents and must not
        // have them loaded over.
        Assert.True(source.ExternalTensorBufferIds.ContainsKey(ConstantIndex));
        Assert.False(clone.ExternalTensorBufferIds.ContainsKey(ConstantIndex));
        var constant = clone.Tensor(ConstantIndex);
        Assert.Equal(TfLiteAllocationType.MmapRo, constant.AllocationType);
        Assert.Equal(2 * sizeof(float), constant.Bytes);

        var runner = I.GetSignatureRunner("clone")!;
        Assert.Equal(TfLiteStatus.Ok, runner.AllocateTensors());
        F(runner.InputTensor("x"))[0] = 1;
        F(runner.InputTensor("x"))[1] = 2;
        Assert.Equal(TfLiteStatus.Ok, runner.Invoke());
        Assert.Equal([11f, 22], F(runner.OutputTensor("y")).ToArray());
    }

    [Fact]
    public void RejectsReshapingExternalConstantWithoutContents()
    {
        // The external buffer has a fixed size, so the constant cannot grow.
        Assert.False(Build(ExternalConstant, Spec(0, "clone", tensorDims: [(ConstantIndex, [8])])));
        // Listing its unchanged shape is fine.
        Assert.True(Build(ExternalConstant, Spec(0, "clone", tensorDims: [(ConstantIndex, [2])])));
    }
}
