// Ports of the signature and tensor type cases of litert/cc/litert_model_test.cc (CcModelTest.SimpleModelSignature,
// CcSignatureTest.Basic / Lookup) and litert/core/model/model_file_test.cc (ModelLoadTest.ReverseSignature,
// RejectsInvalidSignatureTensorIndex), plus the dynamic-shape layouts of model_load.cc (flatbuffer_tools.cc
// AsDynamicShape) and what CompiledModel's index-based APIs do with the subgraph order (compiled_model.cc's
// subgraph_input_names). The edited models are made by tools/golden/make_signature_test_models.py.
// Not ported: the serialize / reload half of ReverseSignature (the port has no model serializer).
using Xunit;

namespace LiteRT.Tests;

public sealed class ModelSignatureTests
{
    private static string Upstream(string name) => Path.Combine(AppContext.BaseDirectory, "testdata", "upstream", name);
    private static string Edited(string name) => Path.Combine(AppContext.BaseDirectory, "testdata", "signatures", name);

    /// <summary>CcModelTest.SimpleModelSignature / ModelLoadTest.ReverseSignature: the SignatureDef lists x, y and
    /// prod, sum; the subgraph's inputs are y, x and its outputs sum, prod, and the signature follows the subgraph.</summary>
    [Fact]
    public void ReverseSignatureFollowsTheSubgraphOrder()
    {
        using var model = Model.CreateFromFile(Upstream("reverse_signature_model.tflite"));
        Assert.Equal(1, model.NumSignatures);
        Assert.Equal(["serving_default"], model.GetSignatureKeys());
        Assert.Equal(["y", "x"], model.GetSignatureInputNames());
        Assert.Equal(["sum", "prod"], model.GetSignatureOutputNames());
        var signature = model.GetSignature("serving_default");
        Assert.Equal(["y", "x"], signature.InputNames);
        Assert.Equal(["sum", "prod"], signature.OutputNames);

        // Signature names may differ from the underlying graph tensor names; both are accepted.
        foreach (var name in new[] { "y", "x", "serving_default_y:0", "serving_default_x:0" })
            Assert.Equal([1, 8], model.GetInputTensorType(0, name).Layout.Dimensions);
        foreach (var name in new[] { "sum", "prod", "PartitionedCall:1", "PartitionedCall:0" })
            Assert.Equal([1, 8], model.GetOutputTensorType(0, name).Layout.Dimensions);
        Assert.Equal(ElementType.Float32, model.GetInputTensorType("serving_default", "x").ElementType);
    }

    /// <summary>CcSignatureTest.Basic / Lookup on one_mul.tflite (no SignatureDef: the default signature over the
    /// main subgraph, named by its tensors).</summary>
    [Fact]
    public void DefaultSignatureAndLookups()
    {
        using var model = Model.CreateFromFile(Upstream("one_mul.tflite"));
        Assert.Equal(1, model.NumSignatures);
        var signature = model.GetSignature(0);
        Assert.Equal(Model.DefaultSignatureKey, signature.Key);
        Assert.Equal(["arg0", "arg1"], signature.InputNames);
        Assert.Equal(["tfl.mul"], signature.OutputNames);
        Assert.Same(signature, model.GetSignature(Model.DefaultSignatureKey));

        var e = Assert.Throws<LiteRtException>(() => model.GetSignature("nonexistent_find_sig"));
        Assert.Contains("Signature not found: nonexistent_find_sig", e.Message);
        e = Assert.Throws<LiteRtException>(() => model.GetSignatureIndex("nonexistent_index_sig"));
        Assert.Contains("Signature not found: nonexistent_index_sig", e.Message);
        e = Assert.Throws<LiteRtException>(() => model.GetSignatureInputNames("nonexistent_input_sig"));
        Assert.Contains("Signature not found: nonexistent_input_sig", e.Message);
        e = Assert.Throws<LiteRtException>(() => model.GetSignatureOutputNames("nonexistent_output_sig"));
        Assert.Contains("Signature not found: nonexistent_output_sig", e.Message);
        e = Assert.Throws<LiteRtException>(() => model.GetInputTensorType(0, "nonexistent_input_tensor"));
        Assert.Contains("Input tensor not found: nonexistent_input_tensor", e.Message);
        Assert.Equal(LiteRtStatus.ErrorNotFound, e.Status);
        e = Assert.Throws<LiteRtException>(() => model.GetOutputTensorType(0, "nonexistent_output_tensor"));
        Assert.Contains("Output tensor not found: nonexistent_output_tensor", e.Message);
        e = Assert.Throws<LiteRtException>(() => model.GetInputTensorType(0, 2));
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, e.Status);
    }

    /// <summary>A SignatureDef that lists only some subgraph inputs / outputs: the others (and one with an empty
    /// name) are named by their tensors (model_load.cc UnpackSignatures).</summary>
    [Fact]
    public void UnlistedSubgraphTensorsAreNamedByTheirTensors()
    {
        using var model = Model.CreateFromFile(Edited("partial_signature.tflite"));
        var signature = model.GetSignature("serving_default");
        Assert.Equal(["serving_default_y:0", "x"], signature.InputNames);
        Assert.Equal(["PartitionedCall:1", "PartitionedCall:0"], signature.OutputNames);
    }

    /// <summary>ModelLoadTest.RejectsInvalidSignatureTensorIndex and UnpackSignatures' other checks.</summary>
    [Theory]
    [InlineData("invalid_signature_tensor_index.tflite", LiteRtStatus.ErrorInvalidFlatbuffer)]
    [InlineData("signature_more_inputs_than_subgraph.tflite", LiteRtStatus.ErrorInvalidFlatbuffer)]
    [InlineData("invalid_signature_subgraph_index.tflite", LiteRtStatus.ErrorInvalidArgument)]
    public void RejectsInvalidSignatures(string file, LiteRtStatus status)
    {
        var e = Assert.Throws<LiteRtException>(() => Model.CreateFromFile(Edited(file)));
        Assert.Equal(status, e.Status);
    }

    /// <summary>A ranked tensor with a dynamic dimension reports its shape signature (-1); without has_rank the
    /// flatbuffer shape (1), as upstream's TflShapeInfo / AsDynamicShape.</summary>
    [Fact]
    public void DynamicDimensionsOfRankedTensorsAreMinusOne()
    {
        using (var model = Model.CreateFromFile(Upstream("simple_add_dynamic_shape_signature.tflite")))
        {
            Assert.Equal([-1, 128, 4], model.GetInputTensorType(0, 0).Layout.Dimensions);
            Assert.Equal([-1, 128, 4], model.GetInputTensorType(0, "arg1").Layout.Dimensions);
            Assert.Equal([-1, 128, 4], model.GetOutputTensorType(0, 0).Layout.Dimensions);
            // The compiled model reports the model's types; its layouts are the interpreter's shapes.
            using var compiled = CompiledModel.Create(Environment.Create(), model, HardwareAccelerator.Cpu);
            Assert.Equal([-1, 128, 4], compiled.GetInputTensorType(0, 0).Layout.Dimensions);
            Assert.Equal([1, 128, 4], compiled.GetInputTensorLayout(0, 0).Dimensions);
        }
        using (var model = Model.CreateFromFile(Edited("dynamic_shape_without_rank.tflite")))
        {
            Assert.Equal([1, 128, 4], model.GetInputTensorType(0, 0).Layout.Dimensions);
            Assert.Equal([1, 128, 4], model.GetOutputTensorType(0, "output").Layout.Dimensions);
        }
    }

    /// <summary>CompiledModel's index-based APIs (buffer creation, buffer requirements, tensor types, Run, Resize) follow
    /// the model signature's (= the subgraph's) order, like compiled_model.cc's subgraph_input_names; the name-keyed
    /// ones resolve names against the model's signature.</summary>
    [Fact]
    public void CompiledModelIndicesFollowTheSignatureOrder()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Upstream("reverse_signature_model.tflite"));
        using var compiled = CompiledModel.Create(env, model, HardwareAccelerator.Cpu);
        var runner = compiled.Interpreter.GetSignatureRunner("serving_default")!;
        // The runner's input_names() are the SignatureDef's (sorted) names, subgraph_input_names() the subgraph's order.
        Assert.Equal(["x", "y"], runner.InputNames);
        Assert.Equal(["prod", "sum"], runner.OutputNames);
        Assert.Equal(["y", "x"], runner.SubgraphInputNames);
        Assert.Equal(["sum", "prod"], runner.SubgraphOutputNames);
        Assert.Same(runner.InputTensor("y"), runner.InputTensor(0));
        Assert.Same(runner.OutputTensor("prod"), runner.OutputTensor(1));
        Assert.Equal(model.GetSignatureInputNames("serving_default"), compiled.GetSignatureInputNames("serving_default"));

        Assert.Equal(compiled.GetInputBufferRequirements(0, 1).BufferSize, compiled.GetInputBufferRequirements(0, "x").BufferSize);
        Assert.Equal(32, compiled.GetOutputBufferRequirements(0, "prod").BufferSize);
        Assert.Equal([1, 8], compiled.GetInputTensorType("serving_default", "serving_default_x:0").Layout.Dimensions);

        var x = Enumerable.Range(1, 8).Select(i => (float)i).ToArray();
        var y = Enumerable.Range(1, 8).Select(i => 0.5f * i + 3).ToArray();
        var inputs = compiled.CreateInputBuffers(0);
        var outputs = compiled.CreateOutputBuffers(0);
        inputs[0].Write<float>(y);
        inputs[1].Write<float>(x);
        compiled.Run(0, inputs, outputs);
        Assert.Equal(x.Zip(y, (a, b) => a + b).ToArray(), outputs[0].ToArray<float>());
        Assert.Equal(x.Zip(y, (a, b) => a * b).ToArray(), outputs[1].ToArray<float>());
        Assert.Same(compiled.Interpreter.Tensor(compiled.Interpreter.Inputs[0]), runner.InputTensor(0));

        // By name: the signature's names.
        using var sum = compiled.CreateOutputBuffer("serving_default", "sum");
        using var prod = compiled.CreateOutputBuffer("serving_default", "prod");
        compiled.Run("serving_default", new Dictionary<string, TensorBuffer> { ["x"] = inputs[1], ["y"] = inputs[0] },
            new Dictionary<string, TensorBuffer> { ["sum"] = sum, ["prod"] = prod });
        Assert.Equal(outputs[0].ToArray<float>(), sum.ToArray<float>());
        Assert.Equal(outputs[1].ToArray<float>(), prod.ToArray<float>());

        // ResizeInputTensor by index resizes the subgraph's input at that index ("x" is input 1).
        compiled.ResizeInputTensor(0, 1, [1, 8]);
        Assert.Throws<LiteRtException>(() => compiled.ResizeInputTensor(0, 2, [1, 8]));
        foreach (var b in inputs.Concat(outputs)) b.Dispose();
    }

    /// <summary>Without signature names for some subgraph inputs, CompiledModel still runs them by index and by the
    /// model signature's (tensor) names.</summary>
    [Fact]
    public void CompiledModelRunsPartialSignatures()
    {
        using var model = Model.CreateFromFile(Edited("partial_signature.tflite"));
        using var compiled = CompiledModel.Create(Environment.Create(), model, HardwareAccelerator.Cpu);
        var inputs = compiled.CreateInputBuffers(0);
        var outputs = compiled.CreateOutputBuffers(0);
        Assert.Equal(2, inputs.Length);
        Assert.Equal(2, outputs.Length);
        var x = Enumerable.Range(0, 8).Select(i => i - 2f).ToArray();
        var y = Enumerable.Range(0, 8).Select(i => 2f * i).ToArray();
        inputs[0].Write<float>(y);
        inputs[1].Write<float>(x);
        compiled.Run("serving_default",
            new Dictionary<string, TensorBuffer> { ["serving_default_y:0"] = inputs[0], ["x"] = inputs[1] },
            new Dictionary<string, TensorBuffer> { ["PartitionedCall:1"] = outputs[0], ["PartitionedCall:0"] = outputs[1] });
        Assert.Equal(x.Zip(y, (a, b) => a + b).ToArray(), outputs[0].ToArray<float>());
        Assert.Equal(x.Zip(y, (a, b) => a * b).ToArray(), outputs[1].ToArray<float>());
        foreach (var b in inputs.Concat(outputs)) b.Dispose();
    }
}
