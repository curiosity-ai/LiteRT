// Port of litert/cc/litert_compiled_model_test.cc's tensor type / layout / resize tests on the upstream test models
// simple_model.tflite (arg0, arg1: [2] -> tfl.add) and dynamic_add_model.tflite (arg0, arg1: [?, 2, 3] -> tfl.add).
using Xunit;

namespace LiteRT.Tests;

public sealed class CompiledModelShapeTests
{
    private static string TestModel(string name) => Path.Combine(AppContext.BaseDirectory, "testdata", "upstream", name);

    private static readonly float[] TestInput0 = [1, 2], TestInput1 = [10, 20], TestOutput = [11, 22];

    private static CompiledModel Create(Environment env, string name) =>
        CompiledModel.Create(env, Model.CreateFromFile(TestModel(name)), HardwareAccelerator.Cpu);

    /// <summary>CompiledModel::GetInputTensorType / GetOutputTensorType report the model's type (-1 for the dynamic
    /// dimension) whatever the input was resized to; GetInputTensorLayout / GetOutputTensorLayouts the current shapes.</summary>
    [Fact]
    public void TensorTypesAreTheModelsAndLayoutsTheCurrentShapes()
    {
        using var env = Environment.Create();
        using var compiled = Create(env, "dynamic_add_model.tflite");
        Assert.Equal([-1, 2, 3], compiled.GetInputTensorType(0, 0).Layout.Dimensions);
        Assert.Equal(ElementType.Float32, compiled.GetInputTensorType(0, "arg1").ElementType);
        Assert.Equal([-1, 2, 3], compiled.GetOutputTensorType(0, "tfl.add").Layout.Dimensions);
        compiled.ResizeInputTensor(0, [4, 2, 3]);
        compiled.ResizeInputTensor("arg1", [4, 2, 3]);
        Assert.Equal([-1, 2, 3], compiled.GetInputTensorType(0, 0).Layout.Dimensions);
        Assert.Equal([-1, 2, 3], compiled.GetInputTensorType("arg0").Layout.Dimensions);
        Assert.Equal([-1, 2, 3], compiled.GetOutputTensorType(Model.DefaultSignatureKey, "tfl.add").Layout.Dimensions);
        Assert.Equal([4, 2, 3], compiled.GetInputTensorLayout(0, 0).Dimensions);
        Assert.Equal([4, 2, 3], compiled.GetInputTensorLayout(0, 1).Dimensions);
        var layouts = compiled.GetOutputTensorLayouts(0);
        Assert.Single(layouts);
        Assert.Equal([4, 2, 3], layouts[0].Dimensions);
        Assert.Throws<LiteRtException>(() => compiled.GetInputTensorLayout(0, 2));
    }

    /// <summary>ResizeInputTensorReflectsInCreatedInputBufferForSignature.</summary>
    [Fact]
    public void ResizeInputTensorReflectsInCreatedInputBufferForSignature()
    {
        using var env = Environment.Create();
        using var compiled = Create(env, "dynamic_add_model.tflite");
        string key = Model.DefaultSignatureKey;
        int[] resized = [4, 2, 3];
        var inputs = new Dictionary<string, TensorBuffer>();
        foreach (var name in compiled.GetSignatureInputNames(key))
        {
            compiled.ResizeInputTensor(key, name, resized);
            var buffer = compiled.CreateInputBuffer(key, name);
            Assert.Equal(resized, buffer.TensorType.Layout.Dimensions);
            inputs[name] = buffer;
        }
        using var output = compiled.CreateOutputBuffer(key, "tfl.add");
        Assert.Equal(resized, output.TensorType.Layout.Dimensions);
        compiled.Run(key, inputs, new Dictionary<string, TensorBuffer> { ["tfl.add"] = output });
        foreach (var b in inputs.Values) b.Dispose();
    }

    /// <summary>CreateOutputBuffersDoesNotAllocateUnknownOutputLayouts (the buffers are created; the allocation info is
    /// a white-box check upstream).</summary>
    [Fact]
    public void CreateOutputBuffersOfDynamicModel()
    {
        using var env = Environment.Create();
        using var compiled = Create(env, "dynamic_add_model.tflite");
        var outputs = compiled.CreateOutputBuffers();
        Assert.Single(outputs);
        Assert.Equal([1, 2, 3], outputs[0].TensorType.Layout.Dimensions);
        using var named = compiled.CreateOutputBuffer("tfl.add");
        Assert.Equal([1, 2, 3], named.TensorType.Layout.Dimensions);
        outputs[0].Dispose();
    }

    /// <summary>ResizeInputTensorWithDynamicModel.</summary>
    [Fact]
    public void ResizeInputTensorWithDynamicModel()
    {
        using var env = Environment.Create();
        using var compiled = Create(env, "dynamic_add_model.tflite");
        compiled.ResizeInputTensor(0, [1, 2, 3]);
        Assert.Equal(1 * 2 * 3 * sizeof(float), compiled.GetInputBufferRequirements(0).BufferSize);
        compiled.ResizeInputTensor("arg0", [2, 2, 3]);
        Assert.Equal(2 * 2 * 3 * sizeof(float), compiled.GetInputBufferRequirements("arg0").BufferSize);
        compiled.ResizeInputTensor(0, 0, [3, 2, 3]);
        Assert.Equal(3 * 2 * 3 * sizeof(float), compiled.GetInputBufferRequirements(0, 0).BufferSize);

        int[] execDims = [1, 2, 3];
        compiled.ResizeInputTensor(0, execDims);
        compiled.ResizeInputTensor(1, execDims);
        Assert.Equal(execDims, compiled.GetInputTensorLayout(0, 0).Dimensions);
        Assert.Equal(execDims, compiled.GetInputTensorLayout(0, 1).Dimensions);
        long size0 = compiled.GetInputBufferRequirements(0).BufferSize, size1 = compiled.GetInputBufferRequirements(1).BufferSize;
        var type0 = compiled.GetInputTensorType(0, "arg0");
        var type1 = compiled.GetInputTensorType(0, "arg1");
        using var in0 = TensorBuffer.CreateManaged(env, TensorBufferType.HostMemory, new RankedTensorType(type0.ElementType, new Layout(execDims)), size0);
        using var in1 = TensorBuffer.CreateManaged(env, TensorBufferType.HostMemory, new RankedTensorType(type1.ElementType, new Layout(execDims)), size1);
        long outSize = compiled.GetOutputBufferRequirements(0).BufferSize;
        var outType = compiled.GetOutputTensorType(0, "tfl.add");
        var outLayouts = compiled.GetOutputTensorLayouts(0, updateAllocation: true);
        Assert.Single(outLayouts);
        using var output = TensorBuffer.CreateManaged(env, TensorBufferType.HostMemory, new RankedTensorType(outType.ElementType, outLayouts[0]), outSize);
        float[] input = [1, 2, 3, 4, 5, 6];
        in0.Write<float>(input);
        in1.Write<float>(input);
        compiled.Run([in0, in1], [output]);
        Assert.Equal([2f, 4, 6, 8, 10, 12], output.ToArray<float>());
    }

    /// <summary>ResizeInputTensorNonStrictAllowsStaticShapes, and the strict resize's checks
    /// (LiteRtCompiledModelT::ResizeInputTensorImpl).</summary>
    [Fact]
    public void ResizeInputTensorNonStrictAllowsStaticShapes()
    {
        using var env = Environment.Create();
        using var compiled = Create(env, "simple_model.tflite");
        var e = Assert.Throws<LiteRtException>(() => compiled.ResizeInputTensor(0, [4545]));
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, e.Status);
        Assert.Contains("New shape is not compatible with current shape.", e.Message);
        compiled.ResizeInputTensorNonStrict(0, [4545]);
        Assert.Equal(4545 * sizeof(float), compiled.GetInputBufferRequirements(0).BufferSize);
        // Back to the shape signature: compatible, but the tensor has no dynamic dimension.
        e = Assert.Throws<LiteRtException>(() => compiled.ResizeInputTensor(0, [2]));
        Assert.Contains("Tensor does not have a dynamic shape.", e.Message);
        // The same shape is a no-op, in both modes.
        compiled.ResizeInputTensor(1, [2]);

        using var dynamic = Create(env, "dynamic_add_model.tflite");
        e = Assert.Throws<LiteRtException>(() => dynamic.ResizeInputTensor(0, [2, 3]));
        Assert.Contains("New shape rank does not match current shape rank.", e.Message);
        e = Assert.Throws<LiteRtException>(() => dynamic.ResizeInputTensor(0, [2, 3, 3]));
        Assert.Contains("New shape is not compatible with current shape.", e.Message);
        e = Assert.Throws<LiteRtException>(() => dynamic.ResizeInputTensor(0, []));
        Assert.Contains("New shape must not be empty.", e.Message);
        e = Assert.Throws<LiteRtException>(() => dynamic.ResizeInputTensorNonStrict(0, [-1, 2, 3]));
        Assert.Contains("Dimensions must be nonnegative.", e.Message);
        e = Assert.Throws<LiteRtException>(() => dynamic.ResizeInputTensor(0, 2, [1, 2, 3]));
        Assert.Equal(LiteRtStatus.ErrorIndexOOB, e.Status);
        e = Assert.Throws<LiteRtException>(() => dynamic.ResizeInputTensor(1, 0, [1, 2, 3]));
        Assert.Equal(LiteRtStatus.ErrorIndexOOB, e.Status);
        e = Assert.Throws<LiteRtException>(() => dynamic.ResizeInputTensor("no_such_input", [1, 2, 3]));
        Assert.Equal(LiteRtStatus.ErrorNotFound, e.Status);
        Assert.Contains("Failed to find input: no_such_input", e.Message);
    }

    /// <summary>EmptyInputResizeAndRunTransitions.</summary>
    [Fact]
    public void EmptyInputResizeAndRunTransitions()
    {
        using var env = Environment.Create();
        foreach (bool strict in new[] { true, false })
        {
            using var compiled = Create(env, "dynamic_add_model.tflite");
            foreach (int rows in new[] { 0, 3, 0, 1 })
            {
                int[] dims = [rows, 2, 3];
                for (int input = 0; input < 2; input++)
                {
                    if (strict) compiled.ResizeInputTensor(input, dims);
                    else compiled.ResizeInputTensorNonStrict(input, dims);
                    Assert.Equal(rows * 6 * sizeof(float), compiled.GetInputBufferRequirements(input).BufferSize);
                }
                var inputs = compiled.CreateInputBuffers();
                var outputs = compiled.CreateOutputBuffers();
                var values = Enumerable.Repeat(2f, rows * 6).ToArray();
                if (values.Length > 0)
                    foreach (var b in inputs) b.Write<float>(values);
                compiled.Run(inputs, outputs);
                var layouts = compiled.GetOutputTensorLayouts(0);
                Assert.Single(layouts);
                Assert.Equal(dims, layouts[0].Dimensions);
                if (values.Length > 0) Assert.All(outputs[0].ToArray<float>(), v => Assert.Equal(4f, v));
                foreach (var b in inputs.Concat(outputs)) b.Dispose();
            }
            Assert.Throws<LiteRtException>(() => compiled.ResizeInputTensor(0, [-1, 2, 3]));
            Assert.Throws<LiteRtException>(() => compiled.ResizeInputTensorNonStrict(0, [-1, 2, 3]));
        }
    }

    /// <summary>EmptyInputAutomaticResizeTransitions: Run resizes a dynamic input to its buffer's layout.</summary>
    [Fact]
    public void EmptyInputAutomaticResizeTransitions()
    {
        using var env = Environment.Create();
        using var compiled = Create(env, "dynamic_add_model.tflite");
        foreach (int rows in new[] { 0, 3, 0, 1 })
        {
            var type = new RankedTensorType(ElementType.Float32, new Layout([rows, 2, 3]));
            long bytes = rows * 6 * sizeof(float);
            var inputs = new List<TensorBuffer>();
            for (int input = 0; input < 2; input++)
            {
                var buffer = TensorBuffer.CreateManaged(env, TensorBufferType.HostMemory, type, bytes);
                if (rows != 0) buffer.Write<float>(Enumerable.Repeat(2f, rows * 6).ToArray());
                inputs.Add(buffer);
            }
            using var output = TensorBuffer.CreateManaged(env, TensorBufferType.HostMemory, type, bytes);
            compiled.Run(inputs, [output]);
            var layouts = compiled.GetOutputTensorLayouts(0);
            Assert.Single(layouts);
            Assert.Equal([rows, 2, 3], layouts[0].Dimensions);
            if (rows != 0) Assert.All(output.ToArray<float>(), v => Assert.Equal(4f, v));
            foreach (var b in inputs) b.Dispose();
        }
    }

    /// <summary>InputTensorNeedsResize's errors and RegisterBuffer's shape check for static inputs.</summary>
    [Fact]
    public void RunRejectsIncompatibleInputLayouts()
    {
        using var env = Environment.Create();
        using var dynamic = Create(env, "dynamic_add_model.tflite");
        var outputs = dynamic.CreateOutputBuffers();
        using (var bad = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, 3, 3]))))
        using (var good = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, 2, 3]))))
        {
            var e = Assert.Throws<LiteRtException>(() => dynamic.Run([bad, good], outputs));
            Assert.Contains("Cannot auto-resize tensor arg0: static dimension mismatch at index 1 (current: 2, new: 3)", e.Message);
        }
        using (var bad = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([6]))))
        using (var good = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([1, 2, 3]))))
        {
            var e = Assert.Throws<LiteRtException>(() => dynamic.Run([good, bad], outputs));
            Assert.Contains("Cannot auto-resize tensor arg1: rank mismatch (current: 3, new: 1)", e.Message);
        }
        using var compiled = Create(env, "simple_model.tflite");
        var staticOutputs = compiled.CreateOutputBuffers();
        using var in0 = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([3])));
        using var in1 = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout([3])));
        var e2 = Assert.Throws<LiteRtException>(() => compiled.Run([in0, in1], staticOutputs));
        Assert.Contains("Cannot auto-resize tensor", e2.Message);
        Assert.Contains("no dynamic dimensions found", e2.Message);
    }

    /// <summary>SignatureAccessorsInvalidContext's tensor type and buffer requirement checks.</summary>
    [Fact]
    public void InvalidNamesAreReported()
    {
        using var env = Environment.Create();
        using var compiled = Create(env, "simple_model.tflite");
        void Fails(Action a, LiteRtStatus status, string message)
        {
            var e = Assert.Throws<LiteRtException>(a);
            Assert.Equal(status, e.Status);
            Assert.Contains(message, e.Message);
        }
        Fails(() => compiled.GetInputBufferRequirements("invalid_key_sig", "invalid_input_req"), LiteRtStatus.ErrorNotFound,
            "Signature not found: invalid_key_sig");
        Fails(() => compiled.GetInputBufferRequirements("invalid_input_req"), LiteRtStatus.ErrorNotFound, "Failed to find input: invalid_input_req");
        Fails(() => compiled.GetOutputBufferRequirements("invalid_key_sig", "invalid_output_req"), LiteRtStatus.ErrorNotFound,
            "Signature not found: invalid_key_sig");
        Fails(() => compiled.GetOutputBufferRequirements("invalid_output_req"), LiteRtStatus.ErrorNotFound,
            "Failed to find output: invalid_output_req");
        Fails(() => compiled.GetInputTensorType("invalid_key_sig", "invalid_input_type"), LiteRtStatus.ErrorNotFound,
            "Signature not found: invalid_key_sig");
        Fails(() => compiled.GetInputTensorType("invalid_input_type"), LiteRtStatus.ErrorNotFound, "Input tensor not found: invalid_input_type");
        Fails(() => compiled.GetOutputTensorType("invalid_key_sig", "invalid_output_type"), LiteRtStatus.ErrorNotFound,
            "Signature not found: invalid_key_sig");
        Fails(() => compiled.GetOutputTensorType("invalid_output_type"), LiteRtStatus.ErrorNotFound, "Output tensor not found: invalid_output_type");
        Fails(() => compiled.GetInputTensorType(0, 2), LiteRtStatus.ErrorInvalidArgument, "Input index out of bounds");
        Fails(() => compiled.GetOutputTensorType(0, 1), LiteRtStatus.ErrorInvalidArgument, "Output index out of bounds");
    }

    /// <summary>The static model runs with buffers created from its types (Basic).</summary>
    [Fact]
    public void Basic()
    {
        using var env = Environment.Create();
        using var compiled = Create(env, "simple_model.tflite");
        Assert.Equal(["arg0", "arg1"], compiled.GetSignatureInputNames(Model.DefaultSignatureKey));
        Assert.Equal(["tfl.add"], compiled.GetSignatureOutputNames(Model.DefaultSignatureKey));
        Assert.Equal([2], compiled.GetInputTensorType(0, 0).Layout.Dimensions);
        var inputs = compiled.CreateInputBuffers();
        var outputs = compiled.CreateOutputBuffers();
        inputs[0].Write<float>(TestInput0);
        inputs[1].Write<float>(TestInput1);
        compiled.Run(inputs, outputs);
        Assert.Equal(TestOutput, outputs[0].ToArray<float>());
        foreach (var b in inputs.Concat(outputs)) b.Dispose();
    }
}
