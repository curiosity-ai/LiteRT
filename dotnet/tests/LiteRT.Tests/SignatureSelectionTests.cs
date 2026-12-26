// Ports of litert/cc/options/litert_runtime_options_test.cc, litert/c/options/litert_runtime_options_test.cc,
// litert/cc/options/litert_compiler_options_test.cc and litert/c/options/litert_compiler_options_test.cc (the options'
// values and checks), the signature selection cases of litert/cc/litert_compiled_model_test.cc
// (CpuRuntimeSignatureSelectionStillExecutes; NpuSignatureSelectionPrunesMetadataOnCacheHit's "unselected signature is
// rejected" check, on a CPU model) and litert/runtime/compiled_model.cc's InitializeActiveSubgraphs /
// ValidateSignatureIsActive, and tflite/interpreter_test.cc's ModifyGraphWithDelegate with active subgraphs.
// Port note: upstream checks the TOML payload of the options; the port keeps the values (the input-shape refinements as
// upstream's encoded entries), which are checked instead. Not ported: the NPU cases (compiler plugins, compilation
// cache, dispatch function names) and IdentifierIsStable (no opaque options).
using LiteRT.Runtime;
using Xunit;

namespace LiteRT.Tests;

public sealed class RuntimeOptionsTests
{
    private static LiteRtStatus StatusOf(Action action) => Assert.Throws<LiteRtException>(action).Status;

    [Fact]
    public void CreateWorksAndLeavesOptionsUnset()
    {
        var options = RuntimeOptions.Create();
        Assert.Equal(LiteRtStatus.ErrorNotFound, StatusOf(() => options.GetEnableProfiling()));
        Assert.Equal(LiteRtStatus.ErrorNotFound, StatusOf(() => options.GetErrorReporterMode()));
        Assert.Equal(LiteRtStatus.ErrorNotFound, StatusOf(() => options.GetCompressQuantizationZeroPoints()));
        Assert.Equal(LiteRtStatus.ErrorNotFound, StatusOf(() => options.GetDisableDelegateClustering()));
        Assert.Empty(options.SelectedSignatureKeys);
    }

    [Fact]
    public void EnableProfilingWorks()
    {
        var options = RuntimeOptions.Create();
        options.SetEnableProfiling(true);
        Assert.True(options.GetEnableProfiling());
    }

    [Fact]
    public void ErrorReporterModeWorks()
    {
        var options = RuntimeOptions.Create();
        options.SetErrorReporterMode(ErrorReporterMode.Stderr);
        Assert.Equal(ErrorReporterMode.Stderr, options.GetErrorReporterMode());
        Assert.Equal(2, (int)ErrorReporterMode.Buffer);
    }

    [Fact]
    public void CompressQuantizationZeroPointsWorks()
    {
        var options = RuntimeOptions.Create();
        options.SetCompressQuantizationZeroPoints(true);
        Assert.True(options.GetCompressQuantizationZeroPoints());
    }

    [Fact]
    public void DisableDelegateClusteringWorks()
    {
        var options = RuntimeOptions.Create();
        options.SetDisableDelegateClustering(true);
        Assert.True(options.GetDisableDelegateClustering());
    }

    /// <summary>OpaqueOptionsSerialization / OpaqueOptionsSerializationOptionality: every value is kept, and only the
    /// options that were set are.</summary>
    [Fact]
    public void KeepsTheValuesThatWereSet()
    {
        var options = RuntimeOptions.Create();
        options.SetEnableProfiling(true);
        Assert.Equal(LiteRtStatus.ErrorNotFound, StatusOf(() => options.GetErrorReporterMode()));
        Assert.Empty(options.SelectedSignatureKeys);
        options.SetErrorReporterMode(ErrorReporterMode.Stderr);
        options.SetCompressQuantizationZeroPoints(true);
        options.SetDisableDelegateClustering(true);
        options.SetSelectedSignatures(["decode", "prefill"]);
        Assert.True(options.GetEnableProfiling());
        Assert.Equal(ErrorReporterMode.Stderr, options.GetErrorReporterMode());
        Assert.True(options.GetCompressQuantizationZeroPoints());
        Assert.True(options.GetDisableDelegateClustering());
        Assert.Equal(["decode", "prefill"], options.SelectedSignatureKeys);
    }

    [Fact]
    public void SetSelectedSignaturesCopiesKeys()
    {
        var options = RuntimeOptions.Create();
        var keys = new List<string> { "decode", "prefill" };
        options.SetSelectedSignatures(keys);
        // Clear the caller's buffer to prove the keys were copied.
        keys.Clear();
        Assert.Equal(["decode", "prefill"], options.SelectedSignatureKeys);
    }

    [Fact]
    public void SelectedSignaturesValidatesInput()
    {
        var options = RuntimeOptions.Create();
        options.SetSelectedSignatures(["decode", "prefill"]);
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => options.SetSelectedSignatures([])));
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => options.SetSelectedSignatures([""])));
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => options.SetSelectedSignatures(["decode", "decode"])));
        // A rejected selection leaves the previous one.
        Assert.Equal(["decode", "prefill"], options.SelectedSignatureKeys);
    }

    [Fact]
    public void OptionsHaveRuntimeOptions()
    {
        var options = Options.Create();
        options.Runtime.SetSelectedSignatures(["decode"]);
        Assert.Equal(["decode"], options.Runtime.SelectedSignatureKeys);
    }
}

public sealed class CompilerOptionsTests
{
    private static LiteRtStatus StatusOf(Action action) => Assert.Throws<LiteRtException>(action).Status;

    [Fact]
    public void CreateSetAndGetDummyOptionWorks()
    {
        var options = CompilerOptions.Create();
        Assert.Equal(LiteRtStatus.ErrorNotFound, StatusOf(() => options.GetDummyOption()));
        options.SetDummyOption(true);
        Assert.True(options.GetDummyOption());
    }

    [Fact]
    public void SetAndGetPartitionStrategyReturnsSetValue()
    {
        var options = CompilerOptions.Create();
        // GetDefaultPartitionStrategy: not set.
        Assert.Equal(LiteRtStatus.ErrorNotFound, StatusOf(() => options.GetPartitionStrategy()));
        options.SetPartitionStrategy(CompilerPartitionStrategy.WeaklyConnected);
        Assert.Equal(CompilerPartitionStrategy.WeaklyConnected, options.GetPartitionStrategy());
        options.SetPartitionStrategy(CompilerPartitionStrategy.Acyclic);
        Assert.Equal(CompilerPartitionStrategy.Acyclic, options.GetPartitionStrategy());
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => options.SetPartitionStrategy((CompilerPartitionStrategy)3)));
        Assert.Equal(CompilerPartitionStrategy.Acyclic, options.GetPartitionStrategy());
    }

    [Fact]
    public void MaxPartitions()
    {
        var options = CompilerOptions.Create();
        Assert.Equal(LiteRtStatus.ErrorNotFound, StatusOf(() => options.GetMaxPartitions()));
        options.SetMaxPartitions(5);
        Assert.Equal(5UL, options.GetMaxPartitions());
    }

    [Fact]
    public void SetAndGetRejectPartialCompilation()
    {
        var options = CompilerOptions.Create();
        Assert.Equal(LiteRtStatus.ErrorNotFound, StatusOf(() => options.GetRejectPartialCompilation()));
        options.SetRejectPartialCompilation(true);
        Assert.True(options.GetRejectPartialCompilation());
        options.SetRejectPartialCompilation(false);
        Assert.False(options.GetRejectPartialCompilation());
    }

    [Fact]
    public void AddInputShapesKeepUpstreamsEntries()
    {
        var options = CompilerOptions.Create();
        int[] image = [1, 224, 224, 3], tokens = [1, -1];
        options.AddPositionalInputShape(image);
        options.AddPositionalInputShape("serving_default", tokens);
        options.AddTensorInputShape("arg0", image);
        options.AddTensorInputShape("serving_default", "arg0", image);
        options.AddSignatureInputShape("image", image);
        options.AddSignatureInputShape("decode", "tokens", tokens);
        Assert.Equal(["@1:224:224:3", "serving_default@1:-1"], options.PositionalInputShapes);
        Assert.Equal(["@arg0@1:224:224:3", "serving_default@arg0@1:224:224:3"], options.TensorInputShapes);
        Assert.Equal(["@image@1:224:224:3", "decode@tokens@1:-1"], options.SignatureInputShapes);
        Assert.False(options.HasShapeSpecializations);
    }

    [Fact]
    public void AddInputShapesRejectInvalidArgs()
    {
        var options = CompilerOptions.Create();
        int[] shape = [1, 2];
        // An empty span (a 0-D scalar shape) is valid.
        options.AddPositionalInputShape([]);
        options.AddTensorInputShape("arg0", []);
        options.AddSignatureInputShape("image", []);
        Assert.Equal(["@"], options.PositionalInputShapes);
        Assert.Equal(["@arg0@"], options.TensorInputShapes);
        Assert.Equal(["@image@"], options.SignatureInputShapes);

        // Empty tensor / input names are invalid.
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => options.AddTensorInputShape("", shape)));
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => options.AddSignatureInputShape("", shape)));
        // So are signature keys with '@' and keys or names that TOML cannot hold unescaped.
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => options.AddPositionalInputShape("a@b", shape)));
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => options.AddTensorInputShape("a\"b", "arg0", shape)));
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => options.AddSignatureInputShape("sig", "in\nput", shape)));
        Assert.Single(options.PositionalInputShapes);
        Assert.Single(options.TensorInputShapes);
        Assert.Single(options.SignatureInputShapes);
    }

    /// <summary>The input-shape refinements are for compiler plugins: on the CPU they are ignored, like upstream's.</summary>
    [Fact]
    public void InputShapeRefinementsAreIgnoredOnTheCpu()
    {
        var options = new Options { HardwareAccelerators = HardwareAccelerator.Cpu };
        options.Compiler.AddSignatureInputShape("arg0", [4, 2, 3]);
        options.Compiler.AddPositionalInputShape([4, 2, 3]);
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(SignatureSelectionTests.TestModel("dynamic_add_model.tflite"));
        using var compiled = CompiledModel.Create(env, model, options);
        using var reference = CompiledModel.Create(env, model, HardwareAccelerator.Cpu);
        Assert.Equal(reference.GetInputTensorLayout(0, 0).Dimensions, compiled.GetInputTensorLayout(0, 0).Dimensions);
        Assert.NotEqual([4, 2, 3], compiled.GetInputTensorLayout(0, 0).Dimensions);
    }
}

public sealed class SignatureSelectionTests
{
    internal static string TestModel(string name) => Path.Combine(AppContext.BaseDirectory, "testdata", "upstream", name);

    private static LiteRtException ErrorOf(Action action) => Assert.Throws<LiteRtException>(action);

    private static readonly float[] TestInput0 = [1, 2], TestInput1 = [10, 20], TestOutput = [11, 22];

    private static Options CpuOptions(params string[] selected)
    {
        var options = new Options { HardwareAccelerators = HardwareAccelerator.Cpu };
        if (selected.Length > 0) options.Runtime.SetSelectedSignatures(selected);
        return options;
    }

    // Small lengths for model_magic_test.tflite's magic numbers keep the memory of the tests low.
    private static Environment MagicEnvironment() =>
        Environment.Create([new(EnvironmentOptions.Tag.MagicNumberConfigs,
            new MagicNumberConfigs([new(8209, 1280, null), new(4099, 256, "prefill")]))]);

    private static Model ReadModel(string name) => Model.CreateFromBuffer(File.ReadAllBytes(TestModel(name)));

    /// <summary>Port of litert_compiled_model_test.cc's CpuRuntimeSignatureSelectionStillExecutes.</summary>
    [Fact]
    public void CpuRuntimeSignatureSelectionStillExecutes()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(TestModel("simple_model.tflite"));
        string key = model.GetSignature(0).Key;
        using var compiled = CompiledModel.Create(env, model, CpuOptions(key));
        var inputs = compiled.CreateInputBuffers();
        var outputs = compiled.CreateOutputBuffers();
        inputs[0].Write<float>(TestInput0);
        inputs[1].Write<float>(TestInput1);
        compiled.Run(inputs, outputs);
        var output = outputs[0].ToArray<float>();
        for (int i = 0; i < TestOutput.Length; i++) Assert.Equal(TestOutput[i], output[i], 1e-5f);
        foreach (var b in inputs.Concat(outputs)) b.Dispose();
    }

    /// <summary>The signatures that were not selected are rejected by every API that reaches their runner
    /// (ValidateSignatureIsActive), and their subgraphs are neither delegated nor allocated (active subgraphs); the
    /// model's view of them (keys, names, tensor types) stays.</summary>
    [Fact]
    public void UnselectedSignaturesAreRejectedAndNotAllocated()
    {
        using var env = MagicEnvironment();
        using var model = ReadModel("model_magic_test.tflite");
        using var compiled = CompiledModel.Create(env, model, CpuOptions("decode"));
        int decode = compiled.Model.GetSignatureIndex("decode"), prefill = compiled.Model.GetSignatureIndex("prefill");
        int decodeSubgraph = compiled.Model.GetSignature(decode).SubgraphIndex;
        int prefillSubgraph = compiled.Model.GetSignature(prefill).SubgraphIndex;
        Assert.NotEqual(decodeSubgraph, prefillSubgraph);
        Assert.Equal([decodeSubgraph], compiled.ActiveSubgraphIndices);
        Assert.NotEqual(0, compiled.Interpreter.Subgraph(decodeSubgraph).GetMemoryAllocInfo().arena);
        Assert.Equal((0L, 0L), compiled.Interpreter.Subgraph(prefillSubgraph).GetMemoryAllocInfo());

        const string message = "Signature 'prefill' was not selected when the compiled model was created.";
        var inputName = compiled.GetSignatureInputNames("prefill")[0];
        var outputName = compiled.GetSignatureOutputNames("prefill")[0];
        foreach (var call in new Action[]
                 {
                     () => compiled.GetInputBufferRequirements(prefill, 0),
                     () => compiled.GetInputBufferRequirements("prefill", inputName),
                     () => compiled.GetOutputBufferRequirements(prefill, 0),
                     () => compiled.GetOutputBufferRequirements("prefill", outputName),
                     () => compiled.GetInputTensorLayout(prefill, 0),
                     () => compiled.GetOutputTensorLayouts(prefill),
                     () => compiled.CreateInputBuffers("prefill"),
                     () => compiled.CreateOutputBuffers(prefill),
                     () => compiled.CreateInputBuffer("prefill", inputName),
                     () => compiled.CreateOutputBuffer("prefill", outputName),
                     () => compiled.ResizeInputTensor(prefill, 0, [1]),
                     () => compiled.ResizeInputTensorNonStrict("prefill", inputName, [1]),
                     () => compiled.Run(prefill, [], []),
                     () => compiled.Run("prefill", new Dictionary<string, TensorBuffer>(), new Dictionary<string, TensorBuffer>()),
                     () => compiled.RunAsync(prefill, [], []),
                 })
        {
            var e = ErrorOf(call);
            Assert.Equal(LiteRtStatus.ErrorNotFound, e.Status);
            Assert.Equal(message, e.Message);
        }
        // Out-of-range indices are reported first, as upstream does.
        Assert.Equal(LiteRtStatus.ErrorIndexOOB, ErrorOf(() => compiled.GetInputTensorLayout(compiled.Model.NumSignatures, 0)).Status);
        // The model's view of the signature stays.
        Assert.Contains("prefill", compiled.GetSignatureKeys());
        Assert.Equal(model.GetInputTensorType(prefill, 0).Layout.Dimensions, compiled.GetInputTensorType(prefill, 0).Layout.Dimensions);

        // The selected signature runs.
        var inputs = compiled.CreateInputBuffers("decode");
        var outputs = compiled.CreateOutputBuffers("decode");
        compiled.Run("decode", inputs, outputs);
        Assert.Equal((0L, 0L), compiled.Interpreter.Subgraph(prefillSubgraph).GetMemoryAllocInfo());
        foreach (var b in inputs.Concat(outputs)) b.Dispose();
    }

    /// <summary>Selected signatures compute what the same signatures compute without a selection.</summary>
    [Fact]
    public void SelectedSignaturesComputeTheSame()
    {
        static List<float[]> RunDecode(CompiledModel compiled)
        {
            var inputs = compiled.CreateInputBuffers("decode");
            var outputs = compiled.CreateOutputBuffers("decode");
            foreach (var input in inputs) input.Write<byte>(new byte[input.PackedSize]);
            compiled.Run("decode", inputs, outputs);
            var results = outputs.Where(o => o.TensorType.ElementType == ElementType.Float32).Select(o => o.ToArray<float>()).ToList();
            foreach (var b in inputs.Concat(outputs)) b.Dispose();
            return results;
        }
        using var env = MagicEnvironment();
        using var allModel = ReadModel("model_magic_test.tflite");
        using var all = CompiledModel.Create(env, allModel, CpuOptions());
        Assert.Equal(Enumerable.Range(0, all.Interpreter.SubgraphsSize), all.ActiveSubgraphIndices);
        using var selectedModel = ReadModel("model_magic_test.tflite");
        using var selected = CompiledModel.Create(env, selectedModel, CpuOptions("prefill", "decode"));
        Assert.Equal(RunDecode(all), RunDecode(selected));
    }

    [Fact]
    public void UnknownSelectedSignatureFailsCreate()
    {
        using var env = MagicEnvironment();
        using var model = ReadModel("model_magic_test.tflite");
        var e = ErrorOf(() => CompiledModel.Create(env, model, CpuOptions("decode", "missing")).Dispose());
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, e.Status);
        Assert.Equal("Unknown selected signature key: missing.", e.Message);
    }

    /// <summary>A model without SignatureDefs selects its main subgraph with the default signature key, and has no
    /// other key.</summary>
    [Fact]
    public void ModelWithoutSignaturesSelectsTheDefaultKey()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(TestModel("dynamic_add_model.tflite"));
        Assert.Equal(Model.DefaultSignatureKey, model.GetSignature(0).Key);
        using (var compiled = CompiledModel.Create(env, model, CpuOptions(Model.DefaultSignatureKey)))
        {
            Assert.Equal([0], compiled.ActiveSubgraphIndices);
            compiled.ResizeInputTensor(0, [1, 2, 3]);
            compiled.ResizeInputTensor(1, [1, 2, 3]);
            Assert.Equal([1, 2, 3], compiled.GetOutputTensorLayouts(0)[0].Dimensions);
        }
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument,
            ErrorOf(() => CompiledModel.Create(env, model, CpuOptions("serving_default")).Dispose()).Status);
    }

    // ------------------------------------------------------------------ interpreter_test.cc

    /// <summary>Records the subgraphs it is applied to and claims no node.</summary>
    private sealed class RecordingDelegate : TfLiteDelegate
    {
        public readonly List<int> PreparedSubgraphs = [];

        public override TfLiteStatus Prepare(TfLiteContext context)
        {
            PreparedSubgraphs.Add(context.Subgraph.SubgraphIndex);
            return TfLiteStatus.Ok;
        }
    }

    private static Interpreter InterpreterWithSubgraphs(int count)
    {
        var interpreter = new Interpreter(new DefaultErrorReporter());
        interpreter.AddSubgraphs(count);
        return interpreter;
    }

    [Fact]
    public void ModifyGraphWithDelegateUsesActiveSubgraphs()
    {
        using var interpreter = InterpreterWithSubgraphs(3);
        var d = new RecordingDelegate();
        Assert.Equal(TfLiteStatus.Ok, interpreter.ModifyGraphWithDelegate(d, [2, 0, 2]));
        Assert.Equal([0, 2], d.PreparedSubgraphs);
    }

    [Fact]
    public void ModifyGraphWithDelegateCanSkipMainSubgraph()
    {
        using var interpreter = InterpreterWithSubgraphs(3);
        var d = new RecordingDelegate();
        Assert.Equal(TfLiteStatus.Ok, interpreter.ModifyGraphWithDelegate(d, [2]));
        Assert.Equal([2], d.PreparedSubgraphs);
    }

    [Fact]
    public void ModifyGraphWithDelegateValidatesActiveSubgraphsBeforeDelegation()
    {
        using var interpreter = InterpreterWithSubgraphs(3);
        var d = new RecordingDelegate();
        Assert.NotEqual(TfLiteStatus.Ok, interpreter.ModifyGraphWithDelegate(d, [0, 3]));
        Assert.NotEqual(TfLiteStatus.Ok, interpreter.ModifyGraphWithDelegate(d, []));
        Assert.Empty(d.PreparedSubgraphs);
        // Without indices, every subgraph.
        Assert.Equal(TfLiteStatus.Ok, interpreter.ModifyGraphWithDelegate(d));
        Assert.Equal([0, 1, 2], d.PreparedSubgraphs);
    }

    /// <summary>The runtime option reaches the interpreter's subgraphs (InterpreterOptions::SetDisableDelegateClustering).</summary>
    [Fact]
    public void DisableDelegateClusteringReachesTheSubgraphs()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(TestModel("simple_model.tflite"));
        using (var compiled = CompiledModel.Create(env, model, CpuOptions()))
            Assert.False(compiled.Interpreter.PrimarySubgraph.DisableDelegateClustering);
        var options = CpuOptions();
        options.Runtime.SetDisableDelegateClustering(true);
        using (var compiled = CompiledModel.Create(env, model, options))
            Assert.True(compiled.Interpreter.PrimarySubgraph.DisableDelegateClustering);
    }
}
