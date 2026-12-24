// Port of litert/runtime/magic_number_utils_test.cc (the ReplaceMagicNumbersIfAny and GetMagicNumberReplacements cases)
// and tests of the environment options and of CompiledModel with magic numbers against upstream LiteRT
// (tools/golden/make_magic_number_golden.py: the ai-edge-litert wheel's CompiledModel with magic number configs).
// Not ported: the ComputeMagicNumberOverrides cases (ComputeMagicNumberOverrides_*, ComputeMagicNumberOverridesInMemoryTest,
// DecompositionTest, ComputeMagicNumberOverridesCompositeTest), which test the shape specialization support that the
// port does not have. TargetIsNotReplacedAgain checks the replacement in place, without the overrides.
using System.Runtime.InteropServices;
using LiteRT.Schema.Tflite;
using Xunit;

namespace LiteRT.Tests;

public sealed unsafe class MagicNumberUtilsTests
{
    private static string TestModel(string name) => Path.Combine(AppContext.BaseDirectory, "testdata", "upstream", name);

    // Built by full_model_magic_test.textproto with random weights.
    private static Model LoadModel() => Model.CreateFromFile(TestModel("model_magic_test.tflite"));

    // The magic numbers (primes) of model_magic_test.tflite.
    private const long ContextMagicNumber = 8209; // All signatures.
    private const long PrefillMagicNumber = 4099; // "prefill" only.
    private const long DecodeBatchMagicNumber = 11; // "decode" only.

    private static Environment Env(MagicNumberConfig[] configs, MagicNumberVerification[]? verifications = null)
    {
        var options = new List<EnvironmentOptions.Option> { new(EnvironmentOptions.Tag.MagicNumberConfigs, new MagicNumberConfigs(configs)) };
        if (verifications != null)
            options.Add(new(EnvironmentOptions.Tag.MagicNumberVerifications, new MagicNumberVerifications(verifications)));
        return Environment.Create(options);
    }

    private static MagicNumberConfig[] Configs(long context, long prefill, long decodeBatch) =>
    [
        new(ContextMagicNumber, context, null),
        new(PrefillMagicNumber, prefill, "prefill"),
        new(DecodeBatchMagicNumber, decodeBatch, "decode"),
    ];

    private static MagicNumberVerification[] Verifications(string prefillTest, string decodeTest, bool superset) =>
        [new("prefill", prefillTest, superset), new("decode", decodeTest, superset)];

    private static LiteRtStatus StatusOf(Action action) => Assert.Throws<LiteRtException>(action).Status;

    [Fact]
    public void ReplaceMagicNumbersIfAny_NoMagicNumberConfigs()
    {
        using var model = LoadModel();
        Assert.Equal(0, MagicNumberUtils.ReplaceMagicNumbersIfAny(Environment.Create(), model));
        Assert.False(model.FlatbufferModified);
    }

    [Fact]
    public void ReplaceMagicNumbersIfAny_NoMagicNumberFound()
    {
        using var model = LoadModel();
        Assert.Equal(0, MagicNumberUtils.ReplaceMagicNumbersIfAny(Env([new(12347, 12288, null)]), model));
        // Configs that match nothing leave the model identified by its file.
        Assert.False(model.FlatbufferModified);
    }

    [Fact]
    public void ReplaceMagicNumbersIfAny_SuccessWithVerifications_LongContext()
    {
        using var model = LoadModel();
        var env = Env(Configs(8192, 4096, 10), Verifications("test_prefill_8192", "test_decode_8192", superset: false));
        Assert.Equal(3206, MagicNumberUtils.ReplaceMagicNumbersIfAny(env, model));
        Assert.True(model.FlatbufferModified);
    }

    [Fact]
    public void ReplaceMagicNumbersIfAny_SuccessWithVerifications_MediumContext()
    {
        using var model = LoadModel();
        var env = Env(Configs(1280, 1024, 5), Verifications("test_prefill_1280", "test_decode_1280", superset: false));
        Assert.Equal(3206, MagicNumberUtils.ReplaceMagicNumbersIfAny(env, model));
    }

    [Fact]
    public void ReplaceMagicNumbersIfAny_FailureWithVerifications_ShortContext()
    {
        using var model = LoadModel();
        var env = Env(Configs(128, 64, 3), Verifications("test_prefill_128", "test_decode_128", superset: false));
        Assert.Equal(LiteRtStatus.ErrorUnknown, StatusOf(() => MagicNumberUtils.ReplaceMagicNumbersIfAny(env, model)));
        // A failed verification can follow writes to the FlatBuffer.
        Assert.True(model.FlatbufferModified);
    }

    [Fact]
    public void ReplaceMagicNumbersIfAny_SuccessWithSupersetVerifications_ShortContext()
    {
        using var model = LoadModel();
        var env = Env(Configs(128, 64, 3), Verifications("test_prefill_128", "test_decode_128", superset: true));
        Assert.Equal(3206, MagicNumberUtils.ReplaceMagicNumbersIfAny(env, model));
    }

    [Fact]
    public void ReplaceMagicNumbersIfAny_SuccessWithoutVerifications()
    {
        using var model = LoadModel();
        Assert.Equal(3206, MagicNumberUtils.ReplaceMagicNumbersIfAny(Env(Configs(1280, 1024, 5)), model));
    }

    [Fact]
    public void ReplaceMagicNumbersIfAny_FailureWithWrongTestSignatures()
    {
        using var model = LoadModel();
        var env = Env(Configs(1280, 1024, 5), Verifications("test_prefill_1280", "wrong_test_decode", superset: false));
        Assert.Equal(LiteRtStatus.ErrorUnknown, StatusOf(() => MagicNumberUtils.ReplaceMagicNumbersIfAny(env, model)));
    }

    [Fact]
    public void ReplaceMagicNumbersIfAny_FailedWithWrongContextLength()
    {
        using var model = LoadModel();
        var env = Env(Configs(1240, 1024, 5), Verifications("test_prefill_1280", "test_decode_1280", superset: false));
        Assert.Equal(LiteRtStatus.ErrorUnknown, StatusOf(() => MagicNumberUtils.ReplaceMagicNumbersIfAny(env, model)));
    }

    [Fact]
    public void ReplaceMagicNumbersIfAny_FailedWithWrongPrefillLength()
    {
        using var model = LoadModel();
        var env = Env(Configs(1280, 512, 5), Verifications("test_prefill_1280", "test_decode_1280", superset: false));
        Assert.Equal(LiteRtStatus.ErrorUnknown, StatusOf(() => MagicNumberUtils.ReplaceMagicNumbersIfAny(env, model)));
    }

    [Fact]
    public void ReplaceMagicNumbersIfAny_FailureWithWrongDecodeBatchSize()
    {
        using var model = LoadModel();
        var env = Env(Configs(1280, 1024, 7), Verifications("test_prefill_1280", "test_decode_1280", superset: false));
        Assert.Equal(LiteRtStatus.ErrorUnknown, StatusOf(() => MagicNumberUtils.ReplaceMagicNumbersIfAny(env, model)));
    }

    // The dims of every tensor of a subgraph and the contents of its shape parameters (the inputs of RESHAPE, FILL,
    // ... that may hold magic numbers), keyed by tensor index.
    private static (Dictionary<int, int[]> Dims, Dictionary<int, int[]> Params) TakeSnapshot(Model model, string signatureKey)
    {
        var fb = model.FlatBuffer;
        var subgraph = fb.Model.Subgraphs[model.GetSignature(signatureKey).SubgraphIndex];
        var dims = new Dictionary<int, int[]>();
        for (int t = 0; t < subgraph.Tensors.Length; t++) dims[t] = MagicNumberUtils.LayoutDims(subgraph.Tensors[t]).ToArray();
        var parameters = new Dictionary<int, int[]>();
        for (int i = 0; i < subgraph.Operators.Length; i++)
        {
            var op = subgraph.Operators[i];
            var code = Runtime.InterpreterBuilder.GetBuiltinCode(fb.Model.OperatorCodes[(int)op.OpcodeIndex]);
            int index = code switch
            {
                BuiltinOperator.Fill => 0,
                BuiltinOperator.Reshape or BuiltinOperator.BroadcastTo or BuiltinOperator.Range => 1,
                BuiltinOperator.Slice => 2,
                _ => -1,
            };
            if (index < 0 || index >= op.Inputs.Length) continue;
            var tensor = subgraph.Tensors[op.Inputs[index]];
            if (tensor.Type != TensorType.Int32 || tensor.Buffer == 0) continue;
            var data = fb.GetBufferData(fb.Model.Buffers[(int)tensor.Buffer]);
            if (data.Length > 0) parameters[op.Inputs[index]] = MemoryMarshal.Cast<byte, int>(data).ToArray();
        }
        return (dims, parameters);
    }

    [Fact]
    public void TargetIsNotReplacedAgain()
    {
        // The prefill target is a multiple of the context magic number: replaced values are not matched again.
        const long prefillTarget = 2 * ContextMagicNumber;
        const long contextTarget = 8192;
        using var model = LoadModel();
        var before = TakeSnapshot(model, "prefill");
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

        var env = Env([new(PrefillMagicNumber, prefillTarget, "prefill"), new(ContextMagicNumber, contextTarget, null)]);
        Assert.True(MagicNumberUtils.ReplaceMagicNumbersIfAny(env, model) > 0);
        var after = TakeSnapshot(model, "prefill");
        foreach (var (index, oldDims) in before.Dims)
        {
            var dims = after.Dims[index];
            Assert.Equal(oldDims.Length, dims.Length);
            for (int i = 0; i < dims.Length; i++) Assert.Equal(Replaced(oldDims[i]), dims[i]);
        }
        Assert.True(numPrefill > 0);
        Assert.True(numContext > 0);

        // Shape parameters keep their size.
        numPrefill = numContext = 0;
        foreach (var (index, oldValues) in before.Params)
        {
            var values = after.Params[index];
            Assert.Equal(oldValues.Length, values.Length);
            for (int i = 0; i < values.Length; i++) Assert.Equal(Replaced(oldValues[i]), values[i]);
        }
        Assert.True(numPrefill > 0);
        Assert.True(numContext > 0);
    }

    [Fact]
    public void ReplaceMagicNumbersIfAny_InvalidConfigs()
    {
        using var model = LoadModel();
        // A magic number must be greater than 10.
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument,
            StatusOf(() => MagicNumberUtils.ReplaceMagicNumbersIfAny(Env([new(7, 128, null)]), model)));
    }

    [Fact]
    public void ReplaceMagicNumbersIfAny_TargetOverflows()
    {
        using var model = LoadModel();
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument,
            StatusOf(() => MagicNumberUtils.ReplaceMagicNumbersIfAny(Env([new(PrefillMagicNumber, long.MaxValue, "prefill")]), model)));
    }

    [Fact]
    public void GetMagicNumberReplacements_MatchesPrefix()
    {
        var configs = new MagicNumberConfigs(
        [
            new(ContextMagicNumber, 8192, null), new(PrefillMagicNumber, 4096, "prefill"), new(DecodeBatchMagicNumber, 10, "decode"),
        ]);
        var prefill = MagicNumberUtils.GetMagicNumberReplacements(configs, "prefill_128");
        Assert.Equal(2, prefill.Count);
        Assert.Equal(ContextMagicNumber, prefill[0].MagicNumber);
        Assert.Equal(8192, prefill[0].TargetNumber);
        Assert.True(prefill[0].AppliedToModel);
        Assert.Equal(PrefillMagicNumber, prefill[1].MagicNumber);
        Assert.Equal(4096, prefill[1].TargetNumber);
        Assert.True(prefill[1].AppliedToModel);

        var decode = MagicNumberUtils.GetMagicNumberReplacements(configs, "decode");
        Assert.Equal(2, decode.Count);
        Assert.Equal(DecodeBatchMagicNumber, decode[1].MagicNumber);

        Assert.Single(MagicNumberUtils.GetMagicNumberReplacements(configs, "other"));
    }

    // Port tests of the environment options (litert_environment_options.h, litert_magic_number_options.h).

    [Fact]
    public void EnvironmentKeepsItsOptions()
    {
        var configs = new MagicNumberConfigs([new(11, 8, null)]);
        var env = Environment.Create(
        [
            new(EnvironmentOptions.Tag.MagicNumberConfigs, configs),
            new(EnvironmentOptions.Tag.AutoRegisterAccelerators, (long)HardwareAccelerator.Cpu),
            // The first value of a tag is kept (LiteRtEnvironmentOptionsT::SetOption without overwrite).
            new(EnvironmentOptions.Tag.MagicNumberConfigs, new MagicNumberConfigs([])),
        ]);
        var options = env.GetOptions();
        Assert.Same(configs, options.GetOption(EnvironmentOptions.Tag.MagicNumberConfigs));
        Assert.Equal((long)HardwareAccelerator.Cpu, options.GetOption(EnvironmentOptions.Tag.AutoRegisterAccelerators));
        Assert.Equal(2, options.GetOptions().Count);
        Assert.False(options.TryGetOption(EnvironmentOptions.Tag.MagicNumberVerifications, out _));
        Assert.Equal(LiteRtStatus.ErrorNotFound, StatusOf(() => options.GetOption(EnvironmentOptions.Tag.DispatchLibraryDir)));
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument,
            StatusOf(() => Environment.Create([new(EnvironmentOptions.Tag.RuntimeAbiVersion, 1L)])));
    }

    [Fact]
    public void CreateMagicNumberConfigs()
    {
        var configs = MagicNumberConfigs.Create(2);
        Assert.Equal(2, configs.NumConfigs);
        configs.Configs[1] = new MagicNumberConfig(11, 8, "decode");
        Assert.Equal("decode", configs.Configs[1].SignaturePrefix);
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => MagicNumberConfigs.Create(0)));
        Assert.Equal(3, MagicNumberVerifications.Create(3).NumVerifications);
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, StatusOf(() => MagicNumberVerifications.Create(0)));
    }

    // CompiledModel with magic numbers vs upstream's CompiledModel (ai-edge-litert, XNNPACK).

    // Compares the model's shapes after the replacement with upstream's, and the outputs of `runSignatures` with
    // upstream's or, if given, with `reference` (signature key, output name -> expected values).
    private static void CheckAgainstUpstream(string modelFile, string golden, MagicNumberConfig[] configs, string[] runSignatures,
        MagicNumberVerification[]? verifications = null, Func<Dictionary<string, NpyArray>, string, string, float[]>? reference = null)
    {
        var expected = Npz.Load(Path.Combine(AppContext.BaseDirectory, "golden", "magic_numbers", golden));
        using var model = Model.CreateFromFile(TestModel(modelFile));
        using var compiled = CompiledModel.Create(Env(configs, verifications), model, HardwareAccelerator.Cpu);
        Assert.True(model.FlatbufferModified);
        foreach (var signature in model.Signatures)
        {
            // The model's shapes after the replacement, as upstream's model reports them.
            for (int i = 0; i < signature.InputNames.Count; i++)
                Assert.Equal(expected[$"shape_{signature.Key}_in_{signature.InputNames[i]}"].Cast<int>(),
                    model.GetInputTensorType(model.GetSignatureIndex(signature.Key), i).Layout.Dimensions);
            for (int i = 0; i < signature.OutputNames.Count; i++)
                Assert.Equal(expected[$"shape_{signature.Key}_out_{signature.OutputNames[i]}"].Cast<int>(),
                    model.GetOutputTensorType(model.GetSignatureIndex(signature.Key), i).Layout.Dimensions);
        }
        foreach (var key in runSignatures)
        {
            var signature = model.GetSignature(key);
            var inputs = compiled.CreateInputBuffers(key);
            var outputs = compiled.CreateOutputBuffers(key);
            try
            {
                for (int i = 0; i < inputs.Length; i++)
                {
                    var value = expected[$"input_{key}_{signature.InputNames[i]}"];
                    Assert.Equal(value.Data.Length, (int)inputs[i].Size);
                    inputs[i].Write<byte>(value.Data);
                }
                compiled.Run(key, inputs, outputs);
                int compared = 0;
                for (int i = 0; i < outputs.Length; i++)
                {
                    if (!expected.TryGetValue($"output_{key}_{signature.OutputNames[i]}", out var value)) continue;
                    var actual = new float[value.Count];
                    outputs[i].Read<float>(actual);
                    var want = reference?.Invoke(expected, key, signature.OutputNames[i]) ?? value.AsFloat();
                    for (int j = 0; j < want.Length; j++)
                        Assert.True(Math.Abs(actual[j] - want[j]) <= 1e-5f + 1e-4f * Math.Abs(want[j]),
                            $"{key}/{signature.OutputNames[i]}[{j}]: {actual[j]} vs {want[j]}");
                    compared++;
                }
                Assert.True(compared > 0);
            }
            finally
            {
                foreach (var b in inputs) b.Dispose();
                foreach (var b in outputs) b.Dispose();
            }
        }
    }

    [Fact]
    public void CompiledModelReplacesMagicNumbersInCompositeOps()
    {
        // 131 in the input shape and in the decomposition's slice size, cache_size = 2 * 4099 in the attributes of
        // odml.cache_update.
        // Upstream's XNNPACK runs odml.rms_norm as an RMS norm, not its decomposition (whose body is not one), so the
        // outputs are checked against the decomposition with the replaced slice size: concat(x[:, :, :4] twice) * scale,
        // doubled by odml.cache_update's decomposition. The shapes are upstream's.
        CheckAgainstUpstream("magic_number_composite.tflite", "composite.npz", [new(131, 64, null), new(4099, 1024, null)],
            ["serving_default"], reference: (expected, _, _) =>
            {
                var x = expected["input_serving_default_x"].AsFloat();
                var scale = expected["input_serving_default_scale"].AsFloat();
                var y = new float[x.Length];
                for (int row = 0; row < 64; row++)
                    for (int c = 0; c < 8; c++)
                    {
                        float v = x[row * 8 + c % 4] * scale[c];
                        y[row * 8 + c] = v + v;
                    }
                return y;
            });
        using var model = Model.CreateFromFile(TestModel("magic_number_composite.tflite"));
        int count = MagicNumberUtils.ReplaceMagicNumbersIfAny(Env([new(131, 64, null), new(4099, 1024, null)]), model);
        Assert.True(count > 0);
        var fb = model.FlatBuffer.Model;
        bool foundCacheSize = false;
        for (int s = 0; s < fb.Subgraphs.Length; s++)
        {
            var ops = fb.Subgraphs[s].Operators;
            for (int i = 0; i < ops.Length; i++)
            {
                var options = ops[i].BuiltinOptions2AsStableHLOCompositeOptions;
                if (options.IsNull || options.Name != "odml.cache_update") continue;
                fixed (byte* p = options.CompositeAttributes)
                {
                    var root = FlexBuffers.GetRoot(p, options.CompositeAttributes.Length);
                    var (keys, values) = FlexBuffers.GetMapEntries(p, options.CompositeAttributes.Length, root);
                    for (int k = 0; k < keys.Length; k++)
                    {
                        if (keys[k].AsKeyString() != "cache_size") continue;
                        Assert.Equal(2 * 1024, values[k].AsInt64());
                        foundCacheSize = true;
                    }
                }
            }
        }
        Assert.True(foundCacheSize);
    }

    [Fact]
    public void CompiledModelReplacesMagicNumbersLikeUpstream()
    {
        CheckAgainstUpstream("model_magic_test.tflite", "model_magic_test_short.npz", Configs(128, 64, 3), ["prefill", "decode"],
            Verifications("test_prefill_128", "test_decode_128", superset: true));
    }

    [Fact]
    public void CompiledModelFailsVerification()
    {
        using var model = LoadModel();
        var env = Env(Configs(128, 64, 3), Verifications("test_prefill_128", "test_decode_128", superset: false));
        Assert.Equal(LiteRtStatus.ErrorUnknown, StatusOf(() => CompiledModel.Create(env, model, HardwareAccelerator.Cpu).Dispose()));
    }

    [Fact]
    public void ReplacedSignatureRunsLikeItsTestSignature()
    {
        // After the replacement, "decode" equals "test_decode_1280" in all aspects (the verification), so both give
        // the same outputs for the same inputs.
        using var model = LoadModel();
        using var compiled = CompiledModel.Create(Env(Configs(1280, 1024, 5), Verifications("test_prefill_1280", "test_decode_1280", false)),
            model, HardwareAccelerator.Cpu);
        float[] Run(string key)
        {
            var inputs = compiled.CreateInputBuffers(key);
            var outputs = compiled.CreateOutputBuffers(key);
            var names = model.GetSignature(key).InputNames;
            var rng = new Random(7);
            for (int i = 0; i < inputs.Length; i++)
            {
                var type = compiled.Model.GetInputTensorType(model.GetSignatureIndex(key), names[i]);
                int n = (int)type.Layout.NumElements;
                if (type.ElementType == ElementType.Int32) inputs[i].Write<int>(Enumerable.Range(0, n).Select(_ => rng.Next(100)).ToArray());
                else inputs[i].Write<float>(Enumerable.Range(0, n).Select(_ => names[i].Contains("kv") ? 0f : (float)rng.NextDouble()).ToArray());
            }
            compiled.Run(key, inputs, outputs);
            int logits = model.GetSignature(key).OutputNames.ToList().IndexOf("logits");
            var result = new float[outputs[logits].Size / sizeof(float)];
            outputs[logits].Read<float>(result);
            foreach (var b in inputs.Concat(outputs)) b.Dispose();
            return result;
        }
        Assert.Equal(Run("test_decode_1280"), Run("decode"));
    }
}
