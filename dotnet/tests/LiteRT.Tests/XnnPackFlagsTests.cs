// Tests for the XNNPACK delegate flags (CpuOptions::SetXNNPackFlags, litert/cc/options/litert_cpu_options.h; the
// TFLITE_XNNPACK_DELEGATE_FLAG_* of tflite/delegates/xnnpack/xnnpack_delegate.h). Golden xnn_flags_dynamic_fc
// (tools/golden/make_xnn_flags_golden.py): upstream's default CPU path leaves a float FULLY_CONNECTED with runtime weights
// or bias to the builtin kernel; DYNAMIC_FULLY_CONNECTED (LiteRT-LM's flags) gives it to XNNPACK.
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using Xunit;

namespace LiteRT.Tests;

public sealed class XnnPackFlagsTests
{
    private const uint LmFlags = (uint)(XnnPackFlags.Default | XnnPackFlags.DynamicFullyConnected | XnnPackFlags.EnableLatestOperators);
    private static string Golden(string name) => Path.Combine(GoldenTests.GoldenDir, name);

    // XNNPACK's f32 GEMM: the recorded avx512f chains are the fma3 ones; the avx / sse kernels differ. On Arm64 the
    // XNNPACK arrays are upstream's aarch64 recording (*_arm64_*); the builtin nodes keep the x86 arithmetic there.
    private static bool XnnGemmMatchesRecording => System.Runtime.Intrinsics.X86.Fma.IsSupported || Arm64;
    private static bool Arm64 => System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported;
    private static string Key(string key) => Arm64 ? key + "arm64_" : key;

    private static byte[][] RunInterpreter(InterpreterOptions options, int threads)
    {
        var io = Npz.Load(Golden("xnn_flags_dynamic_fc.npz"));
        using var model = FlatBufferModel.BuildFromFile(Golden("xnn_flags_dynamic_fc.tflite"));
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver(), new DefaultErrorReporter(), options).SetNumThreads(threads).Build();
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        for (int i = 0; i < it.Inputs.Count; i++) io[$"input_{i}"].Data.CopyTo(it.InputTensor(i).AsBytes());
        Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        return Enumerable.Range(0, it.Outputs.Count).Select(o => it.OutputTensor(o).AsBytes().ToArray()).ToArray();
    }

    /// <summary>Default flags: the dynamic nodes (outputs 0, 1, 3) are the builtin kernel's on every ISA, the quasi-static
    /// one (2) XNNPACK's; with DYNAMIC_FULLY_CONNECTED every node is XNNPACK's (the RELU after node 1 merged into it).</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void DynamicFullyConnectedFollowsTheFlag(int threads)
    {
        var io = Npz.Load(Golden("xnn_flags_dynamic_fc.npz"));
        var plain = RunInterpreter(new InterpreterOptions { ExactRequantization = false }, threads);
        for (int o = 0; o < plain.Length; o++)
        {
            if (o == 2 && !XnnGemmMatchesRecording) continue;
            if (o == 2) Assert.True(io[$"{Key("output_xnnpack_")}{o}"].Data.AsSpan().SequenceEqual(plain[o]), $"default flags, output {o}");
            else Assert.Equal(io[$"output_{o}"].Data, plain[o]);
            if (!Arm64) Assert.Equal(io[$"output_xnnpack_{o}"].Data, plain[o]);
        }
        var dynfc = RunInterpreter(new InterpreterOptions { ExactRequantization = false, XnnPackFlags = (XnnPackFlags)LmFlags }, threads);
        if (XnnGemmMatchesRecording)
            for (int o = 0; o < dynfc.Length; o++)
                Assert.True(io[$"{Key("output_xnnpack_dynfc_")}{o}"].Data.AsSpan().SequenceEqual(dynfc[o]), $"DYNAMIC_FULLY_CONNECTED, output {o}");
        Assert.False(io["output_xnnpack_dynfc_0"].Data.AsSpan().SequenceEqual(io["output_0"].Data)); // the flag matters here
        // Exact mode: the builtin kernels whatever the flags.
        var exact = RunInterpreter(new InterpreterOptions { ExactRequantization = true, XnnPackFlags = (XnnPackFlags)LmFlags }, threads);
        for (int o = 0; o < exact.Length; o++) Assert.Equal(io[$"output_{o}"].Data, exact[o]);
    }

    [Fact]
    public void CompiledModelTakesTheFlags()
    {
        var io = Npz.Load(Golden("xnn_flags_dynamic_fc.npz"));
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Golden("xnn_flags_dynamic_fc.tflite"));
        foreach (uint? flags in new uint?[] { null, LmFlags })
        {
            var options = Options.Create();
            options.Cpu.ExactRequantization = false;
            if (flags is uint f) options.Cpu.SetXNNPackFlags(f);
            Assert.Equal(flags ?? 0, options.Cpu.GetXNNPackFlags());
            using var compiled = CompiledModel.Create(env, model, options);
            var inputs = compiled.CreateInputBuffers();
            var outputs = compiled.CreateOutputBuffers();
            for (int i = 0; i < inputs.Length; i++) inputs[i].Write<byte>(io[$"input_{i}"].Data);
            compiled.Run(inputs, outputs);
            for (int o = 0; o < outputs.Length; o++)
            {
                // Default flags: the builtin kernel's nodes (0, 1, 3) and XNNPACK's (2); LiteRT-LM's flags: all XNNPACK's.
                string key = flags == null ? (o == 2 ? Key("output_xnnpack_") : "output_") : Key("output_xnnpack_dynfc_");
                var got = new byte[io[$"{key}{o}"].Data.Length];
                outputs[o].Read<byte>(got);
                if (XnnGemmMatchesRecording || (flags == null && o != 2)) Assert.Equal(io[$"{key}{o}"].Data, got);
            }
            foreach (var b in inputs.Concat(outputs)) b.Dispose();
        }
    }

    /// <summary>Flags the port does not reproduce are refused where they matter, with ErrorUnsupported.</summary>
    [Theory]
    // FORCE_FP16 (XnnFp16Tests): reproduced on x86-64, refused on Arm64 and for uncovered operators.
    [InlineData("add.tflite", (uint)(XnnPackFlags.Default | XnnPackFlags.ForceFp16), true)]
    [InlineData("add.tflite", (uint)XnnPackFlags.ForceFp16, true)]
    [InlineData("transpose_conv.tflite", (uint)(XnnPackFlags.Default | XnnPackFlags.ForceFp16), true)]
    [InlineData("hybrid_fc.tflite", (uint)(XnnPackFlags.Default | XnnPackFlags.ForceFp16), true)] // dynamically quantized (fp32 rewrite)
    [InlineData("xnn_fp16/dynamic_quant_tconv_refused.tflite", (uint)(XnnPackFlags.Default | XnnPackFlags.ForceFp16), false)] // upstream fails
    [InlineData("add.tflite", 0u, true)] // a float model: QS8 / QU8 do not matter
    [InlineData("add.tflite", (uint)(XnnPackFlags.Default | XnnPackFlags.TransientIndirectionBuffer | XnnPackFlags.VariableOperators |
        XnnPackFlags.EnableLatestOperators | XnnPackFlags.EnableSubgraphReshaping), true)]
    [InlineData("add.tflite", (uint)(XnnPackFlags.Default | XnnPackFlags.SlowConsistentArithmetic), false)]
    [InlineData("add.tflite", (uint)(XnnPackFlags.Default | XnnPackFlags.DisableSubgraphReshaping), false)]
    [InlineData("add.tflite", (uint)(XnnPackFlags.Default | XnnPackFlags.DisableDynamicallyQuantizedOps), false)]
    [InlineData("add.tflite", 0x1000u, false)]
    [InlineData("q_add_mul_mean.tflite", (uint)XnnPackFlags.Qu8, false)] // int8 tensors without QS8
    [InlineData("q_add_mul_mean.tflite", (uint)XnnPackFlags.Qs8, true)]
    [InlineData("xnn_q8_u8_add.tflite", (uint)XnnPackFlags.Qs8, false)] // uint8 tensors without QU8
    [InlineData("hybrid_fc.tflite", (uint)(XnnPackFlags.DynamicFullyConnected | XnnPackFlags.EnableLatestOperators), false)] // int8 weights
    public void UnreproducedFlagsAreRefused(string file, uint flags, bool accepted)
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Golden(file));
        var options = Options.Create();
        options.Cpu.SetXNNPackFlags(flags);
        if ((flags & (uint)XnnPackFlags.ForceFp16) != 0 &&
            LiteRT.Runtime.Kernels.Internal.Optimized.XnnF16Native.DefaultTier == LiteRT.Runtime.Kernels.Internal.Optimized.XnnF16Tier.None)
            accepted = false;
        if (accepted)
        {
            using var compiled = CompiledModel.Create(env, model, options);
            Assert.Equal((XnnPackFlags)flags, compiled.Interpreter.Subgraph(0).CpuBackendContext.XnnPackFlags);
            return;
        }
        var e = Assert.Throws<LiteRtException>(() => CompiledModel.Create(env, model, options));
        Assert.Equal(LiteRtStatus.ErrorUnsupported, e.Status);
        // The interpreter refuses them in ApplyOptions.
        using var fb = FlatBufferModel.BuildFromFile(Golden(file));
        using var it = new InterpreterBuilder(fb, new BuiltinOpResolver(), new DefaultErrorReporter()).Build();
        Assert.Equal(TfLiteStatus.Error, it.ApplyOptions(new InterpreterOptions { XnnPackFlags = (XnnPackFlags)flags }));
        Assert.Equal(XnnPackFlags.Default, it.Subgraph(0).CpuBackendContext.XnnPackFlags);
    }

    [Fact]
    public void FlagValuesAreUpstreams()
    {
        Assert.Equal(0x1u, (uint)XnnPackFlags.Qs8);
        Assert.Equal(0x4u, (uint)XnnPackFlags.ForceFp16);
        Assert.Equal(0x8u, (uint)XnnPackFlags.DynamicFullyConnected);
        Assert.Equal(0x40u, (uint)XnnPackFlags.EnableLatestOperators);
        Assert.Equal(0x800u, (uint)XnnPackFlags.DisableDynamicallyQuantizedOps);
        Assert.Equal(0u, Options.Create().Cpu.GetXNNPackFlags());
    }
}
