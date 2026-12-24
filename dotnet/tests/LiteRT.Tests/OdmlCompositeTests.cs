// Ports of tflite/delegates/xnnpack/odml_rms_norm_test.cc and odml_swiglu_test.cc: XNNPACK's lowering of the
// odml.rms_norm / odml.swiglu STABLEHLO_COMPOSITE ops (OdmlComposites), which the port's default mode runs like
// upstream's default CPU path. The models are upstream's (dummy decompositions), built by
// tools/golden/make_odml_composite_golden.py into tests/golden/odml_composites with the ai-edge-litert wheel's XNNPACK
// outputs (output_xnnpack_0). Upstream's "delegated into one XNNPACK partition" check becomes "the composite is
// lowered" and ExpectRejectedByDelegate / ExpectNotDelegated become "the decomposition runs", with upstream's message.
// The xnn_f32_odml_* goldens (real decompositions) are compared by GoldenTests.
// Not ported: ForceFP16WithWeight3D, ForceFP16WithoutWeight2D, ForceFp16SiluAndGeluTanh (the port has no
// TFLITE_XNNPACK_DELEGATE_FLAG_FORCE_FP16).
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using LiteRT.Runtime.Kernels.Ops;
using Xunit;

namespace LiteRT.Tests;

public sealed class OdmlCompositeTests
{
    private static string Dir => Path.Combine(GoldenTests.GoldenDir, "odml_composites");

    private sealed class Run : IDisposable
    {
        public readonly FlatBufferModel Model;
        public readonly Interpreter Interpreter;
        public readonly Dictionary<string, NpyArray> Io;

        public Run(string name, bool exact = false, int threads = 1, int[]? resize = null)
        {
            Io = Npz.Load(Path.Combine(Dir, name + ".npz"));
            Model = FlatBufferModel.BuildFromFile(Path.Combine(Dir, name + ".tflite"));
            Interpreter = new InterpreterBuilder(Model, new BuiltinOpResolver()).SetNumThreads(threads).Build();
            Interpreter.ApplyOptions(new InterpreterOptions { ExactRequantization = exact });
            if (resize != null) Assert.Equal(TfLiteStatus.Ok, Interpreter.ResizeInputTensor(Interpreter.Inputs[0], resize));
            Assert.Equal(TfLiteStatus.Ok, Interpreter.AllocateTensors());
            if (resize == null)
                for (int i = 0; i < Interpreter.Inputs.Count; i++) Io[$"input_{i}"].Data.CopyTo(Interpreter.InputTensor(i).AsBytes());
        }

        public (bool Lowered, string? Failure) Lowering => IfKernel.CompositeLowering(Interpreter.PrimarySubgraph.NodeAndRegistration(0).node);

        public void Invoke() => Assert.Equal(TfLiteStatus.Ok, Interpreter.Invoke());

        public float[] Output() => System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(Interpreter.OutputTensor(0).AsBytes()).ToArray();

        public void Dispose()
        {
            Interpreter.Dispose();
            Model.Dispose();
        }
    }

    // ------------------------------------------------------------------ odml_rms_norm_test.cc

    [Theory]
    [InlineData("rms_norm_FP32WithWeight3D", true, 1e-6f)]
    [InlineData("rms_norm_FP32WithoutWeight2D", false, 1e-5f)]
    [InlineData("rms_norm_FP32WithWeight4D", true, 1e-6f)]
    [InlineData("rms_norm_OptionalWeightTensorTreatedAsUnweighted", false, 1e-5f)]
    [InlineData("rms_norm_BroadcastWeightWithLeadingOne", true, 1e-6f)]
    public void RmsNormIsLowered(string name, bool withWeight, float epsilon)
    {
        foreach (int threads in new[] { 1, 4 })
        {
            using var r = new Run(name, threads: threads);
            Assert.Equal((true, null), r.Lowering);
            r.Invoke();
            var x = r.Io["input_0"].AsFloat();
            var w = withWeight ? r.Io["input_1"].AsFloat() : null;
            int channels = r.Interpreter.InputTensor(0).Dims[^1];
            var y = r.Output();
            // RunRmsNormTest's reference (double) and tolerance.
            for (int o = 0; o < x.Length / channels; o++)
            {
                double sumSq = 0;
                for (int c = 0; c < channels; c++) sumSq += (double)x[o * channels + c] * x[o * channels + c];
                double invRms = 1.0 / Math.Sqrt(sumSq / channels + epsilon);
                for (int c = 0; c < channels; c++)
                {
                    float expected = (float)(x[o * channels + c] * invRms * (w?[c] ?? 1.0f));
                    Assert.True(Math.Abs(y[o * channels + c] - expected) <= 1e-5f * Math.Max(1.0f, Math.Abs(expected)),
                        $"{name} [{o}, {c}]: {y[o * channels + c]} vs {expected}");
                }
            }
            AssertMatchesXnnpack(r, y, avx512Only: true);
        }
    }

    [Theory]
    [InlineData("rms_norm_MismatchedOutputShapeNotDelegated", "mismatching input and output shapes in odml.rms_norm operator")]
    [InlineData("rms_norm_IncompatibleWeightShapeNotDelegated", "incompatible weight shape in odml.rms_norm operator")]
    [InlineData("rms_norm_HigherRankWeightNotDelegated", "unsupported weight rank (3 > 2) in odml.rms_norm operator")]
    [InlineData("rms_norm_MalformedFlexbufferAttributesNotDelegated", "malformed attributes flexbuffer in odml.rms_norm operator")]
    public void RmsNormIsRejected(string name, string reason)
    {
        using var r = new Run(name);
        Assert.Equal((false, reason), r.Lowering);
        r.Invoke();
        // The dummy decompositions of the last three return x; upstream's interpreter falls back to them too.
        if (!name.Contains("Mismatched")) Assert.Equal(r.Io["output_xnnpack_0"].AsFloat(), r.Output());
    }

    [Fact]
    public void RmsNormNativeFP16SmallEpsilonNoOverflow()
    {
        using var r = new Run("rms_norm_NativeFP16SmallEpsilonNoOverflow");
        Assert.True(r.Lowering.Lowered);
        r.Invoke();
        var output = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(r.Interpreter.OutputTensor(0).AsBytes()).ToArray();
        for (int i = 0; i < 4; i++)
        {
            Assert.Equal(0x0000, output[i]);
            // Expected ~0.9915 (FP16 0x3bef), not +inf (0x7c00) or NaN.
            Assert.InRange(output[4 + i], 0x3bed, 0x3bf1);
        }
        Assert.Equal(r.Io["output_xnnpack_0"].Data, r.Interpreter.OutputTensor(0).AsBytes().ToArray());
    }

    /// <summary>FP16 tensors with a weight, for both inv_rms paths (FP16 multiply; FP32 multiply when eps <= 2.5e-10):
    /// bit for bit upstream's XNNPACK (the FP32 reduction is AVX-512's rsum2).</summary>
    [Theory]
    [InlineData("rms_norm_NativeFP16WithWeight")]
    [InlineData("rms_norm_NativeFP16SmallEpsilonWithWeight")]
    public void RmsNormFP16MatchesXnnpack(string name)
    {
        using var r = new Run(name);
        Assert.True(r.Lowering.Lowered);
        r.Invoke();
        var actual = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Half>(r.Interpreter.OutputTensor(0).AsBytes()).ToArray();
        var expected = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Half>(r.Io["output_xnnpack_0"].Data).ToArray();
        if (System.Runtime.Intrinsics.X86.Avx512F.IsSupported) Assert.Equal(expected, actual);
        else
            for (int i = 0; i < expected.Length; i++)
                Assert.True(Math.Abs((float)actual[i] - (float)expected[i]) <= 2e-3f * Math.Max(1f, Math.Abs((float)expected[i])));
    }

    [Fact]
    public void ExactModeRunsTheDecomposition()
    {
        using var r = new Run("rms_norm_FP32WithWeight3D", exact: true);
        Assert.False(r.Lowering.Lowered);
        r.Invoke();
        // The dummy decomposition returns x.
        Assert.Equal(r.Io["input_0"].AsFloat(), r.Output());
    }

    // ------------------------------------------------------------------ odml_swiglu_test.cc

    private static float Activation(float x, string activation)
    {
        if (activation is "gelu_tanh" or "gelu_pytorch_tanh")
        {
            const float kSqrt2OverPi = 0.7978845608028654f, kCoeff = 0.044715f;
            return 0.5f * x * (1.0f + MathF.Tanh(kSqrt2OverPi * (x + kCoeff * x * x * x)));
        }
        if (activation == "gelu") return 0.5f * x * (1.0f + (float)LiteRT.Runtime.Kernels.Internal.MathUtil.Erf(x * 0.7071067811865475));
        return x / (1.0f + MathF.Exp(-x));
    }

    [Theory]
    [InlineData("swiglu_SingleInputSiluDefault", "silu", false)]
    [InlineData("swiglu_SingleInputSiluNoAttributes", "silu", false)]
    [InlineData("swiglu_SingleInputGeluTanh", "gelu_tanh", false)]
    [InlineData("swiglu_SingleInputGeluPytorchTanh", "gelu_pytorch_tanh", false)]
    [InlineData("swiglu_SingleInputExactGelu", "gelu", false)]
    [InlineData("swiglu_TwoInputSilu", "silu", true)]
    [InlineData("swiglu_TwoInputGeluTanh", "gelu_tanh", true)]
    public void SwigluIsLowered(string name, string activation, bool twoInputs)
    {
        using var r = new Run(name);
        Assert.Equal((true, null), r.Lowering);
        r.Invoke();
        var x = r.Io["input_0"].AsFloat();
        var y = r.Output();
        if (twoInputs)
        {
            var u = r.Io["input_1"].AsFloat();
            for (int i = 0; i < y.Length; i++) Assert.True(Math.Abs(y[i] - Activation(x[i], activation) * u[i]) <= 1e-4f, $"{i}");
        }
        else
        {
            int gate = r.Interpreter.OutputTensor(0).Dims[^1];
            for (int row = 0; row < y.Length / gate; row++)
                for (int c = 0; c < gate; c++)
                {
                    float expected = Activation(x[row * 2 * gate + c], activation) * x[row * 2 * gate + gate + c];
                    Assert.True(Math.Abs(y[row * gate + c] - expected) <= 1e-4f, $"[{row}, {c}]");
                }
        }
        // XNNPACK's sigmoid has an AVX-512-specific kernel; its GELUs are the same on FMA3.
        AssertMatchesXnnpack(r, y, avx512Only: activation == "silu");
    }

    [Fact]
    public void SwigluDynamicReshape()
    {
        using var r = new Run("swiglu_DynamicReshape", resize: [2, 5, 16]);
        Assert.True(r.Lowering.Lowered);
        Assert.Equal([2, 5, 8], r.Interpreter.OutputTensor(0).Dims);
        var input = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(r.Interpreter.InputTensor(0).AsBytes());
        for (int i = 0; i < 2 * 5 * 16; i++) input[i] = i % 11 * 0.25f - 1.25f;
        var x = input.ToArray();
        r.Invoke();
        var y = r.Output();
        for (int row = 0; row < 10; row++)
            for (int c = 0; c < 8; c++)
                Assert.True(Math.Abs(y[row * 8 + c] - Activation(x[row * 16 + c], "silu") * x[row * 16 + 8 + c]) <= 1e-4f);
    }

    [Theory]
    [InlineData("swiglu_Rejects_OddSplit", "unsupported split dimensions (15 -> 7) in odml.swiglu operator")]
    [InlineData("swiglu_Rejects_GateSize", "unsupported gate_size attribute (6) in odml.swiglu operator")]
    [InlineData("swiglu_Rejects_Activation", "unsupported activation attribute \"relu\" in odml.swiglu operator")]
    [InlineData("swiglu_Rejects_Malformed", "malformed attributes flexbuffer in odml.swiglu operator")]
    [InlineData("swiglu_Rejects_TwoInputShapes", "mismatching input and output shapes in odml.swiglu operator")]
    [InlineData("swiglu_Rejects_TwoInputGateSize", "unsupported gate_size attribute (4) in odml.swiglu operator")]
    [InlineData("swiglu_Rejects_UnknownAttribute", "unsupported attribute \"alpha\" in odml.swiglu operator")]
    public void SwigluIsRejected(string name, string reason)
    {
        using var r = new Run(name);
        Assert.Equal((false, reason), r.Lowering);
        r.Invoke();
    }

    private static void AssertMatchesXnnpack(Run r, float[] y, bool avx512Only)
    {
        var expected = r.Io["output_xnnpack_0"].AsFloat();
        bool bitExact = avx512Only ? System.Runtime.Intrinsics.X86.Avx512F.IsSupported : System.Runtime.Intrinsics.X86.Fma.IsSupported;
        if (bitExact) Assert.Equal(expected, y);
        else
            for (int i = 0; i < y.Length; i++)
                Assert.True(Math.Abs(y[i] - expected[i]) <= 1e-5f * Math.Max(1f, Math.Abs(expected[i])), $"{i}: {y[i]} vs {expected[i]}");
    }

    // ------------------------------------------------------------------ flexbuffers::VerifyBuffer

    [Fact]
    public void FlexBuffersVerifier()
    {
        Assert.False(LiteRT.Runtime.Kernels.Internal.FlexBuffers.VerifyBuffer([0xFF, 0xFF, 0xFF]));
        Assert.False(LiteRT.Runtime.Kernels.Internal.FlexBuffers.VerifyBuffer([1, 2]));
        // Every composite attribute buffer of the goldens verifies.
        foreach (var file in Directory.EnumerateFiles(Dir, "*.tflite"))
        {
            using var model = FlatBufferModel.BuildFromFile(file);
            var op = model.Model.Subgraphs[0].Operators[0].BuiltinOptions2AsStableHLOCompositeOptions;
            var attributes = op.CompositeAttributes.ToArray();
            bool malformed = file.Contains("Malformed");
            Assert.Equal(!malformed, LiteRT.Runtime.Kernels.Internal.FlexBuffers.VerifyBuffer(attributes));
        }
    }
}
