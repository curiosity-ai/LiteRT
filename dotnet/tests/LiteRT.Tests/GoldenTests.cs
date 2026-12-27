// Golden tests: run each model under tests/golden with the C# runtime and compare against the
// outputs recorded from the upstream LiteRT runtime (see tools/golden/make_golden.py).
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using LiteRT.Runtime.Kernels.Ops;
using Xunit;
using Xunit.Abstractions;

namespace LiteRT.Tests;

public class GoldenTests(ITestOutputHelper output)
{
    public static string GoldenDir => Path.Combine(AppContext.BaseDirectory, "golden");

    /// <summary>
    /// Optional extra golden directory (same layout as tests/golden) for large models that are not
    /// committed, e.g. Keras applications: set LITERT_EXTRA_GOLDEN_DIR. Its cases are named "x/&lt;name&gt;".
    /// </summary>
    public static string? ExtraDir => System.Environment.GetEnvironmentVariable("LITERT_EXTRA_GOLDEN_DIR");

    public static IEnumerable<object[]> Cases()
    {
        var names = Directory.EnumerateFiles(GoldenDir, "*.tflite").Select(Path.GetFileNameWithoutExtension).ToList();
        if (ExtraDir is { Length: > 0 } extra && Directory.Exists(extra))
            names.AddRange(Directory.EnumerateFiles(extra, "*.tflite").Select(f => "x/" + Path.GetFileNameWithoutExtension(f)));
        return names.Order().Select(n => new object[] { n! });
    }

    private static string CasePath(string name, string ext) =>
        name.StartsWith("x/") ? Path.Combine(ExtraDir!, name[2..] + ext) : Path.Combine(GoldenDir, name + ext);

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesUpstream(string name) => RunCase(name, numThreads: 1);

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesUpstreamMultiThreaded(string name) => RunCase(name, numThreads: 4);

    /// <summary>
    /// Default (fp32) requantization: integer outputs stay within a few quantization steps of upstream's
    /// builtin kernels and, where recorded (<c>output_xnnpack_*</c>), of upstream's XNNPACK path, whose
    /// requantization arithmetic it uses.
    /// </summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void FastRequantizationMatchesUpstream(string name) => RunCase(name, numThreads: 2, exact: false);

    /// <summary>
    /// Dynamic-range models whose fully connected layers XNNPACK runs dynamically quantized (qd8 activations): by
    /// default the port reproduces that arithmetic, so its float outputs match <c>output_xnnpack_*</c> to the usual
    /// float tolerance (not just within the builtin kernels' quantization noise).
    /// </summary>
    [Theory]
    [InlineData("fc_int4_hybrid")]
    [InlineData("hybrid_fc")]
    [InlineData("hybrid_fc_zero_row")]
    [InlineData("hybrid_e2e_decoder")]
    [InlineData("hybrid_conv")]
    [InlineData("sparse_fc_hybrid")]
    public void DynamicQuantizationMatchesXnnpack(string name) => RunCase(name, numThreads: 2, exact: false, againstXnnpack: true);

    public static IEnumerable<object[]> XnnBitExactCases() =>
        Cases().Where(c => ((string)c[0]).StartsWith("avg_pool_xnn_", StringComparison.Ordinal)
                           || ((string)c[0]).StartsWith("xnn_f32_", StringComparison.Ordinal)
                           || ((string)c[0]).StartsWith("xnn_qb4w_", StringComparison.Ordinal)
                           || ((string)c[0]).StartsWith("xnn_qd8_conv_", StringComparison.Ordinal)
                           || ((string)c[0]).StartsWith("xnn_qd8_tconv_", StringComparison.Ordinal)
                           || ((string)c[0]).StartsWith("xnn_qd8_fc_", StringComparison.Ordinal)
                           || ((string)c[0]).StartsWith("xnn_qd8_bmm_", StringComparison.Ordinal)
                           || (string)c[0] is "fc_int4_blockwise" or "exact_f32_hybrid_batch_matmul" or "q_batch_matmul_mixed"
                           || FloatBatchMatMulCases.Contains((string)c[0]));

    /// <summary>Float BATCH_MATMUL goldens with XNNPACK outputs: the default mode runs XNNPACK's f32 batch matrix multiply
    /// (packed B, one FMA chain per output over k).</summary>
    private static readonly string[] FloatBatchMatMulCases =
    [
        "batch_matmul", "batch_matmul_adj", "batch_matmul_adj_x", "batch_matmul_adj_y_small_m", "batch_matmul_adj_y_small_m_bcast",
        "batch_matmul_const_rhs", "batch_matmul_rank2", "exact_f32_batch_matmul", "exact_f32_batch_matmul_adj_y",
    ];

    /// <summary>
    /// Float kernels that the default mode runs in XNNPACK's arithmetic match upstream's default CPU path bit for bit:
    /// AVERAGE_POOL_2D (9-tap passes, TF SAME pixelwise divisors, separable decomposition), the FULLY_CONNECTED /
    /// CONV_2D GEMMs (one FMA chain per output starting at the bias), the unary / softmax micro-kernels and the
    /// blockwise int4 FULLY_CONNECTED (qdu8-f32-qb4w) and the dynamically quantized CONV_2D (qd8-f32-qc8w).
    /// </summary>
    [Theory]
    [MemberData(nameof(XnnBitExactCases))]
    public void XnnpackFloatKernelsAreBitExact(string name)
    {
        // The goldens were recorded with XNNPACK's AVX-512 / FMA micro-kernels; without FMA (the SSE tier) the port, like
        // XNNPACK's SSE kernels, multiplies and adds separately, so only the usual float tolerance applies. Kernels with
        // an AVX-512-specific algorithm (vrsqrt14ps, lookup tables, vscalefps) match only on AVX-512.
        bool avx512Only = Avx512OnlyXnnCases.Any(p => name.StartsWith(p, StringComparison.Ordinal));
        bool bitExact = !name.StartsWith("xnn_f32_", StringComparison.Ordinal)
                        || (avx512Only ? System.Runtime.Intrinsics.X86.Avx512F.IsSupported
                            : System.Runtime.Intrinsics.X86.Fma.IsSupported || System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported);
        // On ARM only the kernels whose NEON variant is the same template as the recorded x86 one can match.
        // Blockwise int4 FULLY_CONNECTED: recorded with XNNPACK's AVX512-VNNI (qdu8) kernels; its avx2 and sse / avx
        // kernels round differently (see FullyConnectedQb4w), so other ISAs get the float tolerance.
        if (name.StartsWith("xnn_qb4w_", StringComparison.Ordinal) || name == "fc_int4_blockwise")
            bitExact = FullyConnectedQb4w.Current == FullyConnectedQb4w.Variant.Avx512Vnni;
        // Dynamically quantized CONV_2D / TRANSPOSE_CONV: exact integer sums and the recorded kernels' FMA epilogue,
        // which XNNPACK's avx2 and NEON kernels share; its sse2 / sse41 kernels (x86 without AVX2) multiply and add
        // separately, like the port there (Qd8.Epilogue), so those tiers get the float tolerance. The *_builtin
        // TRANSPOSE_CONV case is not delegated: the builtin hybrid kernel (scalar float multiplies and adds after
        // NeonAsymmetricQuantizeFloats) matches on every x86 tier. On Arm64 the port follows upstream's aarch64 build
        // (the 4x16c4 asm kernels' unfused epilogue, the fused builtin scatter), which XnnpackArm64OutputsAreBitExact
        // checks; against the x86 recording the float tolerance applies.
        // The same holds for the dynamically quantized FULLY_CONNECTED cases (xnn_qd8_fc_*; on Arm64 KleidiAI's qp8
        // kernels, FullyConnectedQd8.UsesKai).
        if (name.StartsWith("xnn_qd8_conv_", StringComparison.Ordinal) || name.StartsWith("xnn_qd8_tconv_", StringComparison.Ordinal)
            || name.StartsWith("xnn_qd8_fc_", StringComparison.Ordinal))
            bitExact = !System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported && (Qd8.FusedEpilogue || name.EndsWith("_builtin", StringComparison.Ordinal));
        // Dynamically quantized BATCH_MATMUL (and the hybrid BATCH_MATMULs of two older goldens): the same GEMMs without
        // a bias, where fma(x, s, 0) and x · s + 0 round alike, so every x86 tier matches (checked against the pinned
        // XNNPACK with its tiers masked).
        if (name.StartsWith("xnn_qd8_bmm_", StringComparison.Ordinal) || name is "exact_f32_hybrid_batch_matmul" or "q_batch_matmul_mixed")
            bitExact = true;
        // Float BATCH_MATMUL: XNNPACK's avx512f and fma3 GEMMs run the same FMA chains (the recording, made with the
        // avx512f kernels, pins both tiers; NEON's neonfma kernels too, the aarch64 recording is identical); its avx / sse
        // kernels multiply and add separately like the port there, so the float tolerance applies on those tiers.
        if (FloatBatchMatMulCases.Contains(name))
            bitExact = System.Runtime.Intrinsics.X86.Fma.IsSupported || System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported;
        // On Arm64 KleidiAI's qp8 rows (rounded half away from zero) differ from XNNPACK's x86 ones by whole steps on the
        // half-integer `ties` rows, beyond any float tolerance: there the port is held to upstream's aarch64 recording.
        string key = "output_xnnpack_";
        if (System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported && HasArm64Recording(name)
            && (name.StartsWith("xnn_qd8_bmm_", StringComparison.Ordinal) || name.StartsWith("xnn_qd8_fc_", StringComparison.Ordinal)
                || name is "exact_f32_hybrid_batch_matmul" or "q_batch_matmul_mixed"))
            (key, bitExact) = ("output_xnnpack_arm64_", true);
        if (System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported && name.StartsWith("xnn_f32_", StringComparison.Ordinal)
            && !NeonSameAsX86XnnCases.Any(p => name.StartsWith(p, StringComparison.Ordinal)))
            bitExact = false;
        // Off AVX-512, rsqrt / sqrt start from vrsqrtps instead of vrsqrt14ps: where FTZ skips the Newton step
        // (x > 2^126) that estimate's error stays, so allow twice XNNPACK's own deviation from the builtin kernels.
        bool slack = avx512Only && !bitExact;
        RunCase(name, numThreads: 1, exact: false, againstXnnpack: true, bitExact: bitExact, xnnSlack: slack, xnnKey: key);
        RunCase(name, numThreads: 4, exact: false, againstXnnpack: true, bitExact: bitExact, xnnSlack: slack, xnnKey: key);
    }

    public static IEnumerable<object[]> XnnQuantizedCases() =>
        Cases().Where(c => ((string)c[0]).StartsWith("xnn_q8_", StringComparison.Ordinal)
                           || (string)c[0] is "q_mean_spatial" or "q_add_mul_mean" or "q_leaky_relu" or "q_transpose_conv" or "q_uint8_ops");

    /// <summary>
    /// Quantized kernels whose default mode is XNNPACK's arithmetic (int8 / uint8 MEAN and SUM, LEAKY_RELU, int8
    /// TRANSPOSE_CONV, uint8 CONV_2D / DEPTHWISE_CONV_2D / FULLY_CONNECTED / ADD / SUB / MUL, the int8 / uint8 LOGISTIC /
    /// TANH and int8 ELU tables) or, for nodes the delegate rejects (int4-filter depthwise), the builtin optimized kernels'
    /// match upstream's default CPU path bit for bit (the same integers on every x86 ISA; on Arm64 the aarch64 recording).
    /// </summary>
    [Theory]
    [MemberData(nameof(XnnQuantizedCases))]
    public void XnnpackQuantizedKernelsAreBitExact(string name)
    {
        // On Arm64 against upstream's aarch64 recording where the port follows it (the int8 ELU table differs there:
        // upstream's Arm64 build fuses its quantization into an fma), else against the x86 one.
        string key = System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture == System.Runtime.InteropServices.Architecture.Arm64
                     && HasArm64Recording(name) && !Arm64Gaps.Contains(name)
            ? "output_xnnpack_arm64_" : "output_xnnpack_";
        RunCase(name, numThreads: 1, exact: false, againstXnnpack: true, bitExact: true, xnnKey: key);
        RunCase(name, numThreads: 4, exact: false, againstXnnpack: true, bitExact: true, xnnKey: key);
    }

    public static IEnumerable<object[]> ExactF32Cases() =>
        Cases().Where(c => ((string)c[0]).StartsWith("exact_f32_", StringComparison.Ordinal)
                           || ((string)c[0]).StartsWith("xnn_qd8_bmm_", StringComparison.Ordinal) // the builtin hybrid BATCH_MATMUL
                           || ExactBitExactCases.Contains((string)c[0]));

    /// <summary>
    /// Other goldens whose builtin kernels exact mode reproduces bit for bit: dynamic-range (hybrid) ops, whose inputs
    /// are quantized like upstream's x86 tensor_utils (NeonSymmetricQuantizeFloats / NeonAsymmetricQuantizeFloats; the
    /// <c>exact_f32_hybrid_*</c> goldens target its differences from the portable functions), SVDF, and the float /
    /// hybrid RNN and LSTM families, float FULLY_CONNECTED, TANH and LOGISTIC (Eigen's tanh / logistic, the
    /// NEON_2_SSE dot products of RnnBatchStep, Eigen's GEMV / GEMM order for lstm_eval and FULLY_CONNECTED), HARD_SWISH,
    /// GELU and the elementwise / reduction ops of a layer norm.
    /// </summary>
    private static readonly HashSet<string> ExactBitExactCases =
    [
        "hybrid_fc", "hybrid_fc_zero_row", "hybrid_conv", "sparse_fc_hybrid", "fc_int4_hybrid", "fc_int4_blockwise",
        "fc_blockwise_v2_drq", "q_batch_matmul_mixed", "embedding_lookup_quant", "hybrid_svdf", "svdf",
        "rnn", "sequence_rnn", "bidirectional_rnn", "hybrid_rnn", "hybrid_bidirectional_rnn",
        "lstm_batch1", "lstm_last", "lstm_seq", "lstm_variants", "lstm_basic", "bidirectional_lstm", "e2e_lstm",
        "lstm_hybrid_batch1", "hybrid_lstm_last", "hybrid_lstm_seq", "hybrid_bidirectional_lstm", "hybrid_e2e_lstm",
        "hybrid_quant_lstm", "while_keras_lstm_last", "while_keras_lstm_relu", "while_keras_lstm_seq", "tanh", "logistic", "gelu_approx",
        // HARD_SWISH (the NEON loop's rounding), exact GELU (Eigen's erfc) and the layer-norm ops.
        "gelu", "hard_swish", "mean", "mean_keepdims", "squared_difference", "rsqrt", "sqrt", "square", "add",
        "sub_broadcast", "mul", "div", "softmax", "softmax_3d",
    ];

    /// <summary>
    /// Exact mode reproduces the builtin float kernels bit for bit where their arithmetic is known: Eigen's packet
    /// math as upstream's x86-64 builds compile it (SSE, no FMA: pexp, the logistic packetOp, the aligned / scalar
    /// split of an assignment), Eigen's reduction order (MEAN, softmax sums), libm (EXP / LOG / SIN / COS) and the
    /// non-FMA GEMM of BATCH_MATMUL, the NEON_2_SSE dot products of SVDF. Found on a real LLM, where the dynamic-range
    /// FULLY_CONNECTED layers amplify last-bit differences into different tokens.
    /// </summary>
    [Theory]
    [MemberData(nameof(ExactF32Cases))]
    public void ExactModeFloatKernelsAreBitExact(string name)
    {
        RunCase(name, numThreads: 1, exact: true, bitExact: true);
        RunCase(name, numThreads: 4, exact: true, bitExact: true);
    }

    /// <summary>xnn_f32_ goldens whose XNNPACK kernel on AVX-512 differs from its FMA3 / AVX2 kernel.</summary>
    private static readonly string[] Avx512OnlyXnnCases =
    [
        "xnn_f32_logistic_", "xnn_f32_elu_", "xnn_f32_rsqrt_", "xnn_f32_sqrt_", "xnn_f32_softmax_", "xnn_f32_log_",
        "xnn_f32_leaky_relu_", // negative subnormals: compare (avx512f, passed through) vs sign blend (avx: -0)
        // f32 rsum / rsum2: avx512f and avx kernels add in different orders.
        "xnn_f32_mean_", "xnn_f32_sum_squared_", "xnn_f32_rms_norm_", "xnn_f32_layer_norm_", "xnn_f32_variance_",
        // XNNPACK's odml.rms_norm lowering (rsum2, rsqrt) and odml.swiglu with silu (sigmoid).
        "xnn_f32_odml_rms_norm_", "xnn_f32_odml_swiglu_silu_",
        // XNNPACK's odml.scaled_dot_product_attention lowering (softmax).
        "xnn_f32_odml_sdpa_",
    ];

    /// <summary>xnn_f32_ goldens whose kernel is the same SIMD template on NEON (with FMA) as on x86. (LEAKY_RELU is
    /// not: XNNPACK's neon kernel blends on the sign bit like its avx / sse ones, so negative subnormals give -0 there
    /// and pass through on AVX-512; <see cref="XnnpackArm64OutputsAreBitExact"/> checks it on Arm64.)</summary>
    private static readonly string[] NeonSameAsX86XnnCases =
    [
        "xnn_f32_tanh_", "xnn_f32_gelu_", "xnn_f32_exp_", "xnn_f32_sin_", "xnn_f32_cos_", "xnn_f32_hard_swish_",
    ];

    /// <summary>Golden families with upstream's aarch64 outputs (<c>output_xnnpack_arm64_*</c>,
    /// tools/golden/add_arm64_xnnpack_outputs.py: the ai-edge-litert aarch64 wheel's XNNPACK under qemu, Neoverse-N1
    /// features).</summary>
    private static readonly string[] Arm64XnnPrefixes = ["xnn_f32_", "xnn_q8_", "xnn_qd8_", "xnn_qb4w_", "avg_pool_xnn_"];

    /// <summary>Other cases with <c>output_xnnpack_arm64_*</c> (the quantized ones of <see cref="XnnQuantizedCases"/>).</summary>
    private static readonly string[] Arm64XnnNames = ["q_mean_spatial", "q_add_mul_mean", "q_leaky_relu", "q_transpose_conv", "q_uint8_ops",
        "exact_f32_hybrid_batch_matmul", "q_batch_matmul_mixed", .. FloatBatchMatMulCases];

    private static bool HasArm64Recording(string name) =>
        Arm64XnnPrefixes.Any(p => name.StartsWith(p, StringComparison.Ordinal)) || Arm64XnnNames.Contains(name);

    /// <summary>Cases whose aarch64 micro-kernels the port does not reproduce; Arm64 runs the x86 arithmetic there (see
    /// to-do.md, "ARM64 under emulation").</summary>
    private static readonly HashSet<string> Arm64Gaps = [];

    public static IEnumerable<object[]> XnnArm64Cases() =>
        Cases().Where(c => HasArm64Recording((string)c[0]) && !Arm64Gaps.Contains((string)c[0]));

    /// <summary>
    /// On Arm64 the default mode matches upstream's aarch64 XNNPACK path bit for bit (its neon / neonfma unary kernels,
    /// the FMA chains of the float GEMMs and depthwise convolutions, the int8 kernels and LUTs), except for
    /// <see cref="Arm64Gaps"/>.
    /// </summary>
    [Arm64OnlyTheory("the expected values are upstream's aarch64 outputs")]
    [MemberData(nameof(XnnArm64Cases))]
    public void XnnpackArm64OutputsAreBitExact(string name)
    {
        RunCase(name, numThreads: 1, exact: false, againstXnnpack: true, bitExact: true, xnnKey: "output_xnnpack_arm64_");
        RunCase(name, numThreads: 4, exact: false, againstXnnpack: true, bitExact: true, xnnKey: "output_xnnpack_arm64_");
    }

    private unsafe void RunCase(string name, int numThreads, bool exact = true, bool againstXnnpack = false,
        bool bitExact = false, bool xnnSlack = false, string xnnKey = "output_xnnpack_")
    {
        var io = Npz.Load(CasePath(name, ".npz"));
        using var model = FlatBufferModel.BuildFromFile(CasePath(name, ".tflite"));
        var reporter = new DefaultErrorReporter();
        using var interpreter = new InterpreterBuilder(model, new BuiltinOpResolver(), reporter).SetNumThreads(numThreads).Build();
        interpreter.ApplyOptions(new InterpreterOptions { ExactRequantization = exact });

        int numInputs = interpreter.Inputs.Count;
        for (int i = 0; i < numInputs; i++)
        {
            var arr = io[$"input_{i}"];
            if (!interpreter.InputTensor(i).Dims.SequenceEqual(arr.Shape))
                Assert.Equal(TfLiteStatus.Ok, interpreter.ResizeInputTensor(interpreter.Inputs[i], arr.Shape));
        }
        var st = interpreter.AllocateTensors();
        Assert.True(st == TfLiteStatus.Ok, $"AllocateTensors failed: {string.Join("\n", reporter.Messages)}");
        for (int i = 0; i < numInputs; i++)
        {
            var t = interpreter.InputTensor(i);
            var arr = io[$"input_{i}"];
            if (t.Type == TfLiteType.String)
            {
                StringUtil.WriteStrings(t, arr.Strings(), arr.Shape);
                continue;
            }
            Assert.Equal(t.Bytes, arr.Data.LongLength);
            arr.Data.CopyTo(t.AsBytes());
        }
        // Stateful cases (resource variables) record the outputs after `invokes` invocations.
        int invokes = io.TryGetValue("invokes", out var inv) ? BitConverter.ToInt32(inv.Data, 0) : 1;
        for (int k = 0; k < invokes; k++)
        {
            st = interpreter.Invoke();
            Assert.True(st == TfLiteStatus.Ok, $"Invoke failed: {string.Join("\n", reporter.Messages)}");
        }

        for (int o = 0; o < interpreter.Outputs.Count; o++)
        {
            var expected = io[$"output_{o}"];
            var actual = interpreter.OutputTensor(o);
            Assert.Equal(expected.Shape, actual.Dims);
            if (againstXnnpack)
            {
                var want = io[$"{xnnKey}{o}"];
                if (bitExact)
                {
                    var got = actual.AsBytes().ToArray();
                    Assert.Equal(want.Data.Length, got.Length);
                    int es = want.Count > 0 ? (int)(got.Length / want.Count) : 1;
                    long bad = 0;
                    for (int i = 0; i < got.Length; i += es)
                        if (!got.AsSpan(i, es).SequenceEqual(want.Data.AsSpan(i, es))) bad++;
                    Assert.True(bad == 0, $"{name} output {o}: {bad} of {got.Length / es} values differ from XNNPACK");
                    continue;
                }
                double slackTol = 0;
                if (xnnSlack)
                    for (long i = 0; i < want.Count; i++)
                    {
                        double d = Math.Abs(expected.Get(i) - want.Get(i));
                        if (double.IsFinite(d)) slackTol = Math.Max(slackTol, 2 * d);
                    }
                Compare(name, o, want, actual, slackTol);
                continue;
            }
            if (bitExact)
            {
                var got = actual.AsBytes().ToArray();
                Assert.Equal(expected.Data.Length, got.Length);
                long bad = 0;
                for (int i = 0; i < got.Length; i++) if (got[i] != expected.Data[i]) bad++;
                Assert.True(bad == 0, $"{name} output {o} ({numThreads} threads): {bad} of {got.Length} bytes differ from the builtin kernels");
                continue;
            }
            if (!exact && expected.Kind is 'i' or 'u' && actual.Type is TfLiteType.Int8 or TfLiteType.UInt8 or TfLiteType.Int16)
            {
                // Default mode follows XNNPACK where the delegate takes an op, so it may be as far from the builtin kernels as
                // upstream's XNNPACK path is (deep int8 models compound one-step differences per op).
                long builtinTol = BuiltinTolerance.GetValueOrDefault(name, 1);
                // On Arm64 against upstream's aarch64 XNNPACK recording where there is one.
                string xk = System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture == System.Runtime.InteropServices.Architecture.Arm64
                            && io.ContainsKey($"output_xnnpack_arm64_{o}") && !Arm64Gaps.Contains(name) ? "output_xnnpack_arm64_" : "output_xnnpack_";
                if (io.TryGetValue($"{xk}{o}", out var xnnRef)) builtinTol = Math.Max(builtinTol, MaxLsbDiff(expected, xnnRef));
                CompareWithinLsb(name, o, expected, actual, "builtin kernels", builtinTol);
                if (io.TryGetValue($"{xk}{o}", out var xnn))
                    CompareWithinLsb(name, o, xnn, actual, "XNNPACK", XnnpackTolerance.GetValueOrDefault(name, 1));
                continue;
            }
            double minTol = 0;
            if (!exact && io.TryGetValue($"output_xnnpack_{o}", out var xnnF) && expected.Kind == 'f')
            {
                // Float outputs of quantized models: quantized ops that keep the builtin kernels' arithmetic
                // round differently from XNNPACK, so allow twice XNNPACK's own deviation from the builtin kernels.
                for (long i = 0; i < expected.Count; i++) minTol = Math.Max(minTol, 2 * Math.Abs(expected.Get(i) - xnnF.Get(i)));
            }
            Compare(name, o, expected, actual, minTol);
            if (exact && io.TryGetValue($"output_opt_{o}", out var optimized))
                CompareWithinOneLsb(name, o, optimized, actual, Math.Max(1, MaxLsbDiff(expected, optimized)));
        }
    }

    /// <summary>Quantized outputs vs. upstream's optimized kernels: allow +-1 LSB (rounding differences
    /// between SIMD requantization paths), or as much as upstream's optimized kernels differ from its reference kernels
    /// (which exact mode reproduces; ruy's requantization rounds ties differently, which compounds through deep int8
    /// models); float outputs use the normal tolerance.</summary>
    private void CompareWithinOneLsb(string name, int index, NpyArray optimized, TfLiteTensor actual, long tol = 1)
    {
        var act = new NpyArray(optimized.Dtype, optimized.Shape, actual.AsBytes().ToArray());
        if (optimized.Kind == 'f') return;
        long maxDiff = 0, mismatches = 0;
        for (long i = 0; i < optimized.Count; i++)
        {
            long d = (long)Math.Abs(optimized.Get(i) - act.Get(i));
            maxDiff = Math.Max(maxDiff, d);
            if (d != 0) mismatches++;
        }
        output.WriteLine($"{name}[{index}] vs optimized kernels: {mismatches} elements differ, max diff {maxDiff}");
        Assert.True(maxDiff <= tol, $"{name} output {index}: differs from upstream optimized kernels by {maxDiff} > {tol} LSB");
    }

    /// <summary>The largest difference between two recorded integer outputs (0 for other outputs).</summary>
    private static long MaxLsbDiff(NpyArray a, NpyArray b)
    {
        if (a.Kind is not ('i' or 'u') || b.Kind is not ('i' or 'u') || a.Count != b.Count) return 0;
        long m = 0;
        for (long i = 0; i < a.Count; i++) m = Math.Max(m, (long)Math.Abs(a.Get(i) - b.Get(i)));
        return m;
    }

    /// <summary>
    /// Allowed difference (quantization steps) of fp32-requantized outputs from the builtin reference kernels:
    /// one per op, more where differences compound through a network (upstream's XNNPACK path differs from the
    /// reference by the same amounts on these cases).
    /// </summary>
    private static readonly Dictionary<string, long> BuiltinTolerance = new()
    {
        ["q_depthwise_odd_channels"] = 2, ["q_e2e_mobilenet_v2"] = 8,
        // Its uint8 -> int16 FULLY_CONNECTED (builtin in both runtimes) amplifies the XNNPACK depthwise's 3-step differences.
        ["q_uint8_ops"] = 255,
    };

    /// <summary>
    /// Allowed difference from upstream's XNNPACK outputs. CONV_2D / DEPTHWISE_CONV_2D / FULLY_CONNECTED (int8 and
    /// uint8) use XNNPACK's requantization and match it exactly; quantized kernels that keep the builtin kernels'
    /// arithmetic differ from XNNPACK by one step.
    /// </summary>
    private static readonly Dictionary<string, long> XnnpackTolerance = new();

    private void CompareWithinLsb(string name, int index, NpyArray reference, TfLiteTensor actual, string what, long tol)
    {
        var act = new NpyArray(reference.Dtype, reference.Shape, actual.AsBytes().ToArray());
        long maxDiff = 0, mismatches = 0;
        for (long i = 0; i < reference.Count; i++)
        {
            long d = (long)Math.Abs(reference.Get(i) - act.Get(i));
            maxDiff = Math.Max(maxDiff, d);
            if (d != 0) mismatches++;
        }
        output.WriteLine($"{name}[{index}] vs {what}: {mismatches}/{reference.Count} elements differ, max diff {maxDiff}");
        Assert.True(maxDiff <= tol, $"{name} output {index}: differs from upstream {what} by {maxDiff} > {tol} LSB");
    }

    private static readonly Dictionary<string, double> HalfCaseUlp = new() { ["half_ops"] = 1.0 / 1024, ["bf16_ops"] = 1.0 / 128 };

    private void Compare(string name, int index, NpyArray expected, TfLiteTensor actual, double minTol = 0)
    {
        if (expected.Kind == 'S')
        {
            Assert.Equal(TfLiteType.String, actual.Type);
            var want = expected.Strings();
            var got = StringUtil.ReadStrings(actual);
            Assert.Equal(want.Length, got.Length);
            for (int i = 0; i < want.Length; i++)
                Assert.True(want[i].AsSpan().SequenceEqual(got[i]), $"{name} output {index}[{i}]: string mismatch");
            return;
        }
        Assert.Equal(expected.Data.LongLength, actual.Bytes);
        var act = new NpyArray(expected.Dtype, expected.Shape, actual.AsBytes().ToArray());
        if (expected.Kind != 'f')
        {
            // Integer / bool outputs must be bit-exact.
            if (!expected.Data.AsSpan().SequenceEqual(act.Data))
            {
                long first = -1, count = 0;
                for (long i = 0; i < expected.Count; i++)
                    if (expected.Get(i) != act.Get(i)) { count++; if (first < 0) first = i; }
                Assert.Fail($"{name} output {index}: integer output mismatch ({count} elements; first at {first}: " +
                            $"expected {expected.Get(first)}, got {act.Get(first)})");
            }
            return;
        }
        // 16-bit float cases (computed through half / bfloat16 and cast back to float): upstream's Eigen packet
        // functions (exp, tanh, ...) may differ from libm by an ulp of float, which can flip the 16-bit rounding.
        if (HalfCaseUlp.TryGetValue(name, out double ulp))
        {
            for (long i = 0; i < expected.Count; i++)
            {
                double e = expected.Get(i), a = act.Get(i);
                if (double.IsNaN(e) && double.IsNaN(a)) continue;
                double allowed = ulp * Math.Max(Math.Abs(e), 1e-3);
                Assert.True(Math.Abs(e - a) <= allowed, $"{name} output {index}[{i}]: expected {e}, got {a} (more than one 16-bit ulp)");
            }
            return;
        }
        double maxAbs = 0, maxRel = 0;
        long worst = -1;
        double scale = 0;
        for (long i = 0; i < expected.Count; i++) scale = Math.Max(scale, Math.Abs(expected.Get(i)));
        for (long i = 0; i < expected.Count; i++)
        {
            double e = expected.Get(i), a = act.Get(i);
            if (double.IsNaN(e) && double.IsNaN(a)) continue;
            double d = Math.Abs(e - a);
            if (d > maxAbs) { maxAbs = d; worst = i; }
            maxRel = Math.Max(maxRel, d / Math.Max(Math.Abs(e), 1e-6));
        }
        // Float tolerance: relative to the output's magnitude (accumulation order differs).
        double tol = Math.Max(1e-5 * Math.Max(1.0, scale) + 1e-6, minTol);
        output.WriteLine($"{name}[{index}]: max abs err {maxAbs:g3} (tol {tol:g3}), max rel err {maxRel:g3}");
        if (maxAbs > tol)
            Assert.Fail($"{name} output {index}: max abs error {maxAbs} at {worst} exceeds {tol} (expected {expected.Get(worst)}, got {act.Get(worst)})");
    }
}
