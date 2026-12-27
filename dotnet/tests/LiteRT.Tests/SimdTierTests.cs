// Every int8 GEMM micro-tile the CPU supports must produce exactly the integers of the scalar tile.
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using Xunit;

namespace LiteRT.Tests;

public class SimdTierTests
{
    public static TheoryData<string, string> Cases()
    {
        var d = new TheoryData<string, string>();
        string[] models = ["q_conv2d", "q_conv2d_1x1", "q_conv2d_stride2_valid", "q_conv_groups_dw", "q_e2e_cnn", "q_e2e_attention",
            "q_fc_per_channel_bias", "q_fc_nonconst_weights", "hybrid_fc", "hybrid_conv", "hybrid_lstm_seq", "q_conv_int4", "q_batch_matmul_int8", "q_batch_matmul_mixed",
            // Dynamically quantized BATCH_MATMUL (qd8 rows x one packed rhs per rhs batch).
            "xnn_qd8_bmm_pc_m128_k256_n96", "xnn_qd8_bmm_pt_adjx_adjy_b2_k36_m6_n10", "xnn_qd8_bmm_ties_pc_rhsbatch_m1_b4_k64_n16"];
        foreach (var kind in Enum.GetNames<GemmInt8.TileKind>())
            if (kind != nameof(GemmInt8.TileKind.Auto))
                foreach (var m in models)
                    if (File.Exists(Path.Combine(GoldenTests.GoldenDir, m + ".tflite"))) d.Add(kind, m);
        return d;
    }

    private static byte[][] Run(string name, int threads = 1, int seed = -1)
    {
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, name + ".tflite"));
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).SetNumThreads(threads).Build();
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        var io = Npz.Load(Path.Combine(GoldenTests.GoldenDir, name + ".npz"));
        var rng = new Random(seed);
        for (int i = 0; i < it.Inputs.Count; i++)
            if (seed >= 0) rng.NextBytes(it.InputTensor(i).AsBytes());
            else if (io.TryGetValue($"input_{i}", out var arr) && it.InputTensor(i).Bytes == arr.Data.LongLength)
                arr.Data.CopyTo(it.InputTensor(i).AsBytes());
        Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        var outs = new byte[it.Outputs.Count][];
        for (int o = 0; o < outs.Length; o++) outs[o] = it.OutputTensor(o).AsBytes().ToArray();
        return outs;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Int8GemmTilesAgree(string tile, string model)
    {
        var kind = Enum.Parse<GemmInt8.TileKind>(tile);
        if (!GemmInt8.IsTileSupported(kind)) return; // not on this CPU
        byte[][] expected, got;
        try
        {
            GemmInt8.ForcedTile = GemmInt8.TileKind.Scalar;
            expected = Run(model);
            GemmInt8.ForcedTile = kind;
            got = Run(model);
        }
        finally { GemmInt8.ForcedTile = GemmInt8.TileKind.Auto; }
        for (int o = 0; o < expected.Length; o++) Assert.Equal(expected[o], got[o]);
    }

    /// <summary>int8 BATCH_MATMUL on the GEMM path must equal the reference loop bit for bit (random int8 inputs), with
    /// the builtin requantization and with XNNPACK's fp32 one (the xnn_q8_ cases, delegated upstream).</summary>
    [Theory]
    [InlineData("q_batch_matmul_int8", 1, 1)]
    [InlineData("q_batch_matmul_int8", 4, 2)]
    [InlineData("q_batch_matmul_int8", 2, 3)]
    [InlineData("xnn_q8_i8_bmm_pow2_ties", 1, 4)]
    [InlineData("xnn_q8_i8_bmm_adj_x", 4, 5)]
    [InlineData("xnn_q8_i8_bmm_const_rhs", 2, 6)]
    public void Int8BatchMatMulGemmMatchesReference(string model, int threads, int seed)
    {
        byte[][] expected, got;
        try
        {
            Runtime.Kernels.Ops.BatchMatMulKernel.ForceReference = true;
            expected = Run(model, threads, seed);
        }
        finally { Runtime.Kernels.Ops.BatchMatMulKernel.ForceReference = false; }
        got = Run(model, threads, seed);
        for (int o = 0; o < expected.Length; o++) Assert.Equal(expected[o], got[o]);
    }

    /// <summary>Exact mode's hybrid (float x int8) BATCH_MATMUL on the int8 GEMM equals the reference loop bit for bit
    /// (random finite inputs; per-tensor / per-channel, adj_x / adj_y, broadcast and rhs batches, asymmetric inputs).</summary>
    [Theory]
    [InlineData("exact_f32_hybrid_batch_matmul", 1, 1)]
    [InlineData("exact_f32_hybrid_batch_matmul", 4, 2)]
    [InlineData("q_batch_matmul_mixed", 2, 3)]
    [InlineData("xnn_qd8_bmm_pc_adjx_b2_k43_m3_n9", 1, 4)]
    [InlineData("xnn_qd8_bmm_pc_adjy_b3_m4_k48_n20", 4, 5)]
    [InlineData("xnn_qd8_bmm_pc_b2_m3_k40_n17_rhsbatch", 2, 6)]
    [InlineData("xnn_qd8_bmm_pc_lhs_bcast_m4_k32_n12", 1, 7)]
    [InlineData("xnn_qd8_bmm_pc_m128_k256_n96", 4, 8)]
    [InlineData("xnn_qd8_bmm_pt_4d_bcast_m3_k32_n8", 2, 9)]
    [InlineData("xnn_qd8_bmm_pt_adjx_adjy_b2_k36_m6_n10", 1, 10)]
    public void HybridBatchMatMulGemmMatchesReference(string model, int threads, int seed)
    {
        float[] expected, got;
        try
        {
            Runtime.Kernels.Ops.BatchMatMulKernel.ForceReference = true;
            expected = RunExactFloatOutputs(model, threads, seed);
        }
        finally { Runtime.Kernels.Ops.BatchMatMulKernel.ForceReference = false; }
        got = RunExactFloatOutputs(model, threads, seed);
        Assert.Equal(expected.Length, got.Length);
        for (int i = 0; i < got.Length; i++) Assert.Equal(BitConverter.SingleToInt32Bits(expected[i]), BitConverter.SingleToInt32Bits(got[i]));
    }

    /// <summary>Exact mode with random inputs (finite floats of mixed magnitudes, random bytes otherwise); the float
    /// outputs concatenated.</summary>
    private static float[] RunExactFloatOutputs(string name, int threads, int seed)
    {
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, name + ".tflite"));
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).SetNumThreads(threads).Build();
        it.ApplyOptions(new InterpreterOptions { ExactRequantization = true });
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        var rng = new Random(seed);
        for (int i = 0; i < it.Inputs.Count; i++)
        {
            var t = it.InputTensor(i);
            if (t.Type != TfLiteType.Float32)
            {
                rng.NextBytes(t.AsBytes());
                continue;
            }
            var x = t.AsSpan<float>();
            for (int j = 0; j < x.Length; j++) x[j] = (float)((rng.NextDouble() * 2 - (j % 3 == 0 ? 0.5 : 1)) * Math.Pow(2, rng.Next(-4, 4)));
        }
        Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        var all = new List<float>();
        for (int o = 0; o < it.Outputs.Count; o++)
            if (it.OutputTensor(o).Type == TfLiteType.Float32) all.AddRange(it.OutputTensor(o).AsSpan<float>().ToArray());
        return all.ToArray();
    }

    /// <summary>Float BATCH_MATMUL with few LHS rows and adj_y (the unpacked small-M path) equals the packed GEMM bit for
    /// bit (same multiply-add chains), with and without broadcast batches.</summary>
    [Theory]
    [InlineData("batch_matmul_adj_y_small_m", 1, 1)]
    [InlineData("batch_matmul_adj_y_small_m", 4, 2)]
    [InlineData("batch_matmul_adj_y_small_m_bcast", 4, 3)]
    public void FloatSmallMBatchMatMulMatchesPackedGemm(string model, int threads, int seed)
    {
        float[] expected, got;
        try
        {
            Runtime.Kernels.Ops.BatchMatMulKernel.ForceReference = true;
            expected = RunFinite(model, threads, seed);
        }
        finally { Runtime.Kernels.Ops.BatchMatMulKernel.ForceReference = false; }
        got = RunFinite(model, threads, seed);
        Assert.Equal(expected.Length, got.Length);
        for (int i = 0; i < got.Length; i++) Assert.Equal(BitConverter.SingleToInt32Bits(expected[i]), BitConverter.SingleToInt32Bits(got[i]));
    }

    /// <summary>Random finite float inputs over many magnitudes (raw random bytes would make NaN payloads, whose
    /// propagation depends on operand order, not on the arithmetic being compared).</summary>
    private static float[] RunFinite(string name, int threads, int seed)
    {
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, name + ".tflite"));
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).SetNumThreads(threads).Build();
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        var rng = new Random(seed);
        for (int i = 0; i < it.Inputs.Count; i++)
        {
            var x = it.InputTensor(i).AsSpan<float>();
            for (int j = 0; j < x.Length; j++) x[j] = (float)((rng.NextDouble() * 2 - 1) * Math.Pow(2, rng.Next(-30, 30)));
        }
        Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        return it.OutputTensor(0).AsSpan<float>().ToArray();
    }

    /// <summary>int16 x int8 CONV_2D / DEPTHWISE / FULLY_CONNECTED: SIMD dot products equal the reference loops
    /// bit for bit on full-range random int16 inputs (int32 and int64 accumulator variants).</summary>
    [Theory]
    [InlineData("q_i16_conv")]
    [InlineData("q_i16_fc")]
    [InlineData("q_i16_depthwise")]
    [InlineData("q_i16_arith")]
    [InlineData("q_i16_sum_prod")]
    public void Int16x8KernelsMatchReference(string model)
    {
        if (!File.Exists(Path.Combine(GoldenTests.GoldenDir, model + ".tflite"))) return;
        for (int seed = 1; seed <= 3; seed++)
        {
            byte[][] expected;
            try
            {
                Runtime.Kernels.Ops.Int16Kernels.ForceReference = true;
                Runtime.Kernels.Ops.QuantArith.ForceGeneric16 = true;
                expected = Run(model, 1, seed);
            }
            finally
            {
                Runtime.Kernels.Ops.Int16Kernels.ForceReference = false;
                Runtime.Kernels.Ops.QuantArith.ForceGeneric16 = false;
            }
            var got = Run(model, 1, seed);
            for (int o = 0; o < expected.Length; o++) Assert.Equal(expected[o], got[o]);
        }
    }

    /// <summary>int8 TRANSPOSE_CONV on the GEMM + col2im path equals the reference scatter bit for bit.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void Int8TransposeConvGemmMatchesReference(int seed)
    {
        if (!File.Exists(Path.Combine(GoldenTests.GoldenDir, "q_transpose_conv.tflite"))) return;
        byte[][] expected;
        try
        {
            Runtime.Kernels.Ops.TransposeConvKernel.ForceReference = true;
            expected = Run("q_transpose_conv", 1, seed);
        }
        finally { Runtime.Kernels.Ops.TransposeConvKernel.ForceReference = false; }
        var got = Run("q_transpose_conv", 4, seed);
        for (int o = 0; o < expected.Length; o++) Assert.Equal(expected[o], got[o]);
    }

    /// <summary>
    /// TRANSPOSE_CONV (float, int8, hybrid) with its col2im scatter and epilogue threaded over output rows equals the
    /// single-threaded reference scatter in upstream's input order with the scalar epilogue, bit for bit (float sums
    /// included: each output element receives its taps in the same order).
    /// </summary>
    [Theory]
    [InlineData("transpose_conv")]
    [InlineData("transpose_conv_valid")]
    [InlineData("q_transpose_conv")]
    [InlineData("xnn_q8_tconv_same_s2_i8")]
    [InlineData("xnn_q8_tconv_same_s2_nobias_i8")]
    [InlineData("xnn_q8_tconv_valid_s1_b2_i8")]
    [InlineData("xnn_qd8_tconv_s1_valid_b2_c6_oc5_relu")]
    [InlineData("xnn_qd8_tconv_s2_same_c8_oc12")]
    [InlineData("xnn_qd8_tconv_s2_same_k4_c16_oc6_nobias")]
    [InlineData("xnn_qd8_tconv_s2_valid_pertensor_c4_oc8_relu6")]
    [InlineData("xnn_qd8_tconv_s3_same_k3_c20_oc16")]
    public void TransposeConvThreadedScatterMatchesReference(string model)
    {
        if (!File.Exists(Path.Combine(GoldenTests.GoldenDir, model + ".tflite"))) return;
        byte[][] RunFloat(int threads, int seed)
        {
            using var m = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, model + ".tflite"));
            using var it = new InterpreterBuilder(m, new BuiltinOpResolver()).SetNumThreads(threads).Build();
            Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
            var rng = new Random(seed);
            for (int i = 0; i < it.Inputs.Count; i++)
            {
                var t = it.InputTensor(i);
                if (t.Type == TfLiteType.Float32)
                    foreach (ref float v in t.AsSpan<float>()) v = (float)(rng.NextDouble() * 4 - 2);
                else rng.NextBytes(t.AsBytes());
            }
            Assert.Equal(TfLiteStatus.Ok, it.Invoke());
            var outs = new byte[it.Outputs.Count][];
            for (int o = 0; o < outs.Length; o++) outs[o] = it.OutputTensor(o).AsBytes().ToArray();
            return outs;
        }
        for (int seed = 1; seed <= 3; seed++)
        {
            byte[][] expected;
            try
            {
                Runtime.Kernels.Ops.TransposeConvKernel.ForceReference = true;
                expected = RunFloat(1, seed);
            }
            finally { Runtime.Kernels.Ops.TransposeConvKernel.ForceReference = false; }
            byte[][] got;
            try
            {
                Runtime.Kernels.Ops.TransposeConvKernel.ScatterMinWorkOverride = 1;
                got = RunFloat(4, seed);
            }
            finally { Runtime.Kernels.Ops.TransposeConvKernel.ScatterMinWorkOverride = 0; }
            for (int o = 0; o < expected.Length; o++) Assert.Equal(expected[o], got[o]);
        }
    }

    /// <summary>uint8 DEPTHWISE_CONV_2D (depth multiplier 2) equals the reference loop bit for bit.</summary>
    [Fact]
    public void UInt8DepthwiseMatchesReference()
    {
        if (!File.Exists(Path.Combine(GoldenTests.GoldenDir, "q_uint8_ops.tflite"))) return;
        for (int seed = 1; seed <= 3; seed++)
        {
            byte[][] expected;
            try
            {
                Runtime.Kernels.Ops.QuantDepthwise.ForceReference = true;
                expected = Run("q_uint8_ops", 1, seed);
            }
            finally { Runtime.Kernels.Ops.QuantDepthwise.ForceReference = false; }
            var got = Run("q_uint8_ops", 1, seed);
            for (int o = 0; o < expected.Length; o++) Assert.Equal(expected[o], got[o]);
        }
    }
}

public class AmxTests
{
    /// <summary>On Linux x64 CPUs with AMX-INT8, the AMX GEMM kernel must be active (else XNNPACK parity is lost).</summary>
    [Fact]
    public void AmxIsUsedWhereAvailable()
    {
        bool cpuHasAmx = OperatingSystem.IsLinux() && File.Exists("/proc/cpuinfo") &&
                         File.ReadAllText("/proc/cpuinfo").Contains(" amx_int8") &&
                         System.Environment.GetEnvironmentVariable("LITERT_DISABLE_AMX") != "1";
        Assert.Equal(cpuHasAmx, GemmInt8.IsTileSupported(GemmInt8.TileKind.Amx));
    }

    /// <summary>On Linux x64 CPUs with AVX512-VNNI (and the OS saving zmm state), the native vpdpbusd kernel is
    /// available.</summary>
    [Fact]
    public void Avx512VnniIsUsedWhereAvailable()
    {
        bool cpuHasVnni = OperatingSystem.IsLinux() && System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture ==
                          System.Runtime.InteropServices.Architecture.X64 && File.Exists("/proc/cpuinfo") &&
                          File.ReadAllText("/proc/cpuinfo").Contains(" avx512_vnni") &&
                          System.Runtime.Intrinsics.X86.Avx512BW.IsSupported &&
                          System.Environment.GetEnvironmentVariable("LITERT_DISABLE_AVX512VNNI") != "1";
        Assert.Equal(cpuHasVnni, GemmInt8.IsTileSupported(GemmInt8.TileKind.Avx512Vnni));
    }

    public static TheoryData<string, int, int, int, bool> TileShapes()
    {
        var d = new TheoryData<string, int, int, int, bool>();
        (int M, int N, int K, bool Extreme)[] shapes =
            [(1, 1, 1, false), (1, 40, 300, false), (2, 16, 64, false), (3, 33, 70, false), (4, 17, 5, false), (5, 31, 129, false),
             (8, 48, 1152, false), (9, 100, 300, false), (17, 16, 16, false), (8, 32, 2048, true), (13, 20, 999, true),
             // Native AVX512-VNNI kernel: every row-kernel (8 / 4 / 2 / 1) with its panel groups (8, 4, 2, 1) and tails,
             // more than one 8-panel chunk, K of one k-quad.
             (1, 200, 64, false), (1, 1000, 260, true), (2, 129, 7, false), (2, 248, 516, true), (3, 70, 33, false),
             (6, 300, 100, false), (7, 17, 4, true), (16, 513, 3, false), (24, 136, 777, true)];
        foreach (var kind in Enum.GetNames<GemmInt8.TileKind>())
            if (kind is not (nameof(GemmInt8.TileKind.Auto) or nameof(GemmInt8.TileKind.Scalar)))
                foreach (var s in shapes) d.Add(kind, s.M, s.N, s.K, s.Extreme);
        return d;
    }

    /// <summary>Every supported tile computes the exact int32 accumulators on random shapes (row-count, column and K
    /// tails); the extreme cases use only activations 255 / 0 and weights -128 / 127 (the int16 pair sums must not
    /// saturate).</summary>
    [Theory]
    [MemberData(nameof(TileShapes))]
    public unsafe void Int8GemmTileMatchesScalar(string tile, int m, int n, int k, bool extreme)
    {
        var kind = Enum.Parse<GemmInt8.TileKind>(tile);
        if (!GemmInt8.IsTileSupported(kind)) return;
        var rng = new Random(m * 1000 + n * 10 + k);
        var w = new sbyte[n * k];
        for (int i = 0; i < w.Length; i++) w[i] = extreme ? (rng.Next(4) == 0 ? (sbyte)127 : (sbyte)-128) : (sbyte)rng.Next(-128, 128);
        using var packed = new PackedInt8Matrix();
        fixed (sbyte* wp = w) packed.Pack(wp, n, k, k);
        var a = new byte[m * packed.Kp];
        for (int r = 0; r < m; r++)
            for (int c = 0; c < k; c++) a[r * packed.Kp + c] = extreme ? (rng.Next(8) == 0 ? (byte)0 : (byte)255) : (byte)rng.Next(0, 256);
        int[] Run(GemmInt8.TileKind kind)
        {
            var c = new int[m * n];
            GemmInt8.ForcedTile = kind;
            try
            {
                fixed (byte* ap = a) fixed (int* cp = c)
                    GemmInt8.Run(m, n, ap, packed.Kp, packed, new RawAccumulators { C = cp, Ldc = n }, null);
            }
            finally { GemmInt8.ForcedTile = GemmInt8.TileKind.Auto; }
            return c;
        }
        var want = new int[m * n];
        for (int r = 0; r < m; r++)
            for (int j = 0; j < n; j++)
            {
                int acc = 0;
                for (int c = 0; c < k; c++) acc += a[r * packed.Kp + c] * w[j * k + c];
                want[r * n + j] = acc;
            }
        Assert.Equal(want, Run(kind));
    }

    private unsafe struct RawAccumulators : IInt8Epilogue
    {
        public int* C;
        public int Ldc;
        public readonly bool NeedsRowSums => false;
        public readonly void Apply(int rows, int cols, int* acc, int m0, int n0, int* rowSums)
        {
            for (int r = 0; r < rows; r++)
                for (int j = 0; j < cols; j++) C[(long)(m0 + r) * Ldc + n0 + j] = acc[r * 16 + j];
        }
    }

    /// <summary>AMX accumulators equal the scalar tile's on random shapes (M, N, K tails; threads).</summary>
    [Theory]
    [InlineData(1, 1, 1, 1)]
    [InlineData(5, 17, 70, 1)]
    [InlineData(31, 33, 64, 1)]
    [InlineData(32, 32, 128, 1)]
    [InlineData(47, 100, 300, 1)]
    [InlineData(200, 96, 1152, 4)]
    [InlineData(40, 300, 40, 1)]
    [InlineData(70, 520, 200, 4)]
    [InlineData(17, 16, 16, 1)]
    public void AmxGemmMatchesScalar(int m, int n, int k, int threads) => NativeGemmMatchesScalar(GemmInt8.TileKind.Amx, m, n, k, threads);

    /// <summary>Native AVX512-VNNI accumulators equal the scalar tile's on random shapes (M, N, K tails; threads).</summary>
    [Theory]
    [InlineData(1, 1, 1, 1)]
    [InlineData(5, 17, 70, 1)]
    [InlineData(31, 33, 64, 1)]
    [InlineData(47, 100, 300, 1)]
    [InlineData(200, 96, 1152, 4)]
    [InlineData(1, 1000, 512, 4)]
    [InlineData(70, 520, 200, 4)]
    [InlineData(3, 700, 30, 4)]
    public void Avx512VnniGemmMatchesScalar(int m, int n, int k, int threads) => NativeGemmMatchesScalar(GemmInt8.TileKind.Avx512Vnni, m, n, k, threads);

    private static unsafe void NativeGemmMatchesScalar(GemmInt8.TileKind tile, int m, int n, int k, int threads)
    {
        if (!GemmInt8.IsTileSupported(tile)) return;
        var rng = new Random(m * 1000 + n * 10 + k);
        var w = new sbyte[n * k];
        for (int i = 0; i < w.Length; i++) w[i] = (sbyte)rng.Next(-128, 128);
        using var packed = new PackedInt8Matrix();
        fixed (sbyte* wp = w) packed.Pack(wp, n, k, k);
        var a = new byte[m * packed.Kp];
        for (int r = 0; r < m; r++) for (int c = 0; c < k; c++) a[r * packed.Kp + c] = (byte)rng.Next(0, 256);
        var bias = new int[n];
        var mult = new int[n];
        var shift = new int[n];
        for (int i = 0; i < n; i++) { bias[i] = rng.Next(-5000, 5000); mult[i] = 1 << 30; shift[i] = -10; }
        byte[] Run(GemmInt8.TileKind kind)
        {
            var c = new sbyte[m * n];
            using var ctx = new CpuBackendContext { MaxNumThreads = threads };
            GemmInt8.ForcedTile = kind;
            try
            {
                fixed (byte* ap = a) fixed (sbyte* cp = c) fixed (int* bp = bias) fixed (int* mp = mult) fixed (int* sp = shift)
                {
                    var stage = new Int8OutputStage { EffectiveBias = bp, Multiplier = mp, Shift = sp, OutputOffset = 3, ActMin = -128, ActMax = 127 };
                    GemmInt8.Run(m, n, ap, packed.Kp, packed, in stage, cp, n, ctx);
                }
            }
            finally { GemmInt8.ForcedTile = GemmInt8.TileKind.Auto; }
            return (byte[])(Array)c;
        }
        Assert.Equal(Run(GemmInt8.TileKind.Scalar), Run(tile));
    }
}

public class Fp32RequantizationTests
{
    /// <summary>
    /// GemmInt8's fp32 output stage (every tile and SIMD tier) equals XNNPACK's formula evaluated directly:
    /// clamp(round_half_even((float)(Σ + bias) · scale) + zp), including exact .5 ties and saturation.
    /// </summary>
    [Theory]
    [InlineData(1, 1, 1, 1)]
    [InlineData(7, 5, 3, 1)]
    [InlineData(33, 40, 70, 1)]
    [InlineData(64, 17, 300, 4)]
    [InlineData(100, 64, 16, 2)]
    public unsafe void GemmFp32StageMatchesFormula(int m, int n, int k, int threads)
    {
        var rng = new Random(m * 100 + n * 7 + k);
        var w = new sbyte[n * k];
        for (int i = 0; i < w.Length; i++) w[i] = (sbyte)rng.Next(-128, 128);
        using var packed = new PackedInt8Matrix();
        fixed (sbyte* wp = w) packed.Pack(wp, n, k, k);
        var x = new sbyte[m * k];
        for (int i = 0; i < x.Length; i++) x[i] = (sbyte)rng.Next(-128, 128);
        var a = new byte[m * packed.Kp];
        for (int r = 0; r < m; r++) for (int c = 0; c < k; c++) a[r * packed.Kp + c] = (byte)(x[r * k + c] ^ 0x80);
        var bias = new int[n];
        var effBias = new int[n];
        var scale = new float[n];
        for (int i = 0; i < n; i++)
        {
            bias[i] = rng.Next(-5000, 5000);
            effBias[i] = bias[i] - 128 * packed.RowSums[i];
            // Powers of two produce exact .5 ties; tiny and large scales exercise rounding and saturation.
            scale[i] = (i % 4) switch { 0 => 0.5f, 1 => 0.25f, 2 => (float)(rng.NextDouble() * 1e-3), _ => (float)(rng.NextDouble() * 0.05) };
        }
        const int zp = -7, actMin = -100, actMax = 120;
        var want = new sbyte[m * n];
        for (int r = 0; r < m; r++)
            for (int j = 0; j < n; j++)
            {
                int acc = bias[j];
                for (int c = 0; c < k; c++) acc += x[r * k + c] * w[j * k + c];
                float f = MathF.Round((float)acc * scale[j], MidpointRounding.ToEven);
                want[r * n + j] = (sbyte)Math.Clamp((long)f + zp, actMin, actMax);
            }
        foreach (var tile in new[] { GemmInt8.TileKind.Auto, GemmInt8.TileKind.Scalar })
        {
            var c = new sbyte[m * n];
            using var ctx = new CpuBackendContext { MaxNumThreads = threads };
            GemmInt8.ForcedTile = tile;
            try
            {
                fixed (byte* ap = a) fixed (sbyte* cp = c) fixed (int* bp = effBias) fixed (float* sp = scale)
                {
                    var stage = new Int8OutputStage { EffectiveBias = bp, Scale = sp, OutputOffset = zp, ActMin = actMin, ActMax = actMax };
                    GemmInt8.Run(m, n, ap, packed.Kp, packed, in stage, cp, n, ctx);
                }
            }
            finally { GemmInt8.ForcedTile = GemmInt8.TileKind.Auto; }
            Assert.Equal(want, c);
        }
    }

    /// <summary>
    /// The native AVX512-VNNI kernels with the fused fp32 epilogue (accumulators start at the bias, requantized in
    /// registers, int8 stores) give the bytes of the accumulator kernels + managed <c>OutputStageFp32</c> and of the
    /// formula: per-channel scales (exact .5 ties, tiny, saturating), ReLU6-style and full-range clamps, zero points
    /// -128 / 0 / 127, column tails (masked last panel), several 8-panel chunks, row tails (aliased rows), batches of
    /// row blocks, an output stride wider than N, int8 rows flipped by <see cref="FlipA"/> (K a multiple of 4 or not)
    /// and threads.
    /// </summary>
    [Theory]
    [InlineData(1, 1, 4, 1, 0, -128, 127, false)]
    [InlineData(5, 17, 32, 1, -128, -128, 127, false)]
    [InlineData(7, 3, 7, 1, 127, 0, 127, true)]
    [InlineData(64, 16, 16, 1, 5, 5, 45, true)]
    [InlineData(67, 40, 24, 1, -20, -20, 100, true)]
    [InlineData(129, 300, 64, 1, 0, -128, 127, false)]
    [InlineData(200, 97, 300, 4, -3, -3, 127, true)]
    [InlineData(1000, 24, 32, 4, 10, -100, 120, true)]
    [InlineData(13, 513, 1152, 4, -128, -128, -100, false)]
    [InlineData(3, 130, 8, 1, 127, 120, 127, true)]
    public unsafe void Avx512VnniFusedRequantMatchesManaged(int m, int n, int k, int threads, int zp, int actMin, int actMax, bool flip)
    {
        if (!GemmInt8.IsTileSupported(GemmInt8.TileKind.Avx512Vnni)) return;
        var rng = new Random(m * 131 + n * 17 + k + zp);
        var w = new sbyte[n * k];
        for (int i = 0; i < w.Length; i++) w[i] = (sbyte)rng.Next(-128, 128);
        using var packed = new PackedInt8Matrix();
        fixed (sbyte* wp = w) packed.Pack(wp, n, k, k);
        var x = new sbyte[m * k];
        for (int i = 0; i < x.Length; i++) x[i] = rng.Next(16) == 0 ? (sbyte)-128 : (sbyte)rng.Next(-128, 128);
        var a = new byte[m * packed.Kp];
        for (int r = 0; r < m; r++) for (int c = 0; c < k; c++) a[r * packed.Kp + c] = (byte)(x[r * k + c] ^ 0x80);
        var bias = new int[n];
        var effBias = new int[n];
        var scale = new float[n];
        for (int i = 0; i < n; i++)
        {
            bias[i] = rng.Next(-20000, 20000);
            effBias[i] = bias[i] - 128 * packed.RowSums[i];
            scale[i] = (i % 5) switch
            {
                0 => 0.5f, 1 => 0.25f, 2 => (float)(rng.NextDouble() * 1e-4), 3 => (float)(rng.NextDouble() * 0.02), _ => 3.0f,
            };
        }
        int ldc = n + 3;
        var want = new sbyte[m * ldc];
        for (int r = 0; r < m; r++)
            for (int j = 0; j < n; j++)
            {
                int acc = bias[j];
                for (int c = 0; c < k; c++) acc += x[r * k + c] * w[j * k + c];
                float f = MathF.Round((float)acc * scale[j], MidpointRounding.ToEven);
                want[r * ldc + j] = (sbyte)Math.Clamp((long)f + zp, actMin, actMax);
            }
        sbyte[] Run(bool unfused)
        {
            var c = new sbyte[m * ldc];
            using var ctx = new CpuBackendContext { MaxNumThreads = threads };
            GemmInt8.ForcedTile = GemmInt8.TileKind.Avx512Vnni;
            GemmInt8.UnfusedRequant = unfused;
            try
            {
                fixed (byte* ap = a) fixed (sbyte* xp = x) fixed (sbyte* cp = c) fixed (int* bp = effBias) fixed (float* sp = scale)
                {
                    var stage = new Int8OutputStage { EffectiveBias = bp, Scale = sp, OutputOffset = zp, ActMin = actMin, ActMax = actMax };
                    if (flip)
                    {
                        var src = new FlipA { Src = xp, LdSrc = k, K = k, Kp = packed.Kp, Xor = 0x80 };
                        GemmInt8.Run(m, n, in src, packed, in stage, cp, ldc, ctx);
                    }
                    else GemmInt8.Run(m, n, ap, packed.Kp, packed, in stage, cp, ldc, ctx);
                }
            }
            finally
            {
                GemmInt8.ForcedTile = GemmInt8.TileKind.Auto;
                GemmInt8.UnfusedRequant = false;
            }
            return c;
        }
        var managed = Run(true);
        Assert.Equal(want, managed);
        Assert.Equal(managed, Run(false));
    }
}

public class HybridQuantizeTests
{
    /// <summary>Portable(A)SymmetricQuantizeFloats vector path == scalar TfLiteRound formula, incl. exact .5 ties.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public unsafe void QuantizeRowMatchesScalar(bool asymmetric)
    {
        var rng = new Random(asymmetric ? 7 : 3);
        int n = 4099;
        var v = new float[n];
        for (int i = 0; i < n; i++) v[i] = (float)(rng.NextDouble() * 20 - 10);
        v[5] = 12.7f; v[6] = -12.7f; // range ends
        var q = new byte[n + 13];
        fixed (float* vp = v) fixed (byte* qp = q)
        {
            Runtime.Kernels.Ops.HybridUtil.QuantizeRowPortable(vp, n, qp, n + 13, asymmetric, out float sf, out int off);
            float inv = 1.0f / sf;
            if (!asymmetric) inv = 127 / MathF.Max(MathF.Abs(v.Min()), MathF.Abs(v.Max()));
            // Values landing exactly on .5 after scaling.
            for (int i = 100; i < 140; i++) v[i] = ((i - 120) + 0.5f) / inv;
            Runtime.Kernels.Ops.HybridUtil.QuantizeRowPortable(vp, n, qp, n + 13, asymmetric, out sf, out off);
            inv = asymmetric ? 1.0f / sf : 127 / MathF.Max(MathF.Abs(v.Min()), MathF.Abs(v.Max()));
            int lo = asymmetric ? -128 : -127, hi = 127;
            for (int i = 0; i < n; i++)
            {
                int expect = Math.Clamp((int)MathF.Round(off + v[i] * inv, MidpointRounding.AwayFromZero), lo, hi) + 128;
                Assert.True(expect == q[i], $"{i}: {v[i]} -> {q[i]} vs {expect}");
            }
            for (int i = n; i < n + 13; i++) Assert.Equal(0, q[i]);
        }
    }
}
