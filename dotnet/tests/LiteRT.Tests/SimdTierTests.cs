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
            "q_fc_per_channel_bias", "q_fc_nonconst_weights", "hybrid_fc", "hybrid_conv", "hybrid_lstm_seq", "q_conv_int4", "q_batch_matmul_int8", "q_batch_matmul_mixed"];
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

    /// <summary>int8 BATCH_MATMUL on the GEMM path must equal the reference loop bit for bit (random int8 inputs).</summary>
    [Theory]
    [InlineData(1, 1)]
    [InlineData(4, 2)]
    [InlineData(2, 3)]
    public void Int8BatchMatMulGemmMatchesReference(int threads, int seed)
    {
        byte[][] expected, got;
        try
        {
            Runtime.Kernels.Ops.BatchMatMulKernel.ForceReference = true;
            expected = Run("q_batch_matmul_int8", threads, seed);
        }
        finally { Runtime.Kernels.Ops.BatchMatMulKernel.ForceReference = false; }
        got = Run("q_batch_matmul_int8", threads, seed);
        for (int o = 0; o < expected.Length; o++) Assert.Equal(expected[o], got[o]);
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
