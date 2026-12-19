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
            "q_fc_per_channel_bias", "q_fc_nonconst_weights", "hybrid_fc", "hybrid_conv", "hybrid_lstm_seq", "q_conv_int4"];
        foreach (var kind in Enum.GetNames<GemmInt8.TileKind>())
            if (kind != nameof(GemmInt8.TileKind.Auto))
                foreach (var m in models)
                    if (File.Exists(Path.Combine(GoldenTests.GoldenDir, m + ".tflite"))) d.Add(kind, m);
        return d;
    }

    private static byte[][] Run(string name)
    {
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, name + ".tflite"));
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).SetNumThreads(1).Build();
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        var io = Npz.Load(Path.Combine(GoldenTests.GoldenDir, name + ".npz"));
        for (int i = 0; i < it.Inputs.Count; i++)
            if (io.TryGetValue($"input_{i}", out var arr) && it.InputTensor(i).Bytes == arr.Data.LongLength)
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
}
