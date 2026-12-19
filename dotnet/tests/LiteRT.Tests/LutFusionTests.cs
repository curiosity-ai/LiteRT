// The int8 MUL(x, LOGISTIC(x)) table fusion (Subgraph.FuseInt8Luts, XNNPACK's rewrite_subgraph_for_unary_lut) must
// not change a single output byte of any quantized golden model, in either requantization mode.
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using Xunit;

namespace LiteRT.Tests;

public class LutFusionTests
{
    public static IEnumerable<object[]> QuantizedGoldens() =>
        GoldenTests.Cases().Select(c => (string)c[0]).Where(n => !n.Contains('/') && n.StartsWith("q_")).Select(n => new object[] { n });

    private static (List<byte[]> Outputs, int Fused) Run(string name, bool fuse, bool exact)
    {
        var io = Npz.Load(Path.Combine(GoldenTests.GoldenDir, name + ".npz"));
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, name + ".tflite"));
        Subgraph.DisableLutFusion = !fuse;
        try
        {
            using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).Build();
            it.ApplyOptions(new InterpreterOptions { ExactRequantization = exact });
            for (int i = 0; i < it.Inputs.Count; i++)
                if (io.TryGetValue($"input_{i}", out var arr) && !it.InputTensor(i).Dims.SequenceEqual(arr.Shape))
                    it.ResizeInputTensor(it.Inputs[i], arr.Shape);
            Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
            for (int i = 0; i < it.Inputs.Count; i++)
                if (io.TryGetValue($"input_{i}", out var arr) && it.InputTensor(i).Bytes == arr.Data.LongLength)
                    arr.Data.CopyTo(it.InputTensor(i).AsBytes());
            int invokes = io.TryGetValue("invokes", out var inv) ? BitConverter.ToInt32(inv.Data, 0) : 1;
            for (int k = 0; k < invokes; k++) Assert.Equal(TfLiteStatus.Ok, it.Invoke());
            return (it.Outputs.Select((_, o) => it.OutputTensor(o).AsBytes().ToArray()).ToList(), it.PrimarySubgraph.FusedLutCount);
        }
        finally { Subgraph.DisableLutFusion = false; }
    }

    [Theory]
    [MemberData(nameof(QuantizedGoldens))]
    public void FusionKeepsEveryOutputByte(string name)
    {
        foreach (bool exact in new[] { false, true })
        {
            var (plain, none) = Run(name, fuse: false, exact);
            var (fused, count) = Run(name, fuse: true, exact);
            Assert.Equal(0, none);
            Assert.Equal(plain.Count, fused.Count);
            for (int o = 0; o < plain.Count; o++) Assert.Equal(plain[o], fused[o]);
            if (name == "q_mul_swish_se") Assert.True(count >= 1, "the swish MUL is fused");
        }
    }
}
