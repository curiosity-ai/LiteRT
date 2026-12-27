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

    /// <summary>The vectorized 256-entry table lookup (VBMI vpermi2b, else XNNPACK's vpshufb XOR-telescoped tables at
    /// 512 / 256 bits, then scalar) against the plain lookup: every byte value, every tail length.</summary>
    [Fact]
    public unsafe void TableLookupMatchesScalar()
    {
        var rng = new Random(7);
        foreach (int n in new[] { 1, 31, 32, 63, 64, 65, 127, 256, 300, 1000, 4099 })
        {
            var lut = new byte[256];
            rng.NextBytes(lut);
            var src = new byte[n];
            for (int i = 0; i < n; i++) src[i] = (byte)(i < 256 ? i * 97 + 13 : rng.Next(256));
            var dst = new byte[n];
            fixed (byte* s = src) fixed (byte* d = dst) LiteRT.Runtime.Kernels.Ops.QuantActivations.ApplyLut(lut, s, d, n);
            for (int i = 0; i < n; i++) Assert.True(dst[i] == lut[src[i]], $"n={n} i={i} x={src[i]}: {dst[i]} vs {lut[src[i]]}");
        }
    }
}
