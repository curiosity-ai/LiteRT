// Tests for InterpreterOptions.CompressQuantizationZeroPoints (tflite/core/interpreter_builder.cc ParseQuantization)
// and its CompiledModel switch, RuntimeOptions::SetCompressQuantizationZeroPoints (litert/runtime/compiled_model.cc).
// Goldens compress_zp_* (tools/golden/make_compress_zero_points_golden.py): upstream's zero-point counts per tensor
// and outputs with the option on and off.
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using Xunit;

namespace LiteRT.Tests;

public sealed class CompressQuantizationZeroPointsTests
{
    public static IEnumerable<object[]> Cases() =>
        new[] { "compress_zp_dequantize", "compress_zp_quantize", "compress_zp_conv_and_dequantize" }.Select(n => new object[] { n });

    private static Interpreter Build(string path, bool compress, bool exact, int threads = 1)
    {
        var model = FlatBufferModel.BuildFromFile(path);
        var interpreter = new InterpreterBuilder(model, new BuiltinOpResolver(), new DefaultErrorReporter(),
            new InterpreterOptions { CompressQuantizationZeroPoints = compress, ExactRequantization = exact }).SetNumThreads(threads).Build();
        return interpreter;
    }

    private static byte[][] Run(Interpreter it, Dictionary<string, NpyArray> io)
    {
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        for (int i = 0; i < it.Inputs.Count; i++) io[$"input_{i}"].Data.CopyTo(it.InputTensor(i).AsBytes());
        Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        return Enumerable.Range(0, it.Outputs.Count).Select(o => it.OutputTensor(o).AsBytes().ToArray()).ToArray();
    }

    /// <summary>The interpreter holds upstream's number of zero points per tensor, and its outputs are upstream's:
    /// the builtin kernels' in exact mode, XNNPACK's in the default mode.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesUpstream(string name)
    {
        var io = Npz.Load(Path.Combine(GoldenTests.GoldenDir, name + ".npz"));
        string path = Path.Combine(GoldenTests.GoldenDir, name + ".tflite");
        foreach (bool compress in new[] { false, true })
            foreach (bool exact in new[] { false, true })
            {
                using var it = Build(path, compress, exact);
                var sizes = io[compress ? "zero_point_sizes_compressed" : "zero_point_sizes"];
                int nModel = it.Model!.Model.Subgraphs[0].Tensors.Length;
                for (int t = 0; t < nModel; t++)
                    Assert.Equal(BitConverter.ToInt32(sizes.Data, 4 * t), it.Tensor(t).Quantization.Affine?.ZeroPoint.Length ?? 0);
                var outs = Run(it, io);
                for (int o = 0; o < outs.Length; o++)
                {
                    string key = !exact ? "output_xnnpack_" : compress ? "output_compressed_" : "output_";
                    Assert.Equal(io[$"{key}{o}"].Data, outs[o]);
                }
            }
    }

    /// <summary>Only identical per-channel zero points are compressed, and only with the option; the scales stay.</summary>
    [Fact]
    public void CompressesOnlyIdenticalZeroPoints()
    {
        string path = Path.Combine(GoldenTests.GoldenDir, "compress_zp_conv_and_dequantize.tflite");
        using var off = Build(path, compress: false, exact: true);
        using var on = Build(path, compress: true, exact: true);
        var sg = off.Model!.Model.Subgraphs[0];
        for (int t = 0; t < sg.Tensors.Length; t++)
        {
            var a = off.Tensor(t).Quantization.Affine;
            var b = on.Tensor(t).Quantization.Affine;
            if (a == null) { Assert.Null(b); continue; }
            Assert.Equal(a.Scale, b!.Scale);
            Assert.Equal(a.QuantizedDimension, b.QuantizedDimension);
            bool same = a.ZeroPoint.All(z => z == a.ZeroPoint[0]);
            Assert.Equal(same ? [a.ZeroPoint[0]] : a.ZeroPoint, b.ZeroPoint);
        }
        Assert.Equal([1, 2, 3, 4], on.Tensor(on.Inputs[1]).Quantization.Affine!.ZeroPoint);
        Assert.True(on.Options!.CompressQuantizationZeroPoints);
    }

    /// <summary>The builder's options reach the interpreter (InterpreterBuilder::Build's ApplyOptionsImpl).</summary>
    [Fact]
    public void BuilderAppliesItsOptions()
    {
        string path = Path.Combine(GoldenTests.GoldenDir, "compress_zp_quantize.tflite");
        using var model = FlatBufferModel.BuildFromFile(path);
        var options = new InterpreterOptions { ExactRequantization = true, DisableDelegateClustering = true };
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver(), null, options).Build();
        options.DisableDelegateClustering = false; // the builder keeps a copy
        Assert.True(it.Options!.DisableDelegateClustering);
        Assert.True(it.PrimarySubgraph.DisableDelegateClustering);
        using var plain = new InterpreterBuilder(model, new BuiltinOpResolver()).Build();
        Assert.Null(plain.Options);
    }

    public static IEnumerable<object[]> GoldenCases() => GoldenTests.Cases().Where(c => HasCompressibleZeroPoints((string)c[0]));

    private static bool HasCompressibleZeroPoints(string name)
    {
        if (name.StartsWith("x/", StringComparison.Ordinal)) return false;
        using var m = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, name + ".tflite"));
        foreach (var sg in m.Model.Subgraphs)
            foreach (var t in sg.Tensors)
            {
                var q = t.Quantization;
                if (q.IsNull || !q.HasZeroPoint) continue;
                var zp = q.ZeroPoint;
                if (zp.Length < 2 || zp.Length != q.Scale.Length) continue;
                bool same = true;
                for (int i = 1; i < zp.Length; i++) same &= zp[i] == zp[0];
                if (same) return true;
            }
        return false;
    }

    /// <summary>Every golden with identical per-channel zero points (per-channel int8 weights, hybrid weights, ...) gives
    /// the same outputs, bit for bit, with its zero points compressed: each kernel broadcasts a single zero point, as
    /// upstream's do.</summary>
    [Theory]
    [MemberData(nameof(GoldenCases))]
    public void GoldenOutputsDoNotChange(string name)
    {
        var io = Npz.Load(Path.Combine(GoldenTests.GoldenDir, name + ".npz"));
        string path = Path.Combine(GoldenTests.GoldenDir, name + ".tflite");
        foreach (bool exact in new[] { false, true })
        {
            byte[][] Outputs(bool compress)
            {
                using var it = Build(path, compress, exact, threads: 2);
                for (int i = 0; i < it.Inputs.Count; i++)
                {
                    var arr = io[$"input_{i}"];
                    if (!it.InputTensor(i).Dims.SequenceEqual(arr.Shape))
                        Assert.Equal(TfLiteStatus.Ok, it.ResizeInputTensor(it.Inputs[i], arr.Shape));
                }
                Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
                for (int i = 0; i < it.Inputs.Count; i++) io[$"input_{i}"].Data.CopyTo(it.InputTensor(i).AsBytes());
                int invokes = io.TryGetValue("invokes", out var inv) ? BitConverter.ToInt32(inv.Data, 0) : 1;
                for (int k = 0; k < invokes; k++) Assert.Equal(TfLiteStatus.Ok, it.Invoke());
                return Enumerable.Range(0, it.Outputs.Count).Select(o => it.OutputTensor(o).AsBytes().ToArray()).ToArray();
            }
            var plain = Outputs(false);
            var compressed = Outputs(true);
            for (int o = 0; o < plain.Length; o++) Assert.True(plain[o].AsSpan().SequenceEqual(compressed[o]), $"{name} output {o} (exact {exact})");
        }
    }

    /// <summary>RuntimeOptions::SetCompressQuantizationZeroPoints reaches the CompiledModel's interpreter; without it (or
    /// set to false) the zero points stay per channel.</summary>
    [Theory]
    [InlineData(null)]
    [InlineData(false)]
    [InlineData(true)]
    public void CompiledModelFollowsRuntimeOptions(bool? compress)
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Path.Combine(GoldenTests.GoldenDir, "compress_zp_dequantize.tflite"));
        var options = Options.Create();
        if (compress is bool c) options.Runtime.SetCompressQuantizationZeroPoints(c);
        using var compiled = CompiledModel.Create(env, model, options);
        var it = compiled.Interpreter;
        Assert.Equal(compress == true ? 1 : 4, it.Tensor(it.Inputs[0]).Quantization.Affine!.ZeroPoint.Length);
        var io = Npz.Load(Path.Combine(GoldenTests.GoldenDir, "compress_zp_dequantize.npz"));
        var inputs = compiled.CreateInputBuffers();
        var outputs = compiled.CreateOutputBuffers();
        inputs[0].Write<sbyte>(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(io["input_0"].Data));
        compiled.Run(inputs, outputs);
        var got = new float[12];
        outputs[0].Read<float>(got);
        Assert.Equal(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(io["output_xnnpack_0"].Data).ToArray(), got);
        foreach (var b in inputs.Concat(outputs)) b.Dispose();
    }
}
