// Port of litert/experimental/custom_ops/gated_delta_net/gated_delta_update_litert_custom_op_test.cc (all cases), plus
// goldens from upstream's gated_delta_update_impl.cc compiled with Eigen (tools/golden/make_gated_delta_golden.py:
// tests/golden/gated_delta_net) and the registered custom ops (LiteRT CompiledModel, TFLite resolver) on a model
// with both ops.
using LiteRT.Experimental.GatedDeltaNet;
using LiteRT.Runtime;
using Xunit;

namespace LiteRT.Tests;

public sealed class GatedDeltaNetTests
{
    private static string Golden(string name) => Path.Combine(GoldenTests.GoldenDir, "gated_delta_net", name);

    // ComputeGoldenRecurrentGatedDelta of the upstream test.
    private static void ComputeGoldenRecurrentGatedDelta(float[] q, float[] k, float[] v, float[] beta, float[] g,
        float[] initialState, out float[] goldenOut, out float[] goldenFinalState, int b, int h, int n, int dK, int dV, int hK = -1)
    {
        goldenOut = new float[b * h * n * dV];
        goldenFinalState = (float[])initialState.Clone();
        int actualHk = hK > 0 ? hK : h;
        int gqaRatio = h / actualHk;
        for (int bi = 0; bi < b; bi++)
            for (int hi = 0; hi < h; hi++)
            {
                int bh = bi * h + hi, bhK = bi * actualHk + hi / gqaRatio;
                int s0 = bh * dK * dV;
                for (int t = 0; t < n; t++)
                {
                    int q0 = (bhK * n + t) * dK, v0 = (bh * n + t) * dV;
                    float betaRaw = beta[bh * n + t];
                    float betaT = betaRaw > 0.0f ? betaRaw : 0.0f;
                    float gRaw = g[bh * n + t];
                    float gDecay = gRaw <= 0.0f ? MathF.Exp(gRaw) : 1.0f;
                    for (int i = 0; i < dK * dV; i++) goldenFinalState[s0 + i] *= gDecay;
                    var kvMem = new float[dV];
                    for (int j = 0; j < dV; j++)
                        for (int i = 0; i < dK; i++) kvMem[j] += goldenFinalState[s0 + i * dV + j] * k[q0 + i];
                    var delta = new float[dV];
                    for (int j = 0; j < dV; j++) delta[j] = (v[v0 + j] - kvMem[j]) * betaT;
                    for (int i = 0; i < dK; i++)
                        for (int j = 0; j < dV; j++) goldenFinalState[s0 + i * dV + j] += k[q0 + i] * delta[j];
                    for (int j = 0; j < dV; j++)
                    {
                        float sum = 0.0f;
                        for (int i = 0; i < dK; i++) sum += goldenFinalState[s0 + i * dV + j] * q[q0 + i];
                        goldenOut[v0 + j] = sum;
                    }
                }
            }
    }

    private static TensorBuffer Buffer(float[] data, params int[] dims)
    {
        var b = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout(dims)));
        b.Write<float>(data);
        return b;
    }

    private static void AssertNear(float[] expected, ReadOnlySpan<float> actual, float tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"[{i}] {actual[i]} vs {expected[i]}");
    }

    [Fact]
    public void TrilInvKernelNameAndVersion()
    {
        var kernel = new TrilInvCustomOpKernel();
        Assert.Equal("gdn_tril_inv", kernel.OpName);
        Assert.Equal(1, kernel.OpVersion);
    }

    [Fact]
    public void GatedDeltaUpdateKernelNameAndVersion()
    {
        var kernel = new GatedDeltaUpdateCustomOpKernel();
        Assert.Equal("gated_delta_update", kernel.OpName);
        Assert.Equal(1, kernel.OpVersion);
    }

    private static float[] RunTrilInv(float[] input, int[] dims)
    {
        var kernel = new TrilInvCustomOpKernel();
        using var inBuf = Buffer(input, dims);
        using var outBuf = Buffer(new float[input.Length], dims);
        var outLayouts = new Layout[1];
        kernel.GetOutputLayouts([new Layout(dims)], outLayouts);
        Assert.Equal(new Layout(dims), outLayouts[0]);
        kernel.Run([inBuf], [outBuf]);
        return outBuf.ToArray<float>();
    }

    [Fact]
    public void TrilInvKernelComputation2x2()
    {
        // (I + A)^-1 of the strictly lower triangular [0, 0; 2, 0] by forward substitution: [1, 0; 2, 1].
        AssertNear([1, 0, 2, 1], RunTrilInv([0, 0, 2, 0], [1, 2, 2]), 1e-5f);
    }

    [Fact]
    public void TrilInvKernelComputation4x4()
    {
        float[] input = [0, 0, 0, 0, 0.5f, 0, 0, 0, 0.2f, 0.3f, 0, 0, 0.1f, 0.4f, 0.6f, 0];
        float[] expected = [1, 0, 0, 0, 0.5f, 1, 0, 0, 0.35f, 0.3f, 1, 0, 0.51f, 0.58f, 0.6f, 1];
        AssertNear(expected, RunTrilInv(input, [1, 1, 4, 4]), 1e-5f);
    }

    private static (float[] Out, float[] State) RunUpdate(float[] q, float[] k, float[] v, float[] beta, float[] g, float[] rec,
        int b, int h, int hK, int n, int dK, int dV, int[]? validLen = null)
    {
        var kernel = new GatedDeltaUpdateCustomOpKernel();
        var bufs = new List<TensorBuffer>
        {
            Buffer(q, b, hK, n, dK), Buffer(k, b, hK, n, dK), Buffer(v, b, h, n, dV), Buffer(beta, b, h, n), Buffer(g, b, h, n),
            Buffer(rec, b, h, dK, dV),
        };
        if (validLen != null)
        {
            var vl = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Int32, new Layout([validLen.Length])));
            vl.Write<int>(validLen);
            bufs.Add(vl);
        }
        using var o = Buffer(new float[b * h * n * dV], b, h, n, dV);
        using var s = Buffer(new float[b * h * dK * dV], b, h, dK, dV);
        try
        {
            var outLayouts = new Layout[2];
            kernel.GetOutputLayouts(bufs.Select(x => x.TensorType.Layout).ToArray(), outLayouts);
            Assert.Equal(new Layout([b, h, n, dV]), outLayouts[0]);
            Assert.Equal(new Layout([b, h, dK, dV]), outLayouts[1]);
            kernel.Run(bufs, [o, s]);
            return (o.ToArray<float>(), s.ToArray<float>());
        }
        finally
        {
            foreach (var x in bufs) x.Dispose();
        }
    }

    [Fact]
    public void SingleTokenDecodeExactGoldenMath()
    {
        // S_prev = [1, 2; 3, 4], g = 0, k = [1, 0], v = [3, 4], beta = 0.5, q = [0, 1]: S_new = [2, 3; 3, 4], y = [3, 4].
        var (o, s) = RunUpdate([0, 1], [1, 0], [3, 4], [0.5f], [0], [1, 2, 3, 4], 1, 1, 1, 1, 2, 2);
        AssertNear([3, 4], o, 1e-5f);
        AssertNear([2, 3, 3, 4], s, 1e-5f);
    }

    private static float[] Fill(int count, Func<int, float> f)
    {
        var r = new float[count];
        for (int i = 0; i < count; i++) r[i] = f(i);
        return r;
    }

    [Fact]
    public void MultiBatchMultiHeadMultiStepRecurrent()
    {
        const int B = 2, H = 2, N = 8, Dk = 4, Dv = 4;
        var q = Fill(B * H * N * Dk, i => MathF.Sin(i * 0.1f));
        var k = Fill(B * H * N * Dk, i => MathF.Cos(i * 0.2f));
        var v = Fill(B * H * N * Dv, i => MathF.Sin(i * 0.3f));
        var beta = Fill(B * H * N, i => 0.5f + 0.4f * MathF.Sin(i * 0.4f));
        var g = Fill(B * H * N, i => -0.1f * MathF.Abs(MathF.Cos(i * 0.5f)));
        var rec = Fill(B * H * Dk * Dv, i => 0.1f * MathF.Sin(i * 0.6f));
        ComputeGoldenRecurrentGatedDelta(q, k, v, beta, g, rec, out var gOut, out var gState, B, H, N, Dk, Dv);
        var (o, s) = RunUpdate(q, k, v, beta, g, rec, B, H, H, N, Dk, Dv);
        AssertNear(gOut, o, 1e-4f);
        AssertNear(gState, s, 1e-4f);
    }

    [Fact]
    public void GqaRatio2MultiBatchMultiStepRecurrent()
    {
        const int B = 2, H = 4, Hk = 2, N = 8, Dk = 4, Dv = 4;
        var q = Fill(B * Hk * N * Dk, i => MathF.Sin(i * 0.13f));
        var k = Fill(B * Hk * N * Dk, i => MathF.Cos(i * 0.17f));
        var v = Fill(B * H * N * Dv, i => MathF.Sin(i * 0.23f));
        var beta = Fill(B * H * N, i => 0.5f + 0.4f * MathF.Sin(i * 0.31f));
        var g = Fill(B * H * N, i => -0.1f * MathF.Abs(MathF.Cos(i * 0.41f)));
        var rec = Fill(B * H * Dk * Dv, i => 0.1f * MathF.Sin(i * 0.53f));
        ComputeGoldenRecurrentGatedDelta(q, k, v, beta, g, rec, out var gOut, out var gState, B, H, N, Dk, Dv, Hk);
        var (o, s) = RunUpdate(q, k, v, beta, g, rec, B, H, Hk, N, Dk, Dv);
        AssertNear(gOut, o, 1e-4f);
        AssertNear(gState, s, 1e-4f);
    }

    [Fact]
    public void GqaRatio3RecurrentAndChunkedParityAndClamping()
    {
        // B=1, H=6, H_k=2 (GQA ratio 3), N=72 (> 64 chunk).
        const int B = 1, H = 6, Hk = 2, N = 72, Dk = 4, Dv = 4;
        var q = Fill(B * Hk * N * Dk, i => 0.2f * MathF.Sin(i * 0.1f));
        var k = Fill(B * Hk * N * Dk, i => 0.2f * MathF.Cos(i * 0.2f));
        var v = Fill(B * H * N * Dv, i => 0.2f * MathF.Sin(i * 0.3f));
        // Some negative betas (clamped to 0) and positive gs (decay 1).
        var beta = Fill(B * H * N, i => i % 7 == 0 ? -0.25f : 0.3f + 0.2f * MathF.Sin(i * 0.4f));
        var g = Fill(B * H * N, i => i % 11 == 0 ? 0.5f : -0.05f * MathF.Abs(MathF.Cos(i * 0.5f)));
        var rec = Fill(B * H * Dk * Dv, i => 0.1f * MathF.Sin(i * 0.6f));
        ComputeGoldenRecurrentGatedDelta(q, k, v, beta, g, rec, out var gOut, out var gState, B, H, N, Dk, Dv, Hk);
        var recOut = new float[B * H * N * Dv];
        var recState = new float[B * H * Dk * Dv];
        GatedDeltaUpdateImpl.ComputeGatedDeltaUpdateRecurrent(q, k, v, beta, g, rec, recOut, recState, B, H, N, Dk, Dv, Hk);
        var chunkedOut = new float[B * H * N * Dv];
        var chunkedState = new float[B * H * Dk * Dv];
        GatedDeltaUpdateImpl.ComputeGatedDeltaUpdateChunked(q, k, v, beta, g, rec, chunkedOut, chunkedState, B, H, N, Dk, Dv, Hk);
        AssertNear(gOut, recOut, 1e-4f);
        AssertNear(gState, recState, 1e-4f);
        AssertNear(gOut, chunkedOut, 1e-4f);
        AssertNear(gState, chunkedState, 1e-4f);
    }

    [Fact]
    public void ValidLenSkipsRightPaddedTokens()
    {
        const int B = 1, H = 1, N = 4, Dk = 2, Dv = 2, validSteps = 2;
        var q = Fill(B * H * N * Dk, i => 0.3f * (i + 1));
        var k = Fill(B * H * N * Dk, i => 0.2f * (i + 1));
        var v = Fill(B * H * N * Dv, i => 0.4f * (i + 1));
        var beta = Fill(B * H * N, _ => 0.5f);
        var g = Fill(B * H * N, _ => -0.1f);
        float[] rec = [1.0f, 0.5f, -0.5f, 1.0f];
        // The golden over the first valid_steps tokens; the right-padded outputs are zeroed.
        ComputeGoldenRecurrentGatedDelta(q[..(validSteps * Dk)], k[..(validSteps * Dk)], v[..(validSteps * Dv)],
            beta[..validSteps], g[..validSteps], rec, out var gValidOut, out var gState, B, H, validSteps, Dk, Dv);
        var expectedOut = new float[B * H * N * Dv];
        gValidOut.CopyTo(expectedOut, 0);
        var (o, s) = RunUpdate(q, k, v, beta, g, rec, B, H, H, N, Dk, Dv, [validSteps]);
        AssertNear(expectedOut, o, 1e-5f);
        AssertNear(gState, s, 1e-5f);
    }

    [Fact]
    public void ValidLenMismatchedBatchSizeRejected()
    {
        const int B = 2, H = 1, N = 4, Dk = 2, Dv = 2;
        var e = Assert.Throws<LiteRtException>(() => RunUpdate(new float[B * H * N * Dk], new float[B * H * N * Dk],
            new float[B * H * N * Dv], new float[B * H * N], new float[B * H * N], new float[B * H * Dk * Dv], B, H, H, N, Dk, Dv, [4]));
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, e.Status);
    }

    [Fact]
    public void RegisterGatedDeltaNetCustomOpsSucceeds()
    {
        var options = Options.Create();
        GatedDeltaNetCustomOps.RegisterGatedDeltaNetCustomOps(options);
        Assert.Equal(["gated_delta_update", "gdn_tril_inv"], options.CustomOpKernels.Select(x => x.OpName));
    }

    // ------------------------------------------------------------------ against upstream's compiled kernels

    [Theory]
    [InlineData("tril_inv_3x64")]
    [InlineData("tril_inv_2x2x7")]
    public void TrilInvMatchesUpstream(string name)
    {
        var io = Npz.Load(Golden(name + ".npz"));
        var x = io["x"];
        var y = new float[x.Count];
        GatedDeltaUpdateImpl.ComputeTrilInv(x.AsFloat(), y, y.Length, x.Shape[^1]);
        // The same scalar loops in the same order as upstream.
        Assert.Equal(io["y"].AsFloat(), y);
    }

    [Theory]
    [InlineData("recurrent_decode_1x4x64", false)]
    [InlineData("recurrent_prefill_2x4x2_gqa", false)]
    [InlineData("recurrent_valid_len", false)]
    [InlineData("chunked_1x6x2_72", true)]
    [InlineData("chunked_1x2x2_130", true)]
    public void GatedDeltaUpdateMatchesUpstream(string name, bool chunked)
    {
        var io = Npz.Load(Golden(name + ".npz"));
        int[] v = io["v"].Shape, q = io["q"].Shape;
        int b = v[0], h = v[1], n = v[2], dV = v[3], hK = q[1], dK = q[3];
        var o = new float[io["out"].Count];
        var s = new float[io["state"].Count];
        if (chunked)
            GatedDeltaUpdateImpl.ComputeGatedDeltaUpdateChunked(io["q"].AsFloat(), io["k"].AsFloat(), io["v"].AsFloat(),
                io["beta"].AsFloat(), io["g"].AsFloat(), io["rec"].AsFloat(), o, s, b, h, n, dK, dV, hK);
        else
            GatedDeltaUpdateImpl.ComputeGatedDeltaUpdateRecurrent(io["q"].AsFloat(), io["k"].AsFloat(), io["v"].AsFloat(),
                io["beta"].AsFloat(), io["g"].AsFloat(), io["rec"].AsFloat(), o, s, b, h, n, dK, dV, hK,
                io.TryGetValue("valid_len", out var vl) ? vl.Cast<int>() : default);
        AssertNear(io["out"].AsFloat(), o, 1e-5f);
        AssertNear(io["state"].AsFloat(), s, 1e-5f);
    }

    [Fact]
    public void RegisteredCustomOpsRunInACompiledModel()
    {
        var z = Npz.Load(Golden("recurrent_prefill_2x4x2_gqa.npz"));
        var t = Npz.Load(Golden("tril_inv_2x2x7.npz"));
        using var env = Environment.Create();
        var options = Options.Create();
        GatedDeltaNetCustomOps.RegisterGatedDeltaNetCustomOps(options);
        using var model = Model.CreateFromFile(Golden("gated_delta_net.tflite"));
        using var compiled = CompiledModel.Create(env, model, options);
        var inputs = compiled.CreateInputBuffers();
        var outputs = compiled.CreateOutputBuffers();
        try
        {
            string[] names = ["q", "k", "v", "beta", "g", "rec"];
            for (int i = 0; i < names.Length; i++) inputs[i].Write<float>(z[names[i]].AsFloat());
            inputs[6].Write<float>(t["x"].AsFloat());
            compiled.Run(inputs, outputs);
            AssertNear(z["out"].AsFloat(), outputs[0].ToArray<float>(), 1e-5f);
            AssertNear(z["state"].AsFloat(), outputs[1].ToArray<float>(), 1e-5f);
            Assert.Equal(t["y"].AsFloat(), outputs[2].ToArray<float>());
        }
        finally
        {
            foreach (var x in inputs.Concat(outputs)) x.Dispose();
        }
    }

    [Fact]
    public void TfLiteRegistererRunsTheModel()
    {
        var z = Npz.Load(Golden("recurrent_prefill_2x4x2_gqa.npz"));
        var t = Npz.Load(Golden("tril_inv_2x2x7.npz"));
        var resolver = new LiteRT.Runtime.Kernels.BuiltinOpResolver();
        GatedDeltaNetCustomOps.TfLiteRegisterer(resolver);
        Assert.NotNull(resolver.FindOp("custom_call.gated_delta_update", 1));
        Assert.NotNull(resolver.FindOp("custom_call.gdn_tril_inv", 1));
        using var model = FlatBufferModel.BuildFromFile(Golden("gated_delta_net.tflite"));
        using var it = new InterpreterBuilder(model, resolver).Build();
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        string[] names = ["q", "k", "v", "beta", "g", "rec"];
        for (int i = 0; i < names.Length; i++) z[names[i]].Data.CopyTo(it.InputTensor(i).AsBytes());
        t["x"].Data.CopyTo(it.InputTensor(6).AsBytes());
        Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        AssertNear(z["out"].AsFloat(), System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(it.OutputTensor(0).AsBytes()), 1e-5f);
        AssertNear(z["state"].AsFloat(), System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(it.OutputTensor(1).AsBytes()), 1e-5f);
        Assert.Equal(t["y"].AsFloat(), System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(it.OutputTensor(2).AsBytes()).ToArray());
    }
}
