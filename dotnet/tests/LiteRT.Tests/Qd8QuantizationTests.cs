// XNNPACK's dynamic (qd8) activation quantization (FullyConnectedQd8.cs): the vectorized row quantizer equals a scalar
// transcription of xnn_f32_qd8_asymmetric_quantization_params + f32-qs8-vcvt scalar-lrintf, and the default-mode
// FULLY_CONNECTED equals that quantizer, exact integer sums and the epilogue of the qd8-f32-qc8w micro-kernel XNNPACK
// picks for this ISA.
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using LiteRT.Runtime.Kernels.Ops;
using LiteRT.Schema.Tflite;
using Xunit;

namespace LiteRT.Tests;

public unsafe class Qd8QuantizationTests
{
    private static void Reference(float[] x, out byte[] q, out int zp, out float invScale)
    {
        float mn = x.Length == 0 ? float.PositiveInfinity : x.Min(), mx = x.Length == 0 ? float.NegativeInfinity : x.Max();
        float rmin = MathF.Min(0, mn), rmax = MathF.Max(0, mx);
        float scale = rmin == rmax ? 1.0f : 255.0f / (rmax - rmin);
        float dmin = rmin * scale, dmax = rmax * scale;
        float z = (-128 + dmin) + (127 + dmax) > 0 ? -128 - dmin : 127 - dmax;
        z = MathF.Min(MathF.Max(z, -128), 127);
        zp = (sbyte)(int)MathF.Round(z, MidpointRounding.ToEven);
        invScale = 1.0f / scale;
        q = new byte[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            float v = MathF.Min(MathF.Max(x[i] * scale, -128 - zp), 127 - zp);
            q[i] = (byte)((int)MathF.Round(v, MidpointRounding.ToEven) + zp + 128);
        }
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(31, 2)]
    [InlineData(32, 3)]
    [InlineData(100, 4)]
    [InlineData(864, 5)]
    public void VectorizedRowMatchesScalarReference(int n, int seed)
    {
        var rng = new Random(seed);
        for (int trial = 0; trial < 20; trial++)
        {
            var x = new float[n];
            for (int i = 0; i < n; i++) x[i] = (float)(rng.NextDouble() * 2 - 1) * (trial % 3 == 0 ? 1e-3f : 3f);
            if (trial == 1) for (int i = 0; i < n; i++) x[i] = Math.Abs(x[i]); // all positive: zero point -128
            if (trial == 2) Array.Clear(x);                                        // scale 1
            if (trial == 3) for (int i = 0; i < n; i++) x[i] = (i % 7 - 3) * 0.5f;  // exact .5 ties after scaling
            Reference(x, out var expected, out int ezp, out float einv);
            int kp = (n + 63) & ~63, zp;
            float inv;
            var dst = new byte[kp];
            Array.Fill(dst, (byte)0xAA);
            fixed (float* px = x)
            fixed (byte* pd = dst)
                Qd8.QuantizeRow(px, n, pd, kp, out zp, out inv);
            Assert.Equal(expected, dst[..n]);
            Assert.All(dst[n..], b => Assert.Equal(0, b));
            Assert.Equal(ezp, zp);
            Assert.Equal(einv, inv);
        }
    }

    /// <summary>
    /// QuantizeRowFast (one-pass min / max in any order, the exact-order reduction only for rows with a NaN) gives the
    /// bytes, zero point and inverse scale of QuantizeRow, with and without FTZ + DAZ, on rows of ±0, subnormals,
    /// infinities, NaNs and ordinary values (lengths around the 16-lane blocks).
    /// </summary>
    [Fact]
    public void FastRowQuantizerMatchesExactOrder()
    {
        var rng = new Random(7);
        float[] specials = [0f, -0f, float.Epsilon, -float.Epsilon, 1e-39f, -1e-39f, 1.17549435e-38f, float.PositiveInfinity,
            float.NegativeInfinity, float.NaN, BitConverter.Int32BitsToSingle(unchecked((int)0xFFC00001)), 1f, -1f, 3e38f];
        int checkedRows = 0;
        foreach (bool scope in new[] { false, true })
            for (int trial = 0; trial < 3000; trial++)
            {
                int n = 1 + rng.Next(trial % 4 == 0 ? 200 : 48);
                var x = new float[n];
                int mode = trial % 6;
                for (int i = 0; i < n; i++)
                {
                    x[i] = mode switch
                    {
                        0 => (float)(rng.NextDouble() * 2 - 1),
                        1 => rng.Next(4) == 0 ? specials[rng.Next(specials.Length)] : (float)(rng.NextDouble() * 2 - 1),
                        2 => specials[rng.Next(7)],                                   // zeros and subnormals only
                        3 => rng.Next(2) == 0 ? specials[rng.Next(7)] : -(float)rng.NextDouble(),
                        4 => rng.Next(2) == 0 ? specials[rng.Next(7)] : (float)rng.NextDouble(),
                        _ => specials[rng.Next(specials.Length)],
                    };
                }
                int kp = (n + 63) & ~63;
                var a = new byte[kp];
                var b = new byte[kp];
                Array.Fill(a, (byte)0xAA);
                Array.Fill(b, (byte)0x55);
                int za, zb;
                float ia, ib;
                fixed (float* px = x)
                fixed (byte* pa = a)
                fixed (byte* pb = b)
                using (scope ? LiteRT.Runtime.Kernels.Internal.Optimized.XnnFpu.Enter() : default)
                {
                    Qd8.QuantizeRow(px, n, pa, kp, out za, out ia);
                    Qd8.QuantizeRowFast(px, n, pb, kp, out zb, out ib);
                }
                Assert.True(a.AsSpan().SequenceEqual(b), $"trial {trial} n {n} scope {scope}: bytes differ");
                Assert.Equal(za, zb);
                Assert.Equal(BitConverter.SingleToInt32Bits(ia), BitConverter.SingleToInt32Bits(ib));
                checkedRows++;
            }
        Assert.Equal(6000, checkedRows);
    }

    /// <summary>
    /// The dynamically quantized FULLY_CONNECTED (with bias) against a scalar model of XNNPACK's qd8-f32-qc8w operator:
    /// <c>(float(Σ (q − zp)·w) · inv_scale) · filter_scale + bias</c>, fused (fma) where XNNPACK's kernel is (avx512 /
    /// avx2 / NEON), a separate multiply and add where it is not (the sse2 / sse41 kernels of x86 without AVX2). Checked
    /// against the pinned XNNPACK micro-kernels on each SIMD tier with the bias of hybrid_fc.
    /// </summary>
    [Theory]
    [InlineData(1, 1)]
    [InlineData(4, 1)]
    public void FullyConnectedEpilogueMatchesThisIsasXnnpackKernel(int threads, int seed)
    {
        bool fused = !System.Runtime.Intrinsics.X86.X86Base.IsSupported || System.Runtime.Intrinsics.X86.Avx2.IsSupported;
        Assert.Equal(fused, Qd8.FusedEpilogue);
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, "hybrid_fc.tflite"));
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).SetNumThreads(threads).Build();
        it.ApplyOptions(new InterpreterOptions { ExactRequantization = false, PreserveAllTensors = true });
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        var input = it.InputTensor(0).AsSpan<float>();
        var rng = new Random(seed);
        for (int i = 0; i < input.Length; i++) input[i] = (float)(rng.NextDouble() * 6 - 3);
        Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        var sg = it.Subgraph(0);
        int checkedNodes = 0, differFromOtherVariant = 0;
        foreach (int ni in sg.ExecutionPlan)
        {
            var (node, reg) = sg.NodeAndRegistration(ni);
            if (reg.BuiltinCode != BuiltinOperator.FullyConnected) continue;
            var x = sg.Tensor(node.Inputs[0]); var w = sg.Tensor(node.Inputs[1]); var b = sg.Tensor(node.Inputs[2]);
            Assert.True(w.Type == TfLiteType.Int8 && b.Type == TfLiteType.Float32);
            var p = (TfLiteFullyConnectedParams)node.BuiltinData!;
            float lo = p.Activation == TfLiteFusedActivation.Relu ? 0 : float.NegativeInfinity;
            Assert.True(p.Activation is TfLiteFusedActivation.None or TfLiteFusedActivation.Relu);
            int n = w.Dims[0], k = w.Dims[1], m = (int)(x.NumElements / k);
            var xs = x.AsSpan<float>(); var ws = w.AsSpan<sbyte>(); var bs = b.AsSpan<float>(); var o = sg.Tensor(node.Outputs[0]).AsSpan<float>();
            var sc = w.Quantization.Affine!.Scale;
            for (int r = 0; r < m; r++)
            {
                Reference(xs.Slice(r * k, k).ToArray(), out var q, out int zp, out float inv);
                for (int j = 0; j < n; j++)
                {
                    int dot = 0;
                    for (int i = 0; i < k; i++) dot += (q[i] - 128 - zp) * ws[j * k + i];
                    float s = sc.Length == 1 ? sc[0] : sc[j], t = (float)dot * inv;
                    float fma = MathF.FusedMultiplyAdd(t, s, bs[j]), sep = t * s + bs[j];
                    float expected = MathF.Max(fused ? fma : sep, lo);
                    // AArch64, batch > 1: the 4x16c4 asm kernel, acc · (s · inv) + bias.
                    if (Qd8.ArmMr4(m)) expected = MathF.Max((float)dot * (s * inv) + bs[j], lo);
                    if (fma != sep) differFromOtherVariant++;
                    Assert.Equal(BitConverter.SingleToInt32Bits(expected), BitConverter.SingleToInt32Bits(o[r * n + j]));
                }
            }
            checkedNodes++;
        }
        Assert.Equal(2, checkedNodes);
        Assert.True(differFromOtherVariant > 0); // the inputs tell the two epilogues apart
    }
}
