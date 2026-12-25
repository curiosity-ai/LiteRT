// The default mode's XNNPACK-order kernels reproduce what XNNPACK computes on this machine's x86 tier, bit for bit:
// f32 rsum / rsum2 (avx512f / avx / sse2), LOGISTIC (avx512f / avx2 / avx / sse41) and SOFTMAX (avx512f / avx2 / sse2
// raddstoreexpminusmax) micro-kernels, and, built through XNNPACK's subgraph API per tier, the float unary operators
// (LOGISTIC up to |x| = FLT_MAX, GELU, approximate GELU, HARD_SWISH, TANH, EXP, LOG, SIN, COS, RSQRT, SQRT, ELU,
// LEAKY_RELU) and the dynamically quantized int4 FULLY_CONNECTED (per-channel qc4w and blockwise qb4w filters).
// Golden: tools/golden/xnnpack_f32_tier_golden.c, linked against the pinned XNNPACK; the inputs are its LCG. The suite
// runs on every tier (DOTNET_EnableAVX512=0 / AVX2=0 / AVX=0), so each variant is checked on one of them.
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using System.Runtime.InteropServices;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using LiteRT.Runtime.Kernels.Ops;
using Xunit;

namespace LiteRT.Tests;

public unsafe class XnnpackTierKernelsTests
{
    private static readonly JsonElement Golden =
        JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "golden", "xnnpack_f32_tiers.json"))).RootElement;

    private static uint _s;
    private static uint Next() => _s = unchecked(_s * 1664525u + 1013904223u);
    private static float Uniform(float lo, float hi) => lo + (float)(Next() >> 8) / (float)(1 << 24) * (hi - lo);

    private static uint[] Bits(JsonElement a) => a.EnumerateArray().Select(e => e.GetUInt32()).ToArray();
    private static uint[] Bits(float[] a) => a.Select(BitConverter.SingleToUInt32Bits).ToArray();

    [Fact]
    public void RsumAndRsum2MatchEveryX86Kernel()
    {
        _s = 12345;
        int rows = 0;
        foreach (var c in Golden.GetProperty("rsum").EnumerateArray())
        {
            int n = c.GetProperty("n").GetInt32();
            var x = new float[n];
            for (int i = 0; i < n; i++) { Next(); x[i] = ((int)(_s >> 8) - (1 << 23)) / (float)(1 << 23) * (1 + (_s & 7)); }
            uint U(string k) => c.GetProperty(k).GetUInt32();
            Assert.Equal(U("avx512"), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsumAvx512(x)));
            Assert.Equal(U("avx"), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsumAvx(x)));
            Assert.Equal(U("sse2"), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsumSse2(x, square: false)));
            Assert.Equal(U("sq_avx512"), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsum2Avx512(x)));
            Assert.Equal(U("sq_avx"), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsum2Avx(x)));
            Assert.Equal(U("sq_sse2"), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsumSse2(x, square: true)));
            // The dispatch picks XNNPACK's kernel for this machine (x86: avx512f, else avx, else sse2).
            string tier = Avx512F.IsSupported ? "avx512" : Avx.IsSupported || !Sse2.IsSupported ? "avx" : "sse2";
            Assert.Equal(U(tier), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsum(x)));
            Assert.Equal(U("sq_" + tier), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsum2(x)));
            rows++;
        }
        Assert.Equal(260, rows);
    }

    [Fact]
    public void LogisticMatchesThisTiersKernel()
    {
        if (!Sse2.IsSupported) return; // x86 recordings
        var g = Golden.GetProperty("sigmoid");
        int n = g.GetProperty("n").GetInt32();
        _s = 777;
        var x = new float[n];
        for (int i = 0; i < n; i++)
        {
            uint k = Next() % 4;
            if (k == 0) x[i] = Uniform(-100, 100);
            else if (k == 1) { float v = Uniform(-87.6f, -87.0f); x[i] = (Next() & 1) != 0 ? v : -v; }
            else if (k == 2) x[i] = Uniform(-1e-37f, 1e-37f);
            else x[i] = Uniform(-12, 12);
        }
        x[0] = float.PositiveInfinity; x[1] = float.NegativeInfinity; x[2] = 0.0f; x[3] = -0.0f;
        string tier = Simd512.IsSupported ? "avx512" : Fma.IsSupported && Avx2.IsSupported ? "avx2" : Avx.IsSupported ? "avx" : "sse";
        var y = new float[n];
        Assert.True(XnnUnary.Sigmoid(x, y));
        Assert.Equal(Bits(g.GetProperty(tier)), Bits(y));
        // Odd lengths: the tails run the same vector code.
        foreach (int len in new[] { 1, 3, 5, 9, 17 })
        {
            var yt = new float[len];
            Assert.True(XnnUnary.Sigmoid(x.AsSpan(0, len), yt));
            Assert.Equal(Bits(g.GetProperty(tier))[..len], Bits(yt));
        }
    }

    [Fact]
    public void SoftmaxMatchesThisTiersKernel()
    {
        if (!Sse2.IsSupported) return;
        Assert.True(XnnUnary.SoftmaxSupported);
        string tier = Avx512F.IsSupported ? "avx512" : Avx2.IsSupported ? "avx2" : "sse2";
        _s = 4242;
        int rows = 0;
        foreach (var c in Golden.GetProperty("softmax").EnumerateArray())
        {
            int n = c.GetProperty("n").GetInt32();
            bool masked = c.GetProperty("masked").GetInt32() != 0;
            var x = new float[n];
            for (int i = 0; i < n; i++) x[i] = masked && i % 3 == 1 ? (float)(-0.7 * float.MaxValue) : Uniform(masked ? -30 : -12, masked ? 30 : 12);
            var y = new float[n];
            fixed (float* px = x, py = y) XnnUnary.SoftmaxRow(px, py, n);
            Assert.Equal(Bits(c.GetProperty(tier)), Bits(y));
            rows++;
        }
        Assert.Equal(32, rows);
    }

    /// <summary>XNNPACK's x86 tier on this machine (AVX-512, AVX2 + FMA3, AVX, SSE4.1) as the golden's keys.</summary>
    private static string Tier => Simd512.IsSupported ? "avx512" : Fma.IsSupported && Avx2.IsSupported ? "avx2" : Avx.IsSupported ? "avx" : "sse";

    private static float FromBits(uint u) => BitConverter.UInt32BitsToSingle(u);

    // The generator's unary op list: (key, input range); the index seeds the inputs.
    private static readonly (string Key, float Range)[] UnaryOps =
    [
        ("logistic", 30), ("gelu", 7), ("gelu_approx", 7), ("hard_swish", 5), ("tanh", 10), ("exp", 100), ("log", 100),
        ("sin", 50), ("cos", 50), ("rsqrt", 100), ("sqrt", 100), ("elu", 20), ("leaky_relu", 5),
    ];

    private static float[] UnaryInputs(int opIndex, float range, int n)
    {
        _s = 9001u + 31u * (uint)opIndex;
        var x = new float[n];
        for (int i = 0; i < n; i++)
        {
            uint k = Next() >> 29;
            if (k < 4) { x[i] = Uniform(-range, range); continue; }
            if (k == 7) { float a = Uniform(-1, 1); float b = Uniform(0, 1); x[i] = a * b; continue; }
            uint sign = Next() & 0x80000000u;
            uint r = Next() >> 1;
            x[i] = FromBits(k == 4 ? sign | (0x00FFFFF0u + (r >> 26)) : k == 5 ? sign | (r % 0x00800000u) : sign | (0x6A000000u + r % 0x157FFFFFu));
        }
        x[0] = float.PositiveInfinity; x[1] = float.NegativeInfinity; x[2] = 0.0f; x[3] = -0.0f;
        x[4] = FromBits(0x00FFFFFFu); x[5] = FromBits(0x80FFFFFFu); x[6] = float.MaxValue; x[7] = -float.MaxValue;
        return x;
    }

    [Theory]
    [InlineData("logistic")]
    [InlineData("gelu")]
    [InlineData("gelu_approx")]
    [InlineData("hard_swish")]
    [InlineData("tanh")]
    [InlineData("exp")]
    [InlineData("log")]
    [InlineData("sin")]
    [InlineData("cos")]
    [InlineData("rsqrt")]
    [InlineData("sqrt")]
    [InlineData("elu")]
    [InlineData("leaky_relu")]
    public void UnaryOperatorMatchesThisTiersXnnpack(string op)
    {
        if (!Sse2.IsSupported) return; // x86 recordings
        var g = Golden.GetProperty("unary");
        int n = g.GetProperty("n").GetInt32();
        int index = Array.FindIndex(UnaryOps, o => o.Key == op);
        var x = UnaryInputs(index, UnaryOps[index].Range, n);
        var expected = Bits(g.GetProperty(op).GetProperty(Tier));
        // Whole rows, odd tails (the zero-padded vector tail) and the multithreaded split give the same lanes.
        foreach (int len in new[] { n, 1, 7, 13, 37 })
        {
            using var cpu = new CpuBackendContext { MaxNumThreads = 4 };
            var xs = x.AsSpan(0, len);
            var y = new float[len];
            bool ok = op switch
            {
                "logistic" => XnnUnary.Sigmoid(xs, y, cpu),
                "gelu" => XnnUnary.Gelu(xs, y, cpu),
                "gelu_approx" => XnnUnary.ApproxGelu(xs, y, cpu),
                "hard_swish" => XnnUnary.HardSwish(xs, y, cpu),
                "tanh" => XnnUnary.Tanh(xs, y, cpu),
                "exp" => XnnUnary.Exp(xs, y, cpu),
                "log" => XnnUnary.Log(xs, y, cpu),
                "sin" => XnnUnary.Sin(xs, y, cpu),
                "cos" => XnnUnary.Cos(xs, y, cpu),
                "rsqrt" => XnnUnary.Rsqrt(xs, y, cpu),
                "sqrt" => XnnUnary.Sqrt(xs, y, cpu),
                "elu" => XnnUnary.Elu(xs, y, 1.0f, cpu),
                _ => XnnUnary.LeakyRelu(xs, y, 0.2f, cpu),
            };
            Assert.True(ok, $"{op}: no XNNPACK kernel for this tier");
            var got = Bits(y);
            for (int i = 0; i < len; i++)
                Assert.True(expected[i] == got[i], $"{op} [{i}] x = {x[i]:R} ({BitConverter.SingleToUInt32Bits(x[i]):x8}): expected {expected[i]:x8}, got {got[i]:x8}");
        }
    }

    private static TfLiteTensor NewTensor(TfLiteType type, int[] dims, long bytes)
    {
        var t = new TfLiteTensor { Type = type, Dims = dims, Bytes = bytes };
        t.Data = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(bytes, 1), 64);
        new Span<byte>(t.Data, (int)Math.Max(bytes, 1)).Clear();
        return t;
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void Int4FullyConnectedMatchesThisTiersXnnpack(int threads)
    {
        if (!Sse2.IsSupported) return;
        using var cpu = new CpuBackendContext { MaxNumThreads = threads };
        using var sg = new Subgraph(new DefaultErrorReporter(), [], cpu, 0);
        int ci = 0;
        foreach (var c in Golden.GetProperty("fc_int4").EnumerateArray())
        {
            int m = c.GetProperty("m").GetInt32(), k = c.GetProperty("k").GetInt32(), n = c.GetProperty("n").GetInt32();
            int block = c.GetProperty("block").GetInt32(), act = c.GetProperty("act").GetInt32();
            bool hasBias = c.GetProperty("bias").GetInt32() != 0, perTensor = c.GetProperty("per_tensor").GetInt32() != 0;
            // The generator's fc_data.
            _s = 5150u + 977u * (uint)ci;
            var input = NewTensor(TfLiteType.Float32, [m, k], (long)m * k * 4);
            var x = new Span<float>(input.Data, m * k);
            for (int i = 0; i < m * k; i++) x[i] = Uniform(-3, 3);
            if (m > 2) x.Slice(k, k).Clear();
            if (m > 3) for (int i = 0; i < k; i++) x[3 * k + i] *= 1e-3f;
            var nibbles = new byte[n * k];
            for (int i = 0; i < n * k; i++) nibbles[i] = (byte)(Next() >> 28);
            float[] scales = new float[n];
            ushort[] scale16 = block == 0 ? [] : new ushort[n * (k / block)];
            if (block == 0)
            {
                float s0 = Uniform(0.002f, 0.05f);
                for (int j = 0; j < n; j++) scales[j] = perTensor ? s0 : Uniform(0.002f, 0.05f);
            }
            else
                for (int i = 0; i < scale16.Length; i++) { uint r = Next(); scale16[i] = r % 23 == 0 ? (ushort)0 : (ushort)(0x1C00u + (r >> 8) % 0x0C00u); }
            var bias = hasBias ? NewTensor(TfLiteType.Float32, [n], n * 4) : null;
            var biasValues = new float[n];
            for (int j = 0; j < n; j++) biasValues[j] = Uniform(-0.5f, 0.5f);
            if (bias != null) biasValues.CopyTo(new Span<float>(bias.Data, n));
            var output = NewTensor(TfLiteType.Float32, [m, n], (long)m * n * 4);
            var p = new TfLiteFullyConnectedParams { Activation = act switch { 0 => TfLiteFusedActivation.None, 1 => TfLiteFusedActivation.Relu, 2 => TfLiteFusedActivation.Relu6, _ => TfLiteFusedActivation.ReluN1To1 } };
            string tier;
            var owned = new List<TfLiteTensor> { input, output };
            if (bias != null) owned.Add(bias);
            if (block == 0)
            {
                // Per-channel int4: the port unpacks the filter to int8 and runs XNNPACK's qd8 GEMM (FullyConnectedQd8).
                var filter = NewTensor(TfLiteType.Int8, [n, k], (long)n * k);
                for (int i = 0; i < n * k; i++) ((sbyte*)filter.Data)[i] = (sbyte)((sbyte)(nibbles[i] << 4) >> 4);
                filter.Quantization = new TfLiteQuantization
                {
                    Type = TfLiteQuantizationType.AffineQuantization,
                    Params = new TfLiteAffineQuantization { Scale = perTensor ? [scales[0]] : scales, ZeroPoint = new int[perTensor ? 1 : n] },
                };
                owned.Add(filter);
                using var d = new FullyConnectedQd8.Data();
                FullyConnectedQd8.Prepare(filter, d);
                FullyConnectedQd8.Eval(sg.Context, p, input, bias, output, d);
                // qd8 / qdu8-f32-qc4w: the AVX-512 / AVX2 kernels fuse the epilogue, the AVX / SSE ones do not.
                tier = Avx512F.IsSupported ? "avx512" : Avx2.IsSupported ? "avx2" : Avx.IsSupported ? "avx" : "sse";
            }
            else
            {
                var filter = NewTensor(TfLiteType.Int4, [n, k], (long)n * k / 2);
                for (int i = 0; i < n * k; i++) filter.Data[i / 2] |= (byte)(nibbles[i] << (4 * (i % 2)));
                var scale = NewTensor(TfLiteType.Float16, [n, k / block], scale16.Length * 2L);
                scale16.CopyTo(new Span<ushort>(scale.Data, scale16.Length));
                owned.Add(filter); owned.Add(scale);
                using var d = new FullyConnectedQb4w.Data();
                FullyConnectedQb4w.Prepare(filter, block, scale, d, FullyConnectedQb4w.Selected);
                FullyConnectedQb4w.Eval(sg.Context, p, input, bias, output, d);
                // XNNPACK's qb4w families: qdu8 avx512vnni (AVX512-VNNI), qd8 avx2, qd8 avx_ld128 / sse41_ld128.
                tier = FullyConnectedQb4w.Selected switch
                {
                    FullyConnectedQb4w.Variant.Avx512Vnni => "avx512",
                    FullyConnectedQb4w.Variant.Avx2 => "avx2",
                    _ => Avx.IsSupported ? "avx" : "sse",
                };
            }
            var expected = Bits(c.GetProperty(tier));
            var got = Bits(new ReadOnlySpan<float>(output.Data, m * n).ToArray());
            for (int i = 0; i < got.Length; i++)
                Assert.True(expected[i] == got[i], $"case {ci} (m {m}, k {k}, n {n}, block {block}) [{i}]: expected {expected[i]:x8}, got {got[i]:x8}");
            foreach (var t in owned) NativeMemory.AlignedFree(t.Data);
            ci++;
        }
        Assert.Equal(18, ci);
    }
}
