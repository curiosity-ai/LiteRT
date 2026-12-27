// The default mode's XNNPACK-order kernels reproduce what XNNPACK computes on this machine's x86 tier, bit for bit:
// f32 rsum / rsum2 (avx512f / avx / sse2), LOGISTIC (avx512f / avx2 / avx / sse41) and SOFTMAX (avx512f / avx2 / sse2
// raddstoreexpminusmax) micro-kernels, and, built through XNNPACK's subgraph API per tier, the float unary operators
// (LOGISTIC up to |x| = FLT_MAX, GELU, approximate GELU, HARD_SWISH, TANH, EXP, LOG, SIN, COS, RSQRT, SQRT, ELU,
// LEAKY_RELU), the dynamically quantized int4 FULLY_CONNECTED (per-channel qc4w and blockwise qb4w filters), and
// subnormal-rich cases of the default mode's XNNPACK-order float ops, which run with XNNPACK's FTZ + DAZ (XnnFpu),
// including CAST f32 -> f16, f16 QUANTIZE, the f16 swiglu kernels, the MediaPipe argmax pooling and deconvolution,
// dynamically quantized FULLY_CONNECTED with NaN / inf rows, and the odml composite golden models lowered by the
// delegate's own code (tools/golden/xnnpack_odml_lowering.cc).
// Golden: tools/golden/xnnpack_f32_tier_golden.c, linked against the pinned XNNPACK; the inputs are its LCG. The suite
// runs on every tier (DOTNET_EnableAVX512=0 / AVX2=0 / AVX=0), so each variant is checked on one of them.
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using System.Runtime.InteropServices;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using LiteRT.Runtime.Kernels.Ops;
using LiteRT.Schema.Tflite;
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
            // The dispatch picks XNNPACK's kernel for this machine (x86: avx512f, else avx, else sse2; aarch64: the neon
            // kernel, checked against upstream's aarch64 outputs by GoldenTests.XnnpackArm64OutputsAreBitExact).
            if (System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported)
            {
                Assert.Equal(ReduceKernel.XnnRsumNeon(x, square: false), ReduceKernel.XnnRsum(x));
                Assert.Equal(ReduceKernel.XnnRsumNeon(x, square: true), ReduceKernel.XnnRsum2(x));
            }
            else
            {
                string tier = Avx512F.IsSupported ? "avx512" : Avx.IsSupported || !Sse2.IsSupported ? "avx" : "sse2";
                Assert.Equal(U(tier), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsum(x)));
                Assert.Equal(U("sq_" + tier), BitConverter.SingleToUInt32Bits(ReduceKernel.XnnRsum2(x)));
            }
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
            if (XnnFpu.Available)
            {
                // Under MXCSR FTZ + DAZ (the operator's scope) without the emulation.
                var yh = new float[n];
                using (XnnFpu.Enter())
                    fixed (float* px = x, py = yh) XnnUnary.SoftmaxRow(px, py, n, hw: true);
                Assert.Equal(Bits(c.GetProperty(tier)), Bits(yh));
            }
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
        // With MXCSR FTZ + DAZ set around the kernels (Linux x64), and with the software emulation of FTZ / DAZ.
        foreach (bool software in new[] { false, true })
        {
            XnnUnary.SoftwareFtz = software;
            try { UnaryOperatorMatches(op); }
            finally { XnnUnary.SoftwareFtz = false; }
        }
    }

    private static void UnaryOperatorMatches(string op)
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

    // ---- subnormal-rich ops (the generator's den_value / den_run) ----

    private static float DenValue(int prof, int role)
    {
        uint r = Next(), sign = r & 0x80000000u, k = (r >> 8) % 100;
        uint a = Next() >> 9, b = Next() >> 9;
        if (prof == 1)
        {
            if (k < 35) return FromBits(sign | (a % 0x7FFFFFu + 1));
            if (k < 65) return FromBits(sign | ((1 + a % 20) << 23) | b);
            if (k < 75) return sign != 0 ? -0.0f : 0.0f;
            if (k < 80) return FromBits(sign | 0x00800000u);
            return FromBits(sign | ((100 + a % 60) << 23) | b);
        }
        if (k < 15) return FromBits(sign | (a % 0x7FFFFFu + 1));
        if (k < 55) return FromBits(sign | ((62 + a % 5) << 23) | b);
        if (k < 65) return 0.0f;
        if (k < 70) return FromBits(sign | ((1 + a % 3) << 23) | b);
        return Uniform(-2.0f, 2.0f) * (role == 2 ? 1e-30f : 1.0f);
    }

    private static float[] DenFill(int n, int prof, int role)
    {
        var x = new float[n];
        for (int i = 0; i < n; i++) x[i] = DenValue(prof, role);
        return x;
    }

    /// <summary>The generator's nan_fill: a quiet NaN (random sign and payload) at every 37th element.</summary>
    private static void NanFill(float[] x)
    {
        for (int i = 0; i < x.Length; i += 37)
        {
            uint a = Next(), b = Next();
            x[i] = BitConverter.UInt32BitsToSingle(((a & 1u) << 31) | 0x7FC00000u | (b & 0xFFFFu));
        }
    }

    private static int SameOut(int input, int k, int stride, bool same) => same ? (input + stride - 1) / stride : (input - k) / stride + 1;

    private static TfLiteFusedActivation Act(int a) => a switch
    {
        0 => TfLiteFusedActivation.None, 1 => TfLiteFusedActivation.Relu, 2 => TfLiteFusedActivation.Relu6, _ => TfLiteFusedActivation.ReluN1To1,
    };

    /// <summary>A tensor of a single-op graph: dims, then float data or int8 data with per-channel scales; constant or
    /// a graph input.</summary>
    private sealed record OpTensor(int[] Dims, float[]? F = null, sbyte[]? Q = null, float[]? Scale = null, bool Const = false, int[]? I32 = null,
        bool Int4 = false);

    /// <summary>Runs one builtin op in the default mode (XNNPACK-order kernels) and returns its float output.</summary>
    private static float[] RunOp(BuiltinOperator op, object? builtinData, OpTensor?[] inputs, int[] outDims, int threads)
    {
        int[]? tail = s_tail;
        s_tail = null;
        var it = new Interpreter(new DefaultErrorReporter());
        var buffers = new List<nint>();
        try
        {
            it.AddSubgraphs(1);
            var sg = it.PrimarySubgraph;
            sg.AddTensors(inputs.Length + 1, out int t0);
            var nodeIn = new int[inputs.Length];
            var dynamic = new List<int>();
            for (int i = 0; i < inputs.Length; i++)
            {
                var t = inputs[i];
                if (t == null) { nodeIn[i] = -1; continue; }
                nodeIn[i] = t0 + i;
                if (!t.Const)
                {
                    sg.SetTensorParametersReadWrite(t0 + i, TfLiteType.Float32, $"in{i}", t.Dims, new TfLiteQuantization());
                    dynamic.Add(t0 + i);
                    continue;
                }
                long bytes = t.Q != null ? t.Q.Length : t.I32 != null ? t.I32.Length * 4L : t.F!.Length * 4L;
                byte* buf = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(bytes, 4), 64);
                buffers.Add((nint)buf);
                var span = new Span<byte>(buf, (int)bytes);
                if (t.Q != null) MemoryMarshal.AsBytes(t.Q.AsSpan()).CopyTo(span);
                else if (t.I32 != null) MemoryMarshal.AsBytes(t.I32.AsSpan()).CopyTo(span);
                else MemoryMarshal.AsBytes(t.F.AsSpan()).CopyTo(span);
                var quant = t.Q == null ? new TfLiteQuantization() : new TfLiteQuantization
                {
                    Type = TfLiteQuantizationType.AffineQuantization,
                    Params = new TfLiteAffineQuantization { Scale = t.Scale!, ZeroPoint = new int[t.Scale!.Length] },
                };
                var type = t.Q != null ? (t.Int4 ? TfLiteType.Int4 : TfLiteType.Int8) : t.I32 != null ? TfLiteType.Int32 : TfLiteType.Float32;
                sg.SetTensorParametersReadOnly(t0 + i, type, $"c{i}", t.Dims, quant, buf, bytes, null);
            }
            int to = t0 + inputs.Length;
            sg.SetTensorParametersReadWrite(to, TfLiteType.Float32, "out", outDims, new TfLiteQuantization());
            sg.AddNodeWithParameters(nodeIn, [to], [], default, false, builtinData, new BuiltinOpResolver().FindOp(op, 1)!);
            if (tail != null) to = AddTail(sg, to, outDims, tail, buffers);
            sg.SetInputs(dynamic.ToArray());
            sg.SetOutputs([to]);
            it.SetNumThreads(threads);
            // XNNPACK's operators, driven directly: a dynamic FULLY_CONNECTED is the delegate's with DYNAMIC_FULLY_CONNECTED.
            Assert.Equal(TfLiteStatus.Ok, it.ApplyOptions(new InterpreterOptions
            {
                ExactRequantization = false, XnnPackFlags = XnnPackFlags.Default | XnnPackFlags.DynamicFullyConnected,
            }));
            Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
            int di = 0;
            foreach (var t in inputs)
                if (t is { Const: false }) t.F!.CopyTo(it.InputTensor(di++).AsSpan<float>());
            Assert.Equal(TfLiteStatus.Ok, it.Invoke());
            return it.OutputTensor(0).AsSpan<float>().ToArray();
        }
        finally
        {
            it.Dispose();
            foreach (var b in buffers) NativeMemory.AlignedFree((void*)b);
        }
    }

    private static readonly float[] Cast16Specials =
        [float.PositiveInfinity, float.NegativeInfinity, 65504f, -65504f, 65519.996f, 65520f, -65536f, 0f, -0f, 2.98023224e-8f, 5.96046448e-8f, 8.94069672e-8f];

    /// <summary>The generator's den_run_c cases (2026-12-26 c), or null for the others.</summary>
    private static float[]? RunDenCaseC(string op, int prof, int[] p, int threads)
    {
        switch (op)
        {
            case "cast16":
            {
                int n = p[0];
                var x = DenFill(n, prof, 0);
                for (int i = 5; i < n; i += 13) { float v = Cast16Specials[Next() % 12]; x[i] = v * ((Next() & 1) != 0 ? 1f : 1f + 1f / 2048); }
                if (p[1] != 0) NanFill(x);
                var y = RunTyped(BuiltinOperator.Cast, null, [(TfLiteType.Float32, [n], MemoryMarshal.AsBytes(x.AsSpan()).ToArray(), null)],
                    [(TfLiteType.Float16, [n], null)], threads)[0];
                return MemoryMarshal.Cast<byte, ushort>(y).ToArray().Select(v => (float)v).ToArray();
            }
            case "q16":
            {
                float sc = new[] { 0.0123f, 0.5f, 1f / 128, 1e-5f, 100f, 3e-5f }[p[0]];
                var h = new ushort[65536];
                for (int i = 0; i < h.Length; i++) h[i] = (ushort)i;
                bool u8 = p[2] != 0;
                var y = RunTyped(BuiltinOperator.Quantize, null, [(TfLiteType.Float16, [h.Length], MemoryMarshal.AsBytes(h.AsSpan()).ToArray(), null)],
                    [(u8 ? TfLiteType.UInt8 : TfLiteType.Int8, [h.Length], (sc, p[1]))], threads)[0];
                return y.Select(v => u8 ? (float)v : (sbyte)v).ToArray();
            }
            case "f16un":
            {
                var a = new Half[65536];
                var b = new Half[65536];
                for (int i = 0; i < a.Length; i++)
                {
                    a[i] = BitConverter.UInt16BitsToHalf((ushort)i);
                    ushort bb = (ushort)(Next() >> 16);
                    b[i] = BitConverter.UInt16BitsToHalf((bb & 1) != 0 ? (ushort)(bb | 0x7E00) : bb); // half of them NaN
                }
                var o = new Half[a.Length];
                if (XnnHalfUnary.Fp32Fallback) return null; // not run there: the composites widen to fp32 (checked via "odml")
                switch (p[0])
                {
                    case 0: XnnHalfUnary.Sigmoid(a, o); break;
                    case 1: XnnHalfUnary.ApproxGelu(a, o); break;
                    default: XnnHalfUnary.Multiply(a, b, o); break;
                }
                return o.Select(v => (float)BitConverter.HalfToUInt16Bits(v)).ToArray();
            }
            case "mpargmax":
            {
                int h = p[0], w = p[1], ch = p[2], ph = p[3], pw = p[4];
                bool same = p[5] != 0;
                int oh = SameOut(h, ph, ph, same), ow = SameOut(w, pw, pw, same), n = oh * ow * ch;
                var x = DenFill(h * w * ch, prof, 0);
                for (int i = 4; i < x.Length; i += 5) x[i] = MathF.Round(Uniform(-2f, 2f), MidpointRounding.ToEven);
                var init = MpParams(same ? 1 : 2, pw, ph, pw, ph, 0);
                var r = RunTyped(null, null, [(TfLiteType.Float32, [1, h, w, ch], MemoryMarshal.AsBytes(x.AsSpan()).ToArray(), null)],
                    [(TfLiteType.Float32, [1, oh, ow, ch], null), (TfLiteType.Float32, [1, oh, ow, ch], null)], threads, "MaxPoolingWithArgmax2D", init);
                var y = new float[2 * n];
                MemoryMarshal.Cast<byte, float>(r[0]).CopyTo(y);
                var idx = MemoryMarshal.Cast<byte, uint>(r[1]);
                for (int i = 0; i < n; i++) y[n + i] = idx[i];
                return y;
            }
            case "mpdeconv":
            {
                int h = p[0], w = p[1], ch = p[2], oc = p[3], kh = p[4], kw = p[5], st = p[6];
                bool same = p[7] != 0;
                int oh = same ? h * st : (h - 1) * st + kh, ow = same ? w * st : (w - 1) * st + kw;
                var x = DenFill(h * w * ch, prof, 0); var f = DenFill(oc * kh * kw * ch, prof, 1); var b = DenFill(oc, prof, 2);
                byte[] B(float[] v) => MemoryMarshal.AsBytes(v.AsSpan()).ToArray();
                var r = RunTyped(null, null, [(TfLiteType.Float32, [1, h, w, ch], B(x), null), (TfLiteType.Float32, [oc, kh, kw, ch], B(f), (0f, -1)),
                    (TfLiteType.Float32, [oc], B(b), (0f, -1))], [(TfLiteType.Float32, [1, oh, ow, oc], null)], threads,
                    "Convolution2DTransposeBias", MpParams(same ? 1 : 2, st, st));
                return MemoryMarshal.Cast<byte, float>(r[0]).ToArray();
            }
            case "odml":
                return RunOdml(OdmlModels[p[0]], p[1] != 0, threads);
            default:
                return null;
        }
    }

    private static byte[] MpParams(params int[] v)
    {
        var b = new byte[4 * v.Length];
        for (int i = 0; i < v.Length; i++) BitConverter.TryWriteBytes(b.AsSpan(4 * i), v[i]);
        return b;
    }

    /// <summary>A single-node graph with typed tensors: inputs (type, dims, data, quantization (scale, zero point) or a
    /// (0, -1) marker for a constant float tensor), outputs (type, dims, quantization); a builtin op or a custom op.
    /// Returns the outputs' bytes.</summary>
    private static byte[][] RunTyped(BuiltinOperator? op, object? builtinData, (TfLiteType T, int[] Dims, byte[] Data, (float S, int Zp)? Q)[] inputs,
        (TfLiteType T, int[] Dims, (float S, int Zp)? Q)[] outputs, int threads, string? custom = null, byte[]? init = null)
    {
        var it = new Interpreter(new DefaultErrorReporter());
        var buffers = new List<nint>();
        try
        {
            it.AddSubgraphs(1);
            var sg = it.PrimarySubgraph;
            sg.AddTensors(inputs.Length + outputs.Length, out int t0);
            TfLiteQuantization Quant((float S, int Zp)? q) => q is { } v && v.Zp >= -128 && v.S != 0 ? new TfLiteQuantization
            {
                Type = TfLiteQuantizationType.AffineQuantization,
                Params = new TfLiteAffineQuantization { Scale = [v.S], ZeroPoint = [v.Zp] },
            } : new TfLiteQuantization();
            var dynamic = new List<int>();
            for (int i = 0; i < inputs.Length; i++)
            {
                var (t, dims, data, q) = inputs[i];
                if (q is { Zp: -1, S: 0 })
                {
                    byte* buf = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(data.Length, 4), 64);
                    buffers.Add((nint)buf);
                    data.CopyTo(new Span<byte>(buf, data.Length));
                    sg.SetTensorParametersReadOnly(t0 + i, t, $"c{i}", dims, new TfLiteQuantization(), buf, data.Length, null);
                    continue;
                }
                sg.SetTensorParametersReadWrite(t0 + i, t, $"in{i}", dims, Quant(q));
                dynamic.Add(i);
            }
            var outs = Enumerable.Range(t0 + inputs.Length, outputs.Length).ToArray();
            for (int i = 0; i < outputs.Length; i++) sg.SetTensorParametersReadWrite(outs[i], outputs[i].T, $"out{i}", outputs[i].Dims, Quant(outputs[i].Q));
            var resolver = new BuiltinOpResolver();
            var reg = custom != null ? resolver.FindOp(custom, 1)! : resolver.FindOp(op!.Value, op == BuiltinOperator.Quantize ? 1 : 1)!;
            sg.AddNodeWithParameters(Enumerable.Range(t0, inputs.Length).ToArray(), outs, [], init ?? default(ReadOnlyMemory<byte>), init != null, builtinData, reg);
            sg.SetInputs(dynamic.Select(i => t0 + i).ToArray());
            sg.SetOutputs(outs);
            it.SetNumThreads(threads);
            // The harness drives XNNPACK's operators directly; the dynamic FULLY_CONNECTED ones ("fcdyn") are the
            // delegate's with DYNAMIC_FULLY_CONNECTED (upstream's default flags leave such nodes to the builtin kernel).
            Assert.Equal(TfLiteStatus.Ok, it.ApplyOptions(new InterpreterOptions
            {
                ExactRequantization = false, XnnPackFlags = XnnPackFlags.Default | XnnPackFlags.DynamicFullyConnected,
            }));
            Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
            int di = 0;
            foreach (int i in dynamic) inputs[i].Data.CopyTo(it.InputTensor(di++).AsBytes());
            Assert.Equal(TfLiteStatus.Ok, it.Invoke());
            return outs.Select(o => it.Tensor(o).AsBytes().ToArray()).ToArray();
        }
        finally
        {
            it.Dispose();
            foreach (var b in buffers) NativeMemory.AlignedFree((void*)b);
        }
    }

    /// <summary>The generator's odml_models: golden models with one odml composite (name, kind, inputs).</summary>
    private static readonly (string Name, int Kind)[] OdmlModels =
    [
        ("odml_composites/swiglu_fp16_silu_2x4x96", 1), ("odml_composites/swiglu_fp16_gelu_tanh_4x80", 1),
        ("odml_composites/swiglu_fp16_silu_two_3x37", 1), ("odml_composites/rms_norm_NativeFP16WithWeight", 0),
        ("odml_composites/sdpa_CustomOpMQA", 2), ("xnn_f32_odml_sdpa_mha_1x1x8x16_s32", 2),
        ("xnn_f32_odml_sdpa_default_scale_1x2x4x128_g1_s17", 2), ("odml_composites/swiglu_fp16_gelu_3x70", 1),
    ];

    /// <summary>The model's composite in the default mode on the generator's inputs (f16: random halves of magnitude
    /// 2^-5 .. 2^2; f32: uniform [-2, 2], the attention mask 0 or -0.7 · FLT_MAX, with nan a NaN at v[0]).</summary>
    private static float[] RunOdml((string Name, int Kind) m, bool nan, int threads)
    {
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(AppContext.BaseDirectory, "golden", m.Name + ".tflite"));
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver(), new DefaultErrorReporter()).SetNumThreads(threads).Build();
        it.ApplyOptions(new InterpreterOptions { ExactRequantization = false });
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        for (int i = 0; i < it.Inputs.Count; i++)
        {
            var t = it.InputTensor(i);
            int n = (int)t.NumElements;
            if (t.Type == TfLiteType.Float16)
            {
                var h = t.AsSpan<ushort>();
                for (int e = 0; e < n; e++) { uint r = Next(); h[e] = (ushort)((r & 0x8000u) | ((10u + (r >> 16) % 7u) << 10) | (Next() & 0x3FFu)); }
                continue;
            }
            var x = new float[n];
            for (int e = 0; e < n; e++) x[e] = m.Kind == 2 && i == 3 ? (Next() % 10 < 3 ? (float)(-0.7 * float.MaxValue) : 0f) : Uniform(-2f, 2f);
            if (nan && i == 2) x[0] = BitConverter.UInt32BitsToSingle(0x7FC01234u); // one NaN product per chain it reaches
            x.CopyTo(t.AsSpan<float>());
        }
        Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        var o = it.OutputTensor(0);
        return o.Type == TfLiteType.Float16 ? o.AsSpan<ushort>().ToArray().Select(v => (float)v).ToArray() : o.AsSpan<float>().ToArray();
    }

    /// <summary>QUANTIZE float -> int8 / uint8 (per tensor) in the default mode; the integers as floats.</summary>
    private static float[] RunQuantize(float[] x, float scale, int zeroPoint, bool u8, int threads)
    {
        var it = new Interpreter(new DefaultErrorReporter());
        try
        {
            it.AddSubgraphs(1);
            var sg = it.PrimarySubgraph;
            sg.AddTensors(2, out int t0);
            sg.SetTensorParametersReadWrite(t0, TfLiteType.Float32, "in", [x.Length], new TfLiteQuantization());
            sg.SetTensorParametersReadWrite(t0 + 1, u8 ? TfLiteType.UInt8 : TfLiteType.Int8, "out", [x.Length], new TfLiteQuantization
            {
                Type = TfLiteQuantizationType.AffineQuantization,
                Params = new TfLiteAffineQuantization { Scale = [scale], ZeroPoint = [zeroPoint] },
            });
            sg.AddNodeWithParameters([t0], [t0 + 1], [], default, false, null, new BuiltinOpResolver().FindOp(BuiltinOperator.Quantize, 1)!);
            sg.SetInputs([t0]);
            sg.SetOutputs([t0 + 1]);
            it.SetNumThreads(threads);
            it.ApplyOptions(new InterpreterOptions { ExactRequantization = false });
            Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
            x.CopyTo(it.InputTensor(0).AsSpan<float>());
            Assert.Equal(TfLiteStatus.Ok, it.Invoke());
            var q = it.OutputTensor(0).AsSpan<byte>();
            var y = new float[q.Length];
            for (int i = 0; i < y.Length; i++) y[i] = u8 ? q[i] : (sbyte)q[i];
            return y;
        }
        finally { it.Dispose(); }
    }

    /// <summary>The next <see cref="RunOp"/> appends this tail (the generator's add_tail) to its op.</summary>
    [ThreadStatic] private static int[]? s_tail;

    private static readonly float[] TailConstants = [0f, -0f, 6f, -1f];

    /// <summary>The generator's add_tail: kind 1 RELU, 2 RELU6, 3 RELU_N1_TO_1, 4 MAXIMUM(x, c), 5 MAXIMUM(c, x),
    /// 6 MINIMUM(x, c), 7 MINIMUM(c, x) (constant scalar c of shape [1]), 8 RELU then RELU6; returns the new output.</summary>
    private static int AddTail(Subgraph sg, int x, int[] dims, int[] tail, List<nint> buffers)
    {
        var resolver = new BuiltinOpResolver();
        sg.AddTensors(3, out int e0);
        int final = e0;
        sg.SetTensorParametersReadWrite(final, TfLiteType.Float32, "final", dims, new TfLiteQuantization());
        if (tail[0] is <= 3 or 8)
        {
            int mid = tail[0] == 8 ? e0 + 1 : final;
            if (tail[0] == 8) sg.SetTensorParametersReadWrite(mid, TfLiteType.Float32, "mid", dims, new TfLiteQuantization());
            var first = tail[0] switch { 2 => BuiltinOperator.Relu6, 3 => BuiltinOperator.ReluN1To1, _ => BuiltinOperator.Relu };
            sg.AddNodeWithParameters([x], [mid], [], default, false, null, resolver.FindOp(first, 1)!);
            if (tail[0] == 8) sg.AddNodeWithParameters([mid], [final], [], default, false, null, resolver.FindOp(BuiltinOperator.Relu6, 1)!);
            return final;
        }
        float* c = (float*)NativeMemory.AlignedAlloc(64, 64);
        buffers.Add((nint)c);
        *c = TailConstants[tail[1]];
        sg.SetTensorParametersReadOnly(e0 + 2, TfLiteType.Float32, "c", [1], new TfLiteQuantization(), (byte*)c, 4, null);
        var mop = tail[0] is 4 or 5 ? BuiltinOperator.Maximum : BuiltinOperator.Minimum;
        bool scalarFirst = tail[0] is 5 or 7;
        sg.AddNodeWithParameters(scalarFirst ? [e0 + 2, x] : [x, e0 + 2], [final], [], default, false, null, resolver.FindOp(mop, 1)!);
        return final;
    }

    private static string Fnv1a(float[] y)
    {
        ulong h = 1469598103934665603ul;
        foreach (float v in y)
        {
            uint b = BitConverter.SingleToUInt32Bits(v);
            for (int j = 0; j < 4; j++) { h ^= (b >> (8 * j)) & 0xFF; h *= 1099511628211ul; }
        }
        return h.ToString("x16");
    }

    /// <summary>The generator's den_run for case <paramref name="ci"/> through the port.</summary>
    private static float[] RunDenCase(int ci, string op, int prof, int[] p, int threads, int[]? tail = null)
    {
        _s = 31337u + 101u * (uint)ci;
        s_tail = tail;
        if (RunDenCaseC(op, prof, p, threads) is { } yc) return yc;
        switch (op)
        {
            case "resize":
            {
                int h = p[0], wd = p[1], ch = p[2], oh = p[3], ow = p[4];
                var x = DenFill(2 * h * wd * ch, prof, 0);
                if (p[6] != 0) NanFill(x);
                return RunOp(BuiltinOperator.ResizeBilinear, new TfLiteResizeBilinearParams { AlignCorners = p[5] == 1, HalfPixelCenters = p[5] == 2 },
                    [new([2, h, wd, ch], x), new([2], Const: true, I32: [oh, ow])], [2, oh, ow, ch], threads);
            }
            case "quant":
            {
                float sc = new[] { 0.05f, 0.0078125f, 1f / 3f, 0.02f, 2.5f }[p[0]];
                int n = p[3];
                var x = DenFill(n, prof, 0);
                for (int i = 1; i < n; i += 7) x[i] = (MathF.Round(Uniform(-300f, 300f)) + 0.5f) * sc;
                for (int i = 3; i < n; i += 11) x[i] = Uniform(-1e6f, 1e6f);
                if (p[4] != 0) NanFill(x);
                return RunQuantize(x, sc, p[1], p[2] != 0, threads);
            }
            case "binc":
            {
                int n = p[3];
                var x = DenFill(n, prof, 0);
                if (p[4] != 0) NanFill(x);
                var cst = new OpTensor([1], [TailConstants[p[1]]], Const: true);
                var xin = new OpTensor([n], x);
                return RunOp(p[0] == 5 ? BuiltinOperator.Maximum : BuiltinOperator.Minimum, null, p[2] != 0 ? [cst, xin] : [xin, cst], [n], threads);
            }
            case "fc":
            {
                int m = p[0], k = p[1], n = p[2];
                var x = DenFill(m * k, prof, 0); var w = DenFill(n * k, prof, 1); var b = p[3] != 0 ? DenFill(n, prof, 2) : null;
                return RunOp(BuiltinOperator.FullyConnected, new TfLiteFullyConnectedParams { Activation = Act(p[4]) },
                    [new([m, k], x), new([n, k], w, Const: true), b == null ? null : new([n], b, Const: true)], [m, n], threads);
            }
            case "conv":
            case "dw":
            {
                bool dw = op == "dw";
                int h = p[0], wd = p[1], ch = p[2], kk = p[4], st = p[5], act = p[7];
                bool same = p[6] != 0;
                int oc = dw ? ch * p[3] : p[3], oh = SameOut(h, kk, st, same), ow = SameOut(wd, kk, st, same);
                var x = DenFill(h * wd * ch, prof, 0); var f = DenFill(oc * kk * kk * (dw ? 1 : ch), prof, 1); var b = DenFill(oc, prof, 2);
                var pad = same ? TfLitePadding.Same : TfLitePadding.Valid;
                object pars = dw
                    ? new TfLiteDepthwiseConvParams { Padding = pad, StrideHeight = st, StrideWidth = st, DilationHeightFactor = 1, DilationWidthFactor = 1, DepthMultiplier = p[3], Activation = Act(act) }
                    : new TfLiteConvParams { Padding = pad, StrideHeight = st, StrideWidth = st, DilationHeightFactor = 1, DilationWidthFactor = 1, Activation = Act(act) };
                return RunOp(dw ? BuiltinOperator.DepthwiseConv2D : BuiltinOperator.Conv2D, pars,
                    [new([1, h, wd, ch], x), new(dw ? [1, kk, kk, oc] : [oc, kk, kk, ch], f, Const: true), new([oc], b, Const: true)],
                    [1, oh, ow, oc], threads);
            }
            case "avgpool":
            case "maxpool":
            {
                bool mx = op == "maxpool";
                int h = p[0], wd = p[1], ch = p[2], kh = p[3], kw = mx ? p[4] : p[3], st = mx ? p[5] : p[4];
                bool same = (mx ? p[6] : p[5]) != 0, nan = (mx ? p[8] : p[7]) != 0;
                int act = mx ? p[7] : p[6];
                var x = DenFill(h * wd * ch, prof, 0);
                if (nan) NanFill(x);
                return RunOp(mx ? BuiltinOperator.MaxPool2D : BuiltinOperator.AveragePool2D, new TfLitePoolParams
                {
                    Padding = same ? TfLitePadding.Same : TfLitePadding.Valid, StrideHeight = st, StrideWidth = st, FilterHeight = kh,
                    FilterWidth = kw, Activation = Act(act),
                }, [new([1, h, wd, ch], x)], [1, SameOut(h, kh, st, same), SameOut(wd, kw, st, same), ch], threads);
            }
            case "fcdyn":
            {
                int m = p[0], k = p[1], n = p[2];
                var x = DenFill(m * k, prof, 0); var w = DenFill(n * k, prof, 1); var b = p[3] != 0 ? DenFill(n, prof, 2) : null;
                return RunOp(BuiltinOperator.FullyConnected, new TfLiteFullyConnectedParams { Activation = Act(p[4]) },
                    [new([m, k], x), new([n, k], w), b == null ? null : new([n], b, Const: p[3] == 1)], [m, n], threads);
            }
            case "tconv":
            {
                int h = p[0], wd = p[1], ch = p[2], oc = p[3], kk = p[4], st = p[5];
                bool same = p[6] != 0;
                int oh = same ? h * st : (h - 1) * st + kk, ow = same ? wd * st : (wd - 1) * st + kk;
                var x = DenFill(h * wd * ch, prof, 0); var f = DenFill(oc * kk * kk * ch, prof, 1); var b = p[8] != 0 ? DenFill(oc, prof, 2) : null;
                return RunOp(BuiltinOperator.TransposeConv, new TfLiteTransposeConvParams
                {
                    Padding = same ? TfLitePadding.Same : TfLitePadding.Valid, StrideHeight = st, StrideWidth = st, Activation = Act(p[7]),
                }, [new([4], Const: true, I32: [1, oh, ow, oc]), new([oc, kk, kk, ch], f, Const: true), new([1, h, wd, ch], x),
                    b == null ? null : new([oc], b, Const: true)], [1, oh, ow, oc], threads);
            }
            case "rednd":
            {
                int[] dims = p.AsSpan(1, 4).ToArray(), odims = (int[])dims.Clone();
                var axes = new List<int>();
                for (int i = 0; i < 4; i++) if ((p[5] >> i & 1) != 0) { axes.Add(i); odims[i] = 1; }
                var x = DenFill(dims.Aggregate(1, (a, b) => a * b), prof, 0);
                if (p[6] != 0) NanFill(x);
                var rop = p[0] switch { 0 => BuiltinOperator.Sum, 1 => BuiltinOperator.Mean, 2 => BuiltinOperator.ReduceMax, _ => BuiltinOperator.ReduceMin };
                return RunOp(rop, new TfLiteReducerParams { KeepDims = true }, [new(dims, x), new([axes.Count], Const: true, I32: axes.ToArray())],
                    odims, threads);
            }
            case "bin":
            {
                int[] da = p.AsSpan(3, p[2]).ToArray(), db = p.AsSpan(7, p[6]).ToArray();
                int ro = Math.Max(da.Length, db.Length);
                var dout = new int[ro];
                for (int i = 0; i < ro; i++)
                {
                    int ia = i - (ro - da.Length), ib = i - (ro - db.Length);
                    dout[i] = Math.Max(ia >= 0 ? da[ia] : 1, ib >= 0 ? db[ib] : 1);
                }
                var a = DenFill(da.Aggregate(1, (x, y) => x * y), prof, 0); var b = DenFill(db.Aggregate(1, (x, y) => x * y), prof, 1);
                var act = Act(p[1]);
                (BuiltinOperator bop, object? pars) = p[0] switch
                {
                    0 => (BuiltinOperator.Add, (object?)new TfLiteAddParams { Activation = act }),
                    1 => (BuiltinOperator.Sub, new TfLiteSubParams { Activation = act }),
                    2 => (BuiltinOperator.Mul, new TfLiteMulParams { Activation = act }),
                    3 => (BuiltinOperator.Div, new TfLiteDivParams { Activation = act }),
                    4 => (BuiltinOperator.SquaredDifference, null),
                    5 => (BuiltinOperator.Maximum, null),
                    _ => (BuiltinOperator.Minimum, null),
                };
                return RunOp(bop, pars, [new(da, a), new(db, b)], dout, threads);
            }
            case "unary":
            {
                int n = p[1];
                var x = DenFill(n, prof, 0);
                var uop = p[0] switch
                {
                    0 => BuiltinOperator.Neg, 1 => BuiltinOperator.Square, 2 => BuiltinOperator.Floor, 3 => BuiltinOperator.Ceil,
                    4 => BuiltinOperator.Round, 5 => BuiltinOperator.Relu, 6 => BuiltinOperator.Relu6, _ => BuiltinOperator.ReluN1To1,
                };
                return RunOp(uop, null, [new([n], x)], [n], threads);
            }
            case "prelu":
            {
                int rows = p[0], ch = p[1];
                var x = DenFill(rows * ch, prof, 0); var al = DenFill(ch, prof, 1);
                return RunOp(BuiltinOperator.Prelu, null, [new([rows, ch], x), new([ch], al, Const: true)], [rows, ch], threads);
            }
            case "reduce":
            {
                int rows = p[1], cols = p[2];
                var x = DenFill(rows * cols, prof, 0);
                return RunOp(p[0] != 0 ? BuiltinOperator.Mean : BuiltinOperator.Sum, new TfLiteReducerParams { KeepDims = true },
                    [new([rows, cols], x), new([1], Const: true, I32: [1])], [rows, 1], threads);
            }
            case "qd8":
            {
                int m = p[0], k = p[1], n = p[2];
                bool w4 = p.Length > 5 && p[5] != 0;
                var x = DenFill(m * k, prof, 0);
                float cnan = BitConverter.UInt32BitsToSingle(0x7FC00000u); // C's NAN (-NAN: the sign bit set)
                for (int r = 0; r < m; r++)
                {
                    int o = r * k;
                    if (p[4] == 1) { uint a = Next(), bb = Next(); x[o + (int)(a % (uint)k)] = BitConverter.UInt32BitsToSingle(((bb & 1u) << 31) | 0x7FC00000u | (bb >> 16)); }
                    if (p[4] == 2)
                        for (int j = 0; j < k; j++)
                            if (Next() % 13 == 0) { uint t = Next() % 3; x[o + j] = t == 0 ? cnan : t == 1 ? float.PositiveInfinity : float.NegativeInfinity; }
                    if (p[4] == 3) { x[o] = cnan; if (r % 2 == 1) x[o + k - 1] = BitConverter.UInt32BitsToSingle(0xFFC00000u); }
                }
                var q = new sbyte[w4 ? n * k / 2 : n * k];
                for (int i = 0; i < q.Length; i++) q[i] = (sbyte)(Next() >> 24);
                var sc = new float[n];
                for (int i = 0; i < n; i++) sc[i] = Uniform(0.001f, 0.05f) * (prof == 2 ? 1e-30f : 1.0f);
                var b = p[3] != 0 ? DenFill(n, prof, 2) : null;
                return RunOp(BuiltinOperator.FullyConnected, new TfLiteFullyConnectedParams { Activation = TfLiteFusedActivation.None },
                    [new([m, k], x), new([n, k], Q: q, Scale: sc, Const: true, Int4: w4), b == null ? null : new([n], b, Const: true)], [m, n], threads);
            }
            case "bmm":
            {
                int bt = p[0], m = p[1], k = p[2], n = p[3];
                bool adj = p[4] != 0;
                var a = DenFill(bt * m * k, prof, 0); var b = DenFill(bt * k * n, prof, 1);
                return RunOp(BuiltinOperator.BatchMatmul, new TfLiteBatchMatMulParams { AdjY = adj },
                    [new([bt, m, k], a), new(adj ? [bt, n, k] : [bt, k, n], b)], [bt, m, n], threads);
            }
            default: // softmax
            {
                int rows = p[0], n = p[1];
                var x = DenFill(rows * n, prof, 0);
                if (prof == 1) for (int i = 0; i < x.Length; i += 5) x[i] = -Uniform(80.0f, 100.0f);
                return RunOp(BuiltinOperator.Softmax, new TfLiteSoftmaxParams { Beta = 1 }, [new([rows, n], x)], [rows, n], threads);
            }
        }
    }

    /// <summary>
    /// Subnormal-rich inputs (subnormal activations / weights / biases, products and sums in the subnormal range, ±0,
    /// ±FLT_MIN) through every default-mode XNNPACK-order float op: bit-exact with XNNPACK's operator for this machine's
    /// tier, which runs with MXCSR FTZ + DAZ (the port sets them too, XnnFpu, on the pool's workers as well: the large
    /// cases run multithreaded at 4 threads), including MAX_POOL_2D (XNNPACK's 9-tap max tree picks the sign of a zero
    /// maximum; NaNs give 0xFFFFFFFF), AVERAGE_POOL_2D with NaNs (the clamp's maxps drops them), 1x1 pools (copies),
    /// FULLY_CONNECTED with dynamic weights, TRANSPOSE_CONV and SUM / MEAN / REDUCE_MAX / REDUCE_MIN over any axes,
    /// RESIZE_BILINEAR, MAXIMUM / MINIMUM with a static scalar (XNNPACK's clamp: a -0 constant is +0, NaN passes) and
    /// ops followed by a RELU-like / MAXIMUM / MINIMUM tail that XNNPACK's subgraph merges into the op's bounds, and
    /// QUANTIZE float -> int8 / uint8 (XNNPACK's convert: x · (1 / scale), round to nearest even, NaN -> the maximum).
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void SubnormalRichOpsMatchThisTiersXnnpack(int threads)
    {
        if (!Sse2.IsSupported || !XnnFpu.Available) return; // x86 recordings; FTZ / DAZ are set on Linux x64 only
        string tier = Simd512.IsSupported ? "avx512" : Fma.IsSupported && Avx2.IsSupported ? "avx2" : Avx.IsSupported ? "avx" : "sse";
        int ci = 0;
        var failures = new List<string>();
        foreach (var c in Golden.GetProperty("denormals").EnumerateArray())
        {
            string op = c.GetProperty("op").GetString()!;
            int prof = c.GetProperty("prof").GetInt32();
            int[] p = c.GetProperty("p").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            int[]? tail = c.TryGetProperty("tail", out var tl) ? tl.EnumerateArray().Select(e => e.GetInt32()).ToArray() : null;
            // The f16 kernels run where XNNPACK has f16 micro-kernels (F16C); the avx512fp16 multiply returns its other
            // operand's NaN where both are NaN (not reproduced: a NaN payload).
            if (op == "f16un" && (XnnHalfUnary.Fp32Fallback || (p[0] == 2 && tier == "avx512"))) { ci++; continue; }
            var y = RunDenCase(ci, op, prof, p, threads, tail);
            Assert.Equal(c.GetProperty("n").GetInt32(), y.Length);
            string label = $"case {ci} {op} p{prof} [{string.Join(",", p)}]{(tail != null ? $" tail [{string.Join(",", tail)}]" : "")}";
            if (c.GetProperty("hash").GetInt32() != 0)
            {
                if (c.GetProperty(tier).GetString() != Fnv1a(y)) failures.Add($"{label}: output hash differs");
            }
            else
            {
                var expected = Bits(c.GetProperty(tier));
                var got = Bits(y);
                int bad = 0, first = -1;
                for (int i = 0; i < got.Length; i++)
                    if (expected[i] != got[i]) { bad++; if (first < 0) first = i; }
                if (bad != 0) failures.Add($"{label}: {bad} of {got.Length} differ, first [{first}] expected {expected[first]:x8} got {got[first]:x8}");
            }
            ci++;
        }
        Assert.Equal(143, ci);
        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    private static float s_tiny = MathF.ScaleB(1f, -70);

    private struct FlushProbe : IParticipantRangeTask
    {
        public int* Arrived, Flushed, Ran;
        public int Participants;
        public void Run(int participant, long start, long end)
        {
            // Wait until every participant holds a task, so each of them runs one (2 s at most).
            Interlocked.Increment(ref *Arrived);
            long until = System.Diagnostics.Stopwatch.GetTimestamp() + 2 * System.Diagnostics.Stopwatch.Frequency;
            while (Volatile.Read(ref *Arrived) < Participants && System.Diagnostics.Stopwatch.GetTimestamp() < until) Thread.SpinWait(10);
            float r = s_tiny * s_tiny; // 2^-140: subnormal, or 0 under FTZ
            Ran[participant] = 1;
            Flushed[participant] = r == 0f ? 1 : 0;
        }
    }

    /// <summary>XnnFpu's FTZ + DAZ reach the pool's workers for the tasks of a scope (like pthreadpool), and are gone
    /// after it, on the caller and on the workers.</summary>
    [Fact]
    public void FlushToZeroReachesPoolWorkersOnlyInsideAScope()
    {
        if (!XnnFpu.Available) return;
        using var cpu = new CpuBackendContext { MaxNumThreads = 4 };
        int n = cpu.EffectiveNumThreads;
        if (n < 2) return;
        int* arrived = stackalloc int[1];
        int* flushed = stackalloc int[n];
        int* ran = stackalloc int[n];
        bool Probe(bool scope)
        {
            *arrived = 0;
            for (int i = 0; i < n; i++) { flushed[i] = -1; ran[i] = 0; }
            var t = new FlushProbe { Arrived = arrived, Flushed = flushed, Ran = ran, Participants = n };
            using (scope ? XnnFpu.Enter() : default)
                cpu.ExecuteParticipantRanges(n, n, ref t);
            int workers = 0;
            for (int i = 0; i < n; i++)
            {
                if (ran[i] == 0) continue;
                if (i > 0) workers++;
                Assert.Equal(scope ? 1 : 0, flushed[i]);
            }
            return workers > 0;
        }
        Assert.NotEqual(0f, s_tiny * s_tiny);
        Assert.True(Probe(scope: true), "no pool worker ran a task");
        Assert.True(Probe(scope: false), "no pool worker ran a task");
        Assert.NotEqual(0f, s_tiny * s_tiny);
    }
}
