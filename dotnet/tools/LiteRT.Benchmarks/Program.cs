// BenchmarkDotNet micro-benchmarks for the CPU kernels (complements tools/LiteRT.BenchmarkModel, which
// measures whole models the way upstream's benchmark_model does).
//
//   dotnet run -c Release --project dotnet/tools/LiteRT.Benchmarks -- --filter '*'
//   dotnet run -c Release --project dotnet/tools/LiteRT.Benchmarks -- --filter '*Gemm*' --job short --inProcess
using System.Runtime.InteropServices;
using BenchmarkDotNet.Attributes;
using BenchmarkDotNet.Configs;
using BenchmarkDotNet.Jobs;
using BenchmarkDotNet.Running;
using BenchmarkDotNet.Toolchains.InProcess.Emit;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using LiteRT.Runtime.Kernels.Ops;

// BenchmarkDotNet 0.15 does not recognize .NET 11 runtimes for out-of-process jobs, so jobs run in process.
var config = DefaultConfig.Instance.AddJob(Job.Default.WithToolchain(InProcessEmitToolchain.Instance).AsDefault());
BenchmarkSwitcher.FromAssembly(typeof(FloatGemmBench).Assembly).Run(args, config);

/// <summary>Float GEMM (packed weights): C[M,N] = A[M,K] · W[N,K]ᵀ + bias, single thread.</summary>
[MemoryDiagnoser]
public unsafe class FloatGemmBench
{
    [Params("196x32x288", "3136x24x16", "128x1024x256", "210x4x54", "1x1000x1280")]
    public string Shape { get; set; } = "";

    private int _m, _n, _k;
    private float* _a, _c, _bias;
    private readonly PackedMatrix _w = new();

    [GlobalSetup]
    public void Setup()
    {
        var d = Shape.Split('x').Select(int.Parse).ToArray();
        (_m, _n, _k) = (d[0], d[1], d[2]);
        var rng = new Random(1);
        _a = Alloc(_m * _k, rng);
        _c = Alloc(_m * _n, null);
        _bias = Alloc(_n, rng);
        float* w = Alloc(_n * _k, rng);
        _w.PackRowMajorNK(w, _n, _k, _k);
        NativeMemory.AlignedFree(w);
    }

    [Benchmark]
    public void Run() => Gemm.Run(_m, _n, _k, _a, _k, _w, _c, _n, _bias, float.MinValue, float.MaxValue, null);

    [GlobalCleanup]
    public void Cleanup()
    {
        NativeMemory.AlignedFree(_a);
        NativeMemory.AlignedFree(_c);
        NativeMemory.AlignedFree(_bias);
        _w.Dispose();
    }

    internal static float* Alloc(int n, Random? rng)
    {
        var p = (float*)NativeMemory.AlignedAlloc((nuint)(Math.Max(n, 1) * 4), 64);
        for (int i = 0; i < n; i++) p[i] = rng == null ? 0 : (float)(rng.NextDouble() * 2 - 1);
        return p;
    }
}

/// <summary>Int8 GEMM (int8 x int8 -> int32 -> requantized int8, per-channel), single thread; tile per CPU tier.</summary>
[MemoryDiagnoser]
public unsafe class Int8GemmBench
{
    [Params("196x32x288", "3136x24x16", "128x1024x256", "1x1000x1280")]
    public string Shape { get; set; } = "";

    private int _m, _n, _kp;
    private byte* _a;
    private sbyte* _c;
    private int* _eb, _mult, _shift, _ls, _rs;
    private readonly PackedInt8Matrix _w = new();

    [GlobalSetup]
    public void Setup()
    {
        var d = Shape.Split('x').Select(int.Parse).ToArray();
        (_m, _n) = (d[0], d[1]);
        int k = d[2];
        var rng = new Random(2);
        var w = new sbyte[_n * k];
        for (int i = 0; i < w.Length; i++) w[i] = (sbyte)rng.Next(-127, 128);
        fixed (sbyte* pw = w) _w.Pack(pw, _n, k, k);
        _kp = _w.Kp;
        _a = (byte*)NativeMemory.AlignedAlloc((nuint)(_m * _kp), 64);
        for (int i = 0; i < _m * _kp; i++) _a[i] = (byte)rng.Next(256);
        _c = (sbyte*)NativeMemory.AlignedAlloc((nuint)(_m * _n), 64);
        _eb = Ints(_n, 0); _mult = Ints(_n, 1 << 30); _shift = Ints(_n, -8); _ls = Ints(_n, 0); _rs = Ints(_n, 8);
    }

    private static int* Ints(int n, int v)
    {
        var p = (int*)NativeMemory.AlignedAlloc((nuint)(n * 4), 64);
        for (int i = 0; i < n; i++) p[i] = v;
        return p;
    }

    [Benchmark]
    public void Run()
    {
        var stage = new Int8OutputStage
        {
            EffectiveBias = _eb, Multiplier = _mult, Shift = _shift, LeftShift = _ls, RightShift = _rs,
            OutputOffset = 0, ActMin = -128, ActMax = 127,
        };
        GemmInt8.Run(_m, _n, _a, _kp, _w, in stage, _c, _n, null);
    }
}

/// <summary>Exact int16 x int8 dot product (16x8 quantized FULLY_CONNECTED / CONV_2D inner loop).</summary>
public unsafe class Int16DotBench
{
    [Params(27, 256, 4096)]
    public int N { get; set; }

    private short* _x;
    private sbyte* _f;

    [GlobalSetup]
    public void Setup()
    {
        var rng = new Random(3);
        _x = (short*)NativeMemory.AlignedAlloc((nuint)(N * 2), 64);
        _f = (sbyte*)NativeMemory.AlignedAlloc((nuint)N, 64);
        for (int i = 0; i < N; i++) { _x[i] = (short)rng.Next(short.MinValue, short.MaxValue); _f[i] = (sbyte)rng.Next(-128, 128); }
    }

    [Benchmark]
    public long Dot() => SubByteDot.DotI16I8(_x, _f, N);
}

/// <summary>One Invoke of a golden model (tests/golden), single thread: per-kernel cost on small graphs.</summary>
[MemoryDiagnoser]
public class GoldenModelBench
{
    [Params("conv2d_5x5_same_stride2", "depthwise_conv2d", "e2e_cnn", "e2e_attention", "q_e2e_cnn", "q_e2e_mobilenet_v2", "q_e2e_attention",
        "e2e_decoder", "e2e_lstm", "hybrid_fc", "q_softmax", "transpose_conv")]
    public string Model { get; set; } = "";

    private FlatBufferModel? _fb;
    private Interpreter? _it;

    [GlobalSetup]
    public void Setup()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "golden", Model + ".tflite");
        _fb = FlatBufferModel.BuildFromFile(path);
        _it = new InterpreterBuilder(_fb, new BuiltinOpResolver()).SetNumThreads(1).Build();
        if (_it.AllocateTensors() != TfLiteStatus.Ok) throw new InvalidOperationException("AllocateTensors failed");
        foreach (int i in _it.Inputs)
        {
            var t = _it.Tensor(i);
            var bytes = t.AsBytes();
            if (t.Type == TfLiteType.Float32) t.AsSpan<float>().Fill(0.25f);
            else if (t.Type == TfLiteType.Int32) t.AsSpan<int>().Fill(1);
            else bytes.Fill(3);
        }
    }

    [Benchmark]
    public TfLiteStatus Invoke() => _it!.Invoke();

    [GlobalCleanup]
    public void Cleanup()
    {
        _it?.Dispose();
        _fb?.Dispose();
    }
}
