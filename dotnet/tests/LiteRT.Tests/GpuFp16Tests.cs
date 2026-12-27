// GPU delegate precisions (port of tflite/delegates/gpu CalculationsPrecision F32 / F32_F16 / F16): the precision
// selection of cl/api.cc GetPrecision, the float golden models in the half precisions on an OpenCL device with
// cl_khr_fp16, and ports of upstream's per-precision task tests (common/tasks/*_test_util.cc, their eps).
// Half-precision rows skip, with the reason, when no OpenCL device reports cl_khr_fp16 (pocl does not).
using LiteRT.Gpu;
using LiteRT.Gpu.Cl;
using LiteRT.Gpu.Common;
using LiteRT.Gpu.Tasks;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using Xunit;
using Xunit.Abstractions;
using Xunit.Sdk;
using System.Reflection;

namespace LiteRT.Tests;

/// <summary>The OpenCL devices the precision tests run on.</summary>
internal static class GpuDevices
{
    public const string NoFp16 = "No OpenCL device with cl_khr_fp16 (pocl lacks it; Intel's OpenCL CPU runtime and most GPUs report it).";

    public static bool HasFp16(GpuInfo i) => i.SupportsFp16;

    private static readonly Lazy<string?> Fp16Name = new(() =>
    {
        using var e = GpuEnvironment.TryCreate(allowNonGpu: true, accept: HasFp16);
        return e?.Device.Info.Name;
    });

    /// <summary>Name of the first device with cl_khr_fp16, or null.</summary>
    public static string? Fp16Device => Fp16Name.Value;

    /// <summary>A device for <paramref name="p"/>: any device for F32, one with cl_khr_fp16 otherwise (null when none).</summary>
    public static GpuEnvironment? For(CalculationsPrecision p) =>
        GpuEnvironment.TryCreate(allowNonGpu: true, accept: p == CalculationsPrecision.F32 ? null : HasFp16);
}

/// <summary>A fact that needs an OpenCL device with cl_khr_fp16 (skipped with the reason otherwise).</summary>
public sealed class Fp16DeviceFactAttribute : FactAttribute
{
    public Fp16DeviceFactAttribute()
    {
        if (GpuDevices.Fp16Device == null) Skip = GpuDevices.NoFp16;
    }
}

/// <summary>One theory row per precision; the half-precision rows skip without an fp16 device.</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = true)]
public sealed class PrecisionDataAttribute : DataAttribute
{
    private readonly CalculationsPrecision _p;

    public PrecisionDataAttribute(CalculationsPrecision p)
    {
        _p = p;
        if (p != CalculationsPrecision.F32 && GpuDevices.Fp16Device == null) Skip = GpuDevices.NoFp16;
    }

    public override IEnumerable<object[]> GetData(MethodInfo testMethod) => [[_p]];
}

public class GpuPrecisionTests(ITestOutputHelper output)
{
    private static GpuInfo Info(bool fp16) => new("dev", "vendor", "OpenCL 3.0", "OpenCL C 1.2", fp16 ? "cl_khr_icd cl_khr_fp16" : "cl_khr_icd",
        true, 1, 256, [256, 256, 256], 1 << 30, 1 << 16, 1 << 28);

    /// <summary>
    /// cl/api.cc GetPrecision after ResolveAutoPriority: MAX_PRECISION first -> F32, second -> F32_F16, third or
    /// absent -> F16; without cl_khr_fp16 everything is raised to F32. delegate.cc: is_precision_loss_allowed 0 / 1
    /// overrides the priorities with MAX_PRECISION / MIN_LATENCY first.
    /// </summary>
    [Fact]
    public void PrecisionFollowsPrioritiesAndDevice()
    {
        var mp = GpuInferencePriority.MaxPrecision;
        var ml = GpuInferencePriority.MinLatency;
        var mm = GpuInferencePriority.MinMemoryUsage;
        var auto = GpuInferencePriority.Auto;
        (GpuInferencePriority, GpuInferencePriority, GpuInferencePriority, CalculationsPrecision)[] cases =
        [
            (mp, auto, auto, CalculationsPrecision.F32),
            (ml, auto, auto, CalculationsPrecision.F16), // resolved to MIN_LATENCY, MIN_MEMORY_USAGE, MAX_PRECISION
            (mm, auto, auto, CalculationsPrecision.F32_F16), // MIN_MEMORY_USAGE, MAX_PRECISION, MIN_LATENCY
            (ml, mp, auto, CalculationsPrecision.F32_F16),
            (ml, mm, auto, CalculationsPrecision.F16),
            (ml, mm, mp, CalculationsPrecision.F16),
        ];
        foreach (var (p1, p2, p3, expected) in cases)
        {
            var o = new GpuDelegateOptions { InferencePriority1 = p1, InferencePriority2 = p2, InferencePriority3 = p3 };
            Assert.Equal(expected, o.PrecisionFor(Info(fp16: true)));
            Assert.Equal(CalculationsPrecision.F32, o.PrecisionFor(Info(fp16: false)));
        }
        Assert.Equal(CalculationsPrecision.F32, new GpuDelegateOptions().PrecisionFor(Info(true)));
        Assert.Equal(CalculationsPrecision.F32, new GpuDelegateOptions { IsPrecisionLossAllowed = 0, InferencePriority1 = ml }.PrecisionFor(Info(true)));
        Assert.Equal(CalculationsPrecision.F16, new GpuDelegateOptions { IsPrecisionLossAllowed = 1 }.PrecisionFor(Info(true)));
        Assert.Equal(CalculationsPrecision.F32, new GpuDelegateOptions { IsPrecisionLossAllowed = 1 }.PrecisionFor(Info(false)));
        // IsValid: priority1 AUTO, or a repeated priority, is refused.
        Assert.Throws<GpuDelegateException>(() => new GpuDelegateOptions { InferencePriority1 = auto }.PrecisionFor(Info(true)));
        Assert.Throws<GpuDelegateException>(() => new GpuDelegateOptions { InferencePriority2 = mp }.PrecisionFor(Info(true)));
    }

    /// <summary>LiteRT's GpuOptions precision through the CompiledModel mapping (see CompiledModel.GpuDelegateOptionsFor).</summary>
    [Fact]
    public void LiteRtPrecisionOptionsMapToDelegatePrecisions()
    {
        CalculationsPrecision P(GpuOptions.PrecisionType t, bool fp16) =>
            CompiledModel.GpuDelegateOptionsFor(new GpuOptions { Precision = t }).PrecisionFor(Info(fp16));
        Assert.Equal(CalculationsPrecision.F32, P(GpuOptions.PrecisionType.Default, true));
        Assert.Equal(CalculationsPrecision.F32, P(GpuOptions.PrecisionType.Fp32, true));
        Assert.Equal(CalculationsPrecision.F16, P(GpuOptions.PrecisionType.Fp16, true));
        Assert.Equal(CalculationsPrecision.F32_F16, P(GpuOptions.PrecisionType.Fp16WithFp32Accum, true));
        Assert.Equal(CalculationsPrecision.F32, P(GpuOptions.PrecisionType.Fp16, false));
        Assert.Equal(CalculationsPrecision.F32, P(GpuOptions.PrecisionType.Fp16WithFp32Accum, false));
    }

    /// <summary>
    /// Every float golden model in the half precisions against the CPU kernels (float32) on the same half-rounded
    /// inputs (models with inputs beyond the half range are left out): max |gpu - cpu| / max(1, max |cpu|) per output
    /// within 1e-2 (F32_F16: upstream's half-precision eps for O(1) values in its elementwise / reduce / resize tests)
    /// or 2e-2 (F16, whose sums accumulate in half: upstream's FullyConnectedExtraLarge allows 39 on 2481, 1.6e-2).
    /// Two GPU runs must agree bit for bit.
    /// </summary>
    [Theory, PrecisionData(CalculationsPrecision.F32_F16), PrecisionData(CalculationsPrecision.F16)]
    public void FloatGoldenModelsMatchTheCpuInHalfPrecision(CalculationsPrecision p)
    {
        double tol = p == CalculationsPrecision.F16 ? 2e-2 : 1e-2;
        int delegated = 0;
        double worst = 0;
        var failures = new List<string>();
        foreach (var c in GpuDelegateTests.FloatGoldens())
        {
            string name = (string)c[0];
            try
            {
                var r = Fp16Golden.Run(name, p);
                if (r.Delegated == 0) continue;
                delegated++;
                worst = Math.Max(worst, r.MaxScaled);
                output.WriteLine($"{name}: {r.Delegated} nodes, {r.Compared} values, max abs {r.MaxAbs:G3}, scaled {r.MaxScaled:G3}");
                if (!(r.MaxScaled <= tol)) failures.Add($"{name}: scaled error {r.MaxScaled:G3}");
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                failures.Add($"{name}: {e.Message.Split('\n')[0]}");
            }
        }
        output.WriteLine($"{p} on {GpuDevices.Fp16Device}: {delegated} models, worst scaled error {worst:G3}");
        Assert.True(failures.Count == 0, string.Join("\n", failures));
        Assert.True(delegated > 100);
    }

    /// <summary>Real networks of LITERT_EXTRA_GOLDEN_DIR (f_*), when set, in the half precisions (same check).</summary>
    [Theory, PrecisionData(CalculationsPrecision.F32_F16), PrecisionData(CalculationsPrecision.F16)]
    public void ExtraFloatModelsMatchTheCpuInHalfPrecision(CalculationsPrecision p)
    {
        if (GoldenTests.ExtraDir is not { } dir) return;
        double tol = p == CalculationsPrecision.F16 ? 2e-2 : 1e-2;
        foreach (var f in Directory.GetFiles(dir, "f_*.tflite").Order())
        {
            string name = Path.GetFileNameWithoutExtension(f);
            var r = Fp16Golden.Run(name, p, dir);
            output.WriteLine($"{name}: {r.Delegated} nodes, max abs {r.MaxAbs:G3}, scaled {r.MaxScaled:G3}");
            Assert.True(r.MaxScaled <= tol, $"{name}: {r.MaxScaled:G3}");
        }
    }
}

/// <summary>The CompiledModel GPU accelerator with LiteRT's precision options, on the environment's default device.</summary>
public class GpuAcceleratorPrecisionTests
{
    /// <summary>
    /// Fp16 / Fp16WithFp32Accum run F16 / F32_F16 where the environment's device has cl_khr_fp16 and fall back to F32
    /// elsewhere (pocl); outputs match upstream within the half-precision tolerance (scaled 2e-2).
    /// </summary>
    [Theory]
    [InlineData(GpuOptions.PrecisionType.Fp16, "e2e_cnn")]
    [InlineData(GpuOptions.PrecisionType.Fp16WithFp32Accum, "e2e_cnn")]
    [InlineData(GpuOptions.PrecisionType.Fp16, "e2e_attention")]
    [InlineData(GpuOptions.PrecisionType.Fp16WithFp32Accum, "e2e_attention")]
    public void PrecisionFollowsTheOptionsAndTheDevice(GpuOptions.PrecisionType precision, string name)
    {
        if (GpuClTests.Env() is not { } probe) return;
        probe.Dispose();
        var o = Options.Create();
        o.HardwareAccelerators = HardwareAccelerator.Gpu | HardwareAccelerator.Cpu;
        o.Gpu.AllowNonGpuDevices = true;
        o.Gpu.Precision = precision;
        var io = Npz.Load(Path.Combine(GoldenTests.GoldenDir, name + ".npz"));
        using var env = LiteRT.Environment.Create();
        using var model = Model.CreateFromFile(Path.Combine(GoldenTests.GoldenDir, name + ".tflite"));
        using var compiled = CompiledModel.Create(env, model, o);
        Assert.True(compiled.IsGpuAccelerated);
        bool fp16 = env.GetGpuEnvironment().Device.Info.SupportsFp16;
        var expectedPrecision = !fp16 ? CalculationsPrecision.F32
            : precision == GpuOptions.PrecisionType.Fp16 ? CalculationsPrecision.F16 : CalculationsPrecision.F32_F16;
        Assert.Equal(expectedPrecision, compiled.GpuPrecision);
        var inputs = compiled.CreateInputBuffers();
        var outputs = compiled.CreateOutputBuffers();
        Assert.Single(inputs);
        Assert.Single(outputs);
        inputs[0].Write<byte>(io["input_0"].Data);
        compiled.Run(inputs, outputs);
        var expected = io["output_0"].AsFloat();
        var actual = outputs[0].ToArray<float>();
        float scale = MathF.Max(1, expected.Max(MathF.Abs));
        for (int k = 0; k < expected.Length; k++)
            Assert.True(MathF.Abs(expected[k] - actual[k]) <= 2e-2f * scale, $"[{k}]: {actual[k]} vs {expected[k]}");
    }
}

/// <summary>
/// Runs a float golden model with the GPU delegate in a precision and compares it with the CPU kernels (float32) run
/// on the same inputs rounded to half, which is what the GPU's input conversion stores; elements whose reference is
/// not finite or exceeds the half range (65504) are not compared.
/// </summary>
internal static class Fp16Golden
{
    public sealed record Result(int Delegated, double MaxAbs, double MaxScaled, int Compared, float[][] Outputs);

    public static GpuDelegateOptions Options(CalculationsPrecision p) => new()
    {
        AllowNonGpuDevices = true,
        DeviceFilter = p == CalculationsPrecision.F32 ? null : GpuDevices.HasFp16,
        InferencePriority1 = p == CalculationsPrecision.F32 ? GpuInferencePriority.MaxPrecision : GpuInferencePriority.MinLatency,
        InferencePriority2 = p == CalculationsPrecision.F32_F16 ? GpuInferencePriority.MaxPrecision : GpuInferencePriority.Auto,
    };

    private static void SetInputs(Interpreter it, Dictionary<string, NpyArray> io)
    {
        for (int i = 0; i < it.Inputs.Count; i++)
        {
            var t = it.InputTensor(i);
            if (!io.TryGetValue($"input_{i}", out var arr) || t.Bytes != arr.Data.LongLength) continue;
            arr.Data.CopyTo(t.AsBytes());
            if (t.Type != TfLiteType.Float32) continue;
            var f = t.AsSpan<float>();
            for (int k = 0; k < f.Length; k++) f[k] = (float)(Half)f[k];
        }
    }

    private static int Invokes(Dictionary<string, NpyArray> io) => io.TryGetValue("invokes", out var inv) ? BitConverter.ToInt32(inv.Data, 0) : 1;

    /// <summary>The float32 outputs of the model on the CPU (null entries for other output types).</summary>
    private static float[]?[] Cpu(FlatBufferModel model, Dictionary<string, NpyArray> io)
    {
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).Build();
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        SetInputs(it, io);
        for (int k = 0; k < Invokes(io); k++) Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        var r = new float[]?[it.Outputs.Count];
        for (int o = 0; o < r.Length; o++) r[o] = it.OutputTensor(o).Type == TfLiteType.Float32 ? it.OutputTensor(o).AsSpan<float>().ToArray() : null;
        return r;
    }

    /// <summary>The model's outputs with the GPU delegate (null when nothing is delegated).</summary>
    private static (int Delegated, float[]?[] Outputs)? Gpu(FlatBufferModel model, Dictionary<string, NpyArray> io, CalculationsPrecision p)
    {
        using var gpu = new GpuDelegate(Options(p));
        var errors = new DefaultErrorReporter();
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver(), errors).Build();
        var status = it.ModifyGraphWithDelegate(gpu);
        GpuDelegateTests.AssertNoBuildFailure(errors);
        if (status != TfLiteStatus.Ok || gpu.DelegatedNodes.Count == 0) return null;
        Assert.Equal(p, gpu.Precision);
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        SetInputs(it, io);
        for (int k = 0; k < Invokes(io); k++) Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        var r = new float[]?[it.Outputs.Count];
        for (int o = 0; o < r.Length; o++) r[o] = it.OutputTensor(o).Type == TfLiteType.Float32 ? it.OutputTensor(o).AsSpan<float>().ToArray() : null;
        return (gpu.DelegatedNodes.Count, r);
    }

    /// <summary>
    /// Runs the model on the CPU and twice with the GPU delegate (separate delegates, so programs are built twice):
    /// the two GPU runs must agree bit for bit. Errors: max |gpu - cpu| and that over max(1, max |cpu|) per output.
    /// </summary>
    public static Result Run(string name, CalculationsPrecision p, string? dir = null)
    {
        dir ??= GoldenTests.GoldenDir;
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(dir, name + ".tflite"));
        var io = Npz.Load(Path.Combine(dir, name + ".npz"));
        // Inputs beyond the half range become infinities on the GPU, where the CPU reference may stay finite (it is
        // fed the rounded input too, but e.g. XNNPACK's AVX2 log of +inf is finite): such models are not compared.
        foreach (var (k, a) in io)
            if (k.StartsWith("input_", StringComparison.Ordinal) && a.Kind == 'f' && a.ElementSize == 4 && a.AsFloat().Any(v => float.IsFinite(v) && MathF.Abs(v) > 65504))
                return new Result(0, 0, 0, 0, []);
        var first = Gpu(model, io, p);
        if (first is not { } g) return new Result(0, 0, 0, 0, []);
        var second = Gpu(model, io, p)!.Value;
        var cpu = Cpu(model, io);
        double maxAbs = 0, maxScaled = 0;
        int compared = 0;
        for (int o = 0; o < cpu.Length; o++)
        {
            if (cpu[o] is not { } expected || g.Outputs[o] is not { } actual) continue;
            Assert.True(actual.AsSpan().SequenceEqual(second.Outputs[o]), $"{name} output {o}: two GPU runs differ");
            double scale = 1;
            foreach (var e in expected) if (float.IsFinite(e) && MathF.Abs(e) <= 65504) scale = Math.Max(scale, Math.Abs(e));
            for (int k = 0; k < expected.Length; k++)
            {
                if (!float.IsFinite(expected[k]) || MathF.Abs(expected[k]) > 65504) continue;
                compared++;
                double d = Math.Abs((double)expected[k] - actual[k]);
                if (double.IsNaN(d)) d = double.PositiveInfinity;
                maxAbs = Math.Max(maxAbs, d);
                maxScaled = Math.Max(maxScaled, d / scale);
            }
        }
        return new Result(g.Delegated, maxAbs, maxScaled, compared, [.. g.Outputs.Where(x => x != null).Select(x => x!)]);
    }
}

/// <summary>
/// Ports of upstream's task tests (tflite/delegates/gpu/common/tasks/*_test_util.cc) for the port's tasks, run in each
/// precision with upstream's eps (PointWiseNear: |expected - actual| &lt;= eps). F32 rows run on any OpenCL device, the
/// half rows on one with cl_khr_fp16.
/// </summary>
public class GpuTaskPrecisionTests
{
    private const CalculationsPrecision F32 = CalculationsPrecision.F32, F32F16 = CalculationsPrecision.F32_F16, F16 = CalculationsPrecision.F16;

    /// <summary>
    /// Port of ExecuteGPUOperation: one node of <paramref name="type"/> over runtime inputs, outputs read back as
    /// BHWC floats; null without an OpenCL device (F32 rows on machines without OpenCL). <paramref name="integer"/>
    /// marks values (inputs then outputs, by position) holding integers (int32 tensors upstream).
    /// </summary>
    internal static float[][]? Exec(CalculationsPrecision p, OperationType type, object? attr, (BHWC Shape, float[] Data)[] inputs,
        BHWC[] outputs, int[]? integer = null)
    {
        using var env = GpuDevices.For(p);
        if (env == null) return null;
        var g = new GraphFloat32();
        var node = g.NewNode(type, attr);
        var map = new Dictionary<int, Value>();
        var tensors = new Dictionary<int, float[]>();
        for (int i = 0; i < inputs.Length; i++)
        {
            Assert.Equal(inputs[i].Shape.DimensionsProduct, inputs[i].Data.Length);
            var v = g.NewValue(inputs[i].Shape, i);
            GraphFloat32.AddConsumer(node, v);
            map[i] = v;
            tensors[i] = inputs[i].Data;
        }
        var outIdx = new int[outputs.Length];
        for (int o = 0; o < outputs.Length; o++)
        {
            int t = inputs.Length + o;
            var v = g.NewValue(outputs[o], t);
            GraphFloat32.SetProducer(node, v);
            map[t] = v;
            tensors[t] = new float[outputs[o].DimensionsProduct];
            outIdx[o] = t;
        }
        foreach (int i in integer ?? []) map[i].IntegerValues = true;
        using var ctx = new InferenceContext(env, g, map, outIdx, p);
        ctx.Run(tensors);
        return [.. outIdx.Select(t => tensors[t])];
    }

    private static float[]? Exec1(CalculationsPrecision p, OperationType type, object? attr, BHWC inShape, float[] input, BHWC outShape) =>
        Exec(p, type, attr, [(inShape, input)], [outShape])?[0];

    /// <summary>Port of PointWiseNear.</summary>
    internal static void Near(float[] expected, float[]? actual, float eps)
    {
        if (actual == null) return; // no OpenCL device
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(MathF.Abs(expected[i] - actual[i]) <= eps, $"[{i}]: {actual[i]} vs {expected[i]} (eps {eps})");
    }

    private static float Eps(CalculationsPrecision p, float f32, float f16) => p == F32 ? f32 : f16;

    private static readonly float[] Src8 = [0, 1, 2, 3, 4, 5, 6, 7];

    // ---- conv_generic_test_util.cc ----

    private static Convolution2DAttributes Conv(int o, int kh, int kw, int i, float[] w, float[] bias) =>
        new() { Weights = w, O = o, KH = kh, KW = kw, I = i, Bias = bias };

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void ConvGeneric1x1SimpleWeights(CalculationsPrecision p) =>
        Near([1, 1, 5, 5, 9, 9, 13, 13], Exec1(p, OperationType.Convolution2D, Conv(2, 1, 1, 2, [1, 1, 1, 1], [0, 0]),
            new(1, 2, 2, 2), Src8, new(1, 2, 2, 2)), Eps(p, 1e-6f, 1e-3f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void ConvGeneric1x1(CalculationsPrecision p) =>
        Near([2.5f, 3.5f, 8.5f, 17.5f, 14.5f, 31.5f, 20.5f, 45.5f], Exec1(p, OperationType.Convolution2D,
            Conv(2, 1, 1, 2, [1, 2, 3, 4], [0.5f, -0.5f]), new(1, 2, 2, 2), Src8, new(1, 2, 2, 2)), Eps(p, 1e-6f, 1e-3f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void ConvGenericSimpleWeights(CalculationsPrecision p) =>
        Near([28, 18, 22, 13], Exec1(p, OperationType.Convolution2D, Conv(1, 2, 2, 2, [1, 1, 1, 1, 1, 1, 1, 1], [0]),
            new(1, 2, 2, 2), Src8, new(1, 2, 2, 1)), Eps(p, 1e-6f, 1e-3f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void ConvGeneric(CalculationsPrecision p) =>
        Near([168.5f, 391.5f, 80.5f, 223.5f, 60.5f, 235.5f, 20.5f, 123.5f], Exec1(p, OperationType.Convolution2D,
            Conv(2, 2, 2, 2, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], [0.5f, -0.5f]),
            new(1, 2, 2, 2), Src8, new(1, 2, 2, 2)), Eps(p, 1e-6f, 1e-3f));

    // ---- depthwise_conv_test_util.cc (weights OHWI with O = multiplier, as upstream writes them) ----

    private static DepthwiseConvolution2DAttributes Dw(int m, int kh, int kw, int c, float[] ohwi, float[] bias)
    {
        var w = new float[kh * kw * c * m];
        for (int o = 0; o < m; o++)
            for (int t = 0; t < kh * kw; t++)
                for (int i = 0; i < c; i++)
                    w[t * c * m + i * m + o] = ohwi[(o * kh * kw + t) * c + i];
        return new() { Weights = w, KH = kh, KW = kw, Channels = c, DepthMultiplier = m, Bias = bias, PadTop = 1 };
    }

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void DepthwiseConvSimpleWeights(CalculationsPrecision p) =>
        Near([4, 6, 8, 10, 4, 6, 8, 10], Exec1(p, OperationType.DepthwiseConvolution, Dw(1, 3, 1, 2, [1, 1, 1, 1, 1, 1], [0, 0]),
            new(1, 2, 2, 2), Src8, new(1, 2, 2, 2)), Eps(p, 1e-6f, 1e-3f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void DepthwiseConvNoMultiplier(CalculationsPrecision p) =>
        Near([16.5f, 27.5f, 28.5f, 43.5f, 8.5f, 15.5f, 12.5f, 23.5f], Exec1(p, OperationType.DepthwiseConvolution,
            Dw(1, 3, 1, 2, [0, 1, 2, 3, 4, 5], [0.5f, -0.5f]), new(1, 2, 2, 2), Src8, new(1, 2, 2, 2)), Eps(p, 1e-6f, 1e-3f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void DepthwiseConvMultiplier2(CalculationsPrecision p) =>
        Near([16.5f, 39.5f, 29, 63, 28.5f, 75.5f, 45, 103, 8.5f, 31.5f, 17, 51, 12.5f, 59.5f, 25, 83], Exec1(p,
            OperationType.DepthwiseConvolution, Dw(2, 3, 1, 2, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [0.5f, -0.5f, 1, -1]),
            new(1, 2, 2, 2), Src8, new(1, 2, 2, 4)), Eps(p, 1e-6f, 1e-3f));

    // ---- fully_connected_test_util.cc ----

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void FullyConnected(CalculationsPrecision p) =>
        Near([14.5f, 37.5f], Exec1(p, OperationType.FullyConnected,
            new FullyConnectedAttributes { Weights = [0, 1, 2, 3, 4, 5, 6, 7], N = 2, K = 4, Bias = [0.5f, -0.5f] },
            new(1, 1, 1, 4), [0, 1, 2, 3], new(1, 1, 1, 2)), Eps(p, 1e-6f, 1e-3f));

    /// <summary>
    /// Upstream's eps is 0 for F32 (its kernel adds the bias to the exact integer sum); the port's F32 kernel starts
    /// from the bias (its float code, kept), which rounds the sums of this case by up to one float ulp.
    /// </summary>
    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void FullyConnectedLarge(CalculationsPrecision p)
    {
        var w = new float[96];
        for (int i = 0; i < 96; i++) w[i] = i;
        Near([139.4f, 363.5f, 587.6f, 811.7f, 1035.8f, 1259.9f, 1484.1f, 1708.2f, 1932.3f, 2156.4f, 2380.5f, 2604.6f],
            Exec1(p, OperationType.FullyConnected, new FullyConnectedAttributes
            {
                Weights = w, N = 12, K = 8, Bias = [-0.6f, -0.5f, -0.4f, -0.3f, -0.2f, -0.1f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f],
            }, new(1, 1, 1, 8), Src8, new(1, 1, 1, 12)), p == F32 ? 0.0f : 1.0f);
    }

    /// <summary>1024 x 1024 of 1.1 · 2.2 + 3.3: upstream's eps per precision (F32 2.45e-3, F32_F16 1.38, F16 39).</summary>
    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void FullyConnectedExtraLarge(CalculationsPrecision p)
    {
        const int n = 1024;
        var w = new float[n * n];
        Array.Fill(w, 2.2f);
        var bias = new float[n];
        Array.Fill(bias, 3.3f);
        var src = new float[n];
        Array.Fill(src, 1.1f);
        var expected = new float[n];
        Array.Fill(expected, 2481.38f);
        float eps = p switch { F32 => 2.45e-3f, F32F16 => 1.38f, _ => 39.0f };
        Near(expected, Exec1(p, OperationType.FullyConnected, new FullyConnectedAttributes { Weights = w, N = n, K = n, Bias = bias },
            new(1, 1, 1, n), src, new(1, 1, 1, n)), eps);
    }

    // ---- convolution_transposed_test_util.cc ----

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void ConvolutionTransposedSimpleWeights(CalculationsPrecision p)
    {
        var w = new float[16];
        Array.Fill(w, 1);
        Near([1, 1, 1, 1, 5, 5, 5, 5, 1, 1, 1, 1, 5, 5, 5, 5, 9, 9, 9, 9, 13, 13, 13, 13, 9, 9, 9, 9, 13, 13, 13, 13],
            Exec1(p, OperationType.ConvolutionTransposed, new ConvolutionTransposedAttributes
            {
                Weights = w, O = 2, KH = 2, KW = 2, I = 2, Bias = [0, 0], StrideH = 2, StrideW = 2,
            }, new(1, 2, 2, 2), Src8, new(1, 4, 4, 2)), Eps(p, 1e-6f, 1e-3f));
    }

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void ConvolutionTransposed(CalculationsPrecision p)
    {
        var attr = new ConvolutionTransposedAttributes { Weights = [1, 2, 3, 4, 5, 6, 7, 8], O = 1, KH = 2, KW = 2, I = 2, Bias = [0.5f], StrideH = 2, StrideW = 2 };
        float eps = Eps(p, 1e-6f, 1e-3f);
        Near([2.5f, 4.5f, 8.5f, 18.5f, 6.5f, 8.5f, 28.5f, 38.5f, 14.5f, 32.5f, 20.5f, 46.5f, 50.5f, 68.5f, 72.5f, 98.5f],
            Exec1(p, OperationType.ConvolutionTransposed, attr, new(1, 2, 2, 2), Src8, new(1, 4, 4, 1)), eps);
        // padding.appended = (1, 1): a 3 x 3 output.
        Near([2.5f, 4.5f, 8.5f, 6.5f, 8.5f, 28.5f, 14.5f, 32.5f, 20.5f],
            Exec1(p, OperationType.ConvolutionTransposed, attr, new(1, 2, 2, 2), Src8, new(1, 3, 3, 1)), eps);
    }

    // ---- pooling_test_util.cc ----

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void AveragePooling(CalculationsPrecision p) =>
        Near([3, 4], Exec1(p, OperationType.Pooling2D, new Pooling2DAttributes { KH = 2, KW = 2, StrideH = 2, StrideW = 2 },
            new(1, 2, 2, 2), Src8, new(1, 1, 1, 2)), Eps(p, 1e-6f, 1e-3f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void AveragePoolingNonEmptyPadding(CalculationsPrecision p) =>
        Near([1.5f, 2, 2.5f, 3], Exec1(p, OperationType.Pooling2D, new Pooling2DAttributes { KH = 2, KW = 2, StrideH = 1, StrideW = 1 },
            new(1, 2, 2, 1), [0, 1, 2, 3], new(1, 2, 2, 1)), Eps(p, 1e-6f, 1e-3f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void MaxPooling(CalculationsPrecision p) =>
        Near([8, 7], Exec1(p, OperationType.Pooling2D, new Pooling2DAttributes { Max = true, KH = 2, KW = 2, StrideH = 2, StrideW = 2 },
            new(1, 2, 2, 2), [8, 1, 2, 3, 4, 5, 6, 7], new(1, 1, 1, 2)), Eps(p, 1e-6f, 1e-3f));

    /// <summary>The indices output is an integer value (float storage in every precision).</summary>
    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void MaxPoolingIndices(CalculationsPrecision p)
    {
        var r = Exec(p, OperationType.Pooling2D, new Pooling2DAttributes { Max = true, KH = 2, KW = 2, StrideH = 2, StrideW = 2, OutputIndices = true },
            [(new(1, 2, 2, 2), [8, 1, 2, 3, 4, 5, 6, 7])], [new(1, 1, 1, 2), new(1, 1, 1, 2)], integer: [2]);
        if (r == null) return;
        Near([8, 7], r[0], Eps(p, 1e-6f, 1e-3f));
        Assert.Equal([0f, 3f], r[1]);
    }

    // ---- softmax_test_util.cc ----

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void Softmax(CalculationsPrecision p) =>
        Near([1f / 3, 2f / 3, 3f / 7, 4f / 7], Exec1(p, OperationType.Softmax, new SoftmaxAttributes(),
            new(1, 2, 1, 2), [MathF.Log(1), MathF.Log(2), MathF.Log(3), MathF.Log(4)], new(1, 2, 1, 2)), Eps(p, 1e-6f, 1e-3f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void SoftmaxBigNumber(CalculationsPrecision p)
    {
        double[] d = [1, 2, 3, 100];
        double s0 = Math.Exp(d[0]) + Math.Exp(d[1]), s1 = Math.Exp(d[2]) + Math.Exp(d[3]);
        Near([(float)(Math.Exp(d[0]) / s0), (float)(Math.Exp(d[1]) / s0), (float)(Math.Exp(d[2]) / s1), (float)(Math.Exp(d[3]) / s1)],
            Exec1(p, OperationType.Softmax, new SoftmaxAttributes(), new(1, 2, 1, 2), [1, 2, 3, 100], new(1, 2, 1, 2)), Eps(p, 1e-6f, 1e-3f));
    }

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void Softmax1x1(CalculationsPrecision p) =>
        Near([0.1f, 0.2f, 0.3f, 0.4f], Exec1(p, OperationType.Softmax, new SoftmaxAttributes(),
            new(1, 1, 1, 4), [MathF.Log(1), MathF.Log(2), MathF.Log(3), MathF.Log(4)], new(1, 1, 1, 4)), Eps(p, 1e-6f, 1e-3f));

    // ---- reduce_test_util.cc ----

    private static ReduceAttributes Axes(params int[] a)
    {
        var r = new ReduceAttributes();
        foreach (int x in a) r.Axes[x] = true;
        return r;
    }

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void MeanHW(CalculationsPrecision p) =>
        Near([2.5f], Exec1(p, OperationType.Mean, Axes(1, 2), new(1, 2, 2, 1), [1, 2, 3, 4], new(1, 1, 1, 1)), Eps(p, 1e-6f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void ReduceSumChannels(CalculationsPrecision p) =>
        Near([5.4f, 12.6f], Exec1(p, OperationType.ReduceSum, Axes(3), new(1, 2, 1, 5), [1.1f, 2.1f, 0.7f, 0.3f, 1.2f, 3.1f, 4.1f, 0.0f, 1.0f, 4.4f],
            new(1, 2, 1, 1)), Eps(p, 1e-6f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void ReduceProductChannels(CalculationsPrecision p) =>
        Near([2.2f, 12.4f], Exec1(p, OperationType.ReduceProduct, Axes(3), new(1, 2, 1, 2), [1.1f, 2.0f, 3.1f, 4.0f], new(1, 2, 1, 1)),
            Eps(p, 1e-6f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void ReduceMaxChannels(CalculationsPrecision p) =>
        Near([32.6f, -2.0f], Exec1(p, OperationType.ReduceMaximum, Axes(3), new(1, 2, 1, 6),
            [1.1f, 2.0f, -0.3f, -100.0f, 32.6f, 1.1f, -3.1f, -4.0f, -5.0f, -7.0f, -2.0f, -100.0f], new(1, 2, 1, 1)), Eps(p, 1e-6f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void ReduceMinChannels(CalculationsPrecision p) =>
        Near([-100.0f, -7.0f], Exec1(p, OperationType.ReduceMinimum, Axes(3), new(1, 2, 1, 6),
            [1.1f, 2.0f, -0.3f, -100.0f, 32.6f, 1.1f, -3.1f, -4.0f, -5.0f, -7.0f, -2.0f, 100.0f], new(1, 2, 1, 1)), Eps(p, 1e-6f, 1e-2f));

    // ---- resize_test_util.cc ----

    private static float[]? Resize(CalculationsPrecision p, bool bilinear, bool align, bool half, BHWC src, float[] data, BHWC dst) =>
        Exec1(p, OperationType.Resize, new Resize2DAttributes { Bilinear = bilinear, AlignCorners = align, HalfPixelCenters = half }, src, data, dst);

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void ResizeBilinearAligned(CalculationsPrecision p) =>
        Near([0, 0.666667f, 1.33333f, 2, 1, 1.66667f, 2.33333f, 3, 2, 2.66667f, 3.33333f, 4, 3, 3.66667f, 4.33333f, 5],
            Resize(p, true, true, false, new(1, 2, 3, 1), [0, 1, 2, 3, 4, 5], new(1, 4, 4, 1)), Eps(p, 1e-5f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void ResizeBilinearNonAligned(CalculationsPrecision p) =>
        Near([0, 0.75f, 1.5f, 2, 1.5f, 2.25f, 3, 3.5f, 3, 3.75f, 4.5f, 5, 3, 3.75f, 4.5f, 5],
            Resize(p, true, false, false, new(1, 2, 3, 1), [0, 1, 2, 3, 4, 5], new(1, 4, 4, 1)), Eps(p, 1e-5f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void ResizeBilinearWithoutHalfPixel(CalculationsPrecision p) =>
        Near([1, 1.666666f, 2, 2.333333f, 3, 3.333333f, 3, 3.666666f, 4],
            Resize(p, true, false, false, new(1, 2, 2, 1), [1, 2, 3, 4], new(1, 3, 3, 1)), Eps(p, 1e-5f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void ResizeBilinearWithHalfPixel(CalculationsPrecision p) =>
        Near([1, 1.5f, 2, 2, 2.5f, 3, 3, 3.5f, 4], Resize(p, true, false, true, new(1, 2, 2, 1), [1, 2, 3, 4], new(1, 3, 3, 1)), Eps(p, 1e-5f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void ResizeNearest(CalculationsPrecision p) =>
        Near([1, 1, 2, 2, 1, 1, 2, 2], Resize(p, false, false, false, new(1, 1, 2, 1), [1, 2], new(1, 2, 4, 1)), Eps(p, 1e-5f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void ResizeNearestAlignCorners(CalculationsPrecision p) =>
        Near([3, 6, 6, 9, 12, 12, 9, 12, 12], Resize(p, false, true, false, new(1, 2, 2, 1), [3, 6, 9, 12], new(1, 3, 3, 1)), Eps(p, 1e-5f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void ResizeNearestHalfPixelCenters(CalculationsPrecision p) =>
        Near([3, 6, 6, 9, 12, 12, 9, 12, 12], Resize(p, false, false, true, new(1, 2, 2, 1), [3, 6, 9, 12], new(1, 3, 3, 1)), Eps(p, 1e-5f, 1e-2f));

    // ---- quantize_and_dequantize_test_util.cc ----

    /// <summary>Port of NudgeQuantizationRange (kernels/internal/quantization_util.cc).</summary>
    private static QuantizeAndDequantizeAttributes Nudge(float min, float max, int quantMin, int quantMax)
    {
        float qmin = quantMin, qmax = quantMax;
        float scale = (max - min) / (qmax - qmin);
        float zeroPointFromMin = qmin - min / scale;
        ushort zp = zeroPointFromMin < qmin ? (ushort)quantMin : zeroPointFromMin > qmax ? (ushort)quantMax
            : (ushort)LiteRT.Runtime.Kernels.Internal.QuantizationUtil.TfLiteRound(zeroPointFromMin);
        return new() { Min = (qmin - zp) * scale, Max = (qmax - zp) * scale, Scale = scale };
    }

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void QuantAndDequantDim2Bits8(CalculationsPrecision p) =>
        Near([0, 1, 0.25098f, 0.498039f, 0.443137f, 0], Exec1(p, OperationType.QuantizeAndDequantize, Nudge(0, 1, 0, 255),
            new(1, 3, 2, 1), [0, 1, 0.25f, 0.5f, 0.4444444f, 0.00001f], new(1, 3, 2, 1)), Eps(p, 1e-6f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void QuantAndDequantDim3Bits8NegativeRange(CalculationsPrecision p) =>
        Near([0, -0.896471f, 0.247059f, 0.501176f, 0.444706f, 0], Exec1(p, OperationType.QuantizeAndDequantize, Nudge(-0.9f, 0.9f, 0, 255),
            new(1, 3, 1, 2), [0, -0.9f, 0.25f, 0.5f, 0.4444444f, -0.00001f], new(1, 3, 1, 2)), Eps(p, 1e-6f, 1e-2f));

    /// <summary>The 16-bit scale (1 / 65535) is below the smallest normal half: the F16 precisions raise it to 0.000062.</summary>
    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void QuantAndDequantDim3Bits16(CalculationsPrecision p) =>
        Near([0, 1, 0.250004f, 0.500008f, 0.44445f, 1.5259e-05f], Exec1(p, OperationType.QuantizeAndDequantize, Nudge(0, 1, 0, 65535),
            new(1, 3, 1, 2), [0, 1, 0.25f, 0.5f, 0.4444444f, 0.00001f], new(1, 3, 1, 2)), Eps(p, 1e-6f, 1e-3f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void QuantAndDequantDim2Bits16NegativeRange(CalculationsPrecision p) =>
        Near([0, -0.900014f, 0.249998f, 0.499995f, 0.444431f, 0], Exec1(p, OperationType.QuantizeAndDequantize, Nudge(-0.9f, 0.9f, 0, 65535),
            new(1, 3, 2, 1), [0, -0.9f, 0.25f, 0.5f, 0.4444444f, -0.00001f], new(1, 3, 2, 1)), Eps(p, 1e-6f, 1e-2f));

    private static readonly float[] CumsumSrc =
    [
        7, -3, -5, 8, 1, 4, 7, 1, 4, -9, 6, -5, 9, -1, 5, 3, -6, -2, -3, 3, -1, -8, -9, -1,
        2, 3, 8, -4, -9, -2, 7, 8, 6, 9, 1, -1, -9, -6, -9, 1, -5, 3, 3, 9, 7, 6, -6, -9,
        4, -9, -6, -7, 6, -5, -8, 4, 4, 5, -6, -1, 9, -3, 3, 9, 7, 4, -6, -5, -2, 7, -6, -5,
        -9, 0, -7, -3, -3, 6, -6, -2, -4, 4, 2, -2, 0, -6, -4, 5, -6, -3, 1, -6, 0, 5, -2, -8,
        6, 4, -6, -5, 8, 3, -5, -2, -9, -4, 5, -2, -7, -7, -6, 1, 5, 2, 9, 1, -2, 9, 1, -2,
        6, -5, -3, -6, 3, 7, 5, -6, 6, 3, -3, 4, 6, 8, 7, -3, 3, -3, 3, -4, -1, -4, -7, -4,
        1, -5, -4, -5, -1, -9, 9, -3, 7, 3, 4, -5, 8, 9, -6, 5, -5, -9, 2, 3, 4, 5, -9, 0,
        2, 0, -2, 8, 8, -5, -6, -6, -7, -1, 7, -3, 2, 6, 4, -9, 1, -9, -5, -6, -5, -1, 8, 2,
    ];

    private static readonly Dictionary<int, float[]> CumsumExpected = new()
    {
        [1] =
        [
        7, -3, -5, 8, 1, 4, 7, 1, 4, -9, 6, -5, 9, -1, 5, 3, -6, -2, -3, 3, -1, -8, -9, -1,
        9, 0, 3, 4, -8, 2, 14, 9, 10, 0, 7, -6, 0, -7, -4, 4, -11, 1, 0, 12, 6, -2, -15, -10,
        13, -9, -3, -3, -2, -3, 6, 13, 14, 5, 1, -7, 9, -10, -1, 13, -4, 5, -6, 7, 4, 5, -21, -15,
        4, -9, -10, -6, -5, 3, 0, 11, 10, 9, 3, -9, 9, -16, -5, 18, -10, 2, -5, 1, 4, 10, -23, -23,
        10, -5, -16, -11, 3, 6, -5, 9, 1, 5, 8, -11, 2, -23, -11, 19, -5, 4, 4, 2, 2, 19, -22, -25,
        16, -10, -19, -17, 6, 13, 0, 3, 7, 8, 5, -7, 8, -15, -4, 16, -2, 1, 7, -2, 1, 15, -29, -29,
        17, -15, -23, -22, 5, 4, 9, 0, 14, 11, 9, -12, 16, -6, -10, 21, -7, -8, 9, 1, 5, 20, -38, -29,
        19, -15, -25, -14, 13, -1, 3, -6, 7, 10, 16, -15, 18, 0, -6, 12, -6, -17, 4, -5, 0, 19, -30, -27,
        ],
        [2] =
        [
        7, -3, -5, 8, 8, 1, 2, 9, 12, -8, 8, 4, 21, -9, 13, 7, 15, -11, 10, 10, 14, -19, 1, 9,
        2, 3, 8, -4, -7, 1, 15, 4, -1, 10, 16, 3, -10, 4, 7, 4, -15, 7, 10, 13, -8, 13, 4, 4,
        4, -9, -6, -7, 10, -14, -14, -3, 14, -9, -20, -4, 23, -12, -17, 5, 30, -8, -23, 0, 28, -1, -29, -5,
        -9, 0, -7, -3, -12, 6, -13, -5, -16, 10, -11, -7, -16, 4, -15, -2, -22, 1, -14, -8, -22, 6, -16, -16,
        6, 4, -6, -5, 14, 7, -11, -7, 5, 3, -6, -9, -2, -4, -12, -8, 3, -2, -3, -7, 1, 7, -2, -9,
        6, -5, -3, -6, 9, 2, 2, -12, 15, 5, -1, -8, 21, 13, 6, -11, 24, 10, 9, -15, 23, 6, 2, -19,
        1, -5, -4, -5, 0, -14, 5, -8, 7, -11, 9, -13, 15, -2, 3, -8, 10, -11, 5, -5, 14, -6, -4, -5,
        2, 0, -2, 8, 10, -5, -8, 2, 3, -6, -1, -1, 5, 0, 3, -10, 6, -9, -2, -16, 1, -10, 6, -14,
        ],
        [3] =
        [
        7, 4, -1, 7, 1, 5, 12, 13, 4, -5, 1, -4, 9, 8, 13, 16, -6, -8, -11, -8, -1, -9, -18, -19,
        2, 5, 13, 9, -9, -11, -4, 4, 6, 15, 16, 15, -9, -15, -24, -23, -5, -2, 1, 10, 7, 13, 7, -2,
        4, -5, -11, -18, 6, 1, -7, -3, 4, 9, 3, 2, 9, 6, 9, 18, 7, 11, 5, 0, -2, 5, -1, -6,
        -9, -9, -16, -19, -3, 3, -3, -5, -4, 0, 2, 0, 0, -6, -10, -5, -6, -9, -8, -14, 0, 5, 3, -5,
        6, 10, 4, -1, 8, 11, 6, 4, -9, -13, -8, -10, -7, -14, -20, -19, 5, 7, 16, 17, -2, 7, 8, 6,
        6, 1, -2, -8, 3, 10, 15, 9, 6, 9, 6, 10, 6, 14, 21, 18, 3, 0, 3, -1, -1, -5, -12, -16,
        1, -4, -8, -13, -1, -10, -1, -4, 7, 10, 14, 9, 8, 17, 11, 16, -5, -14, -12, -9, 4, 9, 0, 0,
        2, 2, 0, 8, 8, 3, -3, -9, -7, -8, -1, -4, 2, 8, 12, 3, 1, -8, -13, -19, -5, -6, 2, 4,
        ],
    };

    // ---- elementwise_test_util.cc ----

    private static readonly BHWC S2 = new(1, 2, 1, 2);

    private static float[]? Unary(CalculationsPrecision p, OperationType t, BHWC s, float[] x, object? attr = null) => Exec1(p, t, attr, s, x, s);

    private static float[]? Binary(CalculationsPrecision p, OperationType t, BHWC s0, float[] a, BHWC s1, float[] b, BHWC dst) =>
        Exec(p, t, null, [(s0, a), (s1, b)], [dst])?[0];

    private static float[] Map(float[] x, Func<float, float> f) => [.. x.Select(f)];

    private static float[] Map(float[] a, float[] b, Func<float, float, float> f) => [.. a.Zip(b, f)];

    private static float H(float v) => (float)(Half)v;

    /// <summary>Inputs representable in half, eps 0 in every precision.</summary>
    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void Abs(CalculationsPrecision p) =>
        Near([H(0), H(1), H(0.05f), H(0.045f)], Unary(p, OperationType.Abs, S2, [H(0), H(-1), H(-0.05f), H(0.045f)]), 0);

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void Copy(CalculationsPrecision p)
    {
        float[] x = [H(0), H(-1), H(-0.05f), H(0.045f)];
        Near(x, Unary(p, OperationType.Copy, S2, x), 0);
    }

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void Cos(CalculationsPrecision p)
    {
        float[] x = [0, -1, -0.05f, 0.045f];
        Near(Map(x, MathF.Cos), Unary(p, OperationType.Cos, S2, x), Eps(p, 5e-5f, 1e-3f));
    }

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void Elu(CalculationsPrecision p)
    {
        float[] x = [0, 1, -1, 100, -100, 0.01f, -0.01f];
        Near(Map(x, v => v < 0 ? MathF.Exp(v) - 1 : v), Unary(p, OperationType.Elu, new(1, 1, 1, 7), x), Eps(p, 1e-6f, 1e-2f));
    }

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void Exp(CalculationsPrecision p)
    {
        float[] x = [0, 1, -1, 2.5f, -1.7f, 0.01f, -0.01f];
        Near(Map(x, MathF.Exp), Unary(p, OperationType.Exp, new(1, 1, 1, 7), x), Eps(p, 1e-6f, 2e-2f));
    }

    private static readonly float[] X7 = [-4.5f, -3.0f, -1.5f, 0.0f, 1.5f, 3.0f, 4.5f];

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void Floor(CalculationsPrecision p) => Near(Map(X7, MathF.Floor), Unary(p, OperationType.Floor, new(1, 1, 1, 7), X7), Eps(p, 1e-5f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void FloorDiv(CalculationsPrecision p) =>
        Near(Map(X7, v => MathF.Floor(v / 2.7f)), Unary(p, OperationType.FloorDiv, new(1, 1, 1, 7), X7, new ElementwiseAttributes { Scalar = 2.7f }),
            Eps(p, 1e-5f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void FloorMod(CalculationsPrecision p) =>
        Near(Map(X7, v => v - MathF.Floor(v / 2.7f) * 2.7f), Unary(p, OperationType.FloorMod, new(1, 1, 1, 7), X7, new ElementwiseAttributes { Scalar = 2.7f }),
            Eps(p, 1e-5f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void Gelu(CalculationsPrecision p) =>
        Near([0, 0.841345f, 2.99595f, 0.841345f, -0.158655f, -0.0455003f], Unary(p, OperationType.Gelu, new(1, 1, 1, 6), [0, 1, 3, 1, -1, -2]),
            Eps(p, 1e-5f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void HardSwish(CalculationsPrecision p) =>
        Near([0, 0, -0.375f, 0, 1.125f, 3, 4.5f], Unary(p, OperationType.HardSwish, new(1, 1, 1, 7), X7), Eps(p, 1e-5f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void Log(CalculationsPrecision p) => Near(Map([1, 2, 3, 4], MathF.Log), Unary(p, OperationType.Log, S2, [1, 2, 3, 4]), Eps(p, 1e-6f, 1e-3f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void Neg(CalculationsPrecision p) => Near([-1, 2, 0, -4], Unary(p, OperationType.Neg, S2, [1, -2, 0, 4]), Eps(p, 1e-6f, 1e-3f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void Rsqrt(CalculationsPrecision p) =>
        Near(Map([1, 2, 3, 4], v => 1 / MathF.Sqrt(v)), Unary(p, OperationType.Rsqrt, S2, [1, 2, 3, 4]), Eps(p, 1e-6f, 1e-3f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void Sigmoid(CalculationsPrecision p) =>
        Near([0.5f, 1f / 3, 0.25f, 0.2f], Unary(p, OperationType.Sigmoid, S2, [-MathF.Log(1), -MathF.Log(2), -MathF.Log(3), -MathF.Log(4)]),
            Eps(p, 1e-6f, 1e-3f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void Sin(CalculationsPrecision p)
    {
        float[] x = [0, -1, -0.05f, 0.045f];
        Near(Map(x, MathF.Sin), Unary(p, OperationType.Sin, S2, x), Eps(p, 2e-5f, 5e-3f));
    }

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void Sqrt(CalculationsPrecision p) => Near(Map([1, 2, 3, 4], MathF.Sqrt), Unary(p, OperationType.Sqrt, S2, [1, 2, 3, 4]), Eps(p, 1e-6f, 1e-3f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void Square(CalculationsPrecision p) => Near([1, 4, 9, 16], Unary(p, OperationType.Square, S2, [1, -2, 3, 4]), Eps(p, 1e-6f, 1e-3f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void Tanh(CalculationsPrecision p)
    {
        float[] x = [-4, -0.1f, 0.1f, 2];
        Near(Map(x, MathF.Tanh), Unary(p, OperationType.Tanh, S2, x), Eps(p, 1e-6f, 1e-3f));
    }

    public static IEnumerable<object[]> TwoInputCases()
    {
        // (op, a, b, f32 eps, f16 eps), all on BHWC(1, 2, 1, 2).
        yield return [OperationType.Sub, new float[] { 1, 2, 3, 4 }, new float[] { 0.5f, 1, 3, 3.5f }, 1e-6f, 1e-3f];
        yield return [OperationType.SquaredDiff, new float[] { 1, 2, 3, 4 }, new float[] { 0.5f, 1, 3, 3.5f }, 1e-6f, 1e-3f];
        yield return [OperationType.Div, new float[] { 1, 2, 3, 4.5f }, new float[] { 0.5f, 1, 3, 1.5f }, 1e-6f, 1e-2f];
        yield return [OperationType.Pow, new float[] { 6, 7, 4, 2 }, new float[] { 0, 1, 2, 3 }, 1e-6f, 1e-2f];
        yield return [OperationType.Add, new float[] { 1, 2, 3, 4.5f }, new float[] { 0.5f, 1, 3, 1.5f }, 1e-6f, 1e-2f];
        yield return [OperationType.Maximum, new float[] { 0, -6.2f, 2, -3 }, new float[] { 1, 2, 3, -2 }, 1e-6f, 1e-2f];
        yield return [OperationType.Minimum, new float[] { 0, -6.2f, 2, -3 }, new float[] { 1, 2, 3, -2 }, 1e-6f, 1e-2f];
        yield return [OperationType.Mul, new float[] { 1, 2, 3, 4.5f }, new float[] { 0.5f, 1, 3, 1.5f }, 1e-6f, 1e-2f];
    }

    private static float Apply(OperationType t, float a, float b) => t switch
    {
        OperationType.Sub => a - b,
        OperationType.SquaredDiff => (a - b) * (a - b),
        OperationType.Div => a / b,
        OperationType.Pow => MathF.Pow(a, b),
        OperationType.Add => a + b,
        OperationType.Maximum => MathF.Max(a, b),
        OperationType.Minimum => MathF.Min(a, b),
        OperationType.Mul => a * b,
        OperationType.Less => a < b ? 1 : 0,
        OperationType.LessEqual => a <= b ? 1 : 0,
        OperationType.Greater => a > b ? 1 : 0,
        OperationType.GreaterEqual => a >= b ? 1 : 0,
        OperationType.Equal => a == b ? 1 : 0,
        OperationType.NotEqual => a != b ? 1 : 0,
        _ => throw new ArgumentException(t.ToString()),
    };

    [Theory, MemberData(nameof(TwoInputCases))]
    public void TwoInputs(OperationType t, float[] a, float[] b, float f32Eps, float f16Eps)
    {
        foreach (var p in AvailablePrecisions())
            Near(Map(a, b, (x, y) => Apply(t, x, y)), Binary(p, t, S2, a, S2, b, S2), Eps(p, f32Eps, f16Eps));
    }

    /// <summary>F32 always (when OpenCL exists), the half precisions when a device has cl_khr_fp16.</summary>
    private static IEnumerable<CalculationsPrecision> AvailablePrecisions() =>
        GpuDevices.Fp16Device != null ? [F32, F32F16, F16] : [F32];

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void MaximumWithScalar(CalculationsPrecision p) =>
        Near([0, -1, 2, -1], Unary(p, OperationType.Maximum, new(1, 4, 1, 1), [0, -6.2f, 2, -3], new ElementwiseAttributes { Scalar = -1 }),
            Eps(p, 1e-6f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void MaximumWithConstantLinearTensor(CalculationsPrecision p) =>
        Near([1, 2, 0.5f, 3], Unary(p, OperationType.Maximum, S2, [1, -6.2f, -2, 3], new ElementwiseAttributes { Linear = [0.5f, 2] }),
            Eps(p, 1e-6f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void MinimumWithScalar(CalculationsPrecision p) =>
        Near([-1, -6.2f, -1, -3], Unary(p, OperationType.Minimum, new(1, 4, 1, 1), [0, -6.2f, 2, -3], new ElementwiseAttributes { Scalar = -1 }),
            Eps(p, 1e-6f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void MulBroadcastHW(CalculationsPrecision p) =>
        Near([0.5f, 6, 1.5f, 13.5f], Binary(p, OperationType.Mul, S2, [1, 2, 3, 4.5f], new(1, 1, 1, 2), [0.5f, 3], S2), Eps(p, 1e-6f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void MulBroadcastChannels(CalculationsPrecision p) =>
        Near([0.5f, 1, 9, 13.5f], Binary(p, OperationType.Mul, S2, [1, 2, 3, 4.5f], new(1, 2, 1, 1), [0.5f, 3], S2), Eps(p, 1e-6f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void MulBroadcastBothInputs(CalculationsPrecision p) =>
        Near([3, 4, 6, 8], Binary(p, OperationType.Mul, new(1, 1, 2, 1), [1, 2], new(1, 1, 1, 2), [3, 4], new(1, 1, 2, 2)), Eps(p, 1e-6f, 1e-2f));

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void SubWithScalarAtFirstPosition(CalculationsPrecision p) =>
        Near([4, 10.2f, 2, 7], Unary(p, OperationType.Sub, new(1, 4, 1, 1), [0, -6.2f, 2, -3],
            new ElementwiseAttributes { Scalar = 4, RuntimeTensorIsSecond = true }), Eps(p, 1e-6f, 1e-2f));

    /// <summary>Comparisons give exact 0 / 1 (BOOL tensors upstream).</summary>
    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void Comparisons(CalculationsPrecision p)
    {
        Near([1, 0, 0, 0], Binary(p, OperationType.Less, S2, [0, 1, 2, 3], S2, [1, 0, 2, -4], S2), 0);
        float[] x = [0, 1, 2, 3];
        foreach (var t in new[] { OperationType.LessEqual, OperationType.Greater, OperationType.GreaterEqual, OperationType.Equal, OperationType.NotEqual })
            Near(Map(x, v => Apply(t, v, 2)), Unary(p, t, S2, x, new ElementwiseAttributes { Scalar = 2 }), 0);
    }

    // ---- cumsum_test_util.cc (CumsumHWC: HWC(8, 6, 4), exact) ----

    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void CumsumHWC(CalculationsPrecision p)
    {
        foreach (var (axis, expected) in CumsumExpected)
            Near(expected, Exec1(p, OperationType.Cumsum, new CumsumAttributes { Axis = axis }, new(1, 8, 6, 4), CumsumSrc, new(1, 8, 6, 4)), 0);
    }

    // ---- integer values (port: float storage in every precision) ----

    /// <summary>
    /// GATHER with runtime int32 indices beyond half's exact integers (2048): the indices stay in float storage, so
    /// rows 2049 / 4095 / 3001 are read exactly in every precision (upstream: an INT32 indices tensor).
    /// </summary>
    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void GatherWithLargeRuntimeIndices(CalculationsPrecision p)
    {
        const int rows = 4096;
        var data = new float[rows * 2];
        for (int i = 0; i < rows; i++) { data[2 * i] = (i % 97) * 0.25f; data[2 * i + 1] = -(i % 89) * 0.5f; }
        int[] idx = [2049, 4095, 3001, 7];
        var attr = new GatherAttributes { Axis = 0, InRank = 2, AxisSize = rows, IndexDims = [4], OutDims = [4, 2] };
        var r = Exec(p, OperationType.Gather, attr, [(new(rows, 1, 1, 2), data), (new(4, 1, 1, 1), idx.Select(i => (float)i).ToArray())],
            [new(4, 1, 1, 2)], integer: [1]);
        if (r == null) return;
        var expected = idx.SelectMany(i => new[] { data[2 * i], data[2 * i + 1] }).ToArray();
        Near(expected, r[0], 0);
    }

    /// <summary>
    /// CAST of int32 values to float: the input is read from float storage and converted to FLT, so the half
    /// precisions round each integer once (to nearest even), not twice.
    /// </summary>
    [Theory, PrecisionData(F32), PrecisionData(F32F16), PrecisionData(F16)]
    public void CastOfIntegersToFloat(CalculationsPrecision p)
    {
        float[] x = [60001, -4097, 3, 65519];
        var r = Exec(p, OperationType.Cast, LiteRT.Runtime.TfLiteType.Float32, [(new(1, 1, 1, 4), x)], [new(1, 1, 1, 4)], integer: [0]);
        if (r == null) return;
        Near(p == F32 ? x : [60000, -4096, 3, 65504], r[0], 0);
    }
}
