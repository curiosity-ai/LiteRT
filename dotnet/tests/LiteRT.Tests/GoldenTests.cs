// Golden tests: run each model under tests/golden with the C# runtime and compare against the
// outputs recorded from the upstream LiteRT runtime (see tools/golden/make_golden.py).
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace LiteRT.Tests;

public class GoldenTests(ITestOutputHelper output)
{
    public static string GoldenDir => Path.Combine(AppContext.BaseDirectory, "golden");

    /// <summary>
    /// Optional extra golden directory (same layout as tests/golden) for large models that are not
    /// committed, e.g. Keras applications: set LITERT_EXTRA_GOLDEN_DIR. Its cases are named "x/&lt;name&gt;".
    /// </summary>
    public static string? ExtraDir => System.Environment.GetEnvironmentVariable("LITERT_EXTRA_GOLDEN_DIR");

    public static IEnumerable<object[]> Cases()
    {
        var names = Directory.EnumerateFiles(GoldenDir, "*.tflite").Select(Path.GetFileNameWithoutExtension).ToList();
        if (ExtraDir is { Length: > 0 } extra && Directory.Exists(extra))
            names.AddRange(Directory.EnumerateFiles(extra, "*.tflite").Select(f => "x/" + Path.GetFileNameWithoutExtension(f)));
        return names.Order().Select(n => new object[] { n! });
    }

    private static string CasePath(string name, string ext) =>
        name.StartsWith("x/") ? Path.Combine(ExtraDir!, name[2..] + ext) : Path.Combine(GoldenDir, name + ext);

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesUpstream(string name) => RunCase(name, numThreads: 1);

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesUpstreamMultiThreaded(string name) => RunCase(name, numThreads: 4);

    private unsafe void RunCase(string name, int numThreads)
    {
        var io = Npz.Load(CasePath(name, ".npz"));
        using var model = FlatBufferModel.BuildFromFile(CasePath(name, ".tflite"));
        var reporter = new DefaultErrorReporter();
        using var interpreter = new InterpreterBuilder(model, new BuiltinOpResolver(), reporter).SetNumThreads(numThreads).Build();

        int numInputs = interpreter.Inputs.Count;
        for (int i = 0; i < numInputs; i++)
        {
            var arr = io[$"input_{i}"];
            if (!interpreter.InputTensor(i).Dims.SequenceEqual(arr.Shape))
                Assert.Equal(TfLiteStatus.Ok, interpreter.ResizeInputTensor(interpreter.Inputs[i], arr.Shape));
        }
        var st = interpreter.AllocateTensors();
        Assert.True(st == TfLiteStatus.Ok, $"AllocateTensors failed: {string.Join("\n", reporter.Messages)}");
        for (int i = 0; i < numInputs; i++)
        {
            var t = interpreter.InputTensor(i);
            var arr = io[$"input_{i}"];
            if (t.Type == TfLiteType.String)
            {
                StringUtil.WriteStrings(t, arr.Strings(), arr.Shape);
                continue;
            }
            Assert.Equal(t.Bytes, arr.Data.LongLength);
            arr.Data.CopyTo(t.AsBytes());
        }
        // Stateful cases (resource variables) record the outputs after `invokes` invocations.
        int invokes = io.TryGetValue("invokes", out var inv) ? BitConverter.ToInt32(inv.Data, 0) : 1;
        for (int k = 0; k < invokes; k++)
        {
            st = interpreter.Invoke();
            Assert.True(st == TfLiteStatus.Ok, $"Invoke failed: {string.Join("\n", reporter.Messages)}");
        }

        for (int o = 0; o < interpreter.Outputs.Count; o++)
        {
            var expected = io[$"output_{o}"];
            var actual = interpreter.OutputTensor(o);
            Assert.Equal(expected.Shape, actual.Dims);
            Compare(name, o, expected, actual);
            if (io.TryGetValue($"output_opt_{o}", out var optimized))
                CompareWithinOneLsb(name, o, optimized, actual);
        }
    }

    /// <summary>Quantized outputs vs. upstream's optimized kernels: allow +-1 LSB (rounding differences
    /// between SIMD requantization paths); float outputs use the normal tolerance.</summary>
    private void CompareWithinOneLsb(string name, int index, NpyArray optimized, TfLiteTensor actual)
    {
        var act = new NpyArray(optimized.Dtype, optimized.Shape, actual.AsBytes().ToArray());
        if (optimized.Kind == 'f') return;
        long maxDiff = 0, mismatches = 0;
        for (long i = 0; i < optimized.Count; i++)
        {
            long d = (long)Math.Abs(optimized.Get(i) - act.Get(i));
            maxDiff = Math.Max(maxDiff, d);
            if (d != 0) mismatches++;
        }
        output.WriteLine($"{name}[{index}] vs optimized kernels: {mismatches} elements differ, max diff {maxDiff}");
        Assert.True(maxDiff <= 1, $"{name} output {index}: differs from upstream optimized kernels by {maxDiff} > 1 LSB");
    }

    private static readonly Dictionary<string, double> HalfCaseUlp = new() { ["half_ops"] = 1.0 / 1024, ["bf16_ops"] = 1.0 / 128 };

    private void Compare(string name, int index, NpyArray expected, TfLiteTensor actual)
    {
        if (expected.Kind == 'S')
        {
            Assert.Equal(TfLiteType.String, actual.Type);
            var want = expected.Strings();
            var got = StringUtil.ReadStrings(actual);
            Assert.Equal(want.Length, got.Length);
            for (int i = 0; i < want.Length; i++)
                Assert.True(want[i].AsSpan().SequenceEqual(got[i]), $"{name} output {index}[{i}]: string mismatch");
            return;
        }
        Assert.Equal(expected.Data.LongLength, actual.Bytes);
        var act = new NpyArray(expected.Dtype, expected.Shape, actual.AsBytes().ToArray());
        if (expected.Kind != 'f')
        {
            // Integer / bool outputs must be bit-exact.
            if (!expected.Data.AsSpan().SequenceEqual(act.Data))
            {
                long first = -1, count = 0;
                for (long i = 0; i < expected.Count; i++)
                    if (expected.Get(i) != act.Get(i)) { count++; if (first < 0) first = i; }
                Assert.Fail($"{name} output {index}: integer output mismatch ({count} elements; first at {first}: " +
                            $"expected {expected.Get(first)}, got {act.Get(first)})");
            }
            return;
        }
        // 16-bit float cases (computed through half / bfloat16 and cast back to float): upstream's Eigen packet
        // functions (exp, tanh, ...) may differ from libm by an ulp of float, which can flip the 16-bit rounding.
        if (HalfCaseUlp.TryGetValue(name, out double ulp))
        {
            for (long i = 0; i < expected.Count; i++)
            {
                double e = expected.Get(i), a = act.Get(i);
                if (double.IsNaN(e) && double.IsNaN(a)) continue;
                double allowed = ulp * Math.Max(Math.Abs(e), 1e-3);
                Assert.True(Math.Abs(e - a) <= allowed, $"{name} output {index}[{i}]: expected {e}, got {a} (more than one 16-bit ulp)");
            }
            return;
        }
        double maxAbs = 0, maxRel = 0;
        long worst = -1;
        double scale = 0;
        for (long i = 0; i < expected.Count; i++) scale = Math.Max(scale, Math.Abs(expected.Get(i)));
        for (long i = 0; i < expected.Count; i++)
        {
            double e = expected.Get(i), a = act.Get(i);
            if (double.IsNaN(e) && double.IsNaN(a)) continue;
            double d = Math.Abs(e - a);
            if (d > maxAbs) { maxAbs = d; worst = i; }
            maxRel = Math.Max(maxRel, d / Math.Max(Math.Abs(e), 1e-6));
        }
        // Float tolerance: relative to the output's magnitude (accumulation order differs).
        double tol = 1e-5 * Math.Max(1.0, scale) + 1e-6;
        output.WriteLine($"{name}[{index}]: max abs err {maxAbs:g3} (tol {tol:g3}), max rel err {maxRel:g3}");
        if (maxAbs > tol)
            Assert.Fail($"{name} output {index}: max abs error {maxAbs} at {worst} exceeds {tol} (expected {expected.Get(worst)}, got {act.Get(worst)})");
    }
}
