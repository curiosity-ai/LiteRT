// Port of tflite/tools/benchmark/benchmark_model (subset): times model invocations.
// Usage: LiteRT.BenchmarkModel --graph=<model.tflite> [--num_threads=N] [--num_runs=N] [--warmup_runs=N]
//        [--warmup_min_secs=S] [--min_secs=S] [--max_secs=S] [--xnnpack_flags=N]
// --xnnpack_flags: the XNNPACK delegate flags (TFLITE_XNNPACK_DELEGATE_FLAG_*, as CpuOptions::SetXNNPackFlags), e.g. 7 for
// QS8 | QU8 | FORCE_FP16.
// As upstream, warm-up and timed runs each continue until both their run count and their minimum time are
// reached (the timed runs stop at max_secs). The time minimums matter more here than upstream: .NET's tiered
// JIT recompiles hot kernels with full optimization only after they have run for a while.
// Experiment hooks (environment): LITERT_BENCH_TIMES=<file> writes the timed runs' per-invoke times; LITERT_SET sets
// internal static fields; LITERT_AB_FIELD / LITERT_AB_VALUES alternate one between values in the same process (A/B).
using System.Diagnostics;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;

string? graph = null;
int numThreads = 1, numRuns = 50, warmup = 1;
double warmupMinSecs = 0.5, minSecs = 1.0, maxSecs = 150;
bool profile = false;
uint? xnnpackFlags = null;
string? signature = null;
foreach (var a in args)
{
    if (a.StartsWith("--signature=")) signature = a[12..];
    if (a.StartsWith("--graph=")) graph = a[8..];
    else if (a.StartsWith("--num_threads=")) numThreads = int.Parse(a[14..]);
    else if (a.StartsWith("--num_runs=")) numRuns = int.Parse(a[11..]);
    else if (a.StartsWith("--warmup_runs=")) warmup = int.Parse(a[14..]);
    else if (a.StartsWith("--warmup_min_secs=")) warmupMinSecs = double.Parse(a[18..], System.Globalization.CultureInfo.InvariantCulture);
    else if (a.StartsWith("--min_secs=")) minSecs = double.Parse(a[11..], System.Globalization.CultureInfo.InvariantCulture);
    else if (a.StartsWith("--max_secs=")) maxSecs = double.Parse(a[11..], System.Globalization.CultureInfo.InvariantCulture);
    else if (a == "--enable_op_profiling=true") profile = true;
    else if (a.StartsWith("--xnnpack_flags=")) xnnpackFlags = uint.Parse(a[16..]);
}
if (graph == null)
{
    Console.Error.WriteLine("Usage: --graph=<model.tflite> [--num_threads=N] [--num_runs=N] [--warmup_runs=N] [--warmup_min_secs=S] " +
                            "[--min_secs=S] [--max_secs=S] [--enable_op_profiling=true] [--xnnpack_flags=N]");
    return 1;
}

var initSw = Stopwatch.StartNew();
using var model = FlatBufferModel.BuildFromFile(graph);
var reporter = new DefaultErrorReporter { WriteToStderr = true };
using var interpreter = new InterpreterBuilder(model, new BuiltinOpResolver(), reporter,
    xnnpackFlags is uint xf ? new InterpreterOptions { XnnPackFlags = (XnnPackFlags)xf } : null).SetNumThreads(numThreads).Build();
// --signature=KEY times that signature's subgraph instead of the primary one (inputs: deterministic pseudo-random data;
// integer inputs are zero so that token ids and positions stay in range).
var runner = signature is null ? null : interpreter.GetSignatureRunner(signature) ?? throw new ArgumentException($"No signature {signature}");
if ((runner?.AllocateTensors() ?? interpreter.AllocateTensors()) != TfLiteStatus.Ok) return 2;
Func<TfLiteStatus> invoke = runner is null ? interpreter.Invoke : runner.Invoke;
double initMs = initSw.Elapsed.TotalMilliseconds;

// Fill inputs with deterministic pseudo-random data.
var rng = new Random(42);
int numInputs = runner?.InputCount ?? interpreter.Inputs.Count;
for (int i = 0; i < numInputs; i++)
{
    var t = runner?.InputTensor(i) ?? interpreter.InputTensor(i);
    if (runner is not null && t.Type is TfLiteType.Int32 or TfLiteType.Int64) { t.AsBytes().Clear(); continue; }
    if (t.Type == TfLiteType.Float32) { var s = t.AsSpan<float>(); for (int k = 0; k < s.Length; k++) s[k] = (float)(rng.NextDouble() * 2 - 1); }
    else rng.NextBytes(t.AsBytes());
}

var firstSw = Stopwatch.StartNew();
if (invoke() != TfLiteStatus.Ok) return 3;
double firstMs = firstSw.Elapsed.TotalMilliseconds;
var warmSw = Stopwatch.StartNew();
for (int i = 0; i < warmup || warmSw.Elapsed.TotalSeconds < warmupMinSecs; i++) invoke();

// Preallocated so the timing loop itself allocates nothing (allocations per invoke are reported below).
var buffer = new double[Math.Max(numRuns, 1 << 20)];
long alloc0 = GC.GetTotalAllocatedBytes(true);
int gc0 = GC.CollectionCount(0);
int count = 0;
var runSw = Stopwatch.StartNew();
while ((count < numRuns || runSw.Elapsed.TotalSeconds < minSecs) && runSw.Elapsed.TotalSeconds < maxSecs && count < buffer.Length)
{
    long t0 = Stopwatch.GetTimestamp();
    invoke();
    buffer[count++] = Stopwatch.GetElapsedTime(t0).TotalMicroseconds;
}
long allocPerRun = (GC.GetTotalAllocatedBytes(true) - alloc0) / count;
// Experiment hook: LITERT_SET="Namespace.Type.StaticField=value;..." sets internal static fields before timing.
if (Environment.GetEnvironmentVariable("LITERT_SET") is { Length: > 0 } sets)
    foreach (var kv in sets.Split(';', StringSplitOptions.RemoveEmptyEntries))
    {
        var (name, value) = (kv[..kv.IndexOf('=')], kv[(kv.IndexOf('=') + 1)..]);
        int d = name.LastIndexOf('.');
        var f = typeof(Interpreter).Assembly.GetType(name[..d])!.GetField(name[(d + 1)..],
            System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public)!;
        f.SetValue(null, Convert.ChangeType(value, f.FieldType, System.Globalization.CultureInfo.InvariantCulture));
    }
// Experiment hook: LITERT_AB_FIELD=Namespace.Type.StaticField LITERT_AB_VALUES=v0,v1,... alternates the field's value
// every 20 invokes for LITERT_AB_SECS seconds and writes each value's per-invoke times to LITERT_AB_OUT.<k>.
if (Environment.GetEnvironmentVariable("LITERT_AB_FIELD") is { Length: > 0 } abField)
{
    int dot = abField.LastIndexOf('.');
    var type = typeof(Interpreter).Assembly.GetType(abField[..dot])!;
    var field = type.GetField(abField[(dot + 1)..], System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public)!;
    var values = Environment.GetEnvironmentVariable("LITERT_AB_VALUES")!.Split(',').Select(v => Convert.ChangeType(v, field.FieldType, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
    var abTimes = values.Select(_ => new List<double>()).ToArray();
    double abSecs = double.Parse(Environment.GetEnvironmentVariable("LITERT_AB_SECS") ?? "10", System.Globalization.CultureInfo.InvariantCulture);
    var abSw = Stopwatch.StartNew();
    for (int blk = 0; abSw.Elapsed.TotalSeconds < abSecs; blk++)
    {
        int k = blk % values.Length;
        field.SetValue(null, values[k]);
        invoke();
        for (int r = 0; r < 20; r++)
        {
            long t0 = Stopwatch.GetTimestamp();
            invoke();
            abTimes[k].Add(Stopwatch.GetElapsedTime(t0).TotalMicroseconds);
        }
    }
    string abOut = Environment.GetEnvironmentVariable("LITERT_AB_OUT") ?? "ab";
    for (int k = 0; k < values.Length; k++)
        File.WriteAllLines($"{abOut}.{k}.txt", abTimes[k].Select(t => t.ToString("F1", System.Globalization.CultureInfo.InvariantCulture)));
}
var times = buffer[..count];
numRuns = count;
// LITERT_BENCH_TIMES=<file>: per-invoke times in run order (us, one per line), for latency distributions.
if (Environment.GetEnvironmentVariable("LITERT_BENCH_TIMES") is { Length: > 0 } timesPath)
    File.WriteAllLines(timesPath, times.Select(t => t.ToString("F1", System.Globalization.CultureInfo.InvariantCulture)));
int gcs = GC.CollectionCount(0) - gc0;
Array.Sort(times);
var (arena, persistent) = interpreter.GetMemoryAllocInfo();
Console.WriteLine($"Graph: [{graph}]  #threads used: [{numThreads}]");
Console.WriteLine($"Initialized session in {initMs:F3}ms. First inference: {firstMs * 1000:F0}us");
Console.WriteLine($"count={numRuns} first={times[0]:F0} curr={times[^1]:F0} min={times[0]:F0} max={times[^1]:F0} avg={times.Average():F1} median={times[numRuns / 2]:F0} (us)");
Console.WriteLine($"Managed allocations per invoke: {allocPerRun} bytes, gen0 GCs during timed runs: {gcs}");
Console.WriteLine($"Arena: {arena / 1024.0 / 1024.0:F3} MB, persistent arena: {persistent / 1024.0 / 1024.0:F3} MB");

if (profile)
{
    // Per-op times from real invokes, recorded by a BufferedProfiler (like benchmark_model's op profiling).
    var sg = runner?.Subgraph ?? interpreter.PrimarySubgraph;
    var plan = sg.ExecutionPlan;
    int profRuns = Math.Max(10, Math.Min(numRuns, 200));
    var profiler = new LiteRT.Runtime.Profiling.BufferedProfiler((uint)((plan.Count + 4) * profRuns + 16), allowDynamicBufferIncrease: true);
    interpreter.SetProfiler(profiler);
    profiler.StartProfiling();
    for (int r = 0; r < profRuns; r++) invoke();
    profiler.StopProfiling();
    interpreter.SetProfiler(null);
    // Events carry their subgraph's index in ExtraEventMetadata: keep the profiled subgraph's (a signature may run in
    // subgraph 1 or later).
    int sgIndex = 0;
    while (sgIndex < interpreter.SubgraphsSize && !ReferenceEquals(interpreter.Subgraph(sgIndex), sg)) sgIndex++;
    var perOp = new Dictionary<string, (double us, int count)>();
    var perNode = new Dictionary<long, double>();
    foreach (var e in profiler.GetProfileEvents())
    {
        if (e.EventType != LiteRT.Runtime.Profiling.ProfileEventType.OperatorInvokeEvent || e.ExtraEventMetadata != sgIndex) continue;
        var cur = perOp.GetValueOrDefault(e.Tag);
        perOp[e.Tag] = (cur.us + e.ElapsedTime, cur.count + 1);
        perNode[e.EventMetadata] = perNode.GetValueOrDefault(e.EventMetadata) + e.ElapsedTime;
    }
    string Describe(long ni)
    {
        var (node, reg) = sg.NodeAndRegistration((int)ni);
        return $"node {ni} {reg.OpName} in={string.Join(",", node.Inputs.ToArray().Select(i => i < 0 ? "-" : $"{sg.Tensor(i).Type}[{string.Join("x", sg.Tensor(i).Dims)}]"))} out=[{string.Join("x", sg.Tensor(node.Outputs[0]).Dims)}]";
    }
    if (Environment.GetEnvironmentVariable("LITERT_PROFILE_NODES") is { } top)
    {
        Console.WriteLine("Slowest nodes (us per invoke):");
        foreach (var kv in perNode.OrderByDescending(x => x.Value).Take(int.Parse(top))) Console.WriteLine($"  {kv.Value / profRuns,9:F1}  {Describe(kv.Key)}");
    }
    if (Environment.GetEnvironmentVariable("LITERT_ALLOC_NODES") == "1")
        foreach (int ni in plan)
        {
            var (node, reg) = sg.NodeAndRegistration(ni);
            reg.Invoke!(sg.Context, node);
            long a1 = GC.GetAllocatedBytesForCurrentThread();
            for (int r = 0; r < 10; r++) reg.Invoke!(sg.Context, node);
            long nodeAlloc = (GC.GetAllocatedBytesForCurrentThread() - a1) / 10;
            if (nodeAlloc > 0) Console.WriteLine($"  {Describe(ni)}: {nodeAlloc} B/invoke");
        }
    double total = perOp.Values.Sum(v => v.us) / profRuns;
    Console.WriteLine($"Per-op-type time over {profRuns} profiled invokes (us per invoke, % of op time, nodes):");
    foreach (var kv in perOp.OrderByDescending(k => k.Value.us))
        Console.WriteLine($"  {kv.Key,-24} {kv.Value.us / profRuns,10:F1} {100 * kv.Value.us / profRuns / Math.Max(total, 1e-9),6:F1}%  {kv.Value.count / profRuns,4}");
}
return 0;
