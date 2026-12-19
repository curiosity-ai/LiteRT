// Port of tflite/tools/benchmark/benchmark_model (subset): times model invocations.
// Usage: LiteRT.BenchmarkModel --graph=<model.tflite> [--num_threads=N] [--num_runs=N] [--warmup_runs=N]
using System.Diagnostics;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;

string? graph = null;
int numThreads = 1, numRuns = 50, warmup = 100;
bool profile = false;
foreach (var a in args)
{
    if (a.StartsWith("--graph=")) graph = a[8..];
    else if (a.StartsWith("--num_threads=")) numThreads = int.Parse(a[14..]);
    else if (a.StartsWith("--num_runs=")) numRuns = int.Parse(a[11..]);
    else if (a.StartsWith("--warmup_runs=")) warmup = int.Parse(a[14..]);
    else if (a == "--enable_op_profiling=true") profile = true;
}
if (graph == null)
{
    Console.Error.WriteLine("Usage: --graph=<model.tflite> [--num_threads=N] [--num_runs=N] [--warmup_runs=N] [--enable_op_profiling=true]");
    return 1;
}

var initSw = Stopwatch.StartNew();
using var model = FlatBufferModel.BuildFromFile(graph);
var reporter = new DefaultErrorReporter { WriteToStderr = true };
using var interpreter = new InterpreterBuilder(model, new BuiltinOpResolver(), reporter).SetNumThreads(numThreads).Build();
if (interpreter.AllocateTensors() != TfLiteStatus.Ok) return 2;
double initMs = initSw.Elapsed.TotalMilliseconds;

// Fill inputs with deterministic pseudo-random data.
var rng = new Random(42);
for (int i = 0; i < interpreter.Inputs.Count; i++)
{
    var t = interpreter.InputTensor(i);
    if (t.Type == TfLiteType.Float32) { var s = t.AsSpan<float>(); for (int k = 0; k < s.Length; k++) s[k] = (float)(rng.NextDouble() * 2 - 1); }
    else rng.NextBytes(t.AsBytes());
}

var firstSw = Stopwatch.StartNew();
if (interpreter.Invoke() != TfLiteStatus.Ok) return 3;
double firstMs = firstSw.Elapsed.TotalMilliseconds;
for (int i = 0; i < warmup; i++) interpreter.Invoke();

long alloc0 = GC.GetTotalAllocatedBytes(true);
int gc0 = GC.CollectionCount(0);
var times = new double[numRuns];
for (int i = 0; i < numRuns; i++)
{
    var sw = Stopwatch.StartNew();
    interpreter.Invoke();
    times[i] = sw.Elapsed.TotalMilliseconds * 1000;
}
long allocPerRun = (GC.GetTotalAllocatedBytes(true) - alloc0) / numRuns;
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
    var plan = interpreter.ExecutionPlan;
    var sg = interpreter.PrimarySubgraph;
    var perOp = new Dictionary<string, double>();
    var allocOp = new Dictionary<string, long>();
    var perNode = new List<(double us, string desc)>();
    // Re-run node by node is not possible through the public API; approximate per-op cost by timing kernels.
    foreach (int ni in plan)
    {
        var (node, reg) = sg.NodeAndRegistration(ni);
        var sw = Stopwatch.StartNew();
        long a0 = GC.GetAllocatedBytesForCurrentThread();
        for (int r = 0; r < 10; r++) reg.Invoke!(sg.Context, node);
        long a1 = GC.GetAllocatedBytesForCurrentThread();
        for (int r = 0; r < 10; r++) reg.Invoke!(sg.Context, node);
        perOp[reg.OpName] = perOp.GetValueOrDefault(reg.OpName) + sw.Elapsed.TotalMilliseconds * 50;
        long nodeAlloc = (GC.GetAllocatedBytesForCurrentThread() - a1) / 10;
        perNode.Add((sw.Elapsed.TotalMilliseconds * 50, $"node {ni} {reg.OpName} in={string.Join(",", node.Inputs.ToArray().Select(i => i < 0 ? "-" : $"{sg.Tensor(i).Type}[{string.Join("x", sg.Tensor(i).Dims)}]"))} out=[{string.Join("x", sg.Tensor(node.Outputs[0]).Dims)}]"));
        allocOp[reg.OpName] = allocOp.GetValueOrDefault(reg.OpName) + nodeAlloc;
        if (nodeAlloc > 0 && Environment.GetEnvironmentVariable("LITERT_ALLOC_NODES") == "1")
            Console.WriteLine($"  node {ni} {reg.OpName}: {nodeAlloc} B/invoke  in={string.Join(",", node.Inputs.ToArray().Select(i => i < 0 ? "-" : $"{sg.Tensor(i).Type}[{string.Join("x", sg.Tensor(i).Dims)}]"))}");
    }
    if (Environment.GetEnvironmentVariable("LITERT_PROFILE_NODES") is { } top)
    {
        Console.WriteLine("Slowest nodes (us per invoke):");
        foreach (var (us, desc) in perNode.OrderByDescending(x => x.us).Take(int.Parse(top))) Console.WriteLine($"  {us,9:F1}  {desc}");
    }
    Console.WriteLine("Per-op-type time (us, avg per invoke):");
    foreach (var kv in perOp.OrderByDescending(k => k.Value)) Console.WriteLine($"  {kv.Key,-24} {kv.Value,10:F1}   alloc/invoke (calling thread): {allocOp[kv.Key]} B");
}
return 0;
