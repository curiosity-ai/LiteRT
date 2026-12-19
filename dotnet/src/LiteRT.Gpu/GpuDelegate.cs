// Port of tflite/delegates/gpu/delegate.cc (TfLiteGpuDelegateV2: Prepare -> GetOpsToReplace -> delegate kernel
// with an InferenceContext per partition) and delegate_options.h (TfLiteGpuDelegateOptionsV2, subset).
using LiteRT.Gpu.Cl;
using LiteRT.Gpu.Common;
using LiteRT.Runtime;

namespace LiteRT.Gpu;

/// <summary>Port of <c>TfLiteGpuDelegateOptionsV2</c> (the options the port implements).</summary>
public sealed class GpuDelegateOptions
{
    /// <summary>Upstream <c>max_delegated_partitions</c> (default 1: the largest supported partition).</summary>
    public int MaxDelegatedPartitions { get; set; } = 1;

    /// <summary>
    /// Port extension: accept non-GPU OpenCL devices (e.g. pocl's CPU device) when there is no GPU, for validation
    /// on machines without one. Upstream only uses GPU devices.
    /// </summary>
    public bool AllowNonGpuDevices { get; set; }

    /// <summary>
    /// Upstream <c>TFLITE_GPU_EXPERIMENTAL_FLAGS_ENABLE_QUANT</c> (on in TfLiteGpuDelegateOptionsV2Default): quantized
    /// models run on the GPU in float, with int8 / uint8 partition inputs dequantized, outputs quantized, and
    /// QUANTIZE_AND_DEQUANTIZE after every op whose output is quantized.
    /// </summary>
    public bool EnableQuantizedInference { get; set; } = true;
}

/// <summary>Port of the GPU delegate (OpenCL backend).</summary>
public sealed class GpuDelegate : TfLiteDelegate, IDisposable
{
    private readonly GpuDelegateOptions _options;
    private GpuEnvironment? _env;
    private readonly List<DelegateKernel> _kernels = [];

    public GpuDelegate(GpuDelegateOptions? options = null) => _options = options ?? new GpuDelegateOptions();

    public GpuEnvironment Environment => _env ??= GpuEnvironment.Create(_options.AllowNonGpuDevices);

    /// <summary>Nodes the last Prepare delegated, and the reasons other nodes were rejected (for diagnostics).</summary>
    public IReadOnlyList<int> DelegatedNodes { get; private set; } = [];
    public IReadOnlyDictionary<int, string> RejectedNodes { get; private set; } = new Dictionary<int, string>();

    /// <summary>Device bytes of intermediate values across the delegate's partitions: shared, and one buffer each.</summary>
    /// <summary>GPU operations across the delegate's partitions, after the graph transformations.</summary>
    public IReadOnlyList<string> Operations => _kernels.SelectMany(k => k.Context.Operations.Select(o => o.GetType().Name)).ToList();

    public (long Shared, long Unshared) IntermediateBytes =>
        (_kernels.Sum(k => k.Context.SharedBytes), _kernels.Sum(k => k.Context.UnsharedBytes));

    public override TfLiteStatus Prepare(TfLiteContext context)
    {
        // GetOpsToReplace: supported nodes, partitioned, keeping the largest MaxDelegatedPartitions partitions.
        var supported = new List<int>();
        var rejected = new Dictionary<int, string>();
        foreach (int n in context.GetExecutionPlan())
        {
            var (node, reg) = context.GetNodeAndRegistration(n);
            if (ModelBuilder.IsNodeSupported(context, node, reg, _options.EnableQuantizedInference, out var why)) supported.Add(n);
            else rejected[n] = why ?? "";
        }
        RejectedNodes = rejected;
        var s = context.PreviewDelegatePartitioning(supported, out var partitions);
        if (s != TfLiteStatus.Ok) return s;
        var chosen = partitions.OrderByDescending(p => p.NodesToReplace.Length).Take(Math.Max(1, _options.MaxDelegatedPartitions))
            .SelectMany(p => p.NodesToReplace).Order().ToList();
        DelegatedNodes = chosen;
        if (chosen.Count == 0) return TfLiteStatus.Ok;
        try
        {
            _ = Environment;
        }
        catch (GpuException e)
        {
            context.ReportError($"GPU delegate: {e.Message}");
            return TfLiteStatus.DelegateError;
        }
        var registration = new TfLiteRegistration
        {
            CustomName = "TfLiteGpuDelegateV2",
            Init = (c, node, _) =>
            {
                var k = new DelegateKernel(this, c, (TfLiteDelegateParams)node.BuiltinData!);
                _kernels.Add(k);
                return k;
            },
            Free = (c, data) =>
            {
                if (data is DelegateKernel k)
                {
                    _kernels.Remove(k);
                    k.Dispose();
                }
            },
            Prepare = (c, node) => TfLiteStatus.Ok,
            Invoke = (c, node) => ((DelegateKernel)node.UserData!).Invoke(c),
        };
        return context.ReplaceNodeSubsetsWithDelegateKernels(registration, chosen, this);
    }

    public void Dispose()
    {
        foreach (var k in _kernels) k.Dispose();
        _kernels.Clear();
        _env?.Dispose();
        _env = null;
    }

    /// <summary>One delegated partition: its graph and inference context.</summary>
    private sealed class DelegateKernel : IDisposable
    {
        private readonly InferenceContext _context;
        public InferenceContext Context => _context;

        public DelegateKernel(GpuDelegate d, TfLiteContext c, TfLiteDelegateParams p)
        {
            try
            {
                var graph = ModelBuilder.BuildModel(c, p, d._options.EnableQuantizedInference, out var map);
                _context = new InferenceContext(d.Environment, graph, map, p.OutputTensors);
            }
            catch (Exception e) when (e is GpuException or GpuDelegateException)
            {
                throw new TfLiteException($"GPU delegate: {e.Message}", TfLiteStatus.DelegateError);
            }
        }

        public TfLiteStatus Invoke(TfLiteContext c)
        {
            try
            {
                _context.Run(c);
                return TfLiteStatus.Ok;
            }
            catch (GpuException e)
            {
                c.ReportError($"GPU delegate: {e.Message}");
                return TfLiteStatus.Error;
            }
        }

        public void Dispose() => _context.Dispose();
    }
}
