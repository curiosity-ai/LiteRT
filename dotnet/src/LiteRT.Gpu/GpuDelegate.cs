// Port of tflite/delegates/gpu/delegate.cc (TfLiteGpuDelegateV2: Prepare -> GetOpsToReplace -> delegate kernel
// with an InferenceContext per partition) and delegate_options.h (TfLiteGpuDelegateOptionsV2, subset).
using LiteRT.Gpu.Cl;
using LiteRT.Gpu.Common;
using LiteRT.Gpu.Tasks;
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

    /// <summary>
    /// Upstream <c>is_precision_loss_allowed</c>: -1 (default) uses the inference priorities; 0 means MAX_PRECISION
    /// first (F32), anything else MIN_LATENCY first (F16 where the device supports it).
    /// </summary>
    public int IsPrecisionLossAllowed { get; set; } = -1;

    /// <summary>Upstream <c>inference_priority1..3</c> (defaults MAX_PRECISION, AUTO, AUTO as TfLiteGpuDelegateOptionsV2Default).</summary>
    public GpuInferencePriority InferencePriority1 { get; set; } = GpuInferencePriority.MaxPrecision;
    public GpuInferencePriority InferencePriority2 { get; set; } = GpuInferencePriority.Auto;
    public GpuInferencePriority InferencePriority3 { get; set; } = GpuInferencePriority.Auto;

    /// <summary>
    /// Port extension: only OpenCL devices this accepts are used (e.g. one with cl_khr_fp16 when several OpenCL
    /// platforms are installed). Upstream takes the first GPU.
    /// </summary>
    public Func<GpuInfo, bool>? DeviceFilter { get; set; }

    /// <summary>
    /// The calculation precision these options select on a device (delegate.cc's InferenceOptions from
    /// is_precision_loss_allowed / the priorities, then cl/api.cc ResolveAutoPriority and GetPrecision).
    /// </summary>
    public CalculationsPrecision PrecisionFor(GpuInfo device)
    {
        GpuInferencePriority p1, p2 = GpuInferencePriority.Auto, p3 = GpuInferencePriority.Auto;
        if (IsPrecisionLossAllowed == -1) (p1, p2, p3) = (InferencePriority1, InferencePriority2, InferencePriority3);
        else p1 = IsPrecisionLossAllowed == 0 ? GpuInferencePriority.MaxPrecision : GpuInferencePriority.MinLatency;
        if (!GpuPrecision.IsValid(p1, p2, p3)) throw new GpuDelegateException("Invalid inference priorities.");
        (p1, p2, p3) = GpuPrecision.ResolveAutoPriority(p1, p2, p3);
        return GpuPrecision.Select(device, p1, p2, p3);
    }
}

/// <summary>Port of the GPU delegate (OpenCL backend).</summary>
public sealed class GpuDelegate : TfLiteDelegate, IDisposable
{
    private readonly GpuDelegateOptions _options;
    private GpuEnvironment? _env;
    private readonly List<DelegateKernel> _kernels = [];

    private readonly bool _sharedEnv;

    public GpuDelegate(GpuDelegateOptions? options = null) => _options = options ?? new GpuDelegateOptions();

    /// <summary>
    /// A delegate on an existing OpenCL environment (not disposed with the delegate), so device buffers created in
    /// that environment can be bound to tensors (<see cref="RegisterBuffer"/>).
    /// </summary>
    public GpuDelegate(GpuDelegateOptions? options, GpuEnvironment sharedEnvironment) : this(options)
    {
        _env = sharedEnvironment;
        _sharedEnv = true;
    }

    public GpuEnvironment Environment => _env ??= GpuEnvironment.Create(_options.AllowNonGpuDevices, accept: _options.DeviceFilter);

    /// <summary>The calculation precision of the delegate's kernels (cl/api.cc GetPrecision for its device).</summary>
    public CalculationsPrecision Precision => _options.PrecisionFor(Environment.Device.Info);

    // ---- buffer handles (TfLite buffer-handle API over OpenCL buffers) ----

    private readonly Dictionary<int, (nint Memory, long Bytes)> _handles = [];
    private int _nextHandle;

    /// <summary>
    /// Registers a device buffer of this delegate's OpenCL context holding a tensor's bytes in TfLite (BHWC) order and
    /// returns a buffer handle for <c>Interpreter.SetBufferHandle</c>. A delegated partition then reads such an input
    /// and writes such an output on the device, with no host copy; the tensor's CPU data is stale until
    /// <c>EnsureTensorDataIsReadable</c>. Port note: upstream's OpenCL delegate binds external buffers through
    /// cl/api.h (InferenceRunner::SetInputObject / SetOutputObject); the port uses the TfLite buffer-handle API.
    /// The caller keeps the memory alive while the handle is in use.
    /// </summary>
    public int RegisterBuffer(nint clMemory, long bytes)
    {
        int h = _nextHandle++;
        _handles[h] = (clMemory, bytes);
        return h;
    }

    internal bool TryGetBuffer(TfLiteTensor t, out nint memory)
    {
        memory = 0;
        if (t.Delegate != this || t.BufferHandle == TfLiteConstants.NullBufferHandle || t.Type != TfLiteType.Float32) return false;
        if (!_handles.TryGetValue(t.BufferHandle, out var b) || b.Bytes < t.Bytes) return false;
        memory = b.Memory;
        return true;
    }

    public override unsafe TfLiteStatus CopyFromBufferHandle(TfLiteContext context, int bufferHandle, TfLiteTensor tensor)
    {
        if (!_handles.TryGetValue(bufferHandle, out var b) || b.Bytes < tensor.Bytes) return TfLiteStatus.DelegateDataNotFound;
        if (tensor.Bytes > 0) Environment.Queue.EnqueueReadBuffer(b.Memory, tensor.Bytes, tensor.Data);
        return TfLiteStatus.Ok;
    }

    public override unsafe TfLiteStatus CopyToBufferHandle(TfLiteContext context, int bufferHandle, TfLiteTensor tensor)
    {
        if (!_handles.TryGetValue(bufferHandle, out var b) || b.Bytes < tensor.Bytes) return TfLiteStatus.DelegateDataNotFound;
        if (tensor.Bytes > 0) Environment.Queue.EnqueueWriteBuffer(b.Memory, tensor.Bytes, tensor.Data);
        return TfLiteStatus.Ok;
    }

    public override void FreeBufferHandle(TfLiteContext context, ref int bufferHandle)
    {
        _handles.Remove(bufferHandle);
        bufferHandle = TfLiteConstants.NullBufferHandle;
    }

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
            _ = Precision;
        }
        catch (Exception e) when (e is GpuException or GpuDelegateException)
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
        if (!_sharedEnv) _env?.Dispose();
        _env = null;
        _handles.Clear();
    }

    /// <summary>One delegated partition: its graph and inference context.</summary>
    private sealed class DelegateKernel : IDisposable
    {
        private readonly InferenceContext _context;
        private readonly GpuDelegate _delegate;
        public InferenceContext Context => _context;

        public DelegateKernel(GpuDelegate d, TfLiteContext c, TfLiteDelegateParams p)
        {
            _delegate = d;
            try
            {
                var graph = ModelBuilder.BuildModel(c, p, d._options.EnableQuantizedInference, out var map);
                _context = new InferenceContext(d.Environment, graph, map, p.OutputTensors, d.Precision);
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
                _context.Run(c, _delegate);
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
