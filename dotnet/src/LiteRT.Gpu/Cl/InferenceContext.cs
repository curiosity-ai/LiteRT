// Port of tflite/delegates/gpu/cl/inference_context.{h,cc} (simplified): one device buffer per graph value,
// programs compiled once per distinct source, arguments bound at build time, host <-> device conversion of the
// partition's inputs / outputs.
// Intermediate values share device buffers like upstream (memory_management, GREEDY_BEST).
// Port note: upstream converts layouts on the GPU (converter kernels in cl/api.cc); the port converts on the host.
using LiteRT.Gpu.Common;
using LiteRT.Gpu.Tasks;
using LiteRT.Runtime;

namespace LiteRT.Gpu.Cl;

public sealed unsafe class InferenceContext : IDisposable
{
    private readonly GpuEnvironment _env;
    private readonly GraphFloat32 _graph;
    private readonly Dictionary<Value, ClBuffer> _buffers = [];
    private readonly List<ClBuffer> _constBuffers = [];
    private readonly List<(GpuOperation Op, ClKernel Kernel)> _ops = [];
    private readonly Dictionary<string, ClProgram> _programs = [];
    private readonly List<(Value Value, int TensorIndex, float[] Staging)> _inputs = [], _outputs = [];
    /// <summary>Host-order float copies of non-float32 partition inputs / outputs (bool, int32, float16).</summary>
    private float[] _hostScratch = [];

    public InferenceContext(GpuEnvironment env, GraphFloat32 graph, IReadOnlyDictionary<int, Value> tensorToValue, int[] outputTensors)
    {
        _env = env;
        _graph = graph;
        try
        {
            var outputSet = new HashSet<int>(outputTensors);
            // Intermediate values share buffers (cl/inference_context.cc AllocateBufferBasedTensors: usage
            // records from producer to last consumer, GREEDY_BEST); constants and the partition's inputs and
            // outputs get their own.
            var taskOf = new Dictionary<Node, int>();
            for (int i = 0; i < graph.Nodes.Count; i++) taskOf[graph.Nodes[i]] = i;
            var shared = new List<Value>();
            var records = new List<TensorUsageRecord>();
            foreach (var v in graph.Values)
            {
                if (v.Consumers.Count == 0 && v.Producer == null && !outputSet.Contains(v.TensorIndex)) continue;
                var s = v.Shape;
                long bytes = (long)s.Slices * s.H * s.W * s.B * 4 * sizeof(float);
                if (v.ConstData != null)
                {
                    var dev = ToDevice(v.ConstData, s);
                    _buffers[v] = Own(ClBuffer.Create<float>(env.Context, dev, readOnly: true));
                }
                else if (v.Producer == null || outputSet.Contains(v.TensorIndex)) _buffers[v] = Own(new ClBuffer(env.Context, bytes));
                else
                {
                    int first = taskOf[v.Producer], last = first;
                    foreach (var c in v.Consumers) last = Math.Max(last, taskOf[c]);
                    shared.Add(v);
                    records.Add(new TensorUsageRecord(bytes, first, last));
                }
            }
            var assignment = MemoryManagement.AssignObjectsToTensors(records, MemoryStrategy.GreedyBest);
            var objects = assignment.ObjectSizes.Select(size => Own(new ClBuffer(env.Context, size))).ToList();
            for (int i = 0; i < shared.Count; i++) _buffers[shared[i]] = objects[assignment.ObjectIds[i]];
            SharedBytes = assignment.TotalSize;
            UnsharedBytes = records.Sum(r => r.TensorSize);
            foreach (var v in graph.Inputs)
                if (v.TensorIndex >= 0 && v.Consumers.Count > 0)
                    _inputs.Add((v, v.TensorIndex, new float[(long)v.Shape.Slices * v.Shape.H * v.Shape.W * v.Shape.B * 4]));
            foreach (int t in outputTensors)
            {
                var v = tensorToValue[t];
                _outputs.Add((v, t, new float[(long)v.Shape.Slices * v.Shape.H * v.Shape.W * v.Shape.B * 4]));
            }
            foreach (var node in graph.Nodes)
            {
                var op = OperationSelector.FromNode(node);
                if (!_programs.TryGetValue(op.Code, out var program))
                {
                    program = new ClProgram(env.Context, op.Code);
                    _programs[op.Code] = program;
                }
                var kernel = new ClKernel(program, "main_function", env.Device);
                Bind(op, kernel);
                _ops.Add((op, kernel));
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public IReadOnlyList<GpuOperation> Operations => _ops.Select(o => o.Op).ToList();

    /// <summary>Device bytes of the shared intermediate buffers, and what one buffer per value would take.</summary>
    public long SharedBytes { get; }
    public long UnsharedBytes { get; }

    private readonly List<ClBuffer> _owned = [];

    private ClBuffer Own(ClBuffer b)
    {
        _owned.Add(b);
        return b;
    }

    private void Bind(GpuOperation op, ClKernel kernel)
    {
        kernel.ResetBindingCounter();
        foreach (var a in op.Args)
        {
            switch (a)
            {
                case TensorArg t: kernel.SetMemoryAuto(_buffers[t.Value].Handle); break;
                case ConstBufferArg c:
                {
                    var b = ClBuffer.Create<float>(_env.Context, c.Data, readOnly: true);
                    _constBuffers.Add(b);
                    kernel.SetMemoryAuto(b.Handle);
                    break;
                }
                case IntArg i: kernel.SetBytesAuto(i.V); break;
                case FloatArg f: kernel.SetBytesAuto(f.V); break;
                case Int4Arg i4:
                {
                    var v = new Int4(i4.X, i4.Y, i4.Z, i4.W);
                    kernel.SetBytesAuto(v);
                    break;
                }
                default: throw new GpuDelegateException($"Unknown kernel argument {a}.");
            }
        }
    }

    private struct Int4(int x, int y, int z, int w)
    {
        public int X = x, Y = y, Z = z, W = w;
    }

    /// <summary>Uploads the partition inputs, runs every operation, downloads the outputs into the TfLite tensors.</summary>
    public void Run(TfLiteContext context)
    {
        foreach (var (v, ti, staging) in _inputs)
        {
            var t = context.GetTensor(ti);
            ToDevice(HostFloats(t), v.Shape, staging);
            _buffers[v].Write<float>(_env.Queue, staging);
        }
        foreach (var (op, kernel) in _ops)
        {
            var g = op.Grid;
            var wg = op.WorkGroup;
            _env.Queue.Dispatch(kernel, ((g.X + wg.X - 1) / wg.X, (g.Y + wg.Y - 1) / wg.Y, (g.Z + wg.Z - 1) / wg.Z), wg);
        }
        foreach (var (v, ti, staging) in _outputs)
        {
            _buffers[v].Read<float>(_env.Queue, staging);
            var t = context.GetTensor(ti);
            if (t.Type == TfLiteType.Float32)
            {
                FromDevice(staging, v.Shape, t.AsSpan<float>());
                continue;
            }
            var host = Scratch(t.NumElements);
            FromDevice(staging, v.Shape, host);
            StoreHost(host, t);
        }
    }

    private Span<float> Scratch(long n)
    {
        if (_hostScratch.Length < n) _hostScratch = new float[n];
        return _hostScratch.AsSpan(0, (int)n);
    }

    /// <summary>A tensor's elements as float: float32 in place, other device types converted (bool = 0 / 1).</summary>
    private ReadOnlySpan<float> HostFloats(TfLiteTensor t)
    {
        if (t.Type == TfLiteType.Float32) return t.AsSpan<float>();
        var h = Scratch(t.NumElements);
        switch (t.Type)
        {
            case TfLiteType.Float16: { var src = t.AsSpan<Half>(); for (int i = 0; i < h.Length; i++) h[i] = (float)src[i]; break; }
            case TfLiteType.Int32: { var src = t.AsSpan<int>(); for (int i = 0; i < h.Length; i++) h[i] = src[i]; break; }
            case TfLiteType.Bool: { var src = t.AsBytes(); for (int i = 0; i < h.Length; i++) h[i] = src[i] != 0 ? 1 : 0; break; }
            // quantization_util.cc DequantizeInputs: optimized_ops::Dequantize, scale · (q − zero_point).
            case TfLiteType.Int8:
            {
                var src = t.AsSpan<sbyte>(); float scale = t.Params.Scale; int zp = t.Params.ZeroPoint;
                for (int i = 0; i < h.Length; i++) h[i] = scale * (src[i] - zp);
                break;
            }
            case TfLiteType.UInt8:
            {
                var src = t.AsBytes(); float scale = t.Params.Scale; int zp = t.Params.ZeroPoint;
                for (int i = 0; i < h.Length; i++) h[i] = scale * (src[i] - zp);
                break;
            }
            default: throw new GpuDelegateException($"Unsupported GPU tensor type {t.Type}.");
        }
        return h;
    }

    /// <summary>
    /// Device floats back to a tensor of another type. Port note: the device keeps bool / int32 values as floats
    /// (exact for integers up to 2^24); upstream uses typed device tensors for them.
    /// </summary>
    private static void StoreHost(ReadOnlySpan<float> h, TfLiteTensor t)
    {
        switch (t.Type)
        {
            case TfLiteType.Float16: { var d = t.AsSpan<Half>(); for (int i = 0; i < h.Length; i++) d[i] = (Half)h[i]; break; }
            case TfLiteType.Int32: { var d = t.AsSpan<int>(); for (int i = 0; i < h.Length; i++) d[i] = (int)h[i]; break; }
            case TfLiteType.Bool: { var d = t.AsBytes(); for (int i = 0; i < h.Length; i++) d[i] = h[i] != 0 ? (byte)1 : (byte)0; break; }
            // quantization_util.cc QuantizeOutputs: optimized_ops::AffineQuantize, round(x / scale) + zero_point clamped.
            case TfLiteType.Int8: { var d = t.AsSpan<sbyte>(); for (int i = 0; i < h.Length; i++) d[i] = (sbyte)AffineQuantize(h[i], t, -128, 127); break; }
            case TfLiteType.UInt8: { var d = t.AsBytes(); for (int i = 0; i < h.Length; i++) d[i] = (byte)AffineQuantize(h[i], t, 0, 255); break; }
            default: throw new GpuDelegateException($"Unsupported GPU tensor type {t.Type}.");
        }
    }

    private static int AffineQuantize(float x, TfLiteTensor t, int min, int max) =>
        Math.Clamp((int)LiteRT.Runtime.Kernels.Internal.QuantizationUtil.TfLiteRound(x / t.Params.Scale) + t.Params.ZeroPoint, min, max);

    /// <summary>BHWC (host) -> slices (device): element (b, y, x, c) goes to float ((s*H + y)*W + x)*B + b)*4 + c%4.</summary>
    public static float[] ToDevice(ReadOnlySpan<float> src, BHWC s)
    {
        var dst = new float[(long)s.Slices * s.H * s.W * s.B * 4];
        ToDevice(src, s, dst);
        return dst;
    }

    public static void ToDevice(ReadOnlySpan<float> src, BHWC s, Span<float> dst)
    {
        dst.Clear();
        for (int b = 0; b < s.B; b++)
            for (int y = 0; y < s.H; y++)
                for (int x = 0; x < s.W; x++)
                {
                    int hostBase = ((b * s.H + y) * s.W + x) * s.C;
                    for (int c = 0; c < s.C; c++)
                        dst[((((c >> 2) * s.H + y) * s.W + x) * s.B + b) * 4 + (c & 3)] = src[hostBase + c];
                }
    }

    public static void FromDevice(ReadOnlySpan<float> src, BHWC s, Span<float> dst)
    {
        for (int b = 0; b < s.B; b++)
            for (int y = 0; y < s.H; y++)
                for (int x = 0; x < s.W; x++)
                {
                    int hostBase = ((b * s.H + y) * s.W + x) * s.C;
                    for (int c = 0; c < s.C; c++)
                        dst[hostBase + c] = src[((((c >> 2) * s.H + y) * s.W + x) * s.B + b) * 4 + (c & 3)];
                }
    }

    public void Dispose()
    {
        foreach (var (_, k) in _ops) k.Dispose();
        _ops.Clear();
        foreach (var p in _programs.Values) p.Dispose();
        _programs.Clear();
        foreach (var b in _owned) b.Dispose();
        _owned.Clear();
        _buffers.Clear();
        foreach (var b in _constBuffers) b.Dispose();
        _constBuffers.Clear();
    }
}
