// Port of tflite/delegates/gpu/cl/inference_context.{h,cc} (simplified): one device buffer per graph value,
// programs compiled once per distinct source, arguments bound at build time, host <-> device conversion of the
// partition's inputs / outputs.
// Intermediate values share device buffers like upstream (memory_management, GREEDY_BEST).
// Partition inputs / outputs are converted between the host's BHWC layout and the device's slice layout on the GPU
// (like the converter kernels of cl/api.cc): the host copies flat BHWC floats, a converter kernel reorders them.
// Precision: the context is built for one CalculationsPrecision (cl/api.cc GetPrecision); in F32_F16 / F16 tensors
// are stored in half (DeduceDataTypeFromPrecision), constants are rounded to half on the host (upstream's
// half(float), round to nearest even) and the converters round partition inputs to half on the device.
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
    private readonly List<IoBinding> _inputs = [], _outputs = [];
    private ClProgram? _converterProgram;

    /// <summary>
    /// A partition input or output: <see cref="Flat"/> holds the tensor's floats in host (BHWC) order and
    /// <see cref="Converter"/> moves them to / from the value's slice-layout buffer.
    /// </summary>
    private sealed class IoBinding(Value value, int tensorIndex, ClBuffer flat, ClKernel converter, int total)
    {
        public readonly Value Value = value;
        public readonly int TensorIndex = tensorIndex;
        public readonly ClBuffer Flat = flat;
        public readonly ClKernel Converter = converter;
        public readonly int Total = total;
    }

    /// <summary>
    /// Converter kernels (port of the BHWC &lt;-&gt; tensor converters of cl/api.cc / tensor_type_util): one work item per
    /// destination element; lanes past the channel count are written as zero. <c>_f16</c> variants (half storage) round
    /// to nearest even on the way in and widen exactly on the way out.
    /// </summary>
    internal static string ConverterSource(bool half) => Converters("float", "") + (half ? "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n" + Converters("half", "_f16") : "");

    private static string Converters(string t, string suffix) => $$"""
        __kernel void bhwc_to_slices{{suffix}}(__global const float* src, __global {{t}}* dst, int B, int H, int W, int C, int total) {
          int i = get_global_id(0);
          if (i >= total) return;
          int lane = i & 3, r = i >> 2;
          int b = r % B; r /= B;
          int x = r % W; r /= W;
          int y = r % H;
          int c = (r / H) * 4 + lane;
          dst[i] = c < C ? ({{t}})src[((b * H + y) * W + x) * C + c] : ({{t}})0.0f;
        }
        __kernel void slices_to_bhwc{{suffix}}(__global const {{t}}* src, __global float* dst, int B, int H, int W, int C, int total) {
          int i = get_global_id(0);
          if (i >= total) return;
          int c = i % C, r = i / C;
          int x = r % W; r /= W;
          int y = r % H;
          int b = r / H;
          dst[i] = (float)src[((((c >> 2) * H + y) * W + x) * B + b) * 4 + (c & 3)];
        }

        """;

    /// <summary>The context's precision.</summary>
    public CalculationsPrecision Precision { get; }

    /// <summary>Whether a value's device buffer holds half (the F16 precisions, except float-stored integer values).</summary>
    private bool IsHalf(Value v) => GpuPrecision.StoresHalf(Precision) && !v.FloatStorage;

    private const int ConverterGroup = 64;

    private IoBinding NewBinding(Value v, int tensorIndex, bool input)
    {
        _converterProgram ??= new ClProgram(_env.Context, ConverterSource(GpuPrecision.StoresHalf(Precision)));
        var s = v.Shape;
        int hostCount = checked(s.B * s.H * s.W * s.C);
        var flat = Own(new ClBuffer(_env.Context, (long)hostCount * sizeof(float)));
        var k = new ClKernel(_converterProgram, (input ? "bhwc_to_slices" : "slices_to_bhwc") + (IsHalf(v) ? "_f16" : ""), _env.Device);
        int total = input ? checked(s.Slices * s.H * s.W * s.B * 4) : hostCount;
        k.ResetBindingCounter();
        k.SetMemoryAuto(input ? flat.Handle : _buffers[v].Handle);
        k.SetMemoryAuto(input ? _buffers[v].Handle : flat.Handle);
        k.SetBytesAuto(s.B);
        k.SetBytesAuto(s.H);
        k.SetBytesAuto(s.W);
        k.SetBytesAuto(s.C);
        k.SetBytesAuto(total);
        return new IoBinding(v, tensorIndex, flat, k, total);
    }

    private void Convert(IoBinding b) =>
        _env.Queue.Dispatch(b.Converter, ((b.Total + ConverterGroup - 1) / ConverterGroup, 1, 1), (ConverterGroup, 1, 1));
    /// <summary>Host-order float copies of non-float32 partition inputs / outputs (bool, int32, float16).</summary>
    private float[] _hostScratch = [];

    public InferenceContext(GpuEnvironment env, GraphFloat32 graph, IReadOnlyDictionary<int, Value> tensorToValue, int[] outputTensors,
        CalculationsPrecision precision = CalculationsPrecision.F32)
    {
        _env = env;
        _graph = graph;
        if (!GpuPrecision.IsSupported(env.Device.Info, precision))
            throw new GpuException($"Precision {precision} is not supported by the device (no cl_khr_fp16).");
        Precision = precision;
        // Integer values stay in float storage when every node touching them reads / writes them as integers.
        foreach (var v in graph.Values)
        {
            bool aware = v.IntegerValues && v.ConstData == null;
            if (aware && v.Producer != null)
                aware = OperationSelector.WritesIntegers(v.Producer, v.Producer.Outputs.IndexOf(v));
            foreach (var c in v.Consumers)
                for (int i = 0; i < c.Inputs.Count && aware; i++)
                    if (c.Inputs[i] == v && !OperationSelector.ReadsIntegers(c, i)) aware = false;
            v.FloatStorage = aware;
        }
        try
        {
            var outputSet = new HashSet<int>(outputTensors);
            var updates = new HashSet<Value>(graph.VariableUpdates);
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
                long bytes = (long)s.Slices * s.H * s.W * s.B * 4 * (IsHalf(v) ? 2 : sizeof(float));
                if (v.ConstData != null)
                {
                    var dev = ToDevice(v.ConstData, s);
                    _buffers[v] = Own(IsHalf(v) ? ClBuffer.Create<Half>(env.Context, ToHalf(dev), readOnly: true)
                        : ClBuffer.Create<float>(env.Context, dev, readOnly: true));
                }
                else if (v.Producer == null || outputSet.Contains(v.TensorIndex) || updates.Contains(v)) _buffers[v] = Own(new ClBuffer(env.Context, bytes));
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
                    _inputs.Add(NewBinding(v, v.TensorIndex, input: true));
            foreach (int t in outputTensors) _outputs.Add(NewBinding(tensorToValue[t], t, input: false));
            // New contents of variable tensors are written back after the outputs (inputs were read before).
            foreach (var u in graph.VariableUpdates) _outputs.Add(NewBinding(u, u.TensorIndex, input: false));
            foreach (var node in graph.Nodes)
            {
                var op = OperationSelector.FromNode(node, precision);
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
                    var b = GpuPrecision.StoresHalf(Precision) && !c.Float32
                        ? ClBuffer.Create<Half>(_env.Context, ToHalf(c.Data), readOnly: true)
                        : ClBuffer.Create<float>(_env.Context, c.Data, readOnly: true);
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

    /// <summary>
    /// Uploads the partition inputs, runs every operation, downloads the outputs into the TfLite tensors. Inputs and
    /// outputs bound to device buffers of <paramref name="owner"/> (buffer handles) are read / written on the device.
    /// </summary>
    public void Run(TfLiteContext context, GpuDelegate? owner = null)
    {
        foreach (var b in _inputs)
        {
            var t = context.GetTensor(b.TensorIndex);
            if (owner != null && owner.TryGetBuffer(t, out nint external)) b.Converter.SetMemory(0, external);
            else
            {
                b.Converter.SetMemory(0, b.Flat.Handle);
                b.Flat.Write(_env.Queue, HostFloats(t));
            }
            Convert(b);
        }
        foreach (var (op, kernel) in _ops)
        {
            var g = op.Grid;
            var wg = op.WorkGroup;
            _env.Queue.Dispatch(kernel, ((g.X + wg.X - 1) / wg.X, (g.Y + wg.Y - 1) / wg.Y, (g.Z + wg.Z - 1) / wg.Z), wg);
        }
        foreach (var b in _outputs)
        {
            var t = context.GetTensor(b.TensorIndex);
            if (owner != null && owner.TryGetBuffer(t, out nint external))
            {
                // Written on the device only: CPU readers go through EnsureTensorDataIsReadable.
                b.Converter.SetMemory(1, external);
                Convert(b);
                t.DataIsStale = true;
                continue;
            }
            b.Converter.SetMemory(1, b.Flat.Handle);
            Convert(b);
            if (t.Type == TfLiteType.Float32 && !b.Value.Int32Data)
            {
                b.Flat.Read(_env.Queue, t.AsSpan<float>());
                continue;
            }
            var host = Scratch(t.NumElements);
            b.Flat.Read(_env.Queue, host);
            if (t.Type == TfLiteType.Float32)
            {
                // An INT32 value in a float32-declared tensor (MaxPoolingWithArgmax2D indices): the integers' bits.
                var d = t.AsSpan<int>();
                for (int i = 0; i < host.Length; i++) d[i] = (int)host[i];
                continue;
            }
            StoreHost(host, t);
        }
        if (owner != null) _env.Queue.WaitForCompletion();
    }

    /// <summary>
    /// Runs the graph on host arrays keyed by tensor index (BHWC float data of every partition input; the outputs are
    /// written into the arrays of their indices). Port of the test executor's ExecuteGPUOperation (cl/cl_test.h), for
    /// operation tests that need no TfLite graph.
    /// </summary>
    public void Run(IReadOnlyDictionary<int, float[]> tensors)
    {
        foreach (var b in _inputs)
        {
            b.Converter.SetMemory(0, b.Flat.Handle);
            b.Flat.Write<float>(_env.Queue, tensors[b.TensorIndex]);
            Convert(b);
        }
        foreach (var (op, kernel) in _ops)
        {
            var g = op.Grid;
            var wg = op.WorkGroup;
            _env.Queue.Dispatch(kernel, ((g.X + wg.X - 1) / wg.X, (g.Y + wg.Y - 1) / wg.Y, (g.Z + wg.Z - 1) / wg.Z), wg);
        }
        foreach (var b in _outputs)
        {
            b.Converter.SetMemory(1, b.Flat.Handle);
            Convert(b);
            b.Flat.Read<float>(_env.Queue, tensors[b.TensorIndex]);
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

    /// <summary>Host float -> half, rounded to nearest even (upstream's <c>half(float)</c>, fp16_ieee_from_fp32_value).</summary>
    public static Half[] ToHalf(ReadOnlySpan<float> src)
    {
        var r = new Half[src.Length];
        for (int i = 0; i < src.Length; i++) r[i] = (Half)src[i];
        return r;
    }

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
        foreach (var b in _inputs.Concat(_outputs)) b.Converter.Dispose();
        _inputs.Clear();
        _outputs.Clear();
        _converterProgram?.Dispose();
        _converterProgram = null;
        foreach (var p in _programs.Values) p.Dispose();
        _programs.Clear();
        foreach (var b in _owned) b.Dispose();
        _owned.Clear();
        _buffers.Clear();
        foreach (var b in _constBuffers) b.Dispose();
        _constBuffers.Clear();
    }
}
