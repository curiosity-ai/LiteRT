// Port of tflite/delegates/gpu/common/task/gpu_operation.{h,cc} (simplified).
// Port note: upstream assembles kernels from templates with abstract tensor accessors (args.src_tensor.Read...)
// resolved per storage type, and links elementwise ops into their producers. The port emits complete OpenCL C
// programs per operation for the BUFFER storage type upstream uses by default on OpenCL: a tensor is an array of
// FLT4 channel slices indexed ((slice * H + y) * W + x) * B + b. Grids follow upstream: x = W * B, y = H, z = S.
// Port note: kernels zero the padding lanes of the last slice on store (mask_lanes); upstream leaves them
// undefined and masks where it reduces. Zero lanes keep log/rsqrt/div of padding from poisoning later reductions.
// Precision (CalculationsPrecision): every program starts with GetCommonOpenCLDefines for the operation's precision
// (FLT / FLT4 = half in F16 and F32_F16); tensors are stored as FLT4 (DeduceDataTypeFromPrecision), weights and other
// constant buffers as FLT. Port note: values holding integers (int32 runtime tensors, argmax indices) keep float
// storage in every precision when only integer-aware operations touch them (upstream gives them INT32 tensors).
using LiteRT.Gpu.Common;

namespace LiteRT.Gpu.Tasks;

/// <summary>A kernel argument, bound in order.</summary>
public abstract record KernelArg;
/// <summary>The device buffer of a graph value.</summary>
public sealed record TensorArg(Value Value) : KernelArg;
/// <summary>
/// Constant data uploaded once when the program is built (weights, per-channel parameters): as FLT (half in the F16
/// precisions, rounded to nearest even like upstream's <c>half(float)</c>), or as float when <paramref name="Float32"/>.
/// </summary>
public sealed record ConstBufferArg(float[] Data, bool Float32 = false) : KernelArg;
public sealed record IntArg(int V) : KernelArg;
public sealed record Int4Arg(int X, int Y, int Z, int W) : KernelArg;
public sealed record FloatArg(float V) : KernelArg;

public abstract class GpuOperation
{
    protected GpuOperation(CalculationsPrecision precision) => Precision = precision;

    public Node Node { get; protected init; } = null!;
    /// <summary><c>OperationDef::precision</c>.</summary>
    public CalculationsPrecision Precision { get; }
    /// <summary>The full OpenCL C program; its entry point is <c>main_function</c>.</summary>
    public abstract string Code { get; }
    public abstract IReadOnlyList<KernelArg> Args { get; }
    public abstract (int X, int Y, int Z) Grid { get; }
    public virtual (int X, int Y, int Z) WorkGroup => DefaultWorkGroup(Grid);

    /// <summary>Port of the default work-group heuristic (GetWorkGroupsCount for 8x4x1 / smaller grids).</summary>
    public static (int, int, int) DefaultWorkGroup((int X, int Y, int Z) g)
    {
        int x = g.X >= 8 ? 8 : g.X >= 4 ? 4 : g.X >= 2 ? 2 : 1;
        int y = g.Y >= 4 ? 4 : g.Y >= 2 ? 2 : 1;
        return (x, y, 1);
    }

    /// <summary>The precision defines followed by the shared helpers; every program starts with it.</summary>
    protected string Prelude => GpuPrecision.CommonDefines(Precision) + Helpers;

    private const string Helpers = """
        #define TIDX(x, y, s, b, W, H, B) ((((s) * (H) + (y)) * (W) + (x)) * (B) + (b))
        // Shapes are int4 (W, H, S, B). One channel of a slice tensor.
        FLT read_scalar(__global FLT4* p, int4 sh, int b, int y, int x, int c) {
          return ((__global FLT*)p)[TIDX(x, y, c >> 2, b, sh.x, sh.y, sh.w) * 4 + (c & 3)];
        }
        // Lanes past the channel count are stored as zero, so reductions over slices stay exact.
        FLT4 mask_lanes(FLT4 r, int s, int c) {
          int rem = c - s * 4;
          if (rem < 4) { r.w = INIT_FLT(0.0f); if (rem < 3) r.z = INIT_FLT(0.0f); if (rem < 2) r.y = INIT_FLT(0.0f); }
          return r;
        }
        // The same for tensors stored as float whatever the precision (integer values).
        float read_scalar_f32(__global float4* p, int4 sh, int b, int y, int x, int c) {
          return ((__global float*)p)[TIDX(x, y, c >> 2, b, sh.x, sh.y, sh.w) * 4 + (c & 3)];
        }
        float4 mask_lanes_f32(float4 r, int s, int c) {
          int rem = c - s * 4;
          if (rem < 4) { r.w = 0.0f; if (rem < 3) r.z = 0.0f; if (rem < 2) r.y = 0.0f; }
          return r;
        }

        """;

    /// <summary>Whether a value is stored as float (F32 precision, or integer values kept in float storage).</summary>
    public bool StoredAsFloat(Value v) => Precision == CalculationsPrecision.F32 || v.FloatStorage;

    /// <summary>True when a value's storage differs from FLT (a float-stored value in an F16 precision).</summary>
    protected bool Mismatch(Value v) => Precision != CalculationsPrecision.F32 && v.FloatStorage;

    /// <summary>The pointer element type of a value's buffer.</summary>
    protected string Ptr(Value v) => Mismatch(v) ? "float4" : "FLT4";

    /// <summary>An FLT4 from an element of a value's buffer.</summary>
    protected string ReadAsFlt4(Value v, string element) => Mismatch(v) ? $"TO_FLT4({element})" : element;

    /// <summary>The scalar reader of a value's buffer (result FLT, or float for float-stored values).</summary>
    protected string ReadScalarFn(Value v) => Mismatch(v) ? "read_scalar_f32" : "read_scalar";

    /// <summary>The store of an FLT4 result <paramref name="r"/> into a value's buffer (padding lanes zeroed).</summary>
    protected string StoreTo(Value v, string dst, string index, string r, string slice, string channels) => Mismatch(v)
        ? $"{dst}[{index}] = mask_lanes_f32(convert_float4({r}), {slice}, {channels});"
        : $"{dst}[{index}] = mask_lanes({r}, {slice}, {channels});";

    /// <summary>(W, H, S, B) of a value, the shape argument layout used by every kernel.</summary>
    public static Int4Arg ShapeArg(BHWC s) => new(s.W, s.H, s.Slices, s.B);

    /// <summary>Per-channel vector padded to whole slices.</summary>
    public static float[] PadToSlices(float[] v)
    {
        var r = new float[(v.Length + 3) / 4 * 4];
        v.CopyTo(r, 0);
        return r;
    }
}
