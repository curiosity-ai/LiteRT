// Port of tflite/delegates/gpu/common/task/gpu_operation.{h,cc} (simplified).
// Port note: upstream assembles kernels from templates with abstract tensor accessors (args.src_tensor.Read...)
// resolved per storage type, and links elementwise ops into their producers. The port emits complete OpenCL C
// programs per operation for the BUFFER storage type upstream uses by default on OpenCL: a tensor is an array of
// FLT4 channel slices indexed ((slice * H + y) * W + x) * B + b. Grids follow upstream: x = W * B, y = H, z = S.
using LiteRT.Gpu.Common;

namespace LiteRT.Gpu.Tasks;

/// <summary>A kernel argument, bound in order.</summary>
public abstract record KernelArg;
/// <summary>The device buffer of a graph value.</summary>
public sealed record TensorArg(Value Value) : KernelArg;
/// <summary>Constant data uploaded once when the program is built (weights, per-channel parameters).</summary>
public sealed record ConstBufferArg(float[] Data) : KernelArg;
public sealed record IntArg(int V) : KernelArg;
public sealed record Int4Arg(int X, int Y, int Z, int W) : KernelArg;
public sealed record FloatArg(float V) : KernelArg;

public abstract class GpuOperation
{
    public Node Node { get; protected init; } = null!;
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

    public const string Prelude = """
        #define FLT float
        #define FLT4 float4
        #define INIT_FLT(x) (float)(x)
        #define INIT_FLT4(x) (float4)(x)
        #define TIDX(x, y, s, b, W, H, B) ((((s) * (H) + (y)) * (W) + (x)) * (B) + (b))

        """;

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
