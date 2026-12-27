// XNNPACK's clamp rewrites as the TFLite XNNPACK delegate's subgraph gets them (upstream's default CPU path):
//   XNNPACK src/subgraph.c (optimize_common_subgraphs_min_max_to_clamp, optimize_common_subgraphs_merge_clamps,
//   optimize_common_subgraphs_spurious_clamps, has_clamp, xnn_subgraph_optimize_common_subgraphs: static scalars
//   flagged XNN_VALUE_FLAG_IS_ZERO read back as +0), src/f32-vclamp/vclamp.c.in (vmaxps(min, x), vminps(max, ·)),
//   tflite/delegates/xnnpack/xnnpack_delegate.cc (RELU / RELU6 / RELU_N1_TO_1 and 1x1 pools are clamp nodes).
using System.Numerics;
using System.Runtime.CompilerServices;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using LiteRT.Schema.Tflite;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal static unsafe class XnnClamps
{
    private static bool StaticScalar(TfLiteTensor t) =>
        (IsConstantTensor(t) || t.QuasiStatic) && t.Type == TfLiteType.Float32 && t.NumElements == 1 && t.Data != null;

    /// <summary>
    /// optimize_common_subgraphs_min_max_to_clamp: a float MAXIMUM / MINIMUM with a static scalar operand (either
    /// side) that does not broadcast the other operand to a higher rank becomes the clamp [c, +inf] / [-inf, c] of the
    /// other operand, c = +0 for a zero (also -0: the value is flagged IS_ZERO). Returns the clamped operand's index.
    /// </summary>
    public static bool StaticScalarClamp(TfLiteTensor a, TfLiteTensor b, bool isMax, out int inputSide, out float lo, out float hi)
    {
        inputSide = 0;
        lo = float.NegativeInfinity;
        hi = float.PositiveInfinity;
        TfLiteTensor input = a, arg = b;
        if (StaticScalar(a))
        {
            if (!StaticScalar(b)) { input = b; arg = a; inputSide = 1; }
        }
        else if (!StaticScalar(b)) return false;
        if (arg.Dims.Length > input.Dims.Length) return false;
        float v = *(float*)arg.Data;
        if (v == 0f) v = 0f;
        if (isMax) lo = v; else hi = v;
        return true;
    }

    /// <summary>XNNPACK's f32 clamp node on the flushed input (vmaxps(min, x) then vminps(max, ·): NaN and -0 pass a
    /// zero bound); a spurious clamp (both bounds infinite) is elided to a copy.</summary>
    public static void Apply(float* x, float* y, long n, float lo, float hi, CpuBackendContext? ctx)
    {
        if (float.IsNegativeInfinity(lo) && float.IsPositiveInfinity(hi))
        {
            if (x != y) System.Buffer.MemoryCopy(x, y, n * 4, n * 4);
            return;
        }
        var t = new ClampTask { X = x, Y = y, Lo = lo, Hi = hi };
        int threads = (int)Math.Min(ctx?.EffectiveNumThreads ?? 1, n / 16384);
        if (threads > 1) ctx!.ExecuteRanges(threads, n, ref t);
        else t.Run(0, n);
    }

    private struct ClampTask : IRangeTask
    {
        public float* X, Y;
        public float Lo, Hi;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Run(long start, long end)
        {
            float* x = X, y = Y;
            float lo = Lo, hi = Hi;
            long i = start;
            if (Vector.IsHardwareAccelerated)
            {
                var vlo = new Vector<float>(lo);
                var vhi = new Vector<float>(hi);
                for (; i + Vector<float>.Count <= end; i += Vector<float>.Count)
                {
                    var v = XnnMaximumOp.DazV(Unsafe.ReadUnaligned<Vector<float>>(x + i));
                    v = Vector.ConditionalSelect(Vector.GreaterThan(vlo, v), vlo, v);
                    Unsafe.WriteUnaligned(y + i, Vector.ConditionalSelect(Vector.LessThan(vhi, v), vhi, v));
                }
            }
            for (; i < end; i++)
            {
                float v = XnnDenormals.Daz(x[i]);
                v = lo > v ? lo : v;
                y[i] = hi < v ? hi : v;
            }
        }
    }

    /// <summary>
    /// The clamp bounds of node <paramref name="n"/> when XNNPACK's subgraph sees it as a float clamp node (RELU,
    /// RELU6, RELU_N1_TO_1, a 1x1 pool that runs as a clamp, MAXIMUM / MINIMUM with a static scalar), and its
    /// clamped input tensor.
    /// </summary>
    public static bool IsClampNode(TfLiteContext c, TfLiteNode n, TfLiteRegistration reg, out int input, out float lo, out float hi)
    {
        input = -1;
        lo = float.NegativeInfinity;
        hi = float.PositiveInfinity;
        if (n.Delegate != null || n.Outputs.Length != 1) return false;
        var o = c.GetTensor(n.Outputs[0]);
        if (o.Type != TfLiteType.Float32) return false;
        switch (reg.BuiltinCode)
        {
            case BuiltinOperator.Relu: lo = 0f; break;
            case BuiltinOperator.Relu6: lo = 0f; hi = 6f; break;
            case BuiltinOperator.ReluN1To1: lo = -1f; hi = 1f; break;
            case BuiltinOperator.AveragePool2D or BuiltinOperator.MaxPool2D:
                if (!PoolingKernel.IsXnnClamp(n, out lo, out hi)) return false;
                break;
            case BuiltinOperator.Maximum or BuiltinOperator.Minimum:
                if (n.Inputs.Length != 2) return false;
                if (!StaticScalarClamp(c.GetTensor(n.Inputs[0]), c.GetTensor(n.Inputs[1]), reg.BuiltinCode == BuiltinOperator.Maximum,
                        out int side, out lo, out hi)) return false;
                input = n.Inputs[side];
                return c.GetTensor(input).Type == TfLiteType.Float32;
            default: return false;
        }
        if (n.Inputs.Length < 1) return false;
        input = n.Inputs[0];
        return c.GetTensor(input).Type == TfLiteType.Float32;
    }

    /// <summary>optimize_common_subgraphs_merge_clamps: the producer's bounds after absorbing the clamp [lo, hi]
    /// (math_min_f32(math_max_f32(bound, lo), hi) for both bounds, in this order).</summary>
    public static void Merge(ref float min, ref float max, float lo, float hi)
    {
        static float Mx(float a, float b) => b < a ? a : b;
        static float Mn(float a, float b) => b < a ? b : a;
        min = Mn(Mx(min, lo), hi);
        max = Mn(Mx(max, lo), hi);
    }
}
