// Ports of tflite/kernels/reduce.cc (MEAN, SUM, REDUCE_MAX/MIN/PROD/ANY/ALL for float/int
// types) and tflite/kernels/arg_min_max.cc.
using System.Numerics;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe class ReduceKernel
{
    public enum ReduceType { Mean, Sum, Max, Min, Prod, Any, All }

    private sealed class ReduceOpData : NoopOpData
    {
        public int MeanMultiplier, MeanShift;
        public readonly List<int> Axes = new();
    }

    public static TfLiteRegistration Register(ReduceType type) => new()
    {
        Init = (c, n, b) => new ReduceOpData(),
        Prepare = (c, n) => Prepare(c, n, type),
        Invoke = (c, n) => ((NoopOpData)n.UserData!).Noop ? TfLiteStatus.Ok : EvalImpl(c, n, type),
    };

    /// <summary>Port of ResolveAxis: normalises negatives, removes duplicates (first wins).</summary>
    internal static List<int> ResolveAxis(TfLiteTensor axis, int rank) => ResolveAxis(axis, rank, new List<int>());

    /// <summary>Allocation-free variant: fills (and returns) <paramref name="resolved"/>.</summary>
    internal static List<int> ResolveAxis(TfLiteTensor axis, int rank, List<int> resolved)
    {
        resolved.Clear();
        long count = axis.NumElements;
        for (long k = 0; k < count; k++)
        {
            int a = axis.Type == TfLiteType.Int64 ? (int)((long*)axis.Data)[k] : ((int*)axis.Data)[k];
            int cur = a < 0 ? a + rank : a;
            EnsureMsg(cur >= 0 && cur < rank || (rank == 0 && (cur == 0 || cur == -1)), $"Invalid axis {a} for rank {rank}");
            if (rank == 0) continue;
            if (!resolved.Contains(cur)) resolved.Add(cur);
        }
        return resolved;
    }

    private static int[] OutputShape(TfLiteTensor input, TfLiteTensor axis, bool keepDims)
    {
        int rank = input.Dims.Length;
        var resolved = ResolveAxis(axis, rank);
        if (rank == 0) return [];
        if (keepDims)
        {
            var s = new int[rank];
            for (int i = 0; i < rank; i++) s[i] = resolved.Contains(i) ? 1 : input.Dims[i];
            return s;
        }
        var list = new List<int>();
        for (int i = 0; i < rank; i++) if (!resolved.Contains(i)) list.Add(input.Dims[i]);
        return list.ToArray();
    }

    private static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n, ReduceType type)
    {
        EnsureEq(NumInputs(n), 2);
        EnsureEq(NumOutputs(n), 1);
        var p = (TfLiteReducerParams)n.BuiltinData!;
        var input = GetInput(c, n, 0);
        var axis = GetInput(c, n, 1);
        var output = GetOutput(c, n, 0);
        Ensure(axis.Type is TfLiteType.Int32 or TfLiteType.Int64);
        output.Type = input.Type;
        var data = (NoopOpData)n.UserData!;
        data.Noop = false;
        if (input.Type is TfLiteType.Int8 or TfLiteType.UInt8 or TfLiteType.Int16 && input.Quantization.Type != TfLiteQuantizationType.NoQuantization)
        {
            EnsureMsg(type is ReduceType.Mean or ReduceType.Sum or ReduceType.Max or ReduceType.Min or ReduceType.Prod,
                $"Quantized {type} is not supported yet by the C# port.");
            if (type is ReduceType.Mean or ReduceType.Sum)
            {
                var rd = (ReduceOpData)n.UserData!;
                (rd.MeanMultiplier, rd.MeanShift) = QuantMean.Prepare(input, output);
                if (input.Type == TfLiteType.Int16)
                {
                    EnsureEq(input.Params.ZeroPoint, 0);
                    EnsureEq(output.Params.ZeroPoint, 0);
                }
            }
            if (type == ReduceType.Prod)
            {
                EnsureMsg(input.Type is TfLiteType.Int8 or TfLiteType.Int16, $"Unsupported quantized data type: {input.Type.GetName()}");
                if (input.Type == TfLiteType.Int16)
                {
                    EnsureEq(input.Params.ZeroPoint, 0);
                    EnsureEq(output.Params.ZeroPoint, 0);
                }
            }
        }
        if (!IsConstantOrPersistentTensor(axis))
        {
            SetTensorToDynamic(output);
            return TfLiteStatus.Ok;
        }
        var shape = OutputShape(input, axis, p.KeepDims);
        if (IsConstantOrPersistentTensor(input))
            return ShapeHelpers.FoldConstant(c, n, output, shape, (cc, nn) => EvalImpl(cc, nn, type), data);
        return c.ResizeTensor(output, shape);
    }

    private static TfLiteStatus EvalImpl(TfLiteContext c, TfLiteNode n, ReduceType type)
    {
        var p = (TfLiteReducerParams)n.BuiltinData!;
        var input = GetInput(c, n, 0);
        var axis = GetInput(c, n, 1);
        var output = GetOutput(c, n, 0);
        if (IsDynamicTensor(output))
        {
            var s = c.ResizeTensor(output, OutputShape(input, axis, p.KeepDims));
            if (s != TfLiteStatus.Ok) return s;
        }
        var resolved = ResolveAxis(axis, input.Dims.Length, ((ReduceOpData)n.UserData!).Axes);
        if (type is ReduceType.Mean or ReduceType.Sum && input.Quantization.Type != TfLiteQuantizationType.NoQuantization &&
            input.Type is TfLiteType.Int8 or TfLiteType.UInt8 or TfLiteType.Int16)
        {
            var rd = (ReduceOpData)n.UserData!;
            QuantMean.Eval(input, output, resolved, rd.MeanMultiplier, rd.MeanShift, computeSum: type == ReduceType.Sum);
            return TfLiteStatus.Ok;
        }
        if (type == ReduceType.Prod && input.Quantization.Type != TfLiteQuantizationType.NoQuantization &&
            input.Type is TfLiteType.Int8 or TfLiteType.Int16)
        {
            // Port note: the scaling depends on the reduced size, so it is recomputed per invoke (cheap).
            var (m, sh) = QuantProd.Prepare(input, output);
            QuantProd.Eval(input, output, resolved, m, sh);
            return TfLiteStatus.Ok;
        }
        switch (input.Type)
        {
            case TfLiteType.Float32:
                if (!TryReduceContiguousFloat(input, output, resolved, type, c.CpuBackendContext)) ReduceGeneric<float, float>(input, output, resolved, type);
                break;
            case TfLiteType.Int32: Reduce<int, long>(input, output, resolved, type); break;
            case TfLiteType.Int64: Reduce<long, long>(input, output, resolved, type); break;
            case TfLiteType.Int8: Reduce<sbyte, int>(input, output, resolved, type); break;
            case TfLiteType.UInt8: Reduce<byte, int>(input, output, resolved, type); break;
            case TfLiteType.Int16: Reduce<short, int>(input, output, resolved, type); break;
            case TfLiteType.Bool: ReduceBool(input, output, resolved, type); break;
            default: return UnsupportedType(input.Type, type.ToString());
        }
        return TfLiteStatus.Ok;
    }

    /// <summary>For each input element (row-major), the flat index of the output it reduces into.</summary>
    private static void OutputIndexStrides(TfLiteTensor input, List<int> axes, Span<long> strides)
    {
        int rank = input.Dims.Length;
        long acc = 1;
        for (int d = rank - 1; d >= 0; d--)
        {
            if (axes.Contains(d)) { strides[d] = 0; continue; }
            strides[d] = acc;
            acc *= input.Dims[d];
        }
    }

    /// <summary>Reductions of whole rows (the reduced axes are innermost): one output per row.</summary>
    private struct LastAxisRows : IRangeTask
    {
        public float* In, Out;
        public int Red;
        public ReduceType Type;
        public readonly void Run(long start, long end)
        {
            for (long o = start; o < end; o++)
            {
                var row = new ReadOnlySpan<float>(In + o * Red, Red);
                Out[o] = Type switch
                {
                    ReduceType.Max => System.Numerics.Tensors.TensorPrimitives.Max(row),
                    ReduceType.Min => System.Numerics.Tensors.TensorPrimitives.Min(row),
                    ReduceType.Sum => System.Numerics.Tensors.TensorPrimitives.Sum(row),
                    _ => System.Numerics.Tensors.TensorPrimitives.Sum(row) / Red,
                };
            }
        }
    }

    /// <summary>Port of reference_ops::ReduceGeneric / Mean: accumulates in input order.</summary>
    private static void Reduce<T, TAcc>(TfLiteTensor input, TfLiteTensor output, List<int> axes, ReduceType type)
        where T : unmanaged, INumber<T>, IMinMaxValue<T> where TAcc : unmanaged, INumber<TAcc>
    {
        if (typeof(T) == typeof(float) && TryReduceContiguousFloat(input, output, axes, type, null)) return;
        ReduceGeneric<T, TAcc>(input, output, axes, type);
    }

    // Port note: split from Reduce so the closures below are only allocated on the generic path.
    private static void ReduceGeneric<T, TAcc>(TfLiteTensor input, TfLiteTensor output, List<int> axes, ReduceType type)
        where T : unmanaged, INumber<T>, IMinMaxValue<T> where TAcc : unmanaged, INumber<TAcc>
    {
        long outCount = output.NumElements;
        T* inp = (T*)input.Data;
        T* outp = (T*)output.Data;
        if (type == ReduceType.Mean || type == ReduceType.Sum)
        {
            // Port note: pooled accumulator so the generic path does not allocate per invoke.
            var accArr = System.Buffers.ArrayPool<TAcc>.Shared.Rent((int)Math.Max(outCount, 1));
            TAcc[] acc = accArr;
            accArr.AsSpan(0, (int)outCount).Clear();
            fixed (TAcc* pacc = accArr)
            {
                var sumBody = new SumBody<T, TAcc> { In = inp, Acc = pacc };
                ReduceLoop(input, axes, ref sumBody);
            }
            if (type == ReduceType.Sum)
            {
                for (long o = 0; o < outCount; o++) outp[o] = T.CreateTruncating(acc[o]);
            }
            else
            {
                long num = 1;
                foreach (int a in axes) num *= input.Dims[a];
                if (num == 0) num = 1;
                for (long o = 0; o < outCount; o++)
                {
                    if (typeof(T) == typeof(float)) outp[o] = T.CreateTruncating(float.CreateTruncating(acc[o]) / num);
                    else outp[o] = T.CreateTruncating(acc[o] / TAcc.CreateTruncating(num));
                }
            }
            System.Buffers.ArrayPool<TAcc>.Shared.Return(accArr);
            return;
        }
        T init = type switch
        {
            ReduceType.Max => T.MinValue,
            ReduceType.Min => T.MaxValue,
            _ => T.One,
        };
        if (typeof(T) == typeof(float) && type == ReduceType.Max) init = T.CreateTruncating(float.MinValue);
        for (long o = 0; o < outCount; o++) outp[o] = init;
        switch (type)
        {
            case ReduceType.Max: { var b = new MinMaxProdBody<T> { In = inp, Out = outp, Kind = 0 }; ReduceLoop(input, axes, ref b); break; }
            case ReduceType.Min: { var b = new MinMaxProdBody<T> { In = inp, Out = outp, Kind = 1 }; ReduceLoop(input, axes, ref b); break; }
            case ReduceType.Prod: { var b = new MinMaxProdBody<T> { In = inp, Out = outp, Kind = 2 }; ReduceLoop(input, axes, ref b); break; }
            default: Fail($"{type} is not supported for {input.Type.GetName()}"); break;
        }
    }

    /// <summary>
    /// Fast path when the reduced axes form one contiguous block: the input is viewed as
    /// [outer, reduced, inner] and reduced along the middle axis with SIMD over `inner` (or over
    /// the reduced axis when inner == 1). Accumulation is in float, like the reference kernel.
    /// </summary>
    private static bool TryReduceContiguousFloat(TfLiteTensor input, TfLiteTensor output, List<int> axes, ReduceType type,
        CpuBackendContext? ctx)
    {
        if (type is not (ReduceType.Mean or ReduceType.Sum or ReduceType.Max or ReduceType.Min) || axes.Count == 0) return false;
        int lo = axes.Min(), hi = axes.Max();
        if (hi - lo + 1 != axes.Count) return false;
        long outer = 1, red = 1, inner = 1;
        for (int i = 0; i < lo; i++) outer *= input.Dims[i];
        for (int i = lo; i <= hi; i++) red *= input.Dims[i];
        for (int i = hi + 1; i < input.Dims.Length; i++) inner *= input.Dims[i];
        if (red == 0 || inner > int.MaxValue || red > int.MaxValue) return false;
        float* inp = (float*)input.Data;
        float* outp = (float*)output.Data;
        if (inner == 1)
        {
            var rows = new LastAxisRows { In = inp, Out = outp, Red = (int)red, Type = type };
            // Port note: upstream's reduction is single-threaded. Rows are split across the backend's threads like the
            // row-split kernels around it (layer norm after a FULLY_CONNECTED), so each core reads the rows it wrote.
            int threads = ctx?.EffectiveNumThreads ?? 1;
            if (threads > 1 && outer >= threads && outer * red >= 1 << 13) ctx!.ExecuteRanges(threads, outer, ref rows);
            else rows.Run(0, outer);
            return true;
        }
        int n = (int)inner;
        for (long o = 0; o < outer; o++)
        {
            var dst = new Span<float>(outp + o * n, n);
            new ReadOnlySpan<float>(inp + o * red * n, n).CopyTo(dst);
            for (long r = 1; r < red; r++)
            {
                var src = new ReadOnlySpan<float>(inp + (o * red + r) * n, n);
                switch (type)
                {
                    case ReduceType.Max: System.Numerics.Tensors.TensorPrimitives.Max(dst, src, dst); break;
                    case ReduceType.Min: System.Numerics.Tensors.TensorPrimitives.Min(dst, src, dst); break;
                    default: System.Numerics.Tensors.TensorPrimitives.Add(dst, src, dst); break;
                }
            }
            if (type == ReduceType.Mean) System.Numerics.Tensors.TensorPrimitives.Divide(dst, (float)red, dst);
        }
        return true;
    }

    private static void ReduceBool(TfLiteTensor input, TfLiteTensor output, List<int> axes, ReduceType type)
    {
        byte* inp = input.Data;
        byte* outp = output.Data;
        long outCount = output.NumElements;
        if (type == ReduceType.Any)
        {
            for (long o = 0; o < outCount; o++) outp[o] = 0;
            var b = new BoolBody { In = inp, Out = outp, Any = true };
            ReduceLoop(input, axes, ref b);
        }
        else if (type == ReduceType.All)
        {
            for (long o = 0; o < outCount; o++) outp[o] = 1;
            var b = new BoolBody { In = inp, Out = outp, Any = false };
            ReduceLoop(input, axes, ref b);
        }
        else Fail($"{type} is not supported for bool");
    }

    private interface IReduceBody { void Invoke(long i, long o); }

    private struct SumBody<T, TAcc> : IReduceBody where T : unmanaged, INumber<T> where TAcc : unmanaged, INumber<TAcc>
    {
        public T* In;
        public TAcc* Acc;
        public readonly void Invoke(long i, long o) => Acc[o] += TAcc.CreateTruncating(In[i]);
    }

    private struct BoolBody : IReduceBody
    {
        public byte* In, Out;
        public bool Any;
        public readonly void Invoke(long i, long o)
        {
            if (Any) { if (In[i] != 0) Out[o] = 1; }
            else if (In[i] == 0) Out[o] = 0;
        }
    }

    private struct MinMaxProdBody<T> : IReduceBody where T : unmanaged, INumber<T>
    {
        public T* In, Out;
        public int Kind; // 0 max, 1 min, 2 prod

        public readonly void Invoke(long i, long o)
        {
            T v = In[i];
            if (Kind == 0) { if (v > Out[o]) Out[o] = v; }
            else if (Kind == 1) { if (v < Out[o]) Out[o] = v; }
            else Out[o] *= v;
        }
    }

    private static void ReduceLoop<TBody>(TfLiteTensor input, List<int> axes, ref TBody body) where TBody : struct, IReduceBody
    {
        int rank = input.Dims.Length;
        long total = input.NumElements;
        if (rank == 0) { if (total > 0) body.Invoke(0, 0); return; }
        Span<long> st = stackalloc long[rank];
        OutputIndexStrides(input, axes, st);
        Span<int> idx = stackalloc int[rank];
        long outIdx = 0;
        for (long i = 0; i < total; i++)
        {
            body.Invoke(i, outIdx);
            for (int d = rank - 1; d >= 0; d--)
            {
                outIdx += st[d];
                if (++idx[d] < input.Dims[d]) break;
                outIdx -= st[d] * idx[d];
                idx[d] = 0;
            }
        }
    }
}

/// <summary>Port of tflite/kernels/arg_min_max.cc.</summary>
public static unsafe class ArgMinMaxKernel
{
    private static int AxisValue(TfLiteTensor axis, int rank)
    {
        EnsureEq(axis.NumElements, 1L);
        int a = (int)ShapeHelpers.ReadScalarInt(axis);
        if (a < 0) a += rank;
        Ensure(a >= 0 && a < rank);
        return a;
    }

    private static TfLiteStatus ResizeOutput(TfLiteContext c, TfLiteTensor input, TfLiteTensor axisT, TfLiteTensor output)
    {
        int axis = AxisValue(axisT, input.Dims.Length);
        var shape = new int[input.Dims.Length - 1];
        for (int i = 0, j = 0; i < input.Dims.Length; i++) if (i != axis) shape[j++] = input.Dims[i];
        return c.ResizeTensor(output, shape);
    }

    public static TfLiteRegistration Register(bool isArgMax) => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var axis = GetInput(c, n, 1);
            EnsureEq(axis.NumElements, 1L);
            Ensure(axis.Type is TfLiteType.Int32 or TfLiteType.Int64);
            var output = GetOutput(c, n, 0);
            output.Type = isArgMax ? ((TfLiteArgMaxParams)n.BuiltinData!).OutputType : ((TfLiteArgMinParams)n.BuiltinData!).OutputType;
            Ensure(output.Type is TfLiteType.Int32 or TfLiteType.Int64);
            if (IsConstantOrPersistentTensor(axis)) return ResizeOutput(c, input, axis, output);
            SetTensorToDynamic(output);
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var axisT = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            if (IsDynamicTensor(output))
            {
                var s = ResizeOutput(c, input, axisT, output);
                if (s != TfLiteStatus.Ok) return s;
            }
            int axis = AxisValue(axisT, input.Dims.Length);
            switch (input.Type)
            {
                case TfLiteType.Float32: ArgMinMax<float>(input, output, axis, isArgMax); break;
                case TfLiteType.Int32: ArgMinMax<int>(input, output, axis, isArgMax); break;
                case TfLiteType.Int64: ArgMinMax<long>(input, output, axis, isArgMax); break;
                case TfLiteType.Int8: ArgMinMax<sbyte>(input, output, axis, isArgMax); break;
                case TfLiteType.UInt8: ArgMinMax<byte>(input, output, axis, isArgMax); break;
                case TfLiteType.Bool: ArgMinMax<byte>(input, output, axis, isArgMax); break;
                default: return UnsupportedType(input.Type, isArgMax ? "ARG_MAX" : "ARG_MIN");
            }
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>Port of reference_ops::ArgMinMax (first occurrence wins on ties).</summary>
    private static void ArgMinMax<T>(TfLiteTensor input, TfLiteTensor output, int axis, bool isMax) where T : unmanaged, INumber<T>
    {
        long outer = 1, inner = 1;
        for (int i = 0; i < axis; i++) outer *= input.Dims[i];
        for (int i = axis + 1; i < input.Dims.Length; i++) inner *= input.Dims[i];
        int axisSize = input.Dims[axis];
        T* data = (T*)input.Data;
        for (long o = 0; o < outer; o++)
            for (long k = 0; k < inner; k++)
            {
                T best = data[o * axisSize * inner + k];
                int bestIdx = 0;
                for (int a = 1; a < axisSize; a++)
                {
                    T v = data[(o * axisSize + a) * inner + k];
                    if (isMax ? v > best : v < best)
                    {
                        best = v;
                        bestIdx = a;
                    }
                }
                long oi = o * inner + k;
                if (output.Type == TfLiteType.Int32) ((int*)output.Data)[oi] = bestIdx;
                else ((long*)output.Data)[oi] = bestIdx;
            }
    }
}
