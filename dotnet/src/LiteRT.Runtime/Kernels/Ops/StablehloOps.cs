// Ports of the StableHLO builtins:
//   stablehlo_elementwise.{h,cc}, stablehlo_add.cc, stablehlo_multiply.cc, stablehlo_min_max.cc, stablehlo_and.cc
//   stablehlo_shift_left.cc, stablehlo_pad.cc, stablehlo_gather.cc (+ tensor_slice_util), stablehlo_scatter.cc,
//   stablehlo_reduce_window.cc (STABLEHLO_REDUCE_WINDOW path), rng_bit_generator.cc (+ rng_util.cc).
// STABLEHLO_CASE / STABLEHLO_COMPOSITE share the IF kernel (ControlFlow.cs).
//
// Port note: PAD, GATHER, SCATTER and REDUCE_WINDOW are written as direct index loops over the same
// element order as upstream (stride tables / dilate+pad temporaries in upstream); outputs are identical.
using System.Numerics;
using BuiltinOperator = LiteRT.Schema.Tflite.BuiltinOperator;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe class StablehloKernels
{
    // ---------------------------------------------------------------- elementwise
    private enum Ew { Add, Max, Min, Mul, And }

    private static TfLiteStatus ElementwisePrepare(TfLiteContext c, TfLiteNode n)
    {
        EnsureEq(NumInputs(n), 2);
        EnsureEq(NumOutputs(n), 1);
        var a = GetInput(c, n, 0);
        var b = GetInput(c, n, 1);
        EnsureTypesEq(a.Type, b.Type);
        EnsureMsg(a.Dims.AsSpan().SequenceEqual(b.Dims), "StableHLO elementwise ops need equal shapes");
        return c.ResizeTensor(GetOutput(c, n, 0), (int[])a.Dims.Clone());
    }

    private static TfLiteRegistration Elementwise(Ew op) => new()
    {
        Prepare = ElementwisePrepare,
        Invoke = (c, n) =>
        {
            var a = GetInput(c, n, 0);
            var b = GetInput(c, n, 1);
            var o = GetOutput(c, n, 0);
            long count = a.NumElements;
            if (op == Ew.And && a.Type is TfLiteType.Float16 or TfLiteType.Float32 or TfLiteType.Float64)
                Fail($"(Data Type: {a.Type.GetName()}) is not supported for bitwise/logical AND.");
            switch (a.Type)
            {
                case TfLiteType.Float16: Num<Half>(a, b, o, count, op); break;
                case TfLiteType.Float32: Num<float>(a, b, o, count, op); break;
                case TfLiteType.Float64: Num<double>(a, b, o, count, op); break;
                case TfLiteType.Int8: Int<sbyte>(a, b, o, count, op); break;
                case TfLiteType.Int16: Int<short>(a, b, o, count, op); break;
                case TfLiteType.Int32: Int<int>(a, b, o, count, op); break;
                case TfLiteType.Int64: Int<long>(a, b, o, count, op); break;
                case TfLiteType.UInt8: Int<byte>(a, b, o, count, op); break;
                case TfLiteType.UInt16: Int<ushort>(a, b, o, count, op); break;
                case TfLiteType.UInt32: Int<uint>(a, b, o, count, op); break;
                case TfLiteType.UInt64: Int<ulong>(a, b, o, count, op); break;
                case TfLiteType.Bool:
                    for (long i = 0; i < count; i++)
                    {
                        bool x = a.Data[i] != 0, y = b.Data[i] != 0;
                        // C++ bool arithmetic: + and max are OR, * min and & are AND.
                        o.Data[i] = (byte)((op is Ew.Add or Ew.Max ? x | y : x & y) ? 1 : 0);
                    }
                    break;
                default:
                    Fail($"(Data Type: {a.Type.GetName()}) currently not supported.");
                    break;
            }
            return TfLiteStatus.Ok;
        },
    };

    private static T Apply<T>(T x, T y, Ew op) where T : INumber<T> => op switch
    {
        Ew.Add => x + y,
        Ew.Mul => x * y,
        Ew.Max => x < y ? y : x, // std::max(a, b)
        Ew.Min => y < x ? y : x, // std::min(a, b)
        _ => throw new TfLiteException("unsupported StableHLO elementwise op"),
    };

    private static void Num<T>(TfLiteTensor a, TfLiteTensor b, TfLiteTensor o, long n, Ew op) where T : unmanaged, INumber<T>
    {
        T* pa = (T*)a.Data, pb = (T*)b.Data, po = (T*)o.Data;
        for (long i = 0; i < n; i++) po[i] = Apply(pa[i], pb[i], op);
    }

    private static void Int<T>(TfLiteTensor a, TfLiteTensor b, TfLiteTensor o, long n, Ew op) where T : unmanaged, IBinaryInteger<T>
    {
        T* pa = (T*)a.Data, pb = (T*)b.Data, po = (T*)o.Data;
        if (op == Ew.And) for (long i = 0; i < n; i++) po[i] = pa[i] & pb[i];
        else for (long i = 0; i < n; i++) po[i] = Apply(pa[i], pb[i], op);
    }

    public static TfLiteRegistration RegisterAdd() => Elementwise(Ew.Add);
    public static TfLiteRegistration RegisterMultiply() => Elementwise(Ew.Mul);
    public static TfLiteRegistration RegisterMaximum() => Elementwise(Ew.Max);
    public static TfLiteRegistration RegisterMinimum() => Elementwise(Ew.Min);
    public static TfLiteRegistration RegisterAnd() => Elementwise(Ew.And);

    // ---------------------------------------------------------------- SHIFT_LEFT
    public static TfLiteRegistration RegisterShiftLeft() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var a = GetInput(c, n, 0);
            EnsureTypesEq(a.Type, GetInput(c, n, 1).Type);
            var o = GetOutput(c, n, 0);
            o.Type = a.Type;
            return c.ResizeTensor(o, (int[])a.Dims.Clone());
        },
        Invoke = (c, n) =>
        {
            var a = GetInput(c, n, 0);
            var b = GetInput(c, n, 1);
            var o = GetOutput(c, n, 0);
            long count = o.NumElements;
            switch (a.Type)
            {
                case TfLiteType.Int8:
                    for (long i = 0; i < count; i++) ((sbyte*)o.Data)[i] = (sbyte)(((sbyte*)a.Data)[i] << ((sbyte*)b.Data)[i]);
                    break;
                case TfLiteType.Int16:
                    for (long i = 0; i < count; i++) ((short*)o.Data)[i] = (short)(((short*)a.Data)[i] << ((short*)b.Data)[i]);
                    break;
                case TfLiteType.Int32:
                    for (long i = 0; i < count; i++) ((int*)o.Data)[i] = ((int*)a.Data)[i] << ((int*)b.Data)[i];
                    break;
                default:
                    Fail($"(Index Type: {a.Type.GetName()}) currently not supported.");
                    break;
            }
            return TfLiteStatus.Ok;
        },
    };

    // ---------------------------------------------------------------- PAD
    private static long[] PadOutputShape(TfLiteStablehloPadParams p, int[] dims)
    {
        int rank = dims.Length;
        EnsureMsg(rank > 0 && rank <= 6, "StableHLO Pad input rank must be between 1 and the maximum supported rank.");
        var shape = new long[rank];
        bool nonPositive = false;
        for (int i = 0; i < rank; i++)
        {
            EnsureMsg(dims[i] >= 0, "StableHLO Pad input dimensions must be non-negative.");
            EnsureMsg(p.InteriorPadding[i] >= 0, "StableHLO Pad interior padding must be non-negative.");
            long gaps = dims[i] > 0 ? dims[i] - 1 : 0;
            shape[i] = checked(dims[i] + gaps * p.InteriorPadding[i] + p.EdgePaddingLow[i] + p.EdgePaddingHigh[i]);
            EnsureMsg(shape[i] <= int.MaxValue, "StableHLO Pad output dimension does not fit in TfLiteIntArray.");
            if (shape[i] <= 0) nonPositive = true;
        }
        if (nonPositive) Array.Clear(shape);
        return shape;
    }

    public static TfLiteRegistration RegisterPad() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var p = (TfLiteStablehloPadParams)n.BuiltinData!;
            var input = GetInput(c, n, 0);
            var padValue = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            EnsureTypesEq(input.Type, padValue.Type);
            EnsureEq(padValue.NumElements, 1L);
            output.Type = input.Type;
            var shape = PadOutputShape(p, input.Dims);
            return c.ResizeTensor(output, shape.Select(v => (int)v).ToArray());
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteStablehloPadParams)n.BuiltinData!;
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            int es = ShapeHelpers.ElementSize(input);
            long outCount = output.NumElements;
            byte* pv = GetInput(c, n, 1).Data;
            for (long i = 0; i < outCount; i++) Buffer.MemoryCopy(pv, output.Data + i * es, es, es);
            if (outCount == 0 || input.NumElements == 0) return TfLiteStatus.Ok;
            int rank = input.Dims.Length;
            Span<long> outStrides = stackalloc long[rank];
            ShapeHelpers.Strides(output.Dims, outStrides);
            Span<int> idx = stackalloc int[rank];
            long inCount = input.NumElements;
            for (long e = 0; e < inCount; e++)
            {
                long off = 0;
                bool inside = true;
                for (int d = 0; d < rank; d++)
                {
                    long pos = p.EdgePaddingLow[d] + idx[d] * (p.InteriorPadding[d] + 1);
                    if (pos < 0 || pos >= output.Dims[d]) { inside = false; break; }
                    off += pos * outStrides[d];
                }
                if (inside) Buffer.MemoryCopy(input.Data + e * es, output.Data + off * es, es, es);
                for (int d = rank - 1; d >= 0; d--)
                {
                    if (++idx[d] < input.Dims[d]) break;
                    idx[d] = 0;
                }
            }
            return TfLiteStatus.Ok;
        },
    };

    // ---------------------------------------------------------------- index helpers (tensor_slice_util.h)
    private static bool Contains(long[] a, long v) => Array.IndexOf(a, v) >= 0;

    private static long ReadIndex(TfLiteTensor t, long flat) =>
        t.Type == TfLiteType.Int32 ? ((int*)t.Data)[flat] : ((long*)t.Data)[flat];

    /// <summary>ReadIndexVector: the index vector at <paramref name="other"/> along <paramref name="dimToRead"/>.</summary>
    private static void ReadIndexVector(TfLiteTensor indices, ReadOnlySpan<long> other, long dimToRead, Span<long> result)
    {
        int rank = indices.Dims.Length;
        Span<long> index = stackalloc long[Math.Max(rank, 1)];
        for (int d = 0, shift = 0; d < rank; d++)
        {
            if (d == dimToRead) { index[d] = 0; shift = 1; }
            else index[d] = other[d - shift];
        }
        long size = dimToRead < rank ? indices.Dims[dimToRead] : 1;
        for (int k = 0; k < size; k++)
        {
            if (dimToRead < rank) index[(int)dimToRead] = k;
            long flat = 0;
            for (int d = 0; d < rank; d++) flat = flat * indices.Dims[d] + index[d];
            result[k] = ReadIndex(indices, flat);
        }
    }

    private static bool NextIndex(ReadOnlySpan<int> dims, Span<long> index)
    {
        for (int d = dims.Length - 1; d >= 0; d--)
        {
            if (++index[d] < dims[d]) return true;
            index[d] = 0;
        }
        return false;
    }

    private static long Flat(ReadOnlySpan<long> index, ReadOnlySpan<int> dims)
    {
        if (dims.Length == 0) return 0;
        long f = index[0];
        for (int i = 1; i < dims.Length; i++) f = f * dims[i] + index[i];
        return f;
    }

    // ---------------------------------------------------------------- GATHER
    public static TfLiteRegistration RegisterGather() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var operand = GetInput(c, n, 0);
            var start = GetInput(c, n, 1);
            EnsureMsg(start.Type is TfLiteType.Int32 or TfLiteType.Int64, $"(Index Type: {start.Type.GetName()}) currently not supported.");
            var output = GetOutput(c, n, 0);
            var p = (TfLiteStablehloGatherParams)n.BuiltinData!;
            EnsureEq(p.SliceSizes.Length, operand.Dims.Length);
            Ensure(p.CollapsedSliceDims.Length <= p.SliceSizes.Length);
            Ensure(p.OffsetDims.Length <= output.Dims.Length);
            Ensure(p.IndexVectorDim <= start.Dims.Length);
            // GetResultShape over the output rank given by the model.
            var collapsed = new List<long>();
            for (int d = 0; d < p.SliceSizes.Length; d++) if (!Contains(p.CollapsedSliceDims, d)) collapsed.Add(p.SliceSizes[d]);
            int resultRank = output.Dims.Length;
            var shape = new int[resultRank];
            int sliceCtr = 0, startCtr = 0;
            for (int d = 0; d < resultRank; d++)
            {
                if (Contains(p.OffsetDims, d)) shape[d] = (int)collapsed[sliceCtr++];
                else
                {
                    if (startCtr == p.IndexVectorDim) startCtr++;
                    shape[d] = start.Dims[startCtr++];
                }
            }
            return c.ResizeTensor(output, shape);
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteStablehloGatherParams)n.BuiltinData!;
            var operand = GetInput(c, n, 0);
            var start = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            if (output.NumElements == 0 || operand.NumElements == 0) return TfLiteStatus.Ok;
            int es = ShapeHelpers.ElementSize(operand);
            int resultRank = output.Dims.Length, operandRank = operand.Dims.Length;
            int numBatch = resultRank - p.OffsetDims.Length;
            Span<long> result = stackalloc long[resultRank];
            Span<long> batch = stackalloc long[Math.Max(numBatch, 1)];
            Span<long> offset = stackalloc long[Math.Max(p.OffsetDims.Length, 1)];
            Span<long> startVec = stackalloc long[Math.Max(start.Dims.Length > p.IndexVectorDim ? start.Dims[(int)p.IndexVectorDim] : 1, 1)];
            Span<long> lookup = stackalloc long[operandRank];
            do
            {
                int oc = 0, bc = 0;
                for (int d = 0; d < resultRank; d++)
                {
                    if (Contains(p.OffsetDims, d)) offset[oc++] = result[d];
                    else batch[bc++] = result[d];
                }
                ReadIndexVector(start, batch, p.IndexVectorDim, startVec);
                lookup.Clear();
                for (int k = 0; k < p.StartIndexMap.Length; k++) lookup[(int)p.StartIndexMap[k]] = startVec[k];
                // ClipStartingIndex
                for (int d = 0; d < operandRank; d++)
                    lookup[d] = Math.Max(0, Math.Min(lookup[d], operand.Dims[d] - p.SliceSizes[d]));
                // ExpandDims(offset, collapsed) added to the start index.
                for (int k = 0, ctr = 0; k < p.OffsetDims.Length; k++, ctr++)
                {
                    while (Contains(p.CollapsedSliceDims, ctr)) ctr++;
                    lookup[ctr] += offset[k];
                }
                long src = Flat(lookup, operand.Dims), dst = Flat(result, output.Dims);
                Buffer.MemoryCopy(operand.Data + src * es, output.Data + dst * es, es, es);
            } while (NextIndex(output.Dims, result));
            return TfLiteStatus.Ok;
        },
    };

    // ---------------------------------------------------------------- body subgraph inspection
    private enum Body { Unsupported, Update, Add, Mul, Max, Min, All, Any }

    private static Body InspectBody(TfLiteContext c, int subgraphIndex, bool emptyIsUpdate, bool allowLogical)
    {
        var subgraphs = c.Subgraph.Subgraphs;
        EnsureMsg(subgraphIndex < subgraphs.Count, $"Body subgraph not found: {subgraphIndex}.");
        var sg = subgraphs[subgraphIndex];
        var plan = sg.ExecutionPlan;
        if (plan.Count == 0 && emptyIsUpdate) return Body.Update;
        EnsureMsg(plan.Count == 1, $"Only one kernel is allowed within the StableHLO body ({plan.Count} found).");
        var (_, reg) = sg.NodeAndRegistration(plan[0]);
        var code = reg.BuiltinCode;
        return code switch
        {
            BuiltinOperator.StablehloAdd => Body.Add,
            BuiltinOperator.StablehloMultiply => Body.Mul,
            BuiltinOperator.StablehloMaximum => Body.Max,
            BuiltinOperator.StablehloMinimum => Body.Min,
            BuiltinOperator.Add when allowLogical => Body.Add,
            BuiltinOperator.Mul when allowLogical => Body.Mul,
            BuiltinOperator.Maximum when allowLogical => Body.Max,
            BuiltinOperator.Minimum when allowLogical => Body.Min,
            BuiltinOperator.LogicalAnd or BuiltinOperator.StablehloAnd when allowLogical => Body.All,
            BuiltinOperator.LogicalOr or BuiltinOperator.StablehloOr when allowLogical => Body.Any,
            _ => Body.Unsupported,
        };
    }

    private static T Combine<T>(T a, T b, Body body) where T : INumber<T> => body switch
    {
        Body.Update => b,
        Body.Add => a + b,
        Body.Mul => a * b,
        Body.Max => a < b ? b : a,
        Body.Min => b < a ? b : a,
        Body.All => (a != T.Zero && b != T.Zero) ? T.One : T.Zero,
        Body.Any => (a != T.Zero || b != T.Zero) ? T.One : T.Zero,
        _ => throw new TfLiteException("unsupported StableHLO body"),
    };

    // ---------------------------------------------------------------- SCATTER
    private sealed class ScatterData { public Body Body = Body.Unsupported; }

    public static TfLiteRegistration RegisterScatter() => new()
    {
        Init = (c, n, b) => new ScatterData(),
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 3);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var indices = GetInput(c, n, 1);
            var updates = GetInput(c, n, 2);
            EnsureMsg(indices.Type is TfLiteType.Int32 or TfLiteType.Int64, $"(Index Type: {indices.Type.GetName()}) currently not supported.");
            var output = GetOutput(c, n, 0);
            var s = c.ResizeTensor(output, (int[])input.Dims.Clone());
            if (s != TfLiteStatus.Ok) return s;
            var p = (TfLiteStablehloScatterParams)n.BuiltinData!;
            Ensure(p.UpdateWindowDims.Length <= updates.Dims.Length);
            Ensure(p.InsertedWindowDims.Length <= output.Dims.Length);
            Ensure(p.ScatterDimsToOperandDims.Length <= input.Dims.Length);
            Ensure(p.IndexVectorDim <= indices.Dims.Length);
            var body = InspectBody(c, p.UpdateComputationSubgraphIndex, emptyIsUpdate: true, allowLogical: false);
            EnsureMsg(body != Body.Unsupported, "Unsupported scatter update computation.");
            ((ScatterData)n.UserData!).Body = body;
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            Buffer.MemoryCopy(input.Data, output.Data, output.Bytes, input.Bytes);
            var body = ((ScatterData)n.UserData!).Body;
            switch (input.Type)
            {
                case TfLiteType.Float16: Scatter<Half>(c, n, body); break;
                case TfLiteType.Float32: Scatter<float>(c, n, body); break;
                case TfLiteType.Float64: Scatter<double>(c, n, body); break;
                case TfLiteType.Int8: Scatter<sbyte>(c, n, body); break;
                case TfLiteType.Int16: Scatter<short>(c, n, body); break;
                case TfLiteType.Int32: Scatter<int>(c, n, body); break;
                case TfLiteType.Int64: Scatter<long>(c, n, body); break;
                case TfLiteType.UInt8:
                case TfLiteType.Bool: Scatter<byte>(c, n, input.Type == TfLiteType.Bool && body is Body.Add or Body.Max ? Body.Any
                    : input.Type == TfLiteType.Bool && body is Body.Mul or Body.Min ? Body.All : body); break;
                case TfLiteType.UInt16: Scatter<ushort>(c, n, body); break;
                case TfLiteType.UInt32: Scatter<uint>(c, n, body); break;
                case TfLiteType.UInt64: Scatter<ulong>(c, n, body); break;
                default: Fail($"(Data Type: {input.Type.GetName()}) currently not supported."); break;
            }
            return TfLiteStatus.Ok;
        },
    };

    private static void Scatter<T>(TfLiteContext c, TfLiteNode n, Body body) where T : unmanaged, INumber<T>
    {
        var p = (TfLiteStablehloScatterParams)n.BuiltinData!;
        var input = GetInput(c, n, 0);
        var indices = GetInput(c, n, 1);
        var updates = GetInput(c, n, 2);
        var output = GetOutput(c, n, 0);
        if (updates.NumElements == 0 || output.NumElements == 0) return;
        T* o = (T*)output.Data, u = (T*)updates.Data;
        int updatesRank = updates.Dims.Length, inputRank = input.Dims.Length;
        Span<int> scatterDimsBuf = stackalloc int[Math.Max(updatesRank, 1)];
        int scatterCount = 0;
        for (int d = 0; d < updatesRank; d++) if (!Contains(p.UpdateWindowDims, d)) scatterDimsBuf[scatterCount++] = d;
        ReadOnlySpan<int> scatterDims = scatterDimsBuf[..scatterCount];
        Span<long> update = stackalloc long[Math.Max(updatesRank, 1)];
        update.Clear();
        Span<long> scatterIdx = stackalloc long[Math.Max(scatterCount, 1)];
        Span<long> startVec = stackalloc long[Math.Max(indices.Dims.Length > p.IndexVectorDim ? indices.Dims[(int)p.IndexVectorDim] : 1, 1)];
        Span<long> result = stackalloc long[inputRank];
        do
        {
            for (int k = 0; k < scatterDims.Length; k++) scatterIdx[k] = update[scatterDims[k]];
            ReadIndexVector(indices, scatterIdx, p.IndexVectorDim, startVec);
            result.Clear();
            for (int k = 0; k < p.ScatterDimsToOperandDims.Length; k++)
            {
                Ensure(p.ScatterDimsToOperandDims[k] < inputRank);
                result[(int)p.ScatterDimsToOperandDims[k]] = startVec[k];
            }
            for (int k = 0, ctr = 0; k < p.UpdateWindowDims.Length; k++, ctr++)
            {
                while (Contains(p.InsertedWindowDims, ctr)) ctr++;
                result[ctr] += update[(int)p.UpdateWindowDims[k]];
            }
            bool inBounds = true;
            for (int d = 0; d < inputRank; d++) if (result[d] < 0 || result[d] >= input.Dims[d]) { inBounds = false; break; }
            if (!inBounds) continue;
            long dst = Flat(result, input.Dims);
            o[dst] = Combine(o[dst], u[Flat(update, updates.Dims)], body);
        } while (NextIndex(updates.Dims, update));
    }

    // ---------------------------------------------------------------- REDUCE_WINDOW
    private sealed class ReduceWindowData { public Body Body = Body.Unsupported; }

    public static TfLiteRegistration RegisterReduceWindow() => new()
    {
        Init = (c, n, b) => new ReduceWindowData(),
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var p = (TfLiteStablehloReduceWindowParams)n.BuiltinData!;
            var input = GetInput(c, n, 0);
            var init = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            EnsureTypesEq(input.Type, output.Type);
            EnsureTypesEq(input.Type, init.Type);
            int rank = input.Dims.Length;
            Ensure(rank > 0 && rank <= 6);
            for (int i = 0; i < rank; i++)
                Ensure(p.BaseDilations[i] > 0 && p.WindowDimensions[i] > 0 && p.WindowStrides[i] > 0 && p.WindowDilations[i] > 0);
            var body = InspectBody(c, p.BodySubgraphIndex, emptyIsUpdate: false, allowLogical: true);
            EnsureMsg(body != Body.Unsupported, "unsupported reduction body.");
            ((ReduceWindowData)n.UserData!).Body = body;
            var shape = new int[rank];
            for (int i = 0; i < rank; i++)
            {
                long padded = (input.Dims[i] - 1) * p.BaseDilations[i] + 1 + p.Padding[2 * i] + p.Padding[2 * i + 1];
                long window = (p.WindowDimensions[i] - 1) * p.WindowDilations[i] + 1;
                shape[i] = padded < window ? 0 : (int)((padded - window) / p.WindowStrides[i] + 1);
            }
            return c.ResizeTensor(output, shape);
        },
        Invoke = (c, n) =>
        {
            var body = ((ReduceWindowData)n.UserData!).Body;
            var input = GetInput(c, n, 0);
            switch (input.Type)
            {
                case TfLiteType.Float16: ReduceWindow<Half>(c, n, body); break;
                case TfLiteType.Float32: ReduceWindow<float>(c, n, body); break;
                case TfLiteType.Float64: ReduceWindow<double>(c, n, body); break;
                case TfLiteType.Int8: ReduceWindow<sbyte>(c, n, body); break;
                case TfLiteType.Int16: ReduceWindow<short>(c, n, body); break;
                case TfLiteType.Int32: ReduceWindow<int>(c, n, body); break;
                case TfLiteType.Int64: ReduceWindow<long>(c, n, body); break;
                case TfLiteType.UInt8:
                case TfLiteType.Bool: ReduceWindow<byte>(c, n, body); break;
                case TfLiteType.UInt16: ReduceWindow<ushort>(c, n, body); break;
                case TfLiteType.UInt32: ReduceWindow<uint>(c, n, body); break;
                case TfLiteType.UInt64: ReduceWindow<ulong>(c, n, body); break;
                default: Fail($"(Data Type: {input.Type.GetName()}) currently not supported."); break;
            }
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>
    /// dilate (holes = init) → pad / crop (pads = init) → windowed reduction starting from init, windows in
    /// row-major order; positions are mapped back to the input instead of materializing the temporaries.
    /// </summary>
    private static void ReduceWindow<T>(TfLiteContext c, TfLiteNode n, Body body) where T : unmanaged, INumber<T>
    {
        var p = (TfLiteStablehloReduceWindowParams)n.BuiltinData!;
        var input = GetInput(c, n, 0);
        var output = GetOutput(c, n, 0);
        T init = *(T*)GetInput(c, n, 1).Data;
        T* x = (T*)input.Data, y = (T*)output.Data;
        int rank = input.Dims.Length;
        long outCount = output.NumElements;
        if (outCount == 0) return;
        Span<long> inStrides = stackalloc long[rank];
        ShapeHelpers.Strides(input.Dims, inStrides);
        Span<long> dilated = stackalloc long[rank];
        for (int d = 0; d < rank; d++) dilated[d] = (input.Dims[d] - 1) * p.BaseDilations[d] + 1;
        Span<long> o = stackalloc long[rank];
        Span<long> w = stackalloc long[rank];
        Span<int> windowDims = stackalloc int[rank];
        for (int d = 0; d < rank; d++) windowDims[d] = (int)p.WindowDimensions[d];
        o.Clear();
        for (long oi = 0; oi < outCount; oi++)
        {
            T acc = init;
            w.Clear();
            do
            {
                T v = init;
                long off = 0;
                bool valid = true;
                for (int d = 0; d < rank; d++)
                {
                    long q = o[d] * p.WindowStrides[d] + w[d] * p.WindowDilations[d] - p.Padding[2 * d];
                    if (q < 0 || q >= dilated[d] || q % p.BaseDilations[d] != 0) { valid = false; break; }
                    off += q / p.BaseDilations[d] * inStrides[d];
                }
                if (valid) v = x[off];
                acc = Combine(acc, v, body);
            } while (NextIndex(windowDims, w));
            y[oi] = acc;
            NextIndex(output.Dims, o);
        }
    }

    // ---------------------------------------------------------------- RNG_BIT_GENERATOR
    public static TfLiteRegistration RegisterRngBitGenerator() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 2);
            var state = GetInput(c, n, 0);
            EnsureTypesEq(state.Type, TfLiteType.UInt64);
            EnsureEq(NumDimensions(state), 1);
            var key = GetOutput(c, n, 0);
            EnsureTypesEq(key.Type, TfLiteType.UInt64);
            Ensure(key.Dims.AsSpan().SequenceEqual(state.Dims));
            var s = c.ResizeTensor(key, (int[])key.Dims.Clone());
            if (s != TfLiteStatus.Ok) return s;
            var output = GetOutput(c, n, 1);
            Ensure(output.Type is TfLiteType.Int32 or TfLiteType.Int64 or TfLiteType.UInt32 or TfLiteType.UInt64);
            return c.ResizeTensor(output, (int[])output.Dims.Clone());
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteStablehloRngBitGeneratorParams)n.BuiltinData!;
            var state = GetInput(c, n, 0);
            var key = GetOutput(c, n, 0);
            var output = GetOutput(c, n, 1);
            Ensure(!IsDynamicTensor(output));
            long words = output.NumElements * (output.Type is TfLiteType.UInt64 or TfLiteType.Int64 ? 2 : 1);
            uint* sv = (uint*)state.Data;
            uint* outBuf = (uint*)output.Data, keyBuf = (uint*)key.Data;
            switch (p.Algorithm)
            {
                case TfLiteRngAlgorithm.Threefry:
                {
                    EnsureEq(state.Dims[0], 2);
                    uint c0 = sv[2], c1 = sv[3], k0 = sv[0], k1 = sv[1];
                    for (long i = 0; i < words;)
                    {
                        var (r0, r1) = Threefry2x32(k0, k1, c0, c1);
                        if (i < words) outBuf[i++] = r0;
                        if (i < words) outBuf[i++] = r1;
                        if (++c0 == 0) ++c1;
                    }
                    keyBuf[0] = k0; keyBuf[1] = k1; keyBuf[2] = c0; keyBuf[3] = c1;
                    break;
                }
                case TfLiteRngAlgorithm.Philox:
                case TfLiteRngAlgorithm.Default:
                {
                    int dim0 = state.Dims[0];
                    Ensure(dim0 == 2 || dim0 == 3);
                    uint k0 = sv[0], k1 = sv[1];
                    uint c0 = sv[2], c1 = sv[3], c2 = sv[dim0 == 3 ? 4 : 0], c3 = sv[dim0 == 3 ? 5 : 1];
                    Buffer.MemoryCopy(sv, keyBuf, key.Bytes, dim0 * sizeof(ulong));
                    Span<uint> r = stackalloc uint[4];
                    for (long i = 0; i < words;)
                    {
                        Philox4x32(k0, k1, c0, c1, c2, c3, r);
                        for (int j = 0; j < 4 && i < words; j++) outBuf[i++] = r[j];
                        if (++c0 == 0) ++c1;
                    }
                    keyBuf[0] = k0; keyBuf[1] = k1; keyBuf[2] = c0; keyBuf[3] = c1;
                    break;
                }
                default:
                    return TfLiteStatus.Error;
            }
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>rng_util.cc Threefry2x32 (5 groups of 4 rounds, as upstream).</summary>
    private static (uint, uint) Threefry2x32(uint k0, uint k1, uint c0, uint c1)
    {
        const uint parity = 0x1BD11BDA;
        ReadOnlySpan<int> rot0 = [13, 15, 26, 6];
        ReadOnlySpan<int> rot1 = [17, 29, 16, 24];
        uint k2 = k0 ^ k1 ^ parity;
        c0 += k0;
        c1 += k1;
        void Round(ReadOnlySpan<int> rots, uint ks0, uint ks1, uint b, ref uint x0, ref uint x1)
        {
            foreach (int rot in rots)
            {
                x0 += x1;
                x1 = BitOperations.RotateLeft(x1, rot);
                x1 ^= x0;
            }
            x0 += ks0;
            x1 += ks1 + b;
        }
        Round(rot0, k1, k2, 1, ref c0, ref c1);
        Round(rot1, k2, k0, 2, ref c0, ref c1);
        Round(rot0, k0, k1, 3, ref c0, ref c1);
        Round(rot1, k1, k2, 4, ref c0, ref c1);
        Round(rot0, k2, k0, 5, ref c0, ref c1);
        return (c0, c1);
    }

    /// <summary>rng_util.cc Philox4x32 (10 rounds).</summary>
    private static void Philox4x32(uint k0, uint k1, uint c0, uint c1, uint c2, uint c3, Span<uint> r)
    {
        for (int i = 0; i < 10; i++)
        {
            ulong p0 = 0xD2511F53UL * c0, p1 = 0xCD9E8D57UL * c2;
            uint n0 = (uint)(p1 >> 32) ^ c1 ^ k0, n1 = (uint)p1, n2 = (uint)(p0 >> 32) ^ c3 ^ k1, n3 = (uint)p0;
            c0 = n0; c1 = n1; c2 = n2; c3 = n3;
            k0 += 0x9E3779B9;
            k1 += 0xBB67AE85;
        }
        r[0] = c0; r[1] = c1; r[2] = c2; r[3] = c3;
    }
}
