// Ports of tflite/kernels/reduce.cc (MEAN, SUM, REDUCE_MAX/MIN/PROD/ANY/ALL for float/int
// types) and tflite/kernels/arg_min_max.cc; XNNPACK's f32 rsum (the default float SUM / MEAN over rows).
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using LiteRT.Runtime.Kernels.Internal.Optimized;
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
        // A third input is the x of a MUL(x, x) feeding this MEAN / SUM; third and fourth inputs are the x and mu of a
        // SQUARED_DIFFERENCE(x, mu) (InterpreterBuilder.LinkSquaredReduceInput / SquaredDifferenceSources).
        Ensure(NumInputs(n) is 2 or 3 or 4);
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
            // The XNNPACK delegate takes int8 / uint8 MEAN and SUM with per-tensor quantization of the same type.
            bool xnnpack = !c.CpuBackendContext.ExactRequantization && input.Type is TfLiteType.Int8 or TfLiteType.UInt8 &&
                           output.Type == input.Type && resolved.Count > 0 && IsConstantTensor(axis);
            if (!xnnpack && type == ReduceType.Mean && QuantMean.TryMean4D(input, output, resolved, p.KeepDims, c.CpuBackendContext.EffectiveNumThreads)) return TfLiteStatus.Ok;
            QuantMean.Eval(input, output, resolved, rd.MeanMultiplier, rd.MeanShift, computeSum: type == ReduceType.Sum, c.CpuBackendContext,
                xnnpack);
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
                if (NumInputs(n) >= 3 && !c.CpuBackendContext.ExactRequantization && type is ReduceType.Mean or ReduceType.Sum
                    && TryReduceSquaredLastAxis(GetInput(c, n, 2), NumInputs(n) == 4 ? GetInput(c, n, 3) : null, input, output,
                        resolved, type, c.CpuBackendContext)) break;
                if (type is ReduceType.Mean or ReduceType.Sum or ReduceType.Max or ReduceType.Min && !c.CpuBackendContext.ExactRequantization
                    && XnnTakesFloat(input, axis, resolved))
                {
                    // The XNNPACK delegate takes float SUM / MEAN / REDUCE_MAX / REDUCE_MIN with static int32 axes (VisitReduceNode).
                    Span<int> dims = stackalloc int[input.Dims.Length];
                    Span<bool> red = stackalloc bool[input.Dims.Length];
                    for (int i = 0; i < dims.Length; i++) { dims[i] = input.Dims[i]; red[i] = resolved.Contains(i); }
                    if (type is ReduceType.Max or ReduceType.Min)
                        Internal.Optimized.XnnReduce.RunMinMax((float*)input.Data, (float*)output.Data, dims, red, type == ReduceType.Max,
                            c.CpuBackendContext);
                    else
                        Internal.Optimized.XnnReduce.Run((float*)input.Data, (float*)output.Data, dims, red, type == ReduceType.Mean,
                            c.CpuBackendContext);
                    break;
                }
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

    /// <summary>VisitReduceNode's conditions for a float input: a static int32 axes tensor, 1 to 6 axes (and not the
    /// single axis 0 of a scalar), rank at most 6 (XNN_MAX_TENSOR_DIMS).</summary>
    private static bool XnnTakesFloat(TfLiteTensor input, TfLiteTensor axis, List<int> resolved) =>
        IsConstantTensor(axis) && axis.Type == TfLiteType.Int32 && axis.NumElements is > 0 and <= 6 && input.Dims.Length is > 0 and <= 6
        && resolved.Count > 0 && input.NumElements > 0;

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
        /// <summary>Exact mode: SUM in upstream's order (left to right). Default: SUM / MEAN like XNNPACK's rsum.</summary>
        public bool Exact;
        /// <summary>More than one row: upstream's MEAN takes the Eigen path (normalized_num_dims > 1), else MeanGeneral.</summary>
        public bool ManyRows;
        public readonly void Run(long start, long end)
        {
            if (!Exact && Simd512.IsSupported && Type is ReduceType.Sum or ReduceType.Mean)
            {
                // XNNPACK's rsum row by row without the per-row call (rows of a layer norm are short).
                float* inp = In, outp = Out;
                int red = Red;
                float scale = Type == ReduceType.Mean ? 1.0f / red : 1.0f;
                bool mean = Type == ReduceType.Mean;
                for (long o = start; o < end; o++)
                {
                    float sum = RsumAvx512Core(inp + o * red, red);
                    outp[o] = mean ? sum * scale : sum;
                }
                return;
            }
            for (long o = start; o < end; o++)
            {
                var row = new ReadOnlySpan<float>(In + o * Red, Red);
                Out[o] = Type switch
                {
                    ReduceType.Max => System.Numerics.Tensors.TensorPrimitives.Max(row),
                    ReduceType.Min => System.Numerics.Tensors.TensorPrimitives.Min(row),
                    ReduceType.Sum => Exact ? SequentialSum(row) : XnnRsum(row),
                    // optimized_ops::Mean<float, float>: MeanLastDim/Float (Eigen colwise().sum() / n) with an outer
                    // dimension, else MeanGeneral (a left-to-right sum, then / n).
                    _ => Exact ? (ManyRows ? EigenSum(row) : SequentialSum(row)) / Red : XnnRsum(row) * (1.0f / Red),
                };
            }
        }
    }

    /// <summary>
    /// Eigen's float sum of a contiguous column (redux_impl, LinearVectorizedTraversal), as upstream's builds run it:
    /// 4-lane packets (SSE on x86-64, NEON on Arm), the loop starting at the first 16-byte aligned element, two
    /// accumulators over blocks of 8, one more packet into the first, predux (a0 + a2) + (a1 + a3), then the elements
    /// before the aligned start and the tail added in order. Fewer than 4 aligned elements: a left-to-right sum.
    /// Port note: verified bit-exact against the ai-edge-litert wheel's MEAN (its Eigen is built for baseline SSE).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float EigenSum(ReadOnlySpan<float> x)
    {
        int size = x.Length;
        if (size == 0) return 0.0f;
        ref float r = ref MemoryMarshal.GetReference(x);
        nuint addr = (nuint)Unsafe.AsPointer(ref r);
        // first_default_aligned: scalars to skip until a 16-byte boundary (size if not even float-aligned).
        int alignedStart = addr % sizeof(float) != 0 ? size : Math.Min((int)((4 - (addr / sizeof(float) & 3)) & 3), size);
        int alignedSize2 = (size - alignedStart) / 8 * 8, alignedSize = (size - alignedStart) / 4 * 4;
        int alignedEnd2 = alignedStart + alignedSize2, alignedEnd = alignedStart + alignedSize;
        float res;
        if (alignedSize != 0)
        {
            var p0 = Vector128.LoadUnsafe(ref r, (nuint)alignedStart);
            if (alignedSize > 4)
            {
                var p1 = Vector128.LoadUnsafe(ref r, (nuint)(alignedStart + 4));
                for (int i = alignedStart + 8; i < alignedEnd2; i += 8)
                {
                    p0 += Vector128.LoadUnsafe(ref r, (nuint)i);
                    p1 += Vector128.LoadUnsafe(ref r, (nuint)(i + 4));
                }
                p0 += p1;
                if (alignedEnd > alignedEnd2) p0 += Vector128.LoadUnsafe(ref r, (nuint)alignedEnd2);
            }
            res = (p0.GetElement(0) + p0.GetElement(2)) + (p0.GetElement(1) + p0.GetElement(3));
            for (int i = 0; i < alignedStart; i++) res += Unsafe.Add(ref r, i);
            for (int i = alignedEnd; i < size; i++) res += Unsafe.Add(ref r, i);
        }
        else
        {
            res = r;
            for (int i = 1; i < size; i++) res += Unsafe.Add(ref r, i);
        }
        return res;
    }

    /// <summary>optimized_ops::ReduceImpl's float sum of one row: <c>res = x[0]; res += x[i]</c> in order.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float SequentialSum(ReadOnlySpan<float> row)
    {
        if (row.IsEmpty) return 0.0f;
        float res = row[0];
        for (int i = 1; i < row.Length; i++) res += row[i];
        return res;
    }

    /// <summary>
    /// Port of XNNPACK's f32 rsum micro-kernel (src/f32-rsum, the commit LiteRT-LM pins) as XNNPACK selects it on x86:
    /// xnn_f32_rsum_ukernel__avx512f_u32_acc2 with AVX-512F, else xnn_f32_rsum_ukernel__avx_u32_acc4. The two agree on
    /// the blocks of 32 but handle the tail differently, so both are reproduced.
    /// x86 CPUs without AVX get xnn_f32_rsum_ukernel__sse2_u16_acc4, reproduced too.
    /// On AArch64 xnn_f32_rsum_ukernel__neon_u16_acc4 (<see cref="XnnRsumNeon"/>); elsewhere the AVX order.
    /// </summary>
    internal static float XnnRsum(ReadOnlySpan<float> row) =>
        Avx512F.IsSupported ? XnnRsumAvx512(row) : AdvSimd.Arm64.IsSupported ? XnnRsumNeon(row, square: false)
        : Avx.IsSupported || !Sse2.IsSupported ? XnnRsumAvx(row) : XnnRsumSse2(row, square: false);

    /// <summary>
    /// aarch64: xnn_f32_rsum_ukernel__neon_u16_acc4 / xnn_f32_rsum2_ukernel__neon_u16_acc4 (rsum2 with
    /// <paramref name="square"/>: vfmaq(acc, x, x)): four 4-lane accumulators over blocks of 16, up to three more blocks
    /// of 4 into accumulators 0, 1, 2, then (0 + 2) + (1 + 3); load_tail_reduce_add: lanes (0 + 2, 1 + 3), plus the next
    /// two elements (squared by a separate multiply) when two or three remain, the pair added, then the last element.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float XnnRsumNeon(ReadOnlySpan<float> row, bool square)
    {
        ref float x = ref MemoryMarshal.GetReference(row);
        int n = row.Length, i = 0;
        Vector128<float> a0 = default, a1 = default, a2 = default, a3 = default;
        if (square)
        {
            for (; i + 16 <= n; i += 16)
            {
                var t0 = Vector128.LoadUnsafe(ref x, (nuint)i);
                var t1 = Vector128.LoadUnsafe(ref x, (nuint)(i + 4));
                var t2 = Vector128.LoadUnsafe(ref x, (nuint)(i + 8));
                var t3 = Vector128.LoadUnsafe(ref x, (nuint)(i + 12));
                a0 = Vector128.FusedMultiplyAdd(t0, t0, a0);
                a1 = Vector128.FusedMultiplyAdd(t1, t1, a1);
                a2 = Vector128.FusedMultiplyAdd(t2, t2, a2);
                a3 = Vector128.FusedMultiplyAdd(t3, t3, a3);
            }
            if (n - i >= 4) { var t = Vector128.LoadUnsafe(ref x, (nuint)i); a0 = Vector128.FusedMultiplyAdd(t, t, a0); i += 4; }
            if (n - i >= 4) { var t = Vector128.LoadUnsafe(ref x, (nuint)i); a1 = Vector128.FusedMultiplyAdd(t, t, a1); i += 4; }
            if (n - i >= 4) { var t = Vector128.LoadUnsafe(ref x, (nuint)i); a2 = Vector128.FusedMultiplyAdd(t, t, a2); i += 4; }
        }
        else
        {
            for (; i + 16 <= n; i += 16)
            {
                a0 += Vector128.LoadUnsafe(ref x, (nuint)i);
                a1 += Vector128.LoadUnsafe(ref x, (nuint)(i + 4));
                a2 += Vector128.LoadUnsafe(ref x, (nuint)(i + 8));
                a3 += Vector128.LoadUnsafe(ref x, (nuint)(i + 12));
            }
            if (n - i >= 4) { a0 += Vector128.LoadUnsafe(ref x, (nuint)i); i += 4; }
            if (n - i >= 4) { a1 += Vector128.LoadUnsafe(ref x, (nuint)i); i += 4; }
            if (n - i >= 4) { a2 += Vector128.LoadUnsafe(ref x, (nuint)i); i += 4; }
        }
        var acc = (a0 + a2) + (a1 + a3);
        float r0 = acc.GetElement(0) + acc.GetElement(2), r1 = acc.GetElement(1) + acc.GetElement(3);
        int rem = n - i;
        if ((rem & 2) != 0)
        {
            float t0 = Unsafe.Add(ref x, i), t1 = Unsafe.Add(ref x, i + 1);
            if (square) { t0 *= t0; t1 *= t1; }
            r0 += t0;
            r1 += t1;
            i += 2;
        }
        float r = r0 + r1;
        if ((rem & 1) != 0)
        {
            float t = Unsafe.Add(ref x, i);
            r += square ? t * t : t;
        }
        return r;
    }

    /// <summary>
    /// sse2_u16_acc4 (rsum, or rsum2 with <paramref name="square"/>: acc + x · x, SSE2 has no FMA): four 4-lane
    /// accumulators over blocks of 16, up to three more blocks of 4 into accumulators 0, 1, 2, then (0 + 2) + (1 + 3),
    /// the tail (fewer than 4) added one by one to lane 0 (addss), then (0 + 2) + (1 + 3) across the lanes.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float XnnRsumSse2(ReadOnlySpan<float> row, bool square)
    {
        ref float x = ref MemoryMarshal.GetReference(row);
        int n = row.Length, i = 0;
        Span<float> a = stackalloc float[16];
        a.Clear();
        for (; i + 16 <= n; i += 16)
            for (int l = 0; l < 16; l++) { float t = Unsafe.Add(ref x, i + l); a[l] += square ? t * t : t; }
        for (int acc = 0; acc < 3 && n - i >= 4; acc++, i += 4)
            for (int l = 0; l < 4; l++) { float t = Unsafe.Add(ref x, i + l); a[acc * 4 + l] += square ? t * t : t; }
        Span<float> v = stackalloc float[4];
        for (int l = 0; l < 4; l++) v[l] = (a[l] + a[8 + l]) + (a[4 + l] + a[12 + l]);
        for (; i < n; i++) { float t = Unsafe.Add(ref x, i); v[0] += square ? t * t : t; }
        return (v[0] + v[2]) + (v[1] + v[3]);
    }

    /// <summary>The 16-lane tree of the avx512f rsum / rsum2 kernels: lanes l + 8 into l, l + 4 into l, 2 into 0 and 3 into
    /// 1, then 0 + 1 (the stack-array version's additions, in registers).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Tree512(Vector512<float> v)
    {
        var v8 = Avx.Add(v.GetLower(), v.GetUpper());
        var v4 = Sse.Add(v8.GetLower(), v8.GetUpper());
        var v2 = Sse.Add(v4, Sse.MoveHighToLow(v4, v4));
        return Sse.AddScalar(v2, Sse.Shuffle(v2, v2, 0x55)).ToScalar();
    }

    /// <summary>The AVX-512 body of <see cref="XnnRsumAvx512"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float RsumAvx512Core(float* x, int n)
    {
        int i = 0;
        Vector512<float> acc0 = Vector512<float>.Zero, acc1 = Vector512<float>.Zero;
        for (; i + 32 <= n; i += 32)
        {
            acc0 += Vector512.Load(x + i);
            acc1 += Vector512.Load(x + i + 16);
        }
        if (n - i >= 16)
        {
            acc0 += Vector512.Load(x + i);
            i += 16;
        }
        var acc = acc0 + acc1;
        if (i < n)
        {
            // The tail added to lanes 0..n − i − 1 only (the others keep their value, also -0).
            var mask = Vector512.LessThan(Vector512.Create(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Vector512.Create(n - i)).AsSingle();
            acc = Vector512.ConditionalSelect(mask, acc + Avx512F.MaskLoad(x + i, mask, Vector512<float>.Zero), acc);
        }
        return Tree512(acc);
    }

    /// <summary>
    /// avx512f_u32_acc2: two 16-lane accumulators over blocks of 32, one more block of 16 into the first, the two added,
    /// the tail (fewer than 16) added to lanes 0..n − 1, then the tree 8 + 8, 4 + 4, 2 + 2, 1 + 1.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float XnnRsumAvx512(ReadOnlySpan<float> row)
    {
        ref float x = ref MemoryMarshal.GetReference(row);
        int n = row.Length, i = 0;
        if (Simd512.IsSupported)
            fixed (float* px = row)
                return RsumAvx512Core(px, n);
        Span<float> v = stackalloc float[16];
        {
            Span<float> a = stackalloc float[32];
            a.Clear();
            for (; i + 32 <= n; i += 32)
                for (int l = 0; l < 32; l++) a[l] += Unsafe.Add(ref x, i + l);
            if (n - i >= 16)
            {
                for (int l = 0; l < 16; l++) a[l] += Unsafe.Add(ref x, i + l);
                i += 16;
            }
            for (int l = 0; l < 16; l++) v[l] = a[l] + a[l + 16];
        }
        for (int l = 0; i + l < n; l++) v[l] += Unsafe.Add(ref x, i + l);
        for (int l = 0; l < 8; l++) v[l] += v[l + 8];
        for (int l = 0; l < 4; l++) v[l] += v[l + 4];
        v[0] += v[2];
        v[1] += v[3];
        return v[0] + v[1];
    }

    /// <summary>
    /// avx_u32_acc4: four 8-lane accumulators over blocks of 32, then up to three blocks of 8 into accumulators 0, 1, 2,
    /// then (0 + 2) + (1 + 3), the tail (fewer than 8) added to lanes 0..n − 1, then the tree 4 + 4, 2 + 2, 1 + 1.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float XnnRsumAvx(ReadOnlySpan<float> row)
    {
        ref float x = ref MemoryMarshal.GetReference(row);
        int n = row.Length, i = 0;
        Span<float> v = stackalloc float[8];
        if (Vector256.IsHardwareAccelerated)
        {
            Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
            for (; i + 32 <= n; i += 32)
            {
                a0 += Vector256.LoadUnsafe(ref x, (nuint)i);
                a1 += Vector256.LoadUnsafe(ref x, (nuint)(i + 8));
                a2 += Vector256.LoadUnsafe(ref x, (nuint)(i + 16));
                a3 += Vector256.LoadUnsafe(ref x, (nuint)(i + 24));
            }
            if (n - i >= 8) { a0 += Vector256.LoadUnsafe(ref x, (nuint)i); i += 8; }
            if (n - i >= 8) { a1 += Vector256.LoadUnsafe(ref x, (nuint)i); i += 8; }
            if (n - i >= 8) { a2 += Vector256.LoadUnsafe(ref x, (nuint)i); i += 8; }
            ((a0 + a2) + (a1 + a3)).CopyTo(v);
        }
        else
        {
            Span<float> a = stackalloc float[32];
            a.Clear();
            for (; i + 32 <= n; i += 32)
                for (int l = 0; l < 32; l++) a[l] += Unsafe.Add(ref x, i + l);
            for (int acc = 0; acc < 3 && n - i >= 8; acc++, i += 8)
                for (int l = 0; l < 8; l++) a[acc * 8 + l] += Unsafe.Add(ref x, i + l);
            for (int l = 0; l < 8; l++) v[l] = (a[l] + a[16 + l]) + (a[8 + l] + a[24 + l]);
        }
        for (int l = 0; i + l < n; l++) v[l] += Unsafe.Add(ref x, i + l);
        for (int l = 0; l < 4; l++) v[l] += v[l + 4];
        v[0] += v[2];
        v[1] += v[3];
        return v[0] + v[1];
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
    /// <summary>
    /// XNNPACK's subgraph rewrite optimize_common_subgraphs_reduce_sum_to_square (after mul_to_sqr): reduce_mean(sqr(x))
    /// and reduce_sum(sqr(x)) run as reduce_mean_squared / reduce_sum_squared over x, with the f32 rsum2 micro-kernel
    /// (Σ fma(x, x, acc) instead of Σ round(x · x)). Last-axis rows only (XNNPACK's discontiguous rdsum2 is not ported).
    /// </summary>
    private static bool TryReduceSquaredLastAxis(TfLiteTensor x, TfLiteTensor? mu, TfLiteTensor squared, TfLiteTensor output,
        List<int> axes, ReduceType type, CpuBackendContext ctx)
    {
        if (x.Type != TfLiteType.Float32 || !x.Dims.AsSpan().SequenceEqual(squared.Dims) || axes.Count == 0) return false;
        // mu: one value per row (keep-dims mean over the reduced axes), the only broadcast the port handles here.
        if (mu != null && (mu.Type != TfLiteType.Float32 || mu.Dims.Length != x.Dims.Length)) return false;
        int lo = axes.Min(), hi = axes.Max();
        if (hi - lo + 1 != axes.Count || hi != x.Dims.Length - 1) return false;
        long outer = 1, red = 1;
        for (int i = 0; i < lo; i++) outer *= x.Dims[i];
        for (int i = lo; i <= hi; i++) red *= x.Dims[i];
        if (red == 0 || red > int.MaxValue) return false;
        if (mu != null)
        {
            for (int i = 0; i < lo; i++) if (mu.Dims[i] != x.Dims[i]) return false;
            for (int i = lo; i <= hi; i++) if (mu.Dims[i] != 1) return false;
        }
        var rows = new SquaredRows
        {
            In = (float*)x.Data, Mu = mu == null ? null : (float*)mu.Data, Out = (float*)output.Data, Red = (int)red,
            Scale = type == ReduceType.Mean ? 1.0f / red : 1.0f,
        };
        int threads = ctx.EffectiveNumThreads;
        if (threads > 1 && outer >= threads && outer * red >= 1 << 13) ctx.ExecuteRanges(threads, outer, ref rows);
        else rows.Run(0, outer);
        return true;
    }

    private struct SquaredRows : IRangeTask
    {
        public float* In, Mu, Out;
        public int Red;
        public float Scale;
        public readonly void Run(long start, long end)
        {
            float[]? rented = null;
            Span<float> d = Mu == null ? default : Red <= 2048 ? stackalloc float[Red] : (rented = System.Buffers.ArrayPool<float>.Shared.Rent(Red)).AsSpan(0, Red);
            for (long o = start; o < end; o++)
            {
                var row = new ReadOnlySpan<float>(In + o * Red, Red);
                if (Mu != null)
                {
                    // sub(x, mu): the rounded difference XNNPACK's rewritten reduction squares.
                    System.Numerics.Tensors.TensorPrimitives.Subtract(row, Mu[o], d);
                    Out[o] = 0.0f + XnnRsum2(d) * Scale;
                }
                else Out[o] = 0.0f + XnnRsum2(row) * Scale;
            }
            if (rented != null) System.Buffers.ArrayPool<float>.Shared.Return(rented);
        }
    }

    /// <summary>
    /// XNNPACK's f32 rsum2 (sum of squares) as it selects it on x86: avx512f_u64_acc4 with AVX-512F, else avx_u32_acc4
    /// with AVX, else sse2_u16_acc4 (<see cref="XnnRsumSse2"/>); on AArch64 neon_u16_acc4 (<see cref="XnnRsumNeon"/>).
    /// </summary>
    internal static float XnnRsum2(ReadOnlySpan<float> row) =>
        Avx512F.IsSupported ? XnnRsum2Avx512(row) : AdvSimd.Arm64.IsSupported ? XnnRsumNeon(row, square: true)
        : Avx.IsSupported || !Sse2.IsSupported ? XnnRsum2Avx(row) : XnnRsumSse2(row, square: true);

    /// <summary>
    /// avx512f_u64_acc4: four 16-lane accumulators of fma(x, x, acc) over blocks of 64, up to three more blocks of 16 into
    /// accumulators 0, 1, 2, then (0 + 2) + (1 + 3), the tail (fewer than 16, masked) fused into lanes 0..n − 1, then the
    /// tree 8 + 8, 4 + 4, 2 + 2, 1 + 1.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float XnnRsum2Avx512(ReadOnlySpan<float> row)
    {
        ref float x = ref MemoryMarshal.GetReference(row);
        int n = row.Length, i = 0;
        Span<float> v = stackalloc float[16];
        if (Simd512.IsSupported)
        {
            Vector512<float> a0 = default, a1 = default, a2 = default, a3 = default;
            for (; i + 64 <= n; i += 64)
            {
                var t0 = Vector512.LoadUnsafe(ref x, (nuint)i);
                var t1 = Vector512.LoadUnsafe(ref x, (nuint)(i + 16));
                var t2 = Vector512.LoadUnsafe(ref x, (nuint)(i + 32));
                var t3 = Vector512.LoadUnsafe(ref x, (nuint)(i + 48));
                a0 = Vector512.FusedMultiplyAdd(t0, t0, a0);
                a1 = Vector512.FusedMultiplyAdd(t1, t1, a1);
                a2 = Vector512.FusedMultiplyAdd(t2, t2, a2);
                a3 = Vector512.FusedMultiplyAdd(t3, t3, a3);
            }
            if (n - i >= 16) { var t = Vector512.LoadUnsafe(ref x, (nuint)i); a0 = Vector512.FusedMultiplyAdd(t, t, a0); i += 16; }
            if (n - i >= 16) { var t = Vector512.LoadUnsafe(ref x, (nuint)i); a1 = Vector512.FusedMultiplyAdd(t, t, a1); i += 16; }
            if (n - i >= 16) { var t = Vector512.LoadUnsafe(ref x, (nuint)i); a2 = Vector512.FusedMultiplyAdd(t, t, a2); i += 16; }
            var acc = (a0 + a2) + (a1 + a3);
            if (i < n)
            {
                var mask = Vector512.LessThan(Vector512.Create(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Vector512.Create(n - i));
                fixed (float* px = row)
                {
                    var t = Avx512F.MaskLoad(px + i, mask.AsSingle(), Vector512<float>.Zero);
                    acc = Vector512.ConditionalSelect(mask.AsSingle(), Vector512.FusedMultiplyAdd(t, t, acc), acc);
                }
            }
            return Tree512(acc);
        }
        else
        {
            Span<float> a = stackalloc float[64];
            a.Clear();
            for (; i + 64 <= n; i += 64)
                for (int l = 0; l < 64; l++) { float t = Unsafe.Add(ref x, i + l); a[l] = MathF.FusedMultiplyAdd(t, t, a[l]); }
            for (int acc = 0; acc < 3 && n - i >= 16; acc++, i += 16)
                for (int l = 0; l < 16; l++) { float t = Unsafe.Add(ref x, i + l); a[acc * 16 + l] = MathF.FusedMultiplyAdd(t, t, a[acc * 16 + l]); }
            for (int l = 0; l < 16; l++) v[l] = (a[l] + a[32 + l]) + (a[16 + l] + a[48 + l]);
        }
        for (int l = 0; i + l < n; l++) { float t = Unsafe.Add(ref x, i + l); v[l] = MathF.FusedMultiplyAdd(t, t, v[l]); }
        for (int l = 0; l < 8; l++) v[l] += v[l + 8];
        for (int l = 0; l < 4; l++) v[l] += v[l + 4];
        v[0] += v[2];
        v[1] += v[3];
        return v[0] + v[1];
    }

    /// <summary>
    /// avx_u32_acc4: four 8-lane accumulators of acc + x · x (AVX has no FMA: rounded product, rounded sum) over blocks of
    /// 32, up to three more blocks of 8, (0 + 2) + (1 + 3), the masked tail into lanes 0..n − 1, then 4 + 4, 2 + 2, 1 + 1.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float XnnRsum2Avx(ReadOnlySpan<float> row)
    {
        ref float x = ref MemoryMarshal.GetReference(row);
        int n = row.Length, i = 0;
        Span<float> v = stackalloc float[8];
        if (Vector256.IsHardwareAccelerated)
        {
            Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
            for (; i + 32 <= n; i += 32)
            {
                var t0 = Vector256.LoadUnsafe(ref x, (nuint)i);
                var t1 = Vector256.LoadUnsafe(ref x, (nuint)(i + 8));
                var t2 = Vector256.LoadUnsafe(ref x, (nuint)(i + 16));
                var t3 = Vector256.LoadUnsafe(ref x, (nuint)(i + 24));
                a0 += t0 * t0; a1 += t1 * t1; a2 += t2 * t2; a3 += t3 * t3;
            }
            if (n - i >= 8) { var t = Vector256.LoadUnsafe(ref x, (nuint)i); a0 += t * t; i += 8; }
            if (n - i >= 8) { var t = Vector256.LoadUnsafe(ref x, (nuint)i); a1 += t * t; i += 8; }
            if (n - i >= 8) { var t = Vector256.LoadUnsafe(ref x, (nuint)i); a2 += t * t; i += 8; }
            ((a0 + a2) + (a1 + a3)).CopyTo(v);
        }
        else
        {
            Span<float> a = stackalloc float[32];
            a.Clear();
            for (; i + 32 <= n; i += 32)
                for (int l = 0; l < 32; l++) { float t = Unsafe.Add(ref x, i + l); a[l] += t * t; }
            for (int acc = 0; acc < 3 && n - i >= 8; acc++, i += 8)
                for (int l = 0; l < 8; l++) { float t = Unsafe.Add(ref x, i + l); a[acc * 8 + l] += t * t; }
            for (int l = 0; l < 8; l++) v[l] = (a[l] + a[16 + l]) + (a[8 + l] + a[24 + l]);
        }
        for (int l = 0; i + l < n; l++) { float t = Unsafe.Add(ref x, i + l); v[l] += t * t; }
        for (int l = 0; l < 4; l++) v[l] += v[l + 4];
        v[0] += v[2];
        v[1] += v[3];
        return v[0] + v[1];
    }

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
            var rows = new LastAxisRows { In = inp, Out = outp, Red = (int)red, Type = type, Exact = ctx?.ExactRequantization ?? true, ManyRows = outer > 1 };
            // Default mode: XNNPACK's rsum, under its FTZ + DAZ.
            using var ftz = rows.Exact ? default : XnnFpu.Enter();
            // Port note: upstream's reduction is single-threaded. Rows are split across the backend's threads like the
            // row-split kernels around it (layer norm after a FULLY_CONNECTED), so each core reads the rows it wrote.
            int threads = ctx?.EffectiveNumThreads ?? 1;
            if (threads > 1 && outer >= threads && outer * red >= 1 << 13) ctx!.ExecuteRanges(threads, outer, ref rows);
            else rows.Run(0, outer);
            return true;
        }
        var cols = new InnerColumns { In = inp, Out = outp, Outer = outer, Red = red, N = inner, Type = type };
        long blocks = (inner + 15) / 16;
        int nt = ctx?.EffectiveNumThreads ?? 1;
        // Port note: upstream's reduction is single-threaded. Every output is computed by the same per-element sequence
        // whichever 16-column block holds it, so splitting the columns across threads leaves the results unchanged.
        if (nt > 1 && !QuantMean.DisableParallel && blocks >= 4 && outer * red * inner >= 1 << 14) ctx!.ExecuteRanges((int)Math.Min(nt, blocks), blocks, ref cols);
        else cols.Run(0, blocks);
        return true;
    }

    /// <summary>
    /// dst[c] = ((x[0, c] + x[1, c]) + ...) + x[rows - 1, c] (divided by rows for a mean) for c &lt; n, rows of stride
    /// <paramref name="ld"/>: the per-element sequence of the row-by-row TensorPrimitives.Add loop, with the running
    /// sums of up to 4 vectors of columns in registers instead of a store and reload per row.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SumColumns(float* x, long rows, long ld, int n, float* dst, bool mean)
    {
        int w = Vector<float>.Count, c = 0;
        float red = rows;
        var vred = new Vector<float>(red);
        if (Vector.IsHardwareAccelerated)
        {
            for (; c <= n - 4 * w; c += 4 * w)
            {
                float* p = x + c;
                var a0 = Vector.Load(p); var a1 = Vector.Load(p + w); var a2 = Vector.Load(p + 2 * w); var a3 = Vector.Load(p + 3 * w);
                for (long j = 1; j < rows; j++)
                {
                    p += ld;
                    a0 += Vector.Load(p); a1 += Vector.Load(p + w); a2 += Vector.Load(p + 2 * w); a3 += Vector.Load(p + 3 * w);
                }
                if (mean) { a0 /= vred; a1 /= vred; a2 /= vred; a3 /= vred; }
                a0.Store(dst + c); a1.Store(dst + c + w); a2.Store(dst + c + 2 * w); a3.Store(dst + c + 3 * w);
            }
            for (; c <= n - w; c += w)
            {
                float* p = x + c;
                var a0 = Vector.Load(p);
                for (long j = 1; j < rows; j++) { p += ld; a0 += Vector.Load(p); }
                if (mean) a0 /= vred;
                a0.Store(dst + c);
            }
        }
        for (; c < n; c++)
        {
            float* p = x + c;
            float a = *p;
            for (long j = 1; j < rows; j++) { p += ld; a += *p; }
            dst[c] = mean ? a / red : a;
        }
    }

    /// <summary>Reduction of [outer, red, n] over red, for the outputs in 16-column blocks [start, end).</summary>
    private struct InnerColumns : IRangeTask
    {
        public float* In, Out;
        public long Outer, Red, N;
        public ReduceType Type;
        public readonly void Run(long start, long end)
        {
            long c0 = start * 16, c1 = Math.Min(end * 16, N);
            int n = (int)(c1 - c0);
            if (Type is ReduceType.Sum or ReduceType.Mean)
            {
                for (long o = 0; o < Outer; o++) SumColumns(In + o * Red * N + c0, Red, N, n, Out + o * N + c0, Type == ReduceType.Mean);
                return;
            }
            for (long o = 0; o < Outer; o++)
            {
                var dst = new Span<float>(Out + o * N + c0, n);
                new ReadOnlySpan<float>(In + o * Red * N + c0, n).CopyTo(dst);
                for (long r = 1; r < Red; r++)
                {
                    var src = new ReadOnlySpan<float>(In + (o * Red + r) * N + c0, n);
                    switch (Type)
                    {
                        case ReduceType.Max: System.Numerics.Tensors.TensorPrimitives.Max(dst, src, dst); break;
                        case ReduceType.Min: System.Numerics.Tensors.TensorPrimitives.Min(dst, src, dst); break;
                        default: System.Numerics.Tensors.TensorPrimitives.Add(dst, src, dst); break;
                    }
                }
                if (Type == ReduceType.Mean) System.Numerics.Tensors.TensorPrimitives.Divide(dst, (float)Red, dst);
            }
        }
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
