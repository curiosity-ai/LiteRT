// Ports of tflite/kernels/{batch_matmul,resize_bilinear,resize_nearest_neighbor,l2norm}.cc
// (float paths; the quantized resizes are in ResizeQuantized.cs).
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Runtime.InteropServices;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using LiteRT.Runtime.Kernels.Internal;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe partial class BatchMatMulKernel
{
    private const int SmallMRowsMax = 4;

    /// <summary>
    /// out[m, n] = Σ_k lhs[m, k] · rhs[n, k] (adj_y) for at most <see cref="SmallMRowsMax"/> rows: per 8 columns, 8 x 8
    /// blocks of the RHS are transposed in registers and each output is one multiply-add chain over k in order (fused
    /// where the CPU has FMA), like Gemm.Run over a packed RHS. Work items are (batch, 64-column block).
    /// </summary>
    private struct SmallMTask : IRangeTask
    {
        public float* Lhs, Rhs, Out;
        public long LhsMat, RhsMat;
        public int M, N, K, BlocksPerBatch;
        public long* BL, BR;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Run(long start, long end)
        {
            int m = M, n = N, k = K;
            for (long item = start; item < end; item++)
            {
                long b = item / BlocksPerBatch;
                int n0 = (int)(item % BlocksPerBatch) * 64, n1 = Math.Min(n, n0 + 64);
                float* a = Lhs + BL[b] * LhsMat;
                float* r = Rhs + BR[b] * RhsMat;
                float* o = Out + b * m * n;
                int j = n0;
                for (; j + 8 <= n1; j += 8) Block8(a, r + (long)j * k, o + j, m, n, k);
                for (; j < n1; j++)
                    for (int i = 0; i < m; i++)
                    {
                        float acc = 0f;
                        float* ai = a + (long)i * k, rj = r + (long)j * k;
                        for (int kk = 0; kk < k; kk++) acc = MulAdd(ai[kk], rj[kk], acc);
                        o[(long)i * n + j] = acc;
                    }
            }
        }

        private static float MulAdd(float x, float y, float z) =>
            System.Runtime.Intrinsics.X86.Fma.IsSupported ? MathF.FusedMultiplyAdd(x, y, z) : x * y + z;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static System.Runtime.Intrinsics.Vector256<float> MulAdd(System.Runtime.Intrinsics.Vector256<float> x,
            System.Runtime.Intrinsics.Vector256<float> y, System.Runtime.Intrinsics.Vector256<float> z) =>
            System.Runtime.Intrinsics.Vector256.MultiplyAddEstimate(x, y, z);

        /// <summary>Columns j..j+7 (rows r[0..7] of the RHS) for every LHS row.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Block8(float* a, float* r, float* o, int m, int ldo, int k)
        {
            Span<System.Runtime.Intrinsics.Vector256<float>> acc = stackalloc System.Runtime.Intrinsics.Vector256<float>[SmallMRowsMax];
            acc.Clear();
            Span<System.Runtime.Intrinsics.Vector256<float>> t = stackalloc System.Runtime.Intrinsics.Vector256<float>[8];
            int kb = 0;
            for (; kb + 8 <= k; kb += 8)
            {
                Transpose8x8(r + kb, k, t);
                for (int i = 0; i < m; i++)
                {
                    float* ai = a + (long)i * k + kb;
                    var c = acc[i];
                    c = MulAdd(System.Runtime.Intrinsics.Vector256.Create(ai[0]), t[0], c);
                    c = MulAdd(System.Runtime.Intrinsics.Vector256.Create(ai[1]), t[1], c);
                    c = MulAdd(System.Runtime.Intrinsics.Vector256.Create(ai[2]), t[2], c);
                    c = MulAdd(System.Runtime.Intrinsics.Vector256.Create(ai[3]), t[3], c);
                    c = MulAdd(System.Runtime.Intrinsics.Vector256.Create(ai[4]), t[4], c);
                    c = MulAdd(System.Runtime.Intrinsics.Vector256.Create(ai[5]), t[5], c);
                    c = MulAdd(System.Runtime.Intrinsics.Vector256.Create(ai[6]), t[6], c);
                    c = MulAdd(System.Runtime.Intrinsics.Vector256.Create(ai[7]), t[7], c);
                    acc[i] = c;
                }
            }
            for (int i = 0; i < m; i++)
            {
                var lanes = acc[i];
                float* ai = a + (long)i * k;
                for (int l = 0; l < 8; l++)
                {
                    float c = lanes.GetElement(l);
                    for (int kk = kb; kk < k; kk++) c = MulAdd(ai[kk], r[(long)l * k + kk], c);
                    o[(long)i * ldo + l] = c;
                }
            }
        }

        private static void Transpose8x8(float* src, int lds, Span<System.Runtime.Intrinsics.Vector256<float>> t)
        {
            var r0 = Avx.LoadVector256(src); var r1 = Avx.LoadVector256(src + lds);
            var r2 = Avx.LoadVector256(src + 2L * lds); var r3 = Avx.LoadVector256(src + 3L * lds);
            var r4 = Avx.LoadVector256(src + 4L * lds); var r5 = Avx.LoadVector256(src + 5L * lds);
            var r6 = Avx.LoadVector256(src + 6L * lds); var r7 = Avx.LoadVector256(src + 7L * lds);
            var t0 = Avx.UnpackLow(r0, r1); var t1 = Avx.UnpackHigh(r0, r1);
            var t2 = Avx.UnpackLow(r2, r3); var t3 = Avx.UnpackHigh(r2, r3);
            var t4 = Avx.UnpackLow(r4, r5); var t5 = Avx.UnpackHigh(r4, r5);
            var t6 = Avx.UnpackLow(r6, r7); var t7 = Avx.UnpackHigh(r6, r7);
            var u0 = Avx.Shuffle(t0, t2, 0x44); var u1 = Avx.Shuffle(t0, t2, 0xEE);
            var u2 = Avx.Shuffle(t1, t3, 0x44); var u3 = Avx.Shuffle(t1, t3, 0xEE);
            var u4 = Avx.Shuffle(t4, t6, 0x44); var u5 = Avx.Shuffle(t4, t6, 0xEE);
            var u6 = Avx.Shuffle(t5, t7, 0x44); var u7 = Avx.Shuffle(t5, t7, 0xEE);
            t[0] = Avx.Permute2x128(u0, u4, 0x20); t[1] = Avx.Permute2x128(u1, u5, 0x20);
            t[2] = Avx.Permute2x128(u2, u6, 0x20); t[3] = Avx.Permute2x128(u3, u7, 0x20);
            t[4] = Avx.Permute2x128(u0, u4, 0x31); t[5] = Avx.Permute2x128(u1, u5, 0x31);
            t[6] = Avx.Permute2x128(u2, u6, 0x31); t[7] = Avx.Permute2x128(u3, u7, 0x31);
        }
    }

    /// <summary>Float BATCH_MATMUL over batches [Batches·t/Tasks, Batches·(t+1)/Tasks) of task t.</summary>
    private struct FloatBatchTask : IRangeTask
    {
        public float* Lhs, Rhs, Out, Scratch;
        public long LhsMat, RhsMat, Batches;
        public int M, N, K, Tasks;
        public bool AdjX, AdjY;
        public long* BL, BR;
        public PackedMatrix[] Packs;

        public void Run(long start, long end)
        {
            for (long t = start; t < end; t++)
            {
                long b0 = Batches * t / Tasks, b1 = Batches * (t + 1) / Tasks;
                var pack = Packs[t];
                int m = M, n = N, k = K;
                float* scratch = Scratch + t * (long)m * k;
                long prevRb = -1;
                for (long b = b0; b < b1; b++)
                {
                    float* l = Lhs + BL[b] * LhsMat;
                    float* r = Rhs + BR[b] * RhsMat;
                    if (BR[b] != prevRb)
                    {
                        if (AdjY) pack.PackRowMajorNK(r, n, k, k, XnnGemmKind.BatchMatMul);
                        else pack.PackRowMajorKN(r, n, k, n, XnnGemmKind.BatchMatMul);
                        prevRb = BR[b];
                    }
                    float* a = l;
                    if (AdjX)
                    {
                        for (int i = 0; i < m; i++)
                            for (int j = 0; j < k; j++)
                                scratch[(long)i * k + j] = l[(long)j * m + i];
                        a = scratch;
                    }
                    Gemm.Run(m, n, k, a, k, pack, Out + b * m * n, n, null, float.NegativeInfinity, float.PositiveInfinity, null);
                }
            }
        }
    }

    private sealed class OpData : IDisposable
    {
        public readonly PackedMatrix Packed = new();
        /// <summary>Float path, batches split across threads: one packed RHS per task, and per-batch matrix offsets.</summary>
        public PackedMatrix[] TaskPacks = [];
        public long[] BatchLhs = [], BatchRhs = [];
        /// <summary>Batched float path: pack index per batch, the distinct RHS offsets, LHS pointers.</summary>
        public int[] PackOf = [];
        public readonly List<long> DistinctRhs = [];
        public nint[] LhsPtrs = [];
        public int OutputMultiplier, OutputShift, ActMin, ActMax;
        public float* LhsScratch;
        public long LhsScratchSize;
        public bool BlockwiseRhs, Hybrid;
        public ScratchBuffer HybridQuant, HybridRow, HybridScales, HybridOffsets, HybridRowSums;
        public ScratchBuffer RhsUnpacked, XRow, BlockSums;
        public float[] Scales = [], ZeroPoints = [0f];
        // int8 x int8 GEMM path (see EvalInt8Gemm).
        public bool UseGemm, RhsPacked;
        public PackedInt8Matrix[] RhsPacks = [];
        public ScratchBuffer QBias, QMult, QShift, QLeft, QRight, QScale, LhsT;
        /// <summary>Default mode, int8 x int8 -> int8 that the XNNPACK delegate takes: XNNPACK's fp32 requantization
        /// scale s_a · s_b / s_out (float); 0 selects the builtin kernel's MultiplyByQuantizedMultiplier.</summary>
        public float XnnScale;
        /// <summary>Default mode, float32 x constant int8 that the XNNPACK delegate takes (BatchMatMulQd8.cs); null otherwise.</summary>
        public Qd8State? Qd8;
        public void EnsureLhs(long n)
        {
            if (n <= LhsScratchSize) return;
            if (LhsScratch != null) NativeMemory.AlignedFree(LhsScratch);
            LhsScratch = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
            LhsScratchSize = n;
        }
        public void Dispose()
        {
            Packed.Dispose();
            foreach (var tp in TaskPacks) tp.Dispose();
            if (LhsScratch != null) NativeMemory.AlignedFree(LhsScratch);
            LhsScratch = null;
            RhsUnpacked.Free();
            HybridQuant.Free();
            HybridRow.Free();
            HybridScales.Free();
            HybridOffsets.Free();
            HybridRowSums.Free();
            XRow.Free();
            BlockSums.Free();
            foreach (var pk in RhsPacks) pk.Dispose();
            QBias.Free(); QMult.Free(); QShift.Free(); QLeft.Free(); QRight.Free(); QScale.Free(); LhsT.Free();
            Qd8?.Dispose();
            Qd8 = null;
        }
    }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new OpData(),
        Free = (c, d) => (d as OpData)?.Dispose(),
        Prepare = Prepare,
        Invoke = Eval,
    };

    private static int[] OutputShape(TfLiteTensor lhs, TfLiteTensor rhs, bool adjX, bool adjY)
    {
        int lr = lhs.Dims.Length, rr = rhs.Dims.Length;
        int outRank = Math.Max(lr, rr);
        var shape = new int[outRank];
        // Broadcast batch dims.
        for (int i = 0; i < outRank - 2; i++)
        {
            int li = i - (outRank - lr), ri = i - (outRank - rr);
            int ld = li >= 0 ? lhs.Dims[li] : 1, rd = ri >= 0 ? rhs.Dims[ri] : 1;
            EnsureMsg(ld == rd || ld == 1 || rd == 1, "Batch dimensions of BATCH_MATMUL inputs are not broadcastable.");
            shape[i] = ld == 1 ? rd : ld;
        }
        int lhsRows = adjX ? lhs.Dims[lr - 1] : lhs.Dims[lr - 2];
        int rhsCols = adjY ? rhs.Dims[rr - 2] : rhs.Dims[rr - 1];
        shape[outRank - 2] = lhsRows;
        shape[outRank - 1] = rhsCols;
        return shape;
    }

    private static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n)
    {
        EnsureEq(NumInputs(n), 2);
        EnsureEq(NumOutputs(n), 1);
        var p = (TfLiteBatchMatMulParams)n.BuiltinData!;
        var lhs = GetInput(c, n, 0);
        var rhs = GetInput(c, n, 1);
        var output = GetOutput(c, n, 0);
        Ensure(lhs.Dims.Length >= 2 && lhs.Dims.Length <= 5);
        Ensure(rhs.Dims.Length >= 2 && rhs.Dims.Length <= 5);
        var od = (OpData)n.UserData!;
        od.BlockwiseRhs = rhs.Quantization.Type == TfLiteQuantizationType.BlockwiseQuantizationV2;
        if (od.BlockwiseRhs)
        {
            EnsureTypesEq(lhs.Type, TfLiteType.Int8);
            Ensure(output.Type is TfLiteType.Int8 or TfLiteType.Float32 or TfLiteType.Float16);
            Ensure(rhs.Type is TfLiteType.Int2 or TfLiteType.Int4 or TfLiteType.UInt4 or TfLiteType.Int8 or TfLiteType.UInt8
                or TfLiteType.Int16);
            Ensure(lhs.Params.Scale > 0 && float.IsFinite(lhs.Params.Scale));
            if (output.Type == TfLiteType.Int8) Ensure(output.Params.Scale > 0 && float.IsFinite(output.Params.Scale));
            PackedInt.ValidateBlockwiseV2(c, rhs, rhs.Quantization.BlockwiseV2);
            (od.ActMin, od.ActMax) = (sbyte.MinValue, sbyte.MaxValue);
            int kb = p.AdjX ? lhs.Dims[^2] : lhs.Dims[^1];
            EnsureEq(kb, p.AdjY ? rhs.Dims[^1] : rhs.Dims[^2]);
            // Port note: upstream allocates these per invocation.
            od.RhsUnpacked.Get<sbyte>(rhs.NumElements);
            od.XRow.Get<int>(kb);
            od.BlockSums.Get<long>(kb);
            return c.ResizeTensor(output, OutputShape(lhs, rhs, p.AdjX, p.AdjY));
        }
        Ensure(lhs.Type is TfLiteType.Float32 or TfLiteType.Int8 or TfLiteType.Int16);
        Ensure(rhs.Type is TfLiteType.Float32 or TfLiteType.Int8 or TfLiteType.Int16);
        Ensure((lhs.Type == TfLiteType.Float32 && rhs.Type == TfLiteType.Int8) || lhs.Type == rhs.Type ||
               (lhs.Type == TfLiteType.Int16 && rhs.Type == TfLiteType.Int8));
        bool validOut = lhs.Type switch
        {
            TfLiteType.Float32 => output.Type == TfLiteType.Float32,
            TfLiteType.Int8 => output.Type is TfLiteType.Int8 or TfLiteType.Int32 or TfLiteType.Float32 or TfLiteType.Float16,
            _ => output.Type == TfLiteType.Int16,
        };
        EnsureMsg(validOut, $"BATCH_MATMUL does not support output type {output.Type.GetName()} for input types {lhs.Type.GetName()} and {rhs.Type.GetName()}.");
        foreach (var t in new[] { lhs, rhs })
            EnsureMsg(t.Quantization.Type is TfLiteQuantizationType.NoQuantization or TfLiteQuantizationType.AffineQuantization,
                $"BATCH_MATMUL does not support {t.Quantization.Type} quantization of its inputs.");
        od.Hybrid = lhs.Type == TfLiteType.Float32 && rhs.Type == TfLiteType.Int8;
        if (od.Hybrid)
            EnsureMsg(!HasNonZeroZeroPoint(rhs), "Hybrid BATCH_MATMUL does not support non-zero zero points for its int8 right-hand side.");
        if (lhs.Type == TfLiteType.Int8 && rhs.Type == TfLiteType.Int8 && output.Type == TfLiteType.Int32)
            EnsureMsg(!HasNonZeroZeroPoint(lhs) && !HasNonZeroZeroPoint(rhs) && !HasNonZeroZeroPoint(output),
                "BATCH_MATMUL with int8 inputs and int32 output does not support non-zero zero points.");
        if (lhs.Type == TfLiteType.Int16)
        {
            EnsureEq(lhs.Params.ZeroPoint, 0);
            EnsureEq(rhs.Params.ZeroPoint, 0);
            EnsureEq(output.Params.ZeroPoint, 0);
        }
        bool int8ToFloat = lhs.Type == TfLiteType.Int8 && rhs.Type == TfLiteType.Int8 &&
                           output.Type is TfLiteType.Float32 or TfLiteType.Float16;
        if (int8ToFloat)
        {
            foreach (var t in new[] { lhs, rhs })
            {
                Ensure(t.Params.Scale > 0 && float.IsFinite(t.Params.Scale));
                if (t.Quantization.Affine is { } a)
                {
                    EnsureEq(a.Scale.Length, 1);
                    Ensure(a.ZeroPoint.Length <= 1);
                }
            }
        }
        else if (lhs.Type is TfLiteType.Int8 or TfLiteType.Int16 && output.Type != TfLiteType.Int32)
        {
            double real = GetQuantizedConvolutionMultiplier(lhs, rhs, null, output);
            Internal.QuantizationUtil.QuantizeMultiplier(real, out od.OutputMultiplier, out od.OutputShift);
            (od.ActMin, od.ActMax) = output.Type == TfLiteType.Int8 ? (sbyte.MinValue, sbyte.MaxValue) : (short.MinValue, short.MaxValue);
        }
        od.XnnScale = !c.CpuBackendContext.ExactRequantization && XnnTakesInt8(lhs, rhs, output)
            ? Requantize.Fp32Scale(lhs.Params.Scale, rhs.Params.Scale, output.Params.Scale)
            : 0f;
        if (od.Hybrid)
        {
            // Temporaries of InitializeTemporaries (kept in OpData).
            int rr = rhs.Dims.Length;
            var a = rhs.Quantization.Affine;
            Ensure(a != null);
            if (a!.Scale.Length > 1)
            {
                // The rhs as EvalHybrid sees it (transposed by GetTempRhs unless adj_y) has the channels at rank - 2.
                int qd = a.QuantizedDimension;
                int tqd = p.AdjY ? qd : qd == rr - 1 ? rr - 2 : qd == rr - 2 ? rr - 1 : qd;
                Ensure(tqd == rr - 2);
                EnsureEq(a.Scale.Length, p.AdjY ? rhs.Dims[rr - 2] : rhs.Dims[rr - 1]);
            }
            int kk = p.AdjX ? lhs.Dims[^2] : lhs.Dims[^1];
            EnsureEq(kk, p.AdjY ? rhs.Dims[^1] : rhs.Dims[^2]);
            if (XnnTakesHybrid(c, p, lhs, rhs, output))
                PrepareQd8(p, od, lhs, rhs);
            else
            {
                od.Qd8?.Dispose();
                od.Qd8 = null;
                long rows = lhs.NumElements / Math.Max(kk, 1);
                od.HybridQuant.Get<byte>(Math.Max(lhs.NumElements, 1));
                od.HybridRow.Get<float>(Math.Max(kk, 1));
                od.HybridScales.Get<float>(rows);
                od.HybridOffsets.Get<int>(rows);
                od.HybridRowSums.Get<int>(rhs.NumElements / Math.Max(kk, 1));
                PrepareHybridGemm(od, rhs, kk, p.AdjY ? rhs.Dims[^2] : rhs.Dims[^1]);
            }
        }
        Ensure(lhs.Dims.Length >= 2 && lhs.Dims.Length <= 5);
        Ensure(rhs.Dims.Length >= 2 && rhs.Dims.Length <= 5);
        int accumLhs = p.AdjX ? lhs.Dims[^2] : lhs.Dims[^1];
        int accumRhs = p.AdjY ? rhs.Dims[^1] : rhs.Dims[^2];
        EnsureEq(accumLhs, accumRhs);
        PrepareInt8Gemm(p, od, lhs, rhs, output, accumLhs);
        return c.ResizeTensor(output, OutputShape(lhs, rhs, p.AdjX, p.AdjY));
    }

    /// <summary>
    /// Large float batches on several threads: every distinct RHS packed in parallel, then one GEMM dispatch over all
    /// (batch, tile) pairs (instead of a serial pack and a fork-join GEMM per batch). Same tiles and FMA chains.
    /// </summary>
    private static bool EvalFloatBatched(OpData data, bool adjY, float* lhs, float* rhs, float* output, int m, int nn, int k,
        long batches, int nb, ReadOnlySpan<long> ls, ReadOnlySpan<long> rs, ReadOnlySpan<int> outBatch, long lhsMat, long rhsMat,
        CpuBackendContext cpu)
    {
        if (batches > int.MaxValue) return false;
        Span<int> idx = stackalloc int[Math.Max(nb, 1)];
        idx.Clear();
        if (data.BatchLhs.Length != batches) { data.BatchLhs = new long[batches]; data.BatchRhs = new long[batches]; }
        if (data.PackOf.Length != batches) data.PackOf = new int[batches];
        var distinct = data.DistinctRhs;
        distinct.Clear();
        long lb = 0, rb = 0;
        for (long b = 0; b < batches; b++)
        {
            data.BatchLhs[b] = lb; data.BatchRhs[b] = rb;
            int pi = distinct.IndexOf(rb);
            if (pi < 0) { pi = distinct.Count; distinct.Add(rb); }
            data.PackOf[b] = pi;
            for (int d = nb - 1; d >= 0; d--)
            {
                lb += ls[d]; rb += rs[d];
                if (++idx[d] < outBatch[d]) break;
                lb -= ls[d] * idx[d]; rb -= rs[d] * idx[d];
                idx[d] = 0;
            }
        }
        if (data.TaskPacks.Length < distinct.Count)
        {
            int old = data.TaskPacks.Length;
            Array.Resize(ref data.TaskPacks, distinct.Count);
            for (int t = old; t < distinct.Count; t++) data.TaskPacks[t] = new PackedMatrix();
        }
        if (data.LhsPtrs.Length != batches) data.LhsPtrs = new nint[batches];
        for (long b = 0; b < batches; b++) data.LhsPtrs[b] = (nint)(lhs + data.BatchLhs[b] * lhsMat);
        fixed (long* dr = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(distinct))
        {
            var pack = new PackTask { Rhs = rhs, RhsMat = rhsMat, Distinct = dr, Packs = data.TaskPacks, N = nn, K = k, AdjY = adjY };
            cpu.ExecuteRanges(Math.Min(cpu.EffectiveNumThreads, distinct.Count), distinct.Count, ref pack);
        }
        fixed (nint* ap = data.LhsPtrs) fixed (int* po = data.PackOf)
            return Gemm.RunBatched((int)batches, m, nn, k, (float**)ap, k, data.TaskPacks, po, output, (long)m * nn, nn, cpu);
    }

    private struct PackTask : IRangeTask
    {
        public float* Rhs;
        public long RhsMat;
        public long* Distinct;
        public PackedMatrix[] Packs;
        public int N, K;
        public bool AdjY;
        public readonly void Run(long start, long end)
        {
            for (long i = start; i < end; i++)
            {
                float* r = Rhs + Distinct[i] * RhsMat;
                if (AdjY) Packs[i].PackRowMajorNK(r, N, K, K, XnnGemmKind.BatchMatMul);   // rhs is [N, K]
                else Packs[i].PackRowMajorKN(r, N, K, N, XnnGemmKind.BatchMatMul);        // rhs is [K, N]
            }
        }
    }

    /// <summary>
    /// Exact mode, float: the builtin kernel's order. On x86 upstream's optimized BatchMatMul runs Eigen's GEMM built
    /// for baseline SSE (no FMA): every output is Σ_k lhs[m,k]·rhs[k,n] added left to right, each product and sum rounded
    /// separately (verified bit-exact against the ai-edge-litert wheel). Rows are vectorized across n (no contraction:
    /// the JIT does not fuse a·b + c).
    /// </summary>
    private static void EvalFloatExact(OpData data, TfLiteTensor lhs, TfLiteTensor rhs, TfLiteTensor output, bool adjX, bool adjY,
        int m, int nn, int k, long batches, int nb, ReadOnlySpan<long> ls, ReadOnlySpan<long> rs, ReadOnlySpan<int> outBatch,
        long lhsMat, long rhsMat, CpuBackendContext cpu)
    {
        Span<int> idx = stackalloc int[Math.Max(nb, 1)];
        idx.Clear();
        long lb = 0, rb = 0;
        float* rT = adjY ? data.RhsUnpacked.Get<float>((long)k * nn) : null;
        for (long b = 0; b < batches; b++)
        {
            float* l = (float*)lhs.Data + lb * lhsMat;
            float* r = (float*)rhs.Data + rb * rhsMat;
            if (adjY)
            {
                // rhs is [N, K]: transpose into [K, N].
                for (int j = 0; j < nn; j++)
                    for (int kk = 0; kk < k; kk++)
                        rT[(long)kk * nn + j] = r[(long)j * k + kk];
                r = rT;
            }
            var task = new ExactRowsTask { L = l, R = r, Out = (float*)output.Data + b * m * nn, M = m, N = nn, K = k, AdjX = adjX };
            cpu.ExecuteRanges(Math.Max(1, Math.Min(cpu.EffectiveNumThreads, m)), m, ref task);
            for (int d = nb - 1; d >= 0; d--)
            {
                lb += ls[d]; rb += rs[d];
                if (++idx[d] < outBatch[d]) break;
                lb -= ls[d] * idx[d]; rb -= rs[d] * idx[d];
                idx[d] = 0;
            }
        }
    }

    private struct ExactRowsTask : IRangeTask
    {
        public float* L, R, Out;
        public int M, N, K;
        public bool AdjX;
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Run(long start, long end)
        {
            int n = N, k = K, w = Vector<float>.Count;
            for (long i = start; i < end; i++)
            {
                float* o = Out + i * n;
                new Span<float>(o, n).Clear();
                for (int kk = 0; kk < k; kk++)
                {
                    float a = AdjX ? L[(long)kk * M + i] : L[i * k + kk];
                    float* r = R + (long)kk * n;
                    var av = new Vector<float>(a);
                    int j = 0;
                    for (; j + w <= n; j += w)
                    {
                        var prod = av * Vector.Load(r + j);
                        (Vector.Load(o + j) + prod).Store(o + j);
                    }
                    for (; j < n; j++) o[j] = o[j] + a * r[j];
                }
            }
        }
    }

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n)
    {
        var p = (TfLiteBatchMatMulParams)n.BuiltinData!;
        var data = (OpData)n.UserData!;
        var lhs = GetInput(c, n, 0);
        var rhs = GetInput(c, n, 1);
        var output = GetOutput(c, n, 0);
        if (data.BlockwiseRhs)
        {
            EvalInt8BlockwiseRhs(c, data, lhs, rhs, p.AdjX, p.AdjY, output);
            return TfLiteStatus.Ok;
        }
        if (data.Hybrid)
        {
            if (data.Qd8 != null) EvalQd8(c, p, data, lhs, rhs, output);
            else if (ForceReference) EvalHybrid(p, data, lhs, rhs, output);
            else EvalHybridGemm(c, p, data, lhs, rhs, output);
            return TfLiteStatus.Ok;
        }
        if (data.UseGemm && !ForceReference)
        {
            EvalInt8Gemm(c, p, data, lhs, rhs, output);
            return TfLiteStatus.Ok;
        }
        if (lhs.Type != TfLiteType.Float32)
        {
            EvalQuantized(p, data, lhs, rhs, output);
            return TfLiteStatus.Ok;
        }
        int outRank = output.Dims.Length;
        int m = output.Dims[^2], nn = output.Dims[^1];
        int k = p.AdjX ? lhs.Dims[^2] : lhs.Dims[^1];
        long batches = output.NumElements / Math.Max(1L, (long)m * nn);
        // Per-batch offsets with broadcasting.
        int nb = outRank - 2;
        Span<long> ls = stackalloc long[Math.Max(nb, 1)];
        Span<long> rs = stackalloc long[Math.Max(nb, 1)];
        var outBatch = output.Dims.AsSpan(0, nb);
        Elementwise.BroadcastStrides(lhs.Dims.AsSpan(0, lhs.Dims.Length - 2), outBatch, ls[..nb]);
        Elementwise.BroadcastStrides(rhs.Dims.AsSpan(0, rhs.Dims.Length - 2), outBatch, rs[..nb]);
        long lhsMat = (long)lhs.Dims[^1] * lhs.Dims[^2];
        long rhsMat = (long)rhs.Dims[^1] * rhs.Dims[^2];
        Span<int> idx = stackalloc int[Math.Max(nb, 1)];
        long lb = 0, rb = 0;
        long prevRb = -1;
        var cpu = c.CpuBackendContext;
        if (cpu.ExactRequantization)
        {
            EvalFloatExact(data, lhs, rhs, output, p.AdjX, p.AdjY, m, nn, k, batches, nb, ls, rs, outBatch, lhsMat, rhsMat, cpu);
            return TfLiteStatus.Ok;
        }
        // XNNPACK's batch matrix multiply (FTZ + DAZ).
        using var ftz = XnnFpu.Enter();
        int threads = cpu.EffectiveNumThreads;
        if (p.AdjY && !p.AdjX && m <= SmallMRowsMax && System.Runtime.Intrinsics.X86.Avx.IsSupported && !ForceReference)
        {
            // Port note: few LHS rows (decode attention) against a transposed RHS: no packing (it would copy the whole
            // RHS, e.g. a 4096-position KV cache, for two rows); same FMA chains as the packed GEMM.
            if (data.BatchLhs.Length != batches) { data.BatchLhs = new long[batches]; data.BatchRhs = new long[batches]; }
            for (long b = 0; b < batches; b++)
            {
                data.BatchLhs[b] = lb; data.BatchRhs[b] = rb;
                for (int d = nb - 1; d >= 0; d--)
                {
                    lb += ls[d]; rb += rs[d];
                    if (++idx[d] < outBatch[d]) break;
                    lb -= ls[d] * idx[d]; rb -= rs[d] * idx[d];
                    idx[d] = 0;
                }
            }
            fixed (long* bl = data.BatchLhs) fixed (long* br = data.BatchRhs)
            {
                int blocksPerBatch = (nn + 63) / 64;
                var task = new SmallMTask
                {
                    Lhs = (float*)lhs.Data, Rhs = (float*)rhs.Data, Out = (float*)output.Data, LhsMat = lhsMat, RhsMat = rhsMat,
                    M = m, N = nn, K = k, BL = bl, BR = br, BlocksPerBatch = blocksPerBatch,
                };
                long total = batches * blocksPerBatch;
                if (threads > 1 && total > 1 && (long)m * nn * k >= 1 << 14) cpu.ExecuteRanges(threads, total, ref task);
                else task.Run(0, total);
            }
            return TfLiteStatus.Ok;
        }
        if (threads > 1 && batches >= threads && (long)m * nn * k <= 1L << 22)
        {
            // Port note: many small matrices (attention heads): whole batches per task, each packing its RHS and
            // running a single-threaded GEMM, instead of a serial pack plus a tiny fork-join GEMM per batch.
            int tasks = threads;
            if (data.BatchLhs.Length != batches) { data.BatchLhs = new long[batches]; data.BatchRhs = new long[batches]; }
            for (long b = 0; b < batches; b++)
            {
                data.BatchLhs[b] = lb; data.BatchRhs[b] = rb;
                for (int d = nb - 1; d >= 0; d--)
                {
                    lb += ls[d]; rb += rs[d];
                    if (++idx[d] < outBatch[d]) break;
                    lb -= ls[d] * idx[d]; rb -= rs[d] * idx[d];
                    idx[d] = 0;
                }
            }
            if (data.TaskPacks.Length < tasks)
            {
                int old = data.TaskPacks.Length;
                Array.Resize(ref data.TaskPacks, tasks);
                for (int t = old; t < tasks; t++) data.TaskPacks[t] = new PackedMatrix();
            }
            if (p.AdjX) data.EnsureLhs((long)m * k * tasks);
            fixed (long* bl = data.BatchLhs) fixed (long* br = data.BatchRhs)
            {
                var task = new FloatBatchTask
                {
                    Lhs = (float*)lhs.Data, Rhs = (float*)rhs.Data, Out = (float*)output.Data, Scratch = data.LhsScratch,
                    LhsMat = lhsMat, RhsMat = rhsMat, M = m, N = nn, K = k, AdjX = p.AdjX, AdjY = p.AdjY,
                    BL = bl, BR = br, Packs = data.TaskPacks, Tasks = tasks, Batches = batches,
                };
                cpu.ExecuteRanges(tasks, tasks, ref task);
            }
            return TfLiteStatus.Ok;
        }
        if (threads > 1 && batches > 1 && !p.AdjX && EvalFloatBatched(data, p.AdjY, (float*)lhs.Data, (float*)rhs.Data,
                (float*)output.Data, m, nn, k, batches, nb, ls, rs, outBatch, lhsMat, rhsMat, cpu))
            return TfLiteStatus.Ok;
        if (p.AdjX) data.EnsureLhs((long)m * k);
        for (long b = 0; b < batches; b++)
        {
            float* l = (float*)lhs.Data + lb * lhsMat;
            float* r = (float*)rhs.Data + rb * rhsMat;
            if (rb != prevRb)
            {
                if (p.AdjY) data.Packed.PackRowMajorNK(r, nn, k, k, XnnGemmKind.BatchMatMul);   // rhs is [N, K]
                else data.Packed.PackRowMajorKN(r, nn, k, nn, XnnGemmKind.BatchMatMul);        // rhs is [K, N]
                prevRb = rb;
            }
            float* a = l;
            if (p.AdjX)
            {
                // lhs is [K, M]: transpose into scratch [M, K].
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < k; j++)
                        data.LhsScratch[(long)i * k + j] = l[(long)j * m + i];
                a = data.LhsScratch;
            }
            Gemm.Run(m, nn, k, a, k, data.Packed, (float*)output.Data + b * m * nn, nn, null,
                float.NegativeInfinity, float.PositiveInfinity, cpu);
            for (int d = nb - 1; d >= 0; d--)
            {
                lb += ls[d]; rb += rs[d];
                if (++idx[d] < outBatch[d]) break;
                lb -= ls[d] * idx[d]; rb -= rs[d] * idx[d];
                idx[d] = 0;
            }
        }
        return TfLiteStatus.Ok;
    }
}

public static unsafe partial class BatchMatMulKernel
{
    /// <summary>Port of batch_matmul.cc EvalInt8BlockwiseRhs (int8 lhs, N-D blockwise quantized rhs).</summary>
    private static void EvalInt8BlockwiseRhs(TfLiteContext c, OpData d, TfLiteTensor lhs, TfLiteTensor rhs, bool adjX, bool adjY,
        TfLiteTensor output)
    {
        var bq = rhs.Quantization.BlockwiseV2!;
        PackedInt.ValidateBlockwiseV2(c, rhs, bq);
        long outSize = output.NumElements;
        if (outSize == 0) return;
        Ensure(output.Data != null);
        int lr = lhs.Dims.Length, rr = rhs.Dims.Length, or = output.Dims.Length;
        int M = output.Dims[or - 2], N = output.Dims[or - 1];
        int K = adjX ? lhs.Dims[lr - 2] : lhs.Dims[lr - 1];
        if (K == 0)
        {
            if (output.Type == TfLiteType.Int8)
                new Span<sbyte>(output.Data, (int)outSize).Fill((sbyte)Math.Clamp(output.Params.ZeroPoint, d.ActMin, d.ActMax));
            else output.AsBytes().Clear();
            return;
        }
        Ensure(lhs.Data != null);
        PackedInt.ValidateBlockwiseV2Buffers(c, rhs, bq);
        var st = c.GetTensor(bq.Scale);
        var zt = bq.ZeroPoint != TfLiteConstants.OptionalTensor ? c.GetTensor(bq.ZeroPoint) : null;
        // Port note: the parameters are read once (they must be constant) instead of on every invocation.
        if (d.Scales.Length != st.NumElements) d.Scales = PackedInt.ReadParamsAsFloat(st);
        if (zt != null && d.ZeroPoints.Length != zt.NumElements) d.ZeroPoints = PackedInt.ReadParamsAsFloat(zt);
        sbyte* r8 = (sbyte*)rhs.Data;
        if (PackedInt.IsPacked(rhs.Type))
        {
            r8 = d.RhsUnpacked.Get<sbyte>(rhs.NumElements);
            PackedInt.Unpack(rhs, r8);
        }
        Span<long> lsd = stackalloc long[lr];
        Span<long> rsd = stackalloc long[rr];
        Span<long> ss = stackalloc long[rr];
        Span<long> zs = stackalloc long[rr];
        lsd[lr - 1] = 1;
        for (int i = lr - 2; i >= 0; i--) lsd[i] = lsd[i + 1] * lhs.Dims[i + 1];
        rsd[rr - 1] = 1;
        for (int i = rr - 2; i >= 0; i--) rsd[i] = rsd[i + 1] * rhs.Dims[i + 1];
        BlockStrides(st, ss);
        BlockStrides(zt, zs);
        long mStrideL = adjX ? lsd[lr - 1] : lsd[lr - 2], kStrideL = adjX ? lsd[lr - 2] : lsd[lr - 1];
        int kAxis = adjY ? rr - 1 : rr - 2, nAxis = adjY ? rr - 2 : rr - 1;
        long kStrideR = rsd[kAxis], nStrideR = rsd[nAxis];
        int kBlock = bq.BlockShape[kAxis], nBlock = bq.BlockShape[nAxis];
        int numKBlocks = 1 + (K - 1) / kBlock;
        int batchRank = or - 2, lhsLead = or - lr, rhsLead = or - rr;
        long numBatches = 1;
        for (int b = 0; b < batchRank; b++) numBatches *= output.Dims[b];
        sbyte* lhsData = (sbyte*)lhs.Data;
        int lhsZp = lhs.Params.ZeroPoint;
        double lhsScale = lhs.Params.Scale;
        bool i8 = output.Type == TfLiteType.Int8, f16 = output.Type == TfLiteType.Float16;
        int outZp = i8 ? output.Params.ZeroPoint : 0;
        double lhsToOut = i8 ? lhsScale / output.Params.Scale : 0.0;
        int* xRow = d.XRow.Get<int>(K);
        long* blockSums = d.BlockSums.Get<long>(numKBlocks);
        var rtype = rhs.Type;
        byte* ru8 = rhs.Data;
        short* r16 = (short*)rhs.Data;
        fixed (float* scales = d.Scales, zps = d.ZeroPoints)
        {
            for (long bi = 0; bi < numBatches; bi++)
            {
                long rem = bi, lOff = 0, rOff = 0, sOff = 0, zOff = 0;
                for (int b = batchRank - 1; b >= 0; b--)
                {
                    int outDim = output.Dims[b];
                    int coord = (int)(rem % outDim);
                    rem /= outDim;
                    if (b >= lhsLead)
                    {
                        int ax = b - lhsLead;
                        lOff += (lhs.Dims[ax] == 1 ? 0 : coord) * lsd[ax];
                    }
                    if (b >= rhsLead)
                    {
                        int ax = b - rhsLead;
                        int rc = rhs.Dims[ax] == 1 ? 0 : coord;
                        rOff += rc * rsd[ax];
                        int bc = rc / bq.BlockShape[ax];
                        sOff += bc * ss[ax];
                        zOff += bc * zs[ax];
                    }
                }
                sbyte* lb = lhsData + lOff;
                long outBatch = bi * ((long)M * N);
                for (int m = 0; m < M; m++)
                {
                    sbyte* lrow = lb + m * mStrideL;
                    for (int kb = 0; kb < numKBlocks; kb++)
                    {
                        int ks = kb * kBlock, ke = ks + Math.Min(kBlock, K - ks);
                        long sum = 0;
                        for (int k = ks; k < ke; k++)
                        {
                            int xc = lrow[k * kStrideL] - lhsZp;
                            xRow[k] = xc;
                            sum += xc;
                        }
                        blockSums[kb] = sum;
                    }
                    long outRow = outBatch + (long)m * N;
                    for (int nn = 0; nn < N; nn++)
                    {
                        long col = rOff + nn * nStrideR;
                        int nb = nn / nBlock;
                        long sBase = sOff + nb * ss[nAxis], zBase = zOff + nb * zs[nAxis];
                        double acc = 0.0;
                        for (int kb = 0; kb < numKBlocks; kb++)
                        {
                            int ks = kb * kBlock, ke = ks + Math.Min(kBlock, K - ks);
                            long dot = 0;
                            if (rtype == TfLiteType.UInt8)
                                for (int k = ks; k < ke; k++) dot += (long)xRow[k] * ru8[col + k * kStrideR];
                            else if (rtype == TfLiteType.Int16)
                                for (int k = ks; k < ke; k++) dot += (long)xRow[k] * r16[col + k * kStrideR];
                            else
                                for (int k = ks; k < ke; k++) dot += (long)xRow[k] * r8[col + k * kStrideR];
                            float sw = scales[sBase + kb * ss[kAxis]];
                            float zw = zt != null ? zps[zBase + kb * zs[kAxis]] : 0f;
                            acc += (double)sw * ((double)dot - (double)zw * (double)blockSums[kb]);
                        }
                        long oi = outRow + nn;
                        if (i8)
                        {
                            double rounded = Math.Round(acc * lhsToOut, MidpointRounding.AwayFromZero) + outZp;
                            ((sbyte*)output.Data)[oi] = double.IsNaN(rounded) ? (sbyte)0 : (sbyte)(int)Math.Clamp(rounded, d.ActMin, d.ActMax);
                        }
                        else
                        {
                            float v = (float)(acc * lhsScale);
                            if (f16) ((Half*)output.Data)[oi] = (Half)v;
                            else ((float*)output.Data)[oi] = v;
                        }
                    }
                }
            }
        }
    }

    private static void BlockStrides(TfLiteTensor? t, Span<long> s)
    {
        s.Clear();
        if (t == null) return;
        long stride = 1;
        for (int d = s.Length - 1; d >= 0; d--)
        {
            s[d] = t.Dims[d] == 1 ? 0 : stride;
            stride *= t.Dims[d];
        }
    }
}

public static unsafe partial class BatchMatMulKernel
{
    private static bool HasNonZeroZeroPoint(TfLiteTensor t)
    {
        if (t.Params.ZeroPoint != 0) return true;
        if (t.Quantization.Affine is { } a)
            foreach (int z in a.ZeroPoint)
                if (z != 0) return true;
        return false;
    }

    /// <summary>
    /// Whether the XNNPACK delegate takes an int8 x int8 -> int8 BATCH_MATMUL (xnnpack_delegate.cc VisitBatchMatMulNode:
    /// per-tensor qint8 operands and output, since a channelwise rhs is qcint8, which differs from the lhs type; the rhs
    /// zero point must be 0; xnn_validate_quantized_tensor: a finite positive scale). XNNPACK runs it as
    /// batch_matrix_multiply_nc_qs8 on the qs8_qc8w GEMM: exact int32 sums requantized in fp32 with
    /// s_a · s_b / s_out computed in float (subgraph/batch-matrix-multiply.c), round half to even.
    /// </summary>
    private static bool XnnTakesInt8(TfLiteTensor lhs, TfLiteTensor rhs, TfLiteTensor output)
    {
        if (lhs.Type != TfLiteType.Int8 || rhs.Type != TfLiteType.Int8 || output.Type != TfLiteType.Int8) return false;
        foreach (var t in new[] { lhs, rhs, output })
        {
            if (t.Quantization.Type != TfLiteQuantizationType.AffineQuantization || t.Quantization.Affine is not { } a ||
                a.Scale.Length != 1) return false;
            if (!(t.Params.Scale > 0 && float.IsFinite(t.Params.Scale))) return false;
        }
        return !HasNonZeroZeroPoint(rhs);
    }

    private enum QuantMode { Int8, Int16, Int16Int8, Int8Int32, Int8Float }

    /// <summary>
    /// reference_ops::BatchMatMul for the integer cases of batch_matmul.cc:
    /// EvalInt8Int8 (&lt;int8_t, int32_t&gt;), EvalInt16 (&lt;int16_t, int64_t&gt;), EvalInt16Int8
    /// (&lt;int8_t, int64_t, int16_t, int16_t&gt;): out = clamp(MBQM(Σ_k (L[i,k] − zp_l)(R[k,j] − zp_r)) + zp_out);
    /// EvalInt8Int32 (raw sums) and EvalInt8Float (BatchMatMulInt8ToFloat: (float)(Σ · (double)s_l · s_r)).
    /// Adjoint flags are handled by indexing.
    /// </summary>
    private static void EvalQuantized(TfLiteBatchMatMulParams p, OpData d, TfLiteTensor lhs, TfLiteTensor rhs, TfLiteTensor output)
    {
        var mode = lhs.Type == TfLiteType.Int16
            ? (rhs.Type == TfLiteType.Int8 ? QuantMode.Int16Int8 : QuantMode.Int16)
            : output.Type switch
            {
                TfLiteType.Int32 => QuantMode.Int8Int32,
                TfLiteType.Float32 or TfLiteType.Float16 => QuantMode.Int8Float,
                _ => QuantMode.Int8,
            };
        int outRank = output.Dims.Length;
        int m = output.Dims[^2], nn = output.Dims[^1];
        int k = p.AdjX ? lhs.Dims[^2] : lhs.Dims[^1];
        long batches = output.NumElements / Math.Max(1L, (long)m * nn);
        int nb = outRank - 2;
        Span<long> ls = stackalloc long[Math.Max(nb, 1)];
        Span<long> rs = stackalloc long[Math.Max(nb, 1)];
        var outBatch = output.Dims.AsSpan(0, nb);
        Elementwise.BroadcastStrides(lhs.Dims.AsSpan(0, lhs.Dims.Length - 2), outBatch, ls[..nb]);
        Elementwise.BroadcastStrides(rhs.Dims.AsSpan(0, rhs.Dims.Length - 2), outBatch, rs[..nb]);
        long lhsMat = (long)lhs.Dims[^1] * lhs.Dims[^2];
        long rhsMat = (long)rhs.Dims[^1] * rhs.Dims[^2];
        // Element strides of L[i, kk] and R[kk, j].
        long lI = p.AdjX ? 1 : k, lK = p.AdjX ? m : 1;
        long rK = p.AdjY ? 1 : nn, rJ = p.AdjY ? k : 1;
        int lOff = -lhs.Params.ZeroPoint, rOff = -rhs.Params.ZeroPoint, oOff = output.Params.ZeroPoint;
        double combined = (double)lhs.Params.Scale * (double)rhs.Params.Scale;
        Span<int> idx = stackalloc int[Math.Max(nb, 1)];
        idx.Clear();
        long lb = 0, rb = 0;
        for (long b = 0; b < batches; b++)
        {
            for (int i = 0; i < m; i++)
                for (int j = 0; j < nn; j++)
                {
                    long oi = b * m * nn + (long)i * nn + j;
                    int v;
                    switch (mode)
                    {
                        case QuantMode.Int16:
                        {
                            short* l = (short*)lhs.Data + lb * lhsMat + i * lI;
                            short* r = (short*)rhs.Data + rb * rhsMat + j * rJ;
                            long acc = 0;
                            for (int kk = 0; kk < k; kk++) acc += (long)(l[kk * lK] + lOff) * (r[kk * rK] + rOff);
                            v = Internal.QuantizationUtil.MultiplyByQuantizedMultiplier(acc, d.OutputMultiplier, d.OutputShift);
                            break;
                        }
                        case QuantMode.Int16Int8:
                        {
                            short* l = (short*)lhs.Data + lb * lhsMat + i * lI;
                            sbyte* r = (sbyte*)rhs.Data + rb * rhsMat + j * rJ;
                            long acc = 0;
                            for (int kk = 0; kk < k; kk++) acc += (long)(r[kk * rK] + rOff) * (l[kk * lK] + lOff);
                            v = Internal.QuantizationUtil.MultiplyByQuantizedMultiplier(acc, d.OutputMultiplier, d.OutputShift);
                            break;
                        }
                        case QuantMode.Int8Int32:
                        {
                            sbyte* l = (sbyte*)lhs.Data + lb * lhsMat + i * lI;
                            sbyte* r = (sbyte*)rhs.Data + rb * rhsMat + j * rJ;
                            int acc = 0;
                            for (int kk = 0; kk < k; kk++) acc += r[kk * rK] * l[kk * lK];
                            ((int*)output.Data)[oi] = acc;
                            continue;
                        }
                        case QuantMode.Int8Float:
                        {
                            sbyte* l = (sbyte*)lhs.Data + lb * lhsMat + i * lI;
                            sbyte* r = (sbyte*)rhs.Data + rb * rhsMat + j * rJ;
                            long acc = 0;
                            for (int kk = 0; kk < k; kk++) acc += (long)(r[kk * rK] + rOff) * (l[kk * lK] + lOff);
                            float f = (float)(acc * combined);
                            if (output.Type == TfLiteType.Float16) ((Half*)output.Data)[oi] = (Half)f;
                            else ((float*)output.Data)[oi] = f;
                            continue;
                        }
                        default:
                        {
                            sbyte* l = (sbyte*)lhs.Data + lb * lhsMat + i * lI;
                            sbyte* r = (sbyte*)rhs.Data + rb * rhsMat + j * rJ;
                            int acc = 0;
                            for (int kk = 0; kk < k; kk++) acc += (l[kk * lK] + lOff) * (r[kk * rK] + rOff);
                            if (d.XnnScale != 0f)
                            {
                                ((sbyte*)output.Data)[oi] = (sbyte)Requantize.Fp32Scalar(acc, d.XnnScale, oOff, d.ActMin, d.ActMax);
                                continue;
                            }
                            v = Internal.QuantizationUtil.MultiplyByQuantizedMultiplier(acc, d.OutputMultiplier, d.OutputShift);
                            break;
                        }
                    }
                    v += oOff;
                    v = Math.Max(v, d.ActMin);
                    v = Math.Min(v, d.ActMax);
                    if (mode == QuantMode.Int8) ((sbyte*)output.Data)[oi] = (sbyte)v; else ((short*)output.Data)[oi] = (short)v;
                }
            for (int dd = nb - 1; dd >= 0; dd--)
            {
                lb += ls[dd]; rb += rs[dd];
                if (++idx[dd] < outBatch[dd]) break;
                lb -= ls[dd] * idx[dd]; rb -= rs[dd] * idx[dd];
                idx[dd] = 0;
            }
        }
    }

    /// <summary>Test hook: run the reference int8 loop instead of the GEMM path.</summary>
    [ThreadStatic] internal static bool ForceReference;

    /// <summary>
    /// Port note: upstream's optimized int8 BATCH_MATMUL runs ruy; the port runs <see cref="GemmInt8"/>, whose
    /// accumulators plus the zero-point corrections below equal the reference int32 accumulator
    /// Σ_k (l + lhs_offset)(r + rhs_offset) exactly (integer arithmetic mod 2^32), so outputs are bit-exact.
    /// Float outputs need the sum to fit int32 like the reference's int64 one: K · 255² &lt; 2^31.
    /// </summary>
    private static void PrepareInt8Gemm(TfLiteBatchMatMulParams p, OpData od, TfLiteTensor lhs, TfLiteTensor rhs,
        TfLiteTensor output, int k)
    {
        od.UseGemm = !od.BlockwiseRhs && !od.Hybrid && lhs.Type == TfLiteType.Int8 && rhs.Type == TfLiteType.Int8 &&
                     (output.Type is TfLiteType.Int8 or TfLiteType.Int32 ||
                      (output.Type is TfLiteType.Float32 or TfLiteType.Float16 && k <= 33000));
        if (!od.UseGemm) return;
        int nn = p.AdjY ? rhs.Dims[^2] : rhs.Dims[^1];
        int m = p.AdjX ? lhs.Dims[^1] : lhs.Dims[^2];
        int rhsBatches = (int)(rhs.NumElements / Math.Max(1L, (long)k * nn));
        if (od.RhsPacks.Length != rhsBatches)
        {
            foreach (var pk in od.RhsPacks) pk.Dispose();
            od.RhsPacks = new PackedInt8Matrix[rhsBatches];
            for (int i = 0; i < rhsBatches; i++) od.RhsPacks[i] = new PackedInt8Matrix();
        }
        od.RhsPacked = false;
        od.QBias.Get<int>((long)rhsBatches * nn);
        if (p.AdjX) od.LhsT.Get<sbyte>((long)m * k);
        if (output.Type == TfLiteType.Int8)
        {
            int* mu = od.QMult.Get<int>(nn), sh = od.QShift.Get<int>(nn), le = od.QLeft.Get<int>(nn), ri = od.QRight.Get<int>(nn);
            for (int j = 0; j < nn; j++)
            {
                mu[j] = od.OutputMultiplier;
                sh[j] = od.OutputShift;
                le[j] = Math.Max(od.OutputShift, 0);
                ri[j] = Math.Max(-od.OutputShift, 0);
            }
            if (od.XnnScale != 0f)
            {
                float* sc = od.QScale.Get<float>(nn);
                for (int j = 0; j < nn; j++) sc[j] = od.XnnScale;
            }
        }
    }

    private static void EvalInt8Gemm(TfLiteContext c, TfLiteBatchMatMulParams p, OpData d, TfLiteTensor lhs, TfLiteTensor rhs,
        TfLiteTensor output)
    {
        int outRank = output.Dims.Length;
        int m = output.Dims[^2], nn = output.Dims[^1];
        int k = p.AdjX ? lhs.Dims[^2] : lhs.Dims[^1];
        long batches = output.NumElements / Math.Max(1L, (long)m * nn);
        if (batches == 0) return;
        int lOff = -lhs.Params.ZeroPoint, rOff = -rhs.Params.ZeroPoint;
        int cOff = lOff - 128;
        long rhsMat = (long)rhs.Dims[^1] * rhs.Dims[^2];
        long lhsMat = (long)lhs.Dims[^1] * lhs.Dims[^2];
        long rK = p.AdjY ? 1 : nn, rJ = p.AdjY ? k : 1;
        int* qBias = d.QBias.As<int>();
        if (!d.RhsPacked)
        {
            for (int rbi = 0; rbi < d.RhsPacks.Length; rbi++)
            {
                var pk = d.RhsPacks[rbi];
                pk.Pack((sbyte*)rhs.Data + rbi * rhsMat, nn, k, rJ, rK);
                int* eb = qBias + (long)rbi * nn;
                int kc = unchecked(rOff * k * cOff);
                for (int j = 0; j < nn; j++) eb[j] = unchecked(cOff * pk.RowSums[j] + kc);
            }
            d.RhsPacked = IsConstantTensor(rhs);
        }
        int nb = outRank - 2;
        Span<long> ls = stackalloc long[Math.Max(nb, 1)];
        Span<long> rs = stackalloc long[Math.Max(nb, 1)];
        var outBatch = output.Dims.AsSpan(0, nb);
        Elementwise.BroadcastStrides(lhs.Dims.AsSpan(0, lhs.Dims.Length - 2), outBatch, ls[..nb]);
        Elementwise.BroadcastStrides(rhs.Dims.AsSpan(0, rhs.Dims.Length - 2), outBatch, rs[..nb]);
        Span<int> idx = stackalloc int[Math.Max(nb, 1)];
        idx.Clear();
        long lb = 0, rb = 0;
        var ctx = c.CpuBackendContext;
        for (long b = 0; b < batches; b++)
        {
            var pk = d.RhsPacks[rb];
            sbyte* l = (sbyte*)lhs.Data + lb * lhsMat;
            if (p.AdjX)
            {
                // lhs is [K, M]: transpose into scratch [M, K].
                sbyte* t = d.LhsT.As<sbyte>();
                for (int i = 0; i < m; i++)
                    for (int kk = 0; kk < k; kk++)
                        t[(long)i * k + kk] = l[(long)kk * m + i];
                l = t;
            }
            var a = new FlipA { Src = l, LdSrc = k, K = k, Kp = pk.Kp, Xor = 0x80 };
            int* eb = qBias + rb * nn;
            if (output.Type == TfLiteType.Int8)
            {
                var stage = new Int8OutputStage
                {
                    EffectiveBias = eb, Multiplier = d.QMult.As<int>(), Shift = d.QShift.As<int>(),
                    LeftShift = d.QLeft.As<int>(), RightShift = d.QRight.As<int>(),
                    OutputOffset = output.Params.ZeroPoint, ActMin = d.ActMin, ActMax = d.ActMax,
                    Scale = d.XnnScale != 0f ? d.QScale.As<float>() : null,
                };
                // Bytes of the clamped int8 values; UInt8RequantEpilogue adds RowCoef · Σ_k (l + 128).
                var epi = new UInt8RequantEpilogue { Stage = stage, RowCoef = rOff, C = (byte*)output.Data + b * m * nn, Ldc = nn };
                GemmInt8.Run(m, nn, in a, pk, in epi, ctx);
            }
            else
            {
                var kind = output.Type switch
                {
                    TfLiteType.Int32 => RawInt32Epilogue.Kind.Int32,
                    TfLiteType.Float16 => RawInt32Epilogue.Kind.Float16,
                    _ => RawInt32Epilogue.Kind.Float32,
                };
                int es = output.Type == TfLiteType.Int32 || output.Type == TfLiteType.Float32 ? 4 : 2;
                var epi = new RawInt32Epilogue
                {
                    Output = kind, EffectiveBias = eb, RowCoef = rOff, Ldc = nn,
                    Scale = (double)lhs.Params.Scale * (double)rhs.Params.Scale,
                    C = (byte*)output.Data + b * m * nn * es,
                };
                GemmInt8.Run(m, nn, in a, pk, in epi, ctx);
            }
            for (int dd = nb - 1; dd >= 0; dd--)
            {
                lb += ls[dd]; rb += rs[dd];
                if (++idx[dd] < outBatch[dd]) break;
                lb -= ls[dd] * idx[dd]; rb -= rs[dd] * idx[dd];
                idx[dd] = 0;
            }
        }
    }

    /// <summary>
    /// Reference of <see cref="EvalHybridGemm"/>.
    /// Port of batch_matmul.cc EvalHybrid + reference_ops::BatchMatMul (hybrid): each lhs row is quantized with
    /// BatchQuantizeFloats; out[m, n] = sf[m] (· filter scale) · (int)(Σ w[n,k]·q[m,k] − row_sum[n] · offset[m]).
    /// </summary>
    private static void EvalHybrid(TfLiteBatchMatMulParams p, OpData d, TfLiteTensor lhs, TfLiteTensor rhs, TfLiteTensor output)
    {
        int outRank = output.Dims.Length;
        int m = output.Dims[^2], nn = output.Dims[^1];
        int k = p.AdjX ? lhs.Dims[^2] : lhs.Dims[^1];
        long lhsMat = (long)lhs.Dims[^1] * lhs.Dims[^2];
        long rhsMat = (long)rhs.Dims[^1] * rhs.Dims[^2];
        long lI = p.AdjX ? 1 : k, lK = p.AdjX ? m : 1;
        long rK = p.AdjY ? 1 : nn, rJ = p.AdjY ? k : 1;
        long lhsBatches = lhs.NumElements / Math.Max(1L, lhsMat), rhsBatches = rhs.NumElements / Math.Max(1L, rhsMat);
        byte* q = d.HybridQuant.As<byte>();
        float* row = d.HybridRow.As<float>();
        float* sf = d.HybridScales.As<float>();
        int* offs = d.HybridOffsets.As<int>();
        int* rowSums = d.HybridRowSums.As<int>();
        // BatchQuantizeFloats over every lhs row (rows of k values; adj_x rows are gathered first).
        float* x = (float*)lhs.Data;
        for (long lb = 0; lb < lhsBatches; lb++)
            for (int i = 0; i < m; i++)
            {
                long r = lb * m + i;
                float* src = x + lb * lhsMat + i * lI;
                if (lK != 1)
                {
                    for (int kk = 0; kk < k; kk++) row[kk] = src[kk * lK];
                    src = row;
                }
                HybridUtil.QuantizeRow(src, k, q + r * k, k, p.AsymmetricQuantizeInputs, out sf[r], out offs[r]);
                if (!p.AsymmetricQuantizeInputs) offs[r] = 0;
            }
        var a = rhs.Quantization.Affine!;
        bool perChannel = a.Scale.Length > 1;
        if (!perChannel)
            for (long r = 0; r < lhsBatches * m; r++) sf[r] *= rhs.Params.Scale;
        // ReductionSumVector over the (transposed) filter rows.
        sbyte* w = (sbyte*)rhs.Data;
        for (long rb = 0; rb < rhsBatches; rb++)
            for (int j = 0; j < nn; j++)
            {
                sbyte* wr = w + rb * rhsMat + j * rJ;
                int sum = 0;
                for (int kk = 0; kk < k; kk++) sum += wr[kk * rK];
                rowSums[rb * nn + j] = sum;
            }
        int nb = outRank - 2;
        Span<long> ls = stackalloc long[Math.Max(nb, 1)];
        Span<long> rs = stackalloc long[Math.Max(nb, 1)];
        var outBatch = output.Dims.AsSpan(0, nb);
        Elementwise.BroadcastStrides(lhs.Dims.AsSpan(0, lhs.Dims.Length - 2), outBatch, ls[..nb]);
        Elementwise.BroadcastStrides(rhs.Dims.AsSpan(0, rhs.Dims.Length - 2), outBatch, rs[..nb]);
        Span<int> idx = stackalloc int[Math.Max(nb, 1)];
        idx.Clear();
        long batches = output.NumElements / Math.Max(1L, (long)m * nn);
        float* o = (float*)output.Data;
        long lbi = 0, rbi = 0;
        for (long b = 0; b < batches; b++)
        {
            for (int i = 0; i < m; i++)
            {
                long r = lbi * m + i;
                byte* qr = q + r * k;
                float scaleM = sf[r];
                float offset = offs[r];
                for (int j = 0; j < nn; j++)
                {
                    sbyte* wr = w + rbi * rhsMat + j * rJ;
                    int total = 0;
                    for (int kk = 0; kk < k; kk++) total += wr[kk * rK] * (qr[kk] - 128);
                    total = (int)(total - rowSums[rbi * nn + j] * offset);
                    float scale = scaleM;
                    if (perChannel) scale *= a.Scale[j];
                    o[b * m * nn + (long)i * nn + j] = 0f + scale * total;
                }
            }
            for (int dd = nb - 1; dd >= 0; dd--)
            {
                lbi += ls[dd]; rbi += rs[dd];
                if (++idx[dd] < outBatch[dd]) break;
                lbi -= ls[dd] * idx[dd]; rbi -= rs[dd] * idx[dd];
                idx[dd] = 0;
            }
        }
    }
}

public static unsafe partial class ResizeKernel
{
    private static TfLiteStatus ResizeOutput(TfLiteContext c, TfLiteTensor input, TfLiteTensor size, TfLiteTensor output)
    {
        var s = size.AsReadOnlySpan<int>();
        // ResizeTensorLike: no allocation in the steady state of a dynamic (runtime) size.
        Span<int> dims = stackalloc int[4];
        dims[0] = input.Dims[0];
        dims[1] = s[0];
        dims[2] = s[1];
        dims[3] = input.Dims[3];
        return c.ResizeTensorLike(output, dims);
    }

    public static TfLiteRegistration Register(bool bilinear) => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var size = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            EnsureEq(NumDimensions(input), 4);
            EnsureEq(NumDimensions(size), 1);
            EnsureTypesEq(size.Type, TfLiteType.Int32);
            EnsureEq(size.Dims[0], 2);
            output.Type = input.Type;
            if (bilinear)
            {
                var p = (TfLiteResizeBilinearParams)n.BuiltinData!;
                EnsureMsg(!(p.HalfPixelCenters && p.AlignCorners), "If half_pixel_centers is True, align_corners must be False.");
            }
            if (!IsConstantOrPersistentTensor(size))
            {
                SetTensorToDynamic(output);
                return TfLiteStatus.Ok;
            }
            return ResizeOutput(c, input, size, output);
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var size = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            if (IsDynamicTensor(output))
            {
                var s = ResizeOutput(c, input, size, output);
                if (s != TfLiteStatus.Ok) return s;
            }
            if (bilinear)
            {
                var p = (TfLiteResizeBilinearParams)n.BuiltinData!;
                if (input.Type != TfLiteType.Float32) return BilinearQuantized(c, input, size, output, p);
                // Port note: upstream's default CPU path delegates a float RESIZE_BILINEAR with a constant size to
                // XNNPACK (VisitResizeBilinearNode); outside exact mode the port runs XNNPACK's resize.
                if (!c.CpuBackendContext.ExactRequantization && IsConstantTensor(size))
                    XnnResizeBilinear.Run((float*)input.Data, (float*)output.Data, input.Dims[0], input.Dims[1], input.Dims[2],
                        input.Dims[3], output.Dims[1], output.Dims[2], p.AlignCorners, p.HalfPixelCenters, c.CpuBackendContext);
                else Bilinear(input, output, p.AlignCorners, p.HalfPixelCenters);
            }
            else
            {
                var p = (TfLiteResizeNearestNeighborParams)n.BuiltinData!;
                // resize_nearest_neighbor.cc: 8-bit types run optimized_ops::ResizeNearestNeighbor, whose 16.16
                // fixed-point source indices can differ from the reference's float ones (no flags only).
                if (ShapeHelpers.ElementSize(input) == 1 && !p.AlignCorners && !p.HalfPixelCenters) NearestFixedPoint8(input, output);
                else Nearest(input, output, p.AlignCorners, p.HalfPixelCenters);
            }
            return TfLiteStatus.Ok;
        },
    };

    private static void ComputeInterpolationValues(float value, float scale, bool halfPixel, int inputSize,
        out float scaled, out int lower, out int upper)
    {
        scaled = halfPixel ? (value + 0.5f) * scale - 0.5f : value * scale;
        float fl = MathF.Floor(scaled);
        lower = Math.Max((int)fl, 0);
        upper = Math.Min((int)MathF.Ceiling(scaled), inputSize - 1);
    }

    /// <summary>Port of reference_ops::ResizeBilinear (float).</summary>
    private static void Bilinear(TfLiteTensor input, TfLiteTensor output, bool alignCorners, bool halfPixel)
    {
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], depth = input.Dims[3];
        int outH = output.Dims[1], outW = output.Dims[2];
        float hs = (float)inH / outH, ws = (float)inW / outW;
        if (alignCorners && outH > 1) hs = (float)(inH - 1) / (outH - 1);
        if (alignCorners && outW > 1) ws = (float)(inW - 1) / (outW - 1);
        float* inp = (float*)input.Data;
        float* outp = (float*)output.Data;
        for (int b = 0; b < batches; b++)
            for (int y = 0; y < outH; y++)
            {
                ComputeInterpolationValues(y, hs, halfPixel, inH, out float iy, out int y0, out int y1);
                for (int x = 0; x < outW; x++)
                {
                    ComputeInterpolationValues(x, ws, halfPixel, inW, out float ix, out int x0, out int x1);
                    float* o = outp + (((long)b * outH + y) * outW + x) * depth;
                    float* p00 = inp + (((long)b * inH + y0) * inW + x0) * depth;
                    float* p10 = inp + (((long)b * inH + y1) * inW + x0) * depth;
                    float* p01 = inp + (((long)b * inH + y0) * inW + x1) * depth;
                    float* p11 = inp + (((long)b * inH + y1) * inW + x1) * depth;
                    float dy = iy - y0, dx = ix - x0;
                    for (int ch = 0; ch < depth; ch++)
                        o[ch] = p00[ch] * (1 - dy) * (1 - dx) + p10[ch] * dy * (1 - dx) + p01[ch] * (1 - dy) * dx + p11[ch] * dy * dx;
                }
            }
    }

    private static int GetNearestNeighbor(int inputValue, int inputSize, int outputSize, bool alignCorners, bool halfPixel)
    {
        float scale = (alignCorners && outputSize > 1) ? (inputSize - 1) / (float)(outputSize - 1) : inputSize / (float)outputSize;
        float offset = halfPixel ? 0.5f : 0.0f;
        int v = Math.Min(alignCorners ? (int)MathF.Round((inputValue + offset) * scale, MidpointRounding.AwayFromZero)
                                      : (int)MathF.Floor((inputValue + offset) * scale), inputSize - 1);
        if (halfPixel) v = Math.Max(0, v);
        return v;
    }

    private static void Nearest(TfLiteTensor input, TfLiteTensor output, bool alignCorners, bool halfPixel)
    {
        int es = ShapeHelpers.ElementSize(input);
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], depth = input.Dims[3];
        int outH = output.Dims[1], outW = output.Dims[2];
        long chunk = (long)depth * es;
        byte* outp = output.Data;
        for (int b = 0; b < batches; b++)
            for (int y = 0; y < outH; y++)
            {
                int iy = GetNearestNeighbor(y, inH, outH, alignCorners, halfPixel);
                for (int x = 0; x < outW; x++)
                {
                    int ix = GetNearestNeighbor(x, inW, outW, alignCorners, halfPixel);
                    Buffer.MemoryCopy(input.Data + (((long)b * inH + iy) * inW + ix) * chunk, outp, chunk, chunk);
                    outp += chunk;
                }
            }
    }
}

public static unsafe class L2NormKernel
{
    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 1);
            var p = (TfLiteL2NormParams)n.BuiltinData!;
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            Ensure(NumDimensions(input) <= 4);
            EnsureTypesEq(input.Type, output.Type);
            EnsureEq((int)p.Activation, (int)TfLiteFusedActivation.None);
            return c.ResizeTensor(output, CopyDims(input));
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            if (input.Type != TfLiteType.Float32) return UnsupportedType(input.Type, "L2_NORMALIZATION");
            const float epsilon = 1e-6f;
            int depth = input.Dims[^1];
            long outer = depth == 0 ? 0 : input.NumElements / depth;
            float* inp = (float*)input.Data;
            float* outp = (float*)output.Data;
            for (long i = 0; i < outer; i++)
            {
                float sq = 0f;
                for (int ch = 0; ch < depth; ch++) { float v = inp[i * depth + ch]; sq += v * v; }
                float l2 = MathF.Max(MathF.Sqrt(sq), epsilon);
                for (int ch = 0; ch < depth; ch++) outp[i * depth + ch] = inp[i * depth + ch] / l2;
            }
            return TfLiteStatus.Ok;
        },
    };
}
