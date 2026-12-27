// The dynamically quantized BATCH_MATMUL of LiteRT's default CPU path (the XNNPACK delegate) for a float32 lhs and a
// constant int8 rhs:
//   tflite/delegates/xnnpack/xnnpack_delegate.cc VisitBatchMatMulNode (dynamically_quantized: a static transpose of
//   the lhs for adj_x, xnn_unary_convert to qdint8 with num_nonbatch_dims = 1, the rhs as a static qcint8 tensor whose
//   per-tensor scale is expanded to every output channel and rhs batch, XNN_FLAG_TRANSPOSE_B for adj_y), and from
//   XNNPACK: src/subgraph/batch-matrix-multiply.c (xnn_create_batch_matrix_multiply_nc_qd8_f32_qc8w_const_weights /
//   _qp8_), src/operators/batch-matrix-multiply-nc.c (qx8_f32_qc8w_variant: the qd8-f32-qc8w GEMM config of fully
//   connected layers, no bias, a clamp to ±infinity; mr = 1 when a batch has one row), src/subgraph.c
//   xnn_subgraph_optimize_packed_lhs (on AArch64 the node gets a qpint8 input: KleidiAI's qp8_f32_qc8w kernels) and
//   convert_gemm_to_qduint8 (qdu8 where that config is better, the same integer sums).
// Per output element this is the arithmetic of FullyConnectedQd8 without a bias: exact int32 sums of the per-row
// quantized lhs and the int8 rhs, then fma(float(acc) · inv_scale, scale[n], 0) (unfused on x86 without AVX2 and in
// KleidiAI's kernels), so the same GEMM and epilogue run here, one packed rhs per rhs batch.
// Port note: the builtin hybrid kernel (EvalHybrid) is kept for InterpreterOptions.ExactRequantization = true.
using System.Runtime.InteropServices;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe partial class BatchMatMulKernel
{
    /// <summary>State of the dynamically quantized path (<see cref="XnnTakesHybrid"/>).</summary>
    private sealed class Qd8State : IDisposable
    {
        public PackedInt8Matrix[] Packs = [];
        public nint PackedSource;
        public int K, N;
        public bool AdjY;
        /// <summary>The rhs scale of every output channel (a per-tensor scale repeated).</summary>
        public float[] Scales = [];
        public ScratchBuffer Quant, InvScales, ZeroPoints, Lhs;
        /// <summary>Per output batch: its (broadcast) lhs batch and rhs batch.</summary>
        public int[] LhsBatch = [], RhsBatch = [];
        public bool KeepNaN, Kai;

        public void Dispose()
        {
            foreach (var pk in Packs) pk.Dispose();
            Packs = [];
            PackedSource = 0;
            Quant.Free();
            InvScales.Free();
            ZeroPoints.Free();
            Lhs.Free();
        }
    }

    /// <summary>
    /// Whether the XNNPACK delegate runs this float32 x int8 BATCH_MATMUL dynamically quantized (VisitBatchMatMulNode,
    /// CheckTensorFloat32OrQCInt8Type): an affine-quantized int8 rhs with zero zero points, per-tensor (a finite,
    /// normal, positive scale: xnn_validate_quantized_tensor) or per-channel on the N axis (rank − 1, or rank − 2 with
    /// adj_y), and a float32 output. Port note: the delegate defines the rhs as a static XNNPACK value from its data at
    /// delegation time, which only means something for a constant tensor; a runtime int8 rhs keeps the builtin kernel.
    /// </summary>
    private static bool XnnTakesHybrid(TfLiteContext c, TfLiteBatchMatMulParams p, TfLiteTensor lhs, TfLiteTensor rhs, TfLiteTensor output)
    {
        if (c.CpuBackendContext.ExactRequantization) return false;
        if (lhs.Type != TfLiteType.Float32 || rhs.Type != TfLiteType.Int8 || output.Type != TfLiteType.Float32) return false;
        if (!IsConstantTensor(rhs) || rhs.Data == null) return false;
        if (rhs.Quantization.Type != TfLiteQuantizationType.AffineQuantization || rhs.Quantization.Affine is not { } a
            || a.Scale.Length == 0) return false;
        int rr = rhs.Dims.Length;
        if (a.Scale.Length > 1 && a.QuantizedDimension != (p.AdjY ? rr - 2 : rr - 1)) return false;
        if (a.Scale.Length == 1 && !(a.Scale[0] > 0 && float.IsNormal(a.Scale[0]))) return false;
        if (HasNonZeroZeroPoint(rhs)) return false;
        int k = p.AdjY ? rhs.Dims[^1] : rhs.Dims[^2];
        int n = p.AdjY ? rhs.Dims[^2] : rhs.Dims[^1];
        if (k == 0 || n == 0 || rhs.NumElements == 0) return false;
        return a.Scale.Length == 1 || a.Scale.Length == n;
    }

    /// <summary>Packs every rhs batch as [N, K] (once per constant rhs) and sizes the per-row scratch.</summary>
    private static void PrepareQd8(TfLiteBatchMatMulParams p, OpData od, TfLiteTensor lhs, TfLiteTensor rhs)
    {
        var s = od.Qd8 ??= new Qd8State();
        int k = p.AdjY ? rhs.Dims[^1] : rhs.Dims[^2];
        int n = p.AdjY ? rhs.Dims[^2] : rhs.Dims[^1];
        long mat = (long)k * n;
        int rhsBatches = (int)(rhs.NumElements / mat);
        if (s.PackedSource != (nint)rhs.Data || s.Packs.Length != rhsBatches || s.K != k || s.N != n || s.AdjY != p.AdjY)
        {
            foreach (var pk in s.Packs) pk.Dispose();
            s.Packs = new PackedInt8Matrix[rhsBatches];
            sbyte* w = (sbyte*)rhs.Data;
            for (int b = 0; b < rhsBatches; b++)
            {
                s.Packs[b] = new PackedInt8Matrix();
                // adj_y: the rhs batch is [N, K]; otherwise [K, N], packed as its transpose.
                if (p.AdjY) s.Packs[b].Pack(w + b * mat, n, k, k, 1);
                else s.Packs[b].Pack(w + b * mat, n, k, 1, n);
            }
            var a = rhs.Quantization.Affine!;
            s.Scales = new float[n];
            if (a.Scale.Length == n && n > 1) a.Scale.AsSpan().CopyTo(s.Scales);
            else Array.Fill(s.Scales, rhs.Params.Scale);
            (s.PackedSource, s.K, s.N, s.AdjY) = ((nint)rhs.Data, k, n, p.AdjY);
        }
        long rows = lhs.NumElements / k;
        s.Quant.Get<byte>(rows * s.Packs[0].Kp);
        s.InvScales.Get<float>(rows);
        s.ZeroPoints.Get<int>(rows);
        if (p.AdjX) s.Lhs.Get<float>(lhs.NumElements);
        // Output batch -> (lhs batch, rhs batch), with the batch dimensions broadcast.
        var outShape = OutputShape(lhs, rhs, p.AdjX, p.AdjY);
        int nb = outShape.Length - 2;
        long batches = 1;
        for (int i = 0; i < nb; i++) batches *= outShape[i];
        if (s.LhsBatch.Length != batches) (s.LhsBatch, s.RhsBatch) = (new int[batches], new int[batches]);
        Span<long> ls = stackalloc long[Math.Max(nb, 1)];
        Span<long> rs = stackalloc long[Math.Max(nb, 1)];
        Span<int> idx = stackalloc int[Math.Max(nb, 1)];
        idx.Clear();
        var outBatch = outShape.AsSpan(0, nb);
        Elementwise.BroadcastStrides(lhs.Dims.AsSpan(0, lhs.Dims.Length - 2), outBatch, ls[..nb]);
        Elementwise.BroadcastStrides(rhs.Dims.AsSpan(0, rhs.Dims.Length - 2), outBatch, rs[..nb]);
        long lbi = 0, rbi = 0;
        for (long b = 0; b < batches; b++)
        {
            (s.LhsBatch[b], s.RhsBatch[b]) = ((int)lbi, (int)rbi);
            for (int dd = nb - 1; dd >= 0; dd--)
            {
                lbi += ls[dd]; rbi += rs[dd];
                if (++idx[dd] < outBatch[dd]) break;
                lbi -= ls[dd] * idx[dd]; rbi -= rs[dd] * idx[dd];
                idx[dd] = 0;
            }
        }
        s.KeepNaN = FullyConnectedQd8.KeepsNaN(TfLiteType.Int8);
        s.Kai = FullyConnectedQd8.UsesKai(TfLiteType.Int8);
    }

    /// <summary>
    /// batch_matrix_multiply_nc_qd8_f32_qc8w (qp8 on AArch64 with dot products): the lhs rows quantized like
    /// FullyConnectedQd8 (after the delegate's transpose for adj_x), then per output batch the qd8 GEMM of its lhs
    /// batch and rhs batch (broadcast), with the rhs scales and no bias. A single rhs batch with an unbroadcast lhs is
    /// one GEMM over all rows (the same per-element arithmetic).
    /// </summary>
    private static void EvalQd8(TfLiteContext c, TfLiteBatchMatMulParams p, OpData d, TfLiteTensor lhs, TfLiteTensor rhs, TfLiteTensor output)
    {
        using var ftz = XnnFpu.Enter(); // XNNPACK's operators run with FTZ + DAZ
        var s = d.Qd8!;
        int k = s.K, nn = s.N;
        int m = output.Dims[^2];
        int kp = s.Packs[0].Kp;
        long lhsMat = (long)m * k;
        long lhsBatches = lhs.NumElements / Math.Max(1L, lhsMat);
        long rows = lhsBatches * m;
        float* x = (float*)lhs.Data;
        if (p.AdjX)
        {
            // The delegate's static transpose of the last two lhs dimensions ([K, M] -> [M, K] per batch).
            float* t = s.Lhs.As<float>();
            for (long b = 0; b < lhsBatches; b++)
            {
                float* src = x + b * lhsMat, dst = t + b * lhsMat;
                for (int i = 0; i < m; i++)
                    for (int kk = 0; kk < k; kk++) dst[(long)i * k + kk] = src[(long)kk * m + i];
            }
            x = t;
        }
        byte* q = s.Quant.As<byte>();
        float* inv = s.InvScales.As<float>();
        int* zp = s.ZeroPoints.As<int>();
        var cpu = c.CpuBackendContext;
        var qt = new FullyConnectedQd8.QuantizeRowsTask { X = x, K = k, Kp = kp, Dst = q, Zp = zp, Inv = inv, Kai = s.Kai };
        int threads = cpu.EffectiveNumThreads;
        if (threads > 1 && rows >= 2 && rows * k >= 1 << 15) cpu.ExecuteRanges((int)Math.Min(threads, rows), rows, ref qt);
        else qt.Run(0, rows);

        float* o = (float*)output.Data;
        // XNNPACK picks mr = 1 for batches of one row (the fused NEON 1x16c4 epilogue on AArch64 without KleidiAI).
        bool armMr4 = s.Kai || Qd8.ArmMr4(m);
        int batches = s.LhsBatch.Length;
        fixed (float* fs = s.Scales)
        {
            if (s.Packs.Length == 1 && lhsBatches == batches)
            {
                RunQd8Gemm((int)rows, nn, q, kp, s.Packs[0], o, inv, zp, fs, s.KeepNaN, armMr4, cpu);
                return;
            }
            var bt = new Qd8BatchesTask
            {
                S = s, Q = q, Kp = kp, O = o, Inv = inv, Zp = zp, Scales = fs, M = m, N = nn, ArmMr4 = armMr4,
            };
            // Whole batches per task when there are enough of them, or when GemmInt8 would keep each one on one thread.
            if (threads > 1 && batches >= 2 && (batches >= threads || (long)m * nn * kp < 1 << 20))
                cpu.ExecuteRanges(Math.Min(threads, batches), batches, ref bt);
            else
            {
                bt.Cpu = cpu;
                bt.Run(0, batches);
            }
        }
    }

    private struct Qd8BatchesTask : IRangeTask
    {
        public Qd8State S;
        public byte* Q;
        public float* O, Inv, Scales;
        public int* Zp;
        public int Kp, M, N;
        public bool ArmMr4;
        /// <summary>Null inside a parallel task (each batch on its own thread).</summary>
        public CpuBackendContext? Cpu;

        public readonly void Run(long start, long end)
        {
            for (long b = start; b < end; b++)
            {
                long lb = S.LhsBatch[b];
                RunQd8Gemm(M, N, Q + lb * M * Kp, Kp, S.Packs[S.RhsBatch[b]], O + b * M * N, Inv + lb * M, Zp + lb * M, Scales,
                    S.KeepNaN, ArmMr4, Cpu);
            }
        }
    }

    private static void RunQd8Gemm(int rows, int n, byte* q, int kp, PackedInt8Matrix w, float* result, float* inv, int* zp,
        float* scales, bool keepNaN, bool armMr4, CpuBackendContext? cpu)
    {
        fixed (int* rowSums = w.RowSums)
        {
            var epi = new Qd8Epilogue
            {
                Result = result, Ldc = n, InvScales = inv, ZeroPoints = zp, RowSums = rowSums, FilterScales = scales,
                Bias = null, ActMin = float.NegativeInfinity, ActMax = float.PositiveInfinity, KeepNaN = keepNaN, ArmMr4 = armMr4,
            };
            GemmInt8.Run(rows, n, q, kp, w, in epi, cpu);
        }
    }
}
