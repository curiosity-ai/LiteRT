// Port of tflite/kernels/batch_matmul.cc EvalHybrid with reference_ops::BatchMatMul's hybrid overload
// (tflite/kernels/internal/reference/batch_matmul.h) on the int8 GEMM: the builtin kernel's exact-mode arithmetic,
// vectorized and threaded.
// Port note: upstream runs the reference loop (total = Σ_k w·q in int32, then total -= row_sum · offset in float and
// back to int32, out += scale · total). The port computes Σ_k w·(q + 128) on GemmInt8 (exact integer dot products, so
// the same int32 modulo 2^32 in any order) and subtracts 128 · Σ_k w; the epilogue then performs the reference's float
// steps per element in the same order, so the outputs are bit-exact with EvalHybrid (kept as the reference).
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe partial class BatchMatMulKernel
{
    /// <summary>Hybrid GEMM state: one packed rhs per rhs batch (packed once when the rhs is constant).</summary>
    private static void PrepareHybridGemm(OpData od, TfLiteTensor rhs, int k, int nn)
    {
        int rhsBatches = (int)(rhs.NumElements / Math.Max(1L, (long)k * nn));
        if (od.RhsPacks.Length != rhsBatches)
        {
            foreach (var pk in od.RhsPacks) pk.Dispose();
            od.RhsPacks = new PackedInt8Matrix[rhsBatches];
            for (int i = 0; i < rhsBatches; i++) od.RhsPacks[i] = new PackedInt8Matrix();
        }
        od.RhsPacked = false;
    }

    /// <summary>
    /// EvalHybrid on <see cref="GemmInt8"/>: lhs rows quantized like <see cref="EvalHybrid"/>, then per output batch one
    /// GEMM of the lhs batch's quantized rows against the packed rhs batch with <see cref="HybridBmmEpilogue"/>.
    /// </summary>
    private static void EvalHybridGemm(TfLiteContext c, TfLiteBatchMatMulParams p, OpData d, TfLiteTensor lhs, TfLiteTensor rhs,
        TfLiteTensor output)
    {
        int outRank = output.Dims.Length;
        int m = output.Dims[^2], nn = output.Dims[^1];
        int k = p.AdjX ? lhs.Dims[^2] : lhs.Dims[^1];
        long batches = output.NumElements / Math.Max(1L, (long)m * nn);
        if (batches == 0) return;
        long lhsMat = (long)lhs.Dims[^1] * lhs.Dims[^2];
        long rhsMat = (long)rhs.Dims[^1] * rhs.Dims[^2];
        long lI = p.AdjX ? 1 : k, lK = p.AdjX ? m : 1;
        long rK = p.AdjY ? 1 : nn, rJ = p.AdjY ? k : 1;
        long lhsBatches = lhs.NumElements / Math.Max(1L, lhsMat);
        byte* q = d.HybridQuant.As<byte>();
        float* row = d.HybridRow.As<float>();
        float* sf = d.HybridScales.As<float>();
        int* offs = d.HybridOffsets.As<int>();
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
        if (!d.RhsPacked)
        {
            for (int rbi = 0; rbi < d.RhsPacks.Length; rbi++)
                d.RhsPacks[rbi].Pack((sbyte*)rhs.Data + rbi * rhsMat, nn, k, rJ, rK);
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
        float* o = (float*)output.Data;
        fixed (float* pcs = a.Scale)
        {
            long lbi = 0, rbi = 0;
            for (long b = 0; b < batches; b++)
            {
                var pk = d.RhsPacks[rbi];
                fixed (int* rowSums = pk.RowSums)
                {
                    var src = new FlipA { Src = (sbyte*)(q + lbi * m * k), LdSrc = k, K = k, Kp = pk.Kp, Xor = 0 };
                    var epi = new HybridBmmEpilogue
                    {
                        Out = o + b * m * nn, Ldc = nn, Scales = sf + lbi * m, Offsets = offs + lbi * m, RowSums = rowSums,
                        PerChannelScale = perChannel ? pcs : null,
                    };
                    GemmInt8.Run(m, nn, in src, pk, in epi, c.CpuBackendContext);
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

    /// <summary>
    /// The reference hybrid BATCH_MATMUL's per-element float steps on GEMM accumulators acc = Σ_k w·(q + 128):
    /// total = acc − 128·Σw; total = (int)((float)total − (float)Σw · (float)offset[m]);
    /// out = 0 + (scale[m] (· per_channel[n])) · (float)total (separate multiplies and adds).
    /// </summary>
    private struct HybridBmmEpilogue : IInt8Epilogue
    {
        public float* Out;
        public int Ldc;
        public float* Scales;
        public int* Offsets;
        public int* RowSums;
        public float* PerChannelScale;

        public readonly bool NeedsRowSums => false;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public readonly void Apply(int rows, int cols, int* acc, int m0, int n0, int* rowSums)
        {
            int j0 = 0;
            if (Vector256.IsHardwareAccelerated)
                for (; j0 + 8 <= cols; j0 += 8)
                {
                    var rs = Vector256.Load(RowSums + n0 + j0);
                    var rsf = Vector256.ConvertToSingle(rs);
                    var corr = rs * 128;
                    var pcs = PerChannelScale != null ? Vector256.Load(PerChannelScale + n0 + j0) : Vector256<float>.One;
                    for (int r = 0; r < rows; r++)
                    {
                        int mm = m0 + r;
                        var total = Vector256.Load(acc + r * 16 + j0) - corr;
                        var t = Vector256.ConvertToInt32(Vector256.ConvertToSingle(total) - rsf * Vector256.Create((float)Offsets[mm]));
                        var scale = PerChannelScale != null ? Vector256.Create(Scales[mm]) * pcs : Vector256.Create(Scales[mm]);
                        (Vector256<float>.Zero + scale * Vector256.ConvertToSingle(t)).Store(Out + (long)mm * Ldc + n0 + j0);
                    }
                }
            for (int r = 0; r < rows; r++)
            {
                int mm = m0 + r;
                float off = Offsets[mm];
                float* o = Out + (long)mm * Ldc + n0;
                for (int j = j0; j < cols; j++)
                {
                    int n = n0 + j;
                    int total = unchecked(acc[r * 16 + j] - 128 * RowSums[n]);
                    total = (int)(total - RowSums[n] * off);
                    float scale = Scales[mm];
                    if (PerChannelScale != null) scale *= PerChannelScale[n];
                    o[j] = 0f + scale * total;
                }
            }
        }
    }
}
