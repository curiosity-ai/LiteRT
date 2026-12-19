// Ports of tflite/kernels/{batch_matmul,resize_bilinear,resize_nearest_neighbor,l2norm}.cc
// (float paths).
using System.Runtime.InteropServices;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using LiteRT.Runtime.Kernels.Internal;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe partial class BatchMatMulKernel
{
    private sealed class OpData : IDisposable
    {
        public readonly PackedMatrix Packed = new();
        public int OutputMultiplier, OutputShift, ActMin, ActMax;
        public float* LhsScratch;
        public long LhsScratchSize;
        public bool BlockwiseRhs;
        public ScratchBuffer RhsUnpacked, XRow, BlockSums;
        public float[] Scales = [], ZeroPoints = [0f];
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
            if (LhsScratch != null) NativeMemory.AlignedFree(LhsScratch);
            LhsScratch = null;
            RhsUnpacked.Free();
            XRow.Free();
            BlockSums.Free();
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
        bool quant = (lhs.Type == TfLiteType.Int8 && rhs.Type == TfLiteType.Int8 && output.Type == TfLiteType.Int8) ||
                     (lhs.Type == TfLiteType.Int16 && rhs.Type == TfLiteType.Int16 && output.Type == TfLiteType.Int16);
        if (!quant && (lhs.Type != TfLiteType.Float32 || rhs.Type != TfLiteType.Float32))
            Fail($"BATCH_MATMUL: types {lhs.Type.GetName()}x{rhs.Type.GetName()} -> {output.Type.GetName()} are not supported yet by the C# port.");
        if (quant)
        {
            if (lhs.Type == TfLiteType.Int16)
            {
                EnsureEq(lhs.Params.ZeroPoint, 0);
                EnsureEq(rhs.Params.ZeroPoint, 0);
                EnsureEq(output.Params.ZeroPoint, 0);
            }
            var d = (OpData)n.UserData!;
            double real = GetQuantizedConvolutionMultiplier(lhs, rhs, null, output);
            Internal.QuantizationUtil.QuantizeMultiplier(real, out d.OutputMultiplier, out d.OutputShift);
            (d.ActMin, d.ActMax) = output.Type == TfLiteType.Int8 ? (sbyte.MinValue, sbyte.MaxValue) : (short.MinValue, short.MaxValue);
        }
        else output.Type = TfLiteType.Float32;
        Ensure(lhs.Dims.Length >= 2 && lhs.Dims.Length <= 5);
        Ensure(rhs.Dims.Length >= 2 && rhs.Dims.Length <= 5);
        int accumLhs = p.AdjX ? lhs.Dims[^2] : lhs.Dims[^1];
        int accumRhs = p.AdjY ? rhs.Dims[^1] : rhs.Dims[^2];
        EnsureEq(accumLhs, accumRhs);
        return c.ResizeTensor(output, OutputShape(lhs, rhs, p.AdjX, p.AdjY));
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
        if (p.AdjX) data.EnsureLhs((long)m * k);
        for (long b = 0; b < batches; b++)
        {
            float* l = (float*)lhs.Data + lb * lhsMat;
            float* r = (float*)rhs.Data + rb * rhsMat;
            if (rb != prevRb)
            {
                if (p.AdjY) data.Packed.PackRowMajorNK(r, nn, k, k);   // rhs is [N, K]
                else data.Packed.PackRowMajorKN(r, nn, k, nn);        // rhs is [K, N]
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
                float.MinValue, float.MaxValue, c.CpuBackendContext);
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
    /// <summary>
    /// reference_ops::BatchMatMul&lt;int8_t, int32_t&gt; / &lt;int16_t, int64_t&gt; (EvalInt8Int8 / EvalInt16):
    /// out = clamp(MBQM(Σ_k (L[i,k] − zp_l)(R[k,j] − zp_r)) + zp_out). Adjoint flags handled by indexing.
    /// </summary>
    private static void EvalQuantized(TfLiteBatchMatMulParams p, OpData d, TfLiteTensor lhs, TfLiteTensor rhs, TfLiteTensor output)
    {
        bool i16 = lhs.Type == TfLiteType.Int16;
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
        Span<int> idx = stackalloc int[Math.Max(nb, 1)];
        long lb = 0, rb = 0;
        for (long b = 0; b < batches; b++)
        {
            for (int i = 0; i < m; i++)
                for (int j = 0; j < nn; j++)
                {
                    int v;
                    if (i16)
                    {
                        short* l = (short*)lhs.Data + lb * lhsMat + i * lI;
                        short* r = (short*)rhs.Data + rb * rhsMat + j * rJ;
                        long acc = 0;
                        for (int kk = 0; kk < k; kk++) acc += (long)(l[kk * lK] + lOff) * (r[kk * rK] + rOff);
                        v = Internal.QuantizationUtil.MultiplyByQuantizedMultiplier(acc, d.OutputMultiplier, d.OutputShift);
                    }
                    else
                    {
                        sbyte* l = (sbyte*)lhs.Data + lb * lhsMat + i * lI;
                        sbyte* r = (sbyte*)rhs.Data + rb * rhsMat + j * rJ;
                        int acc = 0;
                        for (int kk = 0; kk < k; kk++) acc += (l[kk * lK] + lOff) * (r[kk * rK] + rOff);
                        v = Internal.QuantizationUtil.MultiplyByQuantizedMultiplier(acc, d.OutputMultiplier, d.OutputShift);
                    }
                    v += oOff;
                    v = Math.Max(v, d.ActMin);
                    v = Math.Min(v, d.ActMax);
                    long oi = b * m * nn + (long)i * nn + j;
                    if (i16) ((short*)output.Data)[oi] = (short)v; else ((sbyte*)output.Data)[oi] = (sbyte)v;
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
}

public static unsafe class ResizeKernel
{
    private static TfLiteStatus ResizeOutput(TfLiteContext c, TfLiteTensor input, TfLiteTensor size, TfLiteTensor output)
    {
        var s = size.AsReadOnlySpan<int>();
        return c.ResizeTensor(output, [input.Dims[0], s[0], s[1], input.Dims[3]]);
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
                if (input.Type != TfLiteType.Float32) return UnsupportedType(input.Type, "RESIZE_BILINEAR");
                Bilinear(input, output, p.AlignCorners, p.HalfPixelCenters);
            }
            else
            {
                var p = (TfLiteResizeNearestNeighborParams)n.BuiltinData!;
                Nearest(input, output, p.AlignCorners, p.HalfPixelCenters);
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
