// Ports of the sub-byte and blockwise FULLY_CONNECTED paths of tflite/kernels/fully_connected.cc:
//   EvalHybridDense4Bit  (optimized_4bit: constant int4 filter, float input, per-tensor / per-channel scale)
//   EvalBlockwise4Bit    (constant int4 filter with BlockwiseQuantization, fp16 block scales)
//   EvalBlockwiseFilter  (N-D BlockwiseQuantizationV2 filter: int2/int4/uint4/int8/uint8/int16 weights,
//                         static-range int8 input or dynamic-range float32/float16 input)
// and the 4-bit helpers of tflite/kernels/internal/optimized/4bit/fully_connected_reference.cc
// (ReferenceBatchQuantizeFloats4Bit, ReferenceAssignBiasAndComputeOffsets, ReferenceUnpack).
//
// Port note: the 4-bit kernels of upstream pack the weights into a tiled layout and accumulate in int32;
// integer accumulation is exact, so the port computes the same int32 sums directly on unpacked int8 rows
// and applies the float epilogue in upstream's order. All three paths are therefore bit-exact.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using LiteRT.Runtime.Kernels.Internal;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal static unsafe class SubByteDot
{
    /// <summary>Σ a[i]·b[i] for int8 rows (exact in int32 for |a|,|b| ≤ 128 and n &lt; 2^17).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static int DotI8(sbyte* a, sbyte* b, int n)
    {
        int i = 0;
        int sum = 0;
        if (Avx2.IsSupported && n >= 16)
        {
            var acc = Vector256<int>.Zero;
            for (; i + 16 <= n; i += 16)
            {
                var va = Avx2.ConvertToVector256Int16(Vector128.Load(a + i));
                var vb = Avx2.ConvertToVector256Int16(Vector128.Load(b + i));
                acc = Avx2.Add(acc, Avx2.MultiplyAddAdjacent(va, vb));
            }
            sum = Vector256.Sum(acc);
        }
        for (; i < n; i++) sum += a[i] * b[i];
        return sum;
    }

    /// <summary>
    /// Σ w[i]·(v[i] − 128) for int8 weights and (x + 128)-offset uint8 activations (the hybrid kernels' quantized
    /// rows): exact in int32 for n &lt; 2^16.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static int DotI8Biased(sbyte* w, byte* v, int n)
    {
        int i = 0;
        int sum = 0;
        if (AvxVnni.V512.IsSupported && n >= 64)
        {
            // Σ w·v − 128·Σ w, both by u8 x s8 dot products.
            var acc = Vector512<int>.Zero;
            var ws = Vector512<int>.Zero;
            var ones = Vector512.Create((byte)1);
            for (; i + 64 <= n; i += 64)
            {
                var vw = Vector512.Load(w + i);
                acc = AvxVnni.V512.MultiplyWideningAndAdd(acc, Vector512.Load(v + i), vw);
                ws = AvxVnni.V512.MultiplyWideningAndAdd(ws, ones, vw);
            }
            sum = Vector512.Sum(acc) - 128 * Vector512.Sum(ws);
        }
        if (Avx2.IsSupported && n - i >= 16)
        {
            var acc = Vector256<int>.Zero;
            var bias = Vector128.Create((byte)0x80);
            for (; i + 16 <= n; i += 16)
            {
                var vw = Avx2.ConvertToVector256Int16(Vector128.Load(w + i));
                var vv = Avx2.ConvertToVector256Int16((Vector128.Load(v + i) ^ bias).AsSByte());
                acc = Avx2.Add(acc, Avx2.MultiplyAddAdjacent(vw, vv));
            }
            sum += Vector256.Sum(acc);
        }
        else if (Vector128.IsHardwareAccelerated && n - i >= 16)
        {
            var acc = Vector128<int>.Zero;
            var bias = Vector128.Create((byte)0x80);
            for (; i + 16 <= n; i += 16)
            {
                var (w0, w1) = Vector128.Widen(Vector128.Load(w + i));
                var (v0, v1) = Vector128.Widen((Vector128.Load(v + i) ^ bias).AsSByte());
                var (a0, a1) = Vector128.Widen(w0 * v0);
                var (b0, b1) = Vector128.Widen(w1 * v1);
                acc += a0 + a1 + b0 + b1;
            }
            sum += Vector128.Sum(acc);
        }
        for (; i < n; i++) sum += w[i] * (v[i] - 128);
        return sum;
    }

    /// <summary><see cref="DotI8Biased"/> of four consecutive weight rows (stride <paramref name="ld"/>) with one vector.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void DotI8Biased4(sbyte* w, long ld, byte* v, int n, int* sums)
    {
        int i = 0;
        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        if (Avx2.IsSupported && n >= 16)
        {
            var a0 = Vector256<int>.Zero; var a1 = a0; var a2 = a0; var a3 = a0;
            var bias = Vector128.Create((byte)0x80);
            sbyte* w1 = w + ld, w2 = w1 + ld, w3 = w2 + ld;
            for (; i + 16 <= n; i += 16)
            {
                var vv = Avx2.ConvertToVector256Int16((Vector128.Load(v + i) ^ bias).AsSByte());
                a0 = Avx2.Add(a0, Avx2.MultiplyAddAdjacent(Avx2.ConvertToVector256Int16(Vector128.Load(w + i)), vv));
                a1 = Avx2.Add(a1, Avx2.MultiplyAddAdjacent(Avx2.ConvertToVector256Int16(Vector128.Load(w1 + i)), vv));
                a2 = Avx2.Add(a2, Avx2.MultiplyAddAdjacent(Avx2.ConvertToVector256Int16(Vector128.Load(w2 + i)), vv));
                a3 = Avx2.Add(a3, Avx2.MultiplyAddAdjacent(Avx2.ConvertToVector256Int16(Vector128.Load(w3 + i)), vv));
            }
            var h = Avx2.HorizontalAdd(Avx2.HorizontalAdd(a0, a1), Avx2.HorizontalAdd(a2, a3));
            var r = h.GetLower() + h.GetUpper();
            s0 = r.GetElement(0); s1 = r.GetElement(1); s2 = r.GetElement(2); s3 = r.GetElement(3);
        }
        for (; i < n; i++)
        {
            int x = v[i] - 128;
            s0 += w[i] * x; s1 += w[ld + i] * x; s2 += w[2 * ld + i] * x; s3 += w[3 * ld + i] * x;
        }
        sums[0] = s0; sums[1] = s1; sums[2] = s2; sums[3] = s3;
    }

    /// <summary>
    /// Exact Σ x[i]·f[i] for int16 activations and int8 weights. Each product is below 2^22 in magnitude, so
    /// vpmaddwd pair sums are accumulated in int32 lanes for at most 256 elements per lane block before widening.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long DotI16I8(short* x, sbyte* f, int n)
    {
        int i = 0;
        long sum = 0;
        if (Avx2.IsSupported)
        {
            while (n - i >= 16)
            {
                int end = Math.Min(n, i + 16 * 256) & ~15;
                if (end - i < 16) break;
                var acc = Vector256<int>.Zero;
                for (; i + 16 <= end; i += 16)
                    acc = Avx2.Add(acc, Avx2.MultiplyAddAdjacent(Vector256.Load(x + i), Avx2.ConvertToVector256Int16(Vector128.Load(f + i))));
                var (lo, hi) = Vector256.Widen(acc);
                sum += Vector256.Sum(lo + hi);
            }
        }
        for (; i < n; i++) sum += x[i] * f[i];
        return sum;
    }

    /// <summary>Σ a[i]·b[i] for int16 rows, accumulated in int32 (caller guarantees no overflow).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static int DotI16(short* a, short* b, int n)
    {
        int i = 0;
        int sum = 0;
        if (Avx2.IsSupported && n >= 16)
        {
            var acc = Vector256<int>.Zero;
            for (; i + 16 <= n; i += 16)
                acc = Avx2.Add(acc, Avx2.MultiplyAddAdjacent(Vector256.Load(a + i), Vector256.Load(b + i)));
            sum = Vector256.Sum(acc);
        }
        for (; i < n; i++) sum += a[i] * b[i];
        return sum;
    }

    public static long DotI16Wide(short* a, short* b, int n)
    {
        long sum = 0;
        for (int i = 0; i < n; i++) sum += (long)a[i] * b[i];
        return sum;
    }
}

/// <summary>Unmanaged scratch owned by a kernel's OpData (grown in Prepare, reused by every Eval).</summary>
internal unsafe struct ScratchBuffer
{
    public void* Ptr;
    public long Capacity;

    public T* Get<T>(long count) where T : unmanaged
    {
        long need = Math.Max(count, 1) * sizeof(T);
        if (need > Capacity)
        {
            Free();
            Ptr = NativeMemory.AlignedAlloc((nuint)need, 64);
            Capacity = need;
        }
        return (T*)Ptr;
    }

    public readonly T* As<T>() where T : unmanaged => (T*)Ptr;

    public void Free()
    {
        if (Ptr != null) NativeMemory.AlignedFree(Ptr);
        Ptr = null;
        Capacity = 0;
    }
}

/// <summary>
/// Port of EvalHybridDense4Bit / EvalBlockwise4Bit: constant int4 filters with float input, selected by
/// upstream's <c>use_optimized_4bit</c> condition.
/// </summary>
internal static unsafe class FullyConnected4Bit
{
    public const int FilterWidth = 4, FilterDepth = 32, ZeroPoint4Bit = -8;

    public sealed class Data : IDisposable
    {
        public bool Blockwise;
        public ScratchBuffer Weights;   // unpacked int8 filter [units, cols]
        public nint WeightsSource;
        public ScratchBuffer Quant;     // quantized input [batches, cols]
        public ScratchBuffer Scales;    // per-batch scaling factors
        public ScratchBuffer Offsets;   // per-batch offsets
        public float[] FilterScales = [];
        public float[] BlockScales = [];
        public int BlockSize;
        public void Dispose()
        {
            Weights.Free();
            Quant.Free();
            Scales.Free();
            Offsets.Free();
        }
    }

    /// <summary>upstream <c>use_optimized_4bit</c>.</summary>
    public static bool Applies(TfLiteTensor input, TfLiteTensor filter, int batchSize, int numUnits)
    {
        int cols = filter.Dims[1];
        return input.Type == TfLiteType.Float32 && filter.Type == TfLiteType.Int4 && IsConstantTensor(filter) &&
               batchSize > 0 && cols % 2 == 0 && numUnits >= FilterWidth && cols >= FilterDepth;
    }

    public static void Prepare(TfLiteContext c, TfLiteTensor filter, int batches, Data d)
    {
        int units = filter.Dims[0], cols = filter.Dims[1];
        d.Blockwise = filter.Quantization.Type == TfLiteQuantizationType.BlockwiseQuantization;
        d.Weights.Get<sbyte>((long)units * cols);
        d.WeightsSource = 0;
        d.Quant.Get<sbyte>((long)batches * cols);
        d.Scales.Get<float>(batches);
        d.Offsets.Get<int>(batches);
        if (d.Blockwise)
        {
            var bq = filter.Quantization.Blockwise!;
            d.BlockSize = bq.BlockSize;
            var scale = c.GetTensor(bq.Scale);
            d.BlockScales = new float[scale.NumElements];
            for (int i = 0; i < d.BlockScales.Length; i++) d.BlockScales[i] = (float)((Half*)scale.Data)[i];
        }
        else
        {
            // filter_scales: legacy scale, or the affine scale(s).
            var fs = new float[units];
            Array.Fill(fs, filter.Params.Scale);
            var a = filter.Quantization.Affine;
            if (a != null && a.Scale.Length > 0)
            {
                if (a.Scale.Length == 1) Array.Fill(fs, a.Scale[0]);
                else
                {
                    EnsureEq(a.QuantizedDimension, 0);
                    EnsureEq(a.Scale.Length, units);
                    a.Scale.CopyTo(fs, 0);
                }
            }
            d.FilterScales = fs;
        }
    }

    public static void Eval(TfLiteContext c, TfLiteFullyConnectedParams p, TfLiteTensor input, TfLiteTensor filter,
        TfLiteTensor? bias, TfLiteTensor output, Data d)
    {
        int units = filter.Dims[0], cols = filter.Dims[1];
        int batches = (int)(input.NumElements / cols);
        sbyte* w = d.Weights.As<sbyte>();
        if (d.WeightsSource != (nint)filter.Data)
        {
            PackedInt.Unpack((sbyte*)filter.Data, (long)units * cols, 4, w);
            d.WeightsSource = (nint)filter.Data;
        }
        var task = new Task
        {
            W = w, Q = d.Quant.As<sbyte>(), Sf = d.Scales.As<float>(), Off = d.Offsets.As<int>(),
            Bias = bias != null ? (float*)bias.Data : null, Out = (float*)output.Data,
            Units = units, Cols = cols, Batches = batches,
        };
        if (d.Blockwise)
        {
            QuantizeAsymmetric((float*)input.Data, batches, cols, task.Q, task.Sf, task.Off);
            fixed (float* bs = d.BlockScales)
            {
                task.BlockScales = bs;
                task.BlockSize = d.BlockSize;
                task.Blockwise = true;
                Run(c, ref task);
            }
        }
        else
        {
            BatchQuantizeFloats4Bit((float*)input.Data, batches, cols, task.Q, task.Sf, task.Off);
            fixed (float* fs = d.FilterScales)
            {
                task.FilterScales = fs;
                Run(c, ref task);
            }
        }
        LstmEvalFloat.ApplyActivationToVector(task.Out, batches * units, p.Activation, task.Out);
    }

    private static void Run(TfLiteContext c, ref Task task)
    {
        var ctx = c.CpuBackendContext;
        int threads = ctx.EffectiveNumThreads;
        long work = (long)task.Units * task.Cols * task.Batches;
        int tasks = work < 1 << 16 ? 1 : Math.Min(threads, Math.Max(1, task.Units / 8));
        ctx.ExecuteRanges(tasks, task.Units, ref task);
    }

    /// <summary>ReferenceBatchQuantizeFloats4Bit (row-major instead of tiled; the values are identical).</summary>
    private static void BatchQuantizeFloats4Bit(float* x, int batches, int cols, sbyte* q, float* sf, int* offsets)
    {
        for (int b = 0; b < batches; b++)
        {
            float* row = x + (long)b * cols;
            float denom = 0;
            for (int k = 0; k < cols; k++) denom = MathF.Max(denom, MathF.Abs(row[k]));
            if (denom == 0) denom = 127.0f;
            // float scale = 127.0 / denom and scaling_factor = denom / 127.0 are evaluated in double.
            float scale = (float)(127.0 / denom);
            sf[b] = (float)(denom / 127.0);
            sbyte* qr = q + (long)b * cols;
            int sum = 0;
            for (int k = 0; k < cols; k++)
            {
                sbyte v = (sbyte)(int)MathF.Round(row[k] * scale, MidpointRounding.AwayFromZero);
                qr[k] = v;
                sum += v;
            }
            offsets[b] = sum * ZeroPoint4Bit;
        }
    }

    /// <summary>tensor_utils::BatchQuantizeFloats(..., do_asymmetric = true).</summary>
    private static void QuantizeAsymmetric(float* x, int batches, int cols, sbyte* q, float* sf, int* zp)
    {
        for (int b = 0; b < batches; b++)
        {
            byte* dst = (byte*)(q + (long)b * cols);
            HybridUtil.QuantizeRow(x + (long)b * cols, cols, dst, cols, asymmetric: true, out sf[b], out zp[b]);
            for (int k = 0; k < cols; k++) dst[k] = (byte)(dst[k] - 128); // q + 128 -> q
        }
    }

    private struct Task : IRangeTask
    {
        public sbyte* W, Q;
        public float* Sf, Bias, Out, FilterScales, BlockScales;
        public int* Off;
        public int Units, Cols, Batches, BlockSize;
        public bool Blockwise;

        public void Run(long start, long end)
        {
            if (Blockwise) RunBlockwise(this, (int)start, (int)end);
            else RunDense(this, (int)start, (int)end);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunDense(in Task t, int n0, int n1)
    {
        int cols = t.Cols, units = t.Units;
        for (int b = 0; b < t.Batches; b++)
        {
            sbyte* q = t.Q + (long)b * cols;
            float s = t.Sf[b];
            // AssignBiasAndComputeOffsets: val = offset * batch_scale; out = val * fs (+ bias).
            float val = t.Off[b] * s;
            int qsum = t.Off[b] / ZeroPoint4Bit;
            float* o = t.Out + (long)b * units;
            for (int n = n0; n < n1; n++)
            {
                float fs = t.FilterScales[n];
                float v = val * fs;
                if (t.Bias != null) v += t.Bias[n];
                // Unpack: out += dst * scale * filter_scale, dst = Σ (w - zero_point_4bit) · q.
                int acc = SubByteDot.DotI8(t.W + (long)n * cols, q, cols) - ZeroPoint4Bit * qsum;
                o[n] = v + acc * s * fs;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunBlockwise(in Task t, int n0, int n1)
    {
        int cols = t.Cols, units = t.Units, bsz = t.BlockSize;
        int blocks = cols / bsz;
        for (int b = 0; b < t.Batches; b++)
        {
            sbyte* q = t.Q + (long)b * cols;
            float* o = t.Out + (long)b * units;
            for (int n = n0; n < n1; n++)
            {
                sbyte* wr = t.W + (long)n * cols;
                float outv = 0f, kfsum = 0f;
                for (int bi = 0; bi < blocks; bi++)
                {
                    sbyte* wb = wr + bi * bsz;
                    int ksum = 0;
                    for (int k = 0; k < bsz; k++) ksum += wb[k];
                    int cacc = SubByteDot.DotI8(q + bi * bsz, wb, bsz);
                    float scale = t.BlockScales[(long)n * blocks + bi];
                    outv += cacc * scale;
                    kfsum += scale * ksum;
                }
                outv -= t.Off[b] * kfsum;
                outv *= t.Sf[b];
                if (t.Bias != null) outv += t.Bias[n];
                o[n] = outv;
            }
        }
    }

    // ------------------------------------------------------------------ checks (fully_connected.cc)

    public static void CheckBlockwiseZeroPointsAreZero(TfLiteContext c, TfLiteTensor filter)
    {
        var p = filter.Quantization.Blockwise;
        Ensure(p != null);
        if (p!.ZeroPoint == TfLiteConstants.OptionalTensor) return;
        Ensure(p.ZeroPoint >= 0 && p.ZeroPoint < c.TensorsSize);
        var zp = c.GetTensor(p.ZeroPoint);
        bool ok = IsConstantTensor(zp) && zp.Data != null;
        if (ok)
            for (long i = 0; i < zp.Bytes; i++)
                if (zp.Data[i] != 0) { ok = false; break; }
        EnsureMsg(ok, "FullyConnected does not support non-zero zero points for blockwise quantized filters.");
    }

    public static void CheckBlockwiseBlocks(TfLiteContext c, TfLiteTensor filter)
    {
        var p = filter.Quantization.Blockwise!;
        long outCh = filter.Dims[0], inCh = filter.Dims[1];
        EnsureMsg(p.BlockSize > 0 && inCh % p.BlockSize == 0,
            "FullyConnected requires the block size of blockwise quantized filters to divide their input size.");
        Ensure(p.Scale >= 0 && p.Scale < c.TensorsSize);
        var scales = c.GetTensor(p.Scale);
        EnsureTypesEq(scales.Type, TfLiteType.Float16);
        EnsureEq(scales.NumElements, outCh * (inCh / p.BlockSize));
    }
}

/// <summary>Port of PrepareBlockwiseFilter / EvalBlockwiseFilter (N-D blockwise quantized filters).</summary>
internal static unsafe class BlockwiseFullyConnected
{
    public sealed class Data : IDisposable
    {
        public ScratchBuffer Weights;      // filter values widened to int16 [units, depth]
        public nint WeightsSource;
        public bool WideAccumulate;        // int16 weights: accumulate in int64
        public ScratchBuffer Centered;     // int16 centered input row [depth]
        public ScratchBuffer BlockSums;    // int64 [depth blocks]
        public ScratchBuffer QuantInput;   // int8 [batches, depth] (dynamic range)
        public ScratchBuffer RowScales;    // float [batches]
        public ScratchBuffer RowZeroPoints;// int [batches]
        public ScratchBuffer Widened;      // float [batches, depth] (float16 input)
        public ScratchBuffer BiasValues;   // float or double [units]
        public float[] Scales = [], ZeroPoints = [0f];
        public long[] ScaleStrides = new long[2], ZeroPointStrides = new long[2];
        public bool ParamsRead;
        public int ActMin, ActMax;

        public void Dispose()
        {
            Weights.Free();
            Centered.Free();
            BlockSums.Free();
            QuantInput.Free();
            RowScales.Free();
            RowZeroPoints.Free();
            Widened.Free();
            BiasValues.Free();
        }
    }

    private static bool IsDynamicRangeType(TfLiteType t) => t is TfLiteType.Float32 or TfLiteType.Float16;

    private static bool HasPerTensorInt8Affine(TfLiteTensor t) =>
        t.Quantization.Affine is { Scale.Length: 1 } && t.Params.Scale > 0 && float.IsFinite(t.Params.Scale) &&
        t.Params.ZeroPoint >= sbyte.MinValue && t.Params.ZeroPoint <= sbyte.MaxValue;

    private static void ValidateBias(TfLiteTensor bias, int units)
    {
        EnsureTypesEq(bias.Type, TfLiteType.Int32);
        EnsureEq(bias.NumElements, (long)units);
        EnsureEq((int)bias.Quantization.Type, (int)TfLiteQuantizationType.AffineQuantization);
        var a = bias.Quantization.Affine;
        Ensure(a != null);
        int ns = a!.Scale.Length;
        Ensure(ns == 1 || ns == units);
        if (ns > 1) EnsureEq(a.QuantizedDimension, 0);
        foreach (float s in a.Scale) Ensure(s > 0 && float.IsFinite(s));
        bool zp0 = true;
        foreach (int z in a.ZeroPoint) if (z != 0) zp0 = false;
        EnsureMsg(zp0, "FullyConnected with a blockwise filter requires a bias zero point of 0.");
    }

    private static void ValidateFloatBias(TfLiteTensor bias, TfLiteType outputType, int units)
    {
        EnsureMsg(bias.Type == outputType || bias.Type == TfLiteType.Float32,
            "FullyConnected with a blockwise filter and float output requires a bias of the output type or FLOAT32.");
        EnsureEq(bias.NumElements, (long)units);
    }

    private static float ReadFloatOrHalf(TfLiteTensor t, long i) =>
        t.Type == TfLiteType.Float16 ? (float)((Half*)t.Data)[i] : ((float*)t.Data)[i];

    /// <summary>PrepareBlockwiseFilter; returns the batch size (rows of the input).</summary>
    public static int Prepare(TfLiteContext c, TfLiteNode n, TfLiteFullyConnectedParams p, TfLiteTensor input,
        TfLiteTensor filter, TfLiteTensor? bias, TfLiteTensor output, Data d)
    {
        Ensure(n.Inputs.Length == 2 || n.Inputs.Length == 3);
        EnsureEq(n.Outputs.Length, 1);
        EnsureEq((int)p.WeightsFormat, (int)TfLiteFullyConnectedWeightsFormat.Default);
        EnsureMsg(p.Activation is TfLiteFusedActivation.None or TfLiteFusedActivation.Relu or TfLiteFusedActivation.ReluN1To1
                or TfLiteFusedActivation.Relu6,
            "FullyConnected with a blockwise filter only supports NONE, RELU, RELU_N1_TO_1 and RELU6 activations.");
        bool dynamicRange = IsDynamicRangeType(input.Type);
        EnsureMsg(dynamicRange || input.Type == TfLiteType.Int8,
            "FullyConnected with a blockwise filter requires an INT8 (static range) or FLOAT32 / FLOAT16 (dynamic range) input.");
        // Port note: upstream leaves the output type to the model; it is checked against the input here.
        bool floatOutput = IsDynamicRangeType(output.Type);
        if (dynamicRange) EnsureTypesEq(output.Type, input.Type);
        else EnsureMsg(output.Type == TfLiteType.Int8 || floatOutput,
            "FullyConnected with a blockwise filter and INT8 input requires an INT8, FLOAT32 or FLOAT16 output.");
        EnsureMsg(filter.Type is TfLiteType.Int2 or TfLiteType.Int4 or TfLiteType.UInt4 or TfLiteType.Int8 or TfLiteType.UInt8
                or TfLiteType.Int16,
            "FullyConnected with a blockwise filter requires an INT2, INT4, UINT4, INT8, UINT8 or INT16 filter.");
        if (!dynamicRange)
        {
            EnsureMsg(HasPerTensorInt8Affine(input),
                "FullyConnected with a blockwise filter requires a per-tensor quantized input with a finite, positive scale and an int8 zero point.");
            if (!floatOutput)
                EnsureMsg(HasPerTensorInt8Affine(output),
                    "FullyConnected with a blockwise filter requires a per-tensor quantized output with a finite, positive scale and an int8 zero point.");
        }
        EnsureMsg(filter.Sparsity == null, "FullyConnected with a blockwise filter does not support sparsity.");
        EnsureEq(NumDimensions(filter), 2);
        var bq = filter.Quantization.BlockwiseV2!;
        PackedInt.ValidateBlockwiseV2(c, filter, bq);
        void CheckParams(int index)
        {
            var t = c.GetTensor(index);
            EnsureMsg(IsConstantOrPersistentTensor(t), "FullyConnected blockwise filter scales and zero points must be constant.");
            Ensure(t.Bytes >= Subgraph.BytesRequired(t.Type, t.Dims));
        }
        CheckParams(bq.Scale);
        if (bq.ZeroPoint != TfLiteConstants.OptionalTensor) CheckParams(bq.ZeroPoint);
        int units = filter.Dims[0], depth = filter.Dims[1];
        if (bias != null)
        {
            if (floatOutput) ValidateFloatBias(bias, output.Type, units);
            else ValidateBias(bias, units);
        }
        if (!floatOutput)
        {
            CalculateActivationRangeQuantized(p.Activation, output, out d.ActMin, out d.ActMax);
            Ensure(d.ActMin <= d.ActMax);
        }
        Ensure(NumDimensions(input) >= 1);
        int batches;
        if (depth == 0)
        {
            long rows = 1;
            for (int i = 0; i < NumDimensions(input) - 1; i++)
            {
                rows *= input.Dims[i];
                Ensure(rows <= int.MaxValue);
            }
            batches = (int)rows;
        }
        else
        {
            long size = input.NumElements;
            EnsureMsg(size % depth == 0, "FullyConnected input size is not a multiple of the filter's input size.");
            Ensure(size / depth <= int.MaxValue);
            batches = (int)(size / depth);
        }
        // Scratch (port note: upstream allocates these vectors on every invocation).
        int blockK = bq.BlockShape[1];
        int depthBlocks = depth == 0 ? 0 : 1 + (depth - 1) / blockK;
        d.Weights.Get<short>((long)units * depth);
        d.WeightsSource = 0;
        d.ParamsRead = false;
        d.WideAccumulate = filter.Type == TfLiteType.Int16 || (long)blockK * 255 * 255 >= int.MaxValue;
        d.Centered.Get<short>(depth);
        d.BlockSums.Get<long>(depthBlocks);
        d.QuantInput.Get<sbyte>((long)batches * depth);
        d.RowScales.Get<float>(batches);
        d.RowZeroPoints.Get<int>(batches);
        if (input.Type == TfLiteType.Float16) d.Widened.Get<float>((long)batches * depth);
        d.BiasValues.Get<double>(units);
        return batches;
    }

    private static void PrepareFilter(TfLiteContext c, TfLiteTensor filter, Data d)
    {
        int units = filter.Dims[0], depth = filter.Dims[1];
        long count = (long)units * depth;
        short* w = d.Weights.As<short>();
        if (d.WeightsSource != (nint)filter.Data || !IsConstantTensor(filter))
        {
            switch (filter.Type)
            {
                case TfLiteType.UInt8:
                    for (long i = 0; i < count; i++) w[i] = ((byte*)filter.Data)[i];
                    break;
                case TfLiteType.Int16:
                    new ReadOnlySpan<short>(filter.Data, (int)count).CopyTo(new Span<short>(w, (int)count));
                    break;
                case TfLiteType.Int8:
                    for (long i = 0; i < count; i++) w[i] = ((sbyte*)filter.Data)[i];
                    break;
                default:
                {
                    // Sub-byte values: unpack into the upper half of the buffer, then widen in place.
                    sbyte* tmp = (sbyte*)(w + count) - count;
                    PackedInt.Unpack(filter, tmp);
                    for (long i = 0; i < count; i++) w[i] = tmp[i];
                    break;
                }
            }
            d.WeightsSource = (nint)filter.Data;
        }
        if (!d.ParamsRead)
        {
            var bq = filter.Quantization.BlockwiseV2!;
            var st = c.GetTensor(bq.Scale);
            var zt = bq.ZeroPoint != TfLiteConstants.OptionalTensor ? c.GetTensor(bq.ZeroPoint) : null;
            d.Scales = PackedInt.ReadParamsAsFloat(st);
            d.ZeroPoints = zt != null ? PackedInt.ReadParamsAsFloat(zt) : [0f];
            d.ScaleStrides = PackedInt.ParamsStrides(st, 2);
            d.ZeroPointStrides = PackedInt.ParamsStrides(zt, 2);
            d.ParamsRead = true;
        }
    }

    private enum Store { DynamicRange, FloatOutput, Int8Output }

    public static void Eval(TfLiteContext c, TfLiteFullyConnectedParams p, TfLiteTensor input, TfLiteTensor filter,
        TfLiteTensor? bias, TfLiteTensor output, Data d)
    {
        var bq = filter.Quantization.BlockwiseV2!;
        PackedInt.ValidateBlockwiseV2(c, filter, bq);
        PackedInt.ValidateBlockwiseV2Buffers(c, filter, bq);
        int units = filter.Dims[0], depth = filter.Dims[1];
        Ensure(units > 0);
        long outSize = output.NumElements;
        EnsureEq(outSize % units, 0L);
        int batches = (int)(outSize / units);
        Ensure(input.NumElements == (long)batches * depth);
        if (outSize == 0) return;
        Ensure(output.Data != null);
        if (depth > 0) Ensure(input.Data != null);
        PrepareFilter(c, filter, d);
        bool dynamicRange = IsDynamicRangeType(input.Type);
        bool floatOutput = IsDynamicRangeType(output.Type);
        var k = new Kernel
        {
            W = d.Weights.As<short>(), Centered = d.Centered.As<short>(), BlockSums = d.BlockSums.As<long>(),
            Batches = batches, Units = units, Depth = depth, UnitBlock = bq.BlockShape[0], DepthBlock = bq.BlockShape[1],
            Wide = d.WideAccumulate, Bias = d.BiasValues.As<double>(), HasBias = bias != null,
            HalfOutput = output.Type == TfLiteType.Float16, Out = output.Data,
        };
        fixed (float* scales = d.Scales, zps = d.ZeroPoints)
        fixed (long* ss = d.ScaleStrides, zs = d.ZeroPointStrides)
        {
            k.Scales = scales;
            k.ZeroPoints = zps;
            k.ScaleStrides = ss;
            k.ZeroPointStrides = zs;
            if (dynamicRange || floatOutput)
            {
                if (bias != null)
                {
                    Ensure(bias.Data != null);
                    for (int i = 0; i < units; i++) k.Bias[i] = ReadFloatOrHalf(bias, i);
                }
                CalculateActivationRange(p.Activation, out k.ActMinF, out k.ActMaxF);
            }
            if (dynamicRange)
            {
                long inSize = (long)batches * depth;
                float* x;
                if (input.Type == TfLiteType.Float16)
                {
                    x = d.Widened.As<float>();
                    for (long i = 0; i < inSize; i++) x[i] = (float)((Half*)input.Data)[i];
                }
                else x = (float*)input.Data;
                sbyte* q = d.QuantInput.As<sbyte>();
                float* rs = d.RowScales.As<float>();
                int* rz = d.RowZeroPoints.As<int>();
                for (int b = 0; b < batches; b++)
                {
                    if (depth == 0)
                    {
                        rs[b] = 1f;
                        rz[b] = 0;
                        continue;
                    }
                    // QuantizeRowsSymmetric / PortableAsymmetricQuantizeFloats (port note: NaN inputs, which
                    // upstream maps to 0 in the symmetric path, are not special-cased).
                    byte* dst = (byte*)(q + (long)b * depth);
                    HybridUtil.QuantizeRowPortable(x + (long)b * depth, depth, dst, depth, p.AsymmetricQuantizeInputs, out rs[b], out rz[b]);
                    for (int i = 0; i < depth; i++) dst[i] = (byte)(dst[i] - 128);
                }
                k.Input = q;
                k.RowZeroPoints = p.AsymmetricQuantizeInputs ? rz : null;
                k.RowScales = rs;
                k.Mode = Store.DynamicRange;
            }
            else if (floatOutput)
            {
                k.Input = (sbyte*)input.Data;
                k.InputZeroPoint = input.Params.ZeroPoint;
                k.InputScale = input.Params.Scale;
                k.Mode = Store.FloatOutput;
            }
            else
            {
                double outScale = output.Params.Scale;
                if (bias != null)
                {
                    var ba = bias.Quantization.Affine!;
                    int* bd = (int*)bias.Data;
                    Ensure(bd != null);
                    for (int i = 0; i < units; i++)
                        k.Bias[i] = bd[i] * (double)ba.Scale[ba.Scale.Length == 1 ? 0 : i] / outScale;
                }
                k.Input = (sbyte*)input.Data;
                k.InputZeroPoint = input.Params.ZeroPoint;
                k.InputToOutput = input.Params.Scale / outScale;
                k.OutputZeroPoint = output.Params.ZeroPoint;
                k.ActMin = d.ActMin;
                k.ActMax = d.ActMax;
                k.Mode = Store.Int8Output;
            }
            Accumulate(ref k);
        }
    }

    private struct Kernel
    {
        public short* W, Centered;
        public long* BlockSums;
        public sbyte* Input;
        public int InputZeroPoint;
        public int* RowZeroPoints;
        public float* RowScales;
        public int Batches, Units, Depth, UnitBlock, DepthBlock;
        public bool Wide, HasBias, HalfOutput;
        public float* Scales, ZeroPoints;
        public long* ScaleStrides, ZeroPointStrides;
        public double* Bias;
        public Store Mode;
        public float ActMinF, ActMaxF;
        public double InputScale, InputToOutput;
        public int OutputZeroPoint, ActMin, ActMax;
        public byte* Out;
    }

    /// <summary>AccumulateBlockwiseFilter with the three store callbacks of EvalBlockwiseFilter.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Accumulate(ref Kernel k)
    {
        int depth = k.Depth, bk = k.DepthBlock;
        int nkb = depth == 0 ? 0 : 1 + (depth - 1) / bk;
        short* centered = k.Centered;
        for (int b = 0; b < k.Batches; b++)
        {
            sbyte* row = k.Input + (long)b * depth;
            int rzp = k.RowZeroPoints != null ? k.RowZeroPoints[b] : k.InputZeroPoint;
            for (int kb = 0; kb < nkb; kb++)
            {
                int ks = kb * bk, ke = ks + Math.Min(bk, depth - ks);
                long sum = 0;
                for (int i = ks; i < ke; i++)
                {
                    int v = row[i] - rzp;
                    centered[i] = (short)v;
                    sum += v;
                }
                k.BlockSums[kb] = sum;
            }
            for (int n = 0; n < k.Units; n++)
            {
                short* wr = k.W + (long)n * depth;
                int ub = n / k.UnitBlock;
                long sBase = ub * k.ScaleStrides[0], zBase = ub * k.ZeroPointStrides[0];
                double acc = 0.0;
                for (int kb = 0; kb < nkb; kb++)
                {
                    int ks = kb * bk, len = Math.Min(bk, depth - ks);
                    long dot = k.Wide ? SubByteDot.DotI16Wide(centered + ks, wr + ks, len)
                                      : SubByteDot.DotI16(centered + ks, wr + ks, len);
                    double scale = k.Scales[sBase + kb * k.ScaleStrides[1]];
                    double zp = k.ZeroPoints[zBase + kb * k.ZeroPointStrides[1]];
                    acc += scale * ((double)dot - zp * (double)k.BlockSums[kb]);
                }
                long index = (long)b * k.Units + n;
                switch (k.Mode)
                {
                    case Store.DynamicRange:
                    case Store.FloatOutput:
                    {
                        double value = acc * (k.Mode == Store.DynamicRange ? (double)k.RowScales[b] : k.InputScale);
                        if (k.HasBias) value += k.Bias[n];
                        float r = Math.Min(Math.Max((float)value, k.ActMinF), k.ActMaxF);
                        if (k.HalfOutput) ((Half*)k.Out)[index] = (Half)r;
                        else ((float*)k.Out)[index] = r;
                        break;
                    }
                    default:
                    {
                        double real = acc * k.InputToOutput;
                        if (k.HasBias) real += k.Bias[n];
                        double rounded = Math.Round(real, MidpointRounding.AwayFromZero) + k.OutputZeroPoint;
                        ((sbyte*)k.Out)[index] = double.IsNaN(rounded) ? (sbyte)0 : (sbyte)(int)Math.Clamp(rounded, k.ActMin, k.ActMax);
                        break;
                    }
                }
            }
        }
    }
}
