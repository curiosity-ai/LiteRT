// XNNPACK's dynamically quantized FULLY_CONNECTED, which LiteRT's CPU path (the XNNPACK delegate, used by default)
// runs for float32 inputs with int8 / int4 / int2 per-channel (or per-tensor) weights:
//   tflite/delegates/xnnpack/xnnpack_delegate.cc VisitFullyConnectedNode (convert to qdint8, then fully connected
//   with qcint8 / qcint4 / qcint2 weights), and from XNNPACK (the commit LiteRT-LM pins, 3d9b1d60):
//   src/xnnpack/quantization.h xnn_qd8_asymmetric_quantization_params / xnn_f32_qd8_asymmetric_quantization_params,
//   src/operator-run.c xnn_compute_f32_qx8_convert, src/f32-qs8-vcvt/scalar-lrintf.c.in (per-row quantization), and
//   the qd8-f32-qc{8,4}w GEMM epilogue of the x86 / ARM SIMD kernels (e.g. gen/*-avx512amx.c, *-avx512vnni.c):
//   out = fma(float(acc) * input_inv_scale, filter_scale[n], bias[n]), clamped to the activation range.
// Port note: the builtin hybrid kernels (HybridOps.cs, FullyConnected4Bit) quantize activations differently; they are
// kept for InterpreterOptions.ExactRequantization = true, like the int8 requantization default.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.InteropServices;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

/// <summary>Per-row qd8 activation quantization parameters (xnn_qd8_quantization_params).</summary>
internal static unsafe class Qd8
{
    /// <summary>
    /// Port of <c>xnn_f32_qd8_asymmetric_quantization_params</c>: the scale that maps [min(0, min), max(0, max)]
    /// onto [-128, 127], the nudged zero point, and the inverse scale the GEMM epilogue uses.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void QuantizationParams(float min, float max, out float scale, out int zeroPoint, out float invScale)
    {
        const float qmin = sbyte.MinValue, qmax = sbyte.MaxValue;
        float rmin = MathF.Min(0.0f, min);
        float rmax = MathF.Max(0.0f, max);
        scale = rmin == rmax ? 1.0f : (qmax - qmin) / (rmax - rmin);
        float descaledMin = rmin * scale;
        float descaledMax = rmax * scale;
        float zeroPointFromMinError = qmin + descaledMin;
        float zeroPointFromMaxError = qmax + descaledMax;
        float zp = zeroPointFromMinError + zeroPointFromMaxError > 0 ? qmin - descaledMin : qmax - descaledMax;
        zp = MathF.Max(zp, qmin);
        zp = MathF.Min(zp, qmax);
        zeroPoint = (sbyte)(int)MathF.Round(zp, MidpointRounding.ToEven); // (int8_t) lrintf(zero_point)
        invScale = 1.0f / scale;
    }

    /// <summary>
    /// Port of <c>xnn_compute_f32_qx8_convert</c> for one row: min / max (rminmax), the parameters, and
    /// <c>q = lrintf(clamp(x * scale, -128 - zp, 127 - zp)) + zp</c>, written as q + 128 (unsigned) and zero-padded
    /// to <paramref name="kp"/> for the u8 x s8 GEMM.
    /// </summary>
    public static void QuantizeRow(float* x, int n, byte* dst, int kp, out int zeroPoint, out float invScale)
    {
        float mn = float.PositiveInfinity, mx = float.NegativeInfinity;
        var span = new ReadOnlySpan<float>(x, n);
        if (n > 0)
        {
            mn = System.Numerics.Tensors.TensorPrimitives.Min(span);
            mx = System.Numerics.Tensors.TensorPrimitives.Max(span);
        }
        QuantizationParams(mn, mx, out float scale, out zeroPoint, out invScale);
        float lo = -128 - zeroPoint, hi = 127 - zeroPoint;
        int i = 0;
        if (Vector256.IsHardwareAccelerated && n >= 32)
        {
            var vs = Vector256.Create(scale);
            var vlo = Vector256.Create(lo);
            var vhi = Vector256.Create(hi);
            var vz = Vector256.Create(zeroPoint + 128);
            for (; i + 32 <= n; i += 32)
            {
                // q + 128 is in [0, 255], so the truncating narrowings are exact.
                var w0 = Vector256.Narrow(Q(x + i, vs, vlo, vhi, vz), Q(x + i + 8, vs, vlo, vhi, vz));
                var w1 = Vector256.Narrow(Q(x + i + 16, vs, vlo, vhi, vz), Q(x + i + 24, vs, vlo, vhi, vz));
                Vector256.Narrow(w0.AsUInt16(), w1.AsUInt16()).Store(dst + i);
            }
        }
        for (; i < n; i++)
        {
            float v = MathF.Min(MathF.Max(x[i] * scale, lo), hi);
            dst[i] = (byte)((int)MathF.Round(v, MidpointRounding.ToEven) + zeroPoint + 128);
        }
        for (; i < kp; i++) dst[i] = 0;
    }

    /// <summary><c>lrintf(clamp(x * scale, lo, hi)) + zp + 128</c> for 8 floats (round half to even, like lrintf).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Q(float* x, Vector256<float> vs, Vector256<float> vlo, Vector256<float> vhi, Vector256<int> vz) =>
        Vector256.ConvertToInt32(Vector256.Round(Vector256.Min(Vector256.Max(Vector256.Load(x) * vs, vlo), vhi))) + vz;
}

/// <summary>
/// qd8-f32-qcNw output stage: <c>dot = Σ (q + 128)·w − (128 + zp)·Σ w = Σ (q − zp)·w</c>, then
/// <c>out = clamp(fma(float(dot) * inv_scale, filter_scale[n], bias[n]))</c>.
/// </summary>
internal unsafe struct Qd8Epilogue : IInt8Epilogue
{
    public float* Result;
    public int Ldc;
    public float* InvScales;
    public int* ZeroPoints;
    public int* RowSums;
    public float* FilterScales;
    public float* Bias;
    public float ActMin, ActMax;

    public readonly bool NeedsRowSums => false;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public readonly void Apply(int rows, int cols, int* acc, int m0, int n0, int* rowSums)
    {
        for (int r = 0; r < rows; r++)
        {
            int row = m0 + r;
            float inv = InvScales[row];
            int off = ZeroPoints[row] + 128;
            float* res = Result + (long)row * Ldc + n0;
            int* ar = acc + r * 16;
            if (Vector512.IsHardwareAccelerated && cols == 16)
            {
                var dot = Vector512.Load(ar) - Vector512.Load(RowSums + n0) * Vector512.Create(off);
                var v = Vector512.ConvertToSingle(dot) * Vector512.Create(inv);
                var b = Bias != null ? Vector512.Load(Bias + n0) : Vector512<float>.Zero;
                v = Vector512.FusedMultiplyAdd(v, Vector512.Load(FilterScales + n0), b);
                Vector512.Min(Vector512.Max(v, Vector512.Create(ActMin)), Vector512.Create(ActMax)).Store(res);
                continue;
            }
            for (int j = 0; j < cols; j++)
            {
                int n = n0 + j;
                int dot = unchecked(ar[j] - RowSums[n] * off);
                float v = MathF.FusedMultiplyAdd((float)dot * inv, FilterScales[n], Bias != null ? Bias[n] : 0.0f);
                res[j] = MathF.Min(MathF.Max(v, ActMin), ActMax);
            }
        }
    }
}

/// <summary>The XNNPACK dynamically quantized FULLY_CONNECTED (see the file header).</summary>
internal static unsafe class FullyConnectedQd8
{
    public sealed class Data : IDisposable
    {
        public readonly HybridGemmData Gemm = new();
        public float[] FilterScales = [];
        public float[] InvScales = [];
        public int[] ZeroPoints = [];

        public void Dispose() => Gemm.Dispose();
    }

    /// <summary>
    /// Whether the XNNPACK delegate would run this node dynamically quantized: float32 input, a constant int8 / int4 /
    /// int2 filter with affine (per-tensor or per-channel on dimension 0) quantization and zero zero points; int4
    /// needs an even input size and int2 a multiple of 4.
    /// </summary>
    public static bool Applies(TfLiteContext context, TfLiteTensor input, TfLiteTensor filter)
    {
        if (context.CpuBackendContext.ExactRequantization) return false;
        if (input.Type != TfLiteType.Float32 || filter.Type is not (TfLiteType.Int8 or TfLiteType.Int4 or TfLiteType.Int2)) return false;
        if (!IsConstantTensor(filter) || filter.Dims.Length != 2 || filter.Sparsity != null) return false;
        if (filter.Quantization.Type != TfLiteQuantizationType.AffineQuantization && filter.Params.Scale == 0) return false;
        if (filter.Quantization.Type == TfLiteQuantizationType.BlockwiseQuantization) return false;
        int cols = filter.Dims[1];
        if (filter.Type == TfLiteType.Int4 && cols % 2 == 1) return false;
        if (filter.Type == TfLiteType.Int2 && cols % 4 != 0) return false;
        var a = filter.Quantization.Affine;
        if (a != null)
        {
            if (a.QuantizedDimension != 0 && a.Scale.Length > 1) return false;
            foreach (int z in a.ZeroPoint) if (z != 0) return false;
        }
        else if (filter.Params.ZeroPoint != 0) return false;
        return true;
    }

    /// <summary>Packs the (unpacked, int8) filter and its per-output-channel scales.</summary>
    public static void Prepare(TfLiteTensor int8Filter, Data d)
    {
        int units = int8Filter.Dims[0], cols = int8Filter.Dims[1];
        var a = int8Filter.Quantization.Affine;
        d.FilterScales = new float[units];
        if (a != null && a.Scale.Length == units) a.Scale.AsSpan().CopyTo(d.FilterScales);
        else Array.Fill(d.FilterScales, a != null && a.Scale.Length > 0 ? a.Scale[0] : int8Filter.Params.Scale);
        d.Gemm.Packed.Pack((sbyte*)int8Filter.Data, units, cols, cols);
        d.Gemm.PackedSource = (nint)int8Filter.Data;
    }

    private struct QuantizeRowsTask : IRangeTask
    {
        public float* X, Inv;
        public byte* Dst;
        public int* Zp;
        public int K, Kp;
        public readonly void Run(long start, long end)
        {
            for (long r = start; r < end; r++)
                Qd8.QuantizeRow(X + r * K, K, Dst + r * Kp, Kp, out Zp[r], out Inv[r]);
        }
    }

    public static void Eval(TfLiteContext c, TfLiteFullyConnectedParams p, TfLiteTensor input, TfLiteTensor? bias, TfLiteTensor output, Data d)
    {
        var w = d.Gemm.Packed;
        int k = w.K, units = w.N;
        int rows = (int)(input.NumElements / k);
        d.Gemm.EnsureRows(rows, w.Kp);
        if (d.InvScales.Length < rows)
        {
            d.InvScales = new float[rows];
            d.ZeroPoints = new int[rows];
        }
        float* x = (float*)input.Data;
        fixed (float* inv0 = d.InvScales)
        fixed (int* zp0 = d.ZeroPoints)
        {
            // Rows are quantized independently (xnn_compute_f32_qx8_convert runs per batch in parallel too).
            var q = new QuantizeRowsTask { X = x, K = k, Kp = w.Kp, Dst = d.Gemm.QuantizedInput, Zp = zp0, Inv = inv0 };
            var cpu = c.CpuBackendContext;
            int threads = cpu.EffectiveNumThreads;
            if (threads > 1 && rows >= 2 && (long)rows * k >= 1 << 15) cpu.ExecuteRanges(Math.Min(threads, rows), rows, ref q);
            else q.Run(0, rows);
        }
        CalculateActivationRange(p.Activation, out float actMin, out float actMax);
        fixed (float* inv = d.InvScales)
        fixed (int* zp = d.ZeroPoints)
        fixed (int* rs = w.RowSums)
        fixed (float* fs = d.FilterScales)
        {
            var epi = new Qd8Epilogue
            {
                Result = (float*)output.Data, Ldc = units, InvScales = inv, ZeroPoints = zp, RowSums = rs, FilterScales = fs,
                Bias = bias != null ? (float*)bias.Data : null, ActMin = actMin, ActMax = actMax,
            };
            GemmInt8.Run(rows, units, d.Gemm.QuantizedInput, w.Kp, w, in epi, c.CpuBackendContext);
        }
    }
}
