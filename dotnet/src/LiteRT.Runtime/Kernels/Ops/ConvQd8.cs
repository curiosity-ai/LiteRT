// XNNPACK's dynamically quantized CONV_2D, which LiteRT's default CPU path (the XNNPACK delegate) runs for float32
// inputs with constant int8 per-channel (or per-tensor) weights:
//   tflite/delegates/xnnpack/xnnpack_delegate.cc VisitConv2DNode (dynamically_quantized: a qdint8 value with
//   num_nonbatch_dims = 3, i.e. one set of quantization parameters per batch image, a convert, then a convolution with
//   qcint8 weights; a bias is required), and from XNNPACK (the commit LiteRT-LM pins, 3d9b1d60):
//   src/subgraph/convolution-2d.c xnn_define_convolution_2d: a 1x1 / stride 1 / ungrouped convolution without explicit
//     padding (input + output channels > 2) becomes a fully connected node, and its qdint8 input is then quantized
//     per pixel (num_nonbatch_dims = 1);
//   src/operator-run.c xnn_compute_dq_zero_buffer_igemm (padding taps read a buffer filled with the batch's zero
//     point, so they contribute nothing), xnn_compute_f32_qx8_convert (min / max over the image, lrintf);
//   the qd8-f32-qc8w igemm / gemm epilogue: out = fma(float(Σ (q − zp)·w) · inv_scale, filter_scale[n], bias[n]),
//   clamped to the activation range (src/qd8-f32-qc8w-igemm/gen/*-avx512vnni-prfm.c; the sse2 / sse41 kernels of x86
//   CPUs without AVX2 multiply and add separately, Qd8.Epilogue).
// The integer sums are exact, so every x86 micro-kernel family gives the same result here.
// Port note: the builtin hybrid kernels (HybridConv in HybridOps.cs) quantize activations differently (symmetric, or
// TFLite's asymmetric formula); they are kept for InterpreterOptions.ExactRequantization = true.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

/// <summary>qd8-f32-qc8w output stage with one zero point / inverse scale for all rows (one batch image).</summary>
internal unsafe struct Qd8ImageEpilogue : IInt8Epilogue
{
    public float* Result;
    public int Ldc;
    public float InvScale;
    public int Offset; // zero point + 128
    public int* RowSums;
    public float* FilterScales;
    public float* Bias;
    public float ActMin, ActMax;

    public readonly bool NeedsRowSums => false;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public readonly void Apply(int rows, int cols, int* acc, int m0, int n0, int* rowSums)
    {
        if (Simd512.IsSupported)
        {
            var mask = Qd8Vec.Mask(cols);
            var rs = Avx512F.MaskLoad(RowSums + n0, mask, Vector512<int>.Zero) * Vector512.Create(Offset);
            var fs = Avx512F.MaskLoad(FilterScales + n0, mask.AsSingle(), Vector512<float>.Zero);
            var b = Avx512F.MaskLoad(Bias + n0, mask.AsSingle(), Vector512<float>.Zero);
            var inv = Vector512.Create(InvScale);
            var lo = Vector512.Create(ActMin);
            var hi = Vector512.Create(ActMax);
            for (int r = 0; r < rows; r++)
            {
                var v = Vector512.FusedMultiplyAdd(Vector512.ConvertToSingle(Vector512.Load(acc + r * 16) - rs) * inv, fs, b);
                Qd8Vec.Store(Result + (long)(m0 + r) * Ldc + n0, Vector512.Min(Vector512.Max(v, lo), hi), mask, cols);
            }
            return;
        }
        for (int r = 0; r < rows; r++)
        {
            float* res = Result + (long)(m0 + r) * Ldc + n0;
            int* ar = acc + r * 16;
            for (int j = 0; j < cols; j++)
            {
                int n = n0 + j;
                int dot = unchecked(ar[j] - RowSums[n] * Offset);
                float v = Qd8.Epilogue((float)dot * InvScale, FilterScales[n], Bias[n]);
                res[j] = MathF.Min(MathF.Max(v, ActMin), ActMax);
            }
        }
    }
}

/// <summary>The XNNPACK dynamically quantized CONV_2D (see the file header).</summary>
internal static unsafe class ConvQd8
{
    public sealed class Data : IDisposable
    {
        /// <summary>1x1 / stride 1 / ungrouped: XNNPACK's fully connected rewrite (per-pixel quantization).</summary>
        public FullyConnectedQd8.Data? Fc;
        public readonly TfLiteFullyConnectedParams FcParams = new();
        public PackedInt8Matrix[] Packed = [];
        public float[] FilterScales = [];
        public nint Source;
        public byte* Image;
        public long ImageCapacity;

        public void Dispose()
        {
            Fc?.Dispose();
            foreach (var p in Packed) p.Dispose();
            Packed = [];
            if (Image != null) NativeMemory.AlignedFree(Image);
            Image = null;
            ImageCapacity = 0;
            Source = 0;
        }
    }

    /// <summary>
    /// Whether the XNNPACK delegate runs this node dynamically quantized (VisitConv2DNode with a float32 input and an
    /// int8 filter): constant affine int8 filter, per-tensor or per-channel on dimension 0, zero zero points, positive
    /// normal scales; a constant float32 bias; float32 output; an activation XNNPACK can clamp to.
    /// </summary>
    public static bool Applies(TfLiteContext c, TfLiteConvParams p, TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias,
        TfLiteTensor output, int groups)
    {
        if (c.CpuBackendContext.ExactRequantization) return false;
        // int4 / int2 filters (unpacked to int8 by PackedDispatch.WrapPackedFilter): the delegate requires int8.
        if (PackedDispatch.UnpackedFilter) return false;
        if (input.Type != TfLiteType.Float32 || filter.Type != TfLiteType.Int8 || output.Type != TfLiteType.Float32) return false;
        if (p.Activation is not (TfLiteFusedActivation.None or TfLiteFusedActivation.Relu or TfLiteFusedActivation.ReluN1To1
            or TfLiteFusedActivation.Relu6)) return false;
        if (p.StrideHeight <= 0 || p.StrideWidth <= 0 || p.DilationHeightFactor <= 0 || p.DilationWidthFactor <= 0) return false;
        if (!IsConstantTensor(filter) || filter.Dims.Length != 4 || filter.Sparsity != null || groups <= 0) return false;
        if (filter.Quantization.Type != TfLiteQuantizationType.AffineQuantization || filter.Quantization.Affine is not { } a) return false;
        int oc = filter.Dims[0];
        if (a.Scale.Length == 0 || (a.Scale.Length > 1 && (a.QuantizedDimension != 0 || a.Scale.Length != oc))) return false;
        foreach (float s in a.Scale) if (!(s > 0) || !float.IsNormal(s)) return false;
        foreach (int z in a.ZeroPoint) if (z != 0) return false;
        if (bias == null || bias.Type != TfLiteType.Float32 || !IsConstantTensor(bias) || bias.Dims.Length != 1 || bias.NumElements != oc)
            return false;
        return true;
    }

    /// <summary>XNNPACK's condition for running the convolution as a fully connected node.</summary>
    public static bool IsFullyConnected(TfLiteConvParams p, TfLiteTensor filter, int groups) =>
        groups == 1 && filter.Dims[1] == 1 && filter.Dims[2] == 1 && p.StrideHeight == 1 && p.StrideWidth == 1 &&
        filter.Dims[3] + filter.Dims[0] > 2;

    public static void Prepare(TfLiteConvParams p, TfLiteTensor filter, int groups, Data d)
    {
        if (d.Source == (nint)filter.Data) return;
        d.Dispose();
        int oc = filter.Dims[0], k = filter.Dims[1] * filter.Dims[2] * filter.Dims[3];
        if (IsFullyConnected(p, filter, groups))
        {
            d.Fc = new FullyConnectedQd8.Data();
            d.FcParams.Activation = p.Activation;
            FullyConnectedQd8.Prepare(filter, oc, k, d.Fc);
        }
        else
        {
            var a = filter.Quantization.Affine!;
            d.FilterScales = new float[oc];
            if (a.Scale.Length == oc) a.Scale.AsSpan().CopyTo(d.FilterScales);
            else Array.Fill(d.FilterScales, a.Scale[0]);
            int cg = oc / groups;
            d.Packed = new PackedInt8Matrix[groups];
            for (int g = 0; g < groups; g++)
            {
                d.Packed[g] = new PackedInt8Matrix();
                d.Packed[g].Pack((sbyte*)filter.Data + (long)g * cg * k, cg, k, k);
            }
        }
        d.Source = (nint)filter.Data;
    }

    public static void Eval(TfLiteContext c, TfLiteConvParams p, TfLitePaddingValues pad, TfLiteTensor input, TfLiteTensor filter,
        TfLiteTensor bias, TfLiteTensor output, Data d, TfLiteNode? node = null)
    {
        using var ftz = XnnFpu.Enter(); // XNNPACK's operators run with FTZ + DAZ
        if (d.Fc != null)
        {
            FullyConnectedQd8.Eval(c, d.FcParams, input, bias, output, d.Fc, node);
            return;
        }
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], inC = input.Dims[3];
        int fh = filter.Dims[1], fw = filter.Dims[2], fc = filter.Dims[3];
        int outH = output.Dims[1], outW = output.Dims[2], outC = output.Dims[3];
        int groups = d.Packed.Length, cg = outC / groups;
        int kg = fh * fw * fc;
        int rows = outH * outW;
        int imageSize = inH * inW * inC;
        if (imageSize > d.ImageCapacity)
        {
            if (d.Image != null) NativeMemory.AlignedFree(d.Image);
            d.Image = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(imageSize, 64), 64);
            d.ImageCapacity = imageSize;
        }
        XnnActivationRange(node, p.Activation, out float actMin, out float actMax);
        var ctx = c.CpuBackendContext;
        fixed (float* fs = d.FilterScales)
        {
            for (int b = 0; b < batches; b++)
            {
                Qd8.QuantizeImage((float*)input.Data + (long)b * imageSize, imageSize, d.Image, ctx, out int zp, out float inv);
                for (int g = 0; g < groups; g++)
                {
                    var w = d.Packed[g];
                    fixed (int* rs = w.RowSums)
                    {
                        var epi = new Qd8ImageEpilogue
                        {
                            Result = (float*)output.Data + (long)b * rows * outC + g * cg, Ldc = outC, InvScale = inv, Offset = zp + 128,
                            RowSums = rs, FilterScales = fs + g * cg, Bias = (float*)bias.Data + g * cg, ActMin = actMin, ActMax = actMax,
                        };
                        // The image holds q + 128; padding taps read zp + 128 (XNNPACK's zero buffer of the zero point).
                        var src = new QuantConv.Im2ColA
                        {
                            In = (sbyte*)d.Image, InH = inH, InW = inW, InC = inC, CStart = g * fc, Fc = fc, Fh = fh, Fw = fw,
                            Sh = p.StrideHeight, Sw = p.StrideWidth, Dh = p.DilationHeightFactor, Dw = p.DilationWidthFactor,
                            PadH = pad.Height, PadW = pad.Width, OutW = outW, Kg = kg, Kp = w.Kp, PadValue = (byte)(zp + 128), Xor = 0,
                        };
                        GemmInt8.Run(rows, cg, in src, w, in epi, ctx);
                    }
                }
            }
        }
    }
}
