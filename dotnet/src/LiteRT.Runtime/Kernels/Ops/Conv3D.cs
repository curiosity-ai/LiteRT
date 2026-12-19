// Ports of tflite/kernels/conv3d.cc (+ reference_ops::Conv3D, optimized_ops::Conv3D im2col path) and
// tflite/kernels/conv3d_transpose.cc (+ reference_ops::Conv3DTranspose).
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal struct Padding3D { public int Depth, Height, Width; }

internal static class Padding3DUtil
{
    /// <summary>Port of ComputePadding3DValuesChecked.</summary>
    public static void Compute(TfLiteConv3DParams p, int inD, int inH, int inW, int fd, int fh, int fw,
        out int outD, out int outH, out int outW, out Padding3D pad)
    {
        pad = default;
        Ensure(PaddingUtil.ComputeOutSizeChecked(p.Padding, inD, fd, p.StrideDepth, p.DilationDepthFactor, out outD));
        Ensure(PaddingUtil.ComputeOutSizeChecked(p.Padding, inH, fh, p.StrideHeight, p.DilationHeightFactor, out outH));
        Ensure(PaddingUtil.ComputeOutSizeChecked(p.Padding, inW, fw, p.StrideWidth, p.DilationWidthFactor, out outW));
        Ensure(PaddingUtil.ComputePaddingWithOffsetChecked(p.StrideDepth, p.DilationDepthFactor, inD, fd, outD, out _, out pad.Depth));
        Ensure(PaddingUtil.ComputePaddingWithOffsetChecked(p.StrideHeight, p.DilationHeightFactor, inH, fh, outH, out _, out pad.Height));
        Ensure(PaddingUtil.ComputePaddingWithOffsetChecked(p.StrideWidth, p.DilationWidthFactor, inW, fw, outW, out _, out pad.Width));
    }

    public static void CheckParams(TfLiteConv3DParams p)
    {
        Ensure(p.StrideDepth > 0 && p.StrideHeight > 0 && p.StrideWidth > 0);
        Ensure(p.DilationDepthFactor > 0 && p.DilationHeightFactor > 0 && p.DilationWidthFactor > 0);
    }
}

public static unsafe class Conv3DKernel
{
    private sealed class OpData : IDisposable
    {
        public Padding3D Padding;
        public PackedMatrix Packed = new();
        public nint PackedSource;
        public float[] Col = [];
        public void Dispose() => Packed.Dispose();
    }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new OpData(),
        Free = (c, d) => ((OpData)d!).Dispose(),
        Prepare = (c, n) =>
        {
            var p = (TfLiteConv3DParams)n.BuiltinData!;
            var d = (OpData)n.UserData!;
            Ensure(NumInputs(n) is 2 or 3);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var filter = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            EnsureEq(input.Dims.Length, 5);
            EnsureEq(filter.Dims.Length, 5);
            EnsureEq(input.Dims[4], filter.Dims[3]);
            Ensure(input.Dims[0] >= 0);
            for (int i = 1; i < 5; i++) Ensure(input.Dims[i] > 0);
            for (int i = 0; i < 5; i++) Ensure(filter.Dims[i] > 0);
            EnsureTypesEq(input.Type, TfLiteType.Float32);
            EnsureTypesEq(filter.Type, TfLiteType.Float32);
            EnsureTypesEq(output.Type, input.Type);
            var bias = GetOptionalInputTensor(c, n, 2);
            if (bias != null)
            {
                EnsureTypesEq(bias.Type, input.Type);
                EnsureEq(bias.NumElements, (long)filter.Dims[4]);
            }
            Padding3DUtil.CheckParams(p);
            Padding3DUtil.Compute(p, input.Dims[1], input.Dims[2], input.Dims[3], filter.Dims[0], filter.Dims[1], filter.Dims[2],
                out int od, out int oh, out int ow, out d.Padding);
            d.PackedSource = 0;
            return c.ResizeTensor(output, [input.Dims[0], od, oh, ow, filter.Dims[4]]);
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteConv3DParams)n.BuiltinData!;
            var d = (OpData)n.UserData!;
            var input = GetInput(c, n, 0);
            var filter = GetInput(c, n, 1);
            var bias = GetOptionalInputTensor(c, n, 2);
            var output = GetOutput(c, n, 0);
            CalculateActivationRange(p.Activation, out float actMin, out float actMax);
            int batches = input.Dims[0], inD = input.Dims[1], inH = input.Dims[2], inW = input.Dims[3], inC = input.Dims[4];
            int fd = filter.Dims[0], fh = filter.Dims[1], fw = filter.Dims[2], oc = filter.Dims[4];
            int od = output.Dims[1], oh = output.Dims[2], ow = output.Dims[3];
            int k = fd * fh * fw * inC;
            if (d.PackedSource != (nint)filter.Data || !IsConstantTensor(filter))
            {
                // Filter [fd, fh, fw, ic, oc] is already a row-major [K, N] matrix.
                d.Packed.PackRowMajorKN((float*)filter.Data, oc, k, oc);
                d.PackedSource = (nint)filter.Data;
            }
            long rows = (long)od * oh * ow;
            if (d.Col.Length < rows * k) d.Col = new float[rows * k];
            float* biasP = bias != null ? (float*)bias.Data : null;
            fixed (float* col = d.Col)
            {
                for (int b = 0; b < batches; b++)
                {
                    float* src = (float*)input.Data + (long)b * inD * inH * inW * inC;
                    Im2Col3D(src, col, p, d.Padding, inD, inH, inW, inC, fd, fh, fw, od, oh, ow);
                    Gemm.Run((int)rows, oc, k, col, k, d.Packed, (float*)output.Data + (long)b * rows * oc, oc, biasP, actMin, actMax,
                        c.CpuBackendContext);
                }
            }
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>optimized_ops::Im2col3D / DilatedIm2col3D: row = output voxel, columns = [fd, fh, fw, ic] (zero padding).</summary>
    private static void Im2Col3D(float* input, float* col, TfLiteConv3DParams p, Padding3D pad, int inD, int inH, int inW, int inC,
        int fd, int fh, int fw, int od, int oh, int ow)
    {
        int k = fd * fh * fw * inC;
        for (int z = 0; z < od; z++)
            for (int y = 0; y < oh; y++)
                for (int x = 0; x < ow; x++)
                {
                    float* dst = col + (((long)z * oh + y) * ow + x) * k;
                    int d0 = z * p.StrideDepth - pad.Depth, y0 = y * p.StrideHeight - pad.Height, x0 = x * p.StrideWidth - pad.Width;
                    for (int kd = 0; kd < fd; kd++)
                    {
                        int id = d0 + kd * p.DilationDepthFactor;
                        for (int ky = 0; ky < fh; ky++)
                        {
                            int iy = y0 + ky * p.DilationHeightFactor;
                            float* rowDst = dst + ((kd * fh + ky) * fw) * inC;
                            if ((uint)id >= (uint)inD || (uint)iy >= (uint)inH)
                            {
                                new Span<float>(rowDst, fw * inC).Clear();
                                continue;
                            }
                            if (p.DilationWidthFactor == 1 && x0 >= 0 && x0 + fw <= inW)
                            {
                                // The whole filter row is in bounds: one contiguous run of fw * inC values.
                                Buffer.MemoryCopy(input + (((long)id * inH + iy) * inW + x0) * inC, rowDst, (long)fw * inC * 4, (long)fw * inC * 4);
                                continue;
                            }
                            for (int kx = 0; kx < fw; kx++)
                            {
                                int ix = x0 + kx * p.DilationWidthFactor;
                                var dd = new Span<float>(dst + ((kd * fh + ky) * fw + kx) * inC, inC);
                                if ((uint)id < (uint)inD && (uint)iy < (uint)inH && (uint)ix < (uint)inW)
                                    new ReadOnlySpan<float>(input + (((long)id * inH + iy) * inW + ix) * inC, inC).CopyTo(dd);
                                else dd.Clear();
                            }
                        }
                    }
                }
    }
}

public static unsafe class Conv3DTransposeKernel
{
    private sealed class OpData
    {
        public Padding3D Padding;
        // optimized_ops::Conv3DTranspose: filter [fd, fh, fw, oc, ic] packed as an [taps*oc, ic] GEMM operand.
        public readonly Internal.Optimized.PackedMatrix Packed = new();
        public nint FilterSource;
        public ScratchBuffer Col;
        public void Dispose()
        {
            Packed.Dispose();
            Col.Free();
        }
    }

    private static TfLiteStatus ResizeOutput(TfLiteContext c, TfLiteNode n)
    {
        var p = (TfLiteConv3DParams)n.BuiltinData!;
        var d = (OpData)n.UserData!;
        var shapeT = GetInput(c, n, 0);
        var filter = GetInput(c, n, 1);
        var input = GetInput(c, n, 2);
        int* s = (int*)shapeT.Data;
        for (int i = 0; i < 5; i++) EnsureMsg(s[i] >= 0, "Conv3DTranspose output shape must be non-negative.");
        EnsureEq(s[0], input.Dims[0]);
        EnsureEq(s[4], filter.Dims[3]);
        Padding3DUtil.Compute(p, s[1], s[2], s[3], filter.Dims[0], filter.Dims[1], filter.Dims[2],
            out int ud, out int uh, out int uw, out d.Padding);
        EnsureEq(ud, input.Dims[1]);
        EnsureEq(uh, input.Dims[2]);
        EnsureEq(uw, input.Dims[3]);
        return c.ResizeTensorLike(GetOutput(c, n, 0), new ReadOnlySpan<int>(s, 5));
    }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new OpData(),
        Free = (c, d) => ((OpData)d!).Dispose(),
        Prepare = (c, n) =>
        {
            var p = (TfLiteConv3DParams)n.BuiltinData!;
            Ensure(NumInputs(n) is 3 or 4);
            EnsureEq(NumOutputs(n), 1);
            var output = GetOutput(c, n, 0);
            var shapeT = GetInput(c, n, 0);
            var filter = GetInput(c, n, 1);
            var input = GetInput(c, n, 2);
            EnsureEq(shapeT.Dims.Length, 1);
            EnsureEq(shapeT.NumElements, 5L);
            EnsureEq(input.Dims.Length, 5);
            EnsureEq(filter.Dims.Length, 5);
            EnsureEq(input.Dims[4], filter.Dims[4]);
            for (int i = 1; i < 5; i++) Ensure(input.Dims[i] > 0);
            for (int i = 0; i < 5; i++) Ensure(filter.Dims[i] > 0);
            Padding3DUtil.CheckParams(p);
            EnsureTypesEq(input.Type, TfLiteType.Float32);
            EnsureTypesEq(filter.Type, TfLiteType.Float32);
            EnsureTypesEq(output.Type, input.Type);
            EnsureTypesEq(shapeT.Type, TfLiteType.Int32);
            var bias = GetOptionalInputTensor(c, n, 3);
            if (bias != null)
            {
                EnsureTypesEq(bias.Type, input.Type);
                EnsureEq(bias.NumElements, (long)filter.Dims[3]);
            }
            ((OpData)n.UserData!).FilterSource = 0;
            if (!IsConstantOrPersistentTensor(shapeT))
            {
                SetTensorToDynamic(output);
                return TfLiteStatus.Ok;
            }
            return ResizeOutput(c, n);
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteConv3DParams)n.BuiltinData!;
            var d = (OpData)n.UserData!;
            var output = GetOutput(c, n, 0);
            if (IsDynamicTensor(output))
            {
                var s = ResizeOutput(c, n);
                if (s != TfLiteStatus.Ok) return s;
            }
            var filter = GetInput(c, n, 1);
            var input = GetInput(c, n, 2);
            var bias = GetOptionalInputTensor(c, n, 3);
            CalculateActivationRange(p.Activation, out float actMin, out float actMax);
            Eval(c, p, d, input, filter, bias, output, actMin, actMax);
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>
    /// Port of optimized_ops::Conv3DTranspose: col[in_voxel, (tap, oc)] = Σ_ic input · W (one GEMM per batch),
    /// then Col2im3D scatter-adds every in-bounds tap into the output; bias and activation last.
    /// </summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveOptimization)]
    private static void Eval(TfLiteContext ctx, TfLiteConv3DParams p, OpData d, TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias,
        TfLiteTensor output, float actMin, float actMax)
    {
        int batches = input.Dims[0], inD = input.Dims[1], inH = input.Dims[2], inW = input.Dims[3], ic = input.Dims[4];
        int fd = filter.Dims[0], fh = filter.Dims[1], fw = filter.Dims[2], oc = filter.Dims[3];
        int od = output.Dims[1], oh = output.Dims[2], ow = output.Dims[3];
        int taps = fd * fh * fw;
        int n = taps * oc;
        if (d.FilterSource != (nint)filter.Data || !IsConstantTensor(filter))
        {
            d.Packed.PackRowMajorNK((float*)filter.Data, n, ic, ic);
            d.FilterSource = (nint)filter.Data;
        }
        float* outp = (float*)output.Data;
        long total = output.NumElements;
        new Span<float>(outp, checked((int)total)).Clear();
        long voxels = (long)inD * inH * inW;
        float* col = d.Col.Get<float>(voxels * n);
        for (int b = 0; b < batches; b++)
        {
            Internal.Optimized.Gemm.Run(checked((int)voxels), n, ic, (float*)input.Data + b * voxels * ic, ic, d.Packed, col, n, null,
                float.NegativeInfinity, float.PositiveInfinity, ctx.CpuBackendContext);
            float* ob = outp + (long)b * od * oh * ow * oc;
            for (int zd = 0; zd < inD; zd++)
                for (int zy = 0; zy < inH; zy++)
                    for (int zx = 0; zx < inW; zx++)
                    {
                        int ox0 = zx * p.StrideWidth - d.Padding.Width;
                        int oy0 = zy * p.StrideHeight - d.Padding.Height;
                        int od0 = zd * p.StrideDepth - d.Padding.Depth;
                        float* cr = col + (((long)zd * inH + zy) * inW + zx) * n;
                        for (int kd = 0; kd < fd; kd++)
                        {
                            int oz = od0 + p.DilationDepthFactor * kd;
                            if ((uint)oz >= (uint)od) continue;
                            for (int ky = 0; ky < fh; ky++)
                            {
                                int oy = oy0 + p.DilationHeightFactor * ky;
                                if ((uint)oy >= (uint)oh) continue;
                                for (int kx = 0; kx < fw; kx++)
                                {
                                    int oxx = ox0 + p.DilationWidthFactor * kx;
                                    if ((uint)oxx >= (uint)ow) continue;
                                    var dst = new Span<float>(ob + (((long)oz * oh + oy) * ow + oxx) * oc, oc);
                                    System.Numerics.Tensors.TensorPrimitives.Add(dst,
                                        new ReadOnlySpan<float>(cr + ((kd * fh + ky) * fw + kx) * oc, oc), dst);
                                }
                            }
                        }
                    }
        }
        float* bp = bias != null ? (float*)bias.Data : null;
        for (long i = 0; i < total; i++)
        {
            float v = outp[i];
            if (bp != null) v += bp[i % oc];
            outp[i] = ActivationFunctionWithMinMax(v, actMin, actMax);
        }
    }
}
