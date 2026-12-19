// Port of tflite/kernels/perception/{perception_ops,max_pool_with_argmax,max_unpooling_2d,dense_image_warp}.cc:
// the custom ops "MaxPoolWithArgmax", "MaxUnpooling2D" and "DenseImageWarp" (AddPerceptionOps).
using System.Buffers.Binary;
using LiteRT.Runtime.Kernels.Internal;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static class PerceptionOps
{
    /// <summary>Port of <c>AddPerceptionOps</c>: registers the perception custom ops on <paramref name="resolver"/>.</summary>
    public static void AddPerceptionOps(MutableOpResolver resolver)
    {
        resolver.AddCustom(DenseImageWarpKernel.CustomName, DenseImageWarpKernel.Register());
        resolver.AddCustom(MaxPoolWithArgmaxKernel.CustomName, MaxPoolWithArgmaxKernel.Register());
        resolver.AddCustom(MaxUnpooling2DKernel.CustomName, MaxUnpooling2DKernel.Register());
    }
}

/// <summary>max_pool_with_argmax.cc: max pooling that also outputs the flattened (y · W + x) · C + c index of each max.</summary>
public static unsafe class MaxPoolWithArgmaxKernel
{
    public const string CustomName = "MaxPoolWithArgmax";

    private sealed class OpData
    {
        public TfLitePoolParams Params = new();
        public bool IncludeBatchInIndex;
    }

    public static TfLiteRegistration Register() => new()
    {
        CustomName = CustomName,
        Init = (c, n, buffer) =>
        {
            var m = FlexBuffers.GetRoot(buffer.ToArray()).AsMap();
            var d = new OpData { IncludeBatchInIndex = m["include_batch_in_index"].AsBool() };
            d.Params.Activation = TfLiteFusedActivation.None;
            d.Params.Padding = m["padding"].AsString() switch
            {
                "VALID" => TfLitePadding.Valid,
                "SAME" => TfLitePadding.Same,
                _ => TfLitePadding.Unknown,
            };
            // The first and last element of pool_size / strides are always 1.
            var pool = m["ksize"].AsIntVector();
            var strides = m["strides"].AsIntVector();
            EnsureMsg(pool.Length == 4 && pool[0] == 1 && pool[3] == 1, "MaxPoolWithArgmax: ksize must be [1, h, w, 1].");
            EnsureMsg(strides.Length == 4 && strides[0] == 1 && strides[3] == 1, "MaxPoolWithArgmax: strides must be [1, h, w, 1].");
            d.Params.FilterHeight = (int)pool[1];
            d.Params.FilterWidth = (int)pool[2];
            d.Params.StrideHeight = (int)strides[1];
            d.Params.StrideWidth = (int)strides[2];
            return d;
        },
        Prepare = (c, n) =>
        {
            var d = (OpData)n.UserData!;
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 2);
            var output = GetOutput(c, n, 0);
            var indices = GetOutput(c, n, 1);
            var input = GetInput(c, n, 0);
            EnsureEq(input.Dims.Length, 4);
            EnsureTypesEq(input.Type, output.Type);
            EnsureTypesEq(input.Type, TfLiteType.Float32);
            Ensure(indices.Type == TfLiteType.Int32);
            Ensure(d.Params.Padding != TfLitePadding.Unknown);
            EnsureMsg(!d.IncludeBatchInIndex, "Include batch dimension in flattened index is not yet supported.");
            int batches = input.Dims[0], height = input.Dims[1], width = input.Dims[2], channels = input.Dims[3];
            // Matching GetWindowedOutputSize in TensorFlow.
            d.Params.ComputedPadding = PaddingUtil.ComputePaddingHeightWidth(d.Params.StrideHeight, d.Params.StrideWidth, 1, 1,
                height, width, d.Params.FilterHeight, d.Params.FilterWidth, d.Params.Padding, out int outH, out int outW);
            // ValidatePaddingValuesForInt16.
            Ensure(d.Params.ComputedPadding.Height <= short.MaxValue && d.Params.ComputedPadding.Width <= short.MaxValue);
            var s = c.ResizeTensor(indices, [batches, outH, outW, channels]);
            if (s != TfLiteStatus.Ok) return s;
            return c.ResizeTensor(output, [batches, outH, outW, channels]);
        },
        Invoke = (c, n) =>
        {
            var d = (OpData)n.UserData!;
            CalculateActivationRange(d.Params.Activation, out float actMin, out float actMax);
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            var indices = GetOutput(c, n, 1);
            MaxPool(d.Params, actMin, actMax, input.Dims, output.Dims, (float*)input.Data, (float*)output.Data, (int*)indices.Data);
            return TfLiteStatus.Ok;
        },
    };

    private static void MaxPool(TfLitePoolParams p, float actMin, float actMax, int[] inShape, int[] outShape, float* input, float* output,
        int* indices)
    {
        int batches = inShape[0], depth = inShape[3], inH = inShape[1], inW = inShape[2], outH = outShape[1], outW = outShape[2];
        for (int b = 0; b < batches; b++)
            for (int oy = 0; oy < outH; oy++)
                for (int ox = 0; ox < outW; ox++)
                    for (int ch = 0; ch < depth; ch++)
                    {
                        int inX0 = ox * p.StrideWidth - p.ComputedPadding.Width;
                        int inY0 = oy * p.StrideHeight - p.ComputedPadding.Height;
                        int fx0 = Math.Max(0, -inX0), fx1 = Math.Min(p.FilterWidth, inW - inX0);
                        int fy0 = Math.Max(0, -inY0), fy1 = Math.Min(p.FilterHeight, inH - inY0);
                        float max = float.MinValue;
                        int maxX = 0, maxY = 0;
                        for (int fy = fy0; fy < fy1; fy++)
                            for (int fx = fx0; fx < fx1; fx++)
                            {
                                int x = inX0 + fx, y = inY0 + fy;
                                float cur = input[((b * inH + y) * inW + x) * depth + ch];
                                if (cur > max)
                                {
                                    max = cur;
                                    maxX = x;
                                    maxY = y;
                                }
                            }
                        int o = ((b * outH + oy) * outW + ox) * depth + ch;
                        output[o] = Math.Min(Math.Max(max, actMin), actMax);
                        indices[o] = (maxY * inW + maxX) * depth + ch;
                    }
    }
}

/// <summary>max_unpooling_2d.cc: scatters each input value to the flattened index given by the indices tensor.</summary>
public static unsafe class MaxUnpooling2DKernel
{
    public const string CustomName = "MaxUnpooling2D";

    /// <summary>
    /// The custom options are a raw <c>TfLitePoolParams</c> struct (upstream reinterprets custom_initial_data): int32
    /// padding, stride_width, stride_height, filter_width, filter_height, activation, then the computed padding.
    /// </summary>
    internal static TfLitePoolParams ParsePoolParams(ReadOnlySpan<byte> b)
    {
        EnsureMsg(b.Length >= 24, "MaxUnpooling2D: custom options must hold TfLitePoolParams.");
        return new TfLitePoolParams
        {
            Padding = (TfLitePadding)I(b, 0), StrideWidth = I(b, 1), StrideHeight = I(b, 2), FilterWidth = I(b, 3), FilterHeight = I(b, 4),
            Activation = (TfLiteFusedActivation)I(b, 5),
        };
    }

    private static int I(ReadOnlySpan<byte> b, int k) => BinaryPrimitives.ReadInt32LittleEndian(b[(4 * k)..]);

    public static TfLiteRegistration Register() => new()
    {
        CustomName = CustomName,
        Init = (c, n, buffer) => ParsePoolParams(buffer),
        Prepare = (c, n) =>
        {
            var p = (TfLitePoolParams)n.UserData!;
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var output = GetOutput(c, n, 0);
            var input = GetInput(c, n, 0);
            var indices = GetInput(c, n, 1);
            EnsureEq(indices.Dims.Length, 4);
            EnsureEq(input.Dims.Length, 4);
            EnsureTypesEq(input.Type, TfLiteType.Float32);
            EnsureTypesEq(output.Type, TfLiteType.Float32);
            EnsureTypesEq(indices.Type, TfLiteType.Int32);
            Ensure(p.Padding != TfLitePadding.Unknown);
            for (int i = 0; i < 4; i++) EnsureMsg(input.Dims[i] == indices.Dims[i], "Input and indices must have the same shape.");
            int batches = input.Dims[0], height = input.Dims[1], width = input.Dims[2], channels = input.Dims[3];
            int outW, outH;
            if (p.Padding == TfLitePadding.Same)
            {
                outW = width * p.StrideWidth;
                outH = height * p.StrideHeight;
            }
            else
            {
                outW = (width - 1) * p.StrideWidth + p.FilterWidth;
                outH = (height - 1) * p.StrideHeight + p.FilterHeight;
            }
            return c.ResizeTensor(output, [batches, outH, outW, channels]);
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var indices = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            float* o = (float*)output.Data, x = (float*)input.Data;
            int* idx = (int*)indices.Data;
            new Span<float>(o, checked((int)output.NumElements)).Clear();
            int batches = input.Dims[0], depth = input.Dims[3];
            EnsureEq(output.Dims[0], batches);
            EnsureEq(output.Dims[3], depth);
            long batchStride = (long)output.Dims[1] * output.Dims[2] * output.Dims[3];
            long perBatch = (long)input.Dims[1] * input.Dims[2] * depth;
            for (int b = 0; b < batches; b++)
                for (long i = 0; i < perBatch; i++)
                {
                    long off = b * perBatch + i;
                    // Port note: upstream writes out of bounds for an index outside the output; the port checks it.
                    int k = idx[off];
                    EnsureMsg((uint)k < (ulong)batchStride, "MaxUnpooling2D: index out of range.");
                    o[b * batchStride + k] = x[off];
                }
            return TfLiteStatus.Ok;
        },
    };
}

/// <summary>dense_image_warp.cc: bilinear sampling of the input at (y − flow_y, x − flow_x), clamped to the image.</summary>
public static unsafe class DenseImageWarpKernel
{
    public const string CustomName = "DenseImageWarp";

    public static TfLiteRegistration Register() => new()
    {
        CustomName = CustomName,
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var output = GetOutput(c, n, 0);
            var input = GetInput(c, n, 0);
            var flow = GetInput(c, n, 1);
            EnsureTypesEq(input.Type, TfLiteType.Float32);
            EnsureTypesEq(output.Type, TfLiteType.Float32);
            EnsureTypesEq(flow.Type, TfLiteType.Float32);
            EnsureEq(flow.Dims.Length, 4);
            EnsureEq(input.Dims.Length, 4);
            EnsureEq(input.Dims[0], flow.Dims[0]);
            EnsureEq(input.Dims[1], flow.Dims[1]);
            EnsureEq(input.Dims[2], flow.Dims[2]);
            EnsureMsg(input.Dims[1] >= 2, "Image height must be at least 2.");
            EnsureMsg(input.Dims[2] >= 2, "Image width must be at least 2.");
            EnsureMsg(flow.Dims[3] == 2, "The last dimension of flow tensor must be 2.");
            return c.ResizeTensor(output, (int[])input.Dims.Clone());
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var flow = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            Warp(input.Dims, (float*)input.Data, (float*)flow.Data, (float*)output.Data);
            return TfLiteStatus.Ok;
        },
    };

    private static void Warp(int[] shape, float* input, float* flow, float* output)
    {
        int batches = shape[0], height = shape[1], width = shape[2], channels = shape[3];
        // Max values to make sure the indexes are not out of bound.
        int maxFloorY = height - 2, maxFloorX = width - 2;
        for (int b = 0; b < batches; b++)
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                {
                    long fo = (((long)b * height + y) * width + x) * 2;
                    float qy = y - flow[fo], qx = x - flow[fo + 1];
                    int floorY = Math.Min(Math.Max(0, (int)MathF.Floor(qy)), maxFloorY);
                    int floorX = Math.Min(Math.Max(0, (int)MathF.Floor(qx)), maxFloorX);
                    float alphaY = Math.Min(Math.Max(0f, qy - floorY), 1f);
                    float alphaX = Math.Min(Math.Max(0f, qx - floorX), 1f);
                    long row0 = ((long)b * height + floorY) * width, row1 = row0 + width;
                    for (int ch = 0; ch < channels; ch++)
                    {
                        float tl = input[(row0 + floorX) * channels + ch], tr = input[(row0 + floorX + 1) * channels + ch];
                        float bl = input[(row1 + floorX) * channels + ch], br = input[(row1 + floorX + 1) * channels + ch];
                        float top = alphaX * (tr - tl) + tl;
                        float bottom = alphaX * (br - bl) + bl;
                        output[(((long)b * height + y) * width + x) * channels + ch] = alphaY * (bottom - top) + top;
                    }
                }
    }
}
