// Ports of tensor_utils::UnpackPackedIntToInt8 (tflite/kernels/internal/portable_tensor_utils.cc) and the
// blockwise quantization helpers of tflite/kernels/dequantize.h (GetBlockwiseQuantizationV2,
// ValidateBlockwiseQuantizationV2, ReadBlockwiseParamsAsFloat, GetBlockwiseParamsStrides).
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Internal;

public static unsafe class PackedInt
{
    /// <summary>Unpacks <paramref name="n"/> 4-bit or 2-bit values (low bits first) into int8.</summary>
    public static void Unpack(sbyte* src, long n, int bitWidth, sbyte* dst, bool unsigned = false)
    {
        if (bitWidth == 4)
        {
            long pairs = n / 2;
            if (unsigned)
                for (long i = 0; i < pairs; i++)
                {
                    int b = (byte)src[i];
                    dst[2 * i] = (sbyte)(b & 0x0F);
                    dst[2 * i + 1] = (sbyte)(b >> 4);
                }
            else
                for (long i = 0; i < pairs; i++)
                {
                    int b = src[i];
                    dst[2 * i] = (sbyte)((sbyte)(b << 4) >> 4);
                    dst[2 * i + 1] = (sbyte)(b >> 4);
                }
            if ((n & 1) != 0)
            {
                int b = src[n / 2];
                dst[n - 1] = unsigned ? (sbyte)(b & 0x0F) : (sbyte)((sbyte)(b << 4) >> 4);
            }
        }
        else if (bitWidth == 2)
        {
            long quads = n / 4;
            for (long i = 0; i < quads; i++)
            {
                int b = src[i];
                for (int j = 0; j < 4; j++)
                    dst[4 * i + j] = unsigned ? (sbyte)((b >> (2 * j)) & 3) : (sbyte)((sbyte)(b << (6 - 2 * j)) >> 6);
            }
            long rem = n % 4;
            if (rem != 0)
            {
                int b = src[quads];
                for (long j = 0; j < rem; j++)
                    dst[4 * quads + j] = unsigned ? (sbyte)((b >> (int)(2 * j)) & 3) : (sbyte)((sbyte)(b << (int)(6 - 2 * j)) >> 6);
            }
        }
        else throw new TfLiteException($"Unsupported packed bit width {bitWidth}.");
    }

    /// <summary>Element <paramref name="i"/> of a packed int4 / uint4 / int2 buffer (dequantize.h GetBlockwiseQuantizedValue).</summary>
    public static int Get(byte* data, TfLiteType type, long i) => type switch
    {
        TfLiteType.Int2 => (sbyte)(byte)(data[i >> 2] << (6 - (int)(i & 3) * 2)) >> 6,
        TfLiteType.Int4 => (sbyte)(byte)(data[i >> 1] << (4 - (int)(i & 1) * 4)) >> 4,
        TfLiteType.UInt4 => (data[i >> 1] >> ((int)(i & 1) * 4)) & 0x0F,
        _ => throw new TfLiteException($"{type.GetName()} is not a packed type."),
    };

    /// <summary>ORs element <paramref name="i"/> into a zero-initialized packed buffer (PackInt8IntoDenseInt).</summary>
    public static void OrInto(byte* data, TfLiteType type, long i, int v)
    {
        if (type == TfLiteType.Int2) data[i >> 2] |= (byte)((v & 3) << ((int)(i & 3) * 2));
        else data[i >> 1] |= (byte)((v & 0x0F) << ((int)(i & 1) * 4));
    }

    public static bool IsPacked(TfLiteType t) => t is TfLiteType.Int4 or TfLiteType.UInt4 or TfLiteType.Int2;
    public static int BitWidth(TfLiteType t) => t == TfLiteType.Int2 ? 2 : 4;

    /// <summary>Unpacks a packed tensor into <paramref name="dst"/> (NumElements bytes).</summary>
    public static void Unpack(TfLiteTensor t, sbyte* dst) =>
        Unpack((sbyte*)t.Data, t.NumElements, BitWidth(t.Type), dst, t.Type == TfLiteType.UInt4);

    // ------------------------------------------------------------ blockwise V2 (dequantize.h)

    public static void ValidateBlockwiseV2(TfLiteContext c, TfLiteTensor input, TfLiteBlockwiseQuantizationV2? p)
    {
        Ensure(p != null);
        int rank = input.Dims.Length;
        EnsureEq(p!.BlockShape.Length, rank);
        for (int d = 0; d < rank; d++) Ensure(p.BlockShape[d] > 0);
        void Check(int index, bool isScale)
        {
            Ensure(index >= 0 && index < c.TensorsSize);
            var t = c.GetTensor(index);
            if (isScale) Ensure(t.Type is TfLiteType.Float32 or TfLiteType.Float16 or TfLiteType.BFloat16);
            else Ensure(t.Type is TfLiteType.Float32 or TfLiteType.Int32 or TfLiteType.Int16 or TfLiteType.Int8);
            EnsureEq(t.Dims.Length, rank);
            for (int d = 0; d < rank; d++)
            {
                int dim = input.Dims[d];
                Ensure(dim >= 0);
                int block = p.BlockShape[d];
                int numBlocks = dim == 0 ? 0 : 1 + (dim - 1) / block;
                int extent = t.Dims[d];
                Ensure(extent == 1 || extent == numBlocks);
            }
        }
        Check(p.Scale, true);
        if (p.ZeroPoint != TfLiteConstants.OptionalTensor) Check(p.ZeroPoint, false);
    }

    public static void ValidateBlockwiseV2Buffers(TfLiteContext c, TfLiteTensor input, TfLiteBlockwiseQuantizationV2 p)
    {
        static void Check(TfLiteTensor t, bool constant)
        {
            if (constant) Ensure(IsConstantOrPersistentTensor(t));
            long need = Subgraph.BytesRequired(t.Type, t.Dims);
            Ensure(t.Bytes >= need);
            if (need > 0) Ensure(t.Data != null);
        }
        Check(c.GetTensor(p.Scale), true);
        if (p.ZeroPoint != TfLiteConstants.OptionalTensor) Check(c.GetTensor(p.ZeroPoint), true);
        Check(input, false);
    }

    /// <summary>Element <paramref name="i"/> of a blockwise scale / zero-point tensor as a float.</summary>
    public static float ParamAsFloat(TfLiteTensor t, long i) => t.Type switch
    {
        TfLiteType.Float32 => ((float*)t.Data)[i],
        TfLiteType.Float16 => (float)((Half*)t.Data)[i],
        TfLiteType.BFloat16 => BitConverter.Int32BitsToSingle(((ushort*)t.Data)[i] << 16),
        TfLiteType.Int32 => ((int*)t.Data)[i],
        TfLiteType.Int16 => ((short*)t.Data)[i],
        TfLiteType.Int8 => ((sbyte*)t.Data)[i],
        _ => 0f,
    };

    public static float[] ReadParamsAsFloat(TfLiteTensor t)
    {
        var v = new float[t.NumElements];
        for (long i = 0; i < v.Length; i++) v[i] = ParamAsFloat(t, i);
        return v;
    }

    /// <summary>Strides of a parameter tensor in units of blocks (0 on broadcast dims; all 0 when null).</summary>
    public static long[] ParamsStrides(TfLiteTensor? t, int rank)
    {
        var s = new long[rank];
        if (t == null) return s;
        long stride = 1;
        for (int d = rank - 1; d >= 0; d--)
        {
            int extent = t.Dims[d];
            s[d] = extent == 1 ? 0 : stride;
            stride *= extent;
        }
        return s;
    }
}
