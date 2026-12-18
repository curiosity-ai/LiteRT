// Port of tflite/kernels/padding.h.
namespace LiteRT.Runtime.Kernels.Internal;

public static class PaddingUtil
{
    public static long ComputeEffectiveFilterSize(int filterSize, int dilationRate) =>
        ((long)filterSize - 1) * dilationRate + 1;

    private static bool Narrow(long v, out int result)
    {
        result = (int)v;
        return v is >= int.MinValue and <= int.MaxValue;
    }

    public static bool ComputeOutSizeChecked(TfLitePadding padding, int imageSize, int filterSize, int stride, int dilationRate, out int outSize)
    {
        outSize = 0;
        if ((padding != TfLitePadding.Same && padding != TfLitePadding.Valid) || imageSize < 0 || filterSize <= 0 || stride <= 0 || dilationRate <= 0)
            return false;
        long eff = ComputeEffectiveFilterSize(filterSize, dilationRate);
        long value = padding == TfLitePadding.Same
            ? ((long)imageSize + stride - 1) / stride
            : ((long)imageSize + stride - eff) / stride;
        if (value < 0) return false;
        return Narrow(value, out outSize);
    }

    public static int ComputeOutSize(TfLitePadding padding, int imageSize, int filterSize, int stride, int dilationRate = 1) =>
        ComputeOutSizeChecked(padding, imageSize, filterSize, stride, dilationRate, out int o) ? o : 0;

    public static bool ComputePaddingWithOffsetChecked(int stride, int dilationRate, int inSize, int filterSize, int outSize, out int offset, out int padding)
    {
        offset = 0;
        padding = 0;
        if (inSize < 0 || filterSize <= 0 || outSize < 0 || stride <= 0 || dilationRate <= 0) return false;
        long eff = ComputeEffectiveFilterSize(filterSize, dilationRate);
        long total = ((long)outSize - 1) * stride + eff - inSize;
        total = total > 0 ? total : 0;
        offset = (int)(total % 2);
        return Narrow(total / 2, out padding);
    }

    public static int ComputePadding(int stride, int dilationRate, int inSize, int filterSize, int outSize) =>
        ComputePaddingWithOffsetChecked(stride, dilationRate, inSize, filterSize, outSize, out _, out int p) ? p : 0;

    /// <summary>Port of <c>ComputePaddingHeightWidth</c>.</summary>
    public static TfLitePaddingValues ComputePaddingHeightWidth(int strideHeight, int strideWidth, int dilationRateHeight,
        int dilationRateWidth, int inHeight, int inWidth, int filterHeight, int filterWidth, TfLitePadding padding,
        out int outHeight, out int outWidth)
    {
        var pv = new TfLitePaddingValues();
        outHeight = 0;
        outWidth = 0;
        if (!ComputeOutSizeChecked(padding, inWidth, filterWidth, strideWidth, dilationRateWidth, out outWidth)) { outWidth = 0; return pv; }
        if (!ComputeOutSizeChecked(padding, inHeight, filterHeight, strideHeight, dilationRateHeight, out outHeight)) { outHeight = 0; return pv; }
        if (!ComputePaddingWithOffsetChecked(strideHeight, dilationRateHeight, inHeight, filterHeight, outHeight, out int off, out pv.Height)) return pv;
        pv.HeightOffset = off;
        if (!ComputePaddingWithOffsetChecked(strideWidth, dilationRateWidth, inWidth, filterWidth, outWidth, out off, out pv.Width)) return pv;
        pv.WidthOffset = off;
        return pv;
    }
}
