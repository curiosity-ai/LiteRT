// Port of tflite/kernels/internal/runtime_shape.h. Inline storage avoids allocations on
// the Invoke path (upstream keeps up to 6 dims inline; the port keeps 8).
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;

namespace LiteRT.Runtime.Kernels.Internal;

[InlineArray(RuntimeShape.MaxSmallSize)]
public struct ShapeDims
{
    private int _e0;
}

public struct RuntimeShape
{
    public const int MaxSmallSize = 8;
    private int _size;
    private ShapeDims _small;
    private int[]? _large;

    public RuntimeShape(int dimensionsCount)
    {
        _size = 0;
        Resize(dimensionsCount);
    }

    public RuntimeShape(int dimensionsCount, int value) : this(dimensionsCount)
    {
        for (int i = 0; i < dimensionsCount; i++) SetDim(i, value);
    }

    public RuntimeShape(ReadOnlySpan<int> dims) : this(dims.Length)
    {
        dims.CopyTo(DimsData);
    }

    public static RuntimeShape FromDims(params ReadOnlySpan<int> dims) => new(dims);

    public readonly int DimensionsCount => _size;

    public void Resize(int dimensionsCount)
    {
        _size = dimensionsCount;
        if (dimensionsCount > MaxSmallSize) _large = new int[dimensionsCount];
        else _large = null;
    }

    [UnscopedRef]
    public Span<int> DimsData => _large != null ? _large.AsSpan(0, _size) : ((Span<int>)_small)[.._size];

    [UnscopedRef]
    public readonly ReadOnlySpan<int> DimsDataReadOnly => _large != null ? _large.AsSpan(0, _size) : ((ReadOnlySpan<int>)_small)[.._size];

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public readonly int Dims(int i) => _large != null ? _large[i] : _small[i];

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void SetDim(int i, int value)
    {
        if (_large != null) _large[i] = value; else _small[i] = value;
    }

    public readonly long FlatSize
    {
        get
        {
            long n = 1;
            for (int i = 0; i < _size; i++) n *= Dims(i);
            return n;
        }
    }

    /// <summary>Port of <c>RuntimeShape::ExtendedShape</c>: left-pads with 1s.</summary>
    public static RuntimeShape ExtendedShape(int newShapeSize, in RuntimeShape shape)
    {
        if (shape.DimensionsCount > newShapeSize) throw new TfLiteException("ExtendedShape: shape has too many dimensions.");
        var r = new RuntimeShape(newShapeSize);
        int pad = newShapeSize - shape.DimensionsCount;
        for (int i = 0; i < pad; i++) r.SetDim(i, 1);
        for (int i = 0; i < shape.DimensionsCount; i++) r.SetDim(pad + i, shape.Dims(i));
        return r;
    }

    public readonly bool Equals(in RuntimeShape other) =>
        DimensionsCount == other.DimensionsCount && DimsDataReadOnly.SequenceEqual(other.DimsDataReadOnly);

    public readonly int[] ToArray() => DimsDataReadOnly.ToArray();

    public override readonly string ToString() => "[" + string.Join(",", ToArray()) + "]";
}

public static class ShapeUtil
{
    /// <summary>Port of <c>Offset(shape, i0, i1, i2, i3)</c> for 4-D shapes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int Offset(in RuntimeShape s, int i0, int i1, int i2, int i3) =>
        ((i0 * s.Dims(1) + i1) * s.Dims(2) + i2) * s.Dims(3) + i3;

    /// <summary>Port of <c>MatchingDim</c>.</summary>
    public static int MatchingDim(in RuntimeShape a, int ia, in RuntimeShape b, int ib)
    {
        if (a.Dims(ia) != b.Dims(ib)) throw new TfLiteException($"Dimension mismatch: {a.Dims(ia)} vs {b.Dims(ib)}");
        return a.Dims(ia);
    }

    /// <summary>Port of <c>MatchingFlatSize</c>.</summary>
    public static int MatchingFlatSize(in RuntimeShape a, in RuntimeShape b)
    {
        long fa = a.FlatSize;
        if (fa != b.FlatSize) throw new TfLiteException("Flat size mismatch.");
        return checked((int)fa);
    }

    /// <summary>Port of <c>FlatSizeSkipDim</c>.</summary>
    public static int FlatSizeSkipDim(in RuntimeShape s, int skipDim)
    {
        long n = 1;
        for (int i = 0; i < s.DimensionsCount; i++) if (i != skipDim) n *= s.Dims(i);
        return checked((int)n);
    }

    /// <summary>Port of <c>MatchingFlatSizeSkipDim</c>.</summary>
    public static int MatchingFlatSizeSkipDim(in RuntimeShape a, int skipDim, in RuntimeShape b)
    {
        for (int i = 0; i < a.DimensionsCount; i++)
            if (i != skipDim && a.Dims(i) != b.Dims(i)) throw new TfLiteException("Shape mismatch.");
        return FlatSizeSkipDim(a, skipDim);
    }
}
