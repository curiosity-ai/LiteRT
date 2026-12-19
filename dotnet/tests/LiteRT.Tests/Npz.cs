// Minimal reader for numpy .npy / .npz files (as written by numpy.savez).
using System.IO.Compression;
using System.Text;
using System.Text.RegularExpressions;

namespace LiteRT.Tests;

public sealed record NpyArray(string Dtype, int[] Shape, byte[] Data)
{
    public int ElementSize => int.Parse(Dtype[2..]);
    public char Kind => Dtype[1];
    public long Count => Shape.Aggregate(1L, (a, b) => a * b);

    /// <summary>Fixed-width byte strings ('S' dtype) with numpy's NUL padding removed.</summary>
    public byte[][] Strings()
    {
        int w = ElementSize;
        var r = new byte[Count][];
        for (long i = 0; i < Count; i++)
        {
            var s = Data.AsSpan((int)(i * w), w);
            int len = s.IndexOf((byte)0);
            r[i] = (len < 0 ? s : s[..len]).ToArray();
        }
        return r;
    }

    public float[] AsFloat() => Kind == 'f' && ElementSize == 4 ? Cast<float>() : throw new InvalidOperationException(Dtype);

    public T[] Cast<T>() where T : unmanaged
    {
        var r = new T[Count];
        Buffer.BlockCopy(Data, 0, r, 0, Data.Length);
        return r;
    }

    public double[] AsDouble()
    {
        var r = new double[Count];
        for (long i = 0; i < Count; i++) r[i] = Get(i);
        return r;
    }

    public double Get(long i)
    {
        int s = ElementSize;
        var span = Data.AsSpan((int)(i * s), s);
        return (Kind, s) switch
        {
            ('f', 4) => BitConverter.ToSingle(span),
            ('f', 8) => BitConverter.ToDouble(span),
            ('f', 2) => (double)BitConverter.ToHalf(span),
            ('i', 1) => (sbyte)span[0],
            ('u', 1) => span[0],
            ('b', 1) => span[0],
            ('i', 2) => BitConverter.ToInt16(span),
            ('u', 2) => BitConverter.ToUInt16(span),
            ('i', 4) => BitConverter.ToInt32(span),
            ('u', 4) => BitConverter.ToUInt32(span),
            ('i', 8) => BitConverter.ToInt64(span),
            ('u', 8) => BitConverter.ToUInt64(span),
            _ => throw new NotSupportedException(Dtype),
        };
    }
}

public static partial class Npz
{
    public static Dictionary<string, NpyArray> Load(string path)
    {
        var result = new Dictionary<string, NpyArray>();
        using var zip = ZipFile.OpenRead(path);
        foreach (var entry in zip.Entries)
        {
            using var s = entry.Open();
            using var ms = new MemoryStream();
            s.CopyTo(ms);
            result[Path.GetFileNameWithoutExtension(entry.Name)] = ParseNpy(ms.ToArray());
        }
        return result;
    }

    public static NpyArray ParseNpy(byte[] bytes)
    {
        if (bytes[0] != 0x93 || Encoding.ASCII.GetString(bytes, 1, 5) != "NUMPY") throw new InvalidDataException("not npy");
        int major = bytes[6];
        int headerLen, offset;
        if (major == 1) { headerLen = BitConverter.ToUInt16(bytes, 8); offset = 10; }
        else { headerLen = (int)BitConverter.ToUInt32(bytes, 8); offset = 12; }
        string header = Encoding.ASCII.GetString(bytes, offset, headerLen);
        string descr = DescrRe().Match(header).Groups[1].Value;
        if (descr[0] == '|') descr = "<" + descr[1..];
        if (descr == "<b1") descr = "<b1";
        if (header.Contains("'fortran_order': True")) throw new NotSupportedException("fortran order");
        string shapeStr = ShapeRe().Match(header).Groups[1].Value;
        int[] shape = shapeStr.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(int.Parse).ToArray();
        int dataStart = offset + headerLen;
        return new NpyArray(descr, shape, bytes[dataStart..]);
    }

    [GeneratedRegex(@"'descr':\s*'([^']+)'")]
    private static partial Regex DescrRe();

    [GeneratedRegex(@"'shape':\s*\(([^)]*)\)")]
    private static partial Regex ShapeRe();
}
