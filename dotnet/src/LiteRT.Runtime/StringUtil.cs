// Port of tflite/string_util.h / string_util.cc and tflite/converter/utils/string_utils.{h,cc}.
//
// String tensor layout (native endian, like upstream):
//   int32 num_strings, int32 offset[num_strings + 1], bytes...
// where offset[i] is the byte offset of string i from the start of the buffer and
// offset[num_strings] is the total buffer size.
using System.Runtime.InteropServices;

namespace LiteRT.Runtime;

public static unsafe class StringUtil
{
    /// <summary>Port of <c>GetStringCount</c>.</summary>
    public static int GetStringCount(TfLiteTensor tensor) => tensor.Data == null ? 0 : *(int*)tensor.Data;

    /// <summary>Port of <c>GetString</c>: the bytes of string <paramref name="index"/>.</summary>
    public static ReadOnlySpan<byte> GetString(TfLiteTensor tensor, int index)
    {
        int* offset = (int*)tensor.Data + (index + 1);
        return new ReadOnlySpan<byte>(tensor.Data + offset[0], offset[1] - offset[0]);
    }

    /// <summary>Reads every string of a string tensor (convenience for callers; allocates).</summary>
    public static byte[][] ReadStrings(TfLiteTensor tensor)
    {
        int n = GetStringCount(tensor);
        var r = new byte[n][];
        for (int i = 0; i < n; i++) r[i] = GetString(tensor, i).ToArray();
        return r;
    }

    /// <summary>
    /// Fills a string tensor (what the Python <c>set_tensor</c> does for string inputs):
    /// the tensor becomes dynamic with <paramref name="shape"/> (default: keep its shape).
    /// </summary>
    public static void WriteStrings(TfLiteTensor tensor, IEnumerable<byte[]> strings, int[]? shape = null)
    {
        var buf = new DynamicBuffer();
        foreach (var s in strings) buf.AddString(s);
        buf.WriteToTensor(tensor, shape);
    }

    /// <summary>UTF-8 convenience overload of <see cref="WriteStrings(TfLiteTensor, IEnumerable{byte[]}, int[])"/>.</summary>
    public static void WriteStrings(TfLiteTensor tensor, IEnumerable<string> strings, int[]? shape = null) =>
        WriteStrings(tensor, strings.Select(System.Text.Encoding.UTF8.GetBytes), shape);
}

/// <summary>
/// Port of <c>DynamicBuffer</c> / <c>SimpleDynamicBuffer</c>: accumulates strings, then writes them to a
/// string tensor in the layout above. Reusable: <see cref="Clear"/> keeps the capacity.
/// </summary>
public sealed unsafe class DynamicBuffer
{
    /// <summary>Upstream caps the concatenated contents at 32-bit length (kDefaultMaxLength).</summary>
    public const long DefaultMaxLength = int.MaxValue;

    private byte[] _data = new byte[64];
    private int _size;
    private readonly List<int> _offset = [0];
    private readonly long _maxLength;

    public DynamicBuffer(long maxLength = DefaultMaxLength) => _maxLength = maxLength;

    public int Count => _offset.Count - 1;

    public void Clear()
    {
        _size = 0;
        _offset.Clear();
        _offset.Add(0);
    }

    /// <summary>Port of <c>AddString</c>; false if the buffer would exceed the maximum length.</summary>
    public bool AddString(ReadOnlySpan<byte> str)
    {
        if (str.Length > _maxLength || _size >= _maxLength - str.Length) return false;
        EnsureCapacity(_size + str.Length);
        str.CopyTo(_data.AsSpan(_size));
        _size += str.Length;
        _offset.Add(_size);
        return true;
    }

    /// <summary>Port of <c>AddJoinedString</c>: adds one string made of <paramref name="strings"/> joined by the separator.</summary>
    public void AddJoinedString(IReadOnlyList<byte[]> strings, ReadOnlySpan<byte> separator)
    {
        int total = (strings.Count - 1) * separator.Length;
        foreach (var s in strings) total += s.Length;
        EnsureCapacity(_size + total);
        int p = _size;
        for (int i = 0; i < strings.Count; i++)
        {
            if (i != 0) { separator.CopyTo(_data.AsSpan(p)); p += separator.Length; }
            strings[i].CopyTo(_data.AsSpan(p));
            p += strings[i].Length;
        }
        _size += total;
        _offset.Add(_size);
    }

    private void EnsureCapacity(int n)
    {
        if (n <= _data.Length) return;
        Array.Resize(ref _data, Math.Max(n, _data.Length * 2));
    }

    /// <summary>Bytes <see cref="WriteToTensor"/> needs: contents + header.</summary>
    public long RequiredBytes => _size + sizeof(int) * (Count + 2L);

    /// <summary>Port of <c>WriteToBuffer</c> into caller memory of <see cref="RequiredBytes"/> bytes.</summary>
    public void WriteToBuffer(byte* buffer)
    {
        int numStrings = Count;
        *(int*)buffer = numStrings;
        int start = sizeof(int) * (numStrings + 2);
        for (int i = 0; i < _offset.Count; i++) ((int*)buffer)[i + 1] = start + _offset[i];
        if (_size > 0) Marshal.Copy(_data, 0, (nint)(buffer + start), _size);
    }

    /// <summary>
    /// Port of <c>WriteToTensor</c>: the tensor becomes a dynamic tensor holding the strings, with
    /// <paramref name="newShape"/> (null keeps the current shape), like <c>TfLiteTensorReset</c>.
    /// </summary>
    public void WriteToTensor(TfLiteTensor tensor, int[]? newShape)
    {
        long bytes = RequiredBytes;
        if (tensor.AllocationType != TfLiteAllocationType.Dynamic)
        {
            tensor.FreeData();
            tensor.AllocationType = TfLiteAllocationType.Dynamic;
            tensor.Data = null;
        }
        tensor.Realloc(bytes);
        WriteToBuffer(tensor.Data);
        tensor.Bytes = bytes;
        if (newShape != null) tensor.Dims = newShape;
    }

    /// <summary>Port of <c>WriteToTensorAsVector</c>: shape {num_strings}.</summary>
    public void WriteToTensorAsVector(TfLiteTensor tensor) => WriteToTensor(tensor, [Count]);
}
