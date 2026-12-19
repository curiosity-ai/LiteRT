// Port of tflite/experimental/resource/static_hashtable.{h,cc}, lookup_interfaces.h and lookup_util.h.
using LiteRT.Runtime.Kernels;

namespace LiteRT.Runtime.Resource;

/// <summary>
/// Port of <c>resource::internal::StaticHashtable</c> for the two supported key / value pairs:
/// int64 → string and string → int64. Imported once (later imports are ignored), then read-only.
/// </summary>
public sealed unsafe class StaticHashtable
{
    private readonly Dictionary<long, byte[]>? _intToString;
    private readonly Dictionary<string, long>? _stringToInt;

    public TfLiteType KeyType { get; }
    public TfLiteType ValueType { get; }
    public bool IsInitialized { get; private set; }

    private StaticHashtable(TfLiteType key, TfLiteType value)
    {
        KeyType = key;
        ValueType = value;
        if (key == TfLiteType.Int64) _intToString = [];
        else _stringToInt = new(StringComparer.Ordinal);
    }

    /// <summary>Port of <c>CreateStaticHashtable</c>: null for unsupported type pairs.</summary>
    public static StaticHashtable? Create(TfLiteType key, TfLiteType value) =>
        (key, value) is (TfLiteType.Int64, TfLiteType.String) or (TfLiteType.String, TfLiteType.Int64)
            ? new StaticHashtable(key, value) : null;

    public int Size => _intToString?.Count ?? _stringToInt!.Count;

    // Port note: string keys are held as Latin-1 strings (one char per byte), so they compare and
    // hash byte-for-byte like std::string.
    private static string Key(ReadOnlySpan<byte> bytes) => System.Text.Encoding.Latin1.GetString(bytes);

    private static long MatchingFlatSize(TfLiteTensor a, TfLiteTensor b)
    {
        KernelUtil.EnsureMsg(a.Dims.AsSpan().SequenceEqual(b.Dims), "hashtable keys and values must have the same shape");
        return a.NumElements;
    }

    public void CheckKeyAndValueTypes(TfLiteTensor keys, TfLiteTensor values)
    {
        KernelUtil.EnsureTypesEq(keys.Type, KeyType);
        KernelUtil.EnsureTypesEq(values.Type, ValueType);
    }

    /// <summary>Port of <c>StaticHashtable::Import</c> (std::unordered_map::insert keeps the first value of a duplicate key).</summary>
    public TfLiteStatus Import(TfLiteTensor keys, TfLiteTensor values)
    {
        if (IsInitialized) return TfLiteStatus.Ok;
        long size = MatchingFlatSize(keys, values);
        for (int i = 0; i < size; i++)
        {
            if (_intToString != null) _intToString.TryAdd(((long*)keys.Data)[i], StringUtil.GetString(values, i).ToArray());
            else _stringToInt!.TryAdd(Key(StringUtil.GetString(keys, i)), ((long*)values.Data)[i]);
        }
        IsInitialized = true;
        return TfLiteStatus.Ok;
    }

    /// <summary>Port of <c>StaticHashtable::Lookup</c>: missing keys get the first default value.</summary>
    public TfLiteStatus Lookup(TfLiteTensor keys, TfLiteTensor values, TfLiteTensor defaultValue)
    {
        KernelUtil.EnsureMsg(IsInitialized, "hashtable need to be initialized before using");
        long size = MatchingFlatSize(keys, values);
        if (_intToString != null)
        {
            var buf = new DynamicBuffer();
            var dflt = StringUtil.GetString(defaultValue, 0);
            for (int i = 0; i < size; i++)
                buf.AddString(_intToString.TryGetValue(((long*)keys.Data)[i], out var v) ? v : dflt);
            buf.WriteToTensor(values, null);
        }
        else
        {
            long dflt = *(long*)defaultValue.Data;
            long* o = (long*)values.Data;
            for (int i = 0; i < size; i++)
                o[i] = _stringToInt!.TryGetValue(Key(StringUtil.GetString(keys, i)), out long v) ? v : dflt;
        }
        return TfLiteStatus.Ok;
    }
}
