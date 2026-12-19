// Minimal, zero-copy FlatBuffers reader used by the generated TFLite schema
// accessors. The buffer must stay alive (and pinned / unmanaged) for as long as
// any accessor struct derived from it is used; LiteRT.Runtime guarantees this by
// keeping model bytes in unmanaged memory owned by the FlatBufferModel.
using System.Runtime.CompilerServices;
using System.Text;

namespace LiteRT.Schema.FlatBuffers;

/// <summary>Implemented by every generated table accessor.</summary>
public unsafe interface IFlatTable<TSelf> where TSelf : struct, IFlatTable<TSelf>
{
    static abstract TSelf Create(byte* bb, int pos);
    bool IsNull { get; }
}

/// <summary>A FlatBuffers table: base pointer + absolute table position.</summary>
public readonly unsafe struct Table
{
    private readonly byte* _bb;
    private readonly int _pos;

    static Table()
    {
        if (!BitConverter.IsLittleEndian)
            throw new PlatformNotSupportedException("LiteRT.Schema requires a little-endian platform.");
    }

    public Table(byte* bb, int pos)
    {
        _bb = bb;
        _pos = pos;
    }

    public bool IsNull => _bb == null;
    public int Position => _pos;
    public byte* BasePointer => _bb;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private int FieldOffset(int vtableOffset)
    {
        if (_bb == null) return 0;
        int vtable = _pos - Unsafe.ReadUnaligned<int>(_bb + _pos);
        int vtableSize = Unsafe.ReadUnaligned<ushort>(_bb + vtable);
        return vtableOffset < vtableSize ? Unsafe.ReadUnaligned<ushort>(_bb + vtable + vtableOffset) : 0;
    }

    public bool HasField(int vtableOffset) => FieldOffset(vtableOffset) != 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private T Get<T>(int vtableOffset, T defaultValue) where T : unmanaged
    {
        int o = FieldOffset(vtableOffset);
        return o != 0 ? Unsafe.ReadUnaligned<T>(_bb + _pos + o) : defaultValue;
    }

    public bool GetBool(int o, bool d) => Get<byte>(o, d ? (byte)1 : (byte)0) != 0;
    public sbyte GetSByte(int o, sbyte d) => Get(o, d);
    public byte GetByte(int o, byte d) => Get(o, d);
    public short GetInt16(int o, short d) => Get(o, d);
    public ushort GetUInt16(int o, ushort d) => Get(o, d);
    public int GetInt32(int o, int d) => Get(o, d);
    public uint GetUInt32(int o, uint d) => Get(o, d);
    public long GetInt64(int o, long d) => Get(o, d);
    public ulong GetUInt64(int o, ulong d) => Get(o, d);
    public float GetSingle(int o, float d) => Get(o, d);
    public double GetDouble(int o, double d) => Get(o, d);

    /// <summary>Follows a uoffset_t stored at absolute position <paramref name="at"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int Indirect(byte* bb, int at) => at + Unsafe.ReadUnaligned<int>(bb + at);

    public T GetTable<T>(int vtableOffset) where T : struct, IFlatTable<T>
    {
        int o = FieldOffset(vtableOffset);
        return o != 0 ? T.Create(_bb, Indirect(_bb, _pos + o)) : default;
    }

    /// <summary>Returns (absolute start of elements, element count) or (0,0) if absent.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private (int start, int length) Vector(int vtableOffset)
    {
        int o = FieldOffset(vtableOffset);
        if (o == 0) return (0, 0);
        int vec = Indirect(_bb, _pos + o);
        return (vec + 4, Unsafe.ReadUnaligned<int>(_bb + vec));
    }

    public ReadOnlySpan<T> GetScalarVector<T>(int vtableOffset) where T : unmanaged
    {
        var (start, len) = Vector(vtableOffset);
        return len == 0 ? default : new ReadOnlySpan<T>(_bb + start, len);
    }

    public TableVector<T> GetTableVector<T>(int vtableOffset) where T : struct, IFlatTable<T>
    {
        var (start, len) = Vector(vtableOffset);
        return new TableVector<T>(_bb, start, len);
    }

    public StringVector GetStringVector(int vtableOffset)
    {
        var (start, len) = Vector(vtableOffset);
        return new StringVector(_bb, start, len);
    }

    public ReadOnlySpan<byte> GetStringUtf8(int vtableOffset)
    {
        int o = FieldOffset(vtableOffset);
        if (o == 0) return default;
        return ReadString(_bb, Indirect(_bb, _pos + o));
    }

    public string? GetString(int vtableOffset)
    {
        int o = FieldOffset(vtableOffset);
        if (o == 0) return null;
        return Encoding.UTF8.GetString(ReadString(_bb, Indirect(_bb, _pos + o)));
    }

    internal static ReadOnlySpan<byte> ReadString(byte* bb, int str)
    {
        int len = Unsafe.ReadUnaligned<int>(bb + str);
        return new ReadOnlySpan<byte>(bb + str + 4, len);
    }
}

/// <summary>Vector of tables.</summary>
public readonly unsafe struct TableVector<T> where T : struct, IFlatTable<T>
{
    private readonly byte* _bb;
    private readonly int _start;
    public int Length { get; }

    internal TableVector(byte* bb, int start, int length)
    {
        _bb = bb;
        _start = start;
        Length = length;
    }

    public T this[int i]
    {
        get
        {
            if ((uint)i >= (uint)Length) throw new IndexOutOfRangeException();
            int at = _start + i * 4;
            return T.Create(_bb, Table.Indirect(_bb, at));
        }
    }

    public Enumerator GetEnumerator() => new(this);

    public struct Enumerator
    {
        private readonly TableVector<T> _v;
        private int _i;
        internal Enumerator(TableVector<T> v) { _v = v; _i = -1; }
        public bool MoveNext() => ++_i < _v.Length;
        public T Current => _v[_i];
    }
}

/// <summary>Vector of strings.</summary>
public readonly unsafe struct StringVector
{
    private readonly byte* _bb;
    private readonly int _start;
    public int Length { get; }

    internal StringVector(byte* bb, int start, int length)
    {
        _bb = bb;
        _start = start;
        Length = length;
    }

    public ReadOnlySpan<byte> GetUtf8(int i)
    {
        if ((uint)i >= (uint)Length) throw new IndexOutOfRangeException();
        return Table.ReadString(_bb, Table.Indirect(_bb, _start + i * 4));
    }

    public string this[int i] => Encoding.UTF8.GetString(GetUtf8(i));
}

/// <summary>Root access helpers.</summary>
public static unsafe class FlatBufferRoot
{
    public static T GetRoot<T>(byte* bb, int length) where T : struct, IFlatTable<T>
    {
        if (length < 8) throw new InvalidDataException("FlatBuffer too small.");
        return T.Create(bb, Table.Indirect(bb, 0));
    }

    public static bool HasIdentifier(ReadOnlySpan<byte> data, ReadOnlySpan<byte> ident) =>
        data.Length >= 8 && data.Slice(4, 4).SequenceEqual(ident);
}
