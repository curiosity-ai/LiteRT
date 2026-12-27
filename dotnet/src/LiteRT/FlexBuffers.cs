// Port of the parts of flatbuffers/flexbuffers.h (third-party FlatBuffers) that litert/runtime/magic_number_utils.cc
// uses on composite attributes: VerifyBuffer (bounds only), GetRoot, Reference::IsMap / AsMap, Map::Keys / Values,
// Reference::IsIntOrUint / AsInt64 / MutateInt, and String keys.
// Port note: the reader works on unmanaged memory (the model's flatbuffer) and checks every access against the buffer
// instead of running flexbuffers' verifier first; a malformed buffer throws FormatException.
using System.Buffers.Binary;

namespace LiteRT;

internal static unsafe class FlexBuffers
{
    // flexbuffers::Type.
    internal const int FbtNull = 0, FbtInt = 1, FbtUInt = 2, FbtFloat = 3, FbtKey = 4, FbtString = 5,
        FbtIndirectInt = 6, FbtIndirectUInt = 7, FbtIndirectFloat = 8, FbtMap = 9, FbtVector = 10;

    /// <summary>flexbuffers::Reference: a value at <see cref="Data"/>, read with the width of its parent
    /// (<see cref="ParentWidth"/>), and the width its own data was written with (<see cref="ByteWidth"/>).</summary>
    internal readonly struct Reference(byte* buffer, int length, int data, int parentWidth, int byteWidth, int type)
    {
        private readonly byte* _buffer = buffer;
        private readonly int _length = length;
        public int Data { get; } = data;
        public int ParentWidth { get; } = parentWidth;
        public int ByteWidth { get; } = byteWidth;
        public int Type { get; } = type;

        public bool IsMap => Type == FbtMap;
        public bool IsIntOrUint => Type is FbtInt or FbtIndirectInt or FbtUInt or FbtIndirectUInt;

        /// <summary>flexbuffers::Reference::AsInt64 for the int types.</summary>
        public long AsInt64() => Type switch
        {
            FbtInt => ReadInt64(_buffer, _length, Data, ParentWidth),
            FbtIndirectInt => ReadInt64(_buffer, _length, Indirect(), ByteWidth),
            FbtUInt => (long)ReadUInt64(_buffer, _length, Data, ParentWidth),
            FbtIndirectUInt => (long)ReadUInt64(_buffer, _length, Indirect(), ByteWidth),
            _ => 0,
        };

        /// <summary>flexbuffers::Reference::MutateInt: writes <paramref name="value"/> in place if it fits the width
        /// it was written with.</summary>
        public bool MutateInt(long value) => Type switch
        {
            FbtInt => Mutate(Data, (ulong)value, ParentWidth, WidthI(value)),
            FbtIndirectInt => Mutate(Indirect(), (ulong)value, ByteWidth, WidthI(value)),
            FbtUInt => Mutate(Data, (ulong)value, ParentWidth, WidthU((ulong)value)),
            FbtIndirectUInt => Mutate(Indirect(), (ulong)value, ByteWidth, WidthU((ulong)value)),
            _ => false,
        };

        private bool Mutate(int at, ulong value, int byteWidth, int valueWidth)
        {
            if (valueWidth > byteWidth) return false;
            Check(_length, at, byteWidth);
            for (int i = 0; i < byteWidth; i++) _buffer[at + i] = (byte)(value >> (8 * i));
            return true;
        }

        /// <summary>The position an offset value points to (flexbuffers::Indirect).</summary>
        public int Indirect() => checked(Data - (int)ReadUInt64(_buffer, _length, Data, ParentWidth));

        /// <summary>flexbuffers::Reference::AsKey / AsString of a key: the null-terminated string it points to.</summary>
        public string AsKeyString()
        {
            int at = Indirect(), end = at;
            while (true)
            {
                Check(_length, end, 1);
                if (_buffer[end] == 0) break;
                end++;
            }
            return System.Text.Encoding.UTF8.GetString(_buffer + at, end - at);
        }
    }

    // WidthI / WidthU: the bytes a value needs.
    private static int WidthU(ulong u) => (u & ~0xFFUL) == 0 ? 1 : (u & ~0xFFFFUL) == 0 ? 2 : (u & ~0xFFFFFFFFUL) == 0 ? 4 : 8;

    private static int WidthI(long i) => WidthU((ulong)((i << 1) ^ (i >> 63)));

    private static void Check(int length, long at, int size)
    {
        if (at < 0 || size < 0 || at + size > length) throw new FormatException("FlexBuffer access out of bounds.");
    }

    private static ulong ReadUInt64(byte* buffer, int length, int at, int width)
    {
        Check(length, at, width);
        var s = new ReadOnlySpan<byte>(buffer + at, width);
        return width switch
        {
            1 => s[0],
            2 => BinaryPrimitives.ReadUInt16LittleEndian(s),
            4 => BinaryPrimitives.ReadUInt32LittleEndian(s),
            8 => BinaryPrimitives.ReadUInt64LittleEndian(s),
            _ => throw new FormatException("Invalid FlexBuffer width."),
        };
    }

    private static long ReadInt64(byte* buffer, int length, int at, int width)
    {
        Check(length, at, width);
        var s = new ReadOnlySpan<byte>(buffer + at, width);
        return width switch
        {
            1 => (sbyte)s[0],
            2 => BinaryPrimitives.ReadInt16LittleEndian(s),
            4 => BinaryPrimitives.ReadInt32LittleEndian(s),
            8 => BinaryPrimitives.ReadInt64LittleEndian(s),
            _ => throw new FormatException("Invalid FlexBuffer width."),
        };
    }

    private static Reference Element(byte* buffer, int length, int data, int width, byte packedType) =>
        new(buffer, length, data, width, 1 << (packedType & 3), packedType >> 2);

    /// <summary>flexbuffers::GetRoot.</summary>
    public static Reference GetRoot(byte* buffer, int length)
    {
        if (length < 3) throw new FormatException("FlexBuffer too small.");
        int byteWidth = buffer[length - 1];
        byte packedType = buffer[length - 2];
        if (byteWidth is not (1 or 2 or 4 or 8)) throw new FormatException("Invalid FlexBuffer root width.");
        return Element(buffer, length, length - 2 - byteWidth, byteWidth, packedType);
    }

    /// <summary>flexbuffers::Map: Keys() and Values() of a map reference, read by position.</summary>
    public static (Reference[] Keys, Reference[] Values) GetMapEntries(byte* buffer, int length, Reference map)
    {
        if (!map.IsMap) throw new FormatException("Not a FlexBuffer map.");
        int data = map.Indirect(), width = map.ByteWidth;
        long size = (long)ReadUInt64(buffer, length, data - width, width);
        if (size < 0 || size > length) throw new FormatException("Invalid FlexBuffer map size.");
        // The keys vector: its offset and byte width precede the map's size.
        int keysOffsetAt = data - 3 * width;
        int keysData = checked(keysOffsetAt - (int)ReadUInt64(buffer, length, keysOffsetAt, width));
        int keysWidth = (int)ReadUInt64(buffer, length, data - 2 * width, width);
        if (keysWidth is not (1 or 2 or 4 or 8)) throw new FormatException("Invalid FlexBuffer key width.");
        long keysSize = (long)ReadUInt64(buffer, length, keysData - keysWidth, keysWidth);
        var keys = new Reference[keysSize];
        for (int i = 0; i < keysSize; i++)
        {
            int at = checked(keysData + i * keysWidth);
            Check(length, at, keysWidth);
            keys[i] = new Reference(buffer, length, at, keysWidth, 1, FbtKey);
        }
        var values = new Reference[size];
        int types = checked(data + (int)size * width);
        Check(length, types, (int)size);
        for (int i = 0; i < size; i++)
        {
            int at = data + i * width;
            Check(length, at, width);
            values[i] = Element(buffer, length, at, width, buffer[types + i]);
        }
        return (keys, values);
    }
}
