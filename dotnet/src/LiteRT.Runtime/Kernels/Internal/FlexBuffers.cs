// Minimal reader for FlexBuffers (flatbuffers/flexbuffers.h), the format of custom op options
// (Operator.custom_options with CustomOptionsFormat.FLEXBUFFERS). Supports what kernels read:
// GetRoot(...).AsMap()[key] with AsInt32 / AsInt64 / AsFloat / AsBool / AsString / AsIntVector / IsNull.
using System.Buffers.Binary;
using System.Text;

namespace LiteRT.Runtime.Kernels.Internal;

public static class FlexBuffers
{
    public enum Type
    {
        Null = 0, Int = 1, UInt = 2, Float = 3, Key = 4, String = 5, IndirectInt = 6, IndirectUInt = 7, IndirectFloat = 8,
        Map = 9, Vector = 10, VectorInt = 11, VectorUInt = 12, VectorFloat = 13, VectorKey = 14, Blob = 25, Bool = 26,
        VectorBool = 36,
    }

    private static ulong ReadUInt(ReadOnlySpan<byte> b, int pos, int width) => width switch
    {
        1 => b[pos],
        2 => BinaryPrimitives.ReadUInt16LittleEndian(b[pos..]),
        4 => BinaryPrimitives.ReadUInt32LittleEndian(b[pos..]),
        _ => BinaryPrimitives.ReadUInt64LittleEndian(b[pos..]),
    };

    private static long ReadInt(ReadOnlySpan<byte> b, int pos, int width) => width switch
    {
        1 => (sbyte)b[pos],
        2 => BinaryPrimitives.ReadInt16LittleEndian(b[pos..]),
        4 => BinaryPrimitives.ReadInt32LittleEndian(b[pos..]),
        _ => BinaryPrimitives.ReadInt64LittleEndian(b[pos..]),
    };

    private static double ReadFloat(ReadOnlySpan<byte> b, int pos, int width) => width switch
    {
        4 => BinaryPrimitives.ReadSingleLittleEndian(b[pos..]),
        8 => BinaryPrimitives.ReadDoubleLittleEndian(b[pos..]),
        _ => throw new TfLiteException($"Unsupported FlexBuffers float width {width}."),
    };

    private static int Indirect(ReadOnlySpan<byte> b, int pos, int width) => pos - (int)ReadUInt(b, pos, width);

    /// <summary>A value: position, width of the slot holding it (parent width) and packed type.</summary>
    public readonly struct Reference(byte[] buffer, int pos, int parentWidth, byte packedType)
    {
        private readonly byte[] _b = buffer;
        public Type Type => (Type)(packedType >> 2);
        private int ByteWidth => 1 << (packedType & 3);
        public bool IsNull => _b == null || Type == Type.Null;

        public long AsInt64() => IsNull ? 0 : Type switch
        {
            Type.Int => ReadInt(_b, pos, parentWidth),
            Type.UInt or Type.Bool => (long)ReadUInt(_b, pos, parentWidth),
            Type.IndirectInt => ReadInt(_b, Indirect(_b, pos, parentWidth), ByteWidth),
            Type.IndirectUInt => (long)ReadUInt(_b, Indirect(_b, pos, parentWidth), ByteWidth),
            Type.Float => (long)ReadFloat(_b, pos, parentWidth),
            Type.IndirectFloat => (long)ReadFloat(_b, Indirect(_b, pos, parentWidth), ByteWidth),
            _ => 0,
        };

        public int AsInt32() => (int)AsInt64();

        public double AsDouble() => IsNull ? 0 : Type switch
        {
            Type.Float => ReadFloat(_b, pos, parentWidth),
            Type.IndirectFloat => ReadFloat(_b, Indirect(_b, pos, parentWidth), ByteWidth),
            Type.Int => ReadInt(_b, pos, parentWidth),
            Type.UInt or Type.Bool => ReadUInt(_b, pos, parentWidth),
            Type.IndirectInt => ReadInt(_b, Indirect(_b, pos, parentWidth), ByteWidth),
            Type.IndirectUInt => ReadUInt(_b, Indirect(_b, pos, parentWidth), ByteWidth),
            _ => 0,
        };

        public float AsFloat() => (float)AsDouble();

        public bool AsBool() => Type == Type.Bool ? ReadUInt(_b, pos, parentWidth) != 0 : AsInt64() != 0;

        public string AsString()
        {
            if (Type is not (Type.String or Type.Key)) return "";
            int p = Indirect(_b, pos, parentWidth);
            if (Type == Type.Key) return Encoding.UTF8.GetString(_b, p, Array.IndexOf(_b, (byte)0, p) - p);
            int len = (int)ReadUInt(_b, p - ByteWidth, ByteWidth);
            return Encoding.UTF8.GetString(_b, p, len);
        }

        /// <summary>Elements of a typed int / uint vector, or of an untyped vector of numbers (AsTypedVector / AsVector).</summary>
        public long[] AsIntVector()
        {
            if (Type is not (Type.VectorInt or Type.VectorUInt or Type.Vector)) return [];
            int p = Indirect(_b, pos, parentWidth);
            int w = ByteWidth;
            int len = (int)ReadUInt(_b, p - w, w);
            var r = new long[len];
            for (int i = 0; i < len; i++)
                r[i] = Type switch
                {
                    Type.VectorInt => ReadInt(_b, p + i * w, w),
                    Type.VectorUInt => (long)ReadUInt(_b, p + i * w, w),
                    _ => new Reference(_b, p + i * w, w, _b[p + len * w + i]).AsInt64(),
                };
            return r;
        }

        public Map AsMap()
        {
            if (Type != Type.Map) return default;
            return new Map(_b, Indirect(_b, pos, parentWidth), ByteWidth);
        }
    }

    /// <summary>A map: values vector at <c>pos</c> (width <c>width</c>), keys vector reached through the prefix.</summary>
    public readonly struct Map(byte[] buffer, int pos, int width)
    {
        private readonly byte[] _b = buffer;
        public int Count => _b == null ? 0 : (int)ReadUInt(_b, pos - width, width);

        public Reference this[string key]
        {
            get
            {
                if (_b == null) return default;
                int n = Count;
                int keysPos = Indirect(_b, pos - 3 * width, width);
                int keysWidth = (int)ReadUInt(_b, pos - 2 * width, width);
                var want = Encoding.UTF8.GetBytes(key);
                for (int i = 0; i < n; i++)
                {
                    int kp = Indirect(_b, keysPos + i * keysWidth, keysWidth);
                    int end = Array.IndexOf(_b, (byte)0, kp);
                    if (_b.AsSpan(kp, end - kp).SequenceEqual(want))
                        return new Reference(_b, pos + i * width, width, _b[pos + n * width + i]);
                }
                return default;
            }
        }
    }

    /// <summary>Root value: the last byte is the root's byte width, the one before its packed type.</summary>
    public static Reference GetRoot(byte[] buffer)
    {
        if (buffer.Length < 3) return default;
        int byteWidth = buffer[^1];
        byte packedType = buffer[^2];
        return new Reference(buffer, buffer.Length - 2 - byteWidth, byteWidth, packedType);
    }
}
