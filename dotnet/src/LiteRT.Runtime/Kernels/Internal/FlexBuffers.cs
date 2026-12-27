// Minimal reader for FlexBuffers (flatbuffers/flexbuffers.h), the format of custom op options
// (Operator.custom_options with CustomOptionsFormat.FLEXBUFFERS). Supports what kernels read:
// GetRoot(...).AsMap()[key] with AsInt32 / AsInt64 / AsFloat / AsFloatPointer / AsBool / AsString / AsIntVector / IsNull, the type tests
// IsMap / IsInt / IsNumeric / IsString, Map.Keys, and flexbuffers::VerifyBuffer (flexbuffers::Verifier without the
// reuse tracker, which VerifyBuffer leaves off by default).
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
        public bool IsMap => _b != null && Type == Type.Map;
        public bool IsString => _b != null && Type == Type.String;
        /// <summary>flexbuffers::Reference::IsInt: a signed int, inline or indirect.</summary>
        public bool IsInt => _b != null && Type is Type.Int or Type.IndirectInt;
        /// <summary>flexbuffers::Reference::IsNumeric: IsIntOrUint() || IsFloat().</summary>
        public bool IsNumeric => _b != null && Type is Type.Int or Type.IndirectInt or Type.UInt or Type.IndirectUInt
            or Type.Float or Type.IndirectFloat;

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

        /// <summary>
        /// The FloatPointer specialization of flexbuffers::Reference::As (tflite/delegates/xnnpack/flexbuffers_util.h):
        /// for a float, inline or indirect, the four bytes at the value's slot read as a float, whatever the width (a
        /// 64-bit double gives its low half, an indirect float its offset); null for anything else.
        /// </summary>
        public float? AsFloatPointer() =>
            _b != null && Type is Type.Float or Type.IndirectFloat && pos >= 0 && pos + 4 <= _b.Length
                ? BinaryPrimitives.ReadSingleLittleEndian(_b.AsSpan(pos))
                : null;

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

        /// <summary>flexbuffers::Map::Keys, as strings.</summary>
        public string[] Keys
        {
            get
            {
                if (_b == null) return [];
                int n = Count;
                int keysPos = Indirect(_b, pos - 3 * width, width);
                int keysWidth = (int)ReadUInt(_b, pos - 2 * width, width);
                var keys = new string[n];
                for (int i = 0; i < n; i++)
                {
                    int kp = Indirect(_b, keysPos + i * keysWidth, keysWidth);
                    keys[i] = Encoding.UTF8.GetString(_b, kp, Array.IndexOf(_b, (byte)0, kp) - kp);
                }
                return keys;
            }
        }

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

    /// <summary>flexbuffers::VerifyBuffer(buf, len) (flatbuffers/flexbuffers.h): bounds, widths, types, offsets and
    /// alignment of every value reachable from the root; no reuse tracker, depth at most 64, at most len vectors.</summary>
    public static bool VerifyBuffer(ReadOnlySpan<byte> buffer) => new Verifier(buffer).VerifyBuffer();

    private ref struct Verifier(ReadOnlySpan<byte> buf)
    {
        private readonly ReadOnlySpan<byte> _buf = buf;
        private int _depth;
        private long _numVectors;
        private const int MaxDepth = 64;
        private const int MaxType = 37; // FBT_MAX_TYPE

        private static bool IsInline(int type) => type <= (int)Type.Float || type == (int)Type.Bool;
        private readonly bool VerifyFrom(long elem, long elemLen) => elemLen <= _buf.Length && elem <= _buf.Length - elemLen;
        private static bool VerifyBefore(long elem, long elemLen) => elemLen <= elem;
        private static bool VerifyByteWidth(long width) => width is 1 or 2 or 4 or 8;
        private static bool VerifyType(int type) => type >= 0 && type < MaxType;
        private readonly bool VerifyOffset(ulong off, long p) => off <= (ulong)_buf.Length && off <= (ulong)p;
        private static bool VerifyAlignment(long p, int size) => (p & (size - 1)) == 0;

        private readonly ulong Read(long at, int width) => ReadUInt(_buf, (int)at, width);

        // Reference(data, parent_width, byte_width, type).
        private bool VerifyVector(long data, int parentWidth, int byteWidth, int type, long p, int elemType)
        {
            _depth++;
            _numVectors++;
            if (!(_depth <= MaxDepth && _numVectors <= _buf.Length)) return false;
            int sizeByteWidth = byteWidth;
            if (!VerifyBefore(p, sizeByteWidth)) return false;
            ulong numElems = Read(p - sizeByteWidth, sizeByteWidth);
            int elemByteWidth = type is (int)Type.String or (int)Type.Blob ? 1 : byteWidth;
            if (numElems >= ulong.MaxValue / (ulong)elemByteWidth) return false;
            ulong byteSize = numElems * (ulong)elemByteWidth;
            if (byteSize > (ulong)_buf.Length || !VerifyFrom(p, (long)byteSize)) return false;
            if (elemType == (int)Type.Null)
            {
                if (!VerifyFrom(p + (long)byteSize, (long)numElems)) return false;
                for (long i = 0; i < (long)numElems; i++)
                {
                    byte packed = _buf[(int)(p + (long)byteSize + i)];
                    if (!VerifyRef(p + i * byteWidth, byteWidth, 1 << (packed & 3), packed >> 2)) return false;
                }
            }
            else if (elemType == (int)Type.Key)
            {
                for (long i = 0; i < (long)numElems; i++)
                    if (!VerifyRef(p + i * elemByteWidth, elemByteWidth, 1, (int)Type.Key)) return false;
            }
            _depth--;
            return true;
        }

        private bool VerifyKeys(long p, int byteWidth)
        {
            const int numPrefixedFields = 3;
            if (!VerifyBefore(p, byteWidth * numPrefixedFields)) return false;
            p -= byteWidth * numPrefixedFields;
            ulong off = Read(p, byteWidth);
            if (!VerifyOffset(off, p)) return false;
            ulong keyByteWidth = (byte)Read(p + byteWidth, byteWidth);
            if (!VerifyByteWidth((long)keyByteWidth)) return false;
            return VerifyVector(p, byteWidth, (int)keyByteWidth, (int)Type.VectorKey, p - (long)off, (int)Type.Key);
        }

        private readonly bool VerifyKey(long p)
        {
            // Upstream returns at the first non-zero byte (not at the terminator).
            while (p < _buf.Length)
                if (_buf[(int)p++] != 0) return true;
            return false;
        }

        private bool VerifyRef(long data, int parentWidth, int byteWidth, int type)
        {
            if (!VerifyByteWidth(byteWidth) || !VerifyType(type)) return false;
            if (IsInline(type)) return true;
            ulong off = Read(data, parentWidth);
            if (!VerifyOffset(off, data)) return false;
            long p = data - (long)off;
            if (!VerifyAlignment(p, byteWidth)) return false;
            switch ((Type)type)
            {
                case Type.IndirectInt:
                case Type.IndirectUInt:
                case Type.IndirectFloat:
                    return VerifyFrom(p, byteWidth);
                case Type.Key:
                    return VerifyKey(p);
                case Type.Map:
                    return VerifyVector(data, parentWidth, byteWidth, type, p, (int)Type.Null) && VerifyKeys(p, byteWidth);
                case Type.Vector:
                    return VerifyVector(data, parentWidth, byteWidth, type, p, (int)Type.Null);
                case Type.VectorInt:
                    return VerifyVector(data, parentWidth, byteWidth, type, p, (int)Type.Int);
                case Type.VectorBool:
                case Type.VectorUInt:
                    return VerifyVector(data, parentWidth, byteWidth, type, p, (int)Type.UInt);
                case Type.VectorFloat:
                    return VerifyVector(data, parentWidth, byteWidth, type, p, (int)Type.Float);
                case Type.VectorKey:
                case (Type)15: // FBT_VECTOR_STRING_DEPRECATED (keys, intentionally)
                    return VerifyVector(data, parentWidth, byteWidth, type, p, (int)Type.Key);
                case Type.Blob:
                    return VerifyVector(data, parentWidth, byteWidth, type, p, (int)Type.UInt);
                case Type.String:
                {
                    if (!VerifyVector(data, parentWidth, byteWidth, type, p, (int)Type.UInt)) return false;
                    // VerifyTerminator: the size + 1 bytes from the string start.
                    ulong size = Read(p - byteWidth, byteWidth);
                    return VerifyFrom(p, (long)size + 1);
                }
                case (Type)16: case (Type)17: case (Type)18: // FBT_VECTOR_{INT,UINT,FLOAT}2
                case (Type)19: case (Type)20: case (Type)21: // ...3
                case (Type)22: case (Type)23: case (Type)24: // ...4
                {
                    // ToFixedTypedVectorElementType: len = (type - FBT_VECTOR_INT2) / 3 + 2, element FBT_INT + rest.
                    int fixedType = type - 16;
                    int len = fixedType / 3 + 2;
                    if (!VerifyType(fixedType % 3 + (int)Type.Int)) return false;
                    return VerifyFrom(p, (long)byteWidth * len);
                }
                default:
                    return false;
            }
        }

        public bool VerifyBuffer()
        {
            if (_buf.Length < 3) return false;
            int end = _buf.Length;
            int byteWidth = _buf[--end];
            byte packedType = _buf[--end];
            return VerifyByteWidth(byteWidth) && end >= byteWidth
                && VerifyRef(end - byteWidth, byteWidth, 1 << (packedType & 3), packedType >> 2);
        }
    }
}
