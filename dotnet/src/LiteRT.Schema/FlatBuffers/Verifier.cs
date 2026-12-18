// Port of the bounds/alignment checks of flatbuffers::Verifier (flatbuffers/verifier.h), used by
// the generated Verify methods (see dotnet/tools/gen_schema.py) the way upstream TFLite calls
// VerifyModelBuffer before trusting a model file.
using System.Runtime.CompilerServices;

namespace LiteRT.Schema.FlatBuffers;

public sealed unsafe class Verifier
{
    private readonly byte* _buf;
    private readonly long _size;
    private readonly int _maxDepth;
    private readonly int _maxTables;
    private int _depth;
    private int _numTables;

    /// <summary>Same defaults as flatbuffers::Verifier::Options.</summary>
    public Verifier(byte* buf, long size, int maxDepth = 64, int maxTables = 1_000_000, bool checkAlignment = true)
    {
        _buf = buf;
        _size = size;
        _maxDepth = maxDepth;
        _maxTables = maxTables;
        CheckAlignment = checkAlignment;
    }

    public bool CheckAlignment { get; }
    /// <summary>Description of the first failed check (for error messages).</summary>
    public string? Error { get; private set; }

    private bool Fail(string what)
    {
        Error ??= what;
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool Verify(long pos, long len) =>
        (pos >= 0 && len >= 0 && len <= _size && pos <= _size - len) || Fail($"range [{pos}, +{len}) outside the buffer");

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool VerifyAlignment(long pos, int align) =>
        !CheckAlignment || (pos & (align - 1)) == 0 || Fail($"misaligned element at {pos}");

    private int ReadInt(long pos) => Unsafe.ReadUnaligned<int>(_buf + pos);
    private ushort ReadUShort(long pos) => Unsafe.ReadUnaligned<ushort>(_buf + pos);

    /// <summary>Checks the uoffset_t at <paramref name="at"/> and returns its absolute target, or -1.</summary>
    public long VerifyOffset(long at)
    {
        if (!VerifyAlignment(at, 4) || !Verify(at, 4)) return -1;
        int o = ReadInt(at);
        // Must be positive (signed) and stay inside the buffer.
        if (o <= 0) { Fail($"invalid offset at {at}"); return -1; }
        long target = at + (uint)o;
        if (!Verify(target, 1)) return -1;
        return target;
    }

    /// <summary>VerifyTableStart: vtable sanity + table size, and the depth/table-count limits.</summary>
    public bool VerifyTableStart(long table)
    {
        if (++_depth > _maxDepth) return Fail("FlatBuffer nesting too deep");
        if (++_numTables > _maxTables) return Fail("FlatBuffer has too many tables");
        if (!VerifyAlignment(table, 4) || !Verify(table, 4)) return false;
        long vtable = table - ReadInt(table);
        if (!VerifyAlignment(vtable, 2) || !Verify(vtable, 4)) return false;
        int vsize = ReadUShort(vtable);
        if ((vsize & 1) != 0 || vsize < 4) return Fail($"invalid vtable size at {vtable}");
        if (!Verify(vtable, vsize)) return false;
        int tsize = ReadUShort(vtable + 2);
        return Verify(table, tsize);
    }

    public bool EndTable()
    {
        _depth--;
        return true;
    }

    /// <summary>Absolute position of a field, or 0 when absent (vtable already verified).</summary>
    private long FieldPos(long table, int voffset)
    {
        long vtable = table - ReadInt(table);
        int vsize = ReadUShort(vtable);
        if (voffset >= vsize) return 0;
        int o = ReadUShort(vtable + voffset);
        return o == 0 ? 0 : table + o;
    }

    /// <summary>VerifyField: an inline scalar field.</summary>
    public bool VerifyField(long table, int voffset, int size)
    {
        long p = FieldPos(table, voffset);
        return p == 0 || (VerifyAlignment(p, size) && Verify(p, size));
    }

    /// <summary>VerifyOffset of an offset field; returns the target or 0 if absent, -1 on error.</summary>
    private long FieldTarget(long table, int voffset)
    {
        long p = FieldPos(table, voffset);
        return p == 0 ? 0 : VerifyOffset(p);
    }

    /// <summary>VerifyVectorOrString: returns the element count, or -1 on error.</summary>
    private long VerifyVectorAt(long vec, int elemSize)
    {
        if (!VerifyAlignment(vec, 4) || !Verify(vec, 4)) return -1;
        long len = (uint)ReadInt(vec);
        // max_size check from flatbuffers (FLATBUFFERS_MAX_BUFFER_SIZE / elem_size).
        if (len >= int.MaxValue / elemSize) { Fail($"vector too long at {vec}"); return -1; }
        return Verify(vec + 4, len * elemSize) ? len : -1;
    }

    private bool VerifyStringAt(long str)
    {
        long len = VerifyVectorAt(str, 1);
        // Strings are null-terminated.
        return len >= 0 && (Verify(str + 4 + len, 1) || Fail($"unterminated string at {str}")) &&
               (_buf[str + 4 + len] == 0 || Fail($"unterminated string at {str}"));
    }

    public bool VerifyString(long table, int voffset)
    {
        long t = FieldTarget(table, voffset);
        return t == 0 || (t > 0 && VerifyStringAt(t));
    }

    public bool VerifyScalarVector(long table, int voffset, int elemSize)
    {
        long t = FieldTarget(table, voffset);
        if (t == 0) return true;
        if (t < 0) return false;
        // Element alignment (vectors of 8-byte scalars are 8-aligned after the length prefix).
        return VerifyVectorAt(t, elemSize) >= 0 && VerifyAlignment(t + 4, Math.Min(elemSize, 8));
    }

    public bool VerifyStringVector(long table, int voffset)
    {
        long t = FieldTarget(table, voffset);
        if (t == 0) return true;
        if (t < 0) return false;
        long len = VerifyVectorAt(t, 4);
        if (len < 0) return false;
        for (long i = 0; i < len; i++)
        {
            long s = VerifyOffset(t + 4 + i * 4);
            if (s < 0 || !VerifyStringAt(s)) return false;
        }
        return true;
    }

    public delegate bool TableVerifier(Verifier v, long pos);

    public bool VerifyTable(long table, int voffset, TableVerifier verify)
    {
        long t = FieldTarget(table, voffset);
        return t == 0 || (t > 0 && verify(this, t));
    }

    public bool VerifyTableVector(long table, int voffset, TableVerifier verify)
    {
        long t = FieldTarget(table, voffset);
        if (t == 0) return true;
        if (t < 0) return false;
        long len = VerifyVectorAt(t, 4);
        if (len < 0) return false;
        for (long i = 0; i < len; i++)
        {
            long e = VerifyOffset(t + 4 + i * 4);
            if (e < 0 || !verify(this, e)) return false;
        }
        return true;
    }

    /// <summary>Reads a union type byte (already verified with <see cref="VerifyField"/>).</summary>
    public byte UnionType(long table, int voffset)
    {
        long p = FieldPos(table, voffset);
        return p == 0 ? (byte)0 : _buf[p];
    }

    /// <summary>VerifyBuffer: the root offset and, optionally, the file identifier.</summary>
    public long VerifyRoot(ReadOnlySpan<byte> identifier)
    {
        if (_size < 8 || _size >= int.MaxValue) { Fail("buffer size out of range"); return -1; }
        if (!identifier.IsEmpty && !new ReadOnlySpan<byte>(_buf + 4, 4).SequenceEqual(identifier))
        {
            Fail("file identifier mismatch");
            return -1;
        }
        return VerifyOffset(0);
    }
}
