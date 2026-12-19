// String-tensor paths of the builtin kernels that accept kTfLiteString:
//   gather.cc (GatherStrings), gather_nd.cc (reference_ops::GatherNdString), tile.cc (TileString),
//   slice.cc / strided_slice.cc (reference_ops::Slice / StridedSlice with SequentialTensorWriter<string>),
//   comparisons.cc (ComparisonStringImpl for EQUAL / NOT_EQUAL), fill.cc (FillString),
//   reshape.cc and squeeze.cc (string buffers copied whole).
//
// Port note: upstream implements the element-moving string paths by running the same index walk
// as the numeric kernel and appending each selected string to a DynamicBuffer. The port runs the
// numeric (int32) kernel itself on an index map (element i holds i) and then appends the strings in
// the order the indices come out, so the selection logic, validation and output shape are shared
// with the numeric path. The output strings and their order are identical. String comparisons
// intern the strings to int32 ids (equal ids iff equal bytes) and reuse the int32 comparison.
using System.Runtime.InteropServices;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal static unsafe class StringOps
{
    /// <summary>Runs <paramref name="eval"/> directly, or through the index map when input 0 is a string tensor.</summary>
    public static TfLiteStatus Dispatch(TfLiteContext c, TfLiteNode n, KernelInvokeFn eval) =>
        GetInput(c, n, 0).Type == TfLiteType.String ? EvalOnIndexMap(c, n, 0, eval) : eval(c, n);

    /// <summary>
    /// Evaluates an element-moving kernel on a string input: input <paramref name="inputIndex"/> is temporarily
    /// an int32 tensor of string indices, the output an int32 tensor; the strings are then gathered by the
    /// output indices into the (dynamic) string output.
    /// </summary>
    public static TfLiteStatus EvalOnIndexMap(TfLiteContext c, TfLiteNode n, int inputIndex, KernelInvokeFn eval)
    {
        var input = GetInput(c, n, inputIndex);
        var output = GetOutput(c, n, 0);
        EnsureTypesEq(output.Type, TfLiteType.String);
        EnsureMsg(input.Bytes >= sizeof(int), "string tensor has no header");
        int count = StringUtil.GetStringCount(input);
        Ensure(count >= 0 && input.Bytes / sizeof(int) >= count + 2L);
        EnsureEq((long)count, input.NumElements);
        var saved = new Saved(input);
        int* map = (int*)NativeMemory.Alloc((nuint)Math.Max(count, 1) * sizeof(int));
        try
        {
            for (int i = 0; i < count; i++) map[i] = i;
            input.Type = TfLiteType.Int32;
            input.Data = (byte*)map;
            input.Bytes = (long)count * sizeof(int);
            output.Type = TfLiteType.Int32;
            SetTensorToDynamic(output);
            // String outputs are dynamic; give the int32 stand-in room for its current shape (kernels
            // with runtime shapes resize it themselves).
            long outCount = output.NumElements;
            output.Realloc(Math.Max(outCount, 1) * sizeof(int));
            output.Bytes = outCount * sizeof(int);
            var s = eval(c, n);
            if (s != TfLiteStatus.Ok) return s;
            saved.Restore(input);
            var buf = new DynamicBuffer();
            outCount = output.NumElements;
            int* idx = (int*)output.Data;
            for (long i = 0; i < outCount; i++)
            {
                int k = idx[i];
                Ensure((uint)k < (uint)count);
                buf.AddString(StringUtil.GetString(input, k));
            }
            output.Type = TfLiteType.String;
            buf.WriteToTensor(output, null);
            return TfLiteStatus.Ok;
        }
        finally
        {
            saved.Restore(input);
            output.Type = TfLiteType.String;
            NativeMemory.Free(map);
        }
    }

    /// <summary>
    /// EQUAL / NOT_EQUAL on two string tensors (with broadcasting), port of ComparisonStringImpl:
    /// both inputs are mapped to int32 ids of their distinct byte strings and compared as int32.
    /// </summary>
    public static TfLiteStatus EvalComparison(TfLiteContext c, TfLiteNode n, KernelInvokeFn evalInt32)
    {
        var a = GetInput(c, n, 0);
        var b = GetInput(c, n, 1);
        EnsureTypesEq(b.Type, TfLiteType.String);
        var ids = new Dictionary<byte[], int>(ByteArrayComparer.Instance);
        int na = StringUtil.GetStringCount(a), nb = StringUtil.GetStringCount(b);
        EnsureEq((long)na, a.NumElements);
        EnsureEq((long)nb, b.NumElements);
        int* ia = (int*)NativeMemory.Alloc((nuint)Math.Max(na, 1) * sizeof(int));
        int* ib = (int*)NativeMemory.Alloc((nuint)Math.Max(nb, 1) * sizeof(int));
        var sa = new Saved(a);
        var sb = new Saved(b);
        try
        {
            static int Id(Dictionary<byte[], int> ids, ReadOnlySpan<byte> s)
            {
                var key = s.ToArray();
                if (!ids.TryGetValue(key, out int id)) ids[key] = id = ids.Count;
                return id;
            }
            for (int i = 0; i < na; i++) ia[i] = Id(ids, StringUtil.GetString(a, i));
            for (int i = 0; i < nb; i++) ib[i] = Id(ids, StringUtil.GetString(b, i));
            a.Type = TfLiteType.Int32; a.Data = (byte*)ia; a.Bytes = (long)na * sizeof(int);
            if (!ReferenceEquals(a, b)) { b.Type = TfLiteType.Int32; b.Data = (byte*)ib; b.Bytes = (long)nb * sizeof(int); }
            return evalInt32(c, n);
        }
        finally
        {
            sb.Restore(b);
            sa.Restore(a);
            NativeMemory.Free(ia);
            NativeMemory.Free(ib);
        }
    }

    /// <summary>fill.cc FillString: every output element is the scalar string <paramref name="value"/>.</summary>
    public static void Fill(TfLiteTensor value, TfLiteTensor output)
    {
        var buf = new DynamicBuffer();
        var s = StringUtil.GetString(value, 0);
        long count = output.NumElements;
        for (long i = 0; i < count; i++) buf.AddString(s);
        buf.WriteToTensor(output, null);
    }

    /// <summary>reshape.cc / squeeze.cc: string output is dynamic and gets a copy of the whole input buffer.</summary>
    public static void CopyBuffer(TfLiteTensor input, TfLiteTensor output)
    {
        SetTensorToDynamic(output);
        long bytes = input.Bytes;
        output.Realloc(bytes);
        output.Bytes = bytes;
        if (output.Data != input.Data && bytes > 0) Buffer.MemoryCopy(input.Data, output.Data, bytes, bytes);
    }

    /// <summary>Type / data / size of a tensor temporarily viewed as int32.</summary>
    private readonly struct Saved(TfLiteTensor t)
    {
        private readonly TfLiteType _type = t.Type;
        private readonly byte* _data = t.Data;
        private readonly long _bytes = t.Bytes;
        public void Restore(TfLiteTensor t)
        {
            t.Type = _type;
            t.Data = _data;
            t.Bytes = _bytes;
        }
    }

    private sealed class ByteArrayComparer : IEqualityComparer<byte[]>
    {
        public static readonly ByteArrayComparer Instance = new();
        public bool Equals(byte[]? x, byte[]? y) => x.AsSpan().SequenceEqual(y);
        public int GetHashCode(byte[] obj)
        {
            var h = new HashCode();
            h.AddBytes(obj);
            return h.ToHashCode();
        }
    }
}
