// Int4 support of the element-moving kernels, following upstream:
//   gather.cc             Gather<int8_t>(..., int4_input)          (byte copies of packed rows)
//   slice.cc              reference_ops::SliceInt4                 (unpack, Slice<int8_t>, pack)
//   transpose.cc          4-bit case                               (unpack, Transpose<int8_t>, pack)
//   concatenation.cc      TF_LITE_CONCATENATION(Int4)              (unpack, concat, pack)
//   dynamic_update_slice.cc DynamicUpdateSliceInt4                 (unpack, update, pack)
// The values are moved unchanged, so running the int8 kernel on unpacked data and packing the result
// (PackInt8IntoDenseInt) gives upstream's bytes.
using System.Runtime.InteropServices;
using LiteRT.Runtime.Kernels.Internal;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe class PackedDispatch
{
    private const int MaxTensors = 64;

    /// <summary>
    /// Wraps an element-moving kernel so inputs / outputs of a type in <paramref name="types"/> run through the
    /// int8 kernel on unpacked values. Other types call the kernel unchanged.
    /// </summary>
    public static TfLiteRegistration Wrap(TfLiteRegistration r, params TfLiteType[] types)
    {
        var prepare = r.Prepare;
        var invoke = r.Invoke!;
        r.Prepare = (c, n) => HasPacked(c, n, types) ? PreparePacked(c, n, prepare) : prepare?.Invoke(c, n) ?? TfLiteStatus.Ok;
        r.Invoke = (c, n) => HasPacked(c, n, types) ? InvokePacked(c, n, invoke) : invoke(c, n);
        return r;
    }

    private sealed class UnpackedCopy
    {
        public sbyte* Data;
        public long Capacity;
        public nint Source;
        ~UnpackedCopy()
        {
            if (Data != null) NativeMemory.AlignedFree(Data);
        }
    }

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<TfLiteNode, UnpackedCopy> s_copies = new();

    /// <summary>
    /// Wraps a kernel whose input <paramref name="inputIndex"/> (a constant filter) may be int4 / int2: the kernel
    /// sees an int8 tensor holding the unpacked values (conv.cc / depthwise_conv.cc unpack the filter with
    /// UnpackPackedIntToInt8 before running the int8 kernels). The unpacked copy is cached per node.
    /// </summary>
    public static TfLiteRegistration WrapPackedFilter(TfLiteRegistration r, int inputIndex)
    {
        var prepare = r.Prepare;
        var invoke = r.Invoke!;
        r.Prepare = (c, n) => WithUnpackedFilter(c, n, inputIndex, prepare == null ? null : (cc, nn) => prepare(cc, nn));
        r.Invoke = (c, n) => WithUnpackedFilter(c, n, inputIndex, invoke);
        return r;
    }

    /// <summary>
    /// True while a kernel wrapped by <see cref="WrapPackedFilter"/> runs with an unpacked int4 / int2 filter. The XNNPACK
    /// delegate rejects int8 CONV_2D / DEPTHWISE_CONV_2D with such filters (mixed input / filter types), so upstream's
    /// default path runs them with the builtin kernels: the default mode keeps their arithmetic too.
    /// </summary>
    [ThreadStatic] internal static bool UnpackedFilter;

    private static TfLiteStatus WithUnpackedFilter(TfLiteContext c, TfLiteNode n, int inputIndex, KernelInvokeFn? fn)
    {
        if (fn == null) return TfLiteStatus.Ok;
        if (n.Inputs.Length <= inputIndex || n.Inputs[inputIndex] < 0) return fn(c, n);
        var t = c.GetTensor(n.Inputs[inputIndex]);
        if (!PackedInt.IsPacked(t.Type)) return fn(c, n);
        EnsureMsg(IsConstantTensor(t) && t.Data != null, $"Non-constant {t.Type.GetName()} filters are not supported by the C# port.");
        var copy = s_copies.GetValue(n, static _ => new UnpackedCopy());
        long count = t.NumElements;
        if (count > copy.Capacity)
        {
            if (copy.Data != null) NativeMemory.AlignedFree(copy.Data);
            copy.Data = (sbyte*)NativeMemory.AlignedAlloc((nuint)Math.Max(count, 1), 64);
            copy.Capacity = count;
            copy.Source = 0;
        }
        if (copy.Source != (nint)t.Data)
        {
            PackedInt.Unpack(t, copy.Data);
            copy.Source = (nint)t.Data;
        }
        var type = t.Type;
        var data = t.Data;
        long bytes = t.Bytes;
        t.Type = TfLiteType.Int8;
        t.Data = (byte*)copy.Data;
        t.Bytes = count;
        bool outer = UnpackedFilter;
        UnpackedFilter = true;
        try
        {
            return fn(c, n);
        }
        finally
        {
            UnpackedFilter = outer;
            t.Type = type;
            t.Data = data;
            t.Bytes = bytes;
        }
    }

    private static bool HasPacked(TfLiteContext c, TfLiteNode n, TfLiteType[] types)
    {
        foreach (int i in n.Inputs)
            if (i >= 0 && Array.IndexOf(types, c.GetTensor(i).Type) >= 0) return true;
        foreach (int i in n.Outputs)
            if (i >= 0 && Array.IndexOf(types, c.GetTensor(i).Type) >= 0) return true;
        return false;
    }

    private struct Saved
    {
        public TfLiteType Type;
        public byte* Data;
        public long Bytes;
        public byte* Unpacked;
    }

    /// <summary>Gives packed tensors an int8 stand-in (unpacked values when the tensor has data).</summary>
    private static void Swap(TfLiteTensor t, ref Saved s, bool unpack, bool allocate)
    {
        s.Type = t.Type;
        s.Data = t.Data;
        s.Bytes = t.Bytes;
        s.Unpacked = null;
        long count = t.NumElements;
        if (allocate)
        {
            s.Unpacked = (byte*)NativeMemory.Alloc((nuint)Math.Max(count, 1));
            if (unpack && t.Data != null) PackedInt.Unpack(t, (sbyte*)s.Unpacked);
            t.Data = s.Unpacked;
        }
        t.Type = TfLiteType.Int8;
        t.Bytes = count;
    }

    private static void Restore(TfLiteTensor t, in Saved s)
    {
        t.Type = s.Type;
        t.Data = s.Data;
        t.Bytes = s.Bytes;
        if (s.Unpacked != null) NativeMemory.Free(s.Unpacked);
    }

    /// <summary>PackInt8IntoDenseInt of <paramref name="count"/> int8 values into <paramref name="dst"/>.</summary>
    private static void Pack(sbyte* src, long count, TfLiteType type, byte* dst, long dstBytes)
    {
        new Span<byte>(dst, (int)dstBytes).Clear();
        for (long i = 0; i < count; i++) PackedInt.OrInto(dst, type, i, src[i]);
    }

    private static TfLiteStatus PreparePacked(TfLiteContext c, TfLiteNode n, KernelPrepareFn? prepare)
    {
        int ni = n.Inputs.Length, no = n.Outputs.Length;
        EnsureMsg(ni <= MaxTensors && no <= MaxTensors, "too many tensors for a packed kernel");
        Span<Saved> si = stackalloc Saved[ni];
        Span<TfLiteType> outTypes = stackalloc TfLiteType[no];
        Span<bool> inPacked = stackalloc bool[ni];
        TfLiteType packedType = TfLiteType.NoType;
        for (int i = 0; i < ni; i++)
        {
            if (n.Inputs[i] < 0) continue;
            var t = c.GetTensor(n.Inputs[i]);
            inPacked[i] = PackedInt.IsPacked(t.Type);
            if (!inPacked[i]) continue;
            packedType = t.Type;
            // Constant inputs carry unpacked values, so kernels that fold constants compute int8 results.
            Swap(t, ref si[i], unpack: true, allocate: t.Data != null);
        }
        for (int o = 0; o < no; o++)
        {
            outTypes[o] = n.Outputs[o] >= 0 ? c.GetTensor(n.Outputs[o]).Type : TfLiteType.NoType;
            if (PackedInt.IsPacked(outTypes[o])) c.GetTensor(n.Outputs[o]).Type = TfLiteType.Int8;
        }
        TfLiteStatus s;
        try
        {
            s = prepare?.Invoke(c, n) ?? TfLiteStatus.Ok;
        }
        finally
        {
            for (int i = 0; i < ni; i++)
                if (inPacked[i]) Restore(c.GetTensor(n.Inputs[i]), si[i]);
        }
        if (s != TfLiteStatus.Ok)
        {
            for (int o = 0; o < no; o++)
                if (PackedInt.IsPacked(outTypes[o])) c.GetTensor(n.Outputs[o]).Type = outTypes[o];
            return s;
        }
        for (int o = 0; o < no; o++)
        {
            if (n.Outputs[o] < 0) continue;
            var t = c.GetTensor(n.Outputs[o]);
            var want = PackedInt.IsPacked(outTypes[o]) ? outTypes[o] : packedType;
            if (t.Type != TfLiteType.Int8 || !PackedInt.IsPacked(want)) continue;
            if (t.AllocationType == TfLiteAllocationType.PersistentRo && t.Data != null)
            {
                // Folded in Prepare: pack the int8 result.
                long count = t.NumElements;
                var tmp = (sbyte*)NativeMemory.Alloc((nuint)Math.Max(count, 1));
                try
                {
                    Buffer.MemoryCopy(t.Data, tmp, count, count);
                    t.Type = want;
                    s = c.ResizeTensor(t, CopyDims(t));
                    if (s != TfLiteStatus.Ok) return s;
                    Pack(tmp, count, want, t.Data, t.Bytes);
                }
                finally
                {
                    NativeMemory.Free(tmp);
                }
            }
            else
            {
                t.Type = want;
                s = c.ResizeTensor(t, CopyDims(t));
                if (s != TfLiteStatus.Ok) return s;
            }
        }
        return TfLiteStatus.Ok;
    }

    private static TfLiteStatus InvokePacked(TfLiteContext c, TfLiteNode n, KernelInvokeFn invoke)
    {
        int ni = n.Inputs.Length, no = n.Outputs.Length;
        // Outputs folded in Prepare are already packed; the kernel's Eval is then a no-op.
        foreach (int o in n.Outputs)
            if (o >= 0 && c.GetTensor(o).AllocationType == TfLiteAllocationType.PersistentRo) return invoke(c, n);
        Span<Saved> si = stackalloc Saved[ni];
        Span<Saved> so = stackalloc Saved[no];
        Span<bool> inPacked = stackalloc bool[ni];
        Span<bool> outPacked = stackalloc bool[no];
        for (int o = 0; o < no; o++)
        {
            if (n.Outputs[o] < 0) continue;
            var t = c.GetTensor(n.Outputs[o]);
            outPacked[o] = PackedInt.IsPacked(t.Type);
            if (!outPacked[o]) continue;
            EnsureMsg(!IsDynamicTensor(t), "Dynamic packed (int4 / int2) outputs are not supported by the C# port.");
            Swap(t, ref so[o], unpack: false, allocate: true);
        }
        for (int i = 0; i < ni; i++)
        {
            if (n.Inputs[i] < 0) continue;
            var t = c.GetTensor(n.Inputs[i]);
            inPacked[i] = PackedInt.IsPacked(t.Type);
            if (inPacked[i]) Swap(t, ref si[i], unpack: true, allocate: true);
        }
        try
        {
            var s = invoke(c, n);
            if (s != TfLiteStatus.Ok) return s;
            for (int o = 0; o < no; o++)
            {
                if (!outPacked[o]) continue;
                var t = c.GetTensor(n.Outputs[o]);
                Pack((sbyte*)t.Data, t.NumElements, so[o].Type, so[o].Data, so[o].Bytes);
            }
            return s;
        }
        finally
        {
            for (int i = 0; i < ni; i++)
                if (inPacked[i]) Restore(c.GetTensor(n.Inputs[i]), si[i]);
            for (int o = 0; o < no; o++)
                if (outPacked[o]) Restore(c.GetTensor(n.Outputs[o]), so[o]);
        }
    }
}
