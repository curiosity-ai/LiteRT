// Port of tflite/kernels/hashtable.cc, hashtable_find.cc, hashtable_import.cc and hashtable_size.cc.
using LiteRT.Runtime.Resource;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe class HashtableKernels
{
    private static void CheckResourceHandle(TfLiteTensor t)
    {
        EnsureTypesEq(t.Type, TfLiteType.Resource);
        EnsureEq(NumDimensions(t), 1);
        EnsureEq(t.Dims[0], 1);
    }

    private static StaticHashtable GetTable(TfLiteContext c, TfLiteTensor handle)
    {
        int id = *(int*)handle.Data;
        EnsureMsg(c.Subgraph.Resources.Hashtables.TryGetValue(id, out var t), "hashtable resource not found");
        return t!;
    }

    /// <summary>HASHTABLE: creates (once) the table resource and outputs its id.</summary>
    public static TfLiteRegistration RegisterHashtable() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 0);
            EnsureEq(NumOutputs(n), 1);
            var p = (TfLiteHashtableParams)n.BuiltinData!;
            Ensure((p.KeyDtype == TfLiteType.Int64 && p.ValueDtype == TfLiteType.String) ||
                   (p.KeyDtype == TfLiteType.String && p.ValueDtype == TfLiteType.Int64));
            var handle = GetOutput(c, n, 0);
            EnsureTypesEq(handle.Type, TfLiteType.Resource);
            SetTensorToDynamic(handle);
            handle.Realloc(sizeof(int));
            handle.Bytes = sizeof(int);
            handle.Dims = [1];
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteHashtableParams)n.BuiltinData!;
            *(int*)GetOutput(c, n, 0).Data = p.TableId;
            var tables = c.Subgraph.Resources.Hashtables;
            if (!tables.ContainsKey(p.TableId))
            {
                var t = StaticHashtable.Create(p.KeyDtype, p.ValueDtype);
                EnsureMsg(t != null, "unsupported hashtable key / value types");
                tables[p.TableId] = t!;
            }
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>HASHTABLE_FIND: values for keys (default value for missing keys).</summary>
    public static TfLiteRegistration RegisterFind() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 3);
            EnsureEq(NumOutputs(n), 1);
            CheckResourceHandle(GetInput(c, n, 0));
            var keys = GetInput(c, n, 1);
            var dflt = GetInput(c, n, 2);
            var output = GetOutput(c, n, 0);
            EnsureTypesEq(dflt.Type, output.Type);
            Ensure((keys.Type == TfLiteType.Int64 && output.Type == TfLiteType.String) ||
                   (keys.Type == TfLiteType.String && output.Type == TfLiteType.Int64));
            return c.ResizeTensor(output, (int[])keys.Dims.Clone());
        },
        Invoke = (c, n) =>
        {
            var table = GetTable(c, GetInput(c, n, 0));
            var keys = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            table.CheckKeyAndValueTypes(keys, output);
            return table.Lookup(keys, output, GetInput(c, n, 2));
        },
    };

    /// <summary>HASHTABLE_IMPORT: fills the table (first import only).</summary>
    public static TfLiteRegistration RegisterImport() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 3);
            EnsureEq(NumOutputs(n), 0);
            CheckResourceHandle(GetInput(c, n, 0));
            var keys = GetInput(c, n, 1);
            var values = GetInput(c, n, 2);
            Ensure((keys.Type == TfLiteType.Int64 && values.Type == TfLiteType.String) ||
                   (keys.Type == TfLiteType.String && values.Type == TfLiteType.Int64));
            EnsureMsg(keys.Dims.AsSpan().SequenceEqual(values.Dims), "keys and values must have the same shape");
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var table = GetTable(c, GetInput(c, n, 0));
            var keys = GetInput(c, n, 1);
            var values = GetInput(c, n, 2);
            table.CheckKeyAndValueTypes(keys, values);
            return table.Import(keys, values);
        },
    };

    /// <summary>HASHTABLE_SIZE: number of entries as int64 [1].</summary>
    public static TfLiteRegistration RegisterSize() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 1);
            CheckResourceHandle(GetInput(c, n, 0));
            var output = GetOutput(c, n, 0);
            EnsureTypesEq(output.Type, TfLiteType.Int64);
            return c.ResizeTensor(output, [1]);
        },
        Invoke = (c, n) =>
        {
            *(long*)GetOutput(c, n, 0).Data = GetTable(c, GetInput(c, n, 0)).Size;
            return TfLiteStatus.Ok;
        },
    };
}
