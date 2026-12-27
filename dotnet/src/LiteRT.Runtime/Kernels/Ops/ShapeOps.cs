// Ports of tflite/kernels/{reshape,squeeze,expand_dims,shape,cast,fill,range,zeros_like,
// broadcast_to,concatenation,pack,unpack,split,split_v,tile,transpose,slice,strided_slice,
// gather,pad,mirror_pad}.cc. Data movement is type-agnostic (byte copies by element size),
// which reproduces upstream bit-for-bit for every element type.
using System.Numerics;
using System.Runtime.CompilerServices;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal class NoopOpData
{
    /// <summary>True when the output was computed in Prepare (constant folded, PersistentRo).</summary>
    public bool Noop;
}

internal static unsafe class ShapeHelpers
{
    public static int ElementSize(TfLiteTensor t)
    {
        int s = t.Type.SizeOf();
        if (s == 0) Fail($"Type {t.Type.GetName()} is not supported by this op.");
        return s;
    }

    public static void CopyIfDifferent(TfLiteTensor input, TfLiteTensor output)
    {
        if (output.Data != input.Data && input.Bytes > 0)
            Buffer.MemoryCopy(input.Data, output.Data, output.Bytes, Math.Min(input.Bytes, output.Bytes));
    }

    /// <summary>Reads an integer tensor (int32 or int64) as int values.</summary>
    public static int[] ReadInts(TfLiteTensor t)
    {
        long n = t.NumElements;
        var r = new int[n];
        if (t.Type == TfLiteType.Int32) t.AsReadOnlySpan<int>()[..(int)n].CopyTo(r);
        else if (t.Type == TfLiteType.Int64) { var s = t.AsReadOnlySpan<long>(); for (int i = 0; i < n; i++) r[i] = checked((int)s[i]); }
        else if (t.Type == TfLiteType.Int16) { var s = t.AsReadOnlySpan<short>(); for (int i = 0; i < n; i++) r[i] = s[i]; }
        else Fail($"Expected an integer tensor but got {t.Type.GetName()}.");
        return r;
    }

    /// <summary>Allocation-free <see cref="ReadInts(TfLiteTensor)"/>: fills and returns the first NumElements of <paramref name="r"/>.</summary>
    public static Span<int> ReadInts(TfLiteTensor t, Span<int> r)
    {
        int n = checked((int)t.NumElements);
        r = r[..n];
        if (t.Type == TfLiteType.Int32) new ReadOnlySpan<int>(t.Data, n).CopyTo(r);
        else if (t.Type == TfLiteType.Int64) { var s = new ReadOnlySpan<long>(t.Data, n); for (int i = 0; i < n; i++) r[i] = checked((int)s[i]); }
        else if (t.Type == TfLiteType.Int16) { var s = new ReadOnlySpan<short>(t.Data, n); for (int i = 0; i < n; i++) r[i] = s[i]; }
        else Fail($"Expected an integer tensor but got {t.Type.GetName()}.");
        return r;
    }

    public static long ReadScalarInt(TfLiteTensor t) => t.Type switch
    {
        TfLiteType.Int32 => *(int*)t.Data,
        TfLiteType.Int64 => *(long*)t.Data,
        TfLiteType.Int16 => *(short*)t.Data,
        _ => throw new TfLiteException($"Expected an integer scalar but got {t.Type.GetName()}."),
    };

    /// <summary>Port of the "all inputs constant" folding used by several kernels: makes the
    /// output PersistentRo, resizes it and evaluates immediately.</summary>
    public static TfLiteStatus FoldConstant(TfLiteContext c, TfLiteNode n, TfLiteTensor output, int[] shape, KernelInvokeFn eval, NoopOpData data)
    {
        // String outputs are always dynamic (their size is only known once written): evaluated in Eval.
        if (output.Type == TfLiteType.String) return c.ResizeTensor(output, shape);
        SetTensorToPersistentRo(output);
        var s = c.ResizeTensor(output, shape);
        if (s != TfLiteStatus.Ok) return s;
        data.Noop = false;
        s = eval(c, n);
        data.Noop = true;
        return s;
    }

    /// <summary>Row-major strides for <paramref name="dims"/>.</summary>
    public static void Strides(ReadOnlySpan<int> dims, Span<long> s)
    {
        long acc = 1;
        for (int i = dims.Length - 1; i >= 0; i--) { s[i] = acc; acc *= dims[i]; }
    }

    public static long[] Strides(ReadOnlySpan<int> dims)
    {
        var s = new long[dims.Length];
        long acc = 1;
        for (int i = dims.Length - 1; i >= 0; i--) { s[i] = acc; acc *= dims[i]; }
        return s;
    }

    public static int[] ResolveAxis(int axis, int rank)
    {
        return [axis < 0 ? axis + rank : axis];
    }
}

// ------------------------------------------------------------------- RESHAPE
public static unsafe class ReshapeKernel
{
    private sealed class OpData { public nint OutputPtr; public bool OutputShapeKnown = true; }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new OpData(),
        Prepare = Prepare,
        Invoke = Eval,
        InplaceOperator = TfLiteInPlaceOp.Input0Shared | TfLiteInPlaceOp.DataUnmodified,
    };

    private static bool ShapeIsVector(TfLiteContext c, TfLiteNode n)
    {
        var shape = n.Inputs.Length > 1 && n.Inputs[1] >= 0 ? c.GetTensor(n.Inputs[1]) : null;
        return shape != null && shape.Dims.Length == 1 && shape.Type == TfLiteType.Int32;
    }

    private static ReadOnlySpan<int> GetOutputShape(TfLiteContext c, TfLiteNode n)
    {
        if (n.Inputs.Length == 2 && ShapeIsVector(c, n))
        {
            var shape = GetInput(c, n, 1);
            return shape.AsReadOnlySpan<int>()[..shape.Dims[0]];
        }
        var p = (TfLiteReshapeParams)n.BuiltinData!;
        int numDims = p.NumDimensions;
        if (numDims == 1 && p.Shape[0] == 0) numDims = 0;
        return p.Shape.AsSpan(0, numDims);
    }

    /// <summary>Port of reshape_internal::ResolveOutputShape.</summary>
    internal static void ResolveOutputShape(ReadOnlySpan<int> inputShape, Span<int> outputShape)
    {
        long numInput = 1, nonZeroInput = 1;
        foreach (int v in inputShape) { numInput *= v; if (v != 0) nonZeroInput *= v; }
        long nonZeroOutput = 1, numOutput = 1;
        int stretch = -1;
        for (int i = 0; i < outputShape.Length; i++)
        {
            int v = outputShape[i];
            if (v == -1)
            {
                EnsureEq(stretch, -1);
                stretch = i;
                continue;
            }
            EnsureMsg(v >= 0, "output shape contains negative dimension");
            if (v != 0) nonZeroOutput *= v;
            numOutput *= v;
        }
        if (stretch != -1)
        {
            if (numInput == 0 && numOutput != 0) outputShape[stretch] = 0;
            else outputShape[stretch] = checked((int)(nonZeroInput / nonZeroOutput));
            numOutput *= outputShape[stretch];
        }
        EnsureMsg(numInput == numOutput, $"num_input_elements != num_output_elements ({numInput} != {numOutput})");
    }

    private static TfLiteStatus ResizeOutput(TfLiteContext c, TfLiteNode n)
    {
        var requested = GetOutputShape(c, n);
        Span<int> shape = requested.Length <= 16 ? stackalloc int[requested.Length] : new int[requested.Length];
        requested.CopyTo(shape);
        var input = GetInput(c, n, 0);
        ResolveOutputShape(input.Dims, shape);
        var output = GetOutput(c, n, 0);
        // Port note: skip the int[] allocation when the shape is unchanged (the common per-invoke case
        // for runtime shape tensors); ResizeTensor would only reassign Dims here.
        if (output.Type != TfLiteType.String && output.Data != null && output.Dims.AsSpan().SequenceEqual(shape) &&
            Subgraph.BytesRequired(output.Type, shape) == output.Bytes)
            return TfLiteStatus.Ok;
        return c.ResizeTensor(output, shape.ToArray());
    }

    private static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n)
    {
        Ensure(n.Inputs.Length == 1 || n.Inputs.Length == 2);
        EnsureEq(NumOutputs(n), 1);
        var data = (OpData)n.UserData!;
        data.OutputPtr = 0;
        var output = GetOutput(c, n, 0);
        var input = GetInput(c, n, 0);
        // Always postpone sizing string tensors: their memory is only known once the content is.
        if (output.Type == TfLiteType.String)
        {
            data.OutputShapeKnown = true;
            return TfLiteStatus.Ok;
        }
        var shape = n.Inputs.Length == 2 ? GetOptionalInputTensor(c, n, 1) : null;
        if (n.Inputs.Length == 1 || shape == null || IsConstantOrPersistentTensor(shape))
        {
            data.OutputShapeKnown = true;
            if (IsConstantOrPersistentTensor(input))
            {
                SetTensorToPersistentRo(output);
                var s = ResizeOutput(c, n);
                if (s != TfLiteStatus.Ok) return s;
                data.OutputPtr = (nint)output.Data;
                Buffer.MemoryCopy(input.Data, output.Data, output.Bytes, input.Bytes);
                return TfLiteStatus.Ok;
            }
            return ResizeOutput(c, n);
        }
        data.OutputShapeKnown = false;
        if (output.AllocationType == TfLiteAllocationType.ArenaRw) output.Bytes = input.Bytes;
        return TfLiteStatus.OutputShapeNotKnown;
    }

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n)
    {
        var data = (OpData)n.UserData!;
        var input = GetInput(c, n, 0);
        var output = GetOutput(c, n, 0);
        if (!data.OutputShapeKnown)
        {
            if (output.Data != input.Data)
            {
                SetTensorToDynamic(output);
                var s = ResizeOutput(c, n);
                if (s != TfLiteStatus.Ok) return s;
            }
            else
            {
                byte* keep = input.Data;
                var s = ResizeOutput(c, n);
                if (s != TfLiteStatus.Ok) return s;
                output.Data = keep;
            }
        }
        if (output.Type == TfLiteType.String)
        {
            // String tensors never get memory from ResizeOutput: same bytes as the input.
            SetTensorToDynamic(output);
            var s = ResizeOutput(c, n);
            if (s != TfLiteStatus.Ok) return s;
            StringOps.CopyBuffer(input, output);
            return TfLiteStatus.Ok;
        }
        if (data.OutputPtr == (nint)output.Data) return TfLiteStatus.Ok;
        ShapeHelpers.CopyIfDifferent(input, output);
        return TfLiteStatus.Ok;
    }
}

// ------------------------------------------------------------------- SQUEEZE / EXPAND_DIMS
public static class SqueezeKernel
{
    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 1);
            var p = (TfLiteSqueezeParams)n.BuiltinData!;
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            int rank = input.Dims.Length;
            Ensure(rank <= 8);
            Span<bool> sq = stackalloc bool[8];
            int numSqueezed = 0;
            if (p.SqueezeDims.Length == 0)
            {
                for (int i = 0; i < rank; i++) if (input.Dims[i] == 1) { sq[i] = true; numSqueezed++; }
            }
            else
            {
                foreach (int d in p.SqueezeDims)
                {
                    int cur = d < 0 ? d + rank : d;
                    Ensure(cur >= 0 && cur < rank && input.Dims[cur] == 1);
                    if (!sq[cur]) numSqueezed++;
                    sq[cur] = true;
                }
            }
            var outDims = new int[rank - numSqueezed];
            for (int i = 0, o = 0; i < rank; i++) if (!sq[i]) outDims[o++] = input.Dims[i];
            return c.ResizeTensor(output, outDims);
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            // squeeze.cc: strings are copied one by one, which reproduces the whole buffer.
            if (input.Type == TfLiteType.String) StringOps.CopyBuffer(input, GetOutput(c, n, 0));
            else ShapeHelpers.CopyIfDifferent(input, GetOutput(c, n, 0));
            return TfLiteStatus.Ok;
        },
        InplaceOperator = TfLiteInPlaceOp.Input0Shared | TfLiteInPlaceOp.DataUnmodified,
    };
}

public static class ExpandDimsKernel
{
    private static TfLiteStatus ExpandTensorDim(TfLiteContext c, TfLiteTensor input, int axis, TfLiteTensor output)
    {
        int rank = input.Dims.Length;
        if (axis < 0) axis = rank + 1 + axis;
        Ensure(axis <= rank);
        Ensure(axis >= 0);
        var outDims = new int[rank + 1];
        for (int i = 0; i < outDims.Length; i++)
            outDims[i] = i < axis ? input.Dims[i] : i == axis ? 1 : input.Dims[i - 1];
        return c.ResizeTensor(output, outDims);
    }

    private static int AxisValue(TfLiteTensor axis)
    {
        EnsureEq(axis.NumElements, 1L);
        return (int)ShapeHelpers.ReadScalarInt(axis);
    }

    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var axis = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            output.Type = input.Type;
            if (IsConstantOrPersistentTensor(axis))
                return ExpandTensorDim(c, input, AxisValue(axis), output);
            SetTensorToDynamic(output);
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var axis = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            if (IsDynamicTensor(output))
            {
                var s = ExpandTensorDim(c, input, AxisValue(axis), output);
                if (s != TfLiteStatus.Ok) return s;
            }
            ShapeHelpers.CopyIfDifferent(input, output);
            return TfLiteStatus.Ok;
        },
        InplaceOperator = TfLiteInPlaceOp.Input0Shared | TfLiteInPlaceOp.DataUnmodified,
    };
}

// ------------------------------------------------------------------- SHAPE / RANK / ZEROS_LIKE
public static unsafe class ShapeKernel
{
    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            var p = (TfLiteShapeParams)n.BuiltinData!;
            output.Type = p.OutType switch
            {
                TfLiteType.Int32 => TfLiteType.Int32,
                TfLiteType.Int64 => TfLiteType.Int64,
                _ => throw new TfLiteException($"Unknown shape output data type: {p.OutType}"),
            };
            SetTensorToPersistentRo(output);
            var s = c.ResizeTensor(output, [input.Dims.Length]);
            if (s != TfLiteStatus.Ok) return s;
            for (int i = 0; i < input.Dims.Length; i++)
            {
                if (output.Type == TfLiteType.Int32) ((int*)output.Data)[i] = input.Dims[i];
                else ((long*)output.Data)[i] = input.Dims[i];
            }
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) => TfLiteStatus.Ok,
    };
}

public static unsafe class RankKernel
{
    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            output.Type = TfLiteType.Int32;
            SetTensorToPersistentRo(output);
            var s = c.ResizeTensor(output, []);
            if (s != TfLiteStatus.Ok) return s;
            *(int*)output.Data = input.Dims.Length;
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) => TfLiteStatus.Ok,
    };
}

public static unsafe class ZerosLikeKernel
{
    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            output.Type = input.Type;
            return c.ResizeTensor(output, CopyDims(input));
        },
        Invoke = (c, n) =>
        {
            var output = GetOutput(c, n, 0);
            if (output.Type is not (TfLiteType.Int64 or TfLiteType.Int32 or TfLiteType.Float32))
                return UnsupportedType(output.Type, "ZEROS_LIKE");
            output.AsBytes().Clear();
            return TfLiteStatus.Ok;
        },
    };
}

// ------------------------------------------------------------------- CAST
public static unsafe class CastKernel
{
    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            if (output.Type == TfLiteType.NoType) output.Type = TfLiteType.Float32;
            return c.ResizeTensor(output, CopyDims(input));
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            long count = input.NumElements;
            EnsureEq(count, output.NumElements);
            if (PackedInt.IsPacked(output.Type))
            {
                // castFloatToInt4 / Int2 / Uint4: clamp to the type's range, truncate, pack.
                if (input.Type != TfLiteType.Float32) throw new TfLiteException($"Cast: unsupported output type {output.Type.GetName()}");
                var (lo, hi) = output.Type switch { TfLiteType.Int4 => (-8f, 7f), TfLiteType.Int2 => (-2f, 1f), _ => (0f, 15f) };
                output.AsBytes().Clear();
                float* x = (float*)input.Data;
                for (long i = 0; i < count; i++)
                {
                    // std::max(lo, std::min(hi, x)) (a NaN input gives hi).
                    float m = x[i] < hi ? x[i] : hi;
                    PackedInt.OrInto(output.Data, output.Type, i, (sbyte)(lo < m ? m : lo));
                }
                return TfLiteStatus.Ok;
            }
            if (PackedInt.IsPacked(input.Type))
            {
                for (long i = 0; i < count; i++)
                    Write(output, i, new Val(0, PackedInt.Get(input.Data, input.Type, i), 0, 1));
                return TfLiteStatus.Ok;
            }
            if (input.Type == TfLiteType.Float32 && output.Type == TfLiteType.Float16 && XnnF32ToF16NoF16C(c, input))
            {
                XnnHalfUnary.NarrowNoF16C((float*)input.Data, (ushort*)output.Data, count);
                return TfLiteStatus.Ok;
            }
            for (long i = 0; i < count; i++)
                Write(output, i, Read(input, i));
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>
    /// Port note: upstream's default CPU path delegates a CAST of a dynamic float32 tensor to float16 to XNNPACK
    /// (xnn_unary_convert, tflite/delegates/xnnpack/xnnpack_delegate.cc VisitUnaryNode). Its x86 kernels without F16C
    /// (src/f32-f16-vcvt/{avx,sse41,sse2}.c.in: integer and scaled-float tricks) give every NaN the half 0x7E00 with
    /// the input's sign; the F16C / AVX-512 kernels (vcvtps2ph) keep the top payload bits like <c>(Half)x</c>, and all
    /// other values round alike on every tier (checked per tier against XNNPACK on every float32 input). .NET exposes
    /// F16C only together with AVX2, so the port keys the canonical NaN on x86 without AVX2 (an AVX CPU with F16C but
    /// no AVX2, e.g. Ivy Bridge, would run XNNPACK's f16c kernel there).
    /// </summary>
    private static bool XnnF32ToF16NoF16C(TfLiteContext c, TfLiteTensor input) =>
        XnnHalfUnary.Fp32Fallback && !c.CpuBackendContext.ExactRequantization && !IsConstantTensor(input) && input.Dims.Length <= 6;


    /// <summary>A value carried with enough precision for any source type.</summary>
    private readonly struct Val(double d, long l, ulong u, int kind)
    {
        public readonly double D = d; public readonly long L = l; public readonly ulong U = u;
        public readonly int Kind = kind; // 0 float, 1 signed, 2 unsigned, 3 bool
    }

    private static Val Read(TfLiteTensor t, long i) => t.Type switch
    {
        TfLiteType.Float32 => new(((float*)t.Data)[i], 0, 0, 0),
        TfLiteType.Float64 => new(((double*)t.Data)[i], 0, 0, 0),
        TfLiteType.Float16 => new((double)((Half*)t.Data)[i], 0, 0, 0),
        TfLiteType.BFloat16 => new(BitConverter.Int32BitsToSingle(((ushort*)t.Data)[i] << 16), 0, 0, 0),
        TfLiteType.Int8 => new(0, ((sbyte*)t.Data)[i], 0, 1),
        TfLiteType.Int16 => new(0, ((short*)t.Data)[i], 0, 1),
        TfLiteType.Int32 => new(0, ((int*)t.Data)[i], 0, 1),
        TfLiteType.Int64 => new(0, ((long*)t.Data)[i], 0, 1),
        TfLiteType.UInt8 => new(0, 0, ((byte*)t.Data)[i], 2),
        TfLiteType.UInt16 => new(0, 0, ((ushort*)t.Data)[i], 2),
        TfLiteType.UInt32 => new(0, 0, ((uint*)t.Data)[i], 2),
        TfLiteType.UInt64 => new(0, 0, ((ulong*)t.Data)[i], 2),
        TfLiteType.Bool => new(0, 0, ((byte*)t.Data)[i] != 0 ? 1UL : 0UL, 3),
        _ => throw new TfLiteException($"Cast: unsupported input type {t.Type.GetName()}"),
    };

    // static_cast semantics: float->int truncates toward zero; int->int wraps (two's complement).
    private static long AsLong(Val v) => v.Kind switch { 0 => (long)v.D, 1 => v.L, _ => unchecked((long)v.U) };
    private static double AsDouble(Val v) => v.Kind switch { 0 => v.D, 1 => v.L, _ => v.U };
    private static float AsFloat(Val v) => v.Kind == 0 ? (float)v.D : v.Kind == 1 ? (float)v.L : (float)v.U;
    private static bool AsBool(Val v) => v.Kind switch { 0 => v.D != 0, 1 => v.L != 0, _ => v.U != 0 };

    private static void Write(TfLiteTensor t, long i, Val v)
    {
        unchecked
        {
            switch (t.Type)
            {
                case TfLiteType.Float32: ((float*)t.Data)[i] = v.Kind == 0 ? (float)v.D : v.Kind == 1 ? (float)v.L : (float)v.U; break;
                case TfLiteType.Float64: ((double*)t.Data)[i] = AsDouble(v); break;
                // copyCastToFloat16 / copyCastToBFloat16: static_cast<float> first, then round to the 16-bit format.
                case TfLiteType.Float16: ((ushort*)t.Data)[i] = HalfUtil.FloatToF16(AsFloat(v)); break;
                case TfLiteType.BFloat16: ((ushort*)t.Data)[i] = HalfUtil.FloatToBF16(AsFloat(v)); break;
                case TfLiteType.Int8: ((sbyte*)t.Data)[i] = (sbyte)AsLong(v); break;
                case TfLiteType.Int16: ((short*)t.Data)[i] = (short)AsLong(v); break;
                case TfLiteType.Int32: ((int*)t.Data)[i] = (int)AsLong(v); break;
                case TfLiteType.Int64: ((long*)t.Data)[i] = AsLong(v); break;
                case TfLiteType.UInt8: ((byte*)t.Data)[i] = (byte)AsLong(v); break;
                case TfLiteType.UInt16: ((ushort*)t.Data)[i] = (ushort)AsLong(v); break;
                case TfLiteType.UInt32: ((uint*)t.Data)[i] = (uint)AsLong(v); break;
                case TfLiteType.UInt64: ((ulong*)t.Data)[i] = v.Kind == 2 ? v.U : (ulong)AsLong(v); break;
                case TfLiteType.Bool: ((byte*)t.Data)[i] = AsBool(v) ? (byte)1 : (byte)0; break;
                default: throw new TfLiteException($"Cast: unsupported output type {t.Type.GetName()}");
            }
        }
    }
}

// ------------------------------------------------------------------- FILL / RANGE
public static unsafe class FillKernel
{
    private static TfLiteStatus ResizeOutput(TfLiteContext c, TfLiteTensor dims, TfLiteTensor output)
    {
        int[] shape = ShapeHelpers.ReadInts(dims);
        foreach (int d in shape) EnsureMsg(d >= 0, "Fill dimensions must be >= 0");
        return c.ResizeTensor(output, shape);
    }

    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var dims = GetInput(c, n, 0);
            var value = GetInput(c, n, 1);
            EnsureEq(NumDimensions(dims), 1);
            Ensure(dims.Type is TfLiteType.Int32 or TfLiteType.Int64);
            EnsureEq(NumDimensions(value), 0);
            var output = GetOutput(c, n, 0);
            output.Type = value.Type;
            if (IsConstantOrPersistentTensor(dims)) return ResizeOutput(c, dims, output);
            SetTensorToDynamic(output);
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var dims = GetInput(c, n, 0);
            var value = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            if (IsDynamicTensor(output))
            {
                var s = ResizeOutput(c, dims, output);
                if (s != TfLiteStatus.Ok) return s;
            }
            if (value.Type == TfLiteType.String)
            {
                StringOps.Fill(value, output);
                return TfLiteStatus.Ok;
            }
            int es = ShapeHelpers.ElementSize(output);
            long count = output.NumElements;
            for (long i = 0; i < count; i++) Buffer.MemoryCopy(value.Data, output.Data + i * es, es, es);
            return TfLiteStatus.Ok;
        },
    };
}

public static unsafe class RangeKernel
{
    private static int GetSize<T>(T start, T limit, T delta) where T : INumber<T>
    {
        Ensure(delta != T.Zero);
        Ensure((start >= limit && delta < T.Zero) || (start <= limit && delta > T.Zero));
        if (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            return int.CreateTruncating(Math.Ceiling(Math.Abs(double.CreateTruncating((limit - start) / delta))));
        T absDelta = T.Abs(delta);
        return int.CreateTruncating((T.Abs(limit - start) + absDelta - T.One) / absDelta);
    }

    private static int Size(TfLiteTensor start, TfLiteTensor limit, TfLiteTensor delta) => start.Type switch
    {
        TfLiteType.Int32 => GetSize(*(int*)start.Data, *(int*)limit.Data, *(int*)delta.Data),
        TfLiteType.Int64 => GetSize(*(long*)start.Data, *(long*)limit.Data, *(long*)delta.Data),
        TfLiteType.Float32 => GetSize(*(float*)start.Data, *(float*)limit.Data, *(float*)delta.Data),
        _ => throw new TfLiteException($"Unknown index output data type: {start.Type.GetName()}"),
    };

    private static void Calc<T>(TfLiteTensor start, TfLiteTensor delta, TfLiteTensor output) where T : unmanaged, INumber<T>
    {
        T v = *(T*)start.Data, d = *(T*)delta.Data;
        var o = output.AsSpan<T>();
        for (int i = 0; i < o.Length; i++) { o[i] = v; v += d; }
    }

    private static TfLiteStatus EvalImpl(TfLiteContext c, TfLiteNode n)
    {
        var start = GetInput(c, n, 0); var limit = GetInput(c, n, 1); var delta = GetInput(c, n, 2);
        var output = GetOutput(c, n, 0);
        if (IsDynamicTensor(output))
        {
            var s = c.ResizeTensor(output, [Size(start, limit, delta)]);
            if (s != TfLiteStatus.Ok) return s;
        }
        switch (output.Type)
        {
            case TfLiteType.Int32: Calc<int>(start, delta, output); break;
            case TfLiteType.Int64: Calc<long>(start, delta, output); break;
            case TfLiteType.Float32: Calc<float>(start, delta, output); break;
            default: return UnsupportedType(output.Type, "RANGE");
        }
        return TfLiteStatus.Ok;
    }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new NoopOpData(),
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 3);
            EnsureEq(NumOutputs(n), 1);
            var start = GetInput(c, n, 0); var limit = GetInput(c, n, 1); var delta = GetInput(c, n, 2);
            EnsureEq(NumDimensions(start), 0);
            EnsureEq(NumDimensions(limit), 0);
            EnsureEq(NumDimensions(delta), 0);
            var dtype = start.Type;
            Ensure(dtype is TfLiteType.Float32 or TfLiteType.Int32 or TfLiteType.Int64);
            EnsureTypesEq(limit.Type, dtype);
            EnsureTypesEq(delta.Type, dtype);
            var output = GetOutput(c, n, 0);
            output.Type = dtype;
            var data = (NoopOpData)n.UserData!;
            if (IsConstantOrPersistentTensor(start) && IsConstantOrPersistentTensor(limit) && IsConstantOrPersistentTensor(delta))
                return ShapeHelpers.FoldConstant(c, n, output, [Size(start, limit, delta)], EvalImpl, data);
            data.Noop = false;
            SetTensorToDynamic(output);
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) => ((NoopOpData)n.UserData!).Noop ? TfLiteStatus.Ok : EvalImpl(c, n),
    };
}

// ------------------------------------------------------------------- CONCATENATION / PACK / UNPACK / SPLIT
public static unsafe class ConcatenationKernel
{
    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new NoopOpData(),
        Prepare = Prepare,
        Invoke = (c, n) => ((NoopOpData)n.UserData!).Noop ? TfLiteStatus.Ok : EvalImpl(c, n),
    };

    private static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n)
    {
        var p = (TfLiteConcatenationParams)n.BuiltinData!;
        int numInputs = n.Inputs.Length;
        var t0 = GetInput(c, n, 0);
        var output = GetOutput(c, n, 0);
        int axis = p.Axis;
        if (axis < 0) axis += t0.Dims.Length;
        Ensure(axis >= 0);
        Ensure(axis < t0.Dims.Length || t0.Dims.Length == 0 && axis == 0);
        EnsureEq((int)p.Activation, (int)TfLiteFusedActivation.None);
        var inputType = t0.Type;
        if (t0.Dims.Length == 0)
        {
            // Concatenating scalars: upstream produces a 1-D output of length num_inputs.
            for (int i = 0; i < numInputs; i++) EnsureEq(GetInput(c, n, i).Dims.Length, 0);
            output.Type = inputType;
            var data0 = (NoopOpData)n.UserData!;
            bool allConst0 = true;
            for (int i = 0; i < numInputs; i++) allConst0 &= IsConstantOrPersistentTensor(GetInput(c, n, i));
            if (allConst0) return ShapeHelpers.FoldConstant(c, n, output, [numInputs], EvalImpl, data0);
            data0.Noop = false;
            return c.ResizeTensor(output, [numInputs]);
        }
        int sumAxis = t0.Dims[axis];
        for (int i = 1; i < numInputs; i++)
        {
            var t = GetInput(c, n, i);
            EnsureEq(t.Dims.Length, t0.Dims.Length);
            EnsureTypesEq(t.Type, inputType);
            for (int d = 0; d < t0.Dims.Length; d++)
            {
                if (d == axis) sumAxis += t.Dims[axis];
                else EnsureEq(t.Dims[d], t0.Dims[d]);
            }
        }
        var outSize = CopyDims(t0);
        outSize[axis] = sumAxis;
        EnsureTypesEq(output.Type, inputType);
        if (inputType == TfLiteType.Int8)
        {
            // No re-scaling for int8 (upstream restriction); uint8 inputs are rescaled in Eval.
            for (int i = 0; i < numInputs; i++)
            {
                var t = GetInput(c, n, i);
                EnsureEq(t.Params.Scale, output.Params.Scale);
                EnsureEq(t.Params.ZeroPoint, output.Params.ZeroPoint);
            }
        }
        if (inputType == TfLiteType.Int16)
        {
            for (int i = 0; i < numInputs; i++) EnsureEq(GetInput(c, n, i).Params.ZeroPoint, 0);
            EnsureEq(output.Params.ZeroPoint, 0);
        }
        var data = (NoopOpData)n.UserData!;
        bool allConst = true;
        for (int i = 0; i < numInputs; i++) allConst &= IsConstantOrPersistentTensor(GetInput(c, n, i));
        if (allConst) return ShapeHelpers.FoldConstant(c, n, output, outSize, EvalImpl, data);
        data.Noop = false;
        return c.ResizeTensor(output, outSize);
    }

    private static TfLiteStatus EvalImpl(TfLiteContext c, TfLiteNode n)
    {
        var p = (TfLiteConcatenationParams)n.BuiltinData!;
        var output = GetOutput(c, n, 0);
        int rank = output.Dims.Length;
        int axis = p.Axis < 0 ? p.Axis + rank : p.Axis;
        if (GetInput(c, n, 0).Dims.Length == 0) axis = 0;
        int es = ShapeHelpers.ElementSize(output);
        long outer = 1;
        for (int i = 0; i < axis; i++) outer *= output.Dims[i];
        long baseInner = 1;
        for (int i = axis + 1; i < rank; i++) baseInner *= output.Dims[i];
        byte* dst = output.Data;
        int numIn = n.Inputs.Length;
        int threads = c.CpuBackendContext?.EffectiveNumThreads ?? 1;
        long totalBytes = output.NumElements * es;
        if (outer > 1 && numIn <= 64 && (output.Type != TfLiteType.UInt8 || !NeedsRescale(c, n, output)))
        {
            // Port note: upstream copies serially; rows of the outer dimension are split across the CPU
            // backend's threads (with the same static row assignment as the surrounding ops, which keeps each
            // row in the cache of the core that produced it and will consume it). Same bytes either way.
            byte** srcs = stackalloc byte*[numIn];
            long* sizes = stackalloc long[numIn];
            long rowBytes = 0;
            for (int k = 0; k < numIn; k++)
            {
                var t = GetInput(c, n, k);
                srcs[k] = t.Data;
                sizes[k] = (t.Dims.Length == 0 ? 1 : t.Dims[axis]) * baseInner * es;
                rowBytes += sizes[k];
            }
            var task = new ConcatTask { Srcs = srcs, Sizes = sizes, Count = numIn, Dst = dst, RowBytes = rowBytes };
            if (threads > 1 && totalBytes >= 1 << 15 && outer >= threads) c.CpuBackendContext!.ExecuteRanges(threads, outer, ref task);
            else task.Run(0, outer);
            return TfLiteStatus.Ok;
        }
        for (long o = 0; o < outer; o++)
        {
            for (int k = 0; k < n.Inputs.Length; k++)
            {
                var t = GetInput(c, n, k);
                long copy = (t.Dims.Length == 0 ? 1 : t.Dims[axis]) * baseInner * es;
                if (output.Type == TfLiteType.UInt8 &&
                    (t.Params.ZeroPoint != output.Params.ZeroPoint || t.Params.Scale != output.Params.Scale))
                {
                    // reference_ops::ConcatenationWithScaling (uint8).
                    float scale = t.Params.Scale * (1.0f / output.Params.Scale);
                    float bias = -t.Params.ZeroPoint * scale;
                    byte* src = t.Data + o * copy;
                    for (long j = 0; j < copy; j++)
                    {
                        int v = (int)QuantizationUtil.TfLiteRound(src[j] * scale + bias) + output.Params.ZeroPoint;
                        dst[j] = (byte)Math.Max(Math.Min(255, v), 0);
                    }
                }
                else Buffer.MemoryCopy(t.Data + o * copy, dst, copy, copy);
                dst += copy;
            }
        }
        return TfLiteStatus.Ok;
    }

    private static bool NeedsRescale(TfLiteContext c, TfLiteNode n, TfLiteTensor output)
    {
        for (int k = 0; k < n.Inputs.Length; k++)
        {
            var t = GetInput(c, n, k);
            if (t.Params.ZeroPoint != output.Params.ZeroPoint || t.Params.Scale != output.Params.Scale) return true;
        }
        return false;
    }

    private struct ConcatTask : IRangeTask
    {
        public byte** Srcs;
        public long* Sizes;
        public int Count;
        public byte* Dst;
        public long RowBytes;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Run(long start, long end)
        {
            byte** srcs = Srcs;
            long* sizes = Sizes;
            int count = Count;
            byte* dst = Dst + start * RowBytes;
            for (long o = start; o < end; o++)
            {
                for (int k = 0; k < count; k++)
                {
                    long sz = sizes[k];
                    Buffer.MemoryCopy(srcs[k] + o * sz, dst, sz, sz);
                    dst += sz;
                }
            }
        }
    }
}

public static unsafe class PackKernel
{
    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            var p = (TfLitePackParams)n.BuiltinData!;
            EnsureEq(NumInputs(n), p.ValuesCount);
            EnsureEq(NumOutputs(n), 1);
            var input0 = GetInput(c, n, 0);
            int dims = input0.Dims.Length;
            int axis = p.Axis < 0 ? p.Axis + dims + 1 : p.Axis;
            Ensure(axis >= 0 && axis <= dims);
            for (int i = 1; i < p.ValuesCount; i++)
            {
                var t = GetInput(c, n, i);
                Ensure(HaveSameShapes(input0, t));
                EnsureTypesEq(input0.Type, t.Type);
            }
            var outShape = new int[dims + 1];
            for (int i = 0, j = 0; i < outShape.Length; i++)
                outShape[i] = i == axis ? p.ValuesCount : input0.Dims[j++];
            var output = GetOutput(c, n, 0);
            EnsureTypesEq(output.Type, input0.Type);
            return c.ResizeTensor(output, outShape);
        },
        Invoke = (c, n) =>
        {
            var p = (TfLitePackParams)n.BuiltinData!;
            var output = GetOutput(c, n, 0);
            int axis = p.Axis < 0 ? p.Axis + output.Dims.Length : p.Axis;
            int es = ShapeHelpers.ElementSize(output);
            long outer = 1, inner = 1;
            for (int i = 0; i < axis; i++) outer *= output.Dims[i];
            for (int i = axis + 1; i < output.Dims.Length; i++) inner *= output.Dims[i];
            long chunk = inner * es;
            for (int k = 0; k < p.ValuesCount; k++)
            {
                byte* src = GetInput(c, n, k).Data;
                for (long o = 0; o < outer; o++)
                    Buffer.MemoryCopy(src + o * chunk, output.Data + (o * p.ValuesCount + k) * chunk, chunk, chunk);
            }
            return TfLiteStatus.Ok;
        },
    };
}

public static unsafe class UnpackKernel
{
    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            var p = (TfLiteUnpackParams)n.BuiltinData!;
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), p.Num);
            var input = GetInput(c, n, 0);
            Ensure(input.NumElements > 0);
            int axis = p.Axis < 0 ? p.Axis + input.Dims.Length : p.Axis;
            Ensure(axis >= 0 && axis < input.Dims.Length);
            EnsureEq(p.Num, input.Dims[axis]);
            var outShape = new int[input.Dims.Length - 1];
            for (int i = 0, o = 0; i < input.Dims.Length; i++) if (i != axis) outShape[o++] = input.Dims[i];
            for (int i = 0; i < p.Num; i++)
            {
                var output = GetOutput(c, n, i);
                EnsureTypesEq(output.Type, input.Type);
                var s = c.ResizeTensor(output, (int[])outShape.Clone());
                if (s != TfLiteStatus.Ok) return s;
            }
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteUnpackParams)n.BuiltinData!;
            var input = GetInput(c, n, 0);
            int axis = p.Axis < 0 ? p.Axis + input.Dims.Length : p.Axis;
            int es = ShapeHelpers.ElementSize(input);
            long outer = 1, inner = 1;
            for (int i = 0; i < axis; i++) outer *= input.Dims[i];
            for (int i = axis + 1; i < input.Dims.Length; i++) inner *= input.Dims[i];
            long chunk = inner * es;
            for (int k = 0; k < p.Num; k++)
            {
                byte* dst = GetOutput(c, n, k).Data;
                for (long o = 0; o < outer; o++)
                    Buffer.MemoryCopy(input.Data + (o * p.Num + k) * chunk, dst + o * chunk, chunk, chunk);
            }
            return TfLiteStatus.Ok;
        },
    };
}

internal static unsafe class SplitHelpers
{
    /// <summary>Splits <paramref name="input"/> along <paramref name="axis"/> into the node outputs.</summary>
    public static void Split(TfLiteContext c, TfLiteNode n, TfLiteTensor input, int axis)
    {
        int es = ShapeHelpers.ElementSize(input);
        long outer = 1, inner = 1;
        for (int i = 0; i < axis; i++) outer *= input.Dims[i];
        for (int i = axis + 1; i < input.Dims.Length; i++) inner *= input.Dims[i];
        long inRow = input.Dims[axis] * inner * es;
        long offset = 0;
        for (int k = 0; k < n.Outputs.Length; k++)
        {
            var o = GetOutput(c, n, k);
            long chunk = o.Dims[axis] * inner * es;
            for (long r = 0; r < outer; r++)
                Buffer.MemoryCopy(input.Data + r * inRow + offset, o.Data + r * chunk, chunk, chunk);
            offset += chunk;
        }
    }
}

public static class SplitKernel
{
    private static TfLiteStatus ResizeOutputs(TfLiteContext c, TfLiteNode n, TfLiteTensor axisT, TfLiteTensor input, int numSplits)
    {
        int axis = (int)ShapeHelpers.ReadScalarInt(axisT);
        if (axis < 0) axis += input.Dims.Length;
        Ensure(axis >= 0 && axis < input.Dims.Length);
        int inputSize = input.Dims[axis];
        EnsureMsg(numSplits != 0 && inputSize % numSplits == 0, "Not an even split");
        int sliceSize = inputSize / numSplits;
        for (int i = 0; i < n.Outputs.Length; i++)
        {
            var shape = CopyDims(input);
            shape[axis] = sliceSize;
            var s = c.ResizeTensor(GetOutput(c, n, i), shape);
            if (s != TfLiteStatus.Ok) return s;
        }
        return TfLiteStatus.Ok;
    }

    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            var p = (TfLiteSplitParams)n.BuiltinData!;
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), p.NumSplits);
            var axis = GetInput(c, n, 0);
            var input = GetInput(c, n, 1);
            for (int i = 0; i < n.Outputs.Length; i++) GetOutput(c, n, i).Type = input.Type;
            if (IsConstantOrPersistentTensor(axis)) return ResizeOutputs(c, n, axis, input, p.NumSplits);
            for (int i = 0; i < n.Outputs.Length; i++) SetTensorToDynamic(GetOutput(c, n, i));
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteSplitParams)n.BuiltinData!;
            var axisT = GetInput(c, n, 0);
            var input = GetInput(c, n, 1);
            if (!IsConstantOrPersistentTensor(axisT))
            {
                var s = ResizeOutputs(c, n, axisT, input, p.NumSplits);
                if (s != TfLiteStatus.Ok) return s;
            }
            int axis = (int)ShapeHelpers.ReadScalarInt(axisT);
            if (axis < 0) axis += input.Dims.Length;
            SplitHelpers.Split(c, n, input, axis);
            return TfLiteStatus.Ok;
        },
    };
}

public static class SplitVKernel
{
    private static TfLiteStatus ResizeOutputs(TfLiteContext c, TfLiteNode n, TfLiteTensor input, TfLiteTensor sizeSplits, TfLiteTensor axisT)
    {
        int axis = (int)ShapeHelpers.ReadScalarInt(axisT);
        if (axis < 0) axis += input.Dims.Length;
        Ensure(axis >= 0 && axis < input.Dims.Length);
        int[] sizes = ShapeHelpers.ReadInts(sizeSplits);
        int minusOne = -1, sum = 0;
        for (int i = 0; i < sizes.Length; i++)
        {
            if (sizes[i] == -1)
            {
                EnsureMsg(minusOne == -1, "The size_splits contains more than one -1.");
                minusOne = i;
            }
            else sum += sizes[i];
        }
        int inputSize = input.Dims[axis];
        if (minusOne != -1) sizes[minusOne] = inputSize - sum;
        else EnsureEq(sum, inputSize);
        for (int i = 0; i < n.Outputs.Length; i++)
        {
            var shape = CopyDims(input);
            shape[axis] = sizes[i];
            var s = c.ResizeTensor(GetOutput(c, n, i), shape);
            if (s != TfLiteStatus.Ok) return s;
        }
        return TfLiteStatus.Ok;
    }

    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 3);
            var input = GetInput(c, n, 0);
            var sizeSplits = GetInput(c, n, 1);
            var axis = GetInput(c, n, 2);
            EnsureEq(NumDimensions(sizeSplits), 1);
            EnsureEq((long)NumOutputs(n), sizeSplits.NumElements);
            for (int i = 0; i < n.Outputs.Length; i++) GetOutput(c, n, i).Type = input.Type;
            if (IsConstantOrPersistentTensor(sizeSplits) && IsConstantOrPersistentTensor(axis))
                return ResizeOutputs(c, n, input, sizeSplits, axis);
            for (int i = 0; i < n.Outputs.Length; i++) SetTensorToDynamic(GetOutput(c, n, i));
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var sizeSplits = GetInput(c, n, 1);
            var axisT = GetInput(c, n, 2);
            if (IsDynamicTensor(GetOutput(c, n, 0)))
            {
                var s = ResizeOutputs(c, n, input, sizeSplits, axisT);
                if (s != TfLiteStatus.Ok) return s;
            }
            int axis = (int)ShapeHelpers.ReadScalarInt(axisT);
            if (axis < 0) axis += input.Dims.Length;
            SplitHelpers.Split(c, n, input, axis);
            return TfLiteStatus.Ok;
        },
    };
}

// ------------------------------------------------------------------- TILE / BROADCAST_TO
public static unsafe class TileKernel
{
    private static int[] OutputShape(TfLiteTensor input, TfLiteTensor multipliers)
    {
        int[] m = ShapeHelpers.ReadInts(multipliers);
        EnsureEq(m.Length, input.Dims.Length);
        var shape = new int[m.Length];
        for (int i = 0; i < m.Length; i++)
        {
            EnsureMsg(m[i] >= 0, "Tile multipliers must be non-negative");
            shape[i] = checked(input.Dims[i] * m[i]);
        }
        return shape;
    }

    private static TfLiteStatus EvalImpl(TfLiteContext c, TfLiteNode n)
    {
        var input = GetInput(c, n, 0);
        var multipliers = GetInput(c, n, 1);
        var output = GetOutput(c, n, 0);
        if (IsDynamicTensor(output))
        {
            var s = c.ResizeTensor(output, OutputShape(input, multipliers));
            if (s != TfLiteStatus.Ok) return s;
        }
        if (output.NumElements == 0) return TfLiteStatus.Ok;
        int es = ShapeHelpers.ElementSize(input);
        Span<int> m = ShapeHelpers.ReadInts(multipliers, stackalloc int[Math.Max((int)multipliers.NumElements, 1)]);
        if (input.Dims.Length == 0)
        {
            Buffer.MemoryCopy(input.Data, output.Data, es, es);
            return TfLiteStatus.Ok;
        }
        TileOneDimension(input.Dims, input.Data, m, output.Data, 0, es);
        return TfLiteStatus.Ok;
    }

    /// <summary>Port of tile.cc TileOneDimension: returns (input bytes consumed, output bytes produced).</summary>
    private static (long, long) TileOneDimension(int[] inDims, byte* inData, ReadOnlySpan<int> multipliers, byte* outData, int dimension, int es)
    {
        int dimSize = inDims[dimension];
        if (dimension == inDims.Length - 1)
        {
            long bytes = (long)dimSize * es;
            CopyMultipleTimes(inData, bytes, multipliers[dimension], outData);
            return (bytes, bytes * multipliers[dimension]);
        }
        long totalStrideIn = 0, totalTiledOut = 0;
        byte* copyFrom = inData;
        byte* copyTo = outData;
        for (int i = 0; i < dimSize; i++)
        {
            var (strideIn, tiledOut) = TileOneDimension(inDims, copyFrom, multipliers, copyTo, dimension + 1, es);
            copyFrom += strideIn;
            copyTo += tiledOut;
            totalStrideIn += strideIn;
            totalTiledOut += tiledOut;
        }
        CopyMultipleTimes(outData, totalTiledOut, multipliers[dimension] - 1, outData + totalTiledOut);
        return (totalStrideIn, totalTiledOut * multipliers[dimension]);
    }

    private static void CopyMultipleTimes(byte* src, long bytes, int times, byte* dst)
    {
        for (int i = 0; i < times; i++) { Buffer.MemoryCopy(src, dst, bytes, bytes); dst += bytes; }
    }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new NoopOpData(),
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            EnsureTypesEq(input.Type, output.Type);
            var multipliers = GetInput(c, n, 1);
            Ensure(multipliers.Type is TfLiteType.Int32 or TfLiteType.Int64);
            var data = (NoopOpData)n.UserData!;
            data.Noop = false;
            if (IsConstantOrPersistentTensor(multipliers))
            {
                if (IsConstantOrPersistentTensor(input))
                    return ShapeHelpers.FoldConstant(c, n, output, OutputShape(input, multipliers), EvalImpl, data);
                return c.ResizeTensor(output, OutputShape(input, multipliers));
            }
            SetTensorToDynamic(output);
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) => ((NoopOpData)n.UserData!).Noop ? TfLiteStatus.Ok : StringOps.Dispatch(c, n, EvalImpl),
    };
}

public static unsafe class BroadcastToKernel
{
    private static TfLiteStatus ResizeOutput(TfLiteContext c, TfLiteTensor input, TfLiteTensor shapeT, TfLiteTensor output)
    {
        int[] shape = ShapeHelpers.ReadInts(shapeT);
        EnsureMsg(input.Dims.Length <= shape.Length, "Output shape must be broadcastable from input shape.");
        EnsureMsg(shape.Length <= 8, "BroadcastTo only supports 1-8D tensor.");
        int extra = shape.Length - input.Dims.Length;
        for (int i = extra; i < shape.Length; i++)
            EnsureMsg(input.Dims[i - extra] == 1 || input.Dims[i - extra] == shape[i], "Output shape must be broadcastable from input shape.");
        return c.ResizeTensor(output, shape);
    }

    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var shape = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            output.Type = input.Type;
            if (IsConstantOrPersistentTensor(shape)) return ResizeOutput(c, input, shape, output);
            SetTensorToDynamic(output);
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var shape = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            if (IsDynamicTensor(output))
            {
                var s = ResizeOutput(c, input, shape, output);
                if (s != TfLiteStatus.Ok) return s;
            }
            BroadcastCopy(input, output);
            return TfLiteStatus.Ok;
        },
    };

    internal static void BroadcastCopy(TfLiteTensor input, TfLiteTensor output)
    {
        int es = ShapeHelpers.ElementSize(input);
        int rank = output.Dims.Length;
        long total = output.NumElements;
        if (total == 0) return;
        Span<long> st = stackalloc long[Math.Max(rank, 1)];
        Elementwise.BroadcastStrides(input.Dims, output.Dims, st[..rank]);
        Span<int> idx = stackalloc int[Math.Max(rank, 1)];
        byte* dst = output.Data;
        for (long i = 0; i < total; i++)
        {
            long off = 0;
            for (int d = 0; d < rank; d++) off += idx[d] * st[d];
            Buffer.MemoryCopy(input.Data + off * es, dst + i * es, es, es);
            for (int d = rank - 1; d >= 0; d--)
            {
                if (++idx[d] < output.Dims[d]) break;
                idx[d] = 0;
            }
        }
    }
}

// ------------------------------------------------------------------- TRANSPOSE
public static unsafe class TransposeKernel
{
    private static TfLiteStatus ResizeOutput(TfLiteContext c, TfLiteTensor input, TfLiteTensor permT, TfLiteTensor output)
    {
        int[] perm = ShapeHelpers.ReadInts(permT);
        int dims = input.Dims.Length;
        EnsureMsg(perm.Length == dims, "Transpose op expects perm length to equal input rank.");
        var shape = new int[dims];
        for (int i = 0; i < dims; i++)
        {
            int p = perm[i] < 0 ? perm[i] + dims : perm[i];
            EnsureMsg(p >= 0 && p < dims, "Transpose op permutations array is out of bounds.");
            shape[i] = input.Dims[p];
        }
        return c.ResizeTensor(output, shape);
    }

    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var perm = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            EnsureMsg(input.Dims.Length <= 6, "Transpose op only supports 1D-6D input arrays.");
            EnsureTypesEq(input.Type, output.Type);
            if (!IsConstantOrPersistentTensor(perm))
            {
                SetTensorToDynamic(output);
                return TfLiteStatus.Ok;
            }
            return ResizeOutput(c, input, perm, output);
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var permT = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            if (IsDynamicTensor(output))
            {
                var s = ResizeOutput(c, input, permT, output);
                if (s != TfLiteStatus.Ok) return s;
            }
            Span<int> perm = ShapeHelpers.ReadInts(permT, stackalloc int[Math.Max((int)permT.NumElements, 1)]);
            for (int i = 0; i < perm.Length; i++) if (perm[i] < 0) perm[i] += perm.Length;
            Transpose(input, output, perm, c.CpuBackendContext);
            return TfLiteStatus.Ok;
        },
    };

    internal static void Transpose(TfLiteTensor input, TfLiteTensor output, ReadOnlySpan<int> perm, CpuBackendContext? ctx)
    {
        int es = ShapeHelpers.ElementSize(input);
        int rank = input.Dims.Length;
        long total = output.NumElements;
        if (total == 0) return;
        Span<long> inStrides = stackalloc long[rank];
        ShapeHelpers.Strides(input.Dims, inStrides);
        // Strides of the input traversed in output order.
        Span<long> st = stackalloc long[rank];
        for (int i = 0; i < rank; i++) st[i] = inStrides[perm[i]];
        int[] outDims = output.Dims;
        if (rank == 2 && es == 4)
        {
            Transpose2D((uint*)input.Data, (uint*)output.Data, input.Dims[0], input.Dims[1]);
            return;
        }
        if (rank == 0)
        {
            Buffer.MemoryCopy(input.Data, output.Data, es, es);
            return;
        }
        EnsureMsg(rank <= TransposeArgs.MaxRank, "TRANSPOSE: rank too large.");
        var args = new TransposeArgs { Src = input.Data, Dst = output.Data, Es = es, Rank = rank };
        for (int i = 0; i < rank; i++) { args.St[i] = st[i]; args.Dims[i] = outDims[i]; }
        if (es == 4 && rank >= 3 && st[rank - 2] == 1 && st[rank - 1] != 1 && outDims[rank - 1] >= 8 && outDims[rank - 2] >= 8)
        {
            // The output's second-innermost axis walks the input contiguously (e.g. [B, T, H, D] -> [B, H, D, T]): each
            // output matrix is a 2-D transpose of a strided input block; blocked so both sides stay in cache lines.
            long mats = total / ((long)outDims[rank - 1] * outDims[rank - 2]);
            var bt = new BlockTransposeTask { A = args };
            int bthreads = ctx?.EffectiveNumThreads ?? 1;
            if (bthreads > 1 && total * es >= 1 << 16 && mats >= 2) ctx!.ExecuteRanges((int)Math.Min(bthreads, mats), mats, ref bt);
            else bt.Run(0, mats);
            return;
        }
        // Rows of the output: whole innermost runs (copied contiguously when the innermost axis is preserved).
        long rows = total / outDims[rank - 1];
        int threads = ctx?.EffectiveNumThreads ?? 1;
        // Port note: upstream's transpose is single-threaded; rows are split across the CPU backend's threads
        // (each element is copied once either way).
        if (threads > 1 && total * es >= 1 << 16 && rows >= threads)
        {
            var task = new TransposeTask { A = args };
            ctx!.ExecuteRanges(threads, rows, ref task);
        }
        else TransposeRows(in args, 0, rows);
    }

    private struct TransposeArgs
    {
        public const int MaxRank = 8;
        public byte* Src, Dst;
        public int Es, Rank;
        public RankLongs St, Dims;
    }

    [System.Runtime.CompilerServices.InlineArray(TransposeArgs.MaxRank)] private struct RankLongs { private long _e; }

    private struct TransposeTask : IRangeTask
    {
        public TransposeArgs A;
        public void Run(long start, long end) => TransposeRows(in A, start, end);
    }

    /// <summary>Output rows [r0, r1) (a row is one run along the output's innermost dimension).</summary>
    private static void TransposeRows(in TransposeArgs a, long r0, long r1)
    {
        int rank = a.Rank, es = a.Es, innerDim = rank - 1;
        long inner = a.Dims[innerDim];
        long innerStride = a.St[innerDim] * es;
        bool contiguous = a.St[innerDim] == 1;
        long rowBytes = inner * es;
        Span<long> idx = stackalloc long[rank];
        // Mixed-radix decomposition of r0 over the outer dimensions.
        long rem = r0, off = 0;
        for (int d = innerDim - 1; d >= 0; d--)
        {
            idx[d] = rem % a.Dims[d];
            rem /= a.Dims[d];
            off += idx[d] * a.St[d];
        }
        byte* src = a.Src, dst = a.Dst;
        for (long o = r0; o < r1; o++)
        {
            byte* s = src + off * es;
            byte* t = dst + o * rowBytes;
            if (contiguous) Buffer.MemoryCopy(s, t, rowBytes, rowBytes);
            else
            {
                switch (es)
                {
                    case 1: for (long k = 0; k < inner; k++) t[k] = s[k * innerStride]; break;
                    case 2: for (long k = 0; k < inner; k++) ((ushort*)t)[k] = *(ushort*)(s + k * innerStride); break;
                    case 4: for (long k = 0; k < inner; k++) ((uint*)t)[k] = *(uint*)(s + k * innerStride); break;
                    case 8: for (long k = 0; k < inner; k++) ((ulong*)t)[k] = *(ulong*)(s + k * innerStride); break;
                    default: for (long k = 0; k < inner; k++) Buffer.MemoryCopy(s + k * innerStride, t + k * es, es, es); break;
                }
            }
            for (int d = innerDim - 1; d >= 0; d--)
            {
                off += a.St[d];
                if (++idx[d] < a.Dims[d]) break;
                off -= a.St[d] * a.Dims[d];
                idx[d] = 0;
            }
        }
    }

    /// <summary>Output matrices [m0, m1) of a batched 2-D transpose (see <see cref="Transpose"/>), 4-byte elements.</summary>
    private struct BlockTransposeTask : IRangeTask
    {
        public TransposeArgs A;
        public readonly void Run(long m0, long m1)
        {
            int rank = A.Rank;
            long rows = A.Dims[rank - 2], cols = A.Dims[rank - 1], colStride = A.St[rank - 1];
            Span<long> idx = stackalloc long[rank];
            for (long m = m0; m < m1; m++)
            {
                // Input offset of matrix m: mixed-radix decomposition over the outer output dimensions.
                long rem = m, off = 0;
                for (int d = rank - 3; d >= 0; d--)
                {
                    long i = rem % A.Dims[d];
                    rem /= A.Dims[d];
                    off += i * A.St[d];
                }
                uint* src = (uint*)A.Src + off;
                uint* dst = (uint*)A.Dst + m * rows * cols;
                const int B = 8;
                for (long r0 = 0; r0 < rows; r0 += B)
                    for (long c0 = 0; c0 < cols; c0 += B)
                    {
                        long r1 = Math.Min(rows, r0 + B), c1 = Math.Min(cols, c0 + B);
                        for (long c = c0; c < c1; c++)
                        {
                            uint* sp = src + c * colStride;
                            for (long r = r0; r < r1; r++) dst[r * cols + c] = sp[r];
                        }
                    }
            }
        }
    }

    private static void Transpose2D(uint* src, uint* dst, int rows, int cols)
    {
        const int block = 32;
        for (int r0 = 0; r0 < rows; r0 += block)
            for (int c0 = 0; c0 < cols; c0 += block)
            {
                int r1 = Math.Min(rows, r0 + block), c1 = Math.Min(cols, c0 + block);
                for (int r = r0; r < r1; r++)
                    for (int c = c0; c < c1; c++)
                        dst[(long)c * rows + r] = src[(long)r * cols + c];
            }
    }
}

// ------------------------------------------------------------------- SLICE / STRIDED_SLICE
public static unsafe class SliceKernel
{
    private static void Resolve(TfLiteTensor input, TfLiteTensor beginT, TfLiteTensor sizeT, out int[] begin, out int[] size)
    {
        begin = ShapeHelpers.ReadInts(beginT);
        size = ShapeHelpers.ReadInts(sizeT);
        Resolve(input, begin, size);
    }

    private static void Resolve(TfLiteTensor input, Span<int> begin, Span<int> size)
    {
        EnsureEq(begin.Length, input.Dims.Length);
        EnsureEq(size.Length, input.Dims.Length);
        for (int i = 0; i < size.Length; i++)
        {
            if (size[i] == -1) size[i] = input.Dims[i] - begin[i];
            EnsureMsg(begin[i] >= 0 && size[i] >= 0 && (long)begin[i] + size[i] <= input.Dims[i], "Invalid slice begin/size.");
        }
    }

    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 3);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var begin = GetInput(c, n, 1);
            var size = GetInput(c, n, 2);
            var output = GetOutput(c, n, 0);
            EnsureTypesEq(input.Type, output.Type);
            Ensure(begin.Type is TfLiteType.Int32 or TfLiteType.Int64);
            EnsureTypesEq(begin.Type, size.Type);
            EnsureEq(NumDimensions(begin), 1);
            EnsureEq(NumDimensions(size), 1);
            EnsureEq(begin.NumElements, size.NumElements);
            EnsureMsg(input.Dims.Length <= 5, "Slice op only supports 1D-5D input arrays.");
            if (!IsConstantOrPersistentTensor(begin) || !IsConstantOrPersistentTensor(size))
            {
                SetTensorToDynamic(output);
                return TfLiteStatus.Ok;
            }
            Resolve(input, begin, size, out _, out int[] sz);
            return c.ResizeTensor(output, sz);
        },
        Invoke = (c, n) => StringOps.Dispatch(c, n, EvalSlice),
    };

    private static TfLiteStatus EvalSlice(TfLiteContext c, TfLiteNode n)
    {
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            var beginT = GetInput(c, n, 1);
            var sizeT = GetInput(c, n, 2);
            Span<int> begin = ShapeHelpers.ReadInts(beginT, stackalloc int[Math.Max((int)beginT.NumElements, 1)]);
            Span<int> size = ShapeHelpers.ReadInts(sizeT, stackalloc int[Math.Max((int)sizeT.NumElements, 1)]);
            Resolve(input, begin, size);
            if (IsDynamicTensor(output))
            {
                var s = c.ResizeTensor(output, size.ToArray());
                if (s != TfLiteStatus.Ok) return s;
            }
            Span<int> strides = stackalloc int[Math.Max(begin.Length, 1)];
            strides.Fill(1);
            StridedCopy(input, output, begin, size, strides[..begin.Length]);
            return TfLiteStatus.Ok;
        }
    }

    /// <summary>Copies the strided box starting at <paramref name="start"/> with <paramref name="counts"/>
    /// elements and <paramref name="steps"/> per axis, in row-major order.</summary>
    internal static void StridedCopy(TfLiteTensor input, TfLiteTensor output, ReadOnlySpan<int> start, ReadOnlySpan<int> counts, ReadOnlySpan<int> steps)
    {
        int es = ShapeHelpers.ElementSize(input);
        int rank = start.Length;
        long total = 1;
        foreach (int cnt in counts) total *= cnt;
        if (total == 0) return;
        if (rank == 0)
        {
            Buffer.MemoryCopy(input.Data, output.Data, es, es);
            return;
        }
        Span<long> inStrides = stackalloc long[input.Dims.Length];
        ShapeHelpers.Strides(input.Dims, inStrides);
        int last = rank - 1;
        long inner = counts[last];
        bool contiguous = steps[last] == 1;
        Span<int> idx = stackalloc int[rank];
        byte* dst = output.Data;
        long outer = total / inner;
        for (long o = 0; o < outer; o++)
        {
            long off = 0;
            for (int d = 0; d < last; d++) off += (start[d] + (long)idx[d] * steps[d]) * inStrides[d];
            off += start[last];
            if (contiguous)
            {
                Buffer.MemoryCopy(input.Data + off * es, dst, inner * es, inner * es);
                dst += inner * es;
            }
            else
            {
                long step = steps[last];
                byte* src = input.Data + off * es;
                switch (es)
                {
                    case 1: for (long k = 0; k < inner; k++) dst[k] = src[k * step]; break;
                    case 2: for (long k = 0; k < inner; k++) ((short*)dst)[k] = ((short*)src)[k * step]; break;
                    case 4: for (long k = 0; k < inner; k++) ((int*)dst)[k] = ((int*)src)[k * step]; break;
                    case 8: for (long k = 0; k < inner; k++) ((long*)dst)[k] = ((long*)src)[k * step]; break;
                    default: for (long k = 0; k < inner; k++) Buffer.MemoryCopy(src + k * step * es, dst + k * es, es, es); break;
                }
                dst += inner * es;
            }
            for (int d = last - 1; d >= 0; d--)
            {
                if (++idx[d] < counts[d]) break;
                idx[d] = 0;
            }
        }
    }
}

public static unsafe class StridedSliceKernel
{
    private sealed class SsData : NoopOpData
    {
        public bool Cacheable;
        public int[]? InDims, Starts, Counts, Strides, Eff;
        public readonly TfLiteTensor View = new();
    }

    private sealed class Params
    {
        public int[] Start = [], Stop = [], Strides = [];
        public uint BeginMask, EndMask, ShrinkAxisMask;
        public bool Offset;
        public int[] EffectiveInputShape = [];
    }

    private static bool AxisMask(uint mask, int axis) => (mask & (1u << axis)) != 0;
    private static int Clamp(int v, int lo, int hi) => hi < v ? hi : v < lo ? lo : v;

    /// <summary>Port of strided_slice.cc BuildStridedSliceParams.</summary>
    private static Params Build(TfLiteStridedSliceParams p, TfLiteTensor input, TfLiteTensor beginT, TfLiteTensor endT,
        TfLiteTensor stridesT, bool startAndEndIndices)
    {
        var op = new Params { Offset = p.Offset };
        int beginCount = beginT.Dims[0];
        int inputDims = input.Dims.Length;
        int numAddAxis = 0;
        for (int i = 0; i < beginCount; i++)
            if (((1u << i) & (uint)p.EllipsisMask) == 0 && ((1u << i) & (uint)p.NewAxisMask) != 0) numAddAxis++;
        int effectiveDims = inputDims + numAddAxis;
        op.Start = new int[effectiveDims];
        op.Stop = new int[effectiveDims];
        op.Strides = new int[effectiveDims];
        Array.Fill(op.Strides, 1);
        uint effEllipsis = 0, effNewAxis = 0;
        int ellipsisStart = effectiveDims, expandedEllipsis = 0;
        for (int i = 0; i < effectiveDims;)
        {
            if (((1u << i) & (uint)p.EllipsisMask) != 0)
            {
                ellipsisStart = i;
                int ellipsisEnd = Math.Max(i + 1, Math.Min(i + 1 + numAddAxis + inputDims - beginCount, effectiveDims));
                expandedEllipsis = ellipsisEnd - ellipsisStart - 1;
                for (; i < ellipsisEnd; ++i) effEllipsis |= 1u << i;
                continue;
            }
            if (((1u << (i - expandedEllipsis)) & (uint)p.NewAxisMask) != 0) effNewAxis |= 1u << i;
            ++i;
        }
        var beginData = beginT.AsReadOnlySpan<int>();
        var endData = endT.AsReadOnlySpan<int>();
        var stridesData = stridesT.AsReadOnlySpan<int>();
        int addedEllipsis = 0, addedAxises = 0;
        op.EffectiveInputShape = new int[effectiveDims];
        for (int i = 0; i < effectiveDims; ++i)
        {
            if (((1u << i) & effEllipsis) != 0)
            {
                addedEllipsis = Math.Max(0, i - ellipsisStart);
                op.BeginMask |= 1u << i;
                op.EndMask |= 1u << i;
                op.Strides[i] = 1;
                op.EffectiveInputShape[i] = input.Dims[i - addedAxises];
            }
            else if (((1u << i) & effNewAxis) != 0)
            {
                op.Start[i] = 0;
                op.Stop[i] = 1;
                op.Strides[i] = 1;
                op.EffectiveInputShape[i] = 1;
                addedAxises++;
            }
            else if (i >= beginCount + expandedEllipsis)
            {
                op.Start[i] = 0;
                op.Stop[i] = 0;
                op.Strides[i] = 1;
                op.BeginMask |= 1u << i;
                op.EndMask |= 1u << i;
                op.EffectiveInputShape[i] = input.Dims[i - addedAxises];
            }
            else
            {
                int orig = i - addedEllipsis;
                if (startAndEndIndices)
                {
                    op.Start[i] = beginData[orig];
                    op.Stop[i] = endData[orig];
                }
                op.Strides[i] = stridesData[orig];
                if ((p.BeginMask & (1 << orig)) != 0) op.BeginMask |= 1u << i;
                if ((p.EndMask & (1 << orig)) != 0) op.EndMask |= 1u << i;
                if ((p.ShrinkAxisMask & (1 << orig)) != 0) op.ShrinkAxisMask |= 1u << i;
                op.EffectiveInputShape[i] = input.Dims[i - addedAxises];
            }
        }
        return op;
    }

    private static int StartForAxis(Params p, int[] shape, int axis)
    {
        int axisSize = shape[axis];
        int start = p.Start[axis];
        int stride = p.Strides[axis];
        if (start < 0) start += axisSize;
        start = stride > 0 ? Clamp(start, 0, axisSize) : Clamp(start, -1, axisSize - 1);
        if (AxisMask(p.BeginMask, axis)) start = stride > 0 ? 0 : axisSize - 1;
        return start;
    }

    private static int EndForAxis(Params p, int[] shape, int axis, int start)
    {
        int axisSize = shape[axis];
        if (AxisMask(p.ShrinkAxisMask, axis)) return start >= axisSize ? start : start + 1;
        int end = p.Stop[axis];
        if (p.Offset) end += start;
        int stride = p.Strides[axis];
        if (end < 0) end += axisSize;
        end = stride > 0 ? Clamp(end, 0, axisSize) : Clamp(end, -1, axisSize - 1);
        if (AxisMask(p.EndMask, axis)) end = stride > 0 ? axisSize : -1;
        return end;
    }

    /// <summary>
    /// Slice geometry of a STRIDED_SLICE with constant begin / end / strides over the effective input shape
    /// (EvalImpl's start / count computation; used by the GPU delegate's parser).
    /// </summary>
    internal static void Geometry(TfLiteStridedSliceParams p, TfLiteTensor input, TfLiteTensor beginT, TfLiteTensor endT,
        TfLiteTensor stridesT, out int[] starts, out int[] counts, out int[] strides, out int[] effectiveShape)
    {
        var op = Build(p, input, beginT, endT, stridesT, true);
        var eff = op.EffectiveInputShape;
        starts = new int[eff.Length];
        counts = new int[eff.Length];
        for (int axis = 0; axis < eff.Length; axis++)
        {
            starts[axis] = StartForAxis(op, eff, axis);
            int stop = EndForAxis(op, eff, axis, starts[axis]);
            int stride = op.Strides[axis];
            long cnt = stride > 0 ? ((long)stop - starts[axis] + stride - 1) / stride : ((long)starts[axis] - stop + (-stride) - 1) / -stride;
            counts[axis] = (int)Math.Max(0, cnt);
        }
        strides = op.Strides;
        effectiveShape = eff;
    }

    private static TfLiteStatus ResizeOutputTensor(TfLiteContext c, TfLiteNode n)
    {
        var p = (TfLiteStridedSliceParams)n.BuiltinData!;
        var input = GetInput(c, n, 0);
        var endT = GetInput(c, n, 2);
        var op = Build(p, input, GetInput(c, n, 1), endT, GetInput(c, n, 3), !p.Offset);
        var eff = op.EffectiveInputShape;
        var endData = endT.AsReadOnlySpan<int>();
        var shape = new List<int>();
        for (int idx = eff.Length - 1; idx >= 0; --idx)
        {
            int stride = op.Strides[idx];
            EnsureMsg(stride != 0, "stride value has to be non-zero");
            if (AxisMask(op.ShrinkAxisMask, idx)) continue;
            long dimShape;
            if (op.Offset) dimShape = endData[idx];
            else
            {
                int begin = StartForAxis(op, eff, idx);
                int end = EndForAxis(op, eff, idx, begin);
                dimShape = (long)end - begin;
            }
            EnsureMsg(stride != int.MinValue, "stride value INT32_MIN is not supported");
            if ((dimShape < 0) != (stride < 0)) dimShape = 0;
            else if (stride < 0) dimShape = (dimShape + 1) / stride + 1;
            else dimShape = dimShape == 0 ? 0 : (dimShape - 1) / stride + 1;
            EnsureMsg(dimShape >= 0 && dimShape <= int.MaxValue, $"StridedSlice: integer overflow computing output dim at axis {idx}");
            shape.Add((int)dimShape);
        }
        shape.Reverse();
        return c.ResizeTensor(GetOutput(c, n, 0), shape.ToArray());
    }

    private static TfLiteStatus EvalImpl(TfLiteContext c, TfLiteNode n)
    {
        var p = (TfLiteStridedSliceParams)n.BuiltinData!;
        var input = GetInput(c, n, 0);
        var output = GetOutput(c, n, 0);
        if (IsDynamicTensor(output))
        {
            var s = ResizeOutputTensor(c, n);
            if (s != TfLiteStatus.Ok) return s;
        }
        // Port note: with constant begin/end/strides the slice geometry only depends on the input
        // shape, so it is cached in OpData (upstream recomputes it on the stack each Eval).
        var data = (SsData)n.UserData!;
        if (!data.Cacheable || data.InDims == null || !data.InDims.AsSpan().SequenceEqual(input.Dims))
        {
            var op = Build(p, input, GetInput(c, n, 1), GetInput(c, n, 2), GetInput(c, n, 3), true);
            var eff = op.EffectiveInputShape;
            int dims = eff.Length;
            var starts = new int[dims];
            var counts = new int[dims];
            for (int axis = 0; axis < dims; axis++)
            {
                starts[axis] = StartForAxis(op, eff, axis);
                int stop = EndForAxis(op, eff, axis, starts[axis]);
                int stride = op.Strides[axis];
                long cnt = stride > 0 ? ((long)stop - starts[axis] + stride - 1) / stride : ((long)starts[axis] - stop + (-stride) - 1) / -stride;
                counts[axis] = (int)Math.Max(0, cnt);
            }
            data.Starts = starts; data.Counts = counts; data.Strides = op.Strides; data.Eff = eff;
            data.InDims = (int[])input.Dims.Clone();
        }
        // Evaluate on a view of the input with the effective (new-axis expanded) shape.
        var view = data.View;
        view.Type = input.Type; view.Data = input.Data; view.Dims = data.Eff!; view.Bytes = input.Bytes;
        view.Params = input.Params;
        SliceKernel.StridedCopy(view, output, data.Starts!, data.Counts!, data.Strides!);
        view.Data = null;
        return TfLiteStatus.Ok;
    }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new SsData(),
        Prepare = (c, n) =>
        {
            var data = (SsData)n.UserData!;
            data.Noop = false;
            data.InDims = null;
            data.Cacheable = IsConstantOrPersistentTensor(GetInput(c, n, 1)) && IsConstantOrPersistentTensor(GetInput(c, n, 2)) &&
                             IsConstantOrPersistentTensor(GetInput(c, n, 3));
            EnsureEq(NumInputs(n), 4);
            EnsureEq(NumOutputs(n), 1);
            var p = (TfLiteStridedSliceParams)n.BuiltinData!;
            var input = GetInput(c, n, 0);
            var begin = GetInput(c, n, 1);
            var end = GetInput(c, n, 2);
            var strides = GetInput(c, n, 3);
            var output = GetOutput(c, n, 0);
            EnsureEq(NumDimensions(begin), 1);
            EnsureEq(NumDimensions(end), 1);
            EnsureEq(NumDimensions(strides), 1);
            EnsureEq(begin.NumElements, end.NumElements);
            EnsureTypesEq(input.Type, output.Type);
            EnsureTypesEq(begin.Type, TfLiteType.Int32);
            EnsureTypesEq(end.Type, TfLiteType.Int32);
            EnsureTypesEq(strides.Type, TfLiteType.Int32);
            EnsureMsg(begin.NumElements <= 31, "StridedSlice op only supports up to 31 indices.");
            bool known = IsConstantOrPersistentTensor(strides) &&
                         (p.Offset || (IsConstantOrPersistentTensor(begin) && IsConstantOrPersistentTensor(end)));
            if (!known)
            {
                SetTensorToDynamic(output);
                return TfLiteStatus.Ok;
            }
            if (input.Type != TfLiteType.String && IsConstantOrPersistentTensor(input) && IsConstantOrPersistentTensor(begin) &&
                IsConstantOrPersistentTensor(end))
            {
                SetTensorToPersistentRo(output);
                var s = ResizeOutputTensor(c, n);
                if (s != TfLiteStatus.Ok) return s;
                data.Noop = true;
                return EvalImpl(c, n);
            }
            return ResizeOutputTensor(c, n);
        },
        Invoke = (c, n) => ((NoopOpData)n.UserData!).Noop ? TfLiteStatus.Ok : StringOps.Dispatch(c, n, EvalImpl),
    };
}

// ------------------------------------------------------------------- GATHER
public static unsafe class GatherKernel
{
    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new NoopOpData(),
        Prepare = Prepare,
        Invoke = (c, n) => ((NoopOpData)n.UserData!).Noop ? TfLiteStatus.Ok : StringOps.Dispatch(c, n, EvalImpl),
    };

    private static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n)
    {
        EnsureEq(NumInputs(n), 2);
        EnsureEq(NumOutputs(n), 1);
        var p = (TfLiteGatherParams)n.BuiltinData!;
        var input = GetInput(c, n, 0);
        var positions = GetInput(c, n, 1);
        var output = GetOutput(c, n, 0);
        Ensure(positions.Type is TfLiteType.Int64 or TfLiteType.Int32 or TfLiteType.Int16);
        // gather.cc: only 1D string inputs are supported.
        if (input.Type == TfLiteType.String) EnsureEq(NumDimensions(input), 1);
        output.Type = input.Type;
        int axis = p.Axis;
        if (axis < 0) axis += input.Dims.Length;
        Ensure(0 <= axis && axis < input.Dims.Length);
        int batchDims = p.BatchDims;
        if (batchDims < 0) batchDims += positions.Dims.Length;
        Ensure(batchDims <= axis);
        Ensure(0 <= batchDims && batchDims < input.Dims.Length);
        Ensure(batchDims <= positions.Dims.Length);
        for (int i = 0; i < batchDims; ++i) EnsureEq(input.Dims[i], positions.Dims[i]);
        int numDims = input.Dims.Length + positions.Dims.Length - 1 - batchDims;
        var shape = new int[numDims];
        int o = 0;
        for (int i = 0; i < axis; ++i) shape[o++] = input.Dims[i];
        for (int i = batchDims; i < positions.Dims.Length; ++i) shape[o++] = positions.Dims[i];
        for (int i = axis + 1; i < input.Dims.Length; ++i) shape[o++] = input.Dims[i];
        var data = (NoopOpData)n.UserData!;
        data.Noop = false;
        if (IsConstantOrPersistentTensor(input) && IsConstantOrPersistentTensor(positions))
            return ShapeHelpers.FoldConstant(c, n, output, shape, EvalImpl, data);
        return c.ResizeTensor(output, shape);
    }

    private static TfLiteStatus EvalImpl(TfLiteContext c, TfLiteNode n)
    {
        var p = (TfLiteGatherParams)n.BuiltinData!;
        var input = GetInput(c, n, 0);
        var positions = GetInput(c, n, 1);
        var output = GetOutput(c, n, 0);
        int axis = p.Axis < 0 ? p.Axis + input.Dims.Length : p.Axis;
        int batchDims = p.BatchDims < 0 ? p.BatchDims + positions.Dims.Length : p.BatchDims;
        int es = ShapeHelpers.ElementSize(input);
        long batchSize = 1, outerSize = 1, innerSize = 1, coordSize = 1;
        for (int i = 0; i < batchDims; i++) batchSize *= input.Dims[i];
        for (int i = batchDims; i < axis; i++) outerSize *= input.Dims[i];
        for (int i = axis + 1; i < input.Dims.Length; i++) innerSize *= input.Dims[i];
        for (int i = batchDims; i < positions.Dims.Length; i++) coordSize *= positions.Dims[i];
        int axisSize = input.Dims[axis];
        long chunk = innerSize * es;
        for (long b = 0; b < batchSize; b++)
            for (long outer = 0; outer < outerSize; outer++)
                for (long i = 0; i < coordSize; i++)
                {
                    long pi = b * coordSize + i;
                    long from = positions.Type switch
                    {
                        TfLiteType.Int32 => ((int*)positions.Data)[pi],
                        TfLiteType.Int64 => ((long*)positions.Data)[pi],
                        _ => ((short*)positions.Data)[pi],
                    };
                    EnsureMsg(from >= 0 && from < axisSize, "Gather index out of bounds");
                    Buffer.MemoryCopy(input.Data + (((b * outerSize) + outer) * axisSize + from) * chunk,
                        output.Data + ((((b * outerSize) + outer) * coordSize) + i) * chunk, chunk, chunk);
                }
        return TfLiteStatus.Ok;
    }
}

// ------------------------------------------------------------------- PAD / PADV2 / MIRROR_PAD
public static unsafe class PadKernel
{
    /// <summary>Reads the [rank, 2] paddings tensor into <paramref name="r"/> as (before, after) pairs.</summary>
    private static void Paddings(TfLiteTensor input, TfLiteTensor paddings, Span<int> r)
    {
        int rank = input.Dims.Length;
        EnsureEq(paddings.Dims.Length, 2);
        EnsureEq(paddings.Dims[0], rank);
        EnsureEq(paddings.Dims[1], 2);
        for (int i = 0; i < 2 * rank; i++)
        {
            r[i] = paddings.Type == TfLiteType.Int64 ? checked((int)((long*)paddings.Data)[i]) : ((int*)paddings.Data)[i];
            EnsureMsg(r[i] >= 0, "Pad value has to be greater than equal to 0.");
        }
    }

    private static TfLiteStatus ResizeOutput(TfLiteContext c, TfLiteTensor input, TfLiteTensor paddings, TfLiteTensor output)
    {
        Span<int> pads = stackalloc int[2 * input.Dims.Length];
        Paddings(input, paddings, pads);
        var shape = new int[input.Dims.Length];
        for (int i = 0; i < shape.Length; i++) shape[i] = checked(input.Dims[i] + pads[2 * i] + pads[2 * i + 1]);
        return c.ResizeTensor(output, shape);
    }

    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            Ensure(n.Inputs.Length == 2 || n.Inputs.Length == 3);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var paddings = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            EnsureTypesEq(input.Type, output.Type);
            if (n.Inputs.Length == 3 && n.Inputs[2] >= 0)
            {
                var cv = GetInput(c, n, 2);
                EnsureTypesEq(cv.Type, input.Type);
                EnsureEq(cv.NumElements, 1L);
            }
            if (input.Type is TfLiteType.Int8 or TfLiteType.UInt8 or TfLiteType.Int16)
                EnsureMsg(n.Inputs.Length < 3 || GetInput(c, n, 2).Params.ZeroPoint == output.Params.ZeroPoint, "Pad constant zero point mismatch.");
            EnsureMsg(input.Dims.Length <= 8, "Pad only supports up to 8-D.");
            if (!IsConstantOrPersistentTensor(paddings))
            {
                SetTensorToDynamic(output);
                return TfLiteStatus.Ok;
            }
            return ResizeOutput(c, input, paddings, output);
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var paddings = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            if (IsDynamicTensor(output))
            {
                var s = ResizeOutput(c, input, paddings, output);
                if (s != TfLiteStatus.Ok) return s;
            }
            int es = ShapeHelpers.ElementSize(input);
            // Pad value: constant input, else 0 (or the output zero point for quantized types).
            Span<byte> padValue = stackalloc byte[16];
            padValue.Clear();
            if (n.Inputs.Length == 3 && n.Inputs[2] >= 0)
                new ReadOnlySpan<byte>(GetInput(c, n, 2).Data, es).CopyTo(padValue);
            else if (input.Type == TfLiteType.Int8) padValue[0] = (byte)(sbyte)output.Params.ZeroPoint;
            else if (input.Type == TfLiteType.UInt8) padValue[0] = (byte)output.Params.ZeroPoint;
            else if (input.Type == TfLiteType.Int16) BitConverter.TryWriteBytes(padValue, (short)output.Params.ZeroPoint);
            Span<int> pads = stackalloc int[2 * input.Dims.Length];
            Paddings(input, paddings, pads);
            PadImpl(input, output, pads, padValue[..es], es);
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>
    /// Port of optimized_ops::PadImpl: each output row (innermost dim) is written exactly once:
    /// either all pad value, or left pad + input row + right pad.
    /// </summary>
    private static void PadImpl(TfLiteTensor input, TfLiteTensor output, ReadOnlySpan<int> pads, ReadOnlySpan<byte> value, int es)
    {
        int rank = output.Dims.Length;
        long total = output.NumElements;
        if (total == 0) return;
        byte* dst = output.Data;
        if (rank == 0) { new ReadOnlySpan<byte>(input.Data, es).CopyTo(new Span<byte>(dst, es)); return; }
        // Merge trailing unpadded dims into the row (e.g. NHWC with C unpadded: rows of W·C).
        int last = rank - 1;
        long inner = 1;
        while (last > 0 && pads[2 * last] == 0 && pads[2 * last + 1] == 0) inner *= input.Dims[last--];
        Span<long> inDims = stackalloc long[last + 1];
        Span<long> outDims = stackalloc long[last + 1];
        for (int d = 0; d <= last; d++) { inDims[d] = input.Dims[d]; outDims[d] = output.Dims[d]; }
        inDims[last] *= inner;
        outDims[last] *= inner;
        long outRow = outDims[last];
        long outer = total / outRow;
        long inRow = inDims[last];
        long lo = pads[2 * last] * inner, hi = pads[2 * last + 1] * inner;
        bool inputEmpty = input.NumElements == 0;
        Span<long> inStrides = stackalloc long[last + 1];
        long acc = 1;
        for (int d = last; d >= 0; d--) { inStrides[d] = acc; acc *= inDims[d]; }
        Span<long> idx = stackalloc long[last + 1];
        byte* src = input.Data;
        long rowBytes = outRow * es;
        for (long o = 0; o < outer; o++)
        {
            bool inside = !inputEmpty;
            long inOff = 0;
            for (int d = 0; d < last && inside; d++)
            {
                long iv = idx[d] - pads[2 * d];
                if ((ulong)iv >= (ulong)inDims[d]) inside = false;
                else inOff += iv * inStrides[d];
            }
            if (!inside) Fill(dst, outRow, value, es);
            else
            {
                Fill(dst, lo, value, es);
                Buffer.MemoryCopy(src + inOff * es, dst + lo * es, inRow * es, inRow * es);
                Fill(dst + (lo + inRow) * es, hi, value, es);
            }
            dst += rowBytes;
            for (int d = last - 1; d >= 0; d--)
            {
                if (++idx[d] < outDims[d]) break;
                idx[d] = 0;
            }
        }
    }

    private static void Fill(byte* p, long count, ReadOnlySpan<byte> value, int es)
    {
        if (count <= 0) return;
        int n = checked((int)count);
        switch (es)
        {
            case 1: new Span<byte>(p, n).Fill(value[0]); break;
            case 2: new Span<short>(p, n).Fill(System.Runtime.InteropServices.MemoryMarshal.Read<short>(value)); break;
            case 4: new Span<int>(p, n).Fill(System.Runtime.InteropServices.MemoryMarshal.Read<int>(value)); break;
            case 8: new Span<long>(p, n).Fill(System.Runtime.InteropServices.MemoryMarshal.Read<long>(value)); break;
            default:
                for (long i = 0; i < count; i++) value.CopyTo(new Span<byte>(p + i * es, es));
                break;
        }
    }

    public static TfLiteRegistration RegisterMirrorPad() => new()
    {
        Prepare = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var paddings = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            EnsureTypesEq(input.Type, output.Type);
            if (!IsConstantOrPersistentTensor(paddings))
            {
                SetTensorToDynamic(output);
                return TfLiteStatus.Ok;
            }
            return ResizeOutput(c, input, paddings, output);
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteMirrorPaddingParams)n.BuiltinData!;
            var input = GetInput(c, n, 0);
            var paddings = GetInput(c, n, 1);
            var output = GetOutput(c, n, 0);
            if (IsDynamicTensor(output))
            {
                var s = ResizeOutput(c, input, paddings, output);
                if (s != TfLiteStatus.Ok) return s;
            }
            Span<int> pads = stackalloc int[2 * input.Dims.Length];
            Paddings(input, paddings, pads);
            int offset = p.Symmetric ? 0 : 1;
            int rank = input.Dims.Length;
            int es = ShapeHelpers.ElementSize(input);
            long total = output.NumElements;
            Span<long> inStrides = stackalloc long[input.Dims.Length];
            ShapeHelpers.Strides(input.Dims, inStrides);
            Span<int> idx = stackalloc int[Math.Max(rank, 1)];
            for (long i = 0; i < total; i++)
            {
                long inOff = 0;
                for (int d = 0; d < rank; d++)
                    inOff += GetInputDimension(idx[d], pads[2 * d], input.Dims[d], offset) * inStrides[d];
                Buffer.MemoryCopy(input.Data + inOff * es, output.Data + i * es, es, es);
                for (int d = rank - 1; d >= 0; d--)
                {
                    if (++idx[d] < output.Dims[d]) break;
                    idx[d] = 0;
                }
            }
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>Port of mirror_pad.cc GetInputDimension.</summary>
    private static int GetInputDimension(int padded, int leftPad, int inputDimSize, int offset)
    {
        if (padded < leftPad)
        {
            int originalInd = leftPad + offset - 1;
            return originalInd - Math.Min(padded, originalInd - offset);
        }
        padded -= leftPad;
        if (padded >= inputDimSize)
        {
            padded -= inputDimSize;
            int originalInd = inputDimSize - (1 + offset);
            return originalInd - Math.Min(padded, originalInd);
        }
        return padded;
    }
}
