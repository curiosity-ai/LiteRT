// Ports of tflite/kernels/{comparisons,logical,select}.cc.
using System.Numerics;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal interface IBroadcastBody2 { void Invoke(long i, long i1, long i2); }
internal interface IBroadcastBody3 { void Invoke(long i, long i1, long i2, long i3); }

internal static unsafe class BroadcastIter
{
    private struct ActionBody2 : IBroadcastBody2
    {
        public Action<long, long, long> A;
        public readonly void Invoke(long i, long i1, long i2) => A(i, i1, i2);
    }

    private struct ActionBody3 : IBroadcastBody3
    {
        public Action<long, long, long, long> A;
        public readonly void Invoke(long i, long i1, long i2, long i3) => A(i, i1, i2, i3);
    }

    public static void ForEach2(int[] outDims, int[] d1, int[] d2, Action<long, long, long> body)
    {
        var b = new ActionBody2 { A = body };
        ForEach2(outDims, d1, d2, ref b);
    }

    public static void ForEach3(int[] outDims, int[] d1, int[] d2, int[] d3, Action<long, long, long, long> body)
    {
        var b = new ActionBody3 { A = body };
        ForEach3(outDims, d1, d2, d3, ref b);
    }

    /// <summary>Calls <paramref name="body"/>(outIndex, offsets...) for every output element.</summary>
    public static void ForEach2<TBody>(int[] outDims, int[] d1, int[] d2, ref TBody body) where TBody : struct, IBroadcastBody2
    {
        int rank = outDims.Length;
        long total = 1;
        foreach (int d in outDims) total *= d;
        Span<long> s1 = stackalloc long[Math.Max(rank, 1)];
        Span<long> s2 = stackalloc long[Math.Max(rank, 1)];
        Elementwise.BroadcastStrides(d1, outDims, s1[..rank]);
        Elementwise.BroadcastStrides(d2, outDims, s2[..rank]);
        Span<int> idx = stackalloc int[Math.Max(rank, 1)];
        long o1 = 0, o2 = 0;
        for (long i = 0; i < total; i++)
        {
            body.Invoke(i, o1, o2);
            for (int d = rank - 1; d >= 0; d--)
            {
                o1 += s1[d]; o2 += s2[d];
                if (++idx[d] < outDims[d]) break;
                o1 -= s1[d] * idx[d]; o2 -= s2[d] * idx[d];
                idx[d] = 0;
            }
        }
    }

    public static void ForEach3<TBody>(int[] outDims, int[] d1, int[] d2, int[] d3, ref TBody body) where TBody : struct, IBroadcastBody3
    {
        int rank = outDims.Length;
        long total = 1;
        foreach (int d in outDims) total *= d;
        Span<long> s1 = stackalloc long[Math.Max(rank, 1)];
        Span<long> s2 = stackalloc long[Math.Max(rank, 1)];
        Span<long> s3 = stackalloc long[Math.Max(rank, 1)];
        Elementwise.BroadcastStrides(d1, outDims, s1[..rank]);
        Elementwise.BroadcastStrides(d2, outDims, s2[..rank]);
        Elementwise.BroadcastStrides(d3, outDims, s3[..rank]);
        Span<int> idx = stackalloc int[Math.Max(rank, 1)];
        long o1 = 0, o2 = 0, o3 = 0;
        for (long i = 0; i < total; i++)
        {
            body.Invoke(i, o1, o2, o3);
            for (int d = rank - 1; d >= 0; d--)
            {
                o1 += s1[d]; o2 += s2[d]; o3 += s3[d];
                if (++idx[d] < outDims[d]) break;
                o1 -= s1[d] * idx[d]; o2 -= s2[d] * idx[d]; o3 -= s3[d] * idx[d];
                idx[d] = 0;
            }
        }
    }
}

public static unsafe class ComparisonKernel
{
    public enum Cmp { Equal, NotEqual, Less, LessEqual, Greater, GreaterEqual }

    public static TfLiteRegistration Register(Cmp cmp) => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 2);
            EnsureEq(NumOutputs(n), 1);
            var a = GetInput(c, n, 0);
            var b = GetInput(c, n, 1);
            var o = GetOutput(c, n, 0);
            EnsureTypesEq(a.Type, b.Type);
            o.Type = TfLiteType.Bool;
            return c.ResizeTensor(o, HaveSameShapes(a, b) ? CopyDims(a) : CalculateShapeForBroadcast(a, b));
        },
        Invoke = (c, n) =>
        {
            var a = GetInput(c, n, 0);
            if (a.Type == TfLiteType.String)
            {
                // comparisons.cc: strings support EQUAL / NOT_EQUAL only.
                if (cmp is not (Cmp.Equal or Cmp.NotEqual)) return UnsupportedType(a.Type, cmp.ToString());
                return StringOps.EvalComparison(c, n, (c2, n2) => Eval(c2, n2, cmp));
            }
            return Eval(c, n, cmp);
        },
    };

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n, Cmp cmp)
    {
        {
            var a = GetInput(c, n, 0);
            var b = GetInput(c, n, 1);
            var o = GetOutput(c, n, 0);
            if (a.Type is TfLiteType.Int8 or TfLiteType.UInt8 && a.Quantization.Type != TfLiteQuantizationType.NoQuantization &&
                (a.Params.Scale != b.Params.Scale || a.Params.ZeroPoint != b.Params.ZeroPoint))
                Fail("Quantized comparisons with differing scales are not supported yet by the C# port.");
            switch (a.Type)
            {
                case TfLiteType.Float32: Run<float>(a, b, o, cmp); break;
                case TfLiteType.Int32: Run<int>(a, b, o, cmp); break;
                case TfLiteType.Int64: Run<long>(a, b, o, cmp); break;
                case TfLiteType.Int8: Run<sbyte>(a, b, o, cmp); break;
                case TfLiteType.UInt8: Run<byte>(a, b, o, cmp); break;
                case TfLiteType.Int16: Run<short>(a, b, o, cmp); break;
                case TfLiteType.Bool:
                    if (cmp is not (Cmp.Equal or Cmp.NotEqual)) return UnsupportedType(a.Type, cmp.ToString());
                    Run<byte>(a, b, o, cmp);
                    break;
                default: return UnsupportedType(a.Type, cmp.ToString());
            }
            return TfLiteStatus.Ok;
        }
    }

    private static void Run<T>(TfLiteTensor a, TfLiteTensor b, TfLiteTensor o, Cmp cmp) where T : unmanaged, INumber<T>
    {
        var body = new CmpBody<T> { Pa = (T*)a.Data, Pb = (T*)b.Data, Po = o.Data, Op = cmp };
        BroadcastIter.ForEach2(o.Dims, a.Dims, b.Dims, ref body);
    }

    private struct CmpBody<T> : IBroadcastBody2 where T : unmanaged, INumber<T>
    {
        public T* Pa, Pb;
        public byte* Po;
        public Cmp Op;

        public readonly void Invoke(long i, long i1, long i2)
        {
            T x = Pa[i1], y = Pb[i2];
            bool r = Op switch
            {
                Cmp.Equal => x == y,
                Cmp.NotEqual => x != y,
                Cmp.Less => x < y,
                Cmp.LessEqual => x <= y,
                Cmp.Greater => x > y,
                _ => x >= y,
            };
            Po[i] = r ? (byte)1 : (byte)0;
        }
    }
}

public static unsafe class LogicalKernel
{
    public static TfLiteRegistration Register(bool isAnd) => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 2);
            var a = GetInput(c, n, 0);
            var b = GetInput(c, n, 1);
            var o = GetOutput(c, n, 0);
            EnsureTypesEq(a.Type, b.Type);
            o.Type = a.Type;
            return c.ResizeTensor(o, HaveSameShapes(a, b) ? CopyDims(a) : CalculateShapeForBroadcast(a, b));
        },
        Invoke = (c, n) =>
        {
            var a = GetInput(c, n, 0);
            var b = GetInput(c, n, 1);
            var o = GetOutput(c, n, 0);
            if (a.Type != TfLiteType.Bool) return UnsupportedType(a.Type, isAnd ? "LOGICAL_AND" : "LOGICAL_OR");
            var body = new LogicalBody { Pa = a.Data, Pb = b.Data, Po = o.Data, IsAnd = isAnd };
            BroadcastIter.ForEach2(o.Dims, a.Dims, b.Dims, ref body);
            return TfLiteStatus.Ok;
        },
    };

    private struct LogicalBody : IBroadcastBody2
    {
        public byte* Pa, Pb, Po;
        public bool IsAnd;

        public readonly void Invoke(long i, long i1, long i2)
        {
            bool x = Pa[i1] != 0, y = Pb[i2] != 0;
            Po[i] = (IsAnd ? x && y : x || y) ? (byte)1 : (byte)0;
        }
    }
}

/// <summary>Port of tflite/kernels/select.cc (SELECT and SELECT_V2).</summary>
public static unsafe class SelectKernel
{
    private enum Kind { SameShape, RankOne, Broadcast }

    private sealed class OpData { public Kind Kind; }

    public static TfLiteRegistration Register(bool v2) => new()
    {
        Init = (c, n, b) => new OpData(),
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 3);
            EnsureEq(NumOutputs(n), 1);
            var cond = GetInput(c, n, 0);
            var x = GetInput(c, n, 1);
            var y = GetInput(c, n, 2);
            var o = GetOutput(c, n, 0);
            EnsureTypesEq(cond.Type, TfLiteType.Bool);
            EnsureTypesEq(x.Type, y.Type);
            o.Type = x.Type;
            var data = (OpData)n.UserData!;
            bool sameShape = HaveSameShapes(cond, x) && HaveSameShapes(x, y);
            int[] outShape;
            if (!v2)
            {
                bool isRankOne = !HaveSameShapes(cond, x);
                if (isRankOne)
                {
                    EnsureEq(NumDimensions(cond), 1);
                    EnsureEq(cond.Dims[0], x.Dims[0]);
                }
                EnsureMsg(HaveSameShapes(x, y), "Input x and y must have the same shape.");
                data.Kind = isRankOne ? Kind.RankOne : Kind.SameShape;
                outShape = CopyDims(x);
            }
            else if (sameShape)
            {
                data.Kind = Kind.SameShape;
                outShape = CopyDims(x);
            }
            else
            {
                data.Kind = Kind.Broadcast;
                outShape = CalculateShapeForBroadcast(cond, x, y);
            }
            return c.ResizeTensor(o, outShape);
        },
        Invoke = (c, n) =>
        {
            var data = (OpData)n.UserData!;
            var cond = GetInput(c, n, 0);
            var x = GetInput(c, n, 1);
            var y = GetInput(c, n, 2);
            var o = GetOutput(c, n, 0);
            int es = ShapeHelpers.ElementSize(x);
            byte* pc = cond.Data;
            if (data.Kind == Kind.RankOne)
            {
                long inner = x.NumElements / Math.Max(1, x.Dims[0]) * es;
                for (int i = 0; i < cond.Dims[0]; i++)
                {
                    byte* src = (pc[i] != 0 ? x.Data : y.Data) + i * inner;
                    Buffer.MemoryCopy(src, o.Data + i * inner, inner, inner);
                }
                return TfLiteStatus.Ok;
            }
            int[] cd = data.Kind == Kind.SameShape ? o.Dims : cond.Dims;
            int[] xd = data.Kind == Kind.SameShape ? o.Dims : x.Dims;
            int[] yd = data.Kind == Kind.SameShape ? o.Dims : y.Dims;
            var body = new SelectBody { Pc = pc, Px = x.Data, Py = y.Data, Po = o.Data, Es = es };
            BroadcastIter.ForEach3(o.Dims, cd, xd, yd, ref body);
            return TfLiteStatus.Ok;
        },
    };

    private struct SelectBody : IBroadcastBody3
    {
        public byte* Pc, Px, Py, Po;
        public int Es;

        public readonly void Invoke(long i, long ic, long ix, long iy)
        {
            int es = Es;
            byte* src = Pc[ic] != 0 ? Px + ix * es : Py + iy * es;
            Buffer.MemoryCopy(src, Po + i * es, es, es);
        }
    }
}
