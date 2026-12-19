// Vectorized elementwise and broadcasting engine shared by binary/unary kernels.
// Port note: upstream has per-op reference + optimized broadcast loops (broadcast_loop.h,
// BroadcastBinaryFunction*, optimized_ops::BinaryBroadcastFiveFold...). Results for
// elementwise ops do not depend on traversal order, so the port uses one generic engine:
// collapse the broadcast shape to the fewest dimensions, then run a SIMD inner loop for the
// (contiguous, contiguous), (contiguous, scalar) and (scalar, contiguous) stride patterns.
using System.Numerics;
using System.Runtime.CompilerServices;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

/// <summary>A binary elementwise operation.</summary>
public interface IBinaryOp<T> where T : unmanaged
{
    static abstract T Invoke(T a, T b);
    static abstract Vector<T> Invoke(Vector<T> a, Vector<T> b);
    /// <summary>When false, only the scalar path is used.</summary>
    static virtual bool IsVectorizable => true;
}

/// <summary>A unary elementwise operation.</summary>
public interface IUnaryOp<T> where T : unmanaged
{
    static abstract T Invoke(T a);
    static abstract Vector<T> Invoke(Vector<T> a);
    static virtual bool IsVectorizable => true;
    /// <summary>Ops with a 512-bit form (used first when AVX-512 is available) override this and <see cref="Invoke512"/>.</summary>
    static virtual bool HasVector512 => false;
    static virtual System.Runtime.Intrinsics.Vector512<T> Invoke512(System.Runtime.Intrinsics.Vector512<T> a) => throw new NotSupportedException();
}

/// <summary>Output activation clamp (identity when <see cref="Enabled"/> is false).</summary>
public readonly struct Clamp<T> where T : unmanaged, INumber<T>
{
    public readonly bool Enabled;
    public readonly T Min, Max;

    public Clamp(T min, T max)
    {
        Enabled = true;
        Min = min;
        Max = max;
    }

    public static Clamp<T> None => default;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public T Apply(T x)
    {
        if (!Enabled) return x;
        T y = x < Min ? Min : x;
        return Max < y ? Max : y;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector<T> Apply(Vector<T> x)
    {
        if (!Enabled) return x;
        var lo = new Vector<T>(Min);
        var hi = new Vector<T>(Max);
        x = Vector.ConditionalSelect(Vector.LessThan(x, lo), lo, x);
        return Vector.ConditionalSelect(Vector.LessThan(hi, x), hi, x);
    }
}

public static unsafe class Elementwise
{
    // Port note: tuned on 4 cores (fork-join costs ~2 us; below ~16K elements one thread is faster).
    private const int ParallelThreshold = 1 << 14;

    /// <summary>Applies <typeparamref name="TOp"/> elementwise over identical shapes.</summary>
    public static void Unary<T, TOp>(ReadOnlySpan<T> input, Span<T> output, CpuBackendContext? ctx = null)
        where T : unmanaged where TOp : IUnaryOp<T>
    {
        int n = Math.Min(input.Length, output.Length);
        fixed (T* pi = input) fixed (T* po = output)
        {
            T* i = pi, o = po;
            if (ctx != null && n >= ParallelThreshold && ctx.EffectiveNumThreads > 1)
            {
                int tasks = Math.Min(ctx.EffectiveNumThreads, n / (ParallelThreshold / 4));
                var task = new UnaryTask<T, TOp> { I = i, O = o };
                ctx.ExecuteRanges(tasks, n, ref task);
            }
            else
            {
                UnaryRange<T, TOp>(i, o, n);
            }
        }
    }

    private struct UnaryTask<T, TOp> : IRangeTask where T : unmanaged where TOp : IUnaryOp<T>
    {
        public T* I, O;
        public readonly void Run(long s, long e) => UnaryRange<T, TOp>(I + s, O + s, (int)(e - s));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void UnaryRange<T, TOp>(T* i, T* o, int n) where T : unmanaged where TOp : IUnaryOp<T>
    {
        int k = 0;
        if (TOp.HasVector512 && System.Runtime.Intrinsics.Vector512.IsHardwareAccelerated)
        {
            int vl = System.Runtime.Intrinsics.Vector512<T>.Count;
            for (; k <= n - vl; k += vl)
                Unsafe.WriteUnaligned(o + k, TOp.Invoke512(Unsafe.ReadUnaligned<System.Runtime.Intrinsics.Vector512<T>>(i + k)));
        }
        if (TOp.IsVectorizable && Vector.IsHardwareAccelerated)
        {
            int vl = Vector<T>.Count;
            for (; k <= n - vl; k += vl)
                Unsafe.WriteUnaligned(o + k, TOp.Invoke(Unsafe.ReadUnaligned<Vector<T>>(i + k)));
        }
        for (; k < n; k++) o[k] = TOp.Invoke(i[k]);
    }

    /// <summary>
    /// Binary op with numpy-style broadcasting. <paramref name="shape1"/>/<paramref name="shape2"/>
    /// are the input shapes; <paramref name="outShape"/> is the broadcast result shape.
    /// </summary>
    public static void BroadcastBinary<T, TOp>(ReadOnlySpan<int> shape1, ReadOnlySpan<T> in1,
        ReadOnlySpan<int> shape2, ReadOnlySpan<T> in2, ReadOnlySpan<int> outShape, Span<T> output,
        Clamp<T> clamp, CpuBackendContext? ctx = null)
        where T : unmanaged, INumber<T> where TOp : IBinaryOp<T>
    {
        int rank = outShape.Length;
        long total = 1;
        foreach (int d in outShape) total *= d;
        if (total == 0) return;

        // Fast path: identical shapes or one side scalar.
        bool same = shape1.SequenceEqual(shape2);
        fixed (T* p1 = in1) fixed (T* p2 = in2) fixed (T* po = output)
        {
            T* a = p1, b = p2, o = po;
            int n = (int)total;
            if (same || (in1.Length == n && in2.Length == n))
            {
                RunFlat<T, TOp>(a, 1, b, 1, o, n, clamp, ctx);
                return;
            }
            if (in2.Length == 1 && in1.Length == n)
            {
                RunFlat<T, TOp>(a, 1, b, 0, o, n, clamp, ctx);
                return;
            }
            if (in1.Length == 1 && in2.Length == n)
            {
                RunFlat<T, TOp>(a, 0, b, 1, o, n, clamp, ctx);
                return;
            }

            // General case: compute strides (0 where broadcast) and collapse dims.
            Span<int> ext = stackalloc int[rank];
            Span<long> st1 = stackalloc long[rank];
            Span<long> st2 = stackalloc long[rank];
            BroadcastStrides(shape1, outShape, st1);
            BroadcastStrides(shape2, outShape, st2);
            outShape.CopyTo(ext);
            int cr = Collapse(ext, st1, st2);
            if (cr > MaxRank) throw new NotSupportedException($"Broadcast rank {cr} exceeds {MaxRank}.");
            var task = new OuterTask<T, TOp> { A = a, B = b, O = o, Rank = cr, Clamp = clamp };
            for (int d = 0; d < cr; d++) { task.Ext[d] = ext[d]; task.St1[d] = st1[d]; task.St2[d] = st2[d]; }
            task.Inner = ext[cr - 1];
            long outer = total / task.Inner;

            if (ctx != null && total >= ParallelThreshold && ctx.EffectiveNumThreads > 1 && outer > 1)
            {
                int tasks = (int)Math.Min(outer, ctx.EffectiveNumThreads);
                ctx.ExecuteRanges(tasks, outer, ref task);
            }
            else
            {
                task.Run(0, outer);
            }
        }
    }

    /// <summary>Strides of <paramref name="shape"/> aligned to <paramref name="outShape"/>, 0 on broadcast dims.</summary>
    public static void BroadcastStrides(ReadOnlySpan<int> shape, ReadOnlySpan<int> outShape, Span<long> strides)
    {
        int rank = outShape.Length;
        int pad = rank - shape.Length;
        long s = 1;
        for (int d = rank - 1; d >= 0; d--)
        {
            int sd = d - pad >= 0 ? shape[d - pad] : 1;
            strides[d] = (sd == 1 && outShape[d] != 1) ? 0 : s;
            s *= sd;
        }
    }

    /// <summary>Merges adjacent dimensions that are contiguous for both operands. Returns new rank.</summary>
    private static int Collapse(Span<int> ext, Span<long> s1, Span<long> s2)
    {
        int rank = ext.Length;
        // drop size-1 dims
        int w = 0;
        for (int d = 0; d < rank; d++)
        {
            if (ext[d] == 1) continue;
            ext[w] = ext[d]; s1[w] = s1[d]; s2[w] = s2[d]; w++;
        }
        if (w == 0) { ext[0] = 1; s1[0] = 1; s2[0] = 1; return 1; }
        rank = w;
        w = 0;
        for (int d = 1; d < rank; d++)
        {
            // dim w (outer) and d (inner) can merge if for each operand: s[w] == s[d]*ext[d]
            // (both contiguous) or both strides are zero (both broadcast).
            bool ok1 = (s1[w] == s1[d] * ext[d]) || (s1[w] == 0 && s1[d] == 0);
            bool ok2 = (s2[w] == s2[d] * ext[d]) || (s2[w] == 0 && s2[d] == 0);
            if (ok1 && ok2)
            {
                ext[w] *= ext[d];
                s1[w] = s1[d];
                s2[w] = s2[d];
            }
            else
            {
                w++;
                ext[w] = ext[d]; s1[w] = s1[d]; s2[w] = s2[d];
            }
        }
        return w + 1;
    }

    [InlineArray(MaxRank)] private struct RankInts { private int _e; }
    [InlineArray(MaxRank)] private struct RankLongs { private long _e; }
    private const int MaxRank = 16;

    private struct FlatTask<T, TOp> : IRangeTask where T : unmanaged, INumber<T> where TOp : IBinaryOp<T>
    {
        public T* A, B, O;
        public int Sa, Sb;
        public Clamp<T> Clamp;
        public readonly void Run(long s, long e) => RunInner<T, TOp>(A + s * Sa, Sa, B + s * Sb, Sb, O + s, (int)(e - s), Clamp);
    }

    /// <summary>General broadcast over collapsed dims; row `ob` of the output covers the innermost dim.</summary>
    private struct OuterTask<T, TOp> : IRangeTask where T : unmanaged, INumber<T> where TOp : IBinaryOp<T>
    {
        public T* A, B, O;
        public int Rank, Inner;
        public RankInts Ext;
        public RankLongs St1, St2;
        public Clamp<T> Clamp;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Run(long start, long end)
        {
            int cr = Rank, inner = Inner;
            T* a = A, b = B, o = O;
            var clamp = Clamp;
            int innerS1 = (int)St1[cr - 1], innerS2 = (int)St2[cr - 1];
            RankInts idx = default;
            long rem = start;
            for (int d = cr - 2; d >= 0; d--)
            {
                idx[d] = (int)(rem % Ext[d]);
                rem /= Ext[d];
            }
            for (long ob = start; ob < end; ob++)
            {
                long off1 = 0, off2 = 0;
                for (int d = 0; d < cr - 1; d++)
                {
                    off1 += idx[d] * St1[d];
                    off2 += idx[d] * St2[d];
                }
                RunInner<T, TOp>(a + off1, innerS1, b + off2, innerS2, o + ob * inner, inner, clamp);
                for (int d = cr - 2; d >= 0; d--)
                {
                    if (++idx[d] < Ext[d]) break;
                    idx[d] = 0;
                }
            }
        }
    }

    private static void RunFlat<T, TOp>(T* a, int sa, T* b, int sb, T* o, int n, Clamp<T> clamp, CpuBackendContext? ctx)
        where T : unmanaged, INumber<T> where TOp : IBinaryOp<T>
    {
        if (ctx != null && n >= ParallelThreshold && ctx.EffectiveNumThreads > 1)
        {
            int tasks = Math.Min(ctx.EffectiveNumThreads, n / (ParallelThreshold / 4));
            var task = new FlatTask<T, TOp> { A = a, B = b, O = o, Sa = sa, Sb = sb, Clamp = clamp };
            ctx.ExecuteRanges(tasks, n, ref task);
        }
        else
        {
            RunInner<T, TOp>(a, sa, b, sb, o, n, clamp);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunInner<T, TOp>(T* a, int sa, T* b, int sb, T* o, int n, Clamp<T> clamp)
        where T : unmanaged, INumber<T> where TOp : IBinaryOp<T>
    {
        int k = 0;
        if (TOp.IsVectorizable && Vector.IsHardwareAccelerated)
        {
            int vl = Vector<T>.Count;
            if (sa == 1 && sb == 1)
            {
                for (; k <= n - vl; k += vl)
                    Unsafe.WriteUnaligned(o + k, clamp.Apply(TOp.Invoke(Unsafe.ReadUnaligned<Vector<T>>(a + k), Unsafe.ReadUnaligned<Vector<T>>(b + k))));
            }
            else if (sa == 1 && sb == 0)
            {
                var vb = new Vector<T>(*b);
                for (; k <= n - vl; k += vl)
                    Unsafe.WriteUnaligned(o + k, clamp.Apply(TOp.Invoke(Unsafe.ReadUnaligned<Vector<T>>(a + k), vb)));
            }
            else if (sa == 0 && sb == 1)
            {
                var va = new Vector<T>(*a);
                for (; k <= n - vl; k += vl)
                    Unsafe.WriteUnaligned(o + k, clamp.Apply(TOp.Invoke(va, Unsafe.ReadUnaligned<Vector<T>>(b + k))));
            }
        }
        for (; k < n; k++) o[k] = clamp.Apply(TOp.Invoke(a[(long)k * sa], b[(long)k * sb]));
    }
}
