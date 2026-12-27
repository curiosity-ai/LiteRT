// Float16 / BFloat16 paths of the builtin kernels (Eigen::half / Eigen::bfloat16 instantiations in
// tflite/kernels/{activations,add,mul,atan2,floor,round,neg,elementwise,maximum_minimum,comparisons,
// reduce}.cc and the reference / optimized ops they call). Eigen evaluates half arithmetic in float and
// rounds the result back to half (round to nearest even) after every operation; the kernels below do the
// same, so results are bit-exact wherever upstream's float function is the libm one.
// Data-movement kernels (CONCATENATION, GATHER, GATHER_ND, PAD, REVERSE_V2, UNPACK, ...) move 16-bit
// values and run the int16 kernels on the raw bits (HalfDispatch.AsInt16).
using System.Runtime.CompilerServices;
using LiteRT.Runtime.Kernels.Internal;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

/// <summary>Conversions between float and the 16-bit float formats.</summary>
public static class HalfUtil
{
    public static bool IsHalf(TfLiteType t) => t is TfLiteType.Float16 or TfLiteType.BFloat16;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float BF16ToFloat(ushort b) => BitConverter.Int32BitsToSingle(b << 16);

    /// <summary>Eigen::bfloat16_impl::float_to_bfloat16_rtne&lt;false&gt;.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort FloatToBF16(float f)
    {
        if (float.IsNaN(f)) return float.IsNegative(f) ? (ushort)0xFFC0 : (ushort)0x7FC0;
        uint input = BitConverter.SingleToUInt32Bits(f);
        uint lsb = (input >> 16) & 1;
        uint roundingBias = 0x7fff + lsb;
        return (ushort)((input + roundingBias) >> 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float F16ToFloat(ushort b) => (float)BitConverter.UInt16BitsToHalf(b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort FloatToF16(float f) => BitConverter.HalfToUInt16Bits((Half)f);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ToFloat(ushort b, bool bf16) => bf16 ? BF16ToFloat(b) : F16ToFloat(b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort FromFloat(float f, bool bf16) => bf16 ? FloatToBF16(f) : FloatToF16(f);

    /// <summary>Rounds a float to the 16-bit format and back (the value an Eigen half operation produces).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Round(float f, bool bf16) => ToFloat(FromFloat(f, bf16), bf16);
}

/// <summary>Wrappers that give a float kernel registration its 16-bit float paths.</summary>
internal static unsafe class HalfDispatch
{
    /// <summary>
    /// Runs <paramref name="reg"/> with every Float16 / BFloat16 input and output viewed as Int16 (for kernels
    /// that only move elements; non-quantized int16 tensors are moved bit for bit).
    /// </summary>
    public static TfLiteRegistration AsInt16(TfLiteRegistration reg)
    {
        var r = reg.Clone(); // keeps InplaceOperator and the rest of the registration
        var prepare = reg.Prepare;
        var invoke = reg.Invoke!;
        r.Prepare = prepare == null ? null : (c, n) => Swapped(c, n, (cc, nn) => prepare(cc, nn));
        r.Invoke = (c, n) => Swapped(c, n, invoke);
        return r;
    }

    private static TfLiteStatus Swapped(TfLiteContext c, TfLiteNode n, KernelInvokeFn f)
    {
        // At most a handful of tensors: record them in a stack bitmask (inputs then outputs).
        int ni = n.Inputs.Length, no = n.Outputs.Length;
        if (ni + no > 62) return f(c, n);
        ulong halfMask = 0, bfMask = 0;
        for (int k = 0; k < ni + no; k++)
        {
            int idx = k < ni ? n.Inputs[k] : n.Outputs[k - ni];
            if (idx < 0) continue;
            var t = c.GetTensor(idx);
            if (t.Type == TfLiteType.Float16) { halfMask |= 1UL << k; t.Type = TfLiteType.Int16; }
            else if (t.Type == TfLiteType.BFloat16) { bfMask |= 1UL << k; t.Type = TfLiteType.Int16; }
        }
        if ((halfMask | bfMask) == 0) return f(c, n);
        try { return f(c, n); }
        finally
        {
            for (int k = 0; k < ni + no; k++)
            {
                int idx = k < ni ? n.Inputs[k] : n.Outputs[k - ni];
                if (idx < 0) continue;
                var t = c.GetTensor(idx);
                if ((halfMask >> k & 1) != 0) t.Type = TfLiteType.Float16;
                else if ((bfMask >> k & 1) != 0) t.Type = TfLiteType.BFloat16;
                else if (k >= ni && t.Type == TfLiteType.Int16) t.Type = (halfMask != 0 ? TfLiteType.Float16 : TfLiteType.BFloat16);
            }
        }
    }

    private sealed class Shadow
    {
        public float[] Data = [];
    }

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<TfLiteNode, Shadow> Shadows = new();

    /// <summary>
    /// QUANTIZE from Float16: upstream widens the input to float32 (exactly) and quantizes it as float32. The
    /// wrapper widens input 0 into a per-node buffer and runs <paramref name="reg"/> on the float32 view.
    /// </summary>
    /// <summary>Set while <see cref="WidenHalfInput"/> prepares the wrapped kernel on a widened Float16 input (the
    /// kernel sees Float32), e.g. to keep a float-only default-mode route off half inputs.</summary>
    [ThreadStatic] internal static bool PreparingWidenedHalf;

    public static TfLiteRegistration WidenHalfInput(TfLiteRegistration reg)
    {
        var r = reg.Clone();
        r.Prepare = (c, n) =>
        {
            var t = GetInput(c, n, 0);
            if (t.Type != TfLiteType.Float16) return reg.Prepare?.Invoke(c, n) ?? TfLiteStatus.Ok;
            var sh = Shadows.GetValue(n, static _ => new Shadow());
            if (sh.Data.Length < t.NumElements) sh.Data = GC.AllocateArray<float>((int)t.NumElements, pinned: true);
            long bytes = t.Bytes;
            t.Type = TfLiteType.Float32;
            t.Bytes = t.NumElements * 4;
            PreparingWidenedHalf = true;
            try { return reg.Prepare?.Invoke(c, n) ?? TfLiteStatus.Ok; }
            finally { t.Type = TfLiteType.Float16; t.Bytes = bytes; PreparingWidenedHalf = false; }
        };
        r.Invoke = (c, n) =>
        {
            var t = GetInput(c, n, 0);
            if (t.Type != TfLiteType.Float16) return reg.Invoke!(c, n);
            Shadows.TryGetValue(n, out var sh);
            Ensure(sh != null && sh.Data.Length >= t.NumElements);
            long count = t.NumElements, bytes = t.Bytes;
            byte* data = t.Data;
            fixed (float* f = sh!.Data)
            {
                ushort* h = (ushort*)data;
                for (long i = 0; i < count; i++) f[i] = HalfUtil.F16ToFloat(h[i]);
                t.Type = TfLiteType.Float32;
                t.Bytes = count * 4;
                t.Data = (byte*)f;
                try { return reg.Invoke!(c, n); }
                finally { t.Type = TfLiteType.Float16; t.Bytes = bytes; t.Data = data; }
            }
        };
        return r;
    }

    /// <summary>
    /// Uses <paramref name="prepare"/> / <paramref name="eval"/> when input 0 is Float16 / BFloat16, else the
    /// original kernel. The original Init runs as usual (its OpData is left untouched on the half path).
    /// </summary>
    /// <summary>
    /// Like <see cref="WithHalf"/> for ops whose builtin kernels reject 16-bit floats but which XNNPACK (upstream's
    /// default CPU path) runs on FLOAT16 tensors: the 16-bit kernels run in the default mode only; exact mode keeps the
    /// builtin kernel (and its error).
    /// </summary>
    public static TfLiteRegistration WithXnnHalf(TfLiteRegistration reg, Func<TfLiteContext, TfLiteNode, TfLiteStatus> prepare,
        Func<TfLiteContext, TfLiteNode, TfLiteStatus> eval)
    {
        var r = reg.Clone();
        var basePrepare = reg.Prepare;
        var baseInvoke = reg.Invoke!;
        static bool Xnn(TfLiteContext c, TfLiteNode n) =>
            GetInput(c, n, 0).Type == TfLiteType.Float16 && !c.CpuBackendContext.ExactRequantization;
        r.Prepare = (c, n) => Xnn(c, n) ? prepare(c, n) : basePrepare?.Invoke(c, n) ?? TfLiteStatus.Ok;
        r.Invoke = (c, n) => Xnn(c, n) ? eval(c, n) : baseInvoke(c, n);
        return r;
    }

    public static TfLiteRegistration WithHalf(TfLiteRegistration reg, Func<TfLiteContext, TfLiteNode, TfLiteStatus> prepare,
        Func<TfLiteContext, TfLiteNode, TfLiteStatus> eval)
    {
        var r = reg.Clone();
        var basePrepare = reg.Prepare;
        var baseInvoke = reg.Invoke!;
        r.Prepare = (c, n) => HalfUtil.IsHalf(GetInput(c, n, 0).Type) ? prepare(c, n) : basePrepare?.Invoke(c, n) ?? TfLiteStatus.Ok;
        r.Invoke = (c, n) => HalfUtil.IsHalf(GetInput(c, n, 0).Type) ? eval(c, n) : baseInvoke(c, n);
        return r;
    }
}

/// <summary>The 16-bit float kernels.</summary>
internal static unsafe class HalfKernels
{
    private static bool Bf(TfLiteTensor t) => t.Type == TfLiteType.BFloat16;

    // ------------------------------------------------------------------ unary

    public static TfLiteStatus PrepareUnary(TfLiteContext c, TfLiteNode n)
    {
        EnsureEq(NumInputs(n), 1);
        EnsureEq(NumOutputs(n), 1);
        var input = GetInput(c, n, 0);
        var output = GetOutput(c, n, 0);
        EnsureTypesEq(input.Type, output.Type);
        return c.ResizeTensor(output, CopyDims(input));
    }

    private static TfLiteStatus Unary(TfLiteContext c, TfLiteNode n, delegate*<float, float> f)
    {
        var input = GetInput(c, n, 0);
        var output = GetOutput(c, n, 0);
        bool bf = Bf(input);
        ushort* x = (ushort*)input.Data, y = (ushort*)output.Data;
        long count = input.NumElements;
        for (long i = 0; i < count; i++) y[i] = HalfUtil.FromFloat(f(HalfUtil.ToFloat(x[i], bf)), bf);
        return TfLiteStatus.Ok;
    }

    private static float TanhH(float x) => MathF.Tanh(x);
    private static float SinH(float x) => MathF.Sin(x);
    private static float CosH(float x) => MathF.Cos(x);
    private static float FloorH(float x) => MathF.Floor(x);
    private static float RoundH(float x) => RoundF.Invoke(x);

    /// <summary>Eigen scalar_logistic_op&lt;half / bfloat16&gt; (the optimized kernel): e = exp(x),
    /// e == inf ? 1 : e / (1 + e), each step rounded to the 16-bit format.</summary>
    private static TfLiteStatus Logistic16(TfLiteContext c, TfLiteNode n)
    {
        var input = GetInput(c, n, 0);
        var output = GetOutput(c, n, 0);
        bool bf = Bf(input);
        ushort* x = (ushort*)input.Data, y = (ushort*)output.Data;
        long count = input.NumElements;
        for (long i = 0; i < count; i++)
        {
            float e = HalfUtil.Round(MathF.Exp(HalfUtil.ToFloat(x[i], bf)), bf);
            float r = float.IsPositiveInfinity(e) ? 1f : e / HalfUtil.Round(1f + e, bf);
            y[i] = HalfUtil.FromFloat(r, bf);
        }
        return TfLiteStatus.Ok;
    }

    public static TfLiteStatus Tanh(TfLiteContext c, TfLiteNode n) => Unary(c, n, &TanhH);
    public static TfLiteStatus Logistic(TfLiteContext c, TfLiteNode n) => Logistic16(c, n);
    public static TfLiteStatus Sin(TfLiteContext c, TfLiteNode n) => Unary(c, n, &SinH);
    public static TfLiteStatus Cos(TfLiteContext c, TfLiteNode n) => Unary(c, n, &CosH);
    public static TfLiteStatus Floor(TfLiteContext c, TfLiteNode n) => Unary(c, n, &FloorH);
    public static TfLiteStatus Round(TfLiteContext c, TfLiteNode n) => Unary(c, n, &RoundH);

    /// <summary>reference_ops::Negate on Eigen::half (both 16-bit formats): flips the sign bit.</summary>
    public static TfLiteStatus Neg(TfLiteContext c, TfLiteNode n)
    {
        var input = GetInput(c, n, 0);
        var output = GetOutput(c, n, 0);
        ushort* x = (ushort*)input.Data, y = (ushort*)output.Data;
        long count = input.NumElements;
        for (long i = 0; i < count; i++) y[i] = (ushort)(x[i] ^ 0x8000);
        return TfLiteStatus.Ok;
    }

    /// <summary>reference_ops::Gelu&lt;Eigen::half&gt;: Eigen array expressions, rounded to half after each operation.</summary>
    public static TfLiteStatus Gelu(TfLiteContext c, TfLiteNode n)
    {
        var p = (TfLiteGeluParams)n.BuiltinData!;
        var input = GetInput(c, n, 0);
        var output = GetOutput(c, n, 0);
        EnsureMsg(input.Type == TfLiteType.Float16, $"GELU does not support {input.Type.GetName()}.");
        ushort* x = (ushort*)input.Data, y = (ushort*)output.Data;
        long count = input.NumElements;
        static float H(float v) => HalfUtil.Round(v, false);
        float half05 = H(0.5f), one = H(1f);
        float kSqrt2dPi = H((float)(2 / Math.Sqrt(Math.PI) * Math.Sqrt(0.5)));
        float c044715 = H(0.044715f), mSqrt1_2 = H((float)-Math.Sqrt(0.5));
        for (long i = 0; i < count; i++)
        {
            float v = HalfUtil.F16ToFloat(x[i]);
            float r;
            if (p.Approximate)
            {
                float cube = H(H(v * v) * v);
                float inner = H(kSqrt2dPi * H(v + H(c044715 * cube)));
                r = H(H(half05 * v) * H(one + H(MathF.Tanh(inner))));
            }
            else
            {
                float erfc = H(Erfc(H(v * mSqrt1_2)));
                r = H(H(half05 * v) * erfc);
            }
            y[i] = HalfUtil.FloatToF16(r);
        }
        return TfLiteStatus.Ok;
    }

    private static float Erfc(float x) => MathUtil.Erfc(x);

    /// <summary>reference_ops::Softmax&lt;half&gt; (SoftmaxHalf).</summary>
    public static TfLiteStatus Softmax(TfLiteContext c, TfLiteNode n)
    {
        var p = (TfLiteSoftmaxParams)n.BuiltinData!;
        var input = GetInput(c, n, 0);
        var output = GetOutput(c, n, 0);
        EnsureMsg(input.Type == TfLiteType.Float16, $"SOFTMAX does not support {input.Type.GetName()}.");
        int depth = input.Dims[^1];
        long outer = depth == 0 ? 0 : input.NumElements / depth;
        ushort* x = (ushort*)input.Data, y = (ushort*)output.Data;
        float beta = p.Beta;
        for (long i = 0; i < outer; i++)
        {
            ushort* xi = x + i * depth;
            ushort* yi = y + i * depth;
            float max = (float)Half.MinValue;
            for (int k = 0; k < depth; k++) max = Math.Max(max, HalfUtil.F16ToFloat(xi[k]));
            float sum = 0f;
            for (int k = 0; k < depth; k++)
            {
                float e = MathF.Exp((HalfUtil.F16ToFloat(xi[k]) - max) * beta);
                yi[k] = HalfUtil.FloatToF16(e);
                sum += e;
            }
            for (int k = 0; k < depth; k++) yi[k] = HalfUtil.FloatToF16(HalfUtil.F16ToFloat(yi[k]) / sum);
        }
        return TfLiteStatus.Ok;
    }

    // ------------------------------------------------------------------ binary (broadcasting)

    public static TfLiteStatus PrepareBinary(TfLiteContext c, TfLiteNode n)
    {
        EnsureEq(NumInputs(n), 2);
        EnsureEq(NumOutputs(n), 1);
        var a = GetInput(c, n, 0);
        var b = GetInput(c, n, 1);
        var output = GetOutput(c, n, 0);
        EnsureTypesEq(a.Type, b.Type);
        if (output.Type != TfLiteType.Bool) output.Type = a.Type;
        return c.ResizeTensor(output, BroadcastShape(a.Dims, b.Dims));
    }

    public static TfLiteStatus PrepareBinarySameShape(TfLiteContext c, TfLiteNode n)
    {
        var a = GetInput(c, n, 0);
        var b = GetInput(c, n, 1);
        Ensure(a.Dims.AsSpan().SequenceEqual(b.Dims));
        return PrepareBinary(c, n);
    }

    public static TfLiteStatus PrepareCompare(TfLiteContext c, TfLiteNode n)
    {
        var output = GetOutput(c, n, 0);
        output.Type = TfLiteType.Bool;
        return PrepareBinary(c, n);
    }

    private static int[] BroadcastShape(int[] a, int[] b)
    {
        int rank = Math.Max(a.Length, b.Length);
        var r = new int[rank];
        for (int i = 0; i < rank; i++)
        {
            int da = i - (rank - a.Length) >= 0 ? a[i - (rank - a.Length)] : 1;
            int db = i - (rank - b.Length) >= 0 ? b[i - (rank - b.Length)] : 1;
            EnsureMsg(da == db || da == 1 || db == 1, "Inputs are not broadcastable.");
            r[i] = da == 1 ? db : da;
        }
        return r;
    }

    /// <summary>Calls <paramref name="f"/>(i, ia, ib) for every output element with the broadcast input offsets.</summary>
    private static void Broadcast<T>(int[] outDims, int[] aDims, int[] bDims, ref T f) where T : struct, IBroadcastBody
    {
        int rank = outDims.Length;
        long total = 1;
        foreach (int d in outDims) total *= d;
        if (total == 0) return;
        Span<long> sa = stackalloc long[Math.Max(rank, 1)], sb = stackalloc long[Math.Max(rank, 1)], idx = stackalloc long[Math.Max(rank, 1)];
        long ma = 1, mb = 1;
        for (int i = rank - 1; i >= 0; i--)
        {
            int ka = i - (rank - aDims.Length), kb = i - (rank - bDims.Length);
            int da = ka >= 0 ? aDims[ka] : 1, db = kb >= 0 ? bDims[kb] : 1;
            sa[i] = da == 1 ? 0 : ma;
            sb[i] = db == 1 ? 0 : mb;
            ma *= da;
            mb *= db;
            idx[i] = 0;
        }
        long oa = 0, ob = 0;
        for (long i = 0; i < total; i++)
        {
            f.Run(i, oa, ob);
            for (int d = rank - 1; d >= 0; d--)
            {
                idx[d]++;
                oa += sa[d];
                ob += sb[d];
                if (idx[d] < outDims[d]) break;
                oa -= sa[d] * outDims[d];
                ob -= sb[d] * outDims[d];
                idx[d] = 0;
            }
        }
    }

    private interface IBroadcastBody { void Run(long i, long ia, long ib); }

    private struct BinaryBody : IBroadcastBody
    {
        public ushort* A, B, O;
        public bool Bf;
        public delegate*<float, float, float> F;
        public float Min, Max;
        public bool Xnn;
        public void Run(long i, long ia, long ib)
        {
            float v = F(HalfUtil.ToFloat(A[ia], Bf), HalfUtil.ToFloat(B[ib], Bf));
            // Round to the 16-bit format first, then clamp (both bounds are representable).
            v = HalfUtil.Round(v, Bf);
            // XNNPACK clamps (only with a fused activation; otherwise it runs the kernel without min / max) with maxps /
            // minps (a > b ? a : b, a < b ? a : b), which turns NaN into the lower bound.
            if (Xnn)
            {
                if (Min != float.NegativeInfinity || Max != float.PositiveInfinity)
                    v = (v > Min ? v : Min) is var lo && lo < Max ? lo : Max;
            }
            else v = Math.Min(Math.Max(v, Min), Max);
            O[i] = HalfUtil.FromFloat(v, Bf);
        }
    }

    private struct CompareBody : IBroadcastBody
    {
        public ushort* A, B;
        public byte* O;
        public bool Bf;
        public delegate*<float, float, bool> F;
        public void Run(long i, long ia, long ib) => O[i] = F(HalfUtil.ToFloat(A[ia], Bf), HalfUtil.ToFloat(B[ib], Bf)) ? (byte)1 : (byte)0;
    }

    private static TfLiteStatus Binary(TfLiteContext c, TfLiteNode n, delegate*<float, float, float> f, TfLiteFusedActivation act,
        bool xnn = false)
    {
        var a = GetInput(c, n, 0);
        var b = GetInput(c, n, 1);
        var output = GetOutput(c, n, 0);
        bool bf = Bf(a);
        float min = float.NegativeInfinity, max = float.PositiveInfinity;
        switch (act)
        {
            case TfLiteFusedActivation.None: break;
            case TfLiteFusedActivation.Relu: min = 0; break;
            case TfLiteFusedActivation.Relu6: min = 0; max = 6; break;
            case TfLiteFusedActivation.ReluN1To1: min = -1; max = 1; break;
            default: throw new TfLiteException($"Unsupported activation for {a.Type.GetName()}.");
        }
        if (act == TfLiteFusedActivation.None && !xnn)
        {
            // CalculateActivationRange<half>: numeric_limits lowest / max (no clamping of finite values).
            min = bf ? HalfUtil.BF16ToFloat(0xFF7F) : (float)Half.MinValue;
            max = bf ? HalfUtil.BF16ToFloat(0x7F7F) : (float)Half.MaxValue;
        }
        var body = new BinaryBody { A = (ushort*)a.Data, B = (ushort*)b.Data, O = (ushort*)output.Data, Bf = bf, F = f, Min = min, Max = max, Xnn = xnn };
        Broadcast(output.Dims, a.Dims, b.Dims, ref body);
        return TfLiteStatus.Ok;
    }

    private static float AddH(float a, float b) => a + b;
    private static float MulH(float a, float b) => a * b;
    private static float MaxH(float a, float b) => a > b ? a : b; // std::max(a, b) (NaN a is kept)
    private static float MinH(float a, float b) => a < b ? a : b;
    private static float Atan2H(float y, float x) => MathF.Atan2(y, x);

    public static TfLiteStatus Add(TfLiteContext c, TfLiteNode n)
    {
        EnsureMsg(GetInput(c, n, 0).Type == TfLiteType.Float16, "ADD supports FLOAT16 but not BFLOAT16.");
        return Binary(c, n, &AddH, ((TfLiteAddParams)n.BuiltinData!).Activation);
    }

    public static TfLiteStatus Mul(TfLiteContext c, TfLiteNode n)
    {
        EnsureMsg(GetInput(c, n, 0).Type == TfLiteType.Float16, "MUL supports FLOAT16 but not BFLOAT16.");
        return Binary(c, n, &MulH, ((TfLiteMulParams)n.BuiltinData!).Activation);
    }

    // XNNPACK's f16 kernels for ops whose builtin kernels have no 16-bit path (SUB, DIV, RELU; see
    // HalfDispatch.WithXnnHalf): f16 -> f32, the f32 operation, f32 -> f16 (round to nearest even; for + - * / the
    // double rounding gives the correctly rounded half), clamped only by a fused activation.
    private static float SubH(float a, float b) => a - b;
    private static float DivH(float a, float b) => a / b;

    public static TfLiteStatus PrepareXnnBinary(TfLiteContext c, TfLiteNode n)
    {
        EnsureMsg(GetInput(c, n, 0).Type == TfLiteType.Float16, "Only FLOAT16 has XNNPACK's 16-bit path.");
        return PrepareBinary(c, n);
    }

    public static TfLiteStatus PrepareXnnUnary(TfLiteContext c, TfLiteNode n)
    {
        EnsureMsg(GetInput(c, n, 0).Type == TfLiteType.Float16, "Only FLOAT16 has XNNPACK's 16-bit path.");
        return PrepareUnary(c, n);
    }

    public static TfLiteStatus SubXnn(TfLiteContext c, TfLiteNode n) =>
        Binary(c, n, &SubH, ((TfLiteSubParams)n.BuiltinData!).Activation, xnn: true);

    public static TfLiteStatus DivXnn(TfLiteContext c, TfLiteNode n) =>
        Binary(c, n, &DivH, ((TfLiteDivParams)n.BuiltinData!).Activation, xnn: true);

    /// <summary>RELU as XNNPACK's f16 clamp to [0, +inf): x > 0 ? x : +0 (NaN and -0 give +0).</summary>
    public static TfLiteStatus ReluXnn(TfLiteContext c, TfLiteNode n)
    {
        var input = GetInput(c, n, 0);
        var output = GetOutput(c, n, 0);
        ushort* x = (ushort*)input.Data, y = (ushort*)output.Data;
        long count = input.NumElements;
        for (long i = 0; i < count; i++) y[i] = HalfUtil.ToFloat(x[i], false) > 0 ? x[i] : (ushort)0;
        return TfLiteStatus.Ok;
    }

    // maximum_minimum.cc: TFLiteOperation<half, MaximumOp>: op(a, b) = a > b ? a : b (MinimumOp: a < b ? a : b),
    // no rounding needed (the result is one of the inputs).
    public static TfLiteStatus Maximum(TfLiteContext c, TfLiteNode n) => Binary(c, n, &MaxH, TfLiteFusedActivation.None);
    public static TfLiteStatus Minimum(TfLiteContext c, TfLiteNode n) => Binary(c, n, &MinH, TfLiteFusedActivation.None);
    public static TfLiteStatus Atan2(TfLiteContext c, TfLiteNode n) => Binary(c, n, &Atan2H, TfLiteFusedActivation.None);

    private static bool EqualH(float a, float b) => a == b;
    private static bool NotEqualH(float a, float b) => a != b;
    private static bool LessH(float a, float b) => a < b;
    private static bool LessEqualH(float a, float b) => a <= b;
    private static bool GreaterH(float a, float b) => a > b;
    private static bool GreaterEqualH(float a, float b) => a >= b;

    private static TfLiteStatus Compare(TfLiteContext c, TfLiteNode n, delegate*<float, float, bool> f)
    {
        var a = GetInput(c, n, 0);
        var b = GetInput(c, n, 1);
        var output = GetOutput(c, n, 0);
        var body = new CompareBody { A = (ushort*)a.Data, B = (ushort*)b.Data, O = output.Data, Bf = Bf(a), F = f };
        Broadcast(output.Dims, a.Dims, b.Dims, ref body);
        return TfLiteStatus.Ok;
    }

    public static TfLiteStatus Equal(TfLiteContext c, TfLiteNode n) => Compare(c, n, &EqualH);
    public static TfLiteStatus NotEqual(TfLiteContext c, TfLiteNode n) => Compare(c, n, &NotEqualH);
    public static TfLiteStatus Less(TfLiteContext c, TfLiteNode n) => Compare(c, n, &LessH);
    public static TfLiteStatus LessEqual(TfLiteContext c, TfLiteNode n) => Compare(c, n, &LessEqualH);
    public static TfLiteStatus Greater(TfLiteContext c, TfLiteNode n) => Compare(c, n, &GreaterH);
    public static TfLiteStatus GreaterEqual(TfLiteContext c, TfLiteNode n) => Compare(c, n, &GreaterEqualH);

    // ------------------------------------------------------------------ SUM (EvalFloat16Sum)

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<TfLiteNode, SumData> SumState = new();

    private sealed class SumData
    {
        public int[] Axes = [];
        public float[] Accum = [];
    }

    public static TfLiteStatus PrepareSum(TfLiteContext c, TfLiteNode n)
    {
        var p = (TfLiteReducerParams)n.BuiltinData!;
        var input = GetInput(c, n, 0);
        var axis = GetInput(c, n, 1);
        var output = GetOutput(c, n, 0);
        EnsureMsg(input.Type == TfLiteType.Float16, $"SUM does not support {input.Type.GetName()}.");
        EnsureMsg(IsConstantTensor(axis), "Half SUM needs a constant axis.");
        output.Type = input.Type;
        int rank = input.Dims.Length;
        var axes = new List<int>();
        foreach (int a0 in ShapeHelpers.ReadInts(axis))
        {
            int a = a0 < 0 ? a0 + rank : a0;
            Ensure(a >= 0 && a < rank);
            if (!axes.Contains(a)) axes.Add(a);
        }
        var shape = new List<int>();
        for (int d = 0; d < rank; d++)
        {
            if (axes.Contains(d)) { if (p.KeepDims) shape.Add(1); }
            else shape.Add(input.Dims[d]);
        }
        var sd = SumState.GetValue(n, static _ => new SumData());
        sd.Axes = [.. axes];
        long outCount = 1;
        foreach (int d in shape) outCount *= d;
        if (sd.Accum.Length < outCount) sd.Accum = new float[outCount];
        return c.ResizeTensor(output, [.. shape]);
    }

    public static TfLiteStatus Sum(TfLiteContext c, TfLiteNode n)
    {
        var input = GetInput(c, n, 0);
        var output = GetOutput(c, n, 0);
        SumState.TryGetValue(n, out var sd);
        Ensure(sd != null);
        int rank = input.Dims.Length;
        long outCount = output.NumElements;
        ushort* x = (ushort*)input.Data, y = (ushort*)output.Data;
        if (input.NumElements == 0)
        {
            for (long i = 0; i < outCount; i++) y[i] = 0; // sum_identity
            return TfLiteStatus.Ok;
        }
        Span<int> idx = stackalloc int[Math.Max(rank, 1)];
        Span<long> outStride = stackalloc long[Math.Max(rank, 1)];
        long s = 1;
        for (int d = rank - 1; d >= 0; d--)
        {
            bool reduced = Array.IndexOf(sd.Axes, d) >= 0;
            outStride[d] = reduced ? 0 : s;
            if (!reduced) s *= input.Dims[d];
            idx[d] = 0;
        }
        var acc = sd!.Accum;
        Array.Clear(acc, 0, (int)outCount);
        long total = input.NumElements, o = 0;
        for (long i = 0; i < total; i++)
        {
            acc[o] += HalfUtil.F16ToFloat(x[i]);
            for (int d = rank - 1; d >= 0; d--)
            {
                idx[d]++;
                o += outStride[d];
                if (idx[d] < input.Dims[d]) break;
                o -= outStride[d] * input.Dims[d];
                idx[d] = 0;
            }
        }
        for (long i = 0; i < outCount; i++) y[i] = HalfUtil.FloatToF16(acc[i]);
        return TfLiteStatus.Ok;
    }
}
