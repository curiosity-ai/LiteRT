// Port of litert/experimental/custom_ops/gated_delta_net: gated_delta_update_impl.{h,cc} (the kernels),
// gated_delta_update_litert_custom_op.{h,cc} (TrilInvCustomOpKernel, GatedDeltaUpdateCustomOpKernel,
// RegisterGatedDeltaNetCustomOps) and gated_delta_update_tflite_op.{h,cc} (the TFLite custom op registrations).
// Port note: upstream's kernels use Eigen's matrix products; the port writes them as row loops with the same
// operations per element (S' = S·g, kv = S'ᵀk, δ = (v − kv)·β, S = S' + kδᵀ, y = Sᵀq). Eigen's summation order inside
// a product (its packet / blocking choice) is not reproduced, so results agree to float rounding, not bit for bit.
using System.Numerics.Tensors;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Experimental.GatedDeltaNet;

/// <summary>Port of gated_delta_update_impl.h.</summary>
public static class GatedDeltaUpdateImpl
{
    /// <summary>ComputeTrilInv: exact forward substitution for the strictly lower triangular intra-chunk matrix inverse
    /// (I + A)^{-1}.</summary>
    public static void ComputeTrilInv(ReadOnlySpan<float> input, Span<float> output, int totalElements, int c)
    {
        int numMatrices = totalElements / (c * c);
        Span<float> row = c <= 256 ? stackalloc float[c] : new float[c];
        for (int m = 0; m < numMatrices; m++)
        {
            var src = input.Slice(m * c * c, c * c);
            var dst = output.Slice(m * c * c, c * c);
            src.CopyTo(dst);
            for (int i = 1; i < c; i++)
            {
                for (int k = 0; k < i; k++) row[k] = dst[i * c + k];
                for (int j = 0; j < i; j++)
                {
                    float acc = 0.0f;
                    for (int k = j + 1; k < i; k++) acc += row[k] * dst[k * c + j];
                    dst[i * c + j] += acc;
                }
            }
            for (int i = 0; i < c; i++) dst[i * c + i] += 1.0f;
        }
    }

    /// <summary>ComputeGatedDeltaUpdateRecurrent: the recurrent gated delta update, token by token.</summary>
    public static void ComputeGatedDeltaUpdateRecurrent(ReadOnlySpan<float> qT, ReadOnlySpan<float> kT, ReadOnlySpan<float> vT,
        ReadOnlySpan<float> betaT, ReadOnlySpan<float> gT, ReadOnlySpan<float> recState, Span<float> coreOut, Span<float> newRec,
        int b, int h, int n, int dK, int dV, int hK = -1, ReadOnlySpan<int> validLen = default)
    {
        int actualHk = hK > 0 ? hK : h;
        int gqaRatio = h / actualHk;
        Span<float> kv = dV <= 1024 ? stackalloc float[dV] : new float[dV];
        Span<float> delta = dV <= 1024 ? stackalloc float[dV] : new float[dV];
        for (int bh = 0; bh < b * h; bh++)
        {
            int bi = bh / h, hi = bh % h;
            int bhK = bi * actualHk + hi / gqaRatio;
            var s = newRec.Slice(bh * dK * dV, dK * dV);
            recState.Slice(bh * dK * dV, dK * dV).CopyTo(s);
            var q = qT[(bhK * n * dK)..];
            var k = kT[(bhK * n * dK)..];
            var v = vT[(bh * n * dV)..];
            var beta = betaT[(bh * n)..];
            var g = gT[(bh * n)..];
            var o = coreOut[(bh * n * dV)..];
            int activeLen = validLen.IsEmpty ? n : Math.Clamp(validLen[bi], 0, n);
            for (int t = 0; t < activeLen; t++)
                RecurrentStep(s, q.Slice(t * dK, dK), k.Slice(t * dK, dK), v.Slice(t * dV, dV), beta[t], g[t],
                    o.Slice(t * dV, dV), kv, delta, dK, dV);
            if (activeLen < n) o.Slice(activeLen * dV, (n - activeLen) * dV).Clear();
        }
    }

    /// <summary>One token: S' = S·exp(g) (g ≤ 0; padding g > 0 keeps S), kv_mem = S'ᵀk, δ = (v − kv_mem)·max(β, 0),
    /// S = S' + kδᵀ, y = Sᵀq.</summary>
    private static void RecurrentStep(Span<float> s, ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
        float betaRaw, float gRaw, Span<float> o, Span<float> kv, Span<float> delta, int dK, int dV)
    {
        // Valid g_t <= 0 and beta_t > 0; right-padded positions use g_t > 0 and beta_t <= 0 sentinels so state neither
        // decays nor updates on padding.
        float gVal = gRaw <= 0.0f ? MathF.Exp(gRaw) : 1.0f;
        float betaVal = betaRaw > 0.0f ? betaRaw : 0.0f;
        TensorPrimitives.Multiply(s, gVal, s);
        kv.Clear();
        for (int i = 0; i < dK; i++) TensorPrimitives.MultiplyAdd(s.Slice(i * dV, dV), k[i], kv, kv);
        TensorPrimitives.Subtract(v, kv, delta);
        TensorPrimitives.Multiply(delta, betaVal, delta);
        for (int i = 0; i < dK; i++)
        {
            var row = s.Slice(i * dV, dV);
            TensorPrimitives.MultiplyAdd(delta, k[i], row, row);
        }
        o.Clear();
        for (int i = 0; i < dK; i++) TensorPrimitives.MultiplyAdd(s.Slice(i * dV, dV), q[i], o, o);
    }

    /// <summary>ComputeGatedDeltaUpdateChunked: chunks of 64 tokens in the WY form, then the remaining tokens
    /// recurrently.</summary>
    public static void ComputeGatedDeltaUpdateChunked(ReadOnlySpan<float> qT, ReadOnlySpan<float> kT, ReadOnlySpan<float> vT,
        ReadOnlySpan<float> betaT, ReadOnlySpan<float> gT, ReadOnlySpan<float> recState, Span<float> coreOut, Span<float> newRec,
        int b, int h, int n, int dK, int dV, int hK = -1)
    {
        const int chunk = 64;
        int actualHk = hK > 0 ? hK : h;
        int gqaRatio = h / actualHk;
        float[] kv = new float[dV], delta = new float[dV];
        var gCumsum = new float[chunk];
        var kBeta = new float[chunk * dK];
        var vBeta = new float[chunk * dV];
        var aIn = new float[chunk * chunk];
        var a = new float[chunk * chunk];
        var vLocal = new float[chunk * dV];
        var kBetaExp = new float[chunk * dK];
        var kCumdecay = new float[chunk * dK];
        var qExp = new float[chunk * dK];
        var attnInter = new float[chunk * dV];
        var vPrime = new float[chunk * dV];
        var vNew = new float[chunk * dV];
        var aChunk = new float[chunk * chunk];
        var kScaled = new float[chunk * dK];
        var sNext = new float[dK * dV];
        for (int bh = 0; bh < b * h; bh++)
        {
            int bi = bh / h, hi = bh % h;
            int bhK = bi * actualHk + hi / gqaRatio;
            var s = newRec.Slice(bh * dK * dV, dK * dV);
            recState.Slice(bh * dK * dV, dK * dV).CopyTo(s);
            var qB = qT[(bhK * n * dK)..];
            var kB = kT[(bhK * n * dK)..];
            var vB = vT[(bh * n * dV)..];
            var betaB = betaT[(bh * n)..];
            var gB = gT[(bh * n)..];
            var oB = coreOut[(bh * n * dV)..];
            int t = 0;
            for (; t <= n - chunk; t += chunk)
            {
                var qc = qB.Slice(t * dK, chunk * dK);
                var kc = kB.Slice(t * dK, chunk * dK);
                var vc = vB.Slice(t * dV, chunk * dV);
                var betaC = betaB.Slice(t, chunk);
                var gC = gB.Slice(t, chunk);
                var outC = oB.Slice(t * dV, chunk * dV);
                float sum = 0.0f;
                for (int i = 0; i < chunk; i++)
                {
                    sum += gC[i] <= 0.0f ? gC[i] : 0.0f;
                    gCumsum[i] = sum;
                }
                // K_beta / V_beta: rows scaled by max(beta, 0).
                for (int i = 0; i < chunk; i++)
                {
                    float bc = MathF.Max(betaC[i], 0.0f);
                    TensorPrimitives.Multiply(kc.Slice(i * dK, dK), bc, kBeta.AsSpan(i * dK, dK));
                    TensorPrimitives.Multiply(vc.Slice(i * dV, dV), bc, vBeta.AsSpan(i * dV, dV));
                }
                // A_in(i, j) = -(K_beta Kᵀ)(i, j) · exp(g_i − g_j) for j < i.
                Array.Clear(aIn);
                for (int i = 1; i < chunk; i++)
                    for (int j = 0; j < i; j++)
                    {
                        float kkt = TensorPrimitives.Dot(kBeta.AsSpan(i * dK, dK), kc.Slice(j * dK, dK));
                        aIn[i * chunk + j] = -kkt * MathF.Exp(gCumsum[i] - gCumsum[j]);
                    }
                ComputeTrilInv(aIn, a, chunk * chunk, chunk);
                MatMul(a, vBeta, vLocal, chunk, chunk, dV);
                for (int i = 0; i < chunk; i++)
                    TensorPrimitives.Multiply(kBeta.AsSpan(i * dK, dK), MathF.Exp(gCumsum[i]), kBetaExp.AsSpan(i * dK, dK));
                MatMul(a, kBetaExp, kCumdecay, chunk, chunk, dK);
                for (int i = 0; i < chunk; i++)
                    TensorPrimitives.Multiply(qc.Slice(i * dK, dK), MathF.Exp(gCumsum[i]), qExp.AsSpan(i * dK, dK));
                MatMul(qExp, s, attnInter, chunk, dK, dV);
                MatMul(kCumdecay, s, vPrime, chunk, dK, dV);
                TensorPrimitives.Subtract(vLocal, vPrime, vNew);
                // A_chunk(i, j) = (Q Kᵀ)(i, j) · exp(g_i − g_j) for j <= i.
                Array.Clear(aChunk);
                for (int i = 0; i < chunk; i++)
                    for (int j = 0; j <= i; j++)
                        aChunk[i * chunk + j] = TensorPrimitives.Dot(qc.Slice(i * dK, dK), kc.Slice(j * dK, dK))
                                                * MathF.Exp(gCumsum[i] - gCumsum[j]);
                // Out_c = attn_inter + A_chunk · v_new.
                MatMul(aChunk, vNew, outC, chunk, chunk, dV);
                TensorPrimitives.Add(outC, attnInter, outC);
                // S = S · exp(s_last) + K_scaledᵀ · v_new, K_scaled = K rows · exp(s_last − g_i).
                float sLast = gCumsum[chunk - 1];
                for (int i = 0; i < chunk; i++)
                    TensorPrimitives.Multiply(kc.Slice(i * dK, dK), MathF.Exp(sLast - gCumsum[i]), kScaled.AsSpan(i * dK, dK));
                Array.Clear(sNext);
                for (int i = 0; i < chunk; i++)
                    for (int r = 0; r < dK; r++)
                    {
                        var row = sNext.AsSpan(r * dV, dV);
                        TensorPrimitives.MultiplyAdd(vNew.AsSpan(i * dV, dV), kScaled[i * dK + r], row, row);
                    }
                float decay = MathF.Exp(sLast);
                for (int i = 0; i < dK * dV; i++) s[i] = s[i] * decay + sNext[i];
            }
            for (; t < n; t++)
                RecurrentStep(s, qB.Slice(t * dK, dK), kB.Slice(t * dK, dK), vB.Slice(t * dV, dV), betaB[t], gB[t],
                    oB.Slice(t * dV, dV), kv, delta, dK, dV);
        }
    }

    /// <summary>c[m, n] = a[m, k] · b[k, n] (row-major).</summary>
    private static void MatMul(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c, int m, int k, int n)
    {
        c[..(m * n)].Clear();
        for (int i = 0; i < m; i++)
        {
            var row = c.Slice(i * n, n);
            for (int p = 0; p < k; p++)
            {
                TensorPrimitives.MultiplyAdd(b.Slice(p * n, n), a[i * k + p], row, row);
            }
        }
    }
}

/// <summary>Port of <c>TrilInvCustomOpKernel</c> (op "gdn_tril_inv").</summary>
public sealed class TrilInvCustomOpKernel : CustomOpKernel
{
    public override string OpName => "gdn_tril_inv";
    public override int OpVersion => 1;
    public override void Init(ReadOnlySpan<byte> initData) { }
    public override void Destroy() { }

    public override void GetOutputLayouts(IReadOnlyList<Layout> inputLayouts, Layout[] outputLayouts)
    {
        if (inputLayouts.Count != 1 || outputLayouts.Length != 1)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Invalid number of arguments for TrilInv");
        outputLayouts[0] = inputLayouts[0];
    }

    public override void Run(IReadOnlyList<TensorBuffer> inputs, IReadOnlyList<TensorBuffer> outputs)
    {
        if (inputs.Count != 1 || outputs.Count != 1)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Invalid tensor count for TrilInv");
        var dims = inputs[0].TensorType.Layout.Dimensions;
        if (dims.Length < 2) throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Input rank must be >= 2 for TrilInv");
        int c = dims[^1];
        if (dims[^2] != c) throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Inner matrix must be square for TrilInv");
        int total = checked((int)inputs[0].TensorType.Layout.NumElements);
        GatedDeltaUpdateImpl.ComputeTrilInv(inputs[0].AsSpan<float>(), outputs[0].AsSpan<float>(), total, c);
    }
}

/// <summary>Port of <c>GatedDeltaUpdateCustomOpKernel</c> (op "gated_delta_update").</summary>
public sealed class GatedDeltaUpdateCustomOpKernel : CustomOpKernel
{
    private int _mode; // 0: recurrent, 1: chunked

    public override string OpName => "gated_delta_update";
    public override int OpVersion => 1;
    public override void Destroy() { }

    /// <summary>The "mode" attribute of the op's options (0: recurrent, 1: chunked; Run uses the recurrent kernel).</summary>
    public int Mode => _mode;

    public override void Init(ReadOnlySpan<byte> initData)
    {
        if (initData.Length == 0) return;
        var map = LiteRT.Runtime.Kernels.Internal.FlexBuffers.GetRoot(initData.ToArray()).AsMap();
        if (!map["mode"].IsNull) _mode = map["mode"].AsInt32();
    }

    public override void GetOutputLayouts(IReadOnlyList<Layout> inputLayouts, Layout[] outputLayouts)
    {
        if ((inputLayouts.Count != 6 && inputLayouts.Count != 7) || outputLayouts.Length != 2)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Invalid number of arguments for GatedDeltaUpdate");
        outputLayouts[0] = inputLayouts[2]; // v_t shape
        outputLayouts[1] = inputLayouts[5]; // rec_state shape
    }

    public override void Run(IReadOnlyList<TensorBuffer> inputs, IReadOnlyList<TensorBuffer> outputs)
    {
        if ((inputs.Count != 6 && inputs.Count != 7) || outputs.Count != 2)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Invalid tensor count for GatedDeltaUpdate");
        var qDims = inputs[0].TensorType.Layout.Dimensions;
        var vDims = inputs[2].TensorType.Layout.Dimensions;
        if (qDims.Length < 4 || vDims.Length < 4)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Input rank must be >= 4 for GatedDeltaUpdate");
        int b = vDims[0], h = vDims[1], hK = qDims[1], n = vDims[2], dK = qDims[3], dV = vDims[3];
        scoped Span<int> validLen = default;
        if (inputs.Count == 7)
        {
            var type = inputs[6].TensorType;
            if (type.Layout.NumElements != b)
                throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Invalid valid_len tensor size for GatedDeltaUpdate");
            validLen = b <= 256 ? stackalloc int[b] : new int[b];
            if (type.ElementType == ElementType.Int32) inputs[6].AsSpan<int>()[..b].CopyTo(validLen);
            else if (type.ElementType == ElementType.Float32)
            {
                var f = inputs[6].AsSpan<float>();
                for (int i = 0; i < b; i++) validLen[i] = (int)f[i];
            }
            else throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Unsupported valid_len element type for GatedDeltaUpdate");
        }
        // Dispatch to only recurrent implementation for now.
        GatedDeltaUpdateImpl.ComputeGatedDeltaUpdateRecurrent(inputs[0].AsSpan<float>(), inputs[1].AsSpan<float>(),
            inputs[2].AsSpan<float>(), inputs[3].AsSpan<float>(), inputs[4].AsSpan<float>(), inputs[5].AsSpan<float>(),
            outputs[0].AsSpan<float>(), outputs[1].AsSpan<float>(), b, h, n, dK, dV, hK, validLen);
    }
}

/// <summary>Port of <c>RegisterGatedDeltaNetCustomOps</c> and of gated_delta_update_tflite_op.cc.</summary>
public static unsafe class GatedDeltaNetCustomOps
{
    // Upstream registers one static instance of each kernel.
    private static readonly GatedDeltaUpdateCustomOpKernel GdnUpdate = new();
    private static readonly TrilInvCustomOpKernel TrilInv = new();

    /// <summary>RegisterGatedDeltaNetCustomOps: adds the gated_delta_update and gdn_tril_inv kernels to the options.</summary>
    public static void RegisterGatedDeltaNetCustomOps(Options options)
    {
        options.AddCustomOpKernel(GdnUpdate);
        options.AddCustomOpKernel(TrilInv);
    }

    /// <summary>gdn_kernels::TfLiteRegisterer: the TFLite custom ops ("gdn_tril_inv", "gated_delta_update", and their
    /// "custom_call." names).</summary>
    public static void TfLiteRegisterer(MutableOpResolver resolver)
    {
        resolver.AddCustom("custom_call.gdn_tril_inv", TrilInvRegistration());
        resolver.AddCustom("gdn_tril_inv", TrilInvRegistration());
        resolver.AddCustom("custom_call.gated_delta_update", GatedDeltaUpdateRegistration());
        resolver.AddCustom("gated_delta_update", GatedDeltaUpdateRegistration());
    }

    private static TfLiteRegistration TrilInvRegistration() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(n.Inputs.Length, 1);
            EnsureEq(n.Outputs.Length, 1);
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            EnsureTypesEq(output.Type, input.Type);
            EnsureTypesEq(input.Type, TfLiteType.Float32);
            return c.ResizeTensor(output, CopyDims(input));
        },
        Invoke = (c, n) =>
        {
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            int dimsCount = input.Dims.Length;
            Ensure(dimsCount >= 2);
            int cc = input.Dims[dimsCount - 1];
            EnsureEq(input.Dims[dimsCount - 2], cc);
            int total = checked((int)input.NumElements);
            GatedDeltaUpdateImpl.ComputeTrilInv(new ReadOnlySpan<float>(input.Data, total), new Span<float>(output.Data, total), total, cc);
            return TfLiteStatus.Ok;
        },
    };

    private static TfLiteRegistration GatedDeltaUpdateRegistration() => new()
    {
        Prepare = (c, n) =>
        {
            Ensure(n.Inputs.Length == 6 || n.Inputs.Length == 7);
            EnsureEq(n.Outputs.Length, 2);
            var q = GetInput(c, n, 0);
            var k = GetInput(c, n, 1);
            var v = GetInput(c, n, 2);
            var rec = GetInput(c, n, 5);
            EnsureTypesEq(q.Type, TfLiteType.Float32);
            EnsureTypesEq(k.Type, TfLiteType.Float32);
            EnsureTypesEq(v.Type, TfLiteType.Float32);
            EnsureTypesEq(rec.Type, TfLiteType.Float32);
            if (n.Inputs.Length == 7)
            {
                var validLen = GetInput(c, n, 6);
                Ensure(validLen.Type is TfLiteType.Int32 or TfLiteType.Float32);
                EnsureEq(validLen.NumElements, (long)v.Dims[0]);
            }
            var s = c.ResizeTensor(GetOutput(c, n, 0), CopyDims(v));
            return s != TfLiteStatus.Ok ? s : c.ResizeTensor(GetOutput(c, n, 1), CopyDims(rec));
        },
        Invoke = (c, n) =>
        {
            var q = GetInput(c, n, 0);
            var k = GetInput(c, n, 1);
            var v = GetInput(c, n, 2);
            var beta = GetInput(c, n, 3);
            var g = GetInput(c, n, 4);
            var rec = GetInput(c, n, 5);
            var coreOut = GetOutput(c, n, 0);
            var newRec = GetOutput(c, n, 1);
            Ensure(q.Dims.Length >= 4);
            int b = v.Dims[0], h = v.Dims[1], hK = q.Dims[1], nn = v.Dims[2], dK = q.Dims[3], dV = v.Dims[3];
            scoped Span<int> validLen = default;
            if (n.Inputs.Length == 7)
            {
                var t = GetInput(c, n, 6);
                EnsureEq((int)t.NumElements, b);
                validLen = b <= 256 ? stackalloc int[b] : new int[b];
                for (int i = 0; i < b; i++) validLen[i] = t.Type == TfLiteType.Int32 ? ((int*)t.Data)[i] : (int)((float*)t.Data)[i];
            }
            GatedDeltaUpdateImpl.ComputeGatedDeltaUpdateRecurrent(F(q), F(k), F(v), F(beta), F(g), F(rec), FW(coreOut), FW(newRec),
                b, h, nn, dK, dV, hK, validLen);
            return TfLiteStatus.Ok;
        },
    };

    private static ReadOnlySpan<float> F(TfLiteTensor t) => new(t.Data, checked((int)t.NumElements));
    private static Span<float> FW(TfLiteTensor t) => new(t.Data, checked((int)t.NumElements));
}
