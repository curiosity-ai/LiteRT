// Port of tflite/experimental/genai/sdpa.cc (Register_SDPA: the reference kernel of the custom op
// "odml.scaled_dot_product_attention", which genai_ops.cc's GenAIOpsRegisterer adds to a resolver), and the port's
// resolver entry for that custom op.
//
// Upstream's default CPU path never runs this kernel: the XNNPACK delegate claims the custom op (VisitDotAttentionNode,
// OdmlComposites.Sdpa), whether or not a kernel is registered. So in the default mode the port runs XNNPACK's lowering
// and in exact mode (the builtin kernels, with GenAIOpsRegisterer) this reference kernel.
//
// The reference kernel is ported as it is, including what it gets wrong: it scales the query input tensor in place,
// and its batch matrix multiplies read the transposed query (and the transposed probabilities) as if they were not
// transposed, which only gives attention for one query position (upstream's odml_sdpa_test.cc only tests that). It
// does not resize its output.
//
// Port note: upstream's builtin resolver has no kernel for the custom op (with the XNNPACK delegate off, a model with it
// needs GenAIOpsRegisterer); the port has no XNNPACK delegate, so BuiltinOpResolver registers this entry. Where XNNPACK
// would reject the node (see OdmlComposites.Sdpa) the default mode runs the reference kernel. The temporaries live in
// OpData instead of the arena. The other genai custom ops (odml.update_kv_cache, odml.update_external_kv_cache) are in
// GenAiKvCache.cs, registered with this one by GenAIOps.Register (GenAIOpsRegisterer).
using LiteRT.Runtime.Kernels.Internal;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe class OdmlSdpaCustomKernel
{
    public const string CustomName = "odml.scaled_dot_product_attention";

    private const int kQueryTensor = 0, kKeyTensor = 1, kValueTensor = 2, kAttentionMaskTensor = 3;

    private sealed class OpData
    {
        public float Scale;
        public byte[] Options = [];
        public OdmlComposites.Sdpa? Lowering;
        public string? LoweringFailure;
        public bool Lowered;
        // Temporaries (kNumTempTensors): shapes and data.
        public int[] TransposeQ = [], TransposeK = [], MatMul1 = [], Add = [], TransposeV = [], MatMul2 = [], Reshape1 = [],
            Reshape2 = [], BroadcastK = [], BroadcastV = [];
        public float[] TransposeQData = [], TransposeKData = [], MatMul1Data = [], AddData = [], TransposeVData = [],
            MatMul2Data = [], Reshape1Data = [], Reshape2Data = [], BroadcastKData = [], BroadcastVData = [];
    }

    public static TfLiteRegistration Register() => new()
    {
        CustomName = CustomName,
        Init = (c, n, buffer) =>
        {
            var options = buffer.ToArray();
            var lowering = OdmlComposites.Sdpa.Check(c, n, options, out string? failure);
            return new OpData { Options = options, Lowering = lowering, LoweringFailure = failure };
        },
        Prepare = Prepare,
        Invoke = Eval,
    };

    /// <summary>Whether the node's last Prepare chose XNNPACK's lowering, and why it would not be lowered (tests).</summary>
    internal static (bool Lowered, string? Failure) Lowering(TfLiteNode n) =>
        n.UserData is OpData d ? (d.Lowered, d.LoweringFailure) : (false, null);

    /// <summary>The lowering XNNPACK's delegate takes the node with (checked in Init), or null.</summary>
    internal static OdmlComposites.Lowering? LoweringOf(TfLiteNode n) => n.UserData is OpData d ? d.Lowering : null;

    private static float[] Resize(float[] data, int[] shape)
    {
        long count = 1;
        foreach (int d in shape) count *= d;
        return data.Length == count ? data : new float[count];
    }

    private static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n)
    {
        var d = (OpData)n.UserData!;
        d.Lowered = d.Lowering != null && !c.CpuBackendContext.ExactRequantization;
        if (d.Lowered)
        {
            d.Lowering!.Prepare(c, n);
            return TfLiteStatus.Ok;
        }
        // SDPAPrepare.
        EnsureEq(NumInputs(n), 4);
        EnsureEq(NumOutputs(n), 1);
        var q = GetInput(c, n, kQueryTensor);
        var k = GetInput(c, n, kKeyTensor);
        var v = GetInput(c, n, kValueTensor);
        var mask = GetInput(c, n, kAttentionMaskTensor);
        EnsureEq(NumDimensions(q), NumDimensions(k));
        EnsureEq(NumDimensions(k), NumDimensions(v));
        EnsureEq(NumDimensions(v), NumDimensions(mask));
        EnsureEq(NumDimensions(mask), 4);

        float scale = 0f;
        if (d.Options.Length > 0 && FlexBuffers.VerifyBuffer(d.Options))
        {
            var root = FlexBuffers.GetRoot(d.Options);
            if (root.IsMap) scale = root.AsMap()["scale"].AsFloat();
        }
        d.Scale = scale > 0.0f ? scale : 0.0f;
        // If scale is not set, use sqrt(q_tensor->dims->data[3]).
        if (d.Scale == 0.0f) d.Scale = (float)(1 / Math.Sqrt(q.Dims[3]));

        bool mqa = k.Dims[2] == 1;
        // Transposed Q / K: the middle two dimensions swapped.
        d.TransposeQ = [q.Dims[0], q.Dims[2], q.Dims[1], q.Dims[3]];
        d.TransposeK = [k.Dims[0], k.Dims[2], k.Dims[1], k.Dims[3]];
        // Matmul1 output: [q[0], q[2], q[1], k[1]]; the add output is its broadcast with the mask.
        d.MatMul1 = [q.Dims[0], q.Dims[2], q.Dims[1], k.Dims[1]];
        var add = new int[4];
        for (int i = 0; i < 4; i++)
        {
            int a = mask.Dims[i], b = d.MatMul1[i];
            EnsureMsg(a == b || a == 1 || b == 1, "Given shapes are not broadcastable.");
            add[i] = a == 1 ? b : a;
        }
        d.Add = add;
        d.TransposeV = [v.Dims[0], v.Dims[2], v.Dims[3], v.Dims[1]];
        d.MatMul2 = [add[0], add[1], add[2], v.Dims[3]];
        d.Reshape1 = mqa ? [k.Dims[1], k.Dims[3]] : [q.Dims[0], q.Dims[2], q.Dims[3], q.Dims[1]];
        d.Reshape2 = mqa ? [v.Dims[3], v.Dims[1]] : [add[0], add[1], add[3], add[2]];
        d.BroadcastK = [k.Dims[0], q.Dims[2], k.Dims[1], k.Dims[3]];
        d.BroadcastV = [v.Dims[0], q.Dims[2], v.Dims[3], v.Dims[1]];
        d.TransposeQData = Resize(d.TransposeQData, d.TransposeQ);
        d.TransposeKData = Resize(d.TransposeKData, d.TransposeK);
        d.MatMul1Data = Resize(d.MatMul1Data, d.MatMul1);
        d.AddData = Resize(d.AddData, d.Add);
        d.TransposeVData = Resize(d.TransposeVData, d.TransposeV);
        d.MatMul2Data = Resize(d.MatMul2Data, d.MatMul2);
        d.Reshape1Data = Resize(d.Reshape1Data, d.Reshape1);
        d.Reshape2Data = Resize(d.Reshape2Data, d.Reshape2);
        d.BroadcastKData = Resize(d.BroadcastKData, d.BroadcastK);
        d.BroadcastVData = Resize(d.BroadcastVData, d.BroadcastV);
        return TfLiteStatus.Ok;
    }

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n)
    {
        var d = (OpData)n.UserData!;
        if (d.Lowered)
        {
            // XNNPACK's operators run with FTZ + DAZ.
            using var ftz = Internal.Optimized.XnnFpu.Enter();
            d.Lowering!.Eval(c, n);
            return TfLiteStatus.Ok;
        }
        var query = GetInput(c, n, kQueryTensor);
        var key = GetInput(c, n, kKeyTensor);
        var value = GetInput(c, n, kValueTensor);
        var mask = GetInput(c, n, kAttentionMaskTensor);
        var output = GetOutput(c, n, 0);
        float* q = (float*)query.Data;
        bool mqa = key.Dims[2] == 1;
        bool gqa = !mqa && key.Dims[2] != query.Dims[2];

        // scale * q (in place, in the query input).
        long flat = query.NumElements;
        for (long i = 0; i < flat; i++) q[i] = q[i] * d.Scale;

        fixed (float* tq = d.TransposeQData, tk = d.TransposeKData, mm1 = d.MatMul1Data, ad = d.AddData, tv = d.TransposeVData,
               mm2 = d.MatMul2Data, r1 = d.Reshape1Data, r2 = d.Reshape2Data, bk = d.BroadcastKData, bv = d.BroadcastVData)
        {
            // permute q {0, 2, 1, 3}, k {0, 2, 1, 3}.
            Transpose(query.Dims, q, [0, 2, 1, 3], tq);
            Transpose(key.Dims, (float*)key.Data, [0, 2, 1, 3], tk);
            // Broadcast k to the query heads (like torch.repeat_interleave).
            if (gqa) RepeatInterleave(d.TransposeK, tk, d.BroadcastK[1] / d.TransposeK[1], bk);
            // Reshape k for MQA, or transpose q for MHA.
            if (mqa)
            {
                EnsureEq((long)d.TransposeKData.Length, (long)d.Reshape1Data.Length);
                d.TransposeKData.AsSpan().CopyTo(d.Reshape1Data);
            }
            else Transpose(d.TransposeQ, tq, [0, 1, 3, 2], r1);
            // MQA: FC(q, squeezed k); otherwise BMM(k, q) (rhs first: why q is transposed above).
            if (mqa) FullyConnected(d.TransposeQ, tq, d.Reshape1, r1, d.MatMul1, mm1);
            else if (gqa) BatchMatMul(d.BroadcastK, bk, d.Reshape1, r1, mm1);
            else BatchMatMul(d.TransposeK, tk, d.Reshape1, r1, mm1);
            // mask + matmul_out.
            BroadcastAdd4D(mask.Dims, (float*)mask.Data, d.MatMul1, mm1, d.Add, ad);
            // Softmax, in place.
            Softmax(d.Add, ad);
            // permute v {0, 2, 3, 1}.
            Transpose(value.Dims, (float*)value.Data, [0, 2, 3, 1], tv);
            if (gqa) RepeatInterleave(d.TransposeV, tv, d.BroadcastV[1] / d.TransposeV[1], bv);
            // Reshape v for MQA, or transpose the softmax output.
            if (mqa)
            {
                EnsureEq((long)d.TransposeVData.Length, (long)d.Reshape2Data.Length);
                d.TransposeVData.AsSpan().CopyTo(d.Reshape2Data);
            }
            else Transpose(d.Add, ad, [0, 1, 3, 2], r2);
            if (mqa) FullyConnected(d.Add, ad, d.Reshape2, r2, d.MatMul2, mm2);
            else if (gqa) BatchMatMul(d.BroadcastV, bv, d.Reshape2, r2, mm2);
            else BatchMatMul(d.TransposeV, tv, d.Reshape2, r2, mm2);
            // permute out {0, 2, 1, 3}.
            Transpose(d.MatMul2, mm2, [0, 2, 1, 3], (float*)output.Data);
        }
        return TfLiteStatus.Ok;
    }

    /// <summary>reference_ops::Transpose of a 4-D tensor.</summary>
    private static void Transpose(ReadOnlySpan<int> shape, float* input, ReadOnlySpan<int> perm, float* output)
    {
        Span<long> stride = stackalloc long[4];
        long s = 1;
        for (int i = 3; i >= 0; i--) { stride[i] = s; s *= shape[i]; }
        int o0 = shape[perm[0]], o1 = shape[perm[1]], o2 = shape[perm[2]], o3 = shape[perm[3]];
        long s0 = stride[perm[0]], s1 = stride[perm[1]], s2 = stride[perm[2]], s3 = stride[perm[3]];
        long o = 0;
        for (int i0 = 0; i0 < o0; i0++)
            for (int i1 = 0; i1 < o1; i1++)
                for (int i2 = 0; i2 < o2; i2++)
                    for (int i3 = 0; i3 < o3; i3++)
                        output[o++] = input[i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3];
    }

    /// <summary>The kernel's GQA broadcast: each [dims 2, 3] block of each (dim 0, dim 1) repeated <paramref name="repeat"/> times.</summary>
    private static void RepeatInterleave(int[] shape, float* src, int repeat, float* dst)
    {
        long elements = (long)shape[2] * shape[3];
        for (int i = 0; i < shape[0]; i++)
            for (int j = 0; j < shape[1]; j++)
            {
                for (int r = 0; r < repeat; r++)
                {
                    Buffer.MemoryCopy(src, dst, elements * 4, elements * 4);
                    dst += elements;
                }
                src += elements;
            }
    }

    /// <summary>reference_ops::FullyConnected (float, no bias, activation -inf..inf).</summary>
    private static void FullyConnected(int[] inputShape, float* input, int[] weightsShape, float* weights, int[] outputShape, float* output)
    {
        long batches = 1;
        for (int i = 0; i < outputShape.Length - 1; i++) batches *= outputShape[i];
        int outputDepth = weightsShape[^2];
        EnsureEq(outputDepth, outputShape[^1]);
        int accumDepth = weightsShape[^1];
        for (long b = 0; b < batches; b++)
            for (int oc = 0; oc < outputDepth; oc++)
            {
                float total = 0f;
                for (int dd = 0; dd < accumDepth; dd++) total += input[b * accumDepth + dd] * weights[(long)oc * accumDepth + dd];
                output[oc + outputDepth * b] = total + 0.0f;
            }
    }

    /// <summary>reference_ops::BatchMatMul (float): out[j, i] = Σ_k lhs[i, k] · rhs[j, k] per (broadcast) batch.</summary>
    private static void BatchMatMul(int[] lhsShape, float* lhs, int[] rhsShape, float* rhs, float* output)
    {
        // RuntimeShape::ExtendedShape(5, ...).
        Span<int> l = [1, lhsShape[0], lhsShape[1], lhsShape[2], lhsShape[3]];
        Span<int> r = [1, rhsShape[0], rhsShape[1], rhsShape[2], rhsShape[3]];
        static int BroadcastDim(int a, int b) => a == b ? a : a == 1 ? b : a;
        static long Extent(ReadOnlySpan<int> s, int x)
        {
            if (s[x] == 1) return 0;
            long prod = 1;
            for (int i = x + 1; i < s.Length; i++) prod *= s[i];
            return prod;
        }
        long bd0 = BroadcastDim(l[0], r[0]), bd1 = BroadcastDim(l[1], r[1]), bd2 = BroadcastDim(l[2], r[2]);
        long le0 = Extent(l, 0), le1 = Extent(l, 1), le2 = Extent(l, 2);
        long re0 = Extent(r, 0), re1 = Extent(r, 1), re2 = Extent(r, 2);
        long lhsRows = l[3], rhsCols = r[4], accumDepth = l[4];
        for (long b0 = 0; b0 < bd0; b0++)
            for (long b1 = 0; b1 < bd1; b1++)
                for (long b2 = 0; b2 < bd2; b2++)
                {
                    float* lp = lhs + b0 * le0 + b1 * le1 + b2 * le2;
                    float* rp = rhs + b0 * re0 + b1 * re1 + b2 * re2;
                    float* op = output + (b0 * bd1 * bd2 + b1 * bd2 + b2) * lhsRows * rhsCols;
                    for (long j = 0; j < rhsCols; j++)
                        for (long i = 0; i < lhsRows; i++)
                        {
                            float total = 0f;
                            for (long kk = 0; kk < accumDepth; kk++) total += lp[accumDepth * i + kk] * rp[j * accumDepth + kk];
                            op[lhsRows * j + i] = total;
                        }
                }
    }

    /// <summary>reference_ops::BroadcastAdd6DSlow (float, activation -inf..inf) of two 4-D tensors: input1 + input2.</summary>
    private static void BroadcastAdd4D(ReadOnlySpan<int> s1, float* in1, ReadOnlySpan<int> s2, float* in2, ReadOnlySpan<int> so, float* output)
    {
        Span<long> st1 = stackalloc long[4], st2 = stackalloc long[4];
        long a = 1, b = 1;
        for (int i = 3; i >= 0; i--)
        {
            st1[i] = s1[i] == 1 ? 0 : a;
            st2[i] = s2[i] == 1 ? 0 : b;
            a *= s1[i];
            b *= s2[i];
        }
        long o = 0;
        for (int i0 = 0; i0 < so[0]; i0++)
            for (int i1 = 0; i1 < so[1]; i1++)
                for (int i2 = 0; i2 < so[2]; i2++)
                    for (int i3 = 0; i3 < so[3]; i3++)
                        output[o++] = in1[i0 * st1[0] + i1 * st1[1] + i2 * st1[2] + i3 * st1[3]]
                                      + in2[i0 * st2[0] + i1 * st2[1] + i2 * st2[2] + i3 * st2[3]];
    }

    /// <summary>reference_ops::Softmax (float, beta 1), in place.</summary>
    private static void Softmax(int[] shape, float* data)
    {
        int depth = shape[^1];
        long outer = 1;
        for (int i = 0; i < shape.Length - 1; i++) outer *= shape[i];
        for (long i = 0; i < outer; i++)
        {
            float* row = data + i * depth;
            float max = float.MinValue;
            for (int c = 0; c < depth; c++) max = max < row[c] ? row[c] : max; // std::max
            float sum = 0f;
            for (int c = 0; c < depth; c++)
            {
                float e = MathF.Exp((row[c] - max) * 1.0f);
                row[c] = e;
                sum += e;
            }
            for (int c = 0; c < depth; c++) row[c] = row[c] / sum;
        }
    }
}
