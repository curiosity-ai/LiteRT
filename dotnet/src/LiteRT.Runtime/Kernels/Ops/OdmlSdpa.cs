// Port of XNNPACK's native lowering of odml.scaled_dot_product_attention (tflite/delegates/xnnpack/xnnpack_delegate.cc:
// VisitScaledDotAttentionCompositeNode, VisitDotAttentionNode), for the STABLEHLO_COMPOSITE of that name and the custom
// op (OdmlSdpaCustomKernel). The delegate builds this XNNPACK subgraph:
//   q' = q · scale ("scale" attribute read through a float pointer, flexbuffers_util.h; else 1 / sqrt(H) as a constant)
//   logits [B, N, T, S] = bmm(transpose(q', 0 2 1 3), transpose(k, 0 2 1 3)ᵀ)
//       (GQA: q reshaped to [B, G, N / G, T, H] against k [B, G, 1, S, H]; MQA: a fully connected layer on k [S, H])
//   with "logit_cap": logits = tanh(logits / cap) · cap
//   logits = mask + logits (broadcast);  probs = softmax(logits)
//   out [B, T, N, H] = transpose(bmm(probs, transpose(v, 0 2 3 1)ᵀ), 0 2 1 3)
// XNNPACK's f32 GEMM / batch matrix multiply micro-kernels compute every output as one multiply-add chain over the
// reduction dimension in order, starting from a zero bias (fused on FMA machines, mul + add on SSE / AVX), whatever the
// tile: the port runs its packed GEMM (the same chains) per head on strided views of q, k, v and the output instead of
// materializing the transposes and reshapes, which do not change any value. The binary ops are IEEE operations; tanh
// and softmax are XNNPACK's micro-kernels (XnnUnary).
//
// Port note: the delegate checks types, head and sequence dimensions when it decides to delegate, and the rest (rank 4,
// q heads a multiple of the KV heads) only when it builds the subgraph, where a failure makes the whole delegate fail
// (and the interpreter falls back to the builtin kernels); the port checks everything in Init, on the model's shapes,
// and runs the decomposition (or, for the custom op, the genai reference kernel) when a check fails. Shapes the
// XNNPACK subgraph could not reshape at run time (k and v with different [B, S, G], a key batch other than the query's,
// a mask that does not broadcast to [B, N, T, S], MQA with a batch other than 1, which upstream only DCHECKs) are
// rejected the same way. Messages leave out upstream's node index and source location.
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal static unsafe partial class OdmlComposites
{
    internal sealed class Sdpa : Lowering
    {
        private const string Op = "odml.scaled_dot_product_attention";

        /// <summary>The multiplier of q: the "scale" attribute or 1 / sqrt(H) of the model's query shape.</summary>
        public float Scale;
        /// <summary>The "logit_cap" attribute, if any.</summary>
        public float? Cap;
        public bool HasMask;
        private int _b, _t, _n, _g, _h, _s;
        private long _mb, _mn, _mt, _ms;
        private float[] _qs = [], _logits = [];
        private PackedMatrix[] _kPacks = [], _vPacks = [];

        /// <summary>VisitScaledDotAttentionCompositeNode's checks, and VisitDotAttentionNode's subgraph-building ones.</summary>
        public static Sdpa? Check(TfLiteContext c, TfLiteNode n, byte[] attributes, out string? reason)
        {
            reason = CheckNode(c, n, attributes, out var sdpa);
            return reason == null ? sdpa : null;
        }

        private static string EnsureEqMessage(string a, string b, long x, long y) => $"{a} != {b} ({x} != {y})";

        private static string? CheckFloat32(TfLiteTensor t, int index) =>
            t.Type != TfLiteType.Float32 ? $"CheckTensorType: unsupported type {t.Type.GetName()} in tensor #{index}" : null;

        private static string? CheckNode(TfLiteContext c, TfLiteNode n, byte[] attributes, out Sdpa? sdpa)
        {
            sdpa = null;
            // Port note: upstream reads inputs 0-2 and output 0 unchecked.
            if (n.Inputs.Length < 3) return $"unexpected number of inputs ({n.Inputs.Length}) in {Op} operator";
            if (n.Outputs.Length < 1) return $"unexpected number of outputs ({n.Outputs.Length}) in {Op} operator";
            float? scale = null, cap = null;
            if (attributes.Length > 0)
            {
                // Port note: upstream reads the flexbuffer without verifying it.
                if (!FlexBuffers.VerifyBuffer(attributes)) return $"malformed attributes flexbuffer in {Op} operator";
                var root = FlexBuffers.GetRoot(attributes);
                if (root.IsMap)
                {
                    var map = root.AsMap();
                    scale = map["scale"].AsFloatPointer();
                    cap = map["logit_cap"].AsFloatPointer();
                }
            }
            var ids = n.Inputs;
            TfLiteTensor? q = Tensor(c, ids[0]), k = Tensor(c, ids[1]), v = Tensor(c, ids[2]);
            if (q == null || k == null || v == null) return $"invalid tensor index in {Op} operator";
            if (CheckFloat32(q, ids[0]) is { } e0) return e0;
            if (CheckFloat32(k, ids[1]) is { } e1) return e1;
            if (CheckFloat32(v, ids[2]) is { } e2) return e2;
            // Port note: an optional (-1) mask slot counts as no mask; upstream would index tensors[-1].
            TfLiteTensor? mask = n.Inputs.Length > 3 && ids[3] != TfLiteConstants.OptionalTensor ? Tensor(c, ids[3]) : null;
            if (n.Inputs.Length > 3 && ids[3] != TfLiteConstants.OptionalTensor)
            {
                if (mask == null) return $"invalid tensor index in {Op} operator";
                if (CheckFloat32(mask, ids[3]) is { } e3) return e3;
            }
            var output = Tensor(c, n.Outputs[0]);
            if (output == null) return $"invalid tensor index in {Op} operator";
            if (CheckFloat32(output, n.Outputs[0]) is { } e4) return e4;
            // Port note: rank 4 (the transposes' permutations and query_dim->size) is checked before the dimensions
            // upstream indexes.
            foreach (var t in new[] { q, k, v })
                if (t.Dims.Length != 4) return EnsureEqMessage("query_dim->size", "4", t.Dims.Length, 4);
            if (mask != null && mask.Dims.Length is < 1 or > 4) return $"unsupported mask rank ({mask.Dims.Length}) in {Op} operator";
            // Head dimension match.
            if (q.Dims[3] != k.Dims[3])
                return EnsureEqMessage("query_proj.dims->data[query_proj.dims->size - 1]", "key_proj.dims->data[key_proj.dims->size - 1]", q.Dims[3], k.Dims[3]);
            if (q.Dims[3] != v.Dims[3])
                return EnsureEqMessage("query_proj.dims->data[query_proj.dims->size - 1]", "value_proj.dims->data[value_proj.dims->size - 1]", q.Dims[3], v.Dims[3]);
            // Max sequence length match.
            if (mask != null)
            {
                if (k.Dims[1] != mask.Dims[^1])
                    return EnsureEqMessage("key_proj.dims->data[1]", "atten_mask->dims->data[atten_mask->dims->size - 1]", k.Dims[1], mask.Dims[^1]);
                if (v.Dims[1] != mask.Dims[^1])
                    return EnsureEqMessage("value_proj.dims->data[1]", "atten_mask->dims->data[atten_mask->dims->size - 1]", v.Dims[1], mask.Dims[^1]);
            }
            // Attention type.
            if (k.Dims[2] <= 0 || q.Dims[2] % k.Dims[2] != 0)
                return EnsureEqMessage("query_proj.dims->data[2] % key_proj.dims->data[2]", "0", k.Dims[2] <= 0 ? -1 : q.Dims[2] % k.Dims[2], 0);
            if (ShapeError(q, k, v, mask) is { } e5) return e5;
            sdpa = new Sdpa
            {
                Scale = scale ?? (float)(1.0f / Math.Sqrt(q.Dims[3])),
                Cap = cap,
                HasMask = mask != null,
            };
            return null;
        }

        /// <summary>Shapes the lowered subgraph cannot run (see the port note above).</summary>
        private static string? ShapeError(TfLiteTensor q, TfLiteTensor k, TfLiteTensor v, TfLiteTensor? mask)
        {
            if (!k.Dims.AsSpan(0, 3).SequenceEqual(v.Dims.AsSpan(0, 3)))
                return $"mismatching key and value shapes in {Op} operator";
            if (k.Dims[0] != q.Dims[0]) return $"mismatching query and key batches in {Op} operator";
            if (k.Dims[2] == 1 && k.Dims[0] != 1) return $"unsupported MQA batch ({k.Dims[0]}) in {Op} operator";
            if (mask != null)
            {
                ReadOnlySpan<int> logits = [q.Dims[0], q.Dims[2], q.Dims[1], k.Dims[1]];
                int r = mask.Dims.Length;
                for (int i = 0; i < r; i++)
                {
                    int m = mask.Dims[r - 1 - i], l = logits[3 - i];
                    if (m != 1 && m != l) return $"mask shape does not broadcast to the attention logits in {Op} operator";
                }
            }
            return null;
        }

        public override void Prepare(TfLiteContext c, TfLiteNode n)
        {
            var q = GetInput(c, n, 0);
            var k = GetInput(c, n, 1);
            var v = GetInput(c, n, 2);
            var mask = HasMask ? GetInput(c, n, 3) : null;
            foreach (var t in new[] { q, k, v }) EnsureMsg(t.Dims.Length == 4, $"unsupported rank in {Op} operator");
            EnsureMsg(q.Dims[3] == k.Dims[3] && q.Dims[3] == v.Dims[3], $"mismatching head dimensions in {Op} operator");
            EnsureMsg(k.Dims[2] > 0 && q.Dims[2] % k.Dims[2] == 0, $"query heads are not a multiple of the key heads in {Op} operator");
            if (mask != null) EnsureMsg(mask.Dims.Length is >= 1 and <= 4 && mask.Dims[^1] == k.Dims[1], $"mismatching mask shape in {Op} operator");
            if (ShapeError(q, k, v, mask) is { } e) Fail(e);
            (_b, _t, _n, _h) = (q.Dims[0], q.Dims[1], q.Dims[2], q.Dims[3]);
            (_s, _g) = (k.Dims[1], k.Dims[2]);
            _mb = _mn = _mt = _ms = 0;
            if (mask != null)
            {
                // Strides of the mask over the logits [B, N, T, S] (0 where it broadcasts).
                Span<long> st = stackalloc long[4];
                int r = mask.Dims.Length;
                long stride = 1;
                for (int i = 0; i < 4; i++)
                {
                    int md = i < r ? mask.Dims[r - 1 - i] : 1;
                    st[3 - i] = md == 1 ? 0 : stride;
                    stride *= md;
                }
                (_mb, _mn, _mt, _ms) = (st[0], st[1], st[2], st[3]);
            }
            long qn = q.NumElements;
            if (_qs.Length != qn) _qs = new float[qn];
            int groups = _b * _g;
            if (_kPacks.Length != groups)
            {
                foreach (var pk in _kPacks) pk.Dispose();
                foreach (var pk in _vPacks) pk.Dispose();
                _kPacks = new PackedMatrix[groups];
                _vPacks = new PackedMatrix[groups];
                for (int i = 0; i < groups; i++) { _kPacks[i] = new PackedMatrix(); _vPacks[i] = new PackedMatrix(); }
            }
            EnsureLogits(c.CpuBackendContext.EffectiveNumThreads);
            ControlFlowCommon.EnsureOk(c.ResizeTensor(GetOutput(c, n, 0), CopyDims(q)));
        }

        private void EnsureLogits(int threads)
        {
            long need = (long)Math.Max(1, threads) * _t * _s;
            if (_logits.Length < need) _logits = new float[need];
        }

        public override void Eval(TfLiteContext c, TfLiteNode n)
        {
            var q = GetInput(c, n, 0);
            var k = GetInput(c, n, 1);
            var v = GetInput(c, n, 2);
            var output = GetOutput(c, n, 0);
            int heads = _b * _n;
            if (heads == 0 || _t == 0 || _h == 0) return;
            var ctx = c.CpuBackendContext;
            int threads = ctx.EffectiveNumThreads;
            EnsureLogits(threads);
            fixed (float* qs = _qs)
            fixed (float* logits = _logits)
            {
                // q' = q · scale.
                TensorPrimitives.Multiply(new ReadOnlySpan<float>(q.Data, _qs.Length), Scale, new Span<float>(qs, _qs.Length));
                if (_s == 0)
                {
                    // Empty key sequence: every output is a sum of no products.
                    new Span<float>(output.Data, _qs.Length).Clear();
                    return;
                }
                // The GEMMs' right-hand sides per (b, g), packed like XNNPACK packs its dynamic weights: k [S, H] (rows of
                // stride G·H) and v as [S (k), H (n)].
                // Port note: for a few query rows (decode) v is not packed: probs · v runs as one multiply-add per (s, h)
                // into the output row, s in order (the same chains as the GEMM), streaming v's rows.
                int groups = _b * _g;
                // MQA (one KV head) is two fully connected layers in XNNPACK's lowering (dynamic weights k [S, H] and
                // v [H, S]), the others batch matrix multiplies: the FC may take the nr2 kernel (x86 without AVX).
                var kind = _g == 1 ? XnnGemmKind.FullyConnected : XnnGemmKind.BatchMatMul;
                // XNNPACK's batch: T rows per head for the batch matrix multiplies, N · T for MQA's fully connected layers.
                int xnnM = _g == 1 ? _n * _t : _t;
                bool directV = _t <= DirectVRows && !Gemm.UsesC4(kind, _h) && Gemm.ArmGemmOrder(kind, xnnM, _h) == Gemm.ArmOrder.Chain;
                long packItems = directV ? groups : 2L * groups;
                var pack = new PackTask { K = (float*)k.Data, V = (float*)v.Data, KPacks = _kPacks, VPacks = _vPacks, S = _s, G = _g, H = _h, Kind = kind };
                if (threads > 1 && groups > 1 && (long)groups * _s * _h >= 1 << 15) ctx.ExecuteRanges((int)Math.Min(threads, packItems), packItems, ref pack);
                else pack.Run(0, packItems);
                long work = (long)heads * _t * _s * _h;
                // Heads split across threads (each running single-threaded GEMMs), or one head at a time on all threads.
                int tasks = threads > 1 && heads >= threads && work >= 1 << 14 ? threads : 1;
                var task = new HeadsTask
                {
                    Qs = qs, V = directV ? (float*)v.Data : null, Mask = HasMask ? (float*)GetInput(c, n, 3).Data : null, Out = (float*)output.Data, Logits = logits,
                    KPacks = _kPacks, VPacks = _vPacks, T = _t, N = _n, G = _g, H = _h, S = _s, Mb = _mb, Mn = _mn, Mt = _mt, Ms = _ms,
                    HasCap = Cap.HasValue, CapValue = Cap ?? 0f, Heads = heads, Tasks = tasks, Ctx = ctx, XnnM = xnnM,
                    GemmCtx = tasks == 1 ? ctx : null,
                };
                if (tasks > 1) ctx.ExecuteRanges(tasks, tasks, ref task);
                else task.Run(0, 1);
            }
        }

        private struct PackTask : IRangeTask
        {
            public float* K, V;
            public PackedMatrix[] KPacks, VPacks;
            public int S, G, H;
            public XnnGemmKind Kind;

            public readonly void Run(long start, long end)
            {
                int groups = KPacks.Length;
                for (long item = start; item < end; item++)
                {
                    int bg = (int)(item % groups);
                    long b = bg / G, g = bg % G;
                    long offset = (b * S * G + g) * H;
                    if (item < groups) KPacks[bg].PackRowMajorNK(K + offset, S, H, G * H, Kind);  // W[s, h] = k[b, s, g, h]
                    else VPacks[bg].PackRowMajorKN(V + offset, H, S, G * H, Kind);                 // W[h, s] = v[b, s, g, h]
                }
            }
        }

        private const int DirectVRows = 4;

        private struct HeadsTask : IRangeTask
        {
            public float* Qs, V, Mask, Out, Logits;
            public PackedMatrix[] KPacks, VPacks;
            public int T, N, G, H, S, Heads, Tasks, XnnM;
            public long Mb, Mn, Mt, Ms;
            public float CapValue;
            public bool HasCap;
            public CpuBackendContext Ctx;
            public CpuBackendContext? GemmCtx;

            public readonly void Run(long start, long end)
            {
                for (long task = start; task < end; task++)
                {
                    long h0 = (long)Heads * task / Tasks, h1 = (long)Heads * (task + 1) / Tasks;
                    float* l = Logits + task * T * S;
                    for (long head = h0; head < h1; head++) Head(head, l);
                }
            }

            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            private readonly void Head(long head, float* l)
            {
                int t = T, nh = N, h = H, s = S;
                long bi = head / nh, ni = head % nh;
                long bg = bi * G + ni / (nh / G);
                float inf = float.PositiveInfinity;
                // logits [T, S] = q'[b, :, n, :] · kᵀ (rows of stride N·H).
                Gemm.Run(t, s, h, Qs + (bi * t * nh + ni) * h, nh * h, KPacks[bg], l, s, null, -inf, inf, GemmCtx, xnnM: XnnM);
                for (int ti = 0; ti < t; ti++)
                {
                    float* lr = l + (long)ti * s;
                    var row = new Span<float>(lr, s);
                    if (HasCap)
                    {
                        // tanh(logits / cap) · cap.
                        TensorPrimitives.Divide(row, CapValue, row);
                        if (!XnnUnary.Tanh(row, row))
                            for (int i = 0; i < s; i++) lr[i] = MathF.Tanh(lr[i]);
                        TensorPrimitives.Multiply(row, CapValue, row);
                    }
                    if (Mask != null)
                    {
                        float* m = Mask + bi * Mb + ni * Mn + ti * Mt;
                        if (Ms != 0) TensorPrimitives.Add(new ReadOnlySpan<float>(m, s), row, row);
                        else TensorPrimitives.Add(row, m[0], row);
                    }
                    if (XnnUnary.SoftmaxSupported) XnnUnary.SoftmaxRow(lr, lr, s);
                    else ActivationsKernel.SoftmaxFloat(row, row, 1, s, 1.0f, Ctx);
                }
                // out[b, :, n, :] = probs [T, S] · v [S, H] (rows of stride N·H).
                float* o = Out + (bi * t * nh + ni) * h;
                if (V == null)
                {
                    Gemm.Run(t, h, s, l, s, VPacks[bg], o, nh * h, null, -inf, inf, GemmCtx, xnnM: XnnM);
                    return;
                }
                long vs = (long)G * h;
                float* vg = V + (bi * s * G + bg % G) * h;
                for (int ti = 0; ti < t; ti++)
                {
                    float* orow = o + (long)ti * nh * h, p = l + (long)ti * s;
                    new Span<float>(orow, h).Clear();
                    for (int si = 0; si < s; si++) Axpy(p[si], vg + si * vs, orow, h);
                    // XNNPACK's sse GEMMs (x86 without AVX) clamp with minps(acc, +inf) then maxps(acc, -inf): a NaN
                    // output becomes +inf there (Gemm does the same).
                    if (!Avx.IsSupported && Sse.IsSupported)
                        for (int i = 0; i < h; i++)
                            if (float.IsNaN(orow[i])) orow[i] = inf;
                }
            }

            /// <summary>o[i] = a · x[i] + o[i] (fused where the GEMM fuses).</summary>
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static void Axpy(float a, float* x, float* o, int n)
            {
                int i = 0;
                if (Vector512.IsHardwareAccelerated)
                {
                    var va = Vector512.Create(a);
                    for (; i + 16 <= n; i += 16) Vector512.MultiplyAddEstimate(va, Vector512.Load(x + i), Vector512.Load(o + i)).Store(o + i);
                }
                if (Vector256.IsHardwareAccelerated)
                {
                    var va = Vector256.Create(a);
                    for (; i + 8 <= n; i += 8) Vector256.MultiplyAddEstimate(va, Vector256.Load(x + i), Vector256.Load(o + i)).Store(o + i);
                }
                if (Vector128.IsHardwareAccelerated)
                {
                    var va = Vector128.Create(a);
                    for (; i + 4 <= n; i += 4) Vector128.MultiplyAddEstimate(va, Vector128.Load(x + i), Vector128.Load(o + i)).Store(o + i);
                }
                for (; i < n; i++) o[i] = Fma.IsSupported || AdvSimd.IsSupported ? MathF.FusedMultiplyAdd(a, x[i], o[i]) : a * x[i] + o[i];
            }
        }
    }
}
