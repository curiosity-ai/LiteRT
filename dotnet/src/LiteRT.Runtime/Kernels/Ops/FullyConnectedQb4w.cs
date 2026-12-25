// XNNPACK's dynamically quantized FULLY_CONNECTED with blockwise int4 weights (qd8-f32-qb4w / qdu8-f32-qb4w), which
// LiteRT's default CPU path (the XNNPACK delegate) runs for float32 inputs with constant int4 filters that carry
// BlockwiseQuantization (or symmetric last-dimension BlockwiseQuantizationV2) with fp16 block scales:
//   tflite/delegates/xnnpack/xnnpack_delegate.cc GetBlockwiseQuantization / CheckFp16Scale /
//   ValidateBlockwiseQuantization / VisitFullyConnectedNode (xnn_datatype_qbint4), and from XNNPACK (the commit
//   LiteRT-LM pins, 3d9b1d60):
//   src/operators/fully-connected-nc.c xnn_create_fully_connected_nc_qd8_f32_qb4w_f16_scales (fp16 -> bf16 scales),
//     check_block_size, setup_packing_params_qs8_qc4w_izp_1;
//   src/reference/packing.cc xnn_pack_qs8_qb4w_gemm_goi_w (kernel zero point 0: signed nibbles; the per-channel
//     "ksum" = -Σ over 16-value chunks of (Σ w) · bf16 scale, accumulated in float in k order);
//   src/microparams-init.c xnn_init_blockwise_scale_bf16_params (bf16(scale / 16): weights are used << 4);
//   src/configs/gemm-config.c init_qdu8_f32_qb4w_gemm_config / init_qd8_f32_qb4w_gemm_config (variant choice);
//   src/subgraph.c convert_gemm_to_qduint8 (unsigned activations where the qdu8 config exists);
//   src/qd8-f32-qb4w-gemm/gen/*-avx512vnni-prfm.c, *-avx2.c, *-sse2-ld128.c / *-sse41-ld128.c / *-avx-ld128.c.
// The three x86 micro-kernel families round differently, so the port reproduces each:
//   Avx512Vnni (qdu8, AVX512-VNNI): v = ksum·zp_u8; per block v = fma(float(Σ a_u8·w), s, v); v·inv_scale + bias.
//   Avx2 (qd8, AVX2 + FMA): four float lanes per channel (k mod 8 in {0,1} / {2,3} / {4,5} / {6,7}), lane 0 starting
//     at ksum·zp, per block lane = fma(float(lane sum), s, lane); then (l0 + l1) + (l2 + l3), fma(·, inv_scale, bias).
//   Sse (qd8, SSE2 / SSE4.1 / AVX): v = ksum·zp; per block v = v + float(Σ a·w)·s; v·inv_scale + bias.
// Port note: the builtin kernels (FullyConnected4Bit / BlockwiseFullyConnected in FullyConnectedBlockwise.cs)
// quantize activations and accumulate differently; they are kept for InterpreterOptions.ExactRequantization = true.
// Port note: .NET 11 exposes vpdpbusd zmm only through AvxVnni.V512, which also requires AVX-VNNI (absent on
// Cascade Lake / Ice Lake server). The Avx512Vnni variant computes the same exact int32 block sums with AVX-512BW
// (vpmaddubsw of offset-binary nibbles w + 8 with the signed activations q, widened by vpmaddwd; then
// Σ a_u8·w = Σ (w + 8)·q − 8·Σ q + 128·Σ w), so its float steps are XNNPACK's.
// Port note: off x86 the port uses the Sse arithmetic; XNNPACK's NEON kernels (and KleidiAI's qp8 kernels) are not
// reproduced bit for bit.
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal static unsafe class FullyConnectedQb4w
{
    /// <summary>The XNNPACK micro-kernel family whose arithmetic is reproduced (see the file header).</summary>
    public enum Variant { Avx512Vnni, Avx2, Sse }

    /// <summary>Test hook: the variant Prepare packs for on this thread (null: <see cref="Current"/>).</summary>
    [ThreadStatic] internal static Variant? ForcedVariant;

    /// <summary>The variant FULLY_CONNECTED prepares for.</summary>
    public static Variant Selected => ForcedVariant ?? Current;

    /// <summary>The family XNNPACK selects on this CPU.</summary>
    public static Variant Current =>
        HasAvx512Vnni ? Variant.Avx512Vnni
        : Avx2.IsSupported && Fma.IsSupported ? Variant.Avx2
        : Variant.Sse;

    /// <summary>Whether <paramref name="v"/>'s optimized kernel can run here (tests run the lower ones too).</summary>
    public static bool CanRun(Variant v) => v switch
    {
        Variant.Avx512Vnni => Avx512BW.IsSupported && Simd512.IsSupported,
        Variant.Avx2 => Avx2.IsSupported && Fma.IsSupported,
        _ => true,
    };

    /// <summary>XNNPACK's xnn_arch_x86_avx512vnni (CPUID.(7,0):ECX[11] with the AVX-512 state the kernel needs).</summary>
    private static readonly bool HasAvx512Vnni = DetectAvx512Vnni();

    private static bool DetectAvx512Vnni()
    {
        if (!X86Base.IsSupported || !Avx512BW.IsSupported || !Simd512.IsSupported) return false;
        var (_, _, ecx, _) = X86Base.CpuId(7, 0);
        return (ecx & (1 << 11)) != 0;
    }

    public sealed class Data : IDisposable
    {
        public Variant Variant;
        public int K, N, BlockSize, Blocks, Nr, Panels;
        public nint Source;
        public ScratchBuffer Weights;   // nibble-packed weights, panel layout of the variant
        public ScratchBuffer Scales;    // bf16 block scales as float (/ 16 for the c8 kernels), [panel][block][Nr]
        public ScratchBuffer KSum;      // packed ksum per output channel (Panels · Nr)
        public ScratchBuffer WSum;      // Avx512Vnni: 128 · Σ w per [panel][block][16]
        public ScratchBuffer Quant;     // quantized activation rows (signed q)
        public ScratchBuffer QSum;      // Avx512Vnni: 8 · Σ q per [row][block]
        public float[] InvScales = [];
        public int[] ZeroPoints = [];

        public void Dispose()
        {
            Weights.Free();
            Scales.Free();
            KSum.Free();
            WSum.Free();
            Quant.Free();
            QSum.Free();
        }
    }

    /// <summary>
    /// Port of the delegate's checks for a qbint4 FULLY_CONNECTED filter (GetBlockwiseQuantization,
    /// ValidateBlockwiseQuantization, CheckFp16Scale) and the operator's check_block_size, for a float32 node.
    /// </summary>
    public static bool Applies(TfLiteContext c, TfLiteFullyConnectedParams p, TfLiteTensor input, TfLiteTensor filter,
        TfLiteTensor? bias, TfLiteTensor output, out int blockSize, out TfLiteTensor? scale)
    {
        blockSize = 0;
        scale = null;
        if (c.CpuBackendContext.ExactRequantization) return false;
        if (input.Type != TfLiteType.Float32 || output.Type != TfLiteType.Float32 || filter.Type != TfLiteType.Int4) return false;
        if (p.Activation is not (TfLiteFusedActivation.None or TfLiteFusedActivation.Relu or TfLiteFusedActivation.ReluN1To1
            or TfLiteFusedActivation.Relu6)) return false;
        if (!IsConstantTensor(filter) || filter.Dims.Length != 2 || filter.Sparsity != null || filter.Data == null) return false;
        int scaleIndex, quantizedDim;
        bool v2 = false;
        if (filter.Quantization.Blockwise is { } b1)
        {
            scaleIndex = b1.Scale;
            blockSize = b1.BlockSize;
            quantizedDim = b1.QuantizedDimension;
        }
        else if (filter.Quantization.BlockwiseV2 is { } b2)
        {
            if (b2.ZeroPoint != TfLiteConstants.OptionalTensor) return false;
            blockSize = b2.BlockSize;
            if (b2.BlockShape.Length > 0)
            {
                int rank = b2.BlockShape.Length;
                if (rank < 2 || filter.Dims.Length != rank) return false;
                for (int d = 0; d < rank - 1; d++) if (b2.BlockShape[d] != 1) return false;
                blockSize = b2.BlockShape[rank - 1];
            }
            scaleIndex = b2.Scale;
            quantizedDim = b2.QuantizedDimension;
            v2 = true;
        }
        else return false;
        if (quantizedDim != 0 || blockSize <= 0 || blockSize % 32 != 0) return false;
        int outCh = filter.Dims[0], inCh = filter.Dims[1];
        if (outCh <= 0 || inCh <= 0 || inCh % blockSize != 0) return false;
        if (scaleIndex < 0 || scaleIndex >= c.TensorsSize) return false;
        var s = c.GetTensor(scaleIndex);
        if (s.Type != TfLiteType.Float16 || !IsConstantTensor(s) || s.Data == null) return false;
        long n = s.NumElements;
        if (n <= 0 || s.Bytes < n * 2) return false;
        for (long i = 0; i < n; i++)
        {
            // CheckFp16Scale (fp16 subnormals are normal in fp32) and check_block_size on the bf16 value.
            float f = (float)((Half*)s.Data)[i];
            if (f < 0 || (f != 0 && !float.IsNormal(f))) return false;
            float bf = BFloat16ToFloat(FloatToBFloat16(f));
            if (bf < 0 || (bf != 0 && !float.IsNormal(bf))) return false;
        }
        int blocks = inCh / blockSize;
        if (v2)
        {
            if (s.Dims.Length != 2 || s.Dims[0] != outCh || s.Dims[1] != blocks) return false;
        }
        else if (n != (long)outCh * blocks || (s.Dims.Length == 2 && (s.Dims[0] != outCh || s.Dims[1] != blocks))) return false;
        if (input.NumElements % inCh != 0) return false;
        if (bias != null && (bias.Type != TfLiteType.Float32 || bias.NumElements != outCh)) return false;
        scale = s;
        return true;
    }

    /// <summary>math_cvt_bf16_fp32: round to nearest even (NaN keeps its quiet bit).</summary>
    public static ushort FloatToBFloat16(float x)
    {
        uint bits = BitConverter.SingleToUInt32Bits(x);
        if ((bits & 0x7F800000u) != 0x7F800000u) bits += 0x7FFFu + ((bits >> 16) & 1u);
        else if ((bits & 0x007FFFFFu) != 0) bits |= 0x00400000u;
        return (ushort)(bits >> 16);
    }

    public static float BFloat16ToFloat(ushort b) => BitConverter.UInt32BitsToSingle((uint)b << 16);

    public static void Prepare(TfLiteTensor filter, int blockSize, TfLiteTensor scale, Data d, Variant variant)
    {
        if (d.Source == (nint)filter.Data && d.Variant == variant && d.BlockSize == blockSize) return;
        int n = filter.Dims[0], k = filter.Dims[1];
        int blocks = k / blockSize;
        int nr = variant == Variant.Avx512Vnni ? 16 : 8;
        int panels = (n + nr - 1) / nr;
        d.Variant = variant;
        d.K = k;
        d.N = n;
        d.BlockSize = blockSize;
        d.Blocks = blocks;
        d.Nr = nr;
        d.Panels = panels;
        byte* w = d.Weights.Get<byte>((long)panels * nr * k / 2);
        float* sc = d.Scales.Get<float>((long)panels * blocks * nr);
        float* ks = d.KSum.Get<float>((long)panels * nr);
        int* ws = variant == Variant.Avx512Vnni ? d.WSum.Get<int>((long)panels * blocks * nr) : null;
        var row = new sbyte[k];
        Half* hs = (Half*)scale.Data;
        fixed (sbyte* r = row)
        {
            for (int ch = 0; ch < panels * nr; ch++)
            {
                int pnl = ch / nr, lane = ch % nr;
                if (ch < n) PackedInt.Unpack((sbyte*)filter.Data + (long)ch * k / 2, k, 4, r);
                else Array.Clear(row);
                // Packed ksum (xnn_pack_qs8_qb4w_gemm_goi_w with input zero point 1): one float subtraction per 16
                // values, (float)ksum * 1 * bf16 scale (unscaled), in k order.
                float acc = 0;
                for (int c0 = 0; c0 < k; c0 += 16)
                {
                    int s16 = 0;
                    for (int i = 0; i < 16; i++) s16 += r[c0 + i];
                    float bs = ch < n ? BFloat16ToFloat(FloatToBFloat16((float)hs[(long)ch * blocks + c0 / blockSize])) : 0;
                    acc -= (float)s16 * 1 * bs;
                }
                ks[ch] = acc;
                for (int b = 0; b < blocks; b++)
                {
                    float bs = ch < n ? BFloat16ToFloat(FloatToBFloat16((float)hs[(long)ch * blocks + b])) : 0;
                    // XNNPACK stores bf16(scale / 16) (exact: a power-of-two step of a bf16 value) for its weights << 4;
                    // the c8 kernels do the same, the Avx512Vnni kernel sums unshifted weights and takes the scale
                    // itself (float(16 x) · (s / 16) and float(x) · s are the same exact product).
                    sc[((long)pnl * blocks + b) * nr + lane] = variant == Variant.Avx512Vnni ? bs : BFloat16ToFloat(FloatToBFloat16(bs / 16.0f));
                    if (ws != null)
                    {
                        int sum = 0;
                        for (int i = b * blockSize; i < (b + 1) * blockSize; i++) sum += r[i];
                        ws[((long)pnl * blocks + b) * nr + lane] = 128 * sum;
                    }
                }
                byte* pw = w + (long)pnl * nr * k / 2;
                if (variant == Variant.Avx512Vnni)
                {
                    // [panel][k / 8][16 channels][4]: low nibble w + 8 of k + i, high nibble w + 8 of k + 4 + i.
                    for (int g = 0; g < k / 8; g++)
                        for (int i = 0; i < 4; i++)
                            pw[(long)g * 64 + lane * 4 + i] = (byte)(((r[g * 8 + i] + 8) & 0xF) | (((r[g * 8 + 4 + i] + 8) & 0xF) << 4));
                }
                else
                {
                    // XNNPACK's c8 layout (nr = 8, kr = 8): [panel][k / 16][8 channels][8]: low nibble k + i, high k + 8 + i.
                    for (int g = 0; g < k / 16; g++)
                        for (int i = 0; i < 8; i++)
                            pw[(long)g * 64 + lane * 8 + i] = (byte)((r[g * 16 + i] & 0xF) | (r[g * 16 + 8 + i] << 4));
                }
            }
        }
        d.Source = (nint)filter.Data;
    }

    private struct QuantizeRowsTask : IRangeTask
    {
        public float* X, Inv;
        public byte* Dst;
        public int* Zp, QSum;
        public int K, BlockSize;
        public readonly void Run(long start, long end)
        {
            for (long r = start; r < end; r++)
            {
                byte* row = Dst + r * K;
                Qd8.QuantizeRow(X + r * K, K, row, K, out Zp[r], out Inv[r]);
                // q + 128 -> q (signed); 8 · Σ q per block for the Avx512Vnni kernel. K is a multiple of 32.
                int blocks = K / BlockSize;
                for (int b = 0; b < blocks; b++)
                {
                    int sum = 0;
                    for (int i = b * BlockSize; i < (b + 1) * BlockSize; i += 32)
                    {
                        var v = Vector256.Load(row + i) ^ Vector256.Create((byte)0x80);
                        v.Store(row + i);
                        if (QSum != null)
                        {
                            var (lo, hi) = Vector256.Widen(v.AsSByte());
                            var (a, bb) = Vector256.Widen(lo + hi);
                            sum += Vector256.Sum(a + bb);
                        }
                    }
                    if (QSum != null) QSum[r * blocks + b] = 8 * sum;
                }
            }
        }
    }

    public static void Eval(TfLiteContext c, TfLiteFullyConnectedParams p, TfLiteTensor input, TfLiteTensor? bias,
        TfLiteTensor output, Data d)
    {
        int k = d.K;
        int rows = (int)(input.NumElements / k);
        if (rows == 0) return;
        if (d.InvScales.Length < rows)
        {
            d.InvScales = new float[rows];
            d.ZeroPoints = new int[rows];
        }
        byte* q = d.Quant.Get<byte>((long)rows * k);
        int* qs = d.Variant == Variant.Avx512Vnni ? d.QSum.Get<int>((long)rows * d.Blocks) : null;
        var cpu = c.CpuBackendContext;
        int threads = cpu.EffectiveNumThreads;
        CalculateActivationRange(p.Activation, out float actMin, out float actMax);
        fixed (float* inv = d.InvScales)
        fixed (int* zp = d.ZeroPoints)
        {
            var qt = new QuantizeRowsTask { X = (float*)input.Data, K = k, BlockSize = d.BlockSize, Dst = q, Zp = zp, Inv = inv, QSum = qs };
            if (threads > 1 && rows >= 2 && (long)rows * k >= 1 << 15) cpu.ExecuteRanges(Math.Min(threads, rows), rows, ref qt);
            else qt.Run(0, rows);
            var t = new GemmTask
            {
                Variant = d.Variant, A = q, K = k, Rows = rows, N = d.N, Nr = d.Nr, Blocks = d.Blocks, BlockSize = d.BlockSize,
                W = d.Weights.As<byte>(), Scales = d.Scales.As<float>(), KSum = d.KSum.As<float>(), WSum = d.WSum.As<int>(),
                QSum = qs, Inv = inv, Zp = zp,
                Bias = bias != null ? (float*)bias.Data : null, Out = (float*)output.Data, Min = actMin, Max = actMax,
            };
            long work = (long)rows * d.N * k;
            int panels = d.Panels;
            if (threads <= 1 || work < 1 << 17)
            {
                t.ByRows = false;
                t.Run(0, panels);
            }
            else if (panels >= 2 * threads || rows <= 4)
            {
                t.ByRows = false;
                cpu.ExecuteRanges(Math.Min(threads * 4, panels), panels, ref t);
            }
            else
            {
                t.ByRows = true;
                int tiles = (rows + 3) / 4;
                cpu.ExecuteRanges(Math.Min(threads, tiles), tiles, ref t);
            }
        }
    }

    internal struct GemmTask : IRangeTask
    {
        public Variant Variant;
        public byte* A, W;
        public float* Scales, KSum, Inv, Bias, Out;
        public int* Zp, WSum, QSum;
        public int K, Rows, N, Nr, Blocks, BlockSize;
        public float Min, Max;
        public bool ByRows;

        public readonly void Run(long start, long end)
        {
            int p0 = 0, p1 = (N + Nr - 1) / Nr, r0 = 0, r1 = Rows;
            if (ByRows)
            {
                r0 = (int)start * 4;
                r1 = Math.Min(Rows, (int)end * 4);
            }
            else
            {
                p0 = (int)start;
                p1 = (int)end;
            }
            for (int pn = p0; pn < p1; pn++)
            {
                int r = r0;
                if (Variant == Variant.Avx512Vnni)
                {
                    for (; r + 4 <= r1; r += 4) PanelBw4(this, pn, r);
                    for (; r < r1; r++) PanelBw1(this, pn, r);
                }
                else if (Avx2.IsSupported)
                    for (; r < r1; r++) PanelC8Avx2(this, pn, r);
                else
                    for (; r < r1; r++) PanelC8(this, pn, r);
            }
        }
    }

    // ------------------------------------------------------------------ Avx512Vnni (qdu8-f32-qb4w 16c8 avx512vnni)

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store16(in GemmTask t, int pn, int row, Vector512<float> v)
    {
        // vmaxps / vminps with the bound second, like XNNPACK (a NaN becomes the bound).
        v = Avx512F.Min(Avx512F.Max(v, Vector512.Create(t.Min)), Vector512.Create(t.Max));
        int n0 = pn * 16;
        float* o = t.Out + (long)row * t.N + n0;
        int cols = Math.Min(16, t.N - n0);
        if (cols == 16) v.Store(o);
        else for (int j = 0; j < cols; j++) o[j] = v.GetElement(j);
    }

    /// <summary>
    /// One row, 16 channels: per 32 values (4 groups of 8), vpmaddubsw of the w + 8 nibbles with the broadcast signed
    /// activations into int16 (|sum| ≤ 8 · 2 · 15 · 128 = 30720), widened by vpmaddwd; the block sum is then corrected
    /// to Σ a_u8·w (see the file header) and goes through XNNPACK's fma.
    /// </summary>
    /// <summary>Bytes ahead of the weight stream that the single-row kernel prefetches (A/B: 2048 ~8% faster than none).</summary>
    private const int PrefetchDistance = 2048;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PanelBw1(in GemmTask t, int pn, int row)
    {
        int k = t.K, bs = t.BlockSize, blocks = t.Blocks;
        byte* w = t.W + (long)pn * 8 * k;
        float* s = t.Scales + (long)pn * blocks * 16;
        int* ws = t.WSum + (long)pn * blocks * 16;
        int* qs = t.QSum + (long)row * blocks;
        byte* a = t.A + (long)row * k;
        var mask = Vector512.Create((byte)0x0F);
        var ones = Vector512.Create((short)1);
        var v = Vector512.Load(t.KSum + pn * 16) * Vector512.Create((float)(t.Zp[row] + 128));
        for (int b = 0; b < blocks; b++)
        {
            var acc = Vector512.Load(ws) - Vector512.Create(qs[b]);
            for (int g = 0; g < bs; g += 32)
            {
                var w0 = Vector512.Load(w);
                var w1 = Vector512.Load(w + 64);
                var w2 = Vector512.Load(w + 128);
                var w3 = Vector512.Load(w + 192);
                // Like XNNPACK's -prfm kernels: weights stream from L3 / DRAM, the hardware prefetcher alone lags.
                Sse.Prefetch0(w + PrefetchDistance);
                Sse.Prefetch0(w + PrefetchDistance + 64);
                Sse.Prefetch0(w + PrefetchDistance + 128);
                Sse.Prefetch0(w + PrefetchDistance + 192);
                var h0 = Avx512BW.MultiplyAddAdjacent(w0 & mask, Vector512.Create(*(int*)a).AsSByte());
                var h1 = Avx512BW.MultiplyAddAdjacent((w0.AsUInt16() >> 4).AsByte() & mask, Vector512.Create(*(int*)(a + 4)).AsSByte());
                h0 += Avx512BW.MultiplyAddAdjacent(w1 & mask, Vector512.Create(*(int*)(a + 8)).AsSByte());
                h1 += Avx512BW.MultiplyAddAdjacent((w1.AsUInt16() >> 4).AsByte() & mask, Vector512.Create(*(int*)(a + 12)).AsSByte());
                h0 += Avx512BW.MultiplyAddAdjacent(w2 & mask, Vector512.Create(*(int*)(a + 16)).AsSByte());
                h1 += Avx512BW.MultiplyAddAdjacent((w2.AsUInt16() >> 4).AsByte() & mask, Vector512.Create(*(int*)(a + 20)).AsSByte());
                h0 += Avx512BW.MultiplyAddAdjacent(w3 & mask, Vector512.Create(*(int*)(a + 24)).AsSByte());
                h1 += Avx512BW.MultiplyAddAdjacent((w3.AsUInt16() >> 4).AsByte() & mask, Vector512.Create(*(int*)(a + 28)).AsSByte());
                acc += Avx512BW.MultiplyAddAdjacent(h0 + h1, ones);
                w += 256;
                a += 32;
            }
            v = Vector512.FusedMultiplyAdd(Vector512.ConvertToSingle(acc), Vector512.Load(s), v);
            s += 16;
            ws += 16;
        }
        v *= Vector512.Create(t.Inv[row]);
        v += t.Bias != null ? LoadBias16(t, pn) : Vector512<float>.Zero;
        Store16(t, pn, row, v);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> LoadBias16(in GemmTask t, int pn)
    {
        int n0 = pn * 16;
        if (n0 + 16 <= t.N) return Vector512.Load(t.Bias + n0);
        var tmp = stackalloc float[16];
        for (int j = 0; j < 16; j++) tmp[j] = n0 + j < t.N ? t.Bias[n0 + j] : 0;
        return Vector512.Load(tmp);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<short> Mad(Vector512<byte> w, byte* a) => Avx512BW.MultiplyAddAdjacent(w, Vector512.Create(*(int*)a).AsSByte());

    /// <summary><see cref="PanelBw1"/> for four rows (the weights are unpacked once per group).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PanelBw4(in GemmTask t, int pn, int row)
    {
        int k = t.K, bs = t.BlockSize, blocks = t.Blocks;
        byte* w = t.W + (long)pn * 8 * k;
        float* s = t.Scales + (long)pn * blocks * 16;
        int* ws = t.WSum + (long)pn * blocks * 16;
        int* qs = t.QSum + (long)row * blocks;
        byte* a0 = t.A + (long)row * k;
        byte* a1 = a0 + k, a2 = a1 + k, a3 = a2 + k;
        var mask = Vector512.Create((byte)0x0F);
        var ones = Vector512.Create((short)1);
        var ksum = Vector512.Load(t.KSum + pn * 16);
        var v0 = ksum * Vector512.Create((float)(t.Zp[row] + 128));
        var v1 = ksum * Vector512.Create((float)(t.Zp[row + 1] + 128));
        var v2 = ksum * Vector512.Create((float)(t.Zp[row + 2] + 128));
        var v3 = ksum * Vector512.Create((float)(t.Zp[row + 3] + 128));
        for (int b = 0; b < blocks; b++)
        {
            var wsum = Vector512.Load(ws);
            var c0 = wsum - Vector512.Create(qs[b]);
            var c1 = wsum - Vector512.Create(qs[blocks + b]);
            var c2 = wsum - Vector512.Create(qs[2 * blocks + b]);
            var c3 = wsum - Vector512.Create(qs[3 * blocks + b]);
            for (int g = 0; g < bs; g += 32)
            {
                Vector512<short> h0 = default, h1 = default, h2 = default, h3 = default;
                for (int j = 0; j < 32; j += 8)
                {
                    var wb = Vector512.Load(w);
                    var lo = wb & mask;
                    var hi = (wb.AsUInt16() >> 4).AsByte() & mask;
                    h0 += Mad(lo, a0 + j) + Mad(hi, a0 + j + 4);
                    h1 += Mad(lo, a1 + j) + Mad(hi, a1 + j + 4);
                    h2 += Mad(lo, a2 + j) + Mad(hi, a2 + j + 4);
                    h3 += Mad(lo, a3 + j) + Mad(hi, a3 + j + 4);
                    w += 64;
                }
                c0 += Avx512BW.MultiplyAddAdjacent(h0, ones);
                c1 += Avx512BW.MultiplyAddAdjacent(h1, ones);
                c2 += Avx512BW.MultiplyAddAdjacent(h2, ones);
                c3 += Avx512BW.MultiplyAddAdjacent(h3, ones);
                a0 += 32; a1 += 32; a2 += 32; a3 += 32;
            }
            var sv = Vector512.Load(s);
            s += 16;
            ws += 16;
            v0 = Vector512.FusedMultiplyAdd(Vector512.ConvertToSingle(c0), sv, v0);
            v1 = Vector512.FusedMultiplyAdd(Vector512.ConvertToSingle(c1), sv, v1);
            v2 = Vector512.FusedMultiplyAdd(Vector512.ConvertToSingle(c2), sv, v2);
            v3 = Vector512.FusedMultiplyAdd(Vector512.ConvertToSingle(c3), sv, v3);
        }
        var bias = t.Bias != null ? LoadBias16(t, pn) : Vector512<float>.Zero;
        Store16(t, pn, row, v0 * Vector512.Create(t.Inv[row]) + bias);
        Store16(t, pn, row + 1, v1 * Vector512.Create(t.Inv[row + 1]) + bias);
        Store16(t, pn, row + 2, v2 * Vector512.Create(t.Inv[row + 2]) + bias);
        Store16(t, pn, row + 3, v3 * Vector512.Create(t.Inv[row + 3]) + bias);
    }

    // ------------------------------------------------------------------ Avx2 / Sse (qd8-f32-qb4w 8c8 / 4c8 layouts)

    /// <summary>
    /// Avx2 / Sse variants with AVX2: per 16-value chunk, the four int32 lanes per channel of XNNPACK's c8 kernels
    /// (vpmaddwd of the sign-extended activations with the << 4 weights).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PanelC8Avx2(in GemmTask t, int pn, int row)
    {
        int k = t.K, bs = t.BlockSize, blocks = t.Blocks;
        byte* w = t.W + (long)pn * 4 * k;
        float* s = t.Scales + (long)pn * blocks * 8;
        byte* a = t.A + (long)row * k;
        var mask = Vector128.Create((byte)0xF0);
        float zp = t.Zp[row];
        bool avx2Variant = t.Variant == Variant.Avx2;
        // Avx2: float lanes per channel pair (ch 2q: lanes 0-3 | ch 2q + 1: lanes 4-7), lane 0 = ksum · zp.
        Vector256<float> f0, f1, f2, f3;
        var ks = t.KSum + pn * 8;
        var vz = Vector256.Create(zp);
        f0 = Vector256.Create(ks[0], 0, 0, 0, ks[1], 0, 0, 0) * vz;
        f1 = Vector256.Create(ks[2], 0, 0, 0, ks[3], 0, 0, 0) * vz;
        f2 = Vector256.Create(ks[4], 0, 0, 0, ks[5], 0, 0, 0) * vz;
        f3 = Vector256.Create(ks[6], 0, 0, 0, ks[7], 0, 0, 0) * vz;
        // Sse: one float per channel.
        var v = Vector256.Load(ks) * vz;
        for (int b = 0; b < blocks; b++)
        {
            Vector256<int> c0 = default, c1 = default, c2 = default, c3 = default;
            for (int g = 0; g < bs; g += 16)
            {
                // The 8 activations in both halves (vpbroadcastq + vpmovsxbw).
                var xa = Avx2.ConvertToVector256Int16(Vector128.Create(*(ulong*)a).AsSByte());
                var xb = Avx2.ConvertToVector256Int16(Vector128.Create(*(ulong*)(a + 8)).AsSByte());
                var w0 = Vector128.Load(w);
                var w1 = Vector128.Load(w + 16);
                var w2 = Vector128.Load(w + 32);
                var w3 = Vector128.Load(w + 48);
                c0 += Avx2.MultiplyAddAdjacent(xa, Avx2.ConvertToVector256Int16(((w0.AsUInt32() << 4).AsByte() & mask).AsSByte()));
                c1 += Avx2.MultiplyAddAdjacent(xa, Avx2.ConvertToVector256Int16(((w1.AsUInt32() << 4).AsByte() & mask).AsSByte()));
                c2 += Avx2.MultiplyAddAdjacent(xa, Avx2.ConvertToVector256Int16(((w2.AsUInt32() << 4).AsByte() & mask).AsSByte()));
                c3 += Avx2.MultiplyAddAdjacent(xa, Avx2.ConvertToVector256Int16(((w3.AsUInt32() << 4).AsByte() & mask).AsSByte()));
                c0 += Avx2.MultiplyAddAdjacent(xb, Avx2.ConvertToVector256Int16((w0 & mask).AsSByte()));
                c1 += Avx2.MultiplyAddAdjacent(xb, Avx2.ConvertToVector256Int16((w1 & mask).AsSByte()));
                c2 += Avx2.MultiplyAddAdjacent(xb, Avx2.ConvertToVector256Int16((w2 & mask).AsSByte()));
                c3 += Avx2.MultiplyAddAdjacent(xb, Avx2.ConvertToVector256Int16((w3 & mask).AsSByte()));
                w += 64;
                a += 16;
            }
            if (avx2Variant)
            {
                f0 = Vector256.FusedMultiplyAdd(Vector256.ConvertToSingle(c0), PairScale(s, 0), f0);
                f1 = Vector256.FusedMultiplyAdd(Vector256.ConvertToSingle(c1), PairScale(s, 2), f1);
                f2 = Vector256.FusedMultiplyAdd(Vector256.ConvertToSingle(c2), PairScale(s, 4), f2);
                f3 = Vector256.FusedMultiplyAdd(Vector256.ConvertToSingle(c3), PairScale(s, 6), f3);
            }
            else
            {
                // Integer totals per channel: hadd(hadd(c0, c1), hadd(c2, c3)) = channels [0 2 4 6 | 1 3 5 7].
                var h = Avx2.HorizontalAdd(Avx2.HorizontalAdd(c0, c1), Avx2.HorizontalAdd(c2, c3));
                var tot = Avx2.PermuteVar8x32(h, Vector256.Create(0, 4, 1, 5, 2, 6, 3, 7));
                v += Vector256.ConvertToSingle(tot) * Vector256.Load(s);
            }
            s += 8;
        }
        Vector256<float> o;
        var inv = Vector256.Create(t.Inv[row]);
        var bias = LoadBias8(t, pn);
        if (avx2Variant)
        {
            var h = Avx.HorizontalAdd(Avx.HorizontalAdd(f0, f1), Avx.HorizontalAdd(f2, f3));
            o = Avx2.PermuteVar8x32(h, Vector256.Create(0, 4, 1, 5, 2, 6, 3, 7));
            o = Vector256.FusedMultiplyAdd(o, inv, bias);
        }
        else o = v * inv + bias;
        o = Avx.Min(Avx.Max(o, Vector256.Create(t.Min)), Vector256.Create(t.Max));
        Store8(t, pn, row, o);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> PairScale(float* s, int j) =>
        Vector256.Create(Vector128.Create(s[j]), Vector128.Create(s[j + 1]));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> LoadBias8(in GemmTask t, int pn)
    {
        int n0 = pn * 8;
        if (t.Bias == null) return Vector256<float>.Zero;
        if (n0 + 8 <= t.N) return Vector256.Load(t.Bias + n0);
        var tmp = stackalloc float[8];
        for (int j = 0; j < 8; j++) tmp[j] = n0 + j < t.N ? t.Bias[n0 + j] : 0;
        return Vector256.Load(tmp);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store8(in GemmTask t, int pn, int row, Vector256<float> v)
    {
        int n0 = pn * 8;
        float* o = t.Out + (long)row * t.N + n0;
        int cols = Math.Min(8, t.N - n0);
        if (cols == 8) v.Store(o);
        else for (int j = 0; j < cols; j++) o[j] = v.GetElement(j);
    }

    /// <summary>Avx2 / Sse variants without AVX2 (portable; the same integer lane sums and float steps).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PanelC8(in GemmTask t, int pn, int row)
    {
        int k = t.K, bs = t.BlockSize, blocks = t.Blocks;
        byte* w = t.W + (long)pn * 4 * k;
        float* s = t.Scales + (long)pn * blocks * 8;
        byte* a = t.A + (long)row * k;
        float zp = t.Zp[row];
        float* ks = t.KSum + pn * 8;
        var lanes = stackalloc float[32];
        var v = stackalloc float[8];
        var part = stackalloc int[32];
        for (int n = 0; n < 8; n++)
        {
            lanes[n * 4] = ks[n] * zp;
            lanes[n * 4 + 1] = lanes[n * 4 + 2] = lanes[n * 4 + 3] = 0 * zp;
            v[n] = ks[n] * zp;
        }
        bool avx2Variant = t.Variant == Variant.Avx2;
        for (int b = 0; b < blocks; b++)
        {
            new Span<int>(part, 32).Clear();
            for (int g = 0; g < bs; g += 16)
            {
                for (int n = 0; n < 8; n++)
                {
                    byte* wn = w + n * 8;
                    int* pp = part + n * 4;
                    for (int i = 0; i < 8; i++)
                    {
                        int lo = (sbyte)(byte)(wn[i] << 4), hi = (sbyte)(byte)(wn[i] & 0xF0);
                        pp[i >> 1] += (sbyte)a[i] * lo + (sbyte)a[8 + i] * hi;
                    }
                }
                w += 64;
                a += 16;
            }
            for (int n = 0; n < 8; n++)
            {
                float sc = s[n];
                if (avx2Variant)
                    for (int j = 0; j < 4; j++) lanes[n * 4 + j] = MathF.FusedMultiplyAdd(part[n * 4 + j], sc, lanes[n * 4 + j]);
                else
                    v[n] += (float)(part[n * 4] + part[n * 4 + 1] + part[n * 4 + 2] + part[n * 4 + 3]) * sc;
            }
            s += 8;
        }
        int n0 = pn * 8;
        float* o = t.Out + (long)row * t.N + n0;
        int cols = Math.Min(8, t.N - n0);
        float inv = t.Inv[row];
        for (int n = 0; n < cols; n++)
        {
            float bias = t.Bias != null ? t.Bias[n0 + n] : 0;
            float r = avx2Variant
                ? MathF.FusedMultiplyAdd((lanes[n * 4] + lanes[n * 4 + 1]) + (lanes[n * 4 + 2] + lanes[n * 4 + 3]), inv, bias)
                : v[n] * inv + bias;
            o[n] = MaxMin(r, t.Min, t.Max);
        }
    }

    // ------------------------------------------------------------------ reference

    /// <summary>
    /// Scalar reference of the three variants on unpacked int8 weights [n, k] and fp16 block scales [n, k / bs]:
    /// XNNPACK's row quantization, packing (ksum, bf16 scales) and micro-kernel arithmetic, written out directly.
    /// </summary>
    public static void Reference(Variant variant, float* x, int rows, int k, sbyte* w, Half* scales, int n, int bs,
        float* bias, float min, float max, float* output)
    {
        int blocks = k / bs;
        var q = new byte[k];
        for (int m = 0; m < rows; m++)
        {
            float* xr = x + (long)m * k;
            float mn = float.PositiveInfinity, mx = float.NegativeInfinity;
            for (int i = 0; i < k; i++) { mn = MathF.Min(mn, xr[i]); mx = MathF.Max(mx, xr[i]); }
            Qd8.QuantizationParams(mn, mx, out float scale, out int zp, out float inv);
            for (int i = 0; i < k; i++)
            {
                float c = MathF.Min(MathF.Max(xr[i] * scale, -128 - zp), 127 - zp);
                q[i] = (byte)((int)MathF.Round(c, MidpointRounding.ToEven) + zp + 128);
            }
            for (int ch = 0; ch < n; ch++)
            {
                sbyte* wr = w + (long)ch * k;
                float ks = 0;
                for (int c0 = 0; c0 < k; c0 += 16)
                {
                    int s16 = 0;
                    for (int i = 0; i < 16; i++) s16 += wr[c0 + i];
                    ks -= (float)s16 * BF(scales[(long)ch * blocks + c0 / bs]);
                }
                float r;
                if (variant == Variant.Avx512Vnni)
                {
                    float v = ks * (zp + 128);
                    for (int b = 0; b < blocks; b++)
                    {
                        int acc = 0;
                        for (int i = b * bs; i < (b + 1) * bs; i++) acc += q[i] * wr[i];
                        v = MathF.FusedMultiplyAdd(acc, BF(scales[(long)ch * blocks + b]), v);
                    }
                    r = v * inv + (bias != null ? bias[ch] : 0);
                }
                else if (variant == Variant.Avx2)
                {
                    float l0 = ks * zp, l1 = 0 * (float)zp, l2 = l1, l3 = l1;
                    for (int b = 0; b < blocks; b++)
                    {
                        int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                        for (int i = b * bs; i < (b + 1) * bs; i++)
                        {
                            int prod = (q[i] - 128) * wr[i];
                            switch ((i & 7) >> 1) { case 0: p0 += prod; break; case 1: p1 += prod; break; case 2: p2 += prod; break; default: p3 += prod; break; }
                        }
                        float sc = BF(scales[(long)ch * blocks + b]);
                        l0 = MathF.FusedMultiplyAdd(p0, sc, l0);
                        l1 = MathF.FusedMultiplyAdd(p1, sc, l1);
                        l2 = MathF.FusedMultiplyAdd(p2, sc, l2);
                        l3 = MathF.FusedMultiplyAdd(p3, sc, l3);
                    }
                    r = MathF.FusedMultiplyAdd((l0 + l1) + (l2 + l3), inv, bias != null ? bias[ch] : 0);
                }
                else
                {
                    float v = ks * zp;
                    for (int b = 0; b < blocks; b++)
                    {
                        int acc = 0;
                        for (int i = b * bs; i < (b + 1) * bs; i++) acc += (q[i] - 128) * wr[i];
                        v += (float)acc * BF(scales[(long)ch * blocks + b]);
                    }
                    r = v * inv + (bias != null ? bias[ch] : 0);
                }
                output[(long)m * n + ch] = MaxMin(r, min, max);
            }
        }
    }

    /// <summary>XNNPACK's clamp: maxps(x, min) then minps(·, max) (x &gt; min ? x : min, a NaN becomes the bound).</summary>
    private static float MaxMin(float x, float min, float max)
    {
        x = x > min ? x : min;
        return x < max ? x : max;
    }

    private static float BF(Half h) => BFloat16ToFloat(FloatToBFloat16((float)h));
}
