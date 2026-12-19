// Int8 GEMM used by quantized FULLY_CONNECTED and CONV_2D.
// Port note: upstream uses ruy (x86) / gemmlowp. The port computes exactly the reference kernel's
// int32 accumulator (reference_integer_ops::FullyConnected / ConvPerChannel):
//   acc[m,n] = Σ_k W[n,k]·(A[m,k] + input_offset) + bias[n]
// and requantizes with MultiplyByQuantizedMultiplier, so outputs are bit-exact with the reference
// kernels. Integer addition is associative (mod 2^32), so the reordered accumulation
//   acc = Σ_k W[n,k]·(A[m,k] + 128) + bias[n] + (input_offset − 128)·Σ_k W[n,k]
// used by the VNNI path (u8 × s8 dot products) yields identical results.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

/// <summary>Int8 weights W[N,K] packed for 4-byte dot products: [panel of 16 n][K/4][16 n][4 k].</summary>
public sealed unsafe class PackedInt8Matrix : IDisposable
{
    public const int Panel = 16;
    public int N { get; private set; }
    public int K { get; private set; }
    /// <summary>K rounded up to a multiple of 4.</summary>
    public int Kp { get; private set; }
    public sbyte* Data { get; private set; }
    /// <summary>Σ_k W[n,k] per output row.</summary>
    public int[] RowSums { get; private set; } = [];
    private long _capacity;

    public int Panels => (N + Panel - 1) / Panel;

    public void Pack(sbyte* w, int n, int k, int ldw)
    {
        N = n;
        K = k;
        Kp = (k + 3) & ~3;
        long needed = (long)Panels * Kp * Panel;
        if (needed > _capacity)
        {
            if (Data != null) NativeMemory.AlignedFree(Data);
            Data = (sbyte*)NativeMemory.AlignedAlloc((nuint)Math.Max(needed, 64), 64);
            _capacity = needed;
        }
        new Span<sbyte>(Data, (int)needed).Clear();
        if (RowSums.Length < n) RowSums = new int[n];
        for (int r = 0; r < n; r++)
        {
            int sum = 0;
            for (int kk = 0; kk < k; kk++) sum += w[(long)r * ldw + kk];
            RowSums[r] = sum;
        }
        for (int p = 0; p < Panels; p++)
        {
            sbyte* dst = Data + (long)p * Kp * Panel;
            for (int j = 0; j < Panel; j++)
            {
                int row = p * Panel + j;
                if (row >= n) break;
                sbyte* src = w + (long)row * ldw;
                for (int kk = 0; kk < k; kk++)
                    dst[(kk >> 2) * (Panel * 4) + j * 4 + (kk & 3)] = src[kk];
            }
        }
    }

    public void Dispose()
    {
        if (Data != null) NativeMemory.AlignedFree(Data);
        Data = null;
        _capacity = 0;
    }

    ~PackedInt8Matrix() => Dispose();
}

/// <summary>Per-output-channel requantization parameters.</summary>
public unsafe struct Int8OutputStage
{
    /// <summary>bias[n] + (input_offset − 128)·Σ_k W[n,k] (see file header).</summary>
    public int* EffectiveBias;
    public int* Multiplier;
    public int* Shift;
    /// <summary>max(shift, 0) and max(-shift, 0) per channel (for the vectorized stage).</summary>
    public int* LeftShift;
    public int* RightShift;
    public int OutputOffset;
    public int ActMin, ActMax;
}

/// <summary>
/// Supplies rows of the unsigned (x + 128) A operand to the GEMM tiles. Sources that build rows (int8 flip,
/// im2col) do it inside the worker that consumes them, on a per-thread scratch of MR·Kp bytes, so the
/// input never makes a serial pass through one core's cache.
/// </summary>
public unsafe interface IInt8ASource
{
    /// <summary>Returns rows [m0, m0 + rows) with stride <see cref="Lda"/>; may fill and return <paramref name="scratch"/>.</summary>
    byte* Rows(int m0, int rows, byte* scratch);
    int Lda { get; }
}

/// <summary>A already in (x + 128) form.</summary>
public unsafe struct DirectA : IInt8ASource
{
    public byte* A;
    public int Ld;
    public readonly byte* Rows(int m0, int rows, byte* scratch) => A + (long)m0 * Ld;
    public readonly int Lda => Ld;
}

/// <summary>Int8 rows of K values (stride LdSrc), flipped to (x + 128) and zero padded to Kp on the fly.</summary>
public unsafe struct FlipA : IInt8ASource
{
    public sbyte* Src;
    public int LdSrc, K, Kp;
    /// <summary>0x80 for int8 rows (x + 128); 0 copies uint8 rows unchanged.</summary>
    public byte Xor;
    public readonly byte* Rows(int m0, int rows, byte* scratch)
    {
        GemmInt8.ToUnsignedPadded(Src + (long)m0 * LdSrc, rows, K, LdSrc, scratch, Kp, Xor);
        return scratch;
    }
    public readonly int Lda => Kp;
}

/// <summary>Consumes a tile of raw accumulators acc[r*16 + j] = Σ_k (A[m0+r,k]+128)·W[n0+j,k].</summary>
public unsafe interface IInt8Epilogue
{
    /// <summary>True if <see cref="Apply"/> needs Σ_k A[m, k] per row (uint8 offset correction).</summary>
    bool NeedsRowSums { get; }
    /// <param name="rowSums">Σ_k Â[m0 + r, k] for r &lt; rows when <see cref="NeedsRowSums"/>, else null.</param>
    void Apply(int rows, int cols, int* acc, int m0, int n0, int* rowSums);
}

/// <summary>
/// Hybrid (float activations × int8 weights) output, port of the int8
/// MatrixBatchVectorMultiplyAccumulate in portable/sse tensor_utils:
/// <c>dot = Σ w·q − row_sums[n]·input_offset[b]; result[b,n] += dot · (scaling_factor[b] · per_channel_scale[n])</c>.
/// </summary>
public unsafe struct HybridEpilogue : IInt8Epilogue
{
    public float* Result;
    public int Ldc;
    public float* ScalingFactors;
    public float* PerChannelScale; // null for per-tensor (already folded into ScalingFactors)
    public int* InputOffsets;
    public int* RowSums;
    /// <summary>GEMM rows sharing one scaling factor / offset (1 for FC; pixels per image for conv).</summary>
    public int RowsPerBatch;
    /// <summary>
    /// false: result += dot·scale (FC, result pre-filled with the bias).
    /// true: result = clamp(dot·scale + bias) (HybridConv / HybridConvPerChannel).
    /// </summary>
    public bool Store;
    public float* Bias;
    public float ActMin, ActMax;

    public readonly bool NeedsRowSums => false;
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public readonly void Apply(int rows, int cols, int* acc, int m0, int n0, int* rowSums)
    {
        if (System.Runtime.Intrinsics.X86.Avx512F.IsSupported)
        {
            ApplyVec(rows, cols, acc, m0, n0);
            return;
        }
        for (int r = 0; r < rows; r++)
        {
            int row = m0 + r;
            int b = row / RowsPerBatch;
            float sf = ScalingFactors[b];
            int off = InputOffsets[b] + 128; // + 128 undoes the unsigned shift of the activations
            float* res = Result + (long)row * Ldc + n0;
            int* ar = acc + r * 16;
            for (int j = 0; j < cols; j++)
            {
                int n = n0 + j;
                int dot = unchecked(ar[j] - RowSums[n] * off);
                float scale = PerChannelScale != null ? sf * PerChannelScale[n] : sf;
                if (Store)
                {
                    float v = dot * scale + (Bias != null ? Bias[n] : 0f);
                    res[j] = Math.Max(Math.Min(v, ActMax), ActMin);
                }
                else res[j] += dot * scale;
            }
        }
    }

    /// <summary>16 columns per register; same per-element float operations (separate mul and add) as the scalar loop.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private readonly void ApplyVec(int rows, int cols, int* acc, int m0, int n0)
    {
        var mask = ColMask(cols);
        var rsum = System.Runtime.Intrinsics.X86.Avx512F.MaskLoad(RowSums + n0, mask, Vector512<int>.Zero);
        var pcs = PerChannelScale != null
            ? System.Runtime.Intrinsics.X86.Avx512F.MaskLoad(PerChannelScale + n0, mask.AsSingle(), Vector512<float>.Zero) : Vector512<float>.One;
        var bias = Bias != null ? System.Runtime.Intrinsics.X86.Avx512F.MaskLoad(Bias + n0, mask.AsSingle(), Vector512<float>.Zero) : Vector512<float>.Zero;
        var lo = Vector512.Create(ActMin);
        var hi = Vector512.Create(ActMax);
        int bPrev = -1;
        Vector512<int> voff = default;
        Vector512<float> vscale = default;
        for (int r = 0; r < rows; r++)
        {
            int row = m0 + r;
            int b = row / RowsPerBatch;
            if (b != bPrev)
            {
                bPrev = b;
                voff = Vector512.Create(InputOffsets[b] + 128);
                float sf = ScalingFactors[b];
                vscale = PerChannelScale != null ? Vector512.Create(sf) * pcs : Vector512.Create(sf);
            }
            float* res = Result + (long)row * Ldc + n0;
            var dot = Vector512.Load(acc + r * 16) - rsum * voff;
            var v = Vector512.ConvertToSingle(dot) * vscale;
            if (Store)
            {
                if (Bias != null) v += bias;
                v = Vector512.Max(Vector512.Min(v, hi), lo);
            }
            else v += System.Runtime.Intrinsics.X86.Avx512F.MaskLoad(res, mask.AsSingle(), Vector512<float>.Zero);
            if (cols == 16) v.Store(res);
            else System.Runtime.Intrinsics.X86.Avx512F.MaskStore(res, mask.AsSingle(), v);
        }
    }

    private static Vector512<int> Iota { [MethodImpl(MethodImplOptions.AggressiveInlining)] get => Vector512.Create(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<int> ColMask(int n) => Vector512.LessThan(Iota, Vector512.Create(n));
}

/// <summary>
/// Output stage of reference_integer_ops::FullyConnectedPerChannel (int8, the kReference per-channel
/// path): <c>out = clamp((int)round(acc · (s_in·s_w[n]/s_out)) + output_offset)</c> in double precision.
/// </summary>
public unsafe struct FloatScaleEpilogue : IInt8Epilogue
{
    public sbyte* C;
    public int Ldc;
    public int* EffectiveBias;
    public double* Scale;
    public int OutputOffset, ActMin, ActMax;

    public readonly bool NeedsRowSums => false;
    public readonly void Apply(int rows, int cols, int* acc, int m0, int n0, int* rowSums)
    {
        for (int r = 0; r < rows; r++)
        {
            sbyte* c = C + (long)(m0 + r) * Ldc + n0;
            int* ar = acc + r * 16;
            for (int j = 0; j < cols; j++)
            {
                int n = n0 + j;
                int a = unchecked(ar[j] + EffectiveBias[n]);
                int v = (int)Math.Round(a * Scale[n], MidpointRounding.AwayFromZero) + OutputOffset;
                v = Math.Max(v, ActMin);
                v = Math.Min(v, ActMax);
                c[j] = (sbyte)v;
            }
        }
    }
}

/// <summary>
/// uint8 GEMM output (reference_ops::Conv / FullyConnected with uint8 operands). The tiles compute
/// Σ_k x·(w − 128) on raw uint8 x; the exact reference sum Σ_k (x + x_off)(w + w_off) is that plus
/// (128 + w_off)·Σ_k x (<see cref="RowCoef"/> times the row sum) plus the per-channel constant in
/// <see cref="Int8OutputStage.EffectiveBias"/> (bias + x_off·Σ_k w + K·x_off·w_off). Integer
/// arithmetic wraps mod 2^32 like the reference accumulator, so the result is bit-exact.
/// </summary>
public unsafe struct UInt8RequantEpilogue : IInt8Epilogue
{
    public Int8OutputStage Stage;
    public int RowCoef;
    /// <summary>uint8 output, or int16 when <see cref="Int16Output"/> (FULLY_CONNECTED uint8 → int16).</summary>
    public byte* C;
    public int Ldc;
    public bool Int16Output;

    public readonly bool NeedsRowSums => true;

    public readonly void Apply(int rows, int cols, int* acc, int m0, int n0, int* rowSums)
    {
        ref readonly var st = ref Stage;
        if (Requantize.IsSupported && Avx512BW.VL.IsSupported && st.LeftShift != null)
        {
            var m32 = Vector512.LessThan(Vector512.Create(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Vector512.Create(cols));
            var bias = Avx512F.MaskLoad(st.EffectiveBias + n0, m32, Vector512<int>.Zero);
            var q = Requantize.Prepare(Avx512F.MaskLoad(st.Multiplier + n0, m32, Vector512<int>.Zero),
                Avx512F.MaskLoad(st.LeftShift + n0, m32, Vector512<int>.Zero), Avx512F.MaskLoad(st.RightShift + n0, m32, Vector512<int>.Zero));
            var off = Vector512.Create(st.OutputOffset);
            var mn = Vector512.Create(st.ActMin);
            var mx = Vector512.Create(st.ActMax);
            for (int r = 0; r < rows; r++)
            {
                var a = Vector512.Load(acc + r * 16) + Vector512.Create(RowCoef * rowSums[r]);
                var v = Requantize.Stage(a, bias, in q, off, mn, mx);
                if (Int16Output)
                    Avx512BW.VL.MaskStore((short*)C + (long)(m0 + r) * Ldc + n0, Avx512F.ConvertToVector256Int16(m32),
                        Avx512F.ConvertToVector256Int16(v));
                else
                    Avx512BW.VL.MaskStore(C + (long)(m0 + r) * Ldc + n0, Avx512F.ConvertToVector128Byte(m32),
                        Avx512F.ConvertToVector128Byte(v));
            }
            return;
        }
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < cols; j++)
            {
                int n = n0 + j;
                int v = unchecked(acc[r * 16 + j] + RowCoef * rowSums[r] + st.EffectiveBias[n]);
                v = QuantizationUtil.MultiplyByQuantizedMultiplier(v, st.Multiplier[n], st.Shift[n]) + st.OutputOffset;
                v = Math.Min(Math.Max(v, st.ActMin), st.ActMax);
                if (Int16Output) ((short*)C)[(long)(m0 + r) * Ldc + n] = (short)v;
                else C[(long)(m0 + r) * Ldc + n] = (byte)v;
            }
    }
}

public static unsafe class GemmInt8
{
    private static Vector512<int> ColMask(int n) =>
        Vector512.LessThan(Vector512.Create(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Vector512.Create(n));

    public static bool UseVnni => AvxVnni.V512.IsSupported;
    private const int MR = 8;

    /// <summary>
    /// C[m, n] = clamp(MultiplyByQuantizedMultiplier(Σ_k Ŵ·Â + effBias[n], mult[n], shift[n]) + outOffset).
    /// <paramref name="a"/> holds A + 128 as unsigned bytes, rows of <paramref name="lda"/> ≥ Kp bytes
    /// with zero padding up to Kp.
    /// </summary>
    public static void Run(int m, int n, byte* a, int lda, PackedInt8Matrix w, in Int8OutputStage stage,
        sbyte* c, int ldc, CpuBackendContext? ctx) =>
        Run(m, n, new DirectA { A = a, Ld = lda }, w, new RequantEpilogue { Stage = stage, C = c, Ldc = ldc }, ctx);

    /// <summary>Requantizing GEMM with A rows produced by <typeparamref name="TA"/> inside the tiles.</summary>
    public static void Run<TA>(int m, int n, in TA a, PackedInt8Matrix w, in Int8OutputStage stage,
        sbyte* c, int ldc, CpuBackendContext? ctx) where TA : struct, IInt8ASource =>
        Run(m, n, in a, w, new RequantEpilogue { Stage = stage, C = c, Ldc = ldc }, ctx);

    public static void Run<TEpi>(int m, int n, byte* a, int lda, PackedInt8Matrix w, in TEpi epi, CpuBackendContext? ctx)
        where TEpi : struct, IInt8Epilogue =>
        Run(m, n, new DirectA { A = a, Ld = lda }, w, in epi, ctx);

    /// <summary>Σ_k Ŵ·Â for every tile, handed to <typeparamref name="TEpi"/> (requantize or hybrid float output).</summary>
    public static void Run<TA, TEpi>(int m, int n, in TA a, PackedInt8Matrix w, in TEpi epi, CpuBackendContext? ctx)
        where TA : struct, IInt8ASource where TEpi : struct, IInt8Epilogue
    {
        if (m == 0 || n == 0) return;
        var g = new Args { M = m, N = n, W = w.Data, Kp = w.Kp, Panels = w.Panels };
        int rowBlocks = (m + MR - 1) / MR;
        long tiles = (long)rowBlocks * g.Panels;
        long work = (long)m * n * w.Kp;
        int threads = ctx?.EffectiveNumThreads ?? 1;
        if (threads <= 1 || work < (1 << 18) || tiles == 1)
        {
            RunTiles(in g, in a, in epi, 0, tiles);
            return;
        }
        // Whole row blocks per task where possible, so A rows are built once.
        int tasks = (int)Math.Min(tiles, threads * 4L);
        if (rowBlocks >= tasks)
        {
            var rtask = new RowBlocksTask<TA, TEpi> { G = g, A = a, E = epi };
            ctx!.ExecuteRanges(tasks, rowBlocks, ref rtask);
            return;
        }
        var task = new TilesTask<TA, TEpi> { G = g, A = a, E = epi };
        ctx!.ExecuteRanges(tasks, tiles, ref task);
    }

    private struct TilesTask<TA, TEpi> : IRangeTask where TA : struct, IInt8ASource where TEpi : struct, IInt8Epilogue
    {
        public Args G;
        public TA A;
        public TEpi E;
        public void Run(long start, long end) => RunTiles(in G, in A, in E, start, end);
    }

    private struct RowBlocksTask<TA, TEpi> : IRangeTask where TA : struct, IInt8ASource where TEpi : struct, IInt8Epilogue
    {
        public Args G;
        public TA A;
        public TEpi E;
        public void Run(long start, long end) => RunTiles(in G, in A, in E, start * G.Panels, end * G.Panels);
    }

    private struct Args
    {
        public int M, N, Kp, Panels;
        public sbyte* W;
    }

    [ThreadStatic] private static byte* _scratch;
    [ThreadStatic] private static long _scratchCap;

    /// <summary>Per-thread A scratch (grown once, never freed: pool threads live as long as the process).</summary>
    private static byte* Scratch(long bytes)
    {
        if (_scratchCap < bytes)
        {
            if (_scratch != null) NativeMemory.AlignedFree(_scratch);
            _scratch = (byte*)NativeMemory.AlignedAlloc((nuint)bytes, 64);
            _scratchCap = bytes;
        }
        return _scratch;
    }

    private struct RequantEpilogue : IInt8Epilogue
    {
        public Int8OutputStage Stage;
        public sbyte* C;
        public int Ldc;
        public readonly bool NeedsRowSums => false;
    public readonly void Apply(int rows, int cols, int* acc, int m0, int n0, int* rowSums) =>
            OutputStage(rows, cols, acc, n0, in Stage, C + (long)m0 * Ldc + n0, Ldc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunTiles<TA, TEpi>(in Args g, in TA a, in TEpi epi, long start, long end)
        where TA : struct, IInt8ASource where TEpi : struct, IInt8Epilogue
    {
        if (start >= end) return;
        int* acc = stackalloc int[2 * MR * PackedInt8Matrix.Panel];
        int* acc2 = acc + MR * PackedInt8Matrix.Panel;
        int* sums = stackalloc int[MR];
        int* rs = epi.NeedsRowSums ? sums : null;
        int p = (int)(start % g.Panels), rb = (int)(start / g.Panels);
        byte* scratch = Scratch((long)MR * g.Kp);
        int lda = a.Lda;
        int curRb = -1;
        byte* ap = null;
        for (long i = start; i < end; i++, p++)
        {
            if (p == g.Panels) { p = 0; rb++; }
            int m0 = rb * MR;
            int rows = Math.Min(MR, g.M - m0);
            int n0 = p * PackedInt8Matrix.Panel;
            int cols = Math.Min(PackedInt8Matrix.Panel, g.N - n0);
            sbyte* bp = g.W + (long)p * g.Kp * PackedInt8Matrix.Panel;
            if (rb != curRb)
            {
                ap = a.Rows(m0, rows, scratch);
                curRb = rb;
                if (epi.NeedsRowSums) RowSums(ap, lda, rows, g.Kp, sums);
            }
            if (UseVnni && rows > 4 && p + 1 < g.Panels && i + 1 < end)
            {
                // Two panels at once (8 x 32 tile): half the A broadcasts per multiply.
                TileVnni2(rows, g.Kp, ap, lda, bp, bp + (long)g.Kp * PackedInt8Matrix.Panel, acc, acc2);
                epi.Apply(rows, cols, acc, m0, n0, rs);
                epi.Apply(rows, Math.Min(PackedInt8Matrix.Panel, g.N - n0 - PackedInt8Matrix.Panel), acc2, m0, n0 + PackedInt8Matrix.Panel, rs);
                i++;
                p++;
                continue;
            }
            if (UseVnni) TileVnni(rows, g.Kp, ap, lda, bp, acc);
            else TileScalar(rows, g.Kp, ap, lda, bp, acc);
            epi.Apply(rows, cols, acc, m0, n0, rs);
        }
    }

    /// <summary>Σ_k a[r, k] over the (zero padded) kp bytes of each row (vpsadbw).</summary>
    private static void RowSums(byte* a, int lda, int rows, int kp, int* sums)
    {
        for (int r = 0; r < rows; r++)
        {
            byte* row = a + (long)r * lda;
            int k = 0;
            long sum = 0;
            if (Avx512BW.IsSupported)
            {
                var acc = Vector512<ulong>.Zero;
                for (; k <= kp - 64; k += 64)
                    acc += Avx512BW.SumAbsoluteDifferences(Vector512.Load(row + k), Vector512<byte>.Zero).AsUInt64();
                sum = (long)Vector512.Sum(acc);
            }
            for (; k < kp; k++) sum += row[k];
            sums[r] = (int)sum;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TileVnni(int rows, int kp, byte* a, int lda, sbyte* b, int* acc)
    {
        int kg = kp >> 2;
        // Rows past the end alias the last row (results discarded by the epilogue), so the weight
        // panel is streamed once per tile however few rows there are.
        int last = rows - 1;
        byte* a0 = a, a1 = a + (long)Math.Min(1, last) * lda, a2 = a + (long)Math.Min(2, last) * lda, a3 = a + (long)Math.Min(3, last) * lda;
        if (rows <= 4)
        {
            Vector512<int> d0 = default, d1 = default, d2 = default, d3 = default;
            for (int q = 0; q < kg; q++)
            {
                var bv = Vector512.Load(b).AsSByte();
                b += 64;
                int o = q * 4;
                d0 = AvxVnni.V512.MultiplyWideningAndAdd(d0, Vector512.Create(Unsafe.ReadUnaligned<int>(a0 + o)).AsByte(), bv);
                d1 = AvxVnni.V512.MultiplyWideningAndAdd(d1, Vector512.Create(Unsafe.ReadUnaligned<int>(a1 + o)).AsByte(), bv);
                d2 = AvxVnni.V512.MultiplyWideningAndAdd(d2, Vector512.Create(Unsafe.ReadUnaligned<int>(a2 + o)).AsByte(), bv);
                d3 = AvxVnni.V512.MultiplyWideningAndAdd(d3, Vector512.Create(Unsafe.ReadUnaligned<int>(a3 + o)).AsByte(), bv);
            }
            d0.Store(acc); d1.Store(acc + 16); d2.Store(acc + 32); d3.Store(acc + 48);
            return;
        }
        Vector512<int> c0 = default, c1 = default, c2 = default, c3 = default, c4 = default, c5 = default, c6 = default, c7 = default;
        byte* a4 = a + 4L * lda, a5 = a + (long)Math.Min(5, last) * lda, a6 = a + (long)Math.Min(6, last) * lda, a7 = a + (long)Math.Min(7, last) * lda;
        for (int q = 0; q < kg; q++)
        {
            var bv = Vector512.Load(b).AsSByte();
            b += 64;
            int o = q * 4;
            c0 = AvxVnni.V512.MultiplyWideningAndAdd(c0, Vector512.Create(Unsafe.ReadUnaligned<int>(a0 + o)).AsByte(), bv);
            c1 = AvxVnni.V512.MultiplyWideningAndAdd(c1, Vector512.Create(Unsafe.ReadUnaligned<int>(a1 + o)).AsByte(), bv);
            c2 = AvxVnni.V512.MultiplyWideningAndAdd(c2, Vector512.Create(Unsafe.ReadUnaligned<int>(a2 + o)).AsByte(), bv);
            c3 = AvxVnni.V512.MultiplyWideningAndAdd(c3, Vector512.Create(Unsafe.ReadUnaligned<int>(a3 + o)).AsByte(), bv);
            c4 = AvxVnni.V512.MultiplyWideningAndAdd(c4, Vector512.Create(Unsafe.ReadUnaligned<int>(a4 + o)).AsByte(), bv);
            c5 = AvxVnni.V512.MultiplyWideningAndAdd(c5, Vector512.Create(Unsafe.ReadUnaligned<int>(a5 + o)).AsByte(), bv);
            c6 = AvxVnni.V512.MultiplyWideningAndAdd(c6, Vector512.Create(Unsafe.ReadUnaligned<int>(a6 + o)).AsByte(), bv);
            c7 = AvxVnni.V512.MultiplyWideningAndAdd(c7, Vector512.Create(Unsafe.ReadUnaligned<int>(a7 + o)).AsByte(), bv);
        }
        c0.Store(acc); c1.Store(acc + 16); c2.Store(acc + 32); c3.Store(acc + 48);
        c4.Store(acc + 64); c5.Store(acc + 80); c6.Store(acc + 96); c7.Store(acc + 112);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TileVnni2(int rows, int kp, byte* a, int lda, sbyte* b0, sbyte* b1, int* acc0, int* acc1)
    {
        int kg = kp >> 2;
        int last = rows - 1;
        byte* a0 = a, a1 = a + (long)Math.Min(1, last) * lda, a2 = a + (long)Math.Min(2, last) * lda, a3 = a + (long)Math.Min(3, last) * lda;
        byte* a4 = a + (long)Math.Min(4, last) * lda, a5 = a + (long)Math.Min(5, last) * lda, a6 = a + (long)Math.Min(6, last) * lda, a7 = a + (long)Math.Min(7, last) * lda;
        Vector512<int> c0 = default, c1 = default, c2 = default, c3 = default, c4 = default, c5 = default, c6 = default, c7 = default;
        Vector512<int> d0 = default, d1 = default, d2 = default, d3 = default, d4 = default, d5 = default, d6 = default, d7 = default;
        for (int q = 0; q < kg; q++)
        {
            var bv = Vector512.Load(b0).AsSByte();
            var bw = Vector512.Load(b1).AsSByte();
            b0 += 64;
            b1 += 64;
            int o = q * 4;
            var x = Vector512.Create(Unsafe.ReadUnaligned<int>(a0 + o)).AsByte();
            c0 = AvxVnni.V512.MultiplyWideningAndAdd(c0, x, bv); d0 = AvxVnni.V512.MultiplyWideningAndAdd(d0, x, bw);
            x = Vector512.Create(Unsafe.ReadUnaligned<int>(a1 + o)).AsByte();
            c1 = AvxVnni.V512.MultiplyWideningAndAdd(c1, x, bv); d1 = AvxVnni.V512.MultiplyWideningAndAdd(d1, x, bw);
            x = Vector512.Create(Unsafe.ReadUnaligned<int>(a2 + o)).AsByte();
            c2 = AvxVnni.V512.MultiplyWideningAndAdd(c2, x, bv); d2 = AvxVnni.V512.MultiplyWideningAndAdd(d2, x, bw);
            x = Vector512.Create(Unsafe.ReadUnaligned<int>(a3 + o)).AsByte();
            c3 = AvxVnni.V512.MultiplyWideningAndAdd(c3, x, bv); d3 = AvxVnni.V512.MultiplyWideningAndAdd(d3, x, bw);
            x = Vector512.Create(Unsafe.ReadUnaligned<int>(a4 + o)).AsByte();
            c4 = AvxVnni.V512.MultiplyWideningAndAdd(c4, x, bv); d4 = AvxVnni.V512.MultiplyWideningAndAdd(d4, x, bw);
            x = Vector512.Create(Unsafe.ReadUnaligned<int>(a5 + o)).AsByte();
            c5 = AvxVnni.V512.MultiplyWideningAndAdd(c5, x, bv); d5 = AvxVnni.V512.MultiplyWideningAndAdd(d5, x, bw);
            x = Vector512.Create(Unsafe.ReadUnaligned<int>(a6 + o)).AsByte();
            c6 = AvxVnni.V512.MultiplyWideningAndAdd(c6, x, bv); d6 = AvxVnni.V512.MultiplyWideningAndAdd(d6, x, bw);
            x = Vector512.Create(Unsafe.ReadUnaligned<int>(a7 + o)).AsByte();
            c7 = AvxVnni.V512.MultiplyWideningAndAdd(c7, x, bv); d7 = AvxVnni.V512.MultiplyWideningAndAdd(d7, x, bw);
        }
        c0.Store(acc0); c1.Store(acc0 + 16); c2.Store(acc0 + 32); c3.Store(acc0 + 48);
        c4.Store(acc0 + 64); c5.Store(acc0 + 80); c6.Store(acc0 + 96); c7.Store(acc0 + 112);
        d0.Store(acc1); d1.Store(acc1 + 16); d2.Store(acc1 + 32); d3.Store(acc1 + 48);
        d4.Store(acc1 + 64); d5.Store(acc1 + 80); d6.Store(acc1 + 96); d7.Store(acc1 + 112);
    }

    private static void TileScalar(int rows, int kp, byte* a, int lda, sbyte* b, int* acc)
    {
        int kg = kp >> 2;
        for (int r = 0; r < rows; r++)
        {
            byte* ar = a + (long)r * lda;
            for (int j = 0; j < 16; j++)
            {
                int s = 0;
                for (int q = 0; q < kg; q++)
                {
                    sbyte* bq = b + q * 64 + j * 4;
                    byte* aq = ar + q * 4;
                    s += aq[0] * bq[0] + aq[1] * bq[1] + aq[2] * bq[2] + aq[3] * bq[3];
                }
                acc[r * 16 + j] = s;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void OutputStage(int rows, int cols, int* acc, int n0, in Int8OutputStage st, sbyte* c, int ldc)
    {
        if (Requantize.IsSupported && st.LeftShift != null)
        {
            var off = Vector512.Create(st.OutputOffset);
            var mn = Vector512.Create(st.ActMin);
            var mx = Vector512.Create(st.ActMax);
            if (cols == 16)
            {
                var bias = Vector512.Load(st.EffectiveBias + n0);
                var mult = Vector512.Load(st.Multiplier + n0);
                var ls = Vector512.Load(st.LeftShift + n0);
                var rs = Vector512.Load(st.RightShift + n0);
                var q = Requantize.Prepare(mult, ls, rs);
                for (int r = 0; r < rows; r++)
                    Requantize.StoreInt8(c + (long)r * ldc, Requantize.Stage(Vector512.Load(acc + r * 16), bias, in q, off, mn, mx));
                return;
            }
            if (Avx512BW.VL.IsSupported)
            {
                // Partial panel: masked loads of the per-channel parameters and masked int8 stores.
                var m32 = ColMask(cols);
                var bias = Avx512F.MaskLoad(st.EffectiveBias + n0, m32, Vector512<int>.Zero);
                var mult = Avx512F.MaskLoad(st.Multiplier + n0, m32, Vector512<int>.Zero);
                var ls = Avx512F.MaskLoad(st.LeftShift + n0, m32, Vector512<int>.Zero);
                var rs = Avx512F.MaskLoad(st.RightShift + n0, m32, Vector512<int>.Zero);
                var m8 = Avx512F.ConvertToVector128SByte(m32);
                var q = Requantize.Prepare(mult, ls, rs);
                for (int r = 0; r < rows; r++)
                {
                    var v = Requantize.Stage(Vector512.Load(acc + r * 16), bias, in q, off, mn, mx);
                    Avx512BW.VL.MaskStore(c + (long)r * ldc, m8, Avx512F.ConvertToVector128SByteWithSaturation(v));
                }
                return;
            }
        }
        for (int r = 0; r < rows; r++)
        {
            int* ar = acc + r * 16;
            sbyte* cr = c + (long)r * ldc;
            for (int j = 0; j < cols; j++)
            {
                int n = n0 + j;
                int v = unchecked(ar[j] + st.EffectiveBias[n]);
                v = QuantizationUtil.MultiplyByQuantizedMultiplier(v, st.Multiplier[n], st.Shift[n]) + st.OutputOffset;
                v = Math.Max(v, st.ActMin);
                v = Math.Min(v, st.ActMax);
                cr[j] = (sbyte)v;
            }
        }
    }

    /// <summary>Converts int8 rows to (x + 128) unsigned bytes with zero padding to <paramref name="kp"/>.</summary>
    public static void ToUnsignedPadded(sbyte* src, int rows, int k, int ldSrc, byte* dst, int kp) =>
        ToUnsignedPadded(src, rows, k, ldSrc, dst, kp, 0x80);

    /// <summary>Rows XOR <paramref name="xor"/> (0x80: int8 → x + 128), zero padded to <paramref name="kp"/>.</summary>
    public static void ToUnsignedPadded(sbyte* src, int rows, int k, int ldSrc, byte* dst, int kp, byte xor)
    {
        for (int r = 0; r < rows; r++)
        {
            sbyte* s = src + (long)r * ldSrc;
            byte* d = dst + (long)r * kp;
            int i = 0;
            if (Vector512.IsHardwareAccelerated)
            {
                var bias = Vector512.Create(xor);
                for (; i <= k - 64; i += 64) (Vector512.Load((byte*)s + i) ^ bias).Store(d + i);
            }
            if (Avx512BW.VL.IsSupported)
            {
                var flip = Vector128.Create(xor);
                for (; i <= k - 16; i += 16) (Vector128.Load((byte*)s + i) ^ flip).Store(d + i);
                if (i < kp)
                {
                    // Tail: flipped bytes up to k, zeros up to kp (kp - i < 16 + 4).
                    var m = Vector128.LessThan(Vector128.Create((sbyte)0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                        Vector128.Create((sbyte)(k - i))).AsByte();
                    var v = Avx512BW.VL.MaskLoad((byte*)s + i, m, Vector128<byte>.Zero) ^ (flip & m);
                    int n = Math.Min(16, kp - i);
                    Avx512BW.VL.MaskStore(d + i, Vector128.LessThan(Vector128.Create((sbyte)0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                        Vector128.Create((sbyte)n)).AsByte(), v);
                    i += n;
                }
            }
            for (; i < k; i++) d[i] = (byte)((byte)s[i] ^ xor);
            for (; i < kp; i++) d[i] = 0;
        }
    }
}
