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
    /// <summary>K rounded up to a multiple of 4 (of 64 when the AMX kernel is available).</summary>
    public int Kp { get; private set; }
    public sbyte* Data { get; private set; }
    /// <summary>Σ_k W[n,k] per output row.</summary>
    public int[] RowSums { get; private set; } = [];
    private long _capacity;

    public int Panels => (N + Panel - 1) / Panel;

    public void Pack(sbyte* w, int n, int k, int ldw) => Pack(w, n, k, ldw, 1);

    /// <summary>Packs W[r, kk] = w[r·strideN + kk·strideK] (strideK ≠ 1 packs a [K, N] matrix as its transpose).</summary>
    public void Pack(sbyte* w, int n, int k, long strideN, long strideK)
    {
        N = n;
        K = k;
        // AMX reads K in blocks of 64 (or one block of K <= 64) and two panels at a time: pad both (zeros add nothing).
        Kp = AmxInt8.IsSupported ? AmxInt8.PaddedK(k) : (k + 3) & ~3;
        int allocPanels = AmxInt8.IsSupported ? (Panels + 1) & ~1 : Panels;
        long needed = (long)allocPanels * Kp * Panel;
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
            for (int kk = 0; kk < k; kk++) sum += w[r * strideN + kk * strideK];
            RowSums[r] = sum;
        }
        for (int p = 0; p < Panels; p++)
        {
            sbyte* dst = Data + (long)p * Kp * Panel;
            for (int j = 0; j < Panel; j++)
            {
                int row = p * Panel + j;
                if (row >= n) break;
                sbyte* src = w + row * strideN;
                for (int kk = 0; kk < k; kk++)
                    dst[(kk >> 2) * (Panel * 4) + j * 4 + (kk & 3)] = src[kk * strideK];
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
    /// <summary>Per-channel fp32 requantization scales (<see cref="Requantize.StageFp32"/>); null selects the
    /// bit-exact fixed-point stage.</summary>
    public float* Scale;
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
    /// <summary>reference_ops::FullyConnected (uint8): round(acc · (double)s_in · s_w / s_out) instead of the
    /// multiplier, half away from zero; null selects <see cref="Stage"/>.</summary>
    public double* FloatScale;
    /// <summary>uint8 values of a qu8 operator (CONV_2D / FULLY_CONNECTED): the fp32 stage is
    /// <see cref="Requantize.Qu8Scalar"/> (rndnu on AArch64); otherwise the int8 bytes of BATCH_MATMUL (qs8, fp32).</summary>
    public bool Qu8;

    public readonly bool NeedsRowSums => true;

    public readonly void Apply(int rows, int cols, int* acc, int m0, int n0, int* rowSums)
    {
        ref readonly var st = ref Stage;
        if (FloatScale != null)
        {
            for (int r = 0; r < rows; r++)
                for (int j = 0; j < cols; j++)
                {
                    int n = n0 + j;
                    int a = unchecked(acc[r * 16 + j] + RowCoef * rowSums[r] + st.EffectiveBias[n]);
                    int v = (int)Math.Round(a * FloatScale[n], MidpointRounding.AwayFromZero) + st.OutputOffset;
                    v = Math.Min(Math.Max(v, st.ActMin), st.ActMax);
                    if (Int16Output) ((short*)C)[(long)(m0 + r) * Ldc + n] = (short)v;
                    else C[(long)(m0 + r) * Ldc + n] = (byte)v;
                }
            return;
        }
        if (st.Scale != null)
        {
            // XNNPACK's qu8 "minmax-fp32" GEMM / IGEMM epilogue (uint8 output; Requantize.StageFp32).
            ApplyFp32(rows, cols, acc, m0, n0, rowSums);
            return;
        }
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

    private readonly void ApplyFp32(int rows, int cols, int* acc, int m0, int n0, int* rowSums)
    {
        ref readonly var st = ref Stage;
        if (Avx512BW.VL.IsSupported)
        {
            var m32 = Vector512.LessThan(Vector512.Create(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Vector512.Create(cols));
            var bias = Avx512F.MaskLoad(st.EffectiveBias + n0, m32, Vector512<int>.Zero);
            var scale = Avx512F.MaskLoad(st.Scale + n0, m32.AsSingle(), Vector512<float>.Zero);
            var off = Vector512.Create(st.OutputOffset);
            var lo = Vector512.Create((float)(st.ActMin - st.OutputOffset));
            var hi = Vector512.Create((float)(st.ActMax - st.OutputOffset));
            var bm = Avx512F.ConvertToVector128Byte(m32);
            for (int r = 0; r < rows; r++)
            {
                var a = Vector512.Load(acc + r * 16) + Vector512.Create(RowCoef * rowSums[r]);
                var v = Requantize.StageFp32(a, bias, scale, lo, hi, off);
                Avx512BW.VL.MaskStore(C + (long)(m0 + r) * Ldc + n0, bm, Avx512F.ConvertToVector128Byte(v));
            }
            return;
        }
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < cols; j++)
            {
                int n = n0 + j;
                int v = unchecked(acc[r * 16 + j] + RowCoef * rowSums[r] + st.EffectiveBias[n]);
                C[(long)(m0 + r) * Ldc + n] = (byte)(Qu8 ? Requantize.Qu8Scalar(v, st.Scale[n], st.OutputOffset, st.ActMin, st.ActMax)
                    : Requantize.Fp32Scalar(v, st.Scale[n], st.OutputOffset, st.ActMin, st.ActMax));
            }
    }
}

/// <summary>
/// int8 output requantized the way ruy's x86 kernels do it (kernel_avx512.cc / kernel_avx2_fma.cc), which upstream's
/// builtin optimized int8 kernels reach through cpu_backend_gemm: <c>a = acc &lt;&lt; max(shift, 0)</c> (wrapping), then
/// <c>t = (a · m + 2^30) &gt;&gt; 31</c> in 64 bits, then a rounding right shift by max(−shift, 0), half up, that returns
/// <c>2^(31 − rs)</c> when t + nudge would pass INT32_MAX; zero point, clamp. reference_ops' MultiplyByQuantizedMultiplier
/// rounds the second stage half away from zero instead.
/// </summary>
public unsafe struct RuyRequantEpilogue : IInt8Epilogue
{
    public Int8OutputStage Stage;
    public sbyte* C;
    public int Ldc;

    public readonly bool NeedsRowSums => false;

    /// <summary>One value of ruy's fixed-point multiplier (its aarch64 kernels' on Arm64: <see cref="MultiplyArm64"/>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int Multiply(int x, int multiplier, int shift) =>
        System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported ? MultiplyArm64(x, multiplier, shift) : MultiplyX86(x, multiplier, shift);

    /// <summary>ruy's x86 kernels (see the type's summary).</summary>
    public static int MultiplyX86(int x, int multiplier, int shift)
    {
        int ls = Math.Max(shift, 0), rs = Math.Max(-shift, 0);
        long t = ((long)unchecked(x << ls) * multiplier + (1L << 30)) >> 31;
        if (rs > 0)
        {
            long nudge = 1L << (rs - 1);
            t = t > 0x7fffffffL - nudge ? 1L << (31 - rs) : (t + nudge) >> rs;
        }
        return unchecked((int)t);
    }

    /// <summary>
    /// ruy's aarch64 kernels (kernel_arm64.cc, the int8 / int16 destination stage): sshl by max(shift, 0) (wrapping),
    /// sqdmulh by the multiplier (doubling high half, truncated; saturates only for INT32_MIN · INT32_MIN), srshl by
    /// min(shift, 0) (rounding right shift, half up). The int16 / int8 narrowing and the zero point's saturating add
    /// that follow give the same values as adding the zero point and clamping.
    /// </summary>
    public static int MultiplyArm64(int x, int multiplier, int shift)
    {
        int ls = Math.Max(shift, 0), rs = Math.Max(-shift, 0);
        int a = unchecked(x << ls);
        long h = a == int.MinValue && multiplier == int.MinValue ? int.MaxValue : (2L * a * multiplier) >> 32;
        return (int)(rs > 0 ? (h + (1L << (rs - 1))) >> rs : h);
    }

    public readonly void Apply(int rows, int cols, int* acc, int m0, int n0, int* rowSums)
    {
        ref readonly var st = ref Stage;
        if (Requantize.IsSupported && Avx512BW.VL.IsSupported && st.LeftShift != null)
        {
            var m32 = Vector512.LessThan(Vector512.Create(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Vector512.Create(cols));
            var bm = Avx512F.ConvertToVector128SByte(m32);
            var bias = Avx512F.MaskLoad(st.EffectiveBias + n0, m32, Vector512<int>.Zero);
            var q = Requantize.Prepare(Avx512F.MaskLoad(st.Multiplier + n0, m32, Vector512<int>.Zero),
                Avx512F.MaskLoad(st.LeftShift + n0, m32, Vector512<int>.Zero), Avx512F.MaskLoad(st.RightShift + n0, m32, Vector512<int>.Zero));
            var off = Vector512.Create(st.OutputOffset);
            var mn = Vector512.Create(st.ActMin);
            var mx = Vector512.Create(st.ActMax);
            for (int r = 0; r < rows; r++)
            {
                var v = Requantize.ApplyRuy(Vector512.Load(acc + r * 16) + bias, in q) + off;
                Avx512BW.VL.MaskStore(C + (long)(m0 + r) * Ldc + n0, bm, Avx512F.ConvertToVector128SByte(Vector512.Min(Vector512.Max(v, mn), mx)));
            }
            return;
        }
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < cols; j++)
            {
                int n = n0 + j;
                int v = Multiply(unchecked(acc[r * 16 + j] + st.EffectiveBias[n]), st.Multiplier[n], st.Shift[n]) + st.OutputOffset;
                C[(long)(m0 + r) * Ldc + n] = (sbyte)Math.Min(Math.Max(v, st.ActMin), st.ActMax);
            }
    }
}

/// <summary>
/// Raw int32 / float output of int8 BATCH_MATMUL: <c>v = acc + RowCoef·Σ_k Â[m, k] + EffectiveBias[n]</c>
/// (the reference accumulator, see <see cref="UInt8RequantEpilogue"/>), stored as int32, or as
/// <c>(float)(v · Scale)</c> in float32 / float16.
/// </summary>
public unsafe struct RawInt32Epilogue : IInt8Epilogue
{
    public enum Kind { Int32, Float32, Float16 }
    public Kind Output;
    public int* EffectiveBias;
    public int RowCoef;
    public double Scale;
    public void* C;
    public int Ldc;

    public readonly bool NeedsRowSums => RowCoef != 0;
    public readonly void Apply(int rows, int cols, int* acc, int m0, int n0, int* rowSums)
    {
        if (Output == Kind.Int32 && cols == 16)
        {
            // Full panel: 16 int32 per row (integer adds, the same values as the loop below).
            var eb = Vector512.Load(EffectiveBias + n0);
            for (int r = 0; r < rows; r++)
            {
                int rc = rowSums == null ? 0 : unchecked(RowCoef * rowSums[r]);
                (Vector512.Load(acc + r * 16) + eb + Vector512.Create(rc)).Store((int*)C + (long)(m0 + r) * Ldc + n0);
            }
            return;
        }
        for (int r = 0; r < rows; r++)
        {
            int rc = rowSums == null ? 0 : unchecked(RowCoef * rowSums[r]);
            long o = (long)(m0 + r) * Ldc + n0;
            for (int j = 0; j < cols; j++)
            {
                int v = unchecked(acc[r * 16 + j] + rc + EffectiveBias[n0 + j]);
                switch (Output)
                {
                    case Kind.Int32: ((int*)C)[o + j] = v; break;
                    case Kind.Float32: ((float*)C)[o + j] = (float)(v * Scale); break;
                    default: ((Half*)C)[o + j] = (Half)(float)(v * Scale); break;
                }
            }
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
        if (AmxInt8.IsSupported && (ForcedTile is TileKind.Auto or TileKind.Amx) && w.Kp == AmxInt8.PaddedK(w.K))
        {
            RunAmx(in g, in a, in epi, ctx);
            return;
        }
        if ((ForcedTile == TileKind.Auto ? BestTile : ForcedTile) == TileKind.Avx512Vnni)
        {
            if (UnfusedRequant) RunVnni(in g, in a, new Unfused<TEpi> { E = epi }, ctx);
            else RunVnni(in g, in a, in epi, ctx);
            return;
        }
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

    /// <summary>Panel pairs per AMX kernel call (accumulators for 32 rows x 2·AmxPairs panels on the stack).</summary>
    private const int AmxPairs = 4;

    /// <summary>AMX path: blocks of 32 rows x up to 2·AmxPairs panels, one kernel call (one tile configuration) each.</summary>
    private static void RunAmx<TA, TEpi>(in Args g, in TA a, in TEpi epi, CpuBackendContext? ctx)
        where TA : struct, IInt8ASource where TEpi : struct, IInt8Epilogue
    {
        int rowBlocks = (g.M + AmxInt8.BlockRows - 1) / AmxInt8.BlockRows;
        int chunks = ((g.Panels + 1) / 2 + AmxPairs - 1) / AmxPairs;
        long blocks = (long)rowBlocks * chunks;
        int threads = ctx?.EffectiveNumThreads ?? 1;
        // AMX computes the products of a small GEMM in far less time than a fork-join and the cross-core traffic of
        // its operands cost (~2 us per job, ~12 GB/s between cores on the 4-core Sapphire Rapids VM): fewer than 2^20
        // multiply-adds and 2^15 outputs stay on one thread. (Measured per node at 1 and 4 threads on the int8 /
        // dynamic-range MobileNet / EfficientNet models: below that every multithreaded call was slower.)
        if (threads <= 1 || ((long)g.M * g.N * g.Kp < (1 << 20) && (long)g.M * g.N < (1 << 15)) || blocks == 1)
        {
            RunAmxBlocks(in g, in a, in epi, 0, blocks);
            return;
        }
        int tasks = (int)Math.Min(blocks, threads * 4L);
        if (rowBlocks >= tasks)
        {
            var rtask = new AmxRowBlocksTask<TA, TEpi> { G = g, A = a, E = epi, Chunks = chunks };
            ctx!.ExecuteRanges(tasks, rowBlocks, ref rtask);
            return;
        }
        var task = new AmxBlocksTask<TA, TEpi> { G = g, A = a, E = epi };
        ctx!.ExecuteRanges(tasks, blocks, ref task);
    }

    private struct AmxBlocksTask<TA, TEpi> : IRangeTask where TA : struct, IInt8ASource where TEpi : struct, IInt8Epilogue
    {
        public Args G;
        public TA A;
        public TEpi E;
        public void Run(long start, long end) => RunAmxBlocks(in G, in A, in E, start, end);
    }

    private struct AmxRowBlocksTask<TA, TEpi> : IRangeTask where TA : struct, IInt8ASource where TEpi : struct, IInt8Epilogue
    {
        public Args G;
        public TA A;
        public TEpi E;
        public int Chunks;
        public void Run(long start, long end) => RunAmxBlocks(in G, in A, in E, start * Chunks, end * Chunks);
    }

    // SkipLocalsInit: the 32 KB accumulator buffer is written by TILESTORED before it is read; zeroing it cost ~1 us per
    // call, i.e. per task (several per thread on every multithreaded AMX convolution).
    [MethodImpl(MethodImplOptions.AggressiveOptimization), SkipLocalsInit]
    private static void RunAmxBlocks<TA, TEpi>(in Args g, in TA a, in TEpi epi, long start, long end)
        where TA : struct, IInt8ASource where TEpi : struct, IInt8Epilogue
    {
        if (start >= end) return;
        const int Panel = PackedInt8Matrix.Panel, PanelInts = AmxInt8.BlockRows * Panel, AccInts = 2 * AmxPairs * PanelInts;
        int totalPairs = (g.Panels + 1) / 2;
        int chunks = (totalPairs + AmxPairs - 1) / AmxPairs;
        // Two accumulator / row-sum buffers: block i's epilogue runs after block i + 1's AMX call. Vector loads of
        // freshly TILESTORED data stall until the tile stores complete, so the epilogue reads the previous block's
        // results while the current block's tiles are computed and stored.
        int* accBuf = stackalloc int[2 * AccInts];
        int* sumsBuf = stackalloc int[2 * AmxInt8.BlockRows];
        byte* cfg = stackalloc byte[64];
        bool needSums = epi.NeedsRowSums;
        byte* scratch = Scratch((long)AmxInt8.BlockRows * g.Kp);
        int lda = a.Lda, curRb = -1, cfgRows = -1, cur = 0;
        byte* ap = null;
        // Pending block (epilogue not yet applied).
        bool pending = false;
        int pM0 = 0, pRows = 0, pPair0 = 0, pPairs = 0, pBuf = 0;
        for (long i = start; i < end; i++)
        {
            int rb = (int)(i / chunks), ch = (int)(i % chunks);
            int m0 = rb * AmxInt8.BlockRows;
            int rows = Math.Min(AmxInt8.BlockRows, g.M - m0);
            int* sums = sumsBuf + cur * AmxInt8.BlockRows;
            if (rb != curRb)
            {
                ap = a.Rows(m0, rows, scratch);
                curRb = rb;
            }
            if (needSums) RowSums(ap, lda, rows, g.Kp, sums);
            byte* load = null;
            if (rows != cfgRows)
            {
                AmxInt8.Config(cfg, rows, Math.Min(g.Kp, AmxInt8.KBlock));
                cfgRows = rows;
                load = cfg;
            }
            int pair0 = ch * AmxPairs, pairs = Math.Min(AmxPairs, totalPairs - pair0);
            AmxInt8.Run(load, rows, ap, lda, g.W + (long)pair0 * 2 * g.Kp * Panel, g.Kp, pairs, accBuf + cur * AccInts);
            if (pending) AmxEpilogue(in g, in epi, accBuf + pBuf * AccInts, needSums ? sumsBuf + pBuf * AmxInt8.BlockRows : null, pM0, pRows, pPair0, pPairs);
            pending = true;
            pM0 = m0; pRows = rows; pPair0 = pair0; pPairs = pairs; pBuf = cur;
            cur ^= 1;
        }
        AmxInt8.Release();
        if (pending) AmxEpilogue(in g, in epi, accBuf + pBuf * AccInts, needSums ? sumsBuf + pBuf * AmxInt8.BlockRows : null, pM0, pRows, pPair0, pPairs);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AmxEpilogue<TEpi>(in Args g, in TEpi epi, int* acc, int* rs, int m0, int rows, int pair0, int pairs)
        where TEpi : struct, IInt8Epilogue
    {
        const int Panel = PackedInt8Matrix.Panel, PanelInts = AmxInt8.BlockRows * Panel;
        for (int j = 0; j < 2 * pairs; j++)
        {
            int p = pair0 * 2 + j;
            if (p >= g.Panels) break;
            int n0 = p * Panel;
            epi.Apply(rows, Math.Min(Panel, g.N - n0), acc + j * PanelInts, m0, n0, rs);
        }
    }

    /// <summary>Panels per native AVX512-VNNI kernel call (accumulators for 8 rows x VnniPanels panels on the stack).</summary>
    private const int VnniPanels = 8;

    /// <summary>Native AVX512-VNNI path (<see cref="VnniInt8"/>): blocks of 8 rows x up to VnniPanels panels, one kernel
    /// call each (the managed / native transition is paid per block, not per 8 x 32 tile).</summary>
    private static void RunVnni<TA, TEpi>(in Args g, in TA a, in TEpi epi, CpuBackendContext? ctx)
        where TA : struct, IInt8ASource where TEpi : struct, IInt8Epilogue
    {
        int rowBlocks = (g.M + MR - 1) / MR;
        int chunks = (g.Panels + VnniPanels - 1) / VnniPanels;
        long blocks = (long)rowBlocks * chunks;
        int threads = ctx?.EffectiveNumThreads ?? 1;
        if (threads <= 1 || (long)g.M * g.N * g.Kp < (1 << 18) || blocks == 1)
        {
            RunVnniBlocks(in g, in a, in epi, 0, blocks);
            return;
        }
        int tasks = (int)Math.Min(blocks, threads * 4L);
        if (rowBlocks >= tasks)
        {
            var rtask = new VnniRowBlocksTask<TA, TEpi> { G = g, A = a, E = epi, Chunks = chunks };
            ctx!.ExecuteRanges(tasks, rowBlocks, ref rtask);
            return;
        }
        var task = new VnniBlocksTask<TA, TEpi> { G = g, A = a, E = epi };
        ctx!.ExecuteRanges(tasks, blocks, ref task);
    }

    private struct VnniBlocksTask<TA, TEpi> : IRangeTask where TA : struct, IInt8ASource where TEpi : struct, IInt8Epilogue
    {
        public Args G;
        public TA A;
        public TEpi E;
        public void Run(long start, long end) => RunVnniBlocks(in G, in A, in E, start, end);
    }

    private struct VnniRowBlocksTask<TA, TEpi> : IRangeTask where TA : struct, IInt8ASource where TEpi : struct, IInt8Epilogue
    {
        public Args G;
        public TA A;
        public TEpi E;
        public int Chunks;
        public void Run(long start, long end) => RunVnniBlocks(in G, in A, in E, start * Chunks, end * Chunks);
    }

    // SkipLocalsInit: the kernel writes every accumulator slot it computes before the epilogue reads it.
    [MethodImpl(MethodImplOptions.AggressiveOptimization), SkipLocalsInit]
    private static void RunVnniBlocks<TA, TEpi>(in Args g, in TA a, in TEpi epi, long start, long end)
        where TA : struct, IInt8ASource where TEpi : struct, IInt8Epilogue
    {
        if (start >= end) return;
        if (typeof(TEpi) == typeof(RequantEpilogue))
        {
            ref readonly var re = ref Unsafe.As<TEpi, RequantEpilogue>(ref Unsafe.AsRef(in epi));
            if (re.Stage.Scale != null)
            {
                RunVnniRequantBlocks(in g, in a, in re, start, end);
                return;
            }
        }
        const int Panel = PackedInt8Matrix.Panel;
        int chunks = (g.Panels + VnniPanels - 1) / VnniPanels;
        int* acc = stackalloc int[VnniPanels * VnniInt8.SlotInts];
        int* sums = stackalloc int[MR];
        byte** rowPtr = stackalloc byte*[MR];
        bool needSums = epi.NeedsRowSums;
        int* rs = needSums ? sums : null;
        byte* scratch = Scratch((long)MR * g.Kp);
        int lda = a.Lda, curRb = -1, kRows = 0;
        // Block i = (row block rb, panel chunk ch), stepped without a 64-bit division per block.
        int rb = (int)(start / chunks), ch = (int)(start % chunks) - 1;
        for (long i = start; i < end; i++)
        {
            if (++ch == chunks) { ch = 0; rb++; }
            int m0 = rb * MR;
            int rows = Math.Min(MR, g.M - m0);
            if (rb != curRb)
            {
                byte* ap = a.Rows(m0, rows, scratch);
                curRb = rb;
                if (needSums) RowSums(ap, lda, rows, g.Kp, sums);
                // Rows past the end alias the last row (their accumulators are never read).
                kRows = VnniInt8.KernelRows(rows);
                for (int r = 0; r < kRows; r++) rowPtr[r] = ap + (long)Math.Min(r, rows - 1) * lda;
            }
            int p0 = ch * VnniPanels, panels = Math.Min(VnniPanels, g.Panels - p0);
            VnniInt8.Run(kRows, rowPtr, g.W + (long)p0 * g.Kp * Panel, g.Kp, panels, acc);
            for (int j = 0; j < panels; j++)
            {
                int n0 = (p0 + j) * Panel;
                epi.Apply(rows, Math.Min(Panel, g.N - n0), acc + j * VnniInt8.SlotInts, m0, n0, rs);
            }
        }
    }

    /// <summary>Test hook (current thread, like <see cref="ForcedTile"/>): true keeps the fp32 requantization of the native
    /// AVX512-VNNI path in managed code (accumulator kernels + <see cref="OutputStage"/>) instead of the fused kernels.</summary>
    [ThreadStatic] internal static bool UnfusedRequant;

    /// <summary>Wraps an epilogue so that <see cref="RunVnniBlocks"/> does not recognise <see cref="RequantEpilogue"/>.</summary>
    private struct Unfused<TEpi> : IInt8Epilogue where TEpi : struct, IInt8Epilogue
    {
        public TEpi E;
        public readonly bool NeedsRowSums => E.NeedsRowSums;
        public readonly void Apply(int rows, int cols, int* acc, int m0, int n0, int* rowSums) => E.Apply(rows, cols, acc, m0, n0, rowSums);
    }

    /// <summary>
    /// <see cref="RunVnniBlocks"/> for int8 output with fp32 (XNNPACK) requantization: the native kernels start the
    /// accumulators at the bias, requantize in registers and store int8 (XNNPACK's qs8-qc8w-gemm avx512vnni epilogue), so
    /// the int32 accumulators never go through memory; same integers as <see cref="OutputStageFp32"/>. Whole row blocks
    /// are batched (A rows for up to 64 rows built at once, one kernel call per panel chunk loops over the batch's
    /// 8-row blocks), so small layers (K, N of a few panels) do not pay a managed / native transition per 8 x 16 tile.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization), SkipLocalsInit]
    private static void RunVnniRequantBlocks<TA>(in Args g, in TA a, in RequantEpilogue re, long start, long end)
        where TA : struct, IInt8ASource
    {
        const int Panel = PackedInt8Matrix.Panel;
        ref readonly var st = ref re.Stage;
        int chunks = (g.Panels + VnniPanels - 1) / VnniPanels;
        // Row blocks per batch: about 32 KB of A rows (L1-sized for small K), 1..8 blocks.
        int batchBlocks = Math.Clamp(32768 / (g.Kp * MR), 1, 8);
        VnniInt8.QArgs q;
        q.PanelStride = (long)g.Kp * Panel;
        q.Kp = g.Kp;
        q.Lo = st.ActMin - st.OutputOffset;
        q.Hi = st.ActMax - st.OutputOffset;
        q.Zp = st.OutputOffset;
        q.Pad = 0;
        byte* scratch = Scratch((long)batchBlocks * MR * g.Kp);
        int lda = a.Lda;
        long ldc = re.Ldc;
        long i = start;
        while (i < end)
        {
            int rb, ch;
            if (chunks == 1) { rb = (int)i; ch = 0; }
            else { rb = (int)(i / chunks); ch = (int)(i - (long)rb * chunks); }
            int nrb, chEnd;
            if (ch == 0 && end - i >= chunks)
            {
                nrb = (int)Math.Min(batchBlocks, (end - i) / chunks);
                chEnd = chunks;
            }
            else
            {
                nrb = 1;
                chEnd = (int)Math.Min(chunks, ch + (end - i));
            }
            int m0 = rb * MR, rows = Math.Min(nrb * MR, g.M - m0);
            byte* ap = a.Rows(m0, rows, scratch);
            int full = rows / MR, tail = rows - full * MR;
            sbyte* c0 = re.C + m0 * ldc;
            for (int c = ch; c < chEnd; c++)
            {
                int p0 = c * VnniPanels, panels = Math.Min(VnniPanels, g.Panels - p0), n0 = p0 * Panel;
                q.B = g.W + (long)p0 * g.Kp * Panel;
                q.Panels = panels;
                q.Bias = st.EffectiveBias + n0;
                q.Scale = st.Scale + n0;
                q.LastMask = (1 << Math.Min(Panel, g.N - (p0 + panels - 1) * Panel)) - 1;
                if (full > 0)
                {
                    for (int r = 0; r < MR; r++)
                    {
                        q.Rows[r] = (long)(ap + r * lda);
                        q.Out[r] = (long)(c0 + r * ldc + n0);
                    }
                    q.MBlocks = full;
                    q.RowStride = (long)MR * lda;
                    q.OutStride = MR * ldc;
                    VnniInt8.RunRequant(MR, &q);
                }
                if (tail > 0)
                {
                    // Rows past the end alias the last row and its output row (they store the same bytes again).
                    int kRows = VnniInt8.KernelRows(tail), t0 = full * MR;
                    for (int r = 0; r < kRows; r++)
                    {
                        int rr = t0 + Math.Min(r, tail - 1);
                        q.Rows[r] = (long)(ap + rr * lda);
                        q.Out[r] = (long)(c0 + rr * ldc + n0);
                    }
                    q.MBlocks = 1;
                    VnniInt8.RunRequant(kRows, &q);
                }
            }
            i += (long)nrb * (chEnd - ch);
        }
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
            // 64 spare bytes: A builders may store whole vectors past the last row's end (Im2Col).
            _scratch = (byte*)NativeMemory.AlignedAlloc((nuint)bytes + 64, 64);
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
        // The AVX-512BW tile reads A as int16: each row block is widened once, after the A rows are built.
        bool wide = (ForcedTile == TileKind.Auto ? BestTile : ForcedTile) == TileKind.Bw512;
        byte* scratch = Scratch((long)MR * g.Kp * (wide ? 3 : 1));
        short* a16 = (short*)(scratch + (long)MR * g.Kp);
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
                if (wide) WidenRows(ap, lda, rows, g.Kp, a16);
            }
            if (UseVnni && ForcedTile == TileKind.Auto && rows > 4 && p + 1 < g.Panels && i + 1 < end)
            {
                // Two panels at once (8 x 32 tile): half the A broadcasts per multiply.
                TileVnni2(rows, g.Kp, ap, lda, bp, bp + (long)g.Kp * PackedInt8Matrix.Panel, acc, acc2);
                epi.Apply(rows, cols, acc, m0, n0, rs);
                epi.Apply(rows, Math.Min(PackedInt8Matrix.Panel, g.N - n0 - PackedInt8Matrix.Panel), acc2, m0, n0 + PackedInt8Matrix.Panel, rs);
                i++;
                p++;
                continue;
            }
            if (wide) TileBw512(rows, g.Kp, a16, bp, acc);
            else Tile(rows, g.Kp, ap, lda, bp, acc);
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

    /// <summary>Which micro-tile computes the int32 accumulators (all produce identical integers).</summary>
    internal enum TileKind { Auto, Amx, Vnni512, Avx512Vnni, Vnni256, Bw512, Avx2, Vector128, Scalar }

    /// <summary>Test hook: forces a tile implementation on the current thread (must be supported by the CPU;
    /// single-threaded runs only, since the GEMM's worker threads do not see it).</summary>
    [ThreadStatic] internal static TileKind ForcedTile;

    private static readonly TileKind BestTile =
        AvxVnni.V512.IsSupported ? TileKind.Vnni512
        : VnniInt8.IsSupported ? TileKind.Avx512Vnni
        : AvxVnni.IsSupported ? TileKind.Vnni256
        : Simd512.IsSupported ? TileKind.Bw512
        : Avx2.IsSupported ? TileKind.Avx2
        : Sse2.IsSupported || System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported ? TileKind.Vector128
        : TileKind.Scalar;

    internal static bool IsTileSupported(TileKind k) => k switch
    {
        TileKind.Amx => AmxInt8.IsSupported,
        TileKind.Vnni512 => AvxVnni.V512.IsSupported,
        TileKind.Avx512Vnni => VnniInt8.IsSupported,
        TileKind.Vnni256 => AvxVnni.IsSupported,
        TileKind.Bw512 => Simd512.IsSupported,
        TileKind.Avx2 => Avx2.IsSupported,
        TileKind.Vector128 => Sse2.IsSupported || System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported,
        _ => true,
    };

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Tile(int rows, int kp, byte* a, int lda, sbyte* b, int* acc)
    {
        switch (ForcedTile == TileKind.Auto ? BestTile : ForcedTile)
        {
            case TileKind.Vnni512: TileVnni(rows, kp, a, lda, b, acc); break;
            case TileKind.Vnni256: TileVnni256(rows, kp, a, lda, b, acc); break;
            case TileKind.Avx2: TileAvx2(rows, kp, a, lda, b, acc); break;
            case TileKind.Vector128: TileVector128(rows, kp, a, lda, b, acc); break;
            default: TileScalar(rows, kp, a, lda, b, acc); break;
        }
    }

    /// <summary>AVX-VNNI (VEX, 256-bit) tile: the 64-byte k-group of a panel is two registers of 8 columns.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TileVnni256(int rows, int kp, byte* a, int lda, sbyte* b, int* acc)
    {
        int kg = kp >> 2;
        for (int r0 = 0; r0 < rows; r0 += 4)
        {
            int last = rows - 1;
            byte* a0 = a + (long)r0 * lda, a1 = a + (long)Math.Min(r0 + 1, last) * lda;
            byte* a2 = a + (long)Math.Min(r0 + 2, last) * lda, a3 = a + (long)Math.Min(r0 + 3, last) * lda;
            Vector256<int> c00 = default, c01 = default, c10 = default, c11 = default, c20 = default, c21 = default, c30 = default, c31 = default;
            sbyte* bq = b;
            for (int q = 0; q < kg; q++, bq += 64)
            {
                var b0 = Vector256.Load(bq);
                var b1 = Vector256.Load(bq + 32);
                int o = q * 4;
                var x = Vector256.Create(Unsafe.ReadUnaligned<int>(a0 + o)).AsByte();
                c00 = AvxVnni.MultiplyWideningAndAdd(c00, x, b0); c01 = AvxVnni.MultiplyWideningAndAdd(c01, x, b1);
                x = Vector256.Create(Unsafe.ReadUnaligned<int>(a1 + o)).AsByte();
                c10 = AvxVnni.MultiplyWideningAndAdd(c10, x, b0); c11 = AvxVnni.MultiplyWideningAndAdd(c11, x, b1);
                x = Vector256.Create(Unsafe.ReadUnaligned<int>(a2 + o)).AsByte();
                c20 = AvxVnni.MultiplyWideningAndAdd(c20, x, b0); c21 = AvxVnni.MultiplyWideningAndAdd(c21, x, b1);
                x = Vector256.Create(Unsafe.ReadUnaligned<int>(a3 + o)).AsByte();
                c30 = AvxVnni.MultiplyWideningAndAdd(c30, x, b0); c31 = AvxVnni.MultiplyWideningAndAdd(c31, x, b1);
            }
            int* o0 = acc + r0 * 16;
            c00.Store(o0); c01.Store(o0 + 8);
            if (r0 + 1 < rows) { c10.Store(o0 + 16); c11.Store(o0 + 24); }
            if (r0 + 2 < rows) { c20.Store(o0 + 32); c21.Store(o0 + 40); }
            if (r0 + 3 < rows) { c30.Store(o0 + 48); c31.Store(o0 + 56); }
        }
    }

    /// <summary>A rows [rows, kp] (u8) as zero-extended int16 rows of kp elements (vpmovzxbw).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void WidenRows(byte* a, int lda, int rows, int kp, short* dst)
    {
        for (int r = 0; r < rows; r++)
        {
            byte* s = a + (long)r * lda;
            short* d = dst + (long)r * kp;
            int k = 0;
            for (; k <= kp - 32; k += 32) Avx512BW.ConvertToVector512Int16(Vector256.Load(s + k)).Store(d + k);
            for (; k < kp; k++) d[k] = s[k];
        }
    }

    /// <summary>
    /// AVX-512BW tile for CPUs with AVX-512 but no VNNI class in .NET (Skylake-X / Cascade Lake: AvxVnni.V512 also
    /// needs AVX-VNNI). Like <see cref="TileAvx2"/> it multiplies int16 values with vpmaddwd, so it is exact: the
    /// weights of a 64-byte k-group are sign-extended into two registers (columns 0-7 and 8-15, lanes (column,
    /// k-pair)), the row's four activations (pre-widened by <see cref="WidenRows"/>) are broadcast as one 64-bit
    /// value, and the k-pair lanes are folded at the end. vpmaddubsw would need half the multiplies but saturates
    /// (255 · -128 · 2 does not fit int16). Port note: XNNPACK uses the same scheme in its avx512skx qs8 GEMMs.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TileBw512(int rows, int kp, short* a, sbyte* b, int* acc)
    {
        int kg = kp >> 2;
        int last = rows - 1;
        // Rows past the end alias the last row (results discarded by the epilogue).
        short* a0 = a, a1 = a + (long)Math.Min(1, last) * kp, a2 = a + (long)Math.Min(2, last) * kp, a3 = a + (long)Math.Min(3, last) * kp;
        if (rows == 1)
        {
            Vector512<int> l0 = default, h0 = default;
            for (int q = 0; q < kg; q++, b += 64)
            {
                var wl = Avx512BW.ConvertToVector512Int16(Vector256.Load(b));
                var wh = Avx512BW.ConvertToVector512Int16(Vector256.Load(b + 32));
                var x = Vector512.Create(Unsafe.ReadUnaligned<long>(a0 + 4 * q)).AsInt16();
                l0 += Avx512BW.MultiplyAddAdjacent(x, wl); h0 += Avx512BW.MultiplyAddAdjacent(x, wh);
            }
            FoldPairs512(l0, h0).Store(acc);
            return;
        }
        if (rows <= 4)
        {
            Vector512<int> l0 = default, h0 = default, l1 = default, h1 = default, l2 = default, h2 = default, l3 = default, h3 = default;
            for (int q = 0; q < kg; q++, b += 64)
            {
                var wl = Avx512BW.ConvertToVector512Int16(Vector256.Load(b));
                var wh = Avx512BW.ConvertToVector512Int16(Vector256.Load(b + 32));
                int o = 4 * q;
                var x = Vector512.Create(Unsafe.ReadUnaligned<long>(a0 + o)).AsInt16();
                l0 += Avx512BW.MultiplyAddAdjacent(x, wl); h0 += Avx512BW.MultiplyAddAdjacent(x, wh);
                x = Vector512.Create(Unsafe.ReadUnaligned<long>(a1 + o)).AsInt16();
                l1 += Avx512BW.MultiplyAddAdjacent(x, wl); h1 += Avx512BW.MultiplyAddAdjacent(x, wh);
                x = Vector512.Create(Unsafe.ReadUnaligned<long>(a2 + o)).AsInt16();
                l2 += Avx512BW.MultiplyAddAdjacent(x, wl); h2 += Avx512BW.MultiplyAddAdjacent(x, wh);
                x = Vector512.Create(Unsafe.ReadUnaligned<long>(a3 + o)).AsInt16();
                l3 += Avx512BW.MultiplyAddAdjacent(x, wl); h3 += Avx512BW.MultiplyAddAdjacent(x, wh);
            }
            FoldPairs512(l0, h0).Store(acc); FoldPairs512(l1, h1).Store(acc + 16);
            FoldPairs512(l2, h2).Store(acc + 32); FoldPairs512(l3, h3).Store(acc + 48);
            return;
        }
        short* a4 = a + 4L * kp, a5 = a + (long)Math.Min(5, last) * kp, a6 = a + (long)Math.Min(6, last) * kp, a7 = a + (long)Math.Min(7, last) * kp;
        Vector512<int> c0 = default, d0 = default, c1 = default, d1 = default, c2 = default, d2 = default, c3 = default, d3 = default;
        Vector512<int> c4 = default, d4 = default, c5 = default, d5 = default, c6 = default, d6 = default, c7 = default, d7 = default;
        for (int q = 0; q < kg; q++, b += 64)
        {
            var wl = Avx512BW.ConvertToVector512Int16(Vector256.Load(b));
            var wh = Avx512BW.ConvertToVector512Int16(Vector256.Load(b + 32));
            int o = 4 * q;
            var x = Vector512.Create(Unsafe.ReadUnaligned<long>(a0 + o)).AsInt16();
            c0 += Avx512BW.MultiplyAddAdjacent(x, wl); d0 += Avx512BW.MultiplyAddAdjacent(x, wh);
            x = Vector512.Create(Unsafe.ReadUnaligned<long>(a1 + o)).AsInt16();
            c1 += Avx512BW.MultiplyAddAdjacent(x, wl); d1 += Avx512BW.MultiplyAddAdjacent(x, wh);
            x = Vector512.Create(Unsafe.ReadUnaligned<long>(a2 + o)).AsInt16();
            c2 += Avx512BW.MultiplyAddAdjacent(x, wl); d2 += Avx512BW.MultiplyAddAdjacent(x, wh);
            x = Vector512.Create(Unsafe.ReadUnaligned<long>(a3 + o)).AsInt16();
            c3 += Avx512BW.MultiplyAddAdjacent(x, wl); d3 += Avx512BW.MultiplyAddAdjacent(x, wh);
            x = Vector512.Create(Unsafe.ReadUnaligned<long>(a4 + o)).AsInt16();
            c4 += Avx512BW.MultiplyAddAdjacent(x, wl); d4 += Avx512BW.MultiplyAddAdjacent(x, wh);
            x = Vector512.Create(Unsafe.ReadUnaligned<long>(a5 + o)).AsInt16();
            c5 += Avx512BW.MultiplyAddAdjacent(x, wl); d5 += Avx512BW.MultiplyAddAdjacent(x, wh);
            x = Vector512.Create(Unsafe.ReadUnaligned<long>(a6 + o)).AsInt16();
            c6 += Avx512BW.MultiplyAddAdjacent(x, wl); d6 += Avx512BW.MultiplyAddAdjacent(x, wh);
            x = Vector512.Create(Unsafe.ReadUnaligned<long>(a7 + o)).AsInt16();
            c7 += Avx512BW.MultiplyAddAdjacent(x, wl); d7 += Avx512BW.MultiplyAddAdjacent(x, wh);
        }
        FoldPairs512(c0, d0).Store(acc); FoldPairs512(c1, d1).Store(acc + 16);
        FoldPairs512(c2, d2).Store(acc + 32); FoldPairs512(c3, d3).Store(acc + 48);
        FoldPairs512(c4, d4).Store(acc + 64); FoldPairs512(c5, d5).Store(acc + 80);
        FoldPairs512(c6, d6).Store(acc + 96); FoldPairs512(c7, d7).Store(acc + 112);
    }

    /// <summary>Lanes (column, k-pair) of columns 0-7 (<paramref name="lo"/>) and 8-15 (<paramref name="hi"/>) to 16
    /// column sums.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<int> FoldPairs512(Vector512<int> lo, Vector512<int> hi) =>
        Avx512F.PermuteVar16x32x2(lo, Vector512.Create(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), hi)
        + Avx512F.PermuteVar16x32x2(lo, Vector512.Create(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31), hi);

    /// <summary>
    /// AVX2 tile without VNNI: each 16-byte quarter of a k-group (4 columns x 4 k) is sign-extended to int16 and
    /// multiplied with the row's 4 activations (zero-extended, broadcast) by vpmaddwd; u8 x s8 products and their
    /// pairwise sums fit in int16 / int32, so the result is exact. Lanes hold (column, k-pair) partial sums that
    /// are folded with vphaddd at the end.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TileAvx2(int rows, int kp, byte* a, int lda, sbyte* b, int* acc)
    {
        int kg = kp >> 2;
        for (int r0 = 0; r0 < rows; r0 += 2)
        {
            byte* a0 = a + (long)r0 * lda, a1 = a + (long)Math.Min(r0 + 1, rows - 1) * lda;
            Vector256<int> p0 = default, p1 = default, p2 = default, p3 = default, q0 = default, q1 = default, q2 = default, q3 = default;
            sbyte* bq = b;
            for (int q = 0; q < kg; q++, bq += 64)
            {
                var w0 = Avx2.ConvertToVector256Int16(bq);
                var w1 = Avx2.ConvertToVector256Int16(bq + 16);
                var w2 = Avx2.ConvertToVector256Int16(bq + 32);
                var w3 = Avx2.ConvertToVector256Int16(bq + 48);
                int o = q * 4;
                var x = Vector256.Create(Sse41.ConvertToVector128Int16(Vector128.CreateScalarUnsafe(Unsafe.ReadUnaligned<int>(a0 + o)).AsByte())
                    .AsInt64().ToScalar()).AsInt16();
                p0 = Avx2.Add(p0, Avx2.MultiplyAddAdjacent(x, w0)); p1 = Avx2.Add(p1, Avx2.MultiplyAddAdjacent(x, w1));
                p2 = Avx2.Add(p2, Avx2.MultiplyAddAdjacent(x, w2)); p3 = Avx2.Add(p3, Avx2.MultiplyAddAdjacent(x, w3));
                var y = Vector256.Create(Sse41.ConvertToVector128Int16(Vector128.CreateScalarUnsafe(Unsafe.ReadUnaligned<int>(a1 + o)).AsByte())
                    .AsInt64().ToScalar()).AsInt16();
                q0 = Avx2.Add(q0, Avx2.MultiplyAddAdjacent(y, w0)); q1 = Avx2.Add(q1, Avx2.MultiplyAddAdjacent(y, w1));
                q2 = Avx2.Add(q2, Avx2.MultiplyAddAdjacent(y, w2)); q3 = Avx2.Add(q3, Avx2.MultiplyAddAdjacent(y, w3));
            }
            StoreFolded(acc + r0 * 16, p0, p1, p2, p3);
            if (r0 + 1 < rows) StoreFolded(acc + (r0 + 1) * 16, q0, q1, q2, q3);
        }
    }

    /// <summary>vphaddd + vpermq: lanes (col, k01), (col, k23) of four registers become 16 column sums.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreFolded(int* dst, Vector256<int> v0, Vector256<int> v1, Vector256<int> v2, Vector256<int> v3)
    {
        Avx2.Permute4x64(Avx2.HorizontalAdd(v0, v1).AsInt64(), 0b11_01_10_00).AsInt32().Store(dst);
        Avx2.Permute4x64(Avx2.HorizontalAdd(v2, v3).AsInt64(), 0b11_01_10_00).AsInt32().Store(dst + 8);
    }

    /// <summary>
    /// Portable 128-bit tile (SSE2 / AdvSimd): u8 x s8 products are exact in int16 (|p| &lt;= 255 · 128), then widened
    /// to int32 and accumulated per column.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TileVector128(int rows, int kp, byte* a, int lda, sbyte* b, int* acc)
    {
        int kg = kp >> 2;
        for (int r = 0; r < rows; r++)
        {
            byte* ar = a + (long)r * lda;
            // c[j] holds column pairs: chunk j covers columns 2j, 2j+1 with lanes (col, k0..k3) after widening.
            Vector128<int> s0 = default, s1 = default, s2 = default, s3 = default, s4 = default, s5 = default, s6 = default, s7 = default;
            sbyte* bq = b;
            for (int q = 0; q < kg; q++, bq += 64)
            {
                // Activations k0..k3 as int16, repeated for two columns: (a0 a1 a2 a3 a0 a1 a2 a3).
                var x8 = Vector128.CreateScalarUnsafe(Unsafe.ReadUnaligned<uint>(ar + q * 4)).AsByte();
                var x16 = Vector128.WidenLower(x8).AsInt16();
                x16 = Vector128.Create(x16.AsInt64().ToScalar()).AsInt16();
                s0 += Pair(x16, Vector128.Load(bq));
                s1 += Pair(x16, Vector128.Load(bq + 16));
                s2 += Pair(x16, Vector128.Load(bq + 32));
                s3 += Pair(x16, Vector128.Load(bq + 48));
                // (columns 8..15 come from the upper halves)
                s4 += PairHigh(x16, Vector128.Load(bq));
                s5 += PairHigh(x16, Vector128.Load(bq + 16));
                s6 += PairHigh(x16, Vector128.Load(bq + 32));
                s7 += PairHigh(x16, Vector128.Load(bq + 48));
            }
            int* o = acc + r * 16;
            // s0: lanes = (col0 k01, col0 k23, col1 k01, col1 k23) from bytes 0..7 of chunk 0; s4 from bytes 8..15.
            FoldPairs(o + 0, s0, s4);
            FoldPairs(o + 4, s1, s5);
            FoldPairs(o + 8, s2, s6);
            FoldPairs(o + 12, s3, s7);
        }
    }

    /// <summary>
    /// For the two columns in the low 8 bytes of <paramref name="w8"/>: lanes (col A k0+k1, col A k2+k3, col B k0+k1,
    /// col B k2+k3). The int16 products are exact; the pairwise sums are formed in int32 (pmaddwd / saddlp).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> Pair(Vector128<short> x, Vector128<sbyte> w8) => PairSums(x, Vector128.WidenLower(w8));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> PairHigh(Vector128<short> x, Vector128<sbyte> w8) => PairSums(x, Vector128.WidenUpper(w8));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> PairSums(Vector128<short> x, Vector128<short> w)
    {
        if (Sse2.IsSupported) return Sse2.MultiplyAddAdjacent(x, w);
        return System.Runtime.Intrinsics.Arm.AdvSimd.AddPairwiseWidening(x * w);
    }

    /// <summary>lo lanes: (c0 kA, c0 kB, c1 kA, c1 kB) style partial sums of columns (2·i, 2·i+1) and hi of (2·i+2, 2·i+3).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FoldPairs(int* dst, Vector128<int> lo, Vector128<int> hi)
    {
        dst[0] = lo.GetElement(0) + lo.GetElement(1);
        dst[1] = lo.GetElement(2) + lo.GetElement(3);
        dst[2] = hi.GetElement(0) + hi.GetElement(1);
        dst[3] = hi.GetElement(2) + hi.GetElement(3);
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
        if (st.Scale != null)
        {
            OutputStageFp32(rows, cols, acc, n0, in st, c, ldc);
            return;
        }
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
        int j0 = 0;
        if (Requantize.IsSupported256 && st.LeftShift != null && cols >= 8)
        {
            // AVX2: 8 columns at a time (bit-exact with the scalar loop below, which handles the tail).
            var off = Vector256.Create(st.OutputOffset);
            var mn = Vector256.Create(st.ActMin);
            var mx = Vector256.Create(st.ActMax);
            for (; j0 + 8 <= cols; j0 += 8)
            {
                int n = n0 + j0;
                var bias = Vector256.Load(st.EffectiveBias + n);
                var mult = Vector256.Load(st.Multiplier + n);
                var ls = Vector256.Load(st.LeftShift + n);
                var rs = Vector256.Load(st.RightShift + n);
                for (int r = 0; r < rows; r++)
                    Requantize.StoreInt8x8(c + (long)r * ldc + j0,
                        Requantize.Stage256(Vector256.Load(acc + r * 16 + j0), bias, mult, ls, rs, off, mn, mx));
            }
        }
        for (int r = 0; r < rows; r++)
        {
            int* ar = acc + r * 16;
            sbyte* cr = c + (long)r * ldc;
            for (int j = j0; j < cols; j++)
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

    /// <summary>XNNPACK fp32 requantization of a tile (see <see cref="Requantize.StageFp32"/>); every tier rounds identically.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void OutputStageFp32(int rows, int cols, int* acc, int n0, in Int8OutputStage st, sbyte* c, int ldc)
    {
        int j0 = 0;
        if (Avx512F.IsSupported && Avx512BW.VL.IsSupported)
        {
            var off = Vector512.Create(st.OutputOffset);
            var lo = Vector512.Create((float)(st.ActMin - st.OutputOffset));
            var hi = Vector512.Create((float)(st.ActMax - st.OutputOffset));
            var m32 = ColMask(cols);
            var bias = Avx512F.MaskLoad(st.EffectiveBias + n0, m32, Vector512<int>.Zero);
            var scale = Avx512F.MaskLoad(st.Scale + n0, m32.AsSingle(), Vector512<float>.Zero);
            if (cols == 16)
            {
                int r = 0;
                if (Avx512BW.IsSupported)
                {
                    // XNNPACK's qs8 fp32 AVX-512 epilogue, four rows at a time (Requantize.StoreFp32x4).
                    var zp16 = Vector512.Create((short)st.OutputOffset);
                    var mnb = Vector512.Create((sbyte)st.ActMin);
                    long lc = ldc;
                    for (; r + 4 <= rows; r += 4)
                        Requantize.StoreFp32x4(Vector512.Load(acc + r * 16), Vector512.Load(acc + r * 16 + 16), Vector512.Load(acc + r * 16 + 32),
                            Vector512.Load(acc + r * 16 + 48), bias, scale, hi, zp16, mnb, c + r * lc, c + (r + 1) * lc, c + (r + 2) * lc, c + (r + 3) * lc);
                }
                for (; r < rows; r++)
                    Requantize.StoreInt8(c + (long)r * ldc, Requantize.StageFp32(Vector512.Load(acc + r * 16), bias, scale, lo, hi, off));
            }
            else
            {
                var m8 = Avx512F.ConvertToVector128SByte(m32);
                for (int r = 0; r < rows; r++)
                    Avx512BW.VL.MaskStore(c + (long)r * ldc, m8,
                        Avx512F.ConvertToVector128SByteWithSaturation(Requantize.StageFp32(Vector512.Load(acc + r * 16), bias, scale, lo, hi, off)));
            }
            return;
        }
        if (Avx2.IsSupported && cols >= 8)
        {
            var off = Vector256.Create(st.OutputOffset);
            var lo = Vector256.Create((float)(st.ActMin - st.OutputOffset));
            var hi = Vector256.Create((float)(st.ActMax - st.OutputOffset));
            for (; j0 + 8 <= cols; j0 += 8)
            {
                int n = n0 + j0;
                var bias = Vector256.Load(st.EffectiveBias + n);
                var scale = Vector256.Load(st.Scale + n);
                for (int r = 0; r < rows; r++)
                    Requantize.StoreInt8x8(c + (long)r * ldc + j0,
                        Requantize.StageFp32(Vector256.Load(acc + r * 16 + j0), bias, scale, lo, hi, off));
            }
        }
        for (int r = 0; r < rows; r++)
        {
            int* ar = acc + r * 16;
            sbyte* cr = c + (long)r * ldc;
            for (int j = j0; j < cols; j++)
            {
                int n = n0 + j;
                cr[j] = (sbyte)Requantize.Fp32Scalar(unchecked(ar[j] + st.EffectiveBias[n]), st.Scale[n], st.OutputOffset, st.ActMin, st.ActMax);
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
            if (Simd512.IsSupported)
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
