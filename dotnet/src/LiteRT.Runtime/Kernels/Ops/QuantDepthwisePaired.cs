// Optimized int8 DEPTHWISE_CONV_2D (depth multiplier 1, AVX-512BW): computes exactly the int32
// accumulators of reference_integer_ops::DepthwiseConvPerChannel (tflite/kernels/internal/reference/
// integer_ops/depthwise_conv.h) and requantizes them with MultiplyByQuantizedMultiplier, so outputs
// are bit-exact with the reference kernel.
//
// Port note: upstream's optimized int8 depthwise (optimized/integer_ops/depthwise_conv*.h) is a
// family of NEON / SSE micro-kernels. This port instead keeps, per worker, a small ring of
// zero-padded input rows holding (x + input_offset) as int16 with horizontally adjacent taps already
// paired in each int32 lane, so one vpdpwssd / vpmaddwd computes two taps for 16 channels and image
// borders need no special casing (a zero (x + offset) contributes nothing, exactly like the
// reference kernel skipping out-of-image taps).
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using LiteRT.Runtime.Kernels.Internal.Optimized;

namespace LiteRT.Runtime.Kernels.Ops;

internal static unsafe partial class QuantDepthwise
{
    public static bool PairedSupported => Requantize.IsSupported && Avx512BW.IsSupported;

    /// <summary>Tests: disable the paired kernel (per thread) to compare it with the simpler paths.</summary>
    [ThreadStatic] internal static bool DisablePaired;

    /// <summary>State of the paired kernel, built in <see cref="PreparePaired"/>.</summary>
    public sealed class PairedData
    {
        /// <summary>Filter taps paired along x: lane = (ushort)f[kx] | f[kx + 1] &lt;&lt; 16, [fh, pairs, cp].</summary>
        public int[] Filter = [];
        public nint FilterSource;
        public Requantize.Params[] Quant = [];
        public int[] Bias = [];
        /// <summary>Per-task scratch: ring of paired rows (int32 lanes) followed by one int16 staging row.</summary>
        public int[][] Scratch = [];
        public int[][] Tags = [];
        public bool UInt8;
    }

    private static Vector512<short> PairIdx { [MethodImpl(MethodImplOptions.AggressiveInlining)] get => Vector512.Create(
        (short)0, 32, 1, 33, 2, 34, 3, 35, 4, 36, 5, 37, 6, 38, 7, 39, 8, 40, 9, 41, 10, 42, 11, 43, 12, 44, 13, 45, 14, 46, 15, 47); }

    private static void PreparePaired(TfLiteTensor filter, Data data)
    {
        var pd = data.Paired ??= new PairedData();
        int fh = filter.Dims[1], fw = filter.Dims[2], outC = filter.Dims[3], cp = data.OutCp;
        int pairs = (fw + 1) / 2;
        if (pd.FilterSource != (nint)filter.Data || pd.Filter.Length != fh * pairs * cp || pd.UInt8 != data.UInt8)
        {
            sbyte* f = (sbyte*)filter.Data;
            pd.Filter = new int[fh * pairs * cp];
            for (int y = 0; y < fh; y++)
                for (int pi = 0; pi < pairs; pi++)
                    for (int ch = 0; ch < outC; ch++)
                    {
                        // uint8: w + filter_offset (fits int16); int8: w.
                        int Tap(int kx) => data.UInt8 ? ((byte*)f)[((long)y * fw + kx) * outC + ch] + data.FilterOffset
                                                      : f[((long)y * fw + kx) * outC + ch];
                        int f0 = Tap(2 * pi);
                        int f1 = 2 * pi + 1 < fw ? Tap(2 * pi + 1) : 0;
                        pd.Filter[((long)y * pairs + pi) * cp + ch] = (ushort)(short)f0 | ((ushort)(short)f1 << 16);
                    }
            pd.FilterSource = (nint)filter.Data;
            pd.UInt8 = data.UInt8;
        }
        int blocks = cp / 16;
        pd.Quant = new Requantize.Params[blocks];
        fixed (int* m = data.MultP) fixed (int* ls = data.LsP) fixed (int* rs = data.RsP)
            for (int b = 0; b < blocks; b++)
                pd.Quant[b] = Requantize.Prepare(Vector512.Load(m + b * 16), Vector512.Load(ls + b * 16), Vector512.Load(rs + b * 16));
        if (pd.Bias.Length != cp) pd.Bias = new int[cp];
    }

    private struct PairedArgs
    {
        public sbyte* In, Out;
        public int* Filter, Bias;
        public Requantize.Params* Quant;
        /// <summary>fp32 requantization scales (padded to Cp), null for the exact stage.</summary>
        public float* Scale;
        public int InH, InW, C, Cp, Fh, Pairs, OutH, OutW, Sh, Sw, Dh, Dw, PadH, PadW, InputOffset, OutputOffset, ActMin, ActMax;
        public int Ring, PairW, Cs, RowInts, Tasks, TotalRows;
        /// <summary>Tasks split the 16-channel blocks (every task runs all rows) instead of the rows.</summary>
        public bool ChannelSplit;
        public bool UInt8;
    }

    private struct PairedTask : IRangeTask
    {
        public PairedArgs A;
        public int[][] Scratch, Tags;
        public void Run(long start, long end)
        {
            for (long t = start; t < end; t++)
            {
                int blocks = A.Cp / 16;
                int r0 = 0, r1 = A.TotalRows, b0 = 0, b1 = blocks;
                if (A.ChannelSplit) { b0 = (int)(blocks * t / A.Tasks); b1 = (int)(blocks * (t + 1) / A.Tasks); }
                else { r0 = (int)((long)A.TotalRows * t / A.Tasks); r1 = (int)((long)A.TotalRows * (t + 1) / A.Tasks); }
                fixed (int* s = Scratch[t]) fixed (int* tags = Tags[t])
                    PairedRows(in A, s, tags, r0, r1, b0, b1);
            }
        }
    }

    /// <summary>Runs the paired kernel; false if it does not apply (caller falls back).</summary>
    private static bool EvalPaired(sbyte* inp, sbyte* outp, int* bs, int batches, int inH, int inW, int c, int fh, int fw,
        int outH, int outW, TfLiteDepthwiseConvParams p, TfLitePaddingValues pad, int inputOffset, int outputOffset, Data data,
        CpuBackendContext ctx)
    {
        var pd = data.Paired;
        if (pd == null || DisablePaired) return false;
        int cp = data.OutCp, pairs = (fw + 1) / 2;
        int sh = p.StrideHeight, sw = p.StrideWidth, dh = p.DilationHeightFactor, dw = p.DilationWidthFactor;
        // Pair starts are x = ox·sw + 2·pi·dw; when sw divides 2·dw only every sw-th start is read, so
        // paired rows store just those (compaction factor cs).
        int cs = 2 * dw % sw == 0 ? sw : 1;
        int pairW = ((outW - 1) * sw + 2 * (pairs - 1) * dw) / cs + 1;
        long rowInts = (long)pairW * cp;
        long stageInts = ((long)((pairW - 1) * cs + 1 + dw) * cp + 1) / 2 + 16;
        int ring = (fh - 1) * dh + 1;
        int totalRows = batches * outH;
        int threads = ctx.EffectiveNumThreads;
        long work = (long)totalRows * outW * cp * fh * fw;
        int tasks = threads <= 1 || work < 1 << 16 ? 1 : Math.Min(threads, totalRows);
        bool channelSplit = false;
        if (tasks > 1)
        {
            // Row split: the busiest task runs ceil(rows / T) output rows and also builds the ring - 1 input rows
            // above its first one (building costs about a third of a row's compute). Channel split: every task runs
            // all rows for ceil(blocks / T) of the 16-channel blocks. Pick the smaller critical path.
            int blocksTotal = cp / 16;
            double rowsPer = Math.Ceiling((double)totalRows / threads);
            double rowPath = (rowsPer + (ring - 1) / 3.0) / totalRows;
            double chanPath = Math.Ceiling((double)blocksTotal / threads) / blocksTotal;
            // Only when there are fewer rows than threads: the pointwise convolutions around a depthwise layer split
            // rows, so a channel split makes every core read most of its input from the others' caches (measured at
            // T=4: mobilenet_v2_int8 ~4%, q_mobilenet_v1_u8 ~12% slower than the row split despite its shorter path).
            if (blocksTotal >= 2 && chanPath < rowPath && totalRows < threads)
            {
                channelSplit = true;
                tasks = Math.Min(threads, blocksTotal);
            }
        }
        long need = ring * rowInts + stageInts;
        if (need > int.MaxValue / 2) return false;
        if (pd.Scratch.Length < tasks)
        {
            Array.Resize(ref pd.Scratch, tasks);
            Array.Resize(ref pd.Tags, tasks);
        }
        for (int t = 0; t < tasks; t++)
        {
            if (pd.Scratch[t] == null || pd.Scratch[t].Length < need) pd.Scratch[t] = new int[need];
            if (pd.Tags[t] == null || pd.Tags[t].Length < ring) pd.Tags[t] = new int[ring];
        }
        Array.Clear(pd.Bias);
        if (bs != null) new ReadOnlySpan<int>(bs, c).CopyTo(pd.Bias);
        fixed (int* f = pd.Filter) fixed (int* b = pd.Bias) fixed (Requantize.Params* q = pd.Quant) fixed (float* scale = data.ScaleP)
        {
            var task = new PairedTask
            {
                A = new PairedArgs
                {
                    In = inp, Out = outp, Filter = f, Bias = b, Quant = q, Scale = scale, InH = inH, InW = inW, C = c, Cp = cp, Fh = fh, Pairs = pairs,
                    OutH = outH, OutW = outW, Sh = sh, Sw = sw, Dh = dh, Dw = dw, PadH = pad.Height, PadW = pad.Width,
                    InputOffset = inputOffset, OutputOffset = outputOffset, ActMin = data.ActMin, ActMax = data.ActMax,
                    UInt8 = data.UInt8, Ring = ring, PairW = pairW, Cs = cs, RowInts = (int)rowInts, Tasks = tasks, TotalRows = totalRows,
                    ChannelSplit = channelSplit,
                },
                Scratch = pd.Scratch, Tags = pd.Tags,
            };
            if (tasks == 1) task.Run(0, 1);
            else ctx.ExecuteRanges(tasks, tasks, ref task);
        }
        return true;
    }

    /// <summary>Builds paired row <paramref name="iy"/> (may be outside the image) of batch <paramref name="b"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void BuildPairedRow(in PairedArgs a, int b, int iy, int* dst, short* stage, int ch0, int ch1)
    {
        int cp = a.Cp, c = a.C, dw = a.Dw, pairW = a.PairW, cs = a.Cs;
        int stageW = (pairW - 1) * cs + 1 + dw;
        if ((uint)iy >= (uint)a.InH)
        {
            new Span<int>(dst, pairW * cp).Clear();
            return;
        }
        // One pass: lane (j, ch) = v(x, ch) | v(x + dw, ch) << 16 with x = j·cs − pad, where v = input + offset as
        // int16, zero outside the image and in padded channels (so those taps contribute nothing).
        sbyte* row = a.In + ((long)b * a.InH + iy) * a.InW * c;
        var off = Vector256.Create((short)a.InputOffset);
        bool u8 = a.UInt8;
        int tail = c % 16;
        var tailMask = Vector256.LessThan(Vector256.Create((short)0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Vector256.Create((short)tail));
        for (int xp = 0; xp < pairW; xp++)
        {
            int ix0 = xp * cs - a.PadW, ix1 = ix0 + dw;
            bool in0 = (uint)ix0 < (uint)a.InW, in1 = (uint)ix1 < (uint)a.InW;
            sbyte* s0 = row + (long)ix0 * c, s1 = row + (long)ix1 * c;
            int* d = dst + (long)xp * cp;
            for (int ch = ch0; ch < ch1; ch += 16)
            {
                bool part = ch + 16 > c;
                var lo = in0 ? Widen(s0 + ch, part, c - ch, u8, off, tailMask) : Vector256<short>.Zero;
                var hi = in1 ? Widen(s1 + ch, part, c - ch, u8, off, tailMask) : Vector256<short>.Zero;
                Avx512BW.PermuteVar32x16x2(lo.ToVector512Unsafe(), PairIdx, hi.ToVector512Unsafe()).AsInt32().Store(d + ch);
            }
        }
    }

    /// <summary>16 channels as (x + offset) int16; a partial block loads only its <paramref name="n"/> channels and zeroes the rest.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> Widen(sbyte* src, bool partial, int n, bool u8, Vector256<short> off, Vector256<short> tailMask)
    {
        var raw = partial ? LoadPartial(src, n) : Vector128.Load(src);
        var v = (u8 ? Avx2.ConvertToVector256Int16(raw.AsByte()) : Avx2.ConvertToVector256Int16(raw)) + off;
        return partial ? v & tailMask : v;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<int> Dot2(Vector512<int> acc, Vector512<int> x, Vector512<int> f) =>
        AvxVnni.V512.IsSupported
            ? AvxVnni.V512.MultiplyWideningAndAdd(acc, x.AsInt16(), f.AsInt16())
            : acc + Avx512BW.MultiplyAddAdjacent(x.AsInt16(), f.AsInt16());

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PairedRows(in PairedArgs a, int* scratch, int* tags, int r0, int r1, int b0, int b1)
    {
        int cp = a.Cp, c = a.C, fh = a.Fh, pairs = a.Pairs, outW = a.OutW, outH = a.OutH, ring = a.Ring, rowInts = a.RowInts;
        int sw = a.Sw, dh = a.Dh;
        long pxStride = (long)(sw / a.Cs) * cp, pairStep = 2L * a.Dw / a.Cs * cp;
        short* stage = (short*)(scratch + (long)ring * rowInts);
        for (int i = 0; i < ring; i++) tags[i] = -1;
        int** rows = stackalloc int*[fh];
        var outOff = Vector512.Create(a.OutputOffset);
        var mn = Vector512.Create(a.ActMin);
        var mx = Vector512.Create(a.ActMax);
        var flo = Vector512.Create((float)(a.ActMin - a.OutputOffset));
        var fhi = Vector512.Create((float)(a.ActMax - a.OutputOffset));
        bool fast = a.Scale != null;
        var zp16 = Vector512.Create((short)a.OutputOffset);
        var mnb = Vector512.Create((sbyte)Math.Max(a.ActMin, -128));
        int blocks = cp / 16;
        int tail = c - (blocks - 1) * 16;
        var tailMask = Vector128.LessThan(Vector128.Create((sbyte)0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), Vector128.Create((sbyte)tail));
        int paddedH = (outH - 1) * a.Sh + (fh - 1) * dh + 1;
        for (int r = r0; r < r1; r++)
        {
            int b = r / outH, oy = r % outH;
            for (int ky = 0; ky < fh; ky++)
            {
                int yp = oy * a.Sh + ky * dh;
                int slot = yp % ring;
                int key = b * paddedH + yp;
                int* rp = scratch + (long)slot * rowInts;
                if (tags[slot] != key)
                {
                    BuildPairedRow(in a, b, yp - a.PadH, rp, stage, b0 * 16, b1 * 16);
                    tags[slot] = key;
                }
                rows[ky] = rp;
            }
            sbyte* orow = a.Out + (long)r * outW * c;
            for (int blk = b0; blk < b1; blk++)
            {
                int c0 = blk * 16;
                var bias = Vector512.Load(a.Bias + c0);
                ref readonly var q = ref a.Quant[blk];
                var sc = fast ? Vector512.Load(a.Scale + c0) : default;
                int* fb = a.Filter + c0;
                bool partial = blk == blocks - 1 && tail < 16;
                int ox = 0;
                // Eight outputs per step: eight independent vpdpwssd chains (four left the multiply loop latency-bound).
                for (; ox <= outW - 8 && !partial; ox += 8)
                {
                    Vector512<int> acc0 = default, acc1 = default, acc2 = default, acc3 = default;
                    Vector512<int> acc4 = default, acc5 = default, acc6 = default, acc7 = default;
                    long xo = ox * pxStride + c0;
                    for (int ky = 0; ky < fh; ky++)
                    {
                        int* rp = rows[ky] + xo;
                        int* fp = fb + (long)ky * pairs * cp;
                        for (int pi = 0; pi < pairs; pi++)
                        {
                            var fv = Vector512.Load(fp);
                            acc0 = Dot2(acc0, Vector512.Load(rp), fv);
                            acc1 = Dot2(acc1, Vector512.Load(rp + pxStride), fv);
                            acc2 = Dot2(acc2, Vector512.Load(rp + 2 * pxStride), fv);
                            acc3 = Dot2(acc3, Vector512.Load(rp + 3 * pxStride), fv);
                            acc4 = Dot2(acc4, Vector512.Load(rp + 4 * pxStride), fv);
                            acc5 = Dot2(acc5, Vector512.Load(rp + 5 * pxStride), fv);
                            acc6 = Dot2(acc6, Vector512.Load(rp + 6 * pxStride), fv);
                            acc7 = Dot2(acc7, Vector512.Load(rp + 7 * pxStride), fv);
                            rp += pairStep;
                            fp += cp;
                        }
                    }
                    sbyte* o = orow + (long)ox * c + c0;
                    if (fast && !a.UInt8)
                    {
                        Requantize.StoreFp32x4(acc0, acc1, acc2, acc3, bias, sc, fhi, zp16, mnb, o, o + c, o + 2 * c, o + 3 * c);
                        Requantize.StoreFp32x4(acc4, acc5, acc6, acc7, bias, sc, fhi, zp16, mnb, o + 4 * c, o + 5 * c, o + 6 * c, o + 7 * c);
                    }
                    else
                    {
                        StoreQ(o, Req(acc0, bias, in q, fast, sc, flo, fhi, outOff, mn, mx));
                        StoreQ(o + c, Req(acc1, bias, in q, fast, sc, flo, fhi, outOff, mn, mx));
                        StoreQ(o + 2 * c, Req(acc2, bias, in q, fast, sc, flo, fhi, outOff, mn, mx));
                        StoreQ(o + 3 * c, Req(acc3, bias, in q, fast, sc, flo, fhi, outOff, mn, mx));
                        StoreQ(o + 4 * c, Req(acc4, bias, in q, fast, sc, flo, fhi, outOff, mn, mx));
                        StoreQ(o + 5 * c, Req(acc5, bias, in q, fast, sc, flo, fhi, outOff, mn, mx));
                        StoreQ(o + 6 * c, Req(acc6, bias, in q, fast, sc, flo, fhi, outOff, mn, mx));
                        StoreQ(o + 7 * c, Req(acc7, bias, in q, fast, sc, flo, fhi, outOff, mn, mx));
                    }
                }
                for (; ox <= outW - 4; ox += 4)
                {
                    Vector512<int> acc0 = default, acc1 = default, acc2 = default, acc3 = default;
                    long xo = ox * pxStride + c0;
                    for (int ky = 0; ky < fh; ky++)
                    {
                        int* rp = rows[ky] + xo;
                        int* fp = fb + (long)ky * pairs * cp;
                        for (int pi = 0; pi < pairs; pi++)
                        {
                            var fv = Vector512.Load(fp);
                            acc0 = Dot2(acc0, Vector512.Load(rp), fv);
                            acc1 = Dot2(acc1, Vector512.Load(rp + pxStride), fv);
                            acc2 = Dot2(acc2, Vector512.Load(rp + 2 * pxStride), fv);
                            acc3 = Dot2(acc3, Vector512.Load(rp + 3 * pxStride), fv);
                            rp += pairStep;
                            fp += cp;
                        }
                    }
                    sbyte* o = orow + (long)ox * c + c0;
                    if (!partial && fast && !a.UInt8)
                        Requantize.StoreFp32x4(acc0, acc1, acc2, acc3, bias, sc, fhi, zp16, mnb, o, o + c, o + 2 * c, o + 3 * c);
                    else if (!partial)
                    {
                        StoreQ(o, Req(acc0, bias, in q, fast, sc, flo, fhi, outOff, mn, mx));
                        StoreQ(o + c, Req(acc1, bias, in q, fast, sc, flo, fhi, outOff, mn, mx));
                        StoreQ(o + 2 * c, Req(acc2, bias, in q, fast, sc, flo, fhi, outOff, mn, mx));
                        StoreQ(o + 3 * c, Req(acc3, bias, in q, fast, sc, flo, fhi, outOff, mn, mx));
                    }
                    else
                    {
                        StoreMasked(o, Req(acc0, bias, in q, fast, sc, flo, fhi, outOff, mn, mx), tailMask);
                        StoreMasked(o + c, Req(acc1, bias, in q, fast, sc, flo, fhi, outOff, mn, mx), tailMask);
                        StoreMasked(o + 2 * c, Req(acc2, bias, in q, fast, sc, flo, fhi, outOff, mn, mx), tailMask);
                        StoreMasked(o + 3 * c, Req(acc3, bias, in q, fast, sc, flo, fhi, outOff, mn, mx), tailMask);
                    }
                }
                // Remainder: two or three outputs together, or one output as two chains (even / odd filter rows), so
                // small images (3 x 3, 6 x 6) are not bound by one dependent chain of vpdpwssd. Integer sums: the
                // grouping does not change the result.
                int rem = outW - ox;
                if (rem == 3)
                {
                    Vector512<int> acc0 = default, acc1 = default, acc2 = default;
                    long xo = ox * pxStride + c0;
                    for (int ky = 0; ky < fh; ky++)
                    {
                        int* rp = rows[ky] + xo;
                        int* fp = fb + (long)ky * pairs * cp;
                        for (int pi = 0; pi < pairs; pi++, rp += pairStep, fp += cp)
                        {
                            var fv = Vector512.Load(fp);
                            acc0 = Dot2(acc0, Vector512.Load(rp), fv);
                            acc1 = Dot2(acc1, Vector512.Load(rp + pxStride), fv);
                            acc2 = Dot2(acc2, Vector512.Load(rp + 2 * pxStride), fv);
                        }
                    }
                    sbyte* o = orow + (long)ox * c + c0;
                    if (!partial)
                    {
                        StoreQ(o, Req(acc0, bias, in q, fast, sc, flo, fhi, outOff, mn, mx));
                        StoreQ(o + c, Req(acc1, bias, in q, fast, sc, flo, fhi, outOff, mn, mx));
                        StoreQ(o + 2 * c, Req(acc2, bias, in q, fast, sc, flo, fhi, outOff, mn, mx));
                    }
                    else
                    {
                        StoreMasked(o, Req(acc0, bias, in q, fast, sc, flo, fhi, outOff, mn, mx), tailMask);
                        StoreMasked(o + c, Req(acc1, bias, in q, fast, sc, flo, fhi, outOff, mn, mx), tailMask);
                        StoreMasked(o + 2 * c, Req(acc2, bias, in q, fast, sc, flo, fhi, outOff, mn, mx), tailMask);
                    }
                }
                else if (rem == 2)
                {
                    Vector512<int> acc0 = default, acc1 = default;
                    long xo = ox * pxStride + c0;
                    for (int ky = 0; ky < fh; ky++)
                    {
                        int* rp = rows[ky] + xo;
                        int* fp = fb + (long)ky * pairs * cp;
                        for (int pi = 0; pi < pairs; pi++, rp += pairStep, fp += cp)
                        {
                            var fv = Vector512.Load(fp);
                            acc0 = Dot2(acc0, Vector512.Load(rp), fv);
                            acc1 = Dot2(acc1, Vector512.Load(rp + pxStride), fv);
                        }
                    }
                    sbyte* o = orow + (long)ox * c + c0;
                    if (!partial)
                    {
                        StoreQ(o, Req(acc0, bias, in q, fast, sc, flo, fhi, outOff, mn, mx));
                        StoreQ(o + c, Req(acc1, bias, in q, fast, sc, flo, fhi, outOff, mn, mx));
                    }
                    else
                    {
                        StoreMasked(o, Req(acc0, bias, in q, fast, sc, flo, fhi, outOff, mn, mx), tailMask);
                        StoreMasked(o + c, Req(acc1, bias, in q, fast, sc, flo, fhi, outOff, mn, mx), tailMask);
                    }
                }
                else if (rem == 1)
                {
                    Vector512<int> accE = default, accO = default;
                    long xo = ox * pxStride + c0;
                    for (int ky = 0; ky < fh; ky++)
                    {
                        int* rp = rows[ky] + xo;
                        int* fp = fb + (long)ky * pairs * cp;
                        if ((ky & 1) == 0)
                            for (int pi = 0; pi < pairs; pi++, rp += pairStep, fp += cp) accE = Dot2(accE, Vector512.Load(rp), Vector512.Load(fp));
                        else
                            for (int pi = 0; pi < pairs; pi++, rp += pairStep, fp += cp) accO = Dot2(accO, Vector512.Load(rp), Vector512.Load(fp));
                    }
                    sbyte* o = orow + (long)ox * c + c0;
                    var v = Req(accE + accO, bias, in q, fast, sc, flo, fhi, outOff, mn, mx);
                    if (!partial) StoreQ(o, v);
                    else StoreMasked(o, v, tailMask);
                }
            }
        }
    }

    /// <summary>fp32 (<paramref name="fast"/>) or exact requantization of 16 accumulators.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<int> Req(Vector512<int> acc, Vector512<int> bias, in Requantize.Params q, bool fast, Vector512<float> scale,
        Vector512<float> lo, Vector512<float> hi, Vector512<int> off, Vector512<int> mn, Vector512<int> mx) =>
        fast ? Requantize.StageFp32(acc, bias, scale, lo, hi, off) : Requantize.Stage(acc, bias, in q, off, mn, mx);

    /// <summary>Stores 16 requantized lanes (already clamped to the int8 / uint8 range) as bytes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreQ(sbyte* p, Vector512<int> v) => Avx512F.ConvertToVector128SByte(v).Store(p);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreMasked(sbyte* p, Vector512<int> v, Vector128<sbyte> mask)
    {
        if (Avx512BW.VL.IsSupported) Avx512BW.VL.MaskStore(p, mask, Avx512F.ConvertToVector128SByte(v));
        else
        {
            var t = Avx512F.ConvertToVector128SByte(v);
            for (int i = 0; i < 16; i++) if (mask.GetElement(i) != 0) p[i] = t.GetElement(i);
        }
    }
}
