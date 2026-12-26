// Optimized int8 DEPTHWISE_CONV_2D (depth multiplier 1, AVX-512BW): computes exactly the int32
// accumulators of reference_integer_ops::DepthwiseConvPerChannel (tflite/kernels/internal/reference/
// integer_ops/depthwise_conv.h) and requantizes them with MultiplyByQuantizedMultiplier, so outputs
// are bit-exact with the reference kernel.
//
// Port note: upstream's optimized int8 depthwise (optimized/integer_ops/depthwise_conv*.h) is a
// family of NEON / SSE micro-kernels. This port instead keeps, per worker, a small ring of padded
// input rows holding x as int16 with horizontally adjacent taps already paired in each int32 lane, so
// one vpdpwssd / vpmaddwd computes two taps for 16 channels. The input offset is folded into the bias
// (offset · Σw) and the padding holds the input zero point, so image borders need no special casing
// (x + offset = 0 there contributes nothing, exactly like the reference kernel skipping out-of-image
// taps). On AVX512-VNNI CPUs without AVX-VNNI (.NET has no vpdpwssd zmm there) a native row kernel
// (VnniInt8.RunDepthwise, tools/vnni/gen_vnni.py) accumulates each output row and managed code
// requantizes it.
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
    /// <summary>A/B hook: row split as one task per thread (the static split) instead of one task per output row.</summary>
    [ThreadStatic] internal static bool DisableRowTasks;

    /// <summary>Tests: run the managed accumulation loops instead of the native vpdpwssd row kernel (per thread).</summary>
    [ThreadStatic] internal static bool DisableNativeRows;

    /// <summary>State of the paired kernel, built in <see cref="PreparePaired"/>.</summary>
    public sealed class PairedData
    {
        /// <summary>Filter taps paired along x: lane = (ushort)f[kx] | f[kx + 1] &lt;&lt; 16, [fh, pairs, cp].</summary>
        public int[] Filter = [];
        /// <summary><see cref="Filter"/> copied to a 64-byte aligned position (<see cref="FilterOff"/>) of a pinned array: the
        /// kernels load whole cache lines.</summary>
        public int[] FilterAligned = [];
        public int FilterOff;
        public nint FilterSource;
        public Requantize.Params[] Quant = [];
        public int[] Bias = [];
        /// <summary>Sum of each channel's filter taps (the int16 values in <see cref="Filter"/>), for folding the input offset into the bias.</summary>
        public int[] WSum = [];
        /// <summary>Per-task scratch: ring of paired rows (int32 lanes), one row of accumulators (outW x 16), the padding row.</summary>
        public int[][] Scratch = [];
        public int[][] Tags = [];
        public bool UInt8;
    }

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
            pd.WSum = new int[cp];
            for (long i = 0; i < pd.Filter.Length; i++)
            {
                int v = pd.Filter[i];
                pd.WSum[i % cp] += (short)v + (v >> 16);
            }
            pd.FilterAligned = GC.AllocateArray<int>(pd.Filter.Length + 16, pinned: true);
            fixed (int* fa = pd.FilterAligned) pd.FilterOff = (int)((64 - ((nint)fa & 63)) & 63) / 4;
            pd.Filter.CopyTo(pd.FilterAligned, pd.FilterOff);
            pd.FilterSource = (nint)filter.Data;
            pd.UInt8 = data.UInt8;
        }
        int blocks = cp / 16;
        pd.Quant = new Requantize.Params[blocks];
        fixed (int* m = data.MultP) fixed (int* ls = data.LsP) fixed (int* rs = data.RsP)
            for (int b = 0; b < blocks; b++)
            {
                pd.Quant[b] = Requantize.Prepare(Vector512.Load(m + b * 16), Vector512.Load(ls + b * 16), Vector512.Load(rs + b * 16));
                if (data.NeonChannels > b * 16)
                {
                    // optimized_ops::Quantize's NEON channels round both stages half up: drop the half-away correction
                    // (see Requantize.Params) on those lanes. Even / odd channels are the even / odd 64-bit lanes.
                    int n = data.NeonChannels - b * 16;
                    var lane = Vector512.Create(0L, 1, 2, 3, 4, 5, 6, 7) * 2;
                    var keepE = Vector512.GreaterThanOrEqual(lane, Vector512.Create((long)n));
                    var keepO = Vector512.GreaterThanOrEqual(lane + Vector512<long>.One, Vector512.Create((long)n));
                    pd.Quant[b].NegEven &= keepE;
                    pd.Quant[b].NegOdd &= keepO;
                }
            }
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
                // 64-byte aligned rows (Scratch has 16 spare ints): zmm loads of a paired row never split cache lines.
                fixed (int* s = Scratch[t]) fixed (int* tags = Tags[t])
                {
                    ResetTags(tags, A.Ring);
                    PairedRows(in A, (int*)(((nint)s + 63) & ~(nint)63), tags, r0, r1, b0, b1);
                }
            }
        }
    }

    /// <summary>
    /// Row split across threads: one output row per pool task. Each participant runs its static share of rows in order
    /// (its ring of paired input rows carries over from row to row, as with one range per thread) and then takes single
    /// rows from the back of the other shares, so cores running at different speeds (shared physical cores in a VM)
    /// finish together. The ring is keyed by input row, so any row order reuses what it holds.
    /// </summary>
    private struct PairedRowTask : IParticipantRangeTask
    {
        public PairedArgs A;
        public int[][] Scratch, Tags;
        public void Run(int participant, long start, long end)
        {
            fixed (int* s = Scratch[participant]) fixed (int* tags = Tags[participant])
                PairedRows(in A, (int*)(((nint)s + 63) & ~(nint)63), tags, (int)start, (int)end, 0, A.Cp / 16);
        }
    }

    /// <summary>Empties a ring (tags[0..ring)) and marks its padding row (tags[ring]) unbuilt.</summary>
    private static void ResetTags(int* tags, int ring)
    {
        for (int i = 0; i <= ring; i++) tags[i] = -1;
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
        long accInts = (long)outW * 16; // native row kernel's accumulators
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
        long need = ring * rowInts + accInts + rowInts + 16; // ring, accumulators, padding row
        if (need > int.MaxValue / 2) return false;
        // Row split: one ring per participant; channel split / one task: one per task.
        bool rowTasks = tasks > 1 && !channelSplit && !DisableRowTasks;
        int buffers = rowTasks ? threads : tasks;
        if (pd.Scratch.Length < buffers)
        {
            Array.Resize(ref pd.Scratch, buffers);
            Array.Resize(ref pd.Tags, buffers);
        }
        for (int t = 0; t < buffers; t++)
        {
            if (pd.Scratch[t] == null || pd.Scratch[t].Length < need) pd.Scratch[t] = new int[need];
            if (pd.Tags[t] == null || pd.Tags[t].Length < ring + 1) pd.Tags[t] = new int[ring + 1];
        }
        // Rows hold the raw input (out-of-image taps = the input zero point, so x + offset = 0 there) and the bias
        // absorbs offset · Σw: Σ (x + offset)·w = Σ x·w + offset·Σ w exactly (int32 wrap-around is associative).
        fixed (int* pb = pd.Bias) fixed (int* ws = pd.WSum)
        {
            var vOff = Vector512.Create(inputOffset);
            int ch = 0;
            for (; ch + 16 <= c; ch += 16)
                (vOff * Vector512.Load(ws + ch) + (bs != null ? Vector512.Load(bs + ch) : Vector512<int>.Zero)).Store(pb + ch);
            for (; ch < cp; ch++) pb[ch] = (bs != null && ch < c ? bs[ch] : 0) + inputOffset * ws[ch];
        }
        fixed (int* fa = pd.FilterAligned) fixed (int* b = pd.Bias) fixed (Requantize.Params* q = pd.Quant) fixed (float* scale = data.ScaleP)
        {
            var task = new PairedTask
            {
                A = new PairedArgs
                {
                    In = inp, Out = outp, Filter = fa + pd.FilterOff, Bias = b, Quant = q, Scale = scale, InH = inH, InW = inW, C = c, Cp = cp, Fh = fh, Pairs = pairs,
                    OutH = outH, OutW = outW, Sh = sh, Sw = sw, Dh = dh, Dw = dw, PadH = pad.Height, PadW = pad.Width,
                    InputOffset = inputOffset, OutputOffset = outputOffset, ActMin = data.ActMin, ActMax = data.ActMax,
                    UInt8 = data.UInt8, Ring = ring, PairW = pairW, Cs = cs, RowInts = (int)rowInts, Tasks = tasks, TotalRows = totalRows,
                    ChannelSplit = channelSplit,
                },
                Scratch = pd.Scratch, Tags = pd.Tags,
            };
            if (tasks == 1) task.Run(0, 1);
            else if (rowTasks)
            {
                for (int t = 0; t < threads; t++)
                    fixed (int* tags = pd.Tags[t]) ResetTags(tags, ring);
                var rowTask = new PairedRowTask { A = task.A, Scratch = pd.Scratch, Tags = pd.Tags };
                ctx.ExecuteParticipantRanges(totalRows, totalRows, ref rowTask);
            }
            else ctx.ExecuteRanges(tasks, tasks, ref task);
        }
        return true;
    }

    /// <summary>Builds paired row <paramref name="iy"/> (may be outside the image) of batch <paramref name="b"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void BuildPairedRow(in PairedArgs a, int b, int iy, int* dst, int ch0, int ch1)
    {
        int cp = a.Cp, c = a.C, dw = a.Dw, pairW = a.PairW, cs = a.Cs, inW = a.InW, padW = a.PadW;
        // Lane (j, ch) = v(x, ch) | v(x + dw, ch) << 16 with x = j·cs − pad, where v = the input as int16 and the input
        // zero point outside the image (its x + offset is 0; the offset is folded into the bias).
        short zp = (short)-a.InputOffset;
        if ((uint)iy >= (uint)a.InH)
        {
            for (int xp = 0; xp < pairW; xp++) new Span<int>(dst + (long)xp * cp + ch0, ch1 - ch0).Fill((ushort)zp | (ushort)zp << 16);
            return;
        }
        sbyte* row = a.In + ((long)b * a.InH + iy) * inW * c;
        bool u8 = a.UInt8, reuse = cs == dw;
        int cFull = Math.Min(ch1, c & ~15);
        int ch = ch0;
        // 32 channels: vpmovsxbw zmm, qwords reordered so that vpunpck{l,h}wd (in-lane) yield channels 0-15 / 16-31.
        var q32 = Vector512.Create(0L, 4, 1, 5, 2, 6, 3, 7);
        var zp32 = Vector512.Create(zp);
        for (; ch + 32 <= cFull; ch += 32)
        {
            sbyte* s = row + ch;
            int* d = dst + ch;
            int ix = -padW;
            var cur = Load32(s, ix, inW, c, u8, q32, zp32);
            for (int xp = 0; xp < pairW; xp++, d += cp)
            {
                ix = xp * cs - padW;
                if (!reuse) cur = Load32(s, ix, inW, c, u8, q32, zp32);
                var nxt = Load32(s, ix + dw, inW, c, u8, q32, zp32);
                Avx512BW.UnpackLow(cur, nxt).AsInt32().Store(d);
                Avx512BW.UnpackHigh(cur, nxt).AsInt32().Store(d + 16);
                cur = nxt;
            }
        }
        var zp16 = Vector256.Create(zp);
        for (; ch < ch1; ch += 16)
        {
            sbyte* s = row + ch;
            int* d = dst + ch;
            bool part = ch + 16 > c;
            int n = c - ch;
            int ix = -padW;
            var cur = Load16(s, ix, inW, c, u8, part, n, zp16);
            for (int xp = 0; xp < pairW; xp++, d += cp)
            {
                ix = xp * cs - padW;
                if (!reuse) cur = Load16(s, ix, inW, c, u8, part, n, zp16);
                var nxt = Load16(s, ix + dw, inW, c, u8, part, n, zp16);
                Avx2.UnpackLow(cur, nxt).AsInt32().Store(d);
                Avx2.UnpackHigh(cur, nxt).AsInt32().Store(d + 8);
                cur = nxt;
            }
        }
    }

    /// <summary>32 channels of pixel <paramref name="ix"/> as int16 (zero point outside the image), qwords in <paramref name="q"/> order.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<short> Load32(sbyte* s, int ix, int inW, int c, bool u8, Vector512<long> q, Vector512<short> zp)
    {
        if ((uint)ix >= (uint)inW) return zp;
        var raw = Vector256.Load(s + (long)ix * c);
        var v = u8 ? Avx512BW.ConvertToVector512Int16(raw.AsByte()) : Avx512BW.ConvertToVector512Int16(raw);
        return Avx512F.PermuteVar8x64(v.AsInt64(), q).AsInt16();
    }

    /// <summary>16 channels of pixel <paramref name="ix"/> as int16, qwords ordered 0, 2, 1, 3; a partial block loads only its <paramref name="n"/> channels.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> Load16(sbyte* s, int ix, int inW, int c, bool u8, bool partial, int n, Vector256<short> zp)
    {
        if ((uint)ix >= (uint)inW) return zp;
        sbyte* p = s + (long)ix * c;
        var raw = partial ? LoadPartial(p, n) : Vector128.Load(p);
        var v = u8 ? Avx2.ConvertToVector256Int16(raw.AsByte()) : Avx2.ConvertToVector256Int16(raw);
        return Avx2.Permute4x64(v.AsInt64(), 0b11_01_10_00).AsInt16();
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
        int* accRow = scratch + (long)ring * rowInts;
        // AVX512-VNNI without AVX-VNNI (no managed vpdpwssd zmm): the native row kernel accumulates, managed code requantizes.
        bool native = VnniInt8.IsSupported && !AvxVnni.V512.IsSupported && !DisableNativeRows;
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
        // Rows above / below the image all read one padding row, built on first use (tags[ring] = 1 once built; the
        // caller resets the tags).
        int* padRow = accRow + (long)outW * 16;
        for (int r = r0; r < r1; r++)
        {
            int b = r / outH, oy = r % outH;
            for (int ky = 0; ky < fh; ky++)
            {
                int yp = oy * a.Sh + ky * dh;
                if ((uint)(yp - a.PadH) >= (uint)a.InH)
                {
                    if (tags[ring] != 1) BuildPairedRow(in a, b, -1, padRow, b0 * 16, b1 * 16);
                    tags[ring] = 1;
                    rows[ky] = padRow;
                    continue;
                }
                int slot = yp % ring;
                int key = b * paddedH + yp;
                int* rp = scratch + (long)slot * rowInts;
                if (tags[slot] != key)
                {
                    BuildPairedRow(in a, b, yp - a.PadH, rp, b0 * 16, b1 * 16);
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
                if (native)
                {
                    var da = new VnniInt8.DwArgs
                    {
                        Rows = rows, Filter = fb, Fh = fh, Pairs = pairs, PxStride = pxStride * 4, PairStep = pairStep * 4,
                        FilterStep = cp * 4L, N = outW, Acc = accRow, X0 = c0 * 4L,
                    };
                    VnniInt8.RunDepthwise(&da);
                    sbyte* o = orow + c0;
                    if (!partial && fast && !a.UInt8)
                        for (; ox + 4 <= outW; ox += 4, o += 4 * c)
                        {
                            int* ac = accRow + ox * 16;
                            Requantize.StoreFp32x4(Vector512.Load(ac), Vector512.Load(ac + 16), Vector512.Load(ac + 32), Vector512.Load(ac + 48),
                                bias, sc, fhi, zp16, mnb, o, o + c, o + 2 * c, o + 3 * c);
                        }
                    for (; ox < outW; ox++, o += c)
                    {
                        var v = Req(Vector512.Load(accRow + ox * 16), bias, in q, fast, sc, flo, fhi, outOff, mn, mx);
                        if (!partial) StoreQ(o, v);
                        else StoreMasked(o, v, tailMask);
                    }
                    continue;
                }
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
