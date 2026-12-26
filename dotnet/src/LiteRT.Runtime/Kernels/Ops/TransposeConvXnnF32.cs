// Float TRANSPOSE_CONV as the XNNPACK delegate runs it (default mode): XNNPACK src/operators/deconvolution-nhwc.c
// (xnn_create_deconvolution2d_nhwc_f32: the f32 IGEMM config, nr2 when nr exceeds the output channels; is_subconv2d)
// and src/indirection.c (xnn_indirection_init_subconv2d / xnn_indirection_init_deconv2d: the tap order and the zero
// buffer for taps outside the input).
// Port note: XNNPACK walks an indirection buffer of input pointers; the port copies the same taps (zeros for the zero
// buffer) into rows of an im2col matrix and runs the XNNPACK-order GEMM (Gemm, XnnGemmKind.Convolution, the chain
// starting at the bias), which computes the IGEMM's per-output sequence: bias, then every tap in order × input channels.
// With few output channels the GEMM runs transposed (output channels × pixels, see XnnF32Phase.Transposed): the same
// chains, with the bias as a leading k term 1 · bias after a -0 start.
using System.Runtime.Intrinsics.X86;
using LiteRT.Runtime.Kernels.Internal.Optimized;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe partial class TransposeConvKernel
{
    /// <summary>One group of output pixels sharing a tap list: rows Oy0, Oy0 + Sy, ... (My of them), columns likewise.</summary>
    private sealed class XnnF32Phase : IDisposable
    {
        public int Oy0, Ox0, My, Mx, Sy, Sx;
        /// <summary>Taps (ky, kx) in XNNPACK's order: ky ascending, then kx ascending.</summary>
        public int[] Ky = [], Kx = [];
        /// <summary>Input row / column of tap t at phase row j / column i: Qy[t] + j, Qx[t] + i (subconvolutions, and
        /// stride 1); <see cref="Generic"/>: the strided deconvolution path, which tests divisibility per pixel.</summary>
        public int[] Qy = [], Qx = [];
        public bool Generic;
        /// <summary>Transposed and not <see cref="Generic"/>: each packed k-row of a block of pixels in one phase row is a
        /// contiguous slice of the planar input (tap t, channel ic: row Qy[t] + j, columns Qx[t] + i...).</summary>
        public bool Planar;
        public int BlocksPerRow;
        /// <summary>Pixels per chunk of im2col rows, and the phase's chunk count (per batch image).</summary>
        public int Rows;
        public long Chunks;
        public readonly PackedMatrix W = new();
        /// <summary>Few output channels: C^T = W' · A^T with W' = [bias | sub-kernel] rows ([out_c, 1 + taps · ic]) and A^T
        /// the im2col rows (1, taps...) packed per chunk, the chains starting at -0 (-0 + 1 · bias = bias, also flushed
        /// under DAZ), so each output gets the IGEMM's chain bias, tap 0 ic 0, ... A narrow GEMM over the output channels
        /// would use a fraction of every vector. Not when XNNPACK picks its nr2 4x2c4 kernel (SSE, fewer than 8 output
        /// channels), whose lane-split sums need the direct orientation.</summary>
        public bool Transposed;
        public ScratchBuffer Wt;
        public void Dispose() { W.Dispose(); Wt.Free(); }
    }

    private sealed class XnnF32Plan : IDisposable
    {
        public XnnF32Phase[] Phases = [];
        public nint Source;
        public int Fh, Fw, InC, InH, InW, OutC, OutH, OutW, Sh, Sw, PadH, PadW;
        public ScratchBuffer A, C, NegZero, Planar;
        /// <summary>Margins of the zero-padded planar input copy ([batch, ic, y, x]) that the transposed phases read their
        /// packed rows from: the taps' reach outside the image.</summary>
        public int PT, PB, PL, PR;
        public bool AnyPlanar;
        public nint BiasSource;
        public PackedMatrix[] SlotPacks = [];
        /// <summary>The (phase, chunk) items of one batch image in the order the tasks split them (see BuildOrder).</summary>
        public int[] OrderPhase = [], OrderChunk = [];

        public bool Matches(float* w, int fh, int fw, int inC, int inH, int inW, int outC, int outH, int outW, int sh, int sw,
            int padH, int padW) =>
            Source == (nint)w && Fh == fh && Fw == fw && InC == inC && InH == inH && InW == inW && OutC == outC && OutH == outH
            && OutW == outW && Sh == sh && Sw == sw && PadH == padH && PadW == padW;

        public void Dispose()
        {
            foreach (var p in Phases) p.Dispose();
            Phases = [];
            foreach (var p in SlotPacks) p.Dispose();
            SlotPacks = [];
            A.Free();
            C.Free();
            NegZero.Free();
            Planar.Free();
        }
    }

    /// <summary>
    /// XNNPACK's f32 deconvolution for other ops the delegate lowers to xnn_define_deconvolution_2d (MediaPipe's
    /// Convolution2DTransposeBias): no activation, the given top / left padding.
    /// </summary>
    internal sealed class XnnF32Deconvolution : IDisposable
    {
        private readonly OpData _d = new();
        private readonly TfLiteTransposeConvParams _p = new();

        public void Run(TfLiteContext c, float* input, float* weights, float* bias, float* output, int batches, int inH, int inW,
            int inC, int outH, int outW, int outC, int fh, int fw, int strideH, int strideW, int padTop, int padLeft)
        {
            _d.Padding = new TfLitePaddingValues { Height = padTop, Width = padLeft };
            _p.StrideHeight = strideH;
            _p.StrideWidth = strideW;
            TransposeConvXnnF32(c, _d, input, weights, bias, output, batches, inH, inW, inC, outH, outW, outC, fh, fw, _p,
                float.NegativeInfinity, float.PositiveInfinity);
        }

        public void Dispose() => _d.Dispose();
    }

    private static XnnF32Plan PlanXnnF32(OpData d, float* w, float* bias, int inH, int inW, int inC, int outH, int outW, int outC,
        int fh, int fw, TfLiteTransposeConvParams p)
    {
        int sh = p.StrideHeight, sw = p.StrideWidth, padH = d.Padding.Height, padW = d.Padding.Width;
        var plan = d.XnnF32 ??= new XnnF32Plan();
        if (plan.Matches(w, fh, fw, inC, inH, inW, outC, outH, outW, sh, sw, padH, padW) && plan.BiasSource == (nint)bias) return plan;
        bool transposed = outC <= 16 && !(Sse.IsSupported && !Avx.IsSupported && outC < 8);
        foreach (var ph in plan.Phases) ph.Dispose();
        var phases = new List<XnnF32Phase>();
        // is_subconv2d: a stride above 1, neither stride above the kernel.
        bool subconv = Math.Max(sh, sw) > 1 && sw <= fw && sh <= fh;
        int py0 = subconv ? sh : 1, px0 = subconv ? sw : 1;
        for (int py = 0; py < py0; py++)
            for (int px = 0; px < px0; px++)
            {
                var ph = new XnnF32Phase { Sy = py0, Sx = px0 };
                // Output rows whose (oy + pad) mod stride is py take the sub-kernel ky = py, py + sh, ...
                ph.Oy0 = subconv ? ((py - padH % sh) % sh + sh) % sh : 0;
                ph.Ox0 = subconv ? ((px - padW % sw) % sw + sw) % sw : 0;
                ph.My = ph.Oy0 < outH ? (outH - ph.Oy0 + py0 - 1) / py0 : 0;
                ph.Mx = ph.Ox0 < outW ? (outW - ph.Ox0 + px0 - 1) / px0 : 0;
                if (ph.My == 0 || ph.Mx == 0) { ph.Dispose(); continue; }
                var ky = new List<int>();
                var kx = new List<int>();
                for (int y = subconv ? py : 0; y < fh; y += subconv ? sh : 1)
                    for (int x = subconv ? px : 0; x < fw; x += subconv ? sw : 1) { ky.Add(y); kx.Add(x); }
                ph.Ky = ky.ToArray();
                ph.Kx = kx.ToArray();
                ph.Generic = !subconv && (sh > 1 || sw > 1);
                ph.Qy = new int[ph.Ky.Length];
                ph.Qx = new int[ph.Ky.Length];
                for (int t = 0; t < ph.Ky.Length; t++)
                {
                    // Subconvolution: (Oy0 + pad - ky) is a multiple of the stride and the phase rows step by it.
                    ph.Qy[t] = (ph.Oy0 + padH - ph.Ky[t]) / sh;
                    ph.Qx[t] = (ph.Ox0 + padW - ph.Kx[t]) / sw;
                }
                int taps = ph.Ky.Length, k = taps * inC;
                // Sub-kernel rows [oc, (tap, ic)] from the OHWI filter.
                var rows = new float[(long)outC * Math.Max(k, 1)];
                fixed (float* r = rows)
                {
                    for (int oc = 0; oc < outC; oc++)
                        for (int t = 0; t < taps; t++)
                            new ReadOnlySpan<float>(w + (((long)oc * fh + ph.Ky[t]) * fw + ph.Kx[t]) * inC, inC)
                                .CopyTo(new Span<float>(r + (long)oc * k + (long)t * inC, inC));
                    ph.W.PackRowMajorNK(r, outC, k, k, XnnGemmKind.Convolution, inC);
                    ph.Transposed = transposed;
                    if (transposed)
                    {
                        float* wt = ph.Wt.Get<float>((long)outC * (k + 1));
                        for (int oc = 0; oc < outC; oc++)
                        {
                            wt[(long)oc * (k + 1)] = bias != null ? bias[oc] : 0f; // XNNPACK packs +0 without a bias
                            new ReadOnlySpan<float>(r + (long)oc * k, k).CopyTo(new Span<float>(wt + (long)oc * (k + 1) + 1, k));
                        }
                    }
                }
                phases.Add(ph);
            }
        plan.Phases = phases.ToArray();
        plan.OrderPhase = plan.OrderChunk = [];
        plan.PT = plan.PB = plan.PL = plan.PR = 0;
        plan.AnyPlanar = false;
        foreach (var ph in plan.Phases)
        {
            ph.Planar = ph.Transposed && !ph.Generic && Avx.IsSupported;
            if (!ph.Planar) continue;
            plan.AnyPlanar = true;
            foreach (int q in ph.Qy) { plan.PT = Math.Max(plan.PT, -q); plan.PB = Math.Max(plan.PB, q + ph.My - inH); }
            foreach (int q in ph.Qx) { plan.PL = Math.Max(plan.PL, -q); plan.PR = Math.Max(plan.PR, q + ph.Mx - inW); }
        }
        plan.Source = (nint)w;
        plan.BiasSource = (nint)bias;
        plan.Fh = fh; plan.Fw = fw; plan.InC = inC; plan.InH = inH; plan.InW = inW; plan.OutC = outC; plan.OutH = outH;
        plan.OutW = outW; plan.Sh = sh; plan.Sw = sw; plan.PadH = padH; plan.PadW = padW;
        return plan;
    }

    /// <summary>
    /// XNNPACK's f32 deconvolution: each output is bias + Σ over the taps of its sub-kernel (subconvolution path: ky ≡
    /// (oy + pad_top) mod stride_h, kx likewise; otherwise every tap) in ky, kx order of Σ_ic input · w, one FMA chain
    /// (taps outside the input multiply zeros), clamped to the activation range, under FTZ + DAZ.
    /// Port note: the im2col rows are built in chunks that stay cache resident (one GEMM per chunk, chunks in parallel);
    /// every output's chain is the same whatever the chunking.
    /// </summary>
    private static void TransposeConvXnnF32(TfLiteContext c, OpData d, float* input, float* weights, float* bias, float* output,
        int batches, int inH, int inW, int inC, int outH, int outW, int outC, int fh, int fw, TfLiteTransposeConvParams p,
        float min, float max)
    {
        var plan = PlanXnnF32(d, weights, bias, inH, inW, inC, outH, outW, outC, fh, fw, p);
        var ctx = c.CpuBackendContext;
        using var ftz = XnnFpu.Enter(); // XNNPACK's operators run with FTZ + DAZ
        // Every (phase, batch, chunk of ~64 KiB of im2col rows) in one dispatch.
        long items = 0, work = 0, aPer = 1, cPer = 1;
        int maxRows = 8;
        bool anyTransposed = false;
        foreach (var ph in plan.Phases)
        {
            int k = ph.Ky.Length * inC + (ph.Transposed ? 1 : 0);
            long m = (long)ph.My * ph.Mx;
            int rows = (int)Math.Clamp(16384 / Math.Max(k, 1), 8, Math.Max(m, 8));
            if (ph.Transposed) rows = (rows + 31) / 32 * 32;
            ph.Rows = rows;
            ph.Chunks = (m + rows - 1) / rows;
            if (ph.Planar)
            {
                // Blocks of pixels within one phase row.
                rows = Math.Min(rows, (ph.Mx + 31) / 32 * 32);
                ph.Rows = rows;
                ph.BlocksPerRow = (ph.Mx + rows - 1) / rows;
                ph.Chunks = (long)ph.My * ph.BlocksPerRow;
            }
            items += ph.Chunks * batches;
            work += m * k * outC * batches;
            aPer = Math.Max(aPer, (long)rows * Lda(k, ph.Transposed));
            cPer = Math.Max(cPer, (long)rows * outC);
            maxRows = Math.Max(maxRows, rows);
            anyTransposed |= ph.Transposed;
        }
        int tasks = (int)Math.Min(ctx.EffectiveNumThreads, items);
        if (work < 1 << 16) tasks = 1;
        if (anyTransposed)
        {
            if (plan.SlotPacks.Length < tasks)
            {
                var packs = new PackedMatrix[tasks];
                for (int i = 0; i < tasks; i++) packs[i] = i < plan.SlotPacks.Length ? plan.SlotPacks[i] : new PackedMatrix();
                plan.SlotPacks = packs;
            }
            new Span<float>(plan.NegZero.Get<float>(maxRows), maxRows).Fill(-0f);
        }
        float* planar = null;
        int pht = inH + plan.PT + plan.PB, pwt = inW + plan.PL + plan.PR;
        if (plan.AnyPlanar)
        {
            planar = plan.Planar.Get<float>((long)batches * inC * pht * pwt);
            BuildPlanar(input, planar, batches, inH, inW, inC, plan.PT, plan.PB, plan.PL, plan.PR, ctx);
        }
        var t = new XnnF32Task
        {
            PlanarIn = planar, PlanarH = pht, PlanarW = pwt,
            Plan = plan, NegZero = plan.NegZero.As<float>(), Input = input, Output = output, Bias = bias, Min = min, Max = max,
            InH = inH, InW = inW, InC = inC, OutH = outH, OutW = outW, OutC = outC, Sh = p.StrideHeight, Sw = p.StrideWidth,
            PadH = d.Padding.Height, PadW = d.Padding.Width, Batches = batches, Tasks = tasks, Items = items, APer = aPer, CPer = cPer,
            A = plan.A.Get<float>(tasks * aPer), C = plan.C.Get<float>(tasks * cPer),
        };
        if (plan.OrderPhase.Length != items / batches) BuildOrder(plan, items / batches);
        if (tasks > 1) ctx.ExecuteRanges(tasks, tasks, ref t);
        else t.Run(0, 1);
    }

    /// <summary>Orders one batch image's (phase, chunk) items by their position in the phase (chunk / chunks, which for
    /// the planar blocks is the phase row), then by phase, so that contiguous shares of the items cover nearby output
    /// rows of every phase: each task reads the input rows its own <see cref="BuildPlanar"/> share wrote and writes
    /// a band of output rows (that the next op's contiguous split reads on the same core), and the phases' different
    /// tap counts spread evenly over the tasks.</summary>
    private static void BuildOrder(XnnF32Plan plan, long perBatch)
    {
        var keys = new (double Pos, int Phase, int Chunk)[perBatch];
        int n = 0;
        for (int i = 0; i < plan.Phases.Length; i++)
        {
            var p = plan.Phases[i];
            for (int c = 0; c < p.Chunks; c++) keys[n++] = ((double)c / p.Chunks, i, c);
        }
        Array.Sort(keys, (x, y) => x.Pos != y.Pos ? x.Pos.CompareTo(y.Pos) : x.Phase != y.Phase ? x.Phase.CompareTo(y.Phase) : x.Chunk.CompareTo(y.Chunk));
        plan.OrderPhase = new int[perBatch];
        plan.OrderChunk = new int[perBatch];
        for (int i = 0; i < perBatch; i++) { plan.OrderPhase[i] = keys[i].Phase; plan.OrderChunk[i] = keys[i].Chunk; }
    }

    /// <summary>planar[b, ic, y + pt, x + pl] = input[b, y, x, ic], zero margins; rows in parallel.</summary>
    private static void BuildPlanar(float* input, float* planar, int batches, int inH, int inW, int inC, int pt, int pb, int pl, int pr,
        CpuBackendContext ctx)
    {
        var t = new PlanarTask { In = input, Out = planar, InH = inH, InW = inW, InC = inC, PT = pt, PB = pb, PL = pl, PR = pr };
        long rows = (long)batches * inH;
        int threads = (int)Math.Min(ctx.EffectiveNumThreads, rows);
        if (threads > 1 && rows * inW * inC >= 1 << 15) ctx.ExecuteRanges(threads, rows, ref t);
        else t.Run(0, rows);
    }

    private struct PlanarTask : IRangeTask
    {
        public float* In, Out;
        public int InH, InW, InC, PT, PB, PL, PR;

        /// <summary>Input rows [start, end) of all batches; the row of the first image also writes the top / bottom
        /// margins of its planes.</summary>
        public readonly void Run(long start, long end)
        {
            int inH = InH, inW = InW, inC = InC, pt = PT, pl = PL, pwt = inW + PL + PR, pht = inH + PT + PB;
            long plane = (long)pht * pwt;
            for (long r = start; r < end; r++)
            {
                int b = (int)(r / inH), y = (int)(r % inH);
                float* img = In + (long)b * inH * inW * inC;
                float* dstB = Out + (long)b * inC * plane;
                for (int ic = 0; ic < inC; ic++)
                {
                    float* pl0 = dstB + ic * plane;
                    if (y == 0)
                    {
                        new Span<float>(pl0, pt * pwt).Clear();
                        new Span<float>(pl0 + (long)(pt + inH) * pwt, PB * pwt).Clear();
                    }
                    float* row = pl0 + (long)(y + pt) * pwt;
                    new Span<float>(row, pl).Clear();
                    new Span<float>(row + pl + inW, PR).Clear();
                }
                int x = 0;
                for (; x + 8 <= inW; x += 8)
                {
                    int ic = 0;
                    for (; ic + 8 <= inC; ic += 8)
                        PackedMatrixTranspose(img + ((long)y * inW + x) * inC + ic, inC, dstB + ic * plane + (long)(y + pt) * pwt + x + pl, plane);
                    for (; ic < inC; ic++)
                        for (int xx = 0; xx < 8; xx++) dstB[ic * plane + (long)(y + pt) * pwt + x + xx + pl] = img[((long)y * inW + x + xx) * inC + ic];
                }
                for (; x < inW; x++)
                    for (int ic = 0; ic < inC; ic++) dstB[ic * plane + (long)(y + pt) * pwt + x + pl] = img[((long)y * inW + x) * inC + ic];
            }
        }
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static void PackedMatrixTranspose(float* src, int lds, float* dst, long ldd) => PackedMatrix.Transpose8x8(src, lds, dst, (int)ldd);

    /// <summary>Row stride of the im2col chunk: the transposed path's rows are read 8 at a time by the packing, so they
    /// are padded off multiples of 1 KiB (strides near them made the loads alias).</summary>
    private static int Lda(int k, bool transposed) => transposed ? (k + 7) / 8 * 8 + 4 : k;

    private struct XnnF32Task : IRangeTask
    {
        public XnnF32Plan Plan;
        public float* Input, Output, Bias, A, C, NegZero, PlanarIn;
        public float Min, Max;
        public int PlanarH, PlanarW;
        public int InH, InW, InC, OutH, OutW, OutC, Sh, Sw, PadH, PadW, Batches, Tasks;
        public long Items, APer, CPer;

        /// <summary>Task <c>slot</c> takes every Tasks-th item and its own scratch.</summary>
        public readonly void Run(long start, long end)
        {
            // Contiguous shares of the items in position order (see BuildOrder).
            var order = Plan.OrderPhase;
            long perBatch = order.Length;
            for (long slot = start; slot < end; slot++)
                for (long w = slot * Items / Tasks, we = (slot + 1) * Items / Tasks; w < we; w++)
                {
                    long e = w % perBatch;
                    var ph = Plan.Phases[order[e]];
                    int b = (int)(w / perBatch), chunk = Plan.OrderChunk[e];
                    if (ph.Planar) PlanarChunk(ph, b, chunk, C + slot * CPer, (int)slot);
                    else Chunk(ph, b, (long)chunk * ph.Rows, A + slot * APer, C + slot * CPer, (int)slot);
                }
        }

        /// <summary>A block of pixels of one phase row, packed straight from the planar input (the transposed GEMM).</summary>
        private readonly void PlanarChunk(XnnF32Phase ph, int b, long chunk, float* cbuf, int slot)
        {
            int j = (int)(chunk / ph.BlocksPerRow), i0 = (int)(chunk % ph.BlocksPerRow) * ph.Rows;
            int m = Math.Min(ph.Rows, ph.Mx - i0), taps = ph.Ky.Length, inC = InC, k = taps * inC + 1, outC = OutC;
            var plan = Plan;
            var pack = plan.SlotPacks[slot];
            pack.BeginFill(m, k, XnnGemmKind.BatchMatMul);
            int nr = Gemm.NR, pht = PlanarH, pwt = PlanarW;
            long plane = (long)pht * pwt;
            float* planarB = PlanarIn + (long)b * inC * plane;
            for (int p = 0; p < pack.Panels; p++)
            {
                int pw = pack.PanelWidth(p), cols = Math.Min(pw, m - p * nr);
                float* dst = pack.Data + (long)p * k * nr;
                new Span<float>(dst, cols).Fill(1f); // the bias term
                new Span<float>(dst + cols, pw - cols).Clear();
                dst += pw;
                for (int t = 0; t < taps; t++)
                {
                    float* src = planarB + (long)(ph.Qy[t] + j + plan.PT) * pwt + ph.Qx[t] + i0 + p * nr + plan.PL;
                    for (int ic = 0; ic < inC; ic++, dst += pw, src += plane)
                    {
                        Copy(dst, src, cols);
                        if (cols < pw) Zero(dst + cols, pw - cols);
                    }
                }
            }
            Gemm.Run(outC, m, k, ph.Wt.As<float>(), k, pack, cbuf, m, NegZero, Min, Max, null, biasFirst: true);
            int oy = ph.Oy0 + j * ph.Sy;
            float* orow = Output + ((long)b * OutH + oy) * OutW * outC;
            Scatter(cbuf, m, orow + (long)(ph.Ox0 + i0 * ph.Sx) * outC, ph.Sx * outC, outC);
        }

        private readonly void Chunk(XnnF32Phase ph, int b, long first, float* a, float* cbuf, int slot)
        {
            bool tr = ph.Transposed;
            int taps = ph.Ky.Length, inC = InC, k = taps * inC + (tr ? 1 : 0), outC = OutC;
            long m = Math.Min(ph.Rows, (long)ph.My * ph.Mx - first);
            float* img = Input + (long)b * InH * InW * inC;
            float* row;
            int j = (int)(first / ph.Mx), i = (int)(first % ph.Mx);
            int inH = InH, inW = InW;
            int lda = Lda(k, tr);
            fixed (int* qy = ph.Qy, qx = ph.Qx)
                for (long q = first; q < first + m; q++)
                {
                    row = a + (q - first) * lda;
                    if (tr) *row++ = 1f; // the bias term
                    if (ph.Generic)
                    {
                        int oy = ph.Oy0 + j * ph.Sy, ox = ph.Ox0 + i * ph.Sx;
                        for (int t = 0; t < taps; t++, row += inC)
                        {
                            int y = oy + PadH - ph.Ky[t], x = ox + PadW - ph.Kx[t];
                            if (y >= 0 && x >= 0 && y % Sh == 0 && x % Sw == 0 && y / Sh < inH && x / Sw < inW)
                                Copy(row, img + ((long)(y / Sh) * inW + x / Sw) * inC, inC);
                            else Zero(row, inC); // XNNPACK's zero buffer
                        }
                    }
                    else
                        for (int t = 0; t < taps; t++, row += inC)
                        {
                            int iy = qy[t] + j, ix = qx[t] + i;
                            if ((uint)iy < (uint)inH && (uint)ix < (uint)inW) Copy(row, img + ((long)iy * inW + ix) * inC, inC);
                            else Zero(row, inC); // XNNPACK's zero buffer
                        }
                    if (++i == ph.Mx) { i = 0; j++; }
                }
            float* obase = Output + (long)b * OutH * OutW * outC;
            if (tr)
            {
                var pack = Plan.SlotPacks[slot];
                pack.PackRowMajorNK(a, (int)m, k, lda, XnnGemmKind.BatchMatMul);
                Gemm.Run(outC, (int)m, k, ph.Wt.As<float>(), k, pack, cbuf, (int)m, NegZero, Min, Max, null, biasFirst: true);
                j = (int)(first / ph.Mx); i = (int)(first % ph.Mx);
                for (long q = 0; q < m;)
                {
                    // The run of pixels left in this phase row.
                    int run = (int)Math.Min(m - q, ph.Mx - i);
                    float* dst = obase + ((long)(ph.Oy0 + j * ph.Sy) * OutW + ph.Ox0 + i * ph.Sx) * outC;
                    Scatter(cbuf + q, (int)m, dst, ph.Sx * outC, outC, run);
                    q += run; i += run;
                    if (i == ph.Mx) { i = 0; j++; }
                }
                return;
            }
            Gemm.Run((int)m, outC, k, a, lda, ph.W, cbuf, outC, Bias, Min, Max, null, biasFirst: true);
            float* src = cbuf;
            j = (int)(first / ph.Mx); i = (int)(first % ph.Mx);
            for (long q = 0; q < m; q++, src += outC)
            {
                Copy(obase + ((long)(ph.Oy0 + j * ph.Sy) * OutW + ph.Ox0 + i * ph.Sx) * outC, src, outC);
                if (++i == ph.Mx) { i = 0; j++; }
            }
        }
    
        /// <summary>dst[q · ldd + oc] = src[oc · lds + q] for q &lt; n (default: lds) and oc &lt; outC: the transposed GEMM's
        /// [out_c, pixels] block back to NHWC pixels (8x8 register transposes; bit moves only).</summary>
        private static void Scatter(float* src, int lds, float* dst, int ldd, int outC, int n = -1)
        {
            if (n < 0) n = lds;
            int q = 0;
            if (Avx.IsSupported)
                for (; q + 8 <= n; q += 8)
                {
                    int oc = 0;
                    for (; oc + 8 <= outC; oc += 8)
                        PackedMatrix.Transpose8x8(src + (long)oc * lds + q, lds, dst + (long)q * ldd + oc, ldd);
                    for (; oc < outC; oc++)
                        for (int qq = q; qq < q + 8; qq++) dst[(long)qq * ldd + oc] = src[(long)oc * lds + qq];
                }
            for (; q < n; q++)
                for (int oc = 0; oc < outC; oc++) dst[(long)q * ldd + oc] = src[(long)oc * lds + q];
        }

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        private static void Copy(float* dst, float* src, int n)
        {
            int c = 0;
            if (System.Runtime.Intrinsics.Vector512.IsHardwareAccelerated)
                for (; c + 16 <= n; c += 16) System.Runtime.Intrinsics.Vector512.Store(System.Runtime.Intrinsics.Vector512.Load(src + c), dst + c);
            if (System.Runtime.Intrinsics.Vector256.IsHardwareAccelerated)
                for (; c + 8 <= n; c += 8) System.Runtime.Intrinsics.Vector256.Store(System.Runtime.Intrinsics.Vector256.Load(src + c), dst + c);
            for (; c + 4 <= n; c += 4) System.Runtime.Intrinsics.Vector128.Store(System.Runtime.Intrinsics.Vector128.Load(src + c), dst + c);
            for (; c < n; c++) dst[c] = src[c];
        }

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        private static void Zero(float* dst, int n)
        {
            int c = 0;
            if (System.Runtime.Intrinsics.Vector512.IsHardwareAccelerated)
                for (; c + 16 <= n; c += 16) System.Runtime.Intrinsics.Vector512.Store(System.Runtime.Intrinsics.Vector512<float>.Zero, dst + c);
            if (System.Runtime.Intrinsics.Vector256.IsHardwareAccelerated)
                for (; c + 8 <= n; c += 8) System.Runtime.Intrinsics.Vector256.Store(System.Runtime.Intrinsics.Vector256<float>.Zero, dst + c);
            for (; c + 4 <= n; c += 4) System.Runtime.Intrinsics.Vector128.Store(System.Runtime.Intrinsics.Vector128<float>.Zero, dst + c);
            for (; c < n; c++) dst[c] = 0f;
        }
    }
}
