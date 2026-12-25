// Integer TRANSPOSE_CONV (int8, and the dynamically quantized hybrid path) as subconvolutions, the way XNNPACK's
// deconvolution runs them (xnn_create_deconvolution2d_nhwc_*: one sub-kernel per output phase, an indirect GEMM each).
// Port note: upstream's optimized int8 kernel (optimized_integer_ops TransposeConvV2) multiplies every input pixel by
// all taps into an int32 col buffer and scatters it (Col2im); the builtin reference kernel scatters directly. Both
// produce exact int32 sums, as does this: output pixels whose (y + pad) mod stride, (x + pad) mod stride agree receive
// taps from the same sub-kernel (ky ≡ (y + pad) mod stride_h, kx ≡ (x + pad) mod stride_w), so each phase is one GEMM
// of its output pixels × (taps, input channels) against the sub-kernel, with the epilogue writing the output directly.
// Taps outside the input read the input zero point (they add nothing): the A rows are copied from a padded copy of the
// input. Integer sums are order-independent, so the
// results are bit-identical to the reference kernel (exact mode) and to XNNPACK (default mode).
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using LiteRT.Runtime.Kernels.Internal.Optimized;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe partial class TransposeConvKernel
{
    /// <summary>One output phase: its output pixels and its sub-kernel.</summary>
    private sealed class SubConvPhase : IDisposable
    {
        public int Oy0, Ox0, My, Mx;
        /// <summary>Taps of the sub-kernel, int[Ny + Nx]: kys ascending, then kxs descending (pinned).</summary>
        public int[] Taps = [];
        public int Ny, Nx;
        /// <summary>The sub-kernel [out_c, (ky, kx, ic)]; null when the phase has no taps (bias only).</summary>
        public PackedInt8Matrix? W;
        /// <summary>Effective bias per output channel (pinned).</summary>
        public int[] Eb = [];
        public int* TapsPtr => (int*)Unsafe.AsPointer(ref Taps[0]);
        public int* EbPtr => (int*)Unsafe.AsPointer(ref Eb[0]);
        public void Dispose() => W?.Dispose();
    }

    private sealed class SubConvPlan : IDisposable
    {
        public SubConvPhase[] Phases = [];
        public PackedInt8Matrix?[] Weights = [];
        public nint Source;
        public int Fh, Fw, InC, InH, InW, OutC, OutH, OutW, Sh, Sw, PadH, PadW;
        public int LastInOff = int.MinValue;
        /// <summary>Input rows / columns the taps reach outside the image (the padded copy's margins).</summary>
        public int Top, Bottom, Left, Right;

        public bool Matches(sbyte* w, int fh, int fw, int inC, int inH, int inW, int outC, int outH, int outW, int sh, int sw, int padH,
            int padW) =>
            Source == (nint)w && Fh == fh && Fw == fw && InC == inC && InH == inH && InW == inW && OutC == outC && OutH == outH &&
            OutW == outW && Sh == sh && Sw == sw && PadH == padH && PadW == padW;

        public void Dispose()
        {
            foreach (var p in Phases) p.Dispose();
            Phases = [];
        }
    }

    private static SubConvPlan PlanSubConv(OpData d, sbyte* w, bool constWeights, int inH, int inW, int inC, int outH, int outW, int outC,
        int fh, int fw, TfLiteTransposeConvParams p)
    {
        int sh = p.StrideHeight, sw = p.StrideWidth, padH = d.Padding.Height, padW = d.Padding.Width;
        var plan = d.SubConv ??= new SubConvPlan();
        if (constWeights && plan.Matches(w, fh, fw, inC, inH, inW, outC, outH, outW, sh, sw, padH, padW)) return plan;
        plan.Dispose();
        plan.Source = (nint)w;
        plan.Fh = fh; plan.Fw = fw; plan.InC = inC; plan.InH = inH; plan.InW = inW; plan.OutC = outC; plan.OutH = outH; plan.OutW = outW;
        plan.Sh = sh; plan.Sw = sw; plan.PadH = padH; plan.PadW = padW;
        plan.LastInOff = int.MinValue;
        var phases = new List<SubConvPhase>();
        for (int ry = 0; ry < sh; ry++)
            for (int rx = 0; rx < sw; rx++)
            {
                var ph = new SubConvPhase
                {
                    Oy0 = ((ry - padH) % sh + sh) % sh,
                    Ox0 = ((rx - padW) % sw + sw) % sw,
                };
                ph.My = ph.Oy0 < outH ? (outH - 1 - ph.Oy0) / sh + 1 : 0;
                ph.Mx = ph.Ox0 < outW ? (outW - 1 - ph.Ox0) / sw + 1 : 0;
                if (ph.My == 0 || ph.Mx == 0) continue;
                var kys = new List<int>();
                var kxs = new List<int>();
                for (int ky = ry; ky < fh; ky += sh) kys.Add(ky);
                for (int kx = rx; kx < fw; kx += sw) kxs.Add(kx);
                // Descending kx: the taps of one filter row then read adjacent input pixels in ascending order.
                kxs.Reverse();
                ph.Ny = kys.Count;
                ph.Nx = kxs.Count;
                ph.Taps = GC.AllocateArray<int>(Math.Max(kys.Count + kxs.Count, 1), pinned: true);
                for (int t = 0; t < kys.Count; t++) ph.Taps[t] = kys[t];
                for (int t = 0; t < kxs.Count; t++) ph.Taps[kys.Count + t] = kxs[t];
                int k = ph.Ny * ph.Nx * inC;
                if (k > 0)
                {
                    var sub = new sbyte[(long)outC * k];
                    fixed (sbyte* s = sub)
                    {
                        for (int oc = 0; oc < outC; oc++)
                        {
                            sbyte* dst = s + (long)oc * k;
                            foreach (int ky in kys)
                                foreach (int kx in kxs)
                                {
                                    new ReadOnlySpan<sbyte>(w + (((long)oc * fh + ky) * fw + kx) * inC, inC).CopyTo(new Span<sbyte>(dst, inC));
                                    dst += inC;
                                }
                        }
                        ph.W = new PackedInt8Matrix();
                        ph.W.Pack(s, outC, k, k);
                    }
                }
                ph.Eb = GC.AllocateArray<int>(Math.Max(outC, 1), pinned: true);
                phases.Add(ph);
            }
        plan.Phases = [.. phases];
        plan.Weights = [.. phases.Select(ph => ph.W)];
        // Margins: the input coordinates every output position's taps reach, (y + pad − k) / stride.
        int top = 0, bottom = 0, left = 0, right = 0;
        for (int oy = 0; oy < outH; oy++)
            for (int ky = (oy + padH) % sh; ky < fh; ky += sh)
            {
                int iy = (oy + padH - ky) / sh;
                top = Math.Max(top, -iy);
                bottom = Math.Max(bottom, iy - (plan.InH - 1));
            }
        for (int ox = 0; ox < outW; ox++)
            for (int kx = (ox + padW) % sw; kx < fw; kx += sw)
            {
                int ix = (ox + padW - kx) / sw;
                left = Math.Max(left, -ix);
                right = Math.Max(right, ix - (plan.InW - 1));
            }
        plan.Top = top; plan.Bottom = bottom; plan.Left = left; plan.Right = right;
        return plan;
    }

    /// <summary>
    /// Integer TRANSPOSE_CONV of <paramref name="batches"/> images (int8 input x with input offset
    /// <paramref name="inOff"/> = −zero point): every phase's GEMM, epilogue <paramref name="epi"/> (kind, parameters)
    /// writing the output.
    /// </summary>
    private static void TransposeConvInt8SubConv(TfLiteContext c, OpData d, sbyte* x, sbyte* w, bool constWeights, int batches,
        int inH, int inW, int inC, int outH, int outW, int outC, int fh, int fw, int inOff, TfLiteTransposeConvParams p,
        in ScatterArgs epi, long outImageElems)
    {
        var plan = PlanSubConv(d, w, constWeights, inH, inW, inC, outH, outW, outC, fh, fw, p);
        // The images as (x + 128) with margins of the zero point (x + 128 = zp + 128), so that every tap is a read.
        int ph_ = inH + plan.Top + plan.Bottom, pw_ = inW + plan.Left + plan.Right;
        long padded = (long)ph_ * pw_ * inC;
        byte* xp = d.SubConvInput.Get<byte>(batches * padded + 64);
        byte fill = (byte)((-inOff) ^ 0x80);
        var pad = new PadTask
        {
            Src = (byte*)x, Dst = xp, InH = inH, InW = inW, InC = inC, PH = ph_, PW = pw_, Top = plan.Top, Left = plan.Left,
            Right = plan.Right, Fill = fill,
        };
        int padRows = batches * ph_;
        if (c.CpuBackendContext.EffectiveNumThreads <= 1 || padded * batches < 1 << 16) pad.Run(0, padRows);
        else c.CpuBackendContext.ExecuteRanges(Math.Min(padRows, c.CpuBackendContext.EffectiveNumThreads), padRows, ref pad);
        if (plan.LastInOff != inOff)
        {
            // (x + 128) · w + (input_offset − 128) · Σ w = (x + input_offset) · w.
            foreach (var ph in plan.Phases)
                for (int oc = 0; oc < outC; oc++) ph.Eb[oc] = ph.W != null ? unchecked((inOff - 128) * ph.W.RowSums[oc]) : 0;
            plan.LastInOff = inOff;
        }
        int nph = plan.Phases.Length;
        var aa = stackalloc SubConvA[Math.Max(nph, 1)];
        var ee = stackalloc SubConvEpilogue[Math.Max(nph, 1)];
        for (int i = 0; i < nph; i++)
        {
            var ph = plan.Phases[i];
            int rowsPerImage = ph.My * ph.Mx;
            ee[i] = new SubConvEpilogue
            {
                E = epi, Eb = ph.EbPtr, OutW = outW, OutC = outC, Sh = p.StrideHeight, Sw = p.StrideWidth, Oy0 = ph.Oy0, Ox0 = ph.Ox0,
                Mx = ph.Mx, RowsPerImage = rowsPerImage, ImageElems = outImageElems,
            };
            aa[i] = new SubConvA
            {
                X = xp, PW = pw_, InC = inC, Sh = p.StrideHeight, Sw = p.StrideWidth, PadH = d.Padding.Height, PadW = d.Padding.Width,
                Top = plan.Top, Left = plan.Left, Oy0 = ph.Oy0, Ox0 = ph.Ox0, Mx = ph.Mx, RowsPerImage = rowsPerImage,
                ImageBytes = padded, Kys = ph.TapsPtr, Kx0 = ph.Taps[ph.Ny], Ny = ph.Ny, Nx = ph.Nx, K = ph.W?.K ?? 0, Kp = ph.W?.Kp ?? 0,
            };
        }
        // One dispatch for all phases. A unit is a band of phase rows (the same band in every phase), i.e. a band of
        // output rows: phases interleave their pixels within output rows, so units by phase would have threads
        // writing the same cache lines.
        var ctx = c.CpuBackendContext;
        int threads = ctx.EffectiveNumThreads;
        int maxMy = 0;
        foreach (var ph in plan.Phases) maxMy = Math.Max(maxMy, ph.My);
        int band = threads <= 1 ? maxMy : Math.Max(1, (int)((long)batches * maxMy / (threads * 4)));
        int bandsPerImage = maxMy == 0 ? 0 : (maxMy + band - 1) / band;
        int units = batches * bandsPerImage;
        var task = new SubConvTask
        {
            A = aa, E = ee, W = plan.Weights, Phases = nph, Band = band, BandsPerImage = bandsPerImage, OutC = outC,
        };
        if (threads <= 1 || units <= 1) task.Run(0, units);
        else ctx.ExecuteRanges(Math.Min(units, threads * 4), units, ref task);
    }

    /// <summary>Rows of the padded (x + 128) images: row r = image r / PH, padded row r % PH.</summary>
    private struct PadTask : IRangeTask
    {
        public byte* Src, Dst;
        public int InH, InW, InC, PH, PW, Top, Left, Right;
        public byte Fill;

        public readonly void Run(long start, long end)
        {
            for (long r = start; r < end; r++)
            {
                long b = r / PH;
                int iy = (int)(r - b * PH) - Top;
                byte* row = Dst + r * PW * InC;
                if ((uint)iy >= (uint)InH)
                {
                    new Span<byte>(row, PW * InC).Fill(Fill);
                    continue;
                }
                new Span<byte>(row, Left * InC).Fill(Fill);
                SubConvA.FlipCopy(Src + (b * InH * InW + (long)iy * InW) * InC, row + (long)Left * InC, InW * InC);
                new Span<byte>(row + (long)(Left + InW) * InC, Right * InC).Fill(Fill);
            }
        }
    }

    /// <summary>The phase GEMMs of bands of phase rows: unit u = (image u / BandsPerImage, band u % BandsPerImage).</summary>
    private struct SubConvTask : IRangeTask
    {
        public SubConvA* A;
        public SubConvEpilogue* E;
        public PackedInt8Matrix?[] W;
        public int Phases, Band, BandsPerImage, OutC;

        [SkipLocalsInit]
        public readonly void Run(long start, long end)
        {
            int* zero = stackalloc int[16 * 16];
            new Span<int>(zero, 256).Clear();
            for (long u = start; u < end; u++)
            {
                int b = (int)(u / BandsPerImage);
                int y0 = (int)(u % BandsPerImage) * Band, y1 = y0 + Band;
                for (int i = 0; i < Phases; i++)
                {
                    var a = A[i];
                    var e = E[i];
                    int my = e.RowsPerImage / e.Mx;
                    if (y0 >= my) continue;
                    int rows = (Math.Min(y1, my) - y0) * e.Mx;
                    int m0 = b * e.RowsPerImage + y0 * e.Mx;
                    a.RowBase = m0;
                    e.RowBase = m0;
                    var w = W[i];
                    if (w == null)
                    {
                        // No taps: the accumulators are zero.
                        for (int r0 = 0; r0 < rows; r0 += 16)
                            for (int n0 = 0; n0 < OutC; n0 += 16)
                                e.Apply(Math.Min(16, rows - r0), Math.Min(16, OutC - n0), zero, r0, n0, null);
                        continue;
                    }
                    GemmInt8.Run(rows, OutC, in a, w, in e, null);
                }
            }
        }
    }

    /// <summary>
    /// A rows of one phase: per output pixel, for each tap row ky the nx adjacent input pixels its taps read (kx
    /// descending = input x ascending), from the padded (x + 128) images.
    /// </summary>
    private struct SubConvA : IInt8ASource
    {
        public byte* X;
        public int PW, InC, Sh, Sw, PadH, PadW, Top, Left, Oy0, Ox0, Mx, RowsPerImage, Ny, Nx, K, Kp, RowBase;
        public long ImageBytes;
        public int* Kys;
        public int Kx0;

        public readonly int Lda => Kp;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly byte* Rows(int m0, int rows, byte* scratch)
        {
            int inC = InC, kp = Kp, k = K;
            long chunk = (long)Nx * inC, rowBytes = (long)PW * inC;
            for (int r = 0; r < rows; r++)
            {
                int m = RowBase + m0 + r;
                int b = m / RowsPerImage, rem = m - b * RowsPerImage;
                int oyi = rem / Mx;
                int ty = Oy0 + Sh * oyi + PadH, tx = Ox0 + Sw * (rem - oyi * Mx) + PadW;
                byte* src = X + b * ImageBytes + (long)((tx - Kx0) / Sw + Left) * inC;
                byte* dst = scratch + (long)r * kp;
                for (int i = 0; i < Ny; i++, dst += chunk)
                    Buffer.MemoryCopy(src + (long)((ty - Kys[i]) / Sh + Top) * rowBytes, dst, chunk, chunk);
                if (kp > k) new Span<byte>(scratch + (long)r * kp + k, kp - k).Clear();
            }
            return scratch;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static void FlipCopy(byte* src, byte* dst, int n)
        {
            int i = 0;
            if (Vector256.IsHardwareAccelerated)
                for (; i + 32 <= n; i += 32) (Vector256.Load(src + i) ^ Vector256.Create((byte)0x80)).Store(dst + i);
            for (; i + 16 <= n; i += 16) (Vector128.Load(src + i) ^ Vector128.Create((byte)0x80)).Store(dst + i);
            for (; i < n; i++) dst[i] = (byte)(src[i] ^ 0x80);
        }
    }

    /// <summary>The integer epilogues of <see cref="ScatterEpilogue"/>, on GEMM tiles of one phase's output pixels.</summary>
    private struct SubConvEpilogue : IInt8Epilogue
    {
        public ScatterArgs E;
        public int* Eb;
        public int OutW, OutC, Sh, Sw, Oy0, Ox0, Mx, RowsPerImage, RowBase;
        public long ImageElems;

        public readonly bool NeedsRowSums => false;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Apply(int rows, int cols, int* acc, int m0, int n0, int* rowSums)
        {
            bool v512 = Simd512.IsSupported && cols == 16;
            for (int r = 0; r < rows; r++)
            {
                int m = RowBase + m0 + r;
                int b = m / RowsPerImage, rem = m - b * RowsPerImage;
                int oyi = rem / Mx;
                int oy = Oy0 + Sh * oyi, ox = Ox0 + Sw * (rem - oyi * Mx);
                long o = b * ImageElems + ((long)oy * OutW + ox) * OutC + n0;
                int* a = acc + r * 16;
                switch (E.Kind)
                {
                    case ScatterEpilogue.Int8Fp32:
                        if (v512)
                        {
                            int off = E.OutOff;
                            var v = Vector512.Load(a) + Vector512.Load(Eb + n0);
                            Requantize.StoreInt8((sbyte*)E.Out + o, Requantize.StageFp32(v,
                                E.IBias != null ? Vector512.Load(E.IBias + n0) : Vector512<int>.Zero, Vector512.Load(E.Scales + n0),
                                Vector512.Create((float)(E.ActMin - off)), Vector512.Create((float)(E.ActMax - off)), Vector512.Create(off)));
                            break;
                        }
                        for (int j = 0; j < cols; j++)
                        {
                            int ch = n0 + j;
                            ((sbyte*)E.Out)[o + j] = (sbyte)Requantize.Fp32Scalar(unchecked(a[j] + Eb[ch] + (E.IBias != null ? E.IBias[ch] : 0)),
                                E.Scales[ch], E.OutOff, E.ActMin, E.ActMax);
                        }
                        break;
                    case ScatterEpilogue.Int8Fixed:
                        for (int j = 0; j < cols; j++)
                        {
                            int ch = n0 + j;
                            int v = unchecked(a[j] + Eb[ch]);
                            if (E.IBias != null) v += E.IBias[ch];
                            v = (ch < E.NeonChannels
                                ? QuantMean.MultiplyByQuantizedMultiplierNeon(v, E.Mult[ch], E.Shift[ch])
                                : Internal.QuantizationUtil.MultiplyByQuantizedMultiplier(v, E.Mult[ch], E.Shift[ch])) + E.OutOff;
                            v = Math.Max(v, E.ActMin);
                            v = Math.Min(v, E.ActMax);
                            ((sbyte*)E.Out)[o + j] = (sbyte)v;
                        }
                        break;
                    case ScatterEpilogue.Qd8:
                        if (v512)
                        {
                            var v = Vector512.FusedMultiplyAdd(Vector512.ConvertToSingle(Vector512.Load(a) + Vector512.Load(Eb + n0)) *
                                Vector512.Create(E.Inv), Vector512.Load(E.Scales + n0), E.FBias != null ? Vector512.Load(E.FBias + n0) : Vector512<float>.Zero);
                            Vector512.Min(Vector512.Max(v, Vector512.Create(E.Min)), Vector512.Create(E.Max)).Store((float*)E.Out + o);
                            break;
                        }
                        for (int j = 0; j < cols; j++)
                        {
                            int ch = n0 + j;
                            float v = MathF.FusedMultiplyAdd((float)unchecked(a[j] + Eb[ch]) * E.Inv, E.Scales[ch], E.FBias != null ? E.FBias[ch] : 0f);
                            ((float*)E.Out)[o + j] = MathF.Min(MathF.Max(v, E.Min), E.Max);
                        }
                        break;
                }
            }
        }
    }
}
