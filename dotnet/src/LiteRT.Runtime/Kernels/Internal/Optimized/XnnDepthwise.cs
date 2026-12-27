// Port of XNNPACK's f32 depthwise convolution as the TFLite XNNPACK delegate runs it (upstream's default CPU path):
//   XNNPACK src/operators/convolution-nhwc.c (micro-kernel choice: vmulcaddc / dwconv unipass / grouped IGEMM),
//   src/f32-dwconv/unipass-avx512.c.in and siblings (xnn_f32_dwconv_minmax_ukernel_{3,4,9,25}p16c),
//   src/indirection.c (xnn_indirection_init_dwconv2d_compressed, column-major taps; xnn_indirection_init_conv2d,
//   row-major taps for IGEMM), src/packing.cc (dwconv and goki weight packing: bias first).
// Every output is one multiply-add chain that starts at the bias:
//  - depth multiplier 1 and at most 25 taps: XNNPACK's unipass dwconv visits the taps column-major (kernel_x outer,
//    kernel_y inner); 1x1 windows (vmulcaddc) are the same single multiply-add;
//  - otherwise (depth multiplier > 1 or larger windows) XNNPACK runs a grouped IGEMM whose k order is row-major.
// Padded taps read XNNPACK's zero buffer and add a zero product. That leaves the chain unchanged except for a -0
// accumulator (possible under FTZ), which a +0 product turns into +0; any later nonzero product makes the two chains
// equal again, and an extra product can only turn -0 into +0, never the reverse, so they can only differ where the
// chain without the padded taps ends at -0. Edge pixels skip the padded taps and are recomputed with the zero buffer
// when a chain ends at -0. The 3x3 pixel-block kernels (stride 1 / 2) also run the rows cut by the top / bottom padding
// and the four-pixel blocks at either end of a row that reach one column into the padding: there the padded taps read
// zeros (a zero row, zero vectors), so their chains are XNNPACK's with the zero products included.
// Port note: XNNPACK computes 16 channels per step of one pixel; the port computes Vector<float>.Count channels of up
// to four pixels per step. Each lane's chain is the same, so the results are identical. Without FMA hardware
// MultiplyAddEstimate multiplies and adds separately, as XNNPACK's SSE / AVX kernels do.
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

public static unsafe class XnnDepthwise
{
    /// <summary>
    /// 3x3 / stride 1 rows whose three input rows (the reuse distance of a vertical tap) take fewer bytes than this run
    /// <see cref="RowK3S1"/> (channel blocks outside, weights in registers); larger bands run <see cref="Interior4K3S1"/>
    /// (pixel blocks outside, all channels inside, so the input is read in address order). Measured on a 48 KiB L1d
    /// (2026-12-26): 112x112x32 (a 42 KiB band) 179 -> 144 us, 28x28x192 60 -> 52; 48x48x32 and 24x24x144 (18 / 40.5
    /// KiB) are 5-20% faster by rows.
    /// </summary>
    private const long RowBandBytes = 42 * 1024;

    /// <summary>Largest unipass dwconv primary tile on x86 / ARM (25p): larger windows go through IGEMM.</summary>
    public const int MaxUnipassTaps = 25;

    private struct Args : IRangeTask
    {
        public float* In, Filter, Bias, Out;
        public int InH, InW, InC, Fh, Fw, OutH, OutW, OutC, Sh, Sw, Dh, Dw, PadH, PadW, Mult;
        public float Min, Max;
        public bool ColumnMajor;
        public void Run(long start, long end) => Rows(this, (int)start, (int)end);
    }

    /// <summary>NHWC depthwise convolution with TFLite's [1, kh, kw, outC] filter, top / left padding
    /// <paramref name="padH"/> / <paramref name="padW"/> and output clamped to [min, max].</summary>
    public static void Run(float* input, float* filter, float* bias, float* output, int batches, int inH, int inW,
        int inC, int fh, int fw, int outH, int outW, int outC, int sh, int sw, int dh, int dw, int padH, int padW,
        int depthMultiplier, float min, float max, CpuBackendContext? ctx)
    {
        var a = new Args
        {
            In = input, Filter = filter, Bias = bias, Out = output, InH = inH, InW = inW, InC = inC, Fh = fh, Fw = fw,
            OutH = outH, OutW = outW, OutC = outC, Sh = sh, Sw = sw, Dh = dh, Dw = dw, PadH = padH, PadW = padW,
            Mult = depthMultiplier, Min = min, Max = max,
            ColumnMajor = depthMultiplier == 1 && fh * fw <= MaxUnipassTaps,
        };
        int rows = batches * outH;
        int threads = ctx?.EffectiveNumThreads ?? 1;
        long work = (long)rows * outW * outC * fh * fw;
        // XNNPACK's operators run with FTZ + DAZ.
        using var ftz = XnnFpu.Enter();
        if (threads <= 1 || work < 1 << 15 || rows < 2) a.Run(0, rows);
        else ctx!.ExecuteRanges(Math.Min(threads * 2, rows), rows, ref a);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Rows(in Args a, int start, int end)
    {
        float* inData = a.In, fData = a.Filter, bData = a.Bias, oData = a.Out;
        int inH = a.InH, inW = a.InW, inC = a.InC, fh = a.Fh, fw = a.Fw, outH = a.OutH, outW = a.OutW, outC = a.OutC;
        int sh = a.Sh, sw = a.Sw, dh = a.Dh, dw = a.Dw, padH = a.PadH, padW = a.PadW, mult = a.Mult;
        bool colMajor = a.ColumnMajor;
        int taps = fh * fw;
        if (AdvSimd.Arm64.IsSupported && colMajor && taps > 9)
        {
            Acc2Rows(in a, start, end);
            return;
        }
        int vl = Vector<float>.Count;
        var vmin = new Vector<float>(a.Min);
        var vmax = new Vector<float>(a.Max);
        // Chain order of the taps: filter tap index, (ky, kx), and the input offset relative to the window origin.
        int* tapIx = stackalloc int[taps];
        int* tapY = stackalloc int[taps];
        int* tapX = stackalloc int[taps];
        long* rel = stackalloc long[taps];
        for (int t = 0; t < taps; t++)
        {
            int ky, kx;
            if (colMajor) { kx = t / fh; ky = t % fh; }
            else { ky = t / fw; kx = t % fw; }
            tapIx[t] = ky * fw + kx;
            tapY[t] = ky * dh;
            tapX[t] = kx * dw;
            rel[t] = ((long)ky * dh * inW + (long)kx * dw) * inC;
        }
        long* off = stackalloc long[taps];
        int* ix = stackalloc int[taps];
        // Interior columns: windows fully inside the input horizontally.
        int oxLo = Math.Min(outW, (padW + sw - 1) / sw);
        int oxHi = Math.Max(oxLo, Math.Min(outW, (inW - 1 - (fw - 1) * dw + padW) / sw + 1));
        if (inW - 1 - (fw - 1) * dw + padW < 0) oxHi = oxLo;
        // 3x3 windows without dilation, stride 1 or 2: rows whose window is cut by the top / bottom padding run the
        // same pixel blocks with the padded input rows read from a zero row, like XNNPACK's indirection buffer points
        // padded taps at its zero buffer (the chains then hold the same zero products).
        bool k3 = Simd512.IsSupported && fh == 3 && fw == 3 && (sw == 1 || sw == 2) && dh == 1 && dw == 1 && colMajor;
        float* zeroRow = k3 && (padH > 0 || (outH - 1) * sh + 2 - padH >= inH) ? ZeroBuffer(inW * inC) : null;
        long inRow = (long)inW * inC;
        // Left / right blocks of four pixels whose windows reach one column into the padding (16-channel blocks only:
        // the channel tails go through Interior4Tail, which reads every tap).
        bool leftBlock = k3 && inC % 16 == 0 && padW == 1 && oxLo == 1 && oxHi >= 4;
        int rightStart = outW - 4;
        bool rightBlock = k3 && inC % 16 == 0 && oxHi == outW - 1 && rightStart >= (leftBlock ? 4 : oxLo) &&
                          (long)(outW - 1) * sw - padW + 2 == inW && (rightStart - (leftBlock ? 4 : oxLo)) % 4 == 0;
        float* zeroCol = leftBlock || rightBlock ? ZeroBuffer(inC) : null;
        for (int r = start; r < end; r++)
        {
            int b = r / outH, oy = r % outH;
            float* inB = inData + (long)b * inH * inW * inC;
            float* outRow = oData + ((long)b * outH + oy) * outW * outC;
            int iy0 = oy * sh - padH;
            bool rowInterior = iy0 >= 0 && iy0 + (fh - 1) * dh < inH;
            int ox = 0;
            if (k3 && (rowInterior || zeroRow != null))
            {
                float* r0 = (uint)iy0 < (uint)inH ? inB + iy0 * inRow : zeroRow;
                float* r1 = (uint)(iy0 + 1) < (uint)inH ? inB + (iy0 + 1) * inRow : zeroRow;
                float* r2 = (uint)(iy0 + 2) < (uint)inH ? inB + (iy0 + 2) * inRow : zeroRow;
                if (leftBlock)
                {
                    // Pixels 0 .. 3 with only pixel 0's first window column in the left padding (zero vectors there).
                    long x0 = -(long)padW * inC;
                    if (sw == 1) Interior4K3S1<FlagOn, FlagOff>(r0 + x0, r1 + x0, r2 + x0, zeroCol, fData, bData, outRow, outC, a.Min, a.Max);
                    else Interior4K3S2<FlagOn, FlagOff>(r0 + x0, r1 + x0, r2 + x0, zeroCol, fData, bData, outRow, outC, a.Min, a.Max);
                    ox = 4;
                }
                for (; ox < oxLo; ox++) Edge(a, inB, outRow, iy0, ox, tapIx, tapY, tapX, off, ix, taps, vl, vmin, vmax);
                if (sw == 1 && oxHi - ox >= 4)
                {
                    int blocks = (oxHi - ox) / 4;
                    long x0 = (long)(ox - padW) * inC;
                    if (3L * inW * inC * sizeof(float) < RowBandBytes)
                        RowK3S1(r0 + x0, r1 + x0, r2 + x0, fData, bData, outRow + (long)ox * outC, outC, blocks, a.Min, a.Max);
                    else
                        for (int bk = 0; bk < blocks; bk++, x0 += 4L * inC)
                            Interior4K3S1<FlagOff, FlagOff>(r0 + x0, r1 + x0, r2 + x0, null, fData, bData, outRow + (long)(ox + 4 * bk) * outC,
                                outC, a.Min, a.Max);
                    ox += 4 * blocks;
                }
                if (sw == 2)
                    for (; ox + 4 <= oxHi; ox += 4)
                    {
                        long x0 = (long)(ox * 2 - padW) * inC;
                        Interior4K3S2<FlagOff, FlagOff>(r0 + x0, r1 + x0, r2 + x0, null, fData, bData, outRow + (long)ox * outC, outC,
                            a.Min, a.Max);
                    }
                if (rightBlock && ox == rightStart)
                {
                    // Pixels outW - 4 .. outW - 1 with only the last pixel's last window column in the right padding.
                    long x0 = (long)(ox * sw - padW) * inC;
                    if (sw == 1) Interior4K3S1<FlagOff, FlagOn>(r0 + x0, r1 + x0, r2 + x0, zeroCol, fData, bData, outRow + (long)ox * outC, outC, a.Min, a.Max);
                    else Interior4K3S2<FlagOff, FlagOn>(r0 + x0, r1 + x0, r2 + x0, zeroCol, fData, bData, outRow + (long)ox * outC, outC, a.Min, a.Max);
                    ox += 4;
                }
                for (; ox < outW; ox++) Edge(a, inB, outRow, iy0, ox, tapIx, tapY, tapX, off, ix, taps, vl, vmin, vmax);
            }
            else if (rowInterior && mult == 1)
            {
                for (; ox < oxLo; ox++) Edge(a, inB, outRow, iy0, ox, tapIx, tapY, tapX, off, ix, taps, vl, vmin, vmax);
                float* rowBase = inB + (long)iy0 * inW * inC;
                for (; ox + 4 <= oxHi; ox += 4)
                {
                    float* p0 = rowBase + (long)(ox * sw - padW) * inC;
                    Interior4(p0, (long)sw * inC, fData, bData, outRow + (long)ox * outC, rel, tapIx, taps, outC, a.Min, a.Max);
                }
                for (; ox < outW; ox++) Edge(a, inB, outRow, iy0, ox, tapIx, tapY, tapX, off, ix, taps, vl, vmin, vmax);
            }
            else
                for (; ox < outW; ox++) Edge(a, inB, outRow, iy0, ox, tapIx, tapY, tapX, off, ix, taps, vl, vmin, vmax);
        }
    }

    /// <summary>Four horizontally adjacent interior pixels (every tap valid), depth multiplier 1: four independent
    /// chains per channel block, pixel q's window starting at p0 + q * pxStride.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Interior4(float* p0, long pxStride, float* f, float* bias, float* dst, long* rel, int* tapIx,
        int taps, int c, float min, float max)
    {
        int ch = 0;
        if (Simd512.IsSupported)
        {
            var lo = Vector512.Create(min);
            var hi = Vector512.Create(max);
            for (; ch <= c - 16; ch += 16)
            {
                var init = bias != null ? Vector512.Load(bias + ch) : Vector512<float>.Zero;
                Vector512<float> a0 = init, a1 = init, a2 = init, a3 = init;
                float* q0 = p0 + ch, fc = f + ch;
                for (int j = 0; j < taps; j++)
                {
                    float* x = q0 + rel[j];
                    var w = Vector512.Load(fc + (long)tapIx[j] * c);
                    a0 = Vector512.FusedMultiplyAdd(Vector512.Load(x), w, a0);
                    a1 = Vector512.FusedMultiplyAdd(Vector512.Load(x + pxStride), w, a1);
                    a2 = Vector512.FusedMultiplyAdd(Vector512.Load(x + 2 * pxStride), w, a2);
                    a3 = Vector512.FusedMultiplyAdd(Vector512.Load(x + 3 * pxStride), w, a3);
                }
                Clamp512(a0, lo, hi).Store(dst + ch);
                Clamp512(a1, lo, hi).Store(dst + c + ch);
                Clamp512(a2, lo, hi).Store(dst + 2L * c + ch);
                Clamp512(a3, lo, hi).Store(dst + 3L * c + ch);
            }
        }
        Interior4Tail(p0, pxStride, f, bias, dst, rel, tapIx, taps, c, ch, min, max);
    }

    /// <summary>Channels [ch, c) of <see cref="Interior4"/>: Vector&lt;float&gt; blocks, then scalars.</summary>
    private static void Interior4Tail(float* p0, long pxStride, float* f, float* bias, float* dst, long* rel, int* tapIx,
        int taps, int c, int ch, float min, float max)
    {
        int vl = Vector<float>.Count;
        var vmin = new Vector<float>(min);
        var vmax = new Vector<float>(max);
        for (; ch <= c - vl; ch += vl)
        {
            var init = bias != null ? Unsafe.ReadUnaligned<Vector<float>>(bias + ch) : Vector<float>.Zero;
            Vector<float> a0 = init, a1 = init, a2 = init, a3 = init;
            float* q0 = p0 + ch, fc = f + ch;
            for (int j = 0; j < taps; j++)
            {
                float* x = q0 + rel[j];
                var w = Unsafe.ReadUnaligned<Vector<float>>(fc + (long)tapIx[j] * c);
                a0 = Vector.MultiplyAddEstimate(Unsafe.ReadUnaligned<Vector<float>>(x), w, a0);
                a1 = Vector.MultiplyAddEstimate(Unsafe.ReadUnaligned<Vector<float>>(x + pxStride), w, a1);
                a2 = Vector.MultiplyAddEstimate(Unsafe.ReadUnaligned<Vector<float>>(x + 2 * pxStride), w, a2);
                a3 = Vector.MultiplyAddEstimate(Unsafe.ReadUnaligned<Vector<float>>(x + 3 * pxStride), w, a3);
            }
            Unsafe.WriteUnaligned(dst + ch, ClampV(a0, vmin, vmax));
            Unsafe.WriteUnaligned(dst + c + ch, ClampV(a1, vmin, vmax));
            Unsafe.WriteUnaligned(dst + 2L * c + ch, ClampV(a2, vmin, vmax));
            Unsafe.WriteUnaligned(dst + 3L * c + ch, ClampV(a3, vmin, vmax));
        }
        for (; ch < c; ch++)
            for (int q = 0; q < 4; q++)
            {
                float* x0 = p0 + q * pxStride + ch;
                float acc = bias != null ? bias[ch] : 0f;
                for (int j = 0; j < taps; j++) acc = MulAdd(x0[rel[j]], f[(long)tapIx[j] * c + ch], acc);
                dst[(long)q * c + ch] = ClampS(acc, min, max);
            }
    }

    /// <summary>A run of <paramref name="blocks"/> x 4 interior pixels of a 3x3 / stride 1 row: channel blocks outside,
    /// so the nine weight vectors stay in registers, pixel blocks inside; every pixel's chain is still the bias, then the
    /// taps column-major (kx outer, ky inner).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RowK3S1(float* p0, float* p1, float* p2, float* f, float* bias, float* dst, int c, int blocks, float min, float max)
    {
        var lo = Vector512.Create(min);
        var hi = Vector512.Create(max);
        long px = c;
        int ch = 0;
        for (; ch <= c - 16; ch += 16)
        {
            var init = bias != null ? Vector512.Load(bias + ch) : Vector512<float>.Zero;
            float* fc = f + ch;
            var w0 = Vector512.Load(fc); var w1 = Vector512.Load(fc + 1L * c); var w2 = Vector512.Load(fc + 2L * c);
            var w3 = Vector512.Load(fc + 3L * c); var w4 = Vector512.Load(fc + 4L * c); var w5 = Vector512.Load(fc + 5L * c);
            var w6 = Vector512.Load(fc + 6L * c); var w7 = Vector512.Load(fc + 7L * c); var w8 = Vector512.Load(fc + 8L * c);
            float* r0 = p0 + ch, r1 = p1 + ch, r2 = p2 + ch;
            float* d = dst + ch;
            for (int bk = 0; bk < blocks; bk++, r0 += 4 * px, r1 += 4 * px, r2 += 4 * px, d += 4 * px)
            {
                // The 3 x 6 input window, loaded once (18 distinct vectors for the 36 multiply-adds).
                var x00 = Vector512.Load(r0);
                var x01 = Vector512.Load(r0 + 1 * px);
                var x02 = Vector512.Load(r0 + 2 * px);
                var x03 = Vector512.Load(r0 + 3 * px);
                var x04 = Vector512.Load(r0 + 4 * px);
                var x05 = Vector512.Load(r0 + 5 * px);
                var x10 = Vector512.Load(r1);
                var x11 = Vector512.Load(r1 + 1 * px);
                var x12 = Vector512.Load(r1 + 2 * px);
                var x13 = Vector512.Load(r1 + 3 * px);
                var x14 = Vector512.Load(r1 + 4 * px);
                var x15 = Vector512.Load(r1 + 5 * px);
                var x20 = Vector512.Load(r2);
                var x21 = Vector512.Load(r2 + 1 * px);
                var x22 = Vector512.Load(r2 + 2 * px);
                var x23 = Vector512.Load(r2 + 3 * px);
                var x24 = Vector512.Load(r2 + 4 * px);
                var x25 = Vector512.Load(r2 + 5 * px);
                Vector512<float> a0 = init, a1 = init, a2 = init, a3 = init;
                a0 = Vector512.FusedMultiplyAdd(x00, w0, a0);
                a1 = Vector512.FusedMultiplyAdd(x01, w0, a1);
                a2 = Vector512.FusedMultiplyAdd(x02, w0, a2);
                a3 = Vector512.FusedMultiplyAdd(x03, w0, a3);
                a0 = Vector512.FusedMultiplyAdd(x10, w3, a0);
                a1 = Vector512.FusedMultiplyAdd(x11, w3, a1);
                a2 = Vector512.FusedMultiplyAdd(x12, w3, a2);
                a3 = Vector512.FusedMultiplyAdd(x13, w3, a3);
                a0 = Vector512.FusedMultiplyAdd(x20, w6, a0);
                a1 = Vector512.FusedMultiplyAdd(x21, w6, a1);
                a2 = Vector512.FusedMultiplyAdd(x22, w6, a2);
                a3 = Vector512.FusedMultiplyAdd(x23, w6, a3);
                a0 = Vector512.FusedMultiplyAdd(x01, w1, a0);
                a1 = Vector512.FusedMultiplyAdd(x02, w1, a1);
                a2 = Vector512.FusedMultiplyAdd(x03, w1, a2);
                a3 = Vector512.FusedMultiplyAdd(x04, w1, a3);
                a0 = Vector512.FusedMultiplyAdd(x11, w4, a0);
                a1 = Vector512.FusedMultiplyAdd(x12, w4, a1);
                a2 = Vector512.FusedMultiplyAdd(x13, w4, a2);
                a3 = Vector512.FusedMultiplyAdd(x14, w4, a3);
                a0 = Vector512.FusedMultiplyAdd(x21, w7, a0);
                a1 = Vector512.FusedMultiplyAdd(x22, w7, a1);
                a2 = Vector512.FusedMultiplyAdd(x23, w7, a2);
                a3 = Vector512.FusedMultiplyAdd(x24, w7, a3);
                a0 = Vector512.FusedMultiplyAdd(x02, w2, a0);
                a1 = Vector512.FusedMultiplyAdd(x03, w2, a1);
                a2 = Vector512.FusedMultiplyAdd(x04, w2, a2);
                a3 = Vector512.FusedMultiplyAdd(x05, w2, a3);
                a0 = Vector512.FusedMultiplyAdd(x12, w5, a0);
                a1 = Vector512.FusedMultiplyAdd(x13, w5, a1);
                a2 = Vector512.FusedMultiplyAdd(x14, w5, a2);
                a3 = Vector512.FusedMultiplyAdd(x15, w5, a3);
                a0 = Vector512.FusedMultiplyAdd(x22, w8, a0);
                a1 = Vector512.FusedMultiplyAdd(x23, w8, a1);
                a2 = Vector512.FusedMultiplyAdd(x24, w8, a2);
                a3 = Vector512.FusedMultiplyAdd(x25, w8, a3);
                Clamp512(a0, lo, hi).Store(d);
                Clamp512(a1, lo, hi).Store(d + px);
                Clamp512(a2, lo, hi).Store(d + 2 * px);
                Clamp512(a3, lo, hi).Store(d + 3 * px);
            }
        }
        if (ch < c)
            for (int bk = 0; bk < blocks; bk++)
                Interior4K3S1Tail(p0 + bk * 4 * px, p1 + bk * 4 * px, p2 + bk * 4 * px, f, bias, dst + bk * 4 * px, c, ch, min, max);
    }

    private static void Interior4K3S1Tail(float* p0, float* p1, float* p2, float* f, float* bias, float* dst, int c, int ch, float min, float max)
    {
        long px = c;
        long* rel = stackalloc long[9];
        int* tapIx = stackalloc int[9];
        K3Taps(p0, p1, p2, px, rel, tapIx);
        Interior4Tail(p0, px, f, bias, dst, rel, tapIx, 9, c, ch, min, max);
    }

    /// <summary>Chain order (column-major) of a 3x3 window whose rows start at p0 / p1 / p2: offsets relative to p0.</summary>
    private static void K3Taps(float* p0, float* p1, float* p2, long px, long* rel, int* tapIx)
    {
        long d1 = p1 - p0, d2 = p2 - p0;
        for (int t = 0; t < 9; t++) { int kx = t / 3, ky = t % 3; tapIx[t] = ky * 3 + kx; rel[t] = (ky == 0 ? 0 : ky == 1 ? d1 : d2) + kx * px; }
    }

    /// <summary>3x3, stride 2, no dilation: four adjacent interior pixels read a 3 x 9 input window, swept column by
    /// column (each input vector loaded once); each pixel's chain still runs column-major (kx outer, ky inner) from the
    /// bias.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Interior4K3S2<TL, TR>(float* p0, float* p1, float* p2, float* z, float* f, float* bias, float* dst, int c,
        float min, float max) where TL : struct, IFlag where TR : struct, IFlag
    {
        int ch = 0;
        var lo = Vector512.Create(min);
        var hi = Vector512.Create(max);
        long px = c;
        for (; ch <= c - 16; ch += 16)
        {
            float* fc = f + ch;
            var w0 = Vector512.Load(fc); var w1 = Vector512.Load(fc + 1L * c); var w2 = Vector512.Load(fc + 2L * c);
            var w3 = Vector512.Load(fc + 3L * c); var w4 = Vector512.Load(fc + 4L * c); var w5 = Vector512.Load(fc + 5L * c);
            var w6 = Vector512.Load(fc + 6L * c); var w7 = Vector512.Load(fc + 7L * c); var w8 = Vector512.Load(fc + 8L * c);
            var init = bias != null ? Vector512.Load(bias + ch) : Vector512<float>.Zero;
            Vector512<float> a0 = init, a1 = init, a2 = init, a3 = init;
            float* r0 = p0 + ch, r1 = p1 + ch, r2 = p2 + ch;
            Vector512<float> x0, x1, x2;
            // Column j of the window: pixel q uses it as kx = j - 2q.
            if (TL.On) { x0 = Vector512.Load(z + ch); x1 = x0; x2 = x0; }
            else { x0 = Vector512.Load(r0); x1 = Vector512.Load(r1); x2 = Vector512.Load(r2); }
            a0 = Vector512.FusedMultiplyAdd(x0, w0, a0); a0 = Vector512.FusedMultiplyAdd(x1, w3, a0); a0 = Vector512.FusedMultiplyAdd(x2, w6, a0);
            x0 = Vector512.Load(r0 + px); x1 = Vector512.Load(r1 + px); x2 = Vector512.Load(r2 + px);
            a0 = Vector512.FusedMultiplyAdd(x0, w1, a0); a0 = Vector512.FusedMultiplyAdd(x1, w4, a0); a0 = Vector512.FusedMultiplyAdd(x2, w7, a0);
            x0 = Vector512.Load(r0 + 2 * px); x1 = Vector512.Load(r1 + 2 * px); x2 = Vector512.Load(r2 + 2 * px);
            a0 = Vector512.FusedMultiplyAdd(x0, w2, a0); a0 = Vector512.FusedMultiplyAdd(x1, w5, a0); a0 = Vector512.FusedMultiplyAdd(x2, w8, a0);
            a1 = Vector512.FusedMultiplyAdd(x0, w0, a1); a1 = Vector512.FusedMultiplyAdd(x1, w3, a1); a1 = Vector512.FusedMultiplyAdd(x2, w6, a1);
            x0 = Vector512.Load(r0 + 3 * px); x1 = Vector512.Load(r1 + 3 * px); x2 = Vector512.Load(r2 + 3 * px);
            a1 = Vector512.FusedMultiplyAdd(x0, w1, a1); a1 = Vector512.FusedMultiplyAdd(x1, w4, a1); a1 = Vector512.FusedMultiplyAdd(x2, w7, a1);
            x0 = Vector512.Load(r0 + 4 * px); x1 = Vector512.Load(r1 + 4 * px); x2 = Vector512.Load(r2 + 4 * px);
            a1 = Vector512.FusedMultiplyAdd(x0, w2, a1); a1 = Vector512.FusedMultiplyAdd(x1, w5, a1); a1 = Vector512.FusedMultiplyAdd(x2, w8, a1);
            a2 = Vector512.FusedMultiplyAdd(x0, w0, a2); a2 = Vector512.FusedMultiplyAdd(x1, w3, a2); a2 = Vector512.FusedMultiplyAdd(x2, w6, a2);
            x0 = Vector512.Load(r0 + 5 * px); x1 = Vector512.Load(r1 + 5 * px); x2 = Vector512.Load(r2 + 5 * px);
            a2 = Vector512.FusedMultiplyAdd(x0, w1, a2); a2 = Vector512.FusedMultiplyAdd(x1, w4, a2); a2 = Vector512.FusedMultiplyAdd(x2, w7, a2);
            x0 = Vector512.Load(r0 + 6 * px); x1 = Vector512.Load(r1 + 6 * px); x2 = Vector512.Load(r2 + 6 * px);
            a2 = Vector512.FusedMultiplyAdd(x0, w2, a2); a2 = Vector512.FusedMultiplyAdd(x1, w5, a2); a2 = Vector512.FusedMultiplyAdd(x2, w8, a2);
            a3 = Vector512.FusedMultiplyAdd(x0, w0, a3); a3 = Vector512.FusedMultiplyAdd(x1, w3, a3); a3 = Vector512.FusedMultiplyAdd(x2, w6, a3);
            x0 = Vector512.Load(r0 + 7 * px); x1 = Vector512.Load(r1 + 7 * px); x2 = Vector512.Load(r2 + 7 * px);
            a3 = Vector512.FusedMultiplyAdd(x0, w1, a3); a3 = Vector512.FusedMultiplyAdd(x1, w4, a3); a3 = Vector512.FusedMultiplyAdd(x2, w7, a3);
            if (TR.On) { x0 = Vector512.Load(z + ch); x1 = x0; x2 = x0; }
            else { x0 = Vector512.Load(r0 + 8 * px); x1 = Vector512.Load(r1 + 8 * px); x2 = Vector512.Load(r2 + 8 * px); }
            a3 = Vector512.FusedMultiplyAdd(x0, w2, a3); a3 = Vector512.FusedMultiplyAdd(x1, w5, a3); a3 = Vector512.FusedMultiplyAdd(x2, w8, a3);
            Clamp512(a0, lo, hi).Store(dst + ch);
            Clamp512(a1, lo, hi).Store(dst + c + ch);
            Clamp512(a2, lo, hi).Store(dst + 2L * c + ch);
            Clamp512(a3, lo, hi).Store(dst + 3L * c + ch);
        }
        if (ch < c)
        {
            long* rel = stackalloc long[9];
            int* tapIx = stackalloc int[9];
            K3Taps(p0, p1, p2, px, rel, tapIx);
            Interior4Tail(p0, 2 * px, f, bias, dst, rel, tapIx, 9, c, ch, min, max);
        }
    }

    /// <summary>3x3, stride 1, no dilation: four adjacent interior pixels share a 3 x 6 input window, loaded once per
    /// channel block; each pixel's chain still runs column-major (kx outer, ky inner) from the bias.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Interior4K3S1<TL, TR>(float* p0, float* p1, float* p2, float* z, float* f, float* bias, float* dst, int c,
        float min, float max) where TL : struct, IFlag where TR : struct, IFlag
    {
        int ch = 0;
        var lo = Vector512.Create(min);
        var hi = Vector512.Create(max);
        long px = c;
        for (; ch <= c - 16; ch += 16)
        {
            var init = bias != null ? Vector512.Load(bias + ch) : Vector512<float>.Zero;
            Vector512<float> a0 = init, a1 = init, a2 = init, a3 = init;
            float* r0 = p0 + ch, r1 = p1 + ch, r2 = p2 + ch, fc = f + ch;
            // Column kx of the window holds inputs at columns kx .. kx + 3 for pixels 0 .. 3; per pixel the chain
            // runs kx outer, ky inner (written out so the accumulators stay in registers).
            Vector512<float> w;
            w = Vector512.Load(fc + 0L * c);
            a0 = Vector512.FusedMultiplyAdd(Vector512.Load(TL.On ? z + ch : r0), w, a0);
            a1 = Vector512.FusedMultiplyAdd(Vector512.Load(r0 + 1 * px), w, a1);
            a2 = Vector512.FusedMultiplyAdd(Vector512.Load(r0 + 2 * px), w, a2);
            a3 = Vector512.FusedMultiplyAdd(Vector512.Load(r0 + 3 * px), w, a3);
            w = Vector512.Load(fc + 3L * c);
            a0 = Vector512.FusedMultiplyAdd(Vector512.Load(TL.On ? z + ch : r1), w, a0);
            a1 = Vector512.FusedMultiplyAdd(Vector512.Load(r1 + 1 * px), w, a1);
            a2 = Vector512.FusedMultiplyAdd(Vector512.Load(r1 + 2 * px), w, a2);
            a3 = Vector512.FusedMultiplyAdd(Vector512.Load(r1 + 3 * px), w, a3);
            w = Vector512.Load(fc + 6L * c);
            a0 = Vector512.FusedMultiplyAdd(Vector512.Load(TL.On ? z + ch : r2), w, a0);
            a1 = Vector512.FusedMultiplyAdd(Vector512.Load(r2 + 1 * px), w, a1);
            a2 = Vector512.FusedMultiplyAdd(Vector512.Load(r2 + 2 * px), w, a2);
            a3 = Vector512.FusedMultiplyAdd(Vector512.Load(r2 + 3 * px), w, a3);
            w = Vector512.Load(fc + 1L * c);
            a0 = Vector512.FusedMultiplyAdd(Vector512.Load(r0 + 1 * px), w, a0);
            a1 = Vector512.FusedMultiplyAdd(Vector512.Load(r0 + 2 * px), w, a1);
            a2 = Vector512.FusedMultiplyAdd(Vector512.Load(r0 + 3 * px), w, a2);
            a3 = Vector512.FusedMultiplyAdd(Vector512.Load(r0 + 4 * px), w, a3);
            w = Vector512.Load(fc + 4L * c);
            a0 = Vector512.FusedMultiplyAdd(Vector512.Load(r1 + 1 * px), w, a0);
            a1 = Vector512.FusedMultiplyAdd(Vector512.Load(r1 + 2 * px), w, a1);
            a2 = Vector512.FusedMultiplyAdd(Vector512.Load(r1 + 3 * px), w, a2);
            a3 = Vector512.FusedMultiplyAdd(Vector512.Load(r1 + 4 * px), w, a3);
            w = Vector512.Load(fc + 7L * c);
            a0 = Vector512.FusedMultiplyAdd(Vector512.Load(r2 + 1 * px), w, a0);
            a1 = Vector512.FusedMultiplyAdd(Vector512.Load(r2 + 2 * px), w, a1);
            a2 = Vector512.FusedMultiplyAdd(Vector512.Load(r2 + 3 * px), w, a2);
            a3 = Vector512.FusedMultiplyAdd(Vector512.Load(r2 + 4 * px), w, a3);
            w = Vector512.Load(fc + 2L * c);
            a0 = Vector512.FusedMultiplyAdd(Vector512.Load(r0 + 2 * px), w, a0);
            a1 = Vector512.FusedMultiplyAdd(Vector512.Load(r0 + 3 * px), w, a1);
            a2 = Vector512.FusedMultiplyAdd(Vector512.Load(r0 + 4 * px), w, a2);
            a3 = Vector512.FusedMultiplyAdd(Vector512.Load(TR.On ? z + ch : r0 + 5 * px), w, a3);
            w = Vector512.Load(fc + 5L * c);
            a0 = Vector512.FusedMultiplyAdd(Vector512.Load(r1 + 2 * px), w, a0);
            a1 = Vector512.FusedMultiplyAdd(Vector512.Load(r1 + 3 * px), w, a1);
            a2 = Vector512.FusedMultiplyAdd(Vector512.Load(r1 + 4 * px), w, a2);
            a3 = Vector512.FusedMultiplyAdd(Vector512.Load(TR.On ? z + ch : r1 + 5 * px), w, a3);
            w = Vector512.Load(fc + 8L * c);
            a0 = Vector512.FusedMultiplyAdd(Vector512.Load(r2 + 2 * px), w, a0);
            a1 = Vector512.FusedMultiplyAdd(Vector512.Load(r2 + 3 * px), w, a1);
            a2 = Vector512.FusedMultiplyAdd(Vector512.Load(r2 + 4 * px), w, a2);
            a3 = Vector512.FusedMultiplyAdd(Vector512.Load(TR.On ? z + ch : r2 + 5 * px), w, a3);
            Clamp512(a0, lo, hi).Store(dst + ch);
            Clamp512(a1, lo, hi).Store(dst + c + ch);
            Clamp512(a2, lo, hi).Store(dst + 2L * c + ch);
            Clamp512(a3, lo, hi).Store(dst + 3L * c + ch);
        }
        if (ch < c)
        {
            // Channel tail: the generic interior block on the remaining channels.
            long* rel = stackalloc long[9];
            int* tapIx = stackalloc int[9];
            K3Taps(p0, p1, p2, px, rel, tapIx);
            Interior4Tail(p0, px, f, bias, dst, rel, tapIx, 9, c, ch, min, max);
        }
    }

    /// <summary>One output pixel, any position and depth multiplier: the valid taps in chain order; when a chain ends
    /// at -0 and taps were padded, again with every tap, the padded ones reading a zero buffer (like XNNPACK's
    /// indirection buffer), which only changes the sign of such zeros.</summary>
    private static void Edge(in Args a, float* inB, float* outRow, int iy0, int ox, int* tapIx, int* tapY, int* tapX,
        long* off, int* ix, int taps, int vl, Vector<float> vmin, Vector<float> vmax)
    {
        int ix0 = ox * a.Sw - a.PadW;
        int n = 0;
        for (int t = 0; t < taps; t++)
        {
            int iy = iy0 + tapY[t], xx = ix0 + tapX[t];
            if ((uint)iy >= (uint)a.InH || (uint)xx >= (uint)a.InW) continue;
            off[n] = ((long)iy * a.InW + xx) * a.InC;
            ix[n] = tapIx[t];
            n++;
        }
        float* dst = outRow + (long)ox * a.OutC;
        if (!Pixel(inB, a.Filter, a.Bias, dst, off, ix, n, a.OutC, a.Mult, vl, vmin, vmax, a.Min, a.Max) || n == taps) return;
        long zeroOff = (long)(ZeroBuffer(a.InC) - inB);
        n = 0;
        for (int t = 0; t < taps; t++)
        {
            int iy = iy0 + tapY[t], xx = ix0 + tapX[t];
            off[n] = (uint)iy >= (uint)a.InH || (uint)xx >= (uint)a.InW ? zeroOff : ((long)iy * a.InW + xx) * a.InC;
            ix[n] = tapIx[t];
            n++;
        }
        Pixel(inB, a.Filter, a.Bias, dst, off, ix, n, a.OutC, a.Mult, vl, vmin, vmax, a.Min, a.Max);
    }

    /// <summary>Returns whether a chain ended at -0 (before the clamp).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool Pixel(float* inB, float* f, float* bias, float* dst, long* inOff, int* tapIx, int n, int outC,
        int mult, int vl, Vector<float> vmin, Vector<float> vmax, float min, float max)
    {
        if (mult == 1)
        {
            int c = 0;
            var zero = Vector<uint>.Zero;
            if (Simd512.IsSupported)
            {
                var lo = Vector512.Create(min);
                var hi = Vector512.Create(max);
                var z512 = Vector512<uint>.Zero;
                // Four channel blocks at a time: four independent chains hide the multiply-add latency.
                for (; c <= outC - 64; c += 64)
                {
                    Vector512<float> c0 = default, c1 = default, c2 = default, c3 = default;
                    if (bias != null)
                    {
                        c0 = Vector512.Load(bias + c); c1 = Vector512.Load(bias + c + 16);
                        c2 = Vector512.Load(bias + c + 32); c3 = Vector512.Load(bias + c + 48);
                    }
                    for (int j = 0; j < n; j++)
                    {
                        float* x = inB + inOff[j] + c;
                        float* w = f + (long)tapIx[j] * outC + c;
                        c0 = Vector512.FusedMultiplyAdd(Vector512.Load(x), Vector512.Load(w), c0);
                        c1 = Vector512.FusedMultiplyAdd(Vector512.Load(x + 16), Vector512.Load(w + 16), c1);
                        c2 = Vector512.FusedMultiplyAdd(Vector512.Load(x + 32), Vector512.Load(w + 32), c2);
                        c3 = Vector512.FusedMultiplyAdd(Vector512.Load(x + 48), Vector512.Load(w + 48), c3);
                    }
                    z512 |= Vector512.Equals(c0.AsUInt32(), NegZero512) | Vector512.Equals(c1.AsUInt32(), NegZero512) |
                            Vector512.Equals(c2.AsUInt32(), NegZero512) | Vector512.Equals(c3.AsUInt32(), NegZero512);
                    Clamp512(c0, lo, hi).Store(dst + c);
                    Clamp512(c1, lo, hi).Store(dst + c + 16);
                    Clamp512(c2, lo, hi).Store(dst + c + 32);
                    Clamp512(c3, lo, hi).Store(dst + c + 48);
                }
                for (; c <= outC - 32; c += 32)
                {
                    Vector512<float> c0 = default, c1 = default;
                    if (bias != null) { c0 = Vector512.Load(bias + c); c1 = Vector512.Load(bias + c + 16); }
                    for (int j = 0; j < n; j++)
                    {
                        float* x = inB + inOff[j] + c;
                        float* w = f + (long)tapIx[j] * outC + c;
                        c0 = Vector512.FusedMultiplyAdd(Vector512.Load(x), Vector512.Load(w), c0);
                        c1 = Vector512.FusedMultiplyAdd(Vector512.Load(x + 16), Vector512.Load(w + 16), c1);
                    }
                    z512 |= Vector512.Equals(c0.AsUInt32(), NegZero512) | Vector512.Equals(c1.AsUInt32(), NegZero512);
                    Clamp512(c0, lo, hi).Store(dst + c);
                    Clamp512(c1, lo, hi).Store(dst + c + 16);
                }
                for (; c <= outC - 16; c += 16)
                {
                    var acc = bias != null ? Vector512.Load(bias + c) : Vector512<float>.Zero;
                    for (int j = 0; j < n; j++)
                        acc = Vector512.FusedMultiplyAdd(Vector512.Load(inB + inOff[j] + c), Vector512.Load(f + (long)tapIx[j] * outC + c), acc);
                    z512 |= Vector512.Equals(acc.AsUInt32(), NegZero512);
                    Clamp512(acc, lo, hi).Store(dst + c);
                }
                if (z512 != Vector512<uint>.Zero) zero = Vector<uint>.AllBitsSet;
            }
            for (; c <= outC - vl; c += vl)
            {
                var acc = bias != null ? Unsafe.ReadUnaligned<Vector<float>>(bias + c) : Vector<float>.Zero;
                for (int j = 0; j < n; j++)
                    acc = Vector.MultiplyAddEstimate(Unsafe.ReadUnaligned<Vector<float>>(inB + inOff[j] + c),
                        Unsafe.ReadUnaligned<Vector<float>>(f + (long)tapIx[j] * outC + c), acc);
                zero |= Vector.Equals(acc.As<float, uint>(), new Vector<uint>(0x80000000u));
                Unsafe.WriteUnaligned(dst + c, ClampV(acc, vmin, vmax));
            }
            bool anyZero = zero != Vector<uint>.Zero;
            for (; c < outC; c++)
            {
                float acc = bias != null ? bias[c] : 0f;
                for (int j = 0; j < n; j++) acc = MulAdd(inB[inOff[j] + c], f[(long)tapIx[j] * outC + c], acc);
                anyZero |= BitConverter.SingleToUInt32Bits(acc) == 0x80000000u;
                dst[c] = ClampS(acc, min, max);
            }
            return anyZero;
        }
        // Depth multiplier > 1: output channel oc reads input channel oc / mult (grouped IGEMM, row-major taps).
        bool z = false;
        for (int oc = 0; oc < outC; oc++)
        {
            int icn = oc / mult;
            float acc = bias != null ? bias[oc] : 0f;
            for (int j = 0; j < n; j++) acc = MulAdd(inB[inOff[j] + icn], f[(long)tapIx[j] * outC + oc], acc);
            z |= BitConverter.SingleToUInt32Bits(acc) == 0x80000000u;
            dst[oc] = ClampS(acc, min, max);
        }
        return z;
    }

    /// <summary>
    /// AArch64, 10 to 25 taps: xnn_f32_dwconv_minmax_ukernel_25p8c__neonfma_acc2 (src/configs/dwconv-config.c). The 25
    /// tap slots (column-major taps, then slots past the window that read the zero buffer with zero weights) alternate
    /// between two chains: p0 = bias + x0·k0 and the even slots (fused), p1 = x1·k1 (a product) and the odd slots
    /// (fused); then p0 + p1, vmaxq(·, min), vminq(·, max). Padded taps read the zero buffer like XNNPACK's indirection.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Acc2Rows(in Args a, int start, int end)
    {
        const int slots = MaxUnipassTaps;
        float* inData = a.In, f = a.Filter, bias = a.Bias;
        int inH = a.InH, inW = a.InW, inC = a.InC, fh = a.Fh, outH = a.OutH, outW = a.OutW, outC = a.OutC;
        int taps = a.Fh * a.Fw;
        float* zero = ZeroBuffer(Math.Max(inC, outC));
        float** xp = stackalloc float*[slots];
        float** wp = stackalloc float*[slots];
        var vmin = Vector128.Create(a.Min);
        var vmax = Vector128.Create(a.Max);
        for (int r = start; r < end; r++)
        {
            int b = r / outH, oy = r % outH;
            float* inB = inData + (long)b * inH * inW * inC;
            float* outRow = a.Out + ((long)b * outH + oy) * outW * outC;
            int iy0 = oy * a.Sh - a.PadH;
            for (int ox = 0; ox < outW; ox++)
            {
                int ix0 = ox * a.Sw - a.PadW;
                for (int t = 0; t < slots; t++)
                {
                    if (t >= taps) { xp[t] = zero; wp[t] = zero; continue; }
                    int kx = t / fh, ky = t % fh;
                    int iy = iy0 + ky * a.Dh, ix = ix0 + kx * a.Dw;
                    xp[t] = (uint)iy < (uint)inH && (uint)ix < (uint)inW ? inB + ((long)iy * inW + ix) * inC : zero;
                    wp[t] = f + (long)(ky * a.Fw + kx) * outC;
                }
                float* dst = outRow + (long)ox * outC;
                int c = 0;
                for (; c <= outC - 4; c += 4)
                {
                    var p0 = bias != null ? Vector128.Load(bias + c) : Vector128<float>.Zero;
                    p0 = AdvSimd.FusedMultiplyAdd(p0, Vector128.Load(xp[0] + c), Vector128.Load(wp[0] + c));
                    var p1 = AdvSimd.Multiply(Vector128.Load(xp[1] + c), Vector128.Load(wp[1] + c));
                    for (int t = 2; t < slots - 1; t += 2)
                    {
                        p0 = AdvSimd.FusedMultiplyAdd(p0, Vector128.Load(xp[t] + c), Vector128.Load(wp[t] + c));
                        p1 = AdvSimd.FusedMultiplyAdd(p1, Vector128.Load(xp[t + 1] + c), Vector128.Load(wp[t + 1] + c));
                    }
                    p0 = AdvSimd.FusedMultiplyAdd(p0, Vector128.Load(xp[slots - 1] + c), Vector128.Load(wp[slots - 1] + c));
                    AdvSimd.Min(AdvSimd.Max(AdvSimd.Add(p0, p1), vmin), vmax).Store(dst + c);
                }
                for (; c < outC; c++)
                {
                    float p0 = bias != null ? bias[c] : 0f;
                    p0 = MathF.FusedMultiplyAdd(xp[0][c], wp[0][c], p0);
                    float p1 = xp[1][c] * wp[1][c];
                    for (int t = 2; t < slots; t++)
                    {
                        if ((t & 1) == 0) p0 = MathF.FusedMultiplyAdd(xp[t][c], wp[t][c], p0);
                        else p1 = MathF.FusedMultiplyAdd(xp[t][c], wp[t][c], p1);
                    }
                    dst[c] = MathF.Min(MathF.Max(p0 + p1, a.Min), a.Max);
                }
            }
        }
    }

    /// <summary>Compile-time switches of the pixel-block kernels (the JIT specializes generic methods over structs).</summary>
    private interface IFlag { static abstract bool On { get; } }
    private struct FlagOn : IFlag { public static bool On => true; }
    private struct FlagOff : IFlag { public static bool On => false; }

    private static Vector512<uint> NegZero512 { [MethodImpl(MethodImplOptions.AggressiveInlining)] get => Vector512.Create(0x80000000u); }

    private static nint s_zeroPtr;
    private static int s_zeroLength;
    private static readonly object s_zeroLock = new();

    /// <summary>At least <paramref name="n"/> zeros (never freed or written; grows under a lock).</summary>
    private static float* ZeroBuffer(int n)
    {
        // The length is published after the pointer: a length read first guarantees a buffer at least that long.
        if (Volatile.Read(ref s_zeroLength) >= n) return (float*)Volatile.Read(ref s_zeroPtr);
        lock (s_zeroLock)
        {
            if (s_zeroLength < n)
            {
                int len = Math.Max(n, 1024);
                float* nz = (float*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)len * sizeof(float), 64);
                new Span<float>(nz, len).Clear();
                // Older buffers stay allocated: other threads may still read them.
                Volatile.Write(ref s_zeroPtr, (nint)nz);
                Volatile.Write(ref s_zeroLength, len);
            }
            // Port note: a plain read of s_zeroPtr here returned the old (null) value under arm64 (qemu, tier-0 code)
            // right after the Volatile.Write above; Volatile.Read returns the new one.
            return (float*)Volatile.Read(ref s_zeroPtr);
        }
    }

    // XNNPACK's dwconv clamp: avx512f / fma3 / avx: vmaxps(vmin, acc) then vminps(vmax, ·); sse: maxps(acc, vmin) then
    // minps(·, vmax) (they differ for NaN and, under FTZ, for a -0 accumulator).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Clamp512(Vector512<float> v, Vector512<float> lo, Vector512<float> hi) =>
        System.Runtime.Intrinsics.X86.Avx512F.Min(hi, System.Runtime.Intrinsics.X86.Avx512F.Max(lo, v));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<float> ClampV(Vector<float> v, Vector<float> lo, Vector<float> hi)
    {
        if (System.Runtime.Intrinsics.X86.Sse.IsSupported && !System.Runtime.Intrinsics.X86.Avx.IsSupported)
        {
            v = Vector.ConditionalSelect(Vector.GreaterThan(v, lo), v, lo);
            return Vector.ConditionalSelect(Vector.LessThan(v, hi), v, hi);
        }
        v = Vector.ConditionalSelect(Vector.GreaterThan(lo, v), lo, v);
        return Vector.ConditionalSelect(Vector.LessThan(hi, v), hi, v);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ClampS(float v, float lo, float hi)
    {
        if (System.Runtime.Intrinsics.X86.Sse.IsSupported && !System.Runtime.Intrinsics.X86.Avx.IsSupported)
        {
            v = v > lo ? v : lo;
            return v < hi ? v : hi;
        }
        v = lo > v ? lo : v;
        return hi < v ? hi : v;
    }

    /// <summary>The scalar chain step: fused where the vector path fuses (MultiplyAddEstimate's choice).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float MulAdd(float x, float w, float acc) =>
        Vector.IsHardwareAccelerated && System.Runtime.Intrinsics.X86.Fma.IsSupported || System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported
            ? MathF.FusedMultiplyAdd(x, w, acc)
            : x * w + acc;
}
