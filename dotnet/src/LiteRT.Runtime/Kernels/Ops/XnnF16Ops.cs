// Ports of the XNNPACK f16 operators the TFLite XNNPACK delegate defines under FORCE_FP16 (XnnFp16Plan), driving
// XNNPACK's own f16 micro-kernels (XnnF16Native):
//   src/subgraph/convolution-2d.c (a 1x1, one-group, unit-stride convolution without padding is a FULLY_CONNECTED),
//   src/operators/convolution-nhwc.c (micro-kernel choice: vmulcaddc for 1x1 depthwise without padding, unipass dwconv
//     for depthwise with at most 25 taps, otherwise grouped IGEMM; weights converted from the FP32 filter and bias),
//   src/indirection.c (xnn_indirection_init_conv2d: row-major taps; xnn_indirection_init_dwconv2d_compressed:
//     column-major taps), src/packing.cc (gemm goi / gio, conv goki, dwconv ghw, vmulcaddc packing),
//   src/operators/fully-connected-nc.c, batch-matrix-multiply-nc.c (dynamic right-hand side packed every run),
//   src/operators/binary-elementwise-nd.c (op / opc / ropc kernels; the fused activation is a clamp node after it),
//   src/operators/unary-elementwise-nc.c, average-pooling-nhwc.c (+ src/f16-avgpool/f16c.c.in, ported as code: passes
//     of 9 taps summed in f32 and stored as f16, the f16 1 / count multiplier), softmax-nc.c
//     (xnn_compute_floating_point_softmax: rmax, raddstoreexpminusmax, f16(1 / sum), vmulc), reduce-nd.c
//     (f32-accumulating rsum / rdsum into a workspace, then converted to f16).
// Port note: XNNPACK splits the work into tiles for its thread pool; every output is computed by one micro-kernel call
// either way, so the tiling does not change the results.
using System.Runtime.CompilerServices;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using LiteRT.Schema.Tflite;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal static unsafe partial class XnnF16Ops
{
    internal static TfLiteRegistration Wrap(TfLiteRegistration reg, XnnFp16Plan plan, XnnFp16Plan.NodeInfo info)
    {
        var w = reg.Clone();
        var prepare = reg.Prepare;
        w.Prepare = (c, n) => Prepare(c, n, prepare, plan, info);
        w.Invoke = (c, n) => Eval(c, n, plan, info);
        var free = reg.Free;
        w.Free = (c, d) =>
        {
            free?.Invoke(c, d);
            (info.State as IDisposable)?.Dispose();
            info.State = null;
        };
        return w;
    }

    private static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode node, KernelPrepareFn? original, XnnFp16Plan plan, XnnFp16Plan.NodeInfo info)
    {
        switch (info.Kind)
        {
            case XnnF16Kind.Conv2D:
            case XnnF16Kind.DepthwiseConv2D:
                return ConvF16.Prepare(c, node, plan, info);
            case XnnF16Kind.FullyConnected:
                return FcF16.Prepare(c, node, plan, info);
            case XnnF16Kind.Deconvolution:
            {
                var ds = original?.Invoke(c, node) ?? TfLiteStatus.Ok;
                return ds != TfLiteStatus.Ok ? ds : DeconvF16.Prepare(c, node, plan, info);
            }
            case XnnF16Kind.RmsNorm:
                return CompositeF16.PrepareRmsNorm(c, node, original);
        }
        // Output shapes from the builtin kernel's Prepare (no weights to pack for these).
        var s = original?.Invoke(c, node) ?? TfLiteStatus.Ok;
        if (s != TfLiteStatus.Ok) return s;
        return TfLiteStatus.Ok;
    }

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan, XnnFp16Plan.NodeInfo info)
    {
        using var ftz = XnnFpu.Enter(); // XNNPACK runs its operators with FTZ + DAZ (the f16 instructions ignore both)
        switch (info.Kind)
        {
            case XnnF16Kind.Conv2D:
            case XnnF16Kind.DepthwiseConv2D:
                ConvF16.Eval(c, node, plan, info);
                break;
            case XnnF16Kind.FullyConnected:
                FcF16.Eval(c, node, plan, info);
                break;
            case XnnF16Kind.BatchMatMul:
                BmmF16.Eval(c, node, plan, info);
                break;
            case XnnF16Kind.Binary:
                BinaryF16.Eval(c, node, plan, info);
                break;
            case XnnF16Kind.Unary:
                UnaryF16.Eval(c, node, plan, info);
                break;
            case XnnF16Kind.AveragePool:
                AvgPoolF16.Eval(c, node, plan, info);
                break;
            case XnnF16Kind.Softmax:
                SoftmaxF16.Eval(c, node, plan);
                break;
            case XnnF16Kind.Mean:
            case XnnF16Kind.Sum:
                ReduceF16.Eval(c, node, plan, info);
                break;
            case XnnF16Kind.Cast:
                ConvertF16.Cast(c, node, plan);
                break;
            case XnnF16Kind.Quantize:
                ConvertF16.Quantize(c, node, plan, info);
                break;
            case XnnF16Kind.Dequantize:
                ConvertF16.Dequantize(c, node, plan);
                break;
            case XnnF16Kind.Deconvolution:
                DeconvF16.Eval(c, node, plan, info);
                break;
            case XnnF16Kind.RmsNorm:
                CompositeF16.RmsNorm(c, node, plan);
                break;
            case XnnF16Kind.Swiglu:
                CompositeF16.Swiglu(c, node, plan, info);
                break;
            case XnnF16Kind.ResizeBilinear:
                ResizeF16.Eval(c, node, plan, info);
                break;
            default:
                throw new TfLiteException($"FORCE_FP16: no f16 operator for {info.Kind}.");
        }
        return TfLiteStatus.Ok;
    }

    internal static XnnF16Native.MinMax Bounds(float min, float max) => new() { Min = XnnF16Native.Half(min), Max = XnnF16Native.Half(max) };

    private static int ThreadsFor(CpuBackendContext ctx, long work) =>
        work < 1 << 15 ? 1 : (int)Math.Min(ctx.EffectiveNumThreads, Math.Max(1, work >> 15));

    // ---------------------------------------------------------------- CONV_2D / DEPTHWISE_CONV_2D

    private static class ConvF16
    {
        internal enum Path { Igemm, DwConv, Vmulcaddc, Gemm }

        internal sealed class State : IDisposable
        {
            public Path Path;
            public int DwIndex;
            public int Groups, GroupIn, GroupOut, Kh, Kw, Sh, Sw, Dh, Dw, PadTop, PadLeft;
            public int N, H, W, Cin, OH, OW, Cout;
            public readonly NativeScratch Packed = new(), Indirection = new(), Zero = new();
            public bool PackedDone;
            public nint PackedSource;
            public int IndirectionFor = -1; // hash of the shapes the indirection buffer was built for
            public int Mr;
            public bool OneRow;
            public void Dispose()
            {
                Packed.Dispose();
                Indirection.Dispose();
                Zero.Dispose();
            }
        }

        public static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan, XnnFp16Plan.NodeInfo info)
        {
            var st = info.State as State ?? new State();
            info.State = st;
            var input = GetInput(c, node, 0);
            var filter = GetInput(c, node, 1);
            var output = GetOutput(c, node, 0);
            int kh = filter.Dims[1], kw = filter.Dims[2];
            int sh, sw, dh, dw;
            TfLitePadding padding;
            if (info.Kind == XnnF16Kind.Conv2D)
            {
                var p = (TfLiteConvParams)node.BuiltinData!;
                (sh, sw, dh, dw, padding) = (p.StrideHeight, p.StrideWidth, p.DilationHeightFactor, p.DilationWidthFactor, p.Padding);
                st.Cout = filter.Dims[0];
                st.GroupIn = filter.Dims[3];
                st.Groups = input.Dims[3] / st.GroupIn;
                st.GroupOut = st.Cout / st.Groups;
            }
            else
            {
                var p = (TfLiteDepthwiseConvParams)node.BuiltinData!;
                (sh, sw, dh, dw, padding) = (p.StrideHeight, p.StrideWidth, p.DilationHeightFactor, p.DilationWidthFactor, p.Padding);
                st.Cout = filter.Dims[3];
                st.GroupIn = 1;
                st.Groups = input.Dims[3];
                st.GroupOut = st.Cout / st.Groups;
            }
            (st.Kh, st.Kw, st.Sh, st.Sw, st.Dh, st.Dw) = (kh, kw, sh, sw, dh, dw);
            st.N = input.Dims[0];
            st.H = input.Dims[1];
            st.W = input.Dims[2];
            st.Cin = input.Dims[3];
            var pad = PaddingUtil.ComputePaddingHeightWidth(sh, sw, dh, dw, st.H, st.W, kh, kw, padding, out int oh, out int ow);
            st.PadTop = pad.Height;
            st.PadLeft = pad.Width;
            st.OH = oh;
            st.OW = ow;
            int taps = kh * kw;
            var k = plan.Kernels!;
            bool anyPadding = false;
            if (padding == TfLitePadding.Same)
            {
                // TF SAME: total padding max((out - 1) * stride + effective kernel - in, 0) per axis.
                int padH = Math.Max((oh - 1) * sh + (kh - 1) * dh + 1 - st.H, 0), padW = Math.Max((ow - 1) * sw + (kw - 1) * dw + 1 - st.W, 0);
                anyPadding = padH != 0 || padW != 0;
            }
            // xnn_define_convolution_2d defines a FULLY_CONNECTED node for one group, a 1x1 kernel, unit stride and no
            // padding when the group has more than 2 input + output channels (the input pixels are the GEMM rows).
            if (st.Groups == 1 && taps == 1 && sh == 1 && sw == 1 && !anyPadding && st.GroupIn + st.GroupOut > 2) st.Path = Path.Gemm;
            else if (st.GroupIn == 1 && st.GroupOut == 1 && taps == 1 && sh == 1 && sw == 1 && !anyPadding) st.Path = Path.Vmulcaddc;
            else if (st.GroupIn == 1 && st.GroupOut == 1 && taps <= 25)
            {
                st.Path = Path.DwConv;
                st.DwIndex = taps <= 3 ? 0 : taps <= 4 ? 1 : taps <= 9 ? 2 : 3;
            }
            else st.Path = Path.Igemm;
            // convolution-nhwc.c: xnn_get_heuristic_mr_igemm of the output size of one image.
            st.Mr = k.HeuristicMr((long)oh * ow);
            st.OneRow = st.Mr == 1;
            st.PackedDone = false;
            if (IsConstantTensor(filter)) Pack(st, plan, node, info.Kind);
            node.Temporaries = [];
            output.Type = TfLiteType.Float32;
            return c.ResizeTensor(output, [st.N, oh, ow, st.Cout]);
        }

        private static void Pack(State st, XnnFp16Plan plan, TfLiteNode node, XnnF16Kind kind)
        {
            var k = plan.Kernels!;
            ushort* w = plan.Half(node.Inputs[1]);
            ushort* b = plan.Half(node.Inputs[2]);
            int taps = st.Kh * st.Kw;
            bool dwLayout = kind == XnnF16Kind.DepthwiseConv2D;
            switch (st.Path)
            {
                case Path.Vmulcaddc:
                {
                    int ct = XnnF16Kernels.VmulcaddcChannelTile, cpad = (st.Cout + ct - 1) / ct * ct;
                    var dst = (ushort*)st.Packed.Ensure((long)cpad * 2 * 2 + 64);
                    for (int c0 = 0; c0 < st.Cout; c0 += ct)
                    {
                        ushort* blk = dst + (long)c0 * 2;
                        for (int j = 0; j < ct; j++)
                        {
                            int ch = c0 + j;
                            // Conv2D filter [C, 1, 1, 1] and DEPTHWISE_CONV_2D [1, 1, 1, C] both hold channel ch at ch.
                            blk[j] = ch < st.Cout ? w[ch] : (ushort)0;
                            blk[ct + j] = ch < st.Cout ? b[ch] : (ushort)0;
                        }
                    }
                    break;
                }
                case Path.Gemm:
                {
                    // [Cout, 1, 1, Cin] (DEPTHWISE_CONV_2D with one input channel: [1, 1, 1, Cout], the same order).
                    var dst = (ushort*)st.Packed.Ensure(k.PackedGemmSize(st.Cout, st.Cin) * 2 + 64);
                    k.PackGemm(st.Cout, st.Cin, w, st.Cin, 1, b, dst);
                    break;
                }
                case Path.DwConv:
                {
                    var dst = (ushort*)st.Packed.Ensure(k.PackedDwConvSize(st.DwIndex, st.Cout) * 2 + 64);
                    if (dwLayout) k.PackDwConv(st.DwIndex, st.Cout, st.Kh, st.Kw, w, b, dst);
                    else
                    {
                        // A grouped CONV_2D with one channel per group: filter [C, kh, kw, 1] -> [1, kh, kw, C].
                        var tmp = new ushort[(long)taps * st.Cout];
                        for (int oc = 0; oc < st.Cout; oc++)
                            for (int t = 0; t < taps; t++) tmp[(long)t * st.Cout + oc] = w[(long)oc * taps + t];
                        fixed (ushort* pt = tmp) k.PackDwConv(st.DwIndex, st.Cout, st.Kh, st.Kw, pt, b, dst);
                    }
                    break;
                }
                default:
                {
                    long per = k.PackedConvSize(st.GroupOut, taps, st.GroupIn);
                    var dst = (ushort*)st.Packed.Ensure(per * st.Groups * 2 + 64);
                    if (dwLayout)
                    {
                        // DEPTHWISE_CONV_2D [1, kh, kw, C * mult]: group g's outputs are channels g * mult + j.
                        var tmp = new ushort[(long)st.GroupOut * taps];
                        for (int g = 0; g < st.Groups; g++)
                        {
                            for (int j = 0; j < st.GroupOut; j++)
                                for (int t = 0; t < taps; t++) tmp[(long)j * taps + t] = w[(long)t * st.Cout + g * st.GroupOut + j];
                            fixed (ushort* pt = tmp) k.PackConv(st.GroupOut, taps, 1, pt, b + g * st.GroupOut, dst + per * g);
                        }
                    }
                    else
                    {
                        for (int g = 0; g < st.Groups; g++)
                            k.PackConv(st.GroupOut, taps, st.GroupIn, w + (long)g * st.GroupOut * taps * st.GroupIn, b + g * st.GroupOut, dst + per * g);
                    }
                    break;
                }
            }
            st.PackedDone = true;
        }

        private static void BuildIndirection(State st, XnnFp16Plan plan)
        {
            int key = HashCode.Combine(st.N, st.H, st.W, st.Cin, st.OH, st.OW, (int)st.Path, st.Mr);
            if (st.IndirectionFor == key) return;
            int taps = st.Kh * st.Kw;
            long pixelBytes = (long)st.Cin * 2;
            var zero = (ushort*)st.Zero.Ensure((long)st.Cin * 2 + 256);
            new Span<byte>(zero, st.Cin * 2 + 256).Clear();
            if (st.Path == Path.Igemm)
            {
                long m = (long)st.N * st.OH * st.OW, tiles = (m + st.Mr - 1) / st.Mr;
                var ind = (nint*)st.Indirection.Ensure(tiles * taps * st.Mr * sizeof(nint) + 64);
                for (long tile = 0; tile < tiles; tile++)
                    for (int t = 0; t < taps; t++)
                    {
                        int ky = t / st.Kw, kx = t % st.Kw;
                        for (int r = 0; r < st.Mr; r++)
                        {
                            long px = Math.Min(tile * st.Mr + r, m - 1);
                            int ox = (int)(px % st.OW), oy = (int)(px / st.OW % st.OH), b = (int)(px / ((long)st.OW * st.OH));
                            int iy = oy * st.Sh - st.PadTop + ky * st.Dh, ix = ox * st.Sw - st.PadLeft + kx * st.Dw;
                            ind[(tile * taps + t) * st.Mr + r] = (uint)iy < (uint)st.H && (uint)ix < (uint)st.W
                                ? (nint)((((long)b * st.H + iy) * st.W + ix) * pixelBytes) : (nint)zero;
                        }
                    }
            }
            else if (st.Path == Path.DwConv)
            {
                int pt = XnnF16Kernels.DwPrimaryTiles[st.DwIndex];
                var ind = (nint*)st.Indirection.Ensure((long)st.OH * st.OW * pt * sizeof(nint) + 64);
                for (int oy = 0; oy < st.OH; oy++)
                    for (int ox = 0; ox < st.OW; ox++)
                        for (int t = 0; t < pt; t++)
                        {
                            nint v = (nint)zero;
                            if (t < taps)
                            {
                                int kx = t / st.Kh, ky = t % st.Kh; // column-major (xnn_indirection_init_dwconv2d_compressed)
                                int iy = oy * st.Sh - st.PadTop + ky * st.Dh, ix = ox * st.Sw - st.PadLeft + kx * st.Dw;
                                if ((uint)iy < (uint)st.H && (uint)ix < (uint)st.W) v = (nint)(((long)iy * st.W + ix) * pixelBytes);
                            }
                            ind[((long)oy * st.OW + ox) * pt + t] = v;
                        }
            }
            st.IndirectionFor = key;
        }

        private struct IgemmTask : IRangeTask
        {
            public XnnF16Kernels K;
            public ushort* In, W, Out, Zero;
            public nint* Ind;
            public long M, Tiles, PackedPerGroup;
            public int Mr, Taps, Kc, GroupOut, Cout, Groups, NChunks, NChunk;
            public bool OneRow;
            public XnnF16Native.MinMax P;

            public void Run(long start, long end)
            {
                var p = P;
                for (long task = start; task < end; task++)
                {
                    long chunk = task % NChunks, rest = task / NChunks;
                    long tile = rest % Tiles;
                    int g = (int)(rest / Tiles);
                    int n0 = (int)chunk * NChunk, nc = Math.Min(NChunk, GroupOut - n0);
                    long row0 = tile * Mr;
                    int mr = (int)Math.Min(Mr, M - row0);
                    int kp = K.PaddedK(Kc);
                    ushort* w = W + PackedPerGroup * g + (long)(n0 / K.Nr) * K.Nr * ((long)Taps * kp + 1);
                    K.Igemm(OneRow, mr, nc, Kc, Taps, (ushort**)(Ind + tile * Taps * Mr), w, Out + row0 * Cout + g * GroupOut + n0, Cout,
                        (nuint)(In + (long)g * Kc), Zero, &p);
                }
            }
        }

        private struct DwTask : IRangeTask
        {
            public XnnF16Kernels K;
            public ushort* In, W, Out, Zero;
            public nint* Ind;
            public int Index, C, OH, OW, H, Wd, Pt;
            public XnnF16Native.MinMax P;

            public void Run(long start, long end)
            {
                var p = P;
                for (long r = start; r < end; r++)
                {
                    int b = (int)(r / OH), oy = (int)(r % OH);
                    K.DwConv(Index, C, OW, (ushort**)(Ind + (long)oy * OW * Pt), W, Out + ((long)b * OH + oy) * OW * C,
                        Pt * sizeof(nint), 0, (nuint)(In + (long)b * H * Wd * C), Zero, &p);
                }
            }
        }

        public static void Eval(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan, XnnFp16Plan.NodeInfo info)
        {
            var st = (State)info.State!;
            var k = plan.Kernels!;
            var filter = GetInput(c, node, 1);
            if (!st.PackedDone || (!IsConstantTensor(filter) && st.PackedSource != (nint)filter.Data))
            {
                Pack(st, plan, node, info.Kind);
                st.PackedSource = (nint)filter.Data;
            }
            var act = info.Kind == XnnF16Kind.Conv2D ? ((TfLiteConvParams)node.BuiltinData!).Activation
                : ((TfLiteDepthwiseConvParams)node.BuiltinData!).Activation;
            XnnActivationRange(node, act, out float min, out float max);
            var bounds = Bounds(min, max);
            ushort* x = plan.Half(node.Inputs[0]);
            int outT = node.Outputs[0];
            ushort* y = plan.HalfOut(outT);
            var ctx = c.CpuBackendContext;
            long m = (long)st.N * st.OH * st.OW;
            switch (st.Path)
            {
                case Path.Gemm:
                    Gemm(k, ctx, m, st.Cout, st.Cin, x, st.Cin, (ushort*)st.Packed.Ptr, y, st.Cout, bounds);
                    break;
                case Path.Vmulcaddc:
                {
                    var p = bounds;
                    k.Vmulcaddc((int)m, st.Cout, x, st.Cout, (ushort*)st.Packed.Ptr, y, st.Cout, &p);
                    break;
                }
                case Path.DwConv:
                {
                    BuildIndirection(st, plan);
                    var t = new DwTask
                    {
                        K = k, In = x, W = (ushort*)st.Packed.Ptr, Out = y, Zero = (ushort*)st.Zero.Ptr, Ind = (nint*)st.Indirection.Ptr,
                        Index = st.DwIndex, C = st.Cout, OH = st.OH, OW = st.OW, H = st.H, Wd = st.W, Pt = XnnF16Kernels.DwPrimaryTiles[st.DwIndex],
                        P = bounds,
                    };
                    long rows = (long)st.N * st.OH;
                    int threads = ThreadsFor(ctx, m * st.Cout * st.Kh * st.Kw);
                    if (threads > 1 && rows > 1) ctx.ExecuteRanges((int)Math.Min(threads, rows), rows, ref t);
                    else t.Run(0, rows);
                    break;
                }
                default:
                {
                    BuildIndirection(st, plan);
                    int taps = st.Kh * st.Kw;
                    long tiles = (m + st.Mr - 1) / st.Mr;
                    int threads = ThreadsFor(ctx, m * st.Cout * taps * st.GroupIn);
                    // Column chunks of whole panels when there are few row tiles.
                    int panels = (st.GroupOut + k.Nr - 1) / k.Nr;
                    int chunks = threads > 1 && tiles * st.Groups < threads * 2 ? Math.Min(panels, threads) : 1;
                    int perChunk = (panels + chunks - 1) / chunks * k.Nr;
                    chunks = (st.GroupOut + perChunk - 1) / perChunk;
                    var t = new IgemmTask
                    {
                        K = k, In = x, W = (ushort*)st.Packed.Ptr, Out = y, Zero = (ushort*)st.Zero.Ptr, Ind = (nint*)st.Indirection.Ptr,
                        M = m, Tiles = tiles, PackedPerGroup = k.PackedConvSize(st.GroupOut, taps, st.GroupIn), Mr = st.Mr, Taps = taps,
                        Kc = st.GroupIn, GroupOut = st.GroupOut, Cout = st.Cout, Groups = st.Groups, NChunks = chunks, NChunk = perChunk,
                        OneRow = st.OneRow, P = bounds,
                    };
                    long total = tiles * st.Groups * chunks;
                    if (threads > 1 && total > 1) ctx.ExecuteRanges((int)Math.Min(threads, total), total, ref t);
                    else t.Run(0, total);
                    break;
                }
            }
            plan.Commit(outT);
        }
    }

    // ---------------------------------------------------------------- FULLY_CONNECTED

    private static class FcF16
    {
        internal sealed class State : IDisposable
        {
            public readonly NativeScratch Packed = new();
            public int N, K;
            public bool PackedDone;
            public nint PackedSource;
            /// <summary>Runtime weights or bias (DYNAMIC_FULLY_CONNECTED): XNNPACK's dynamic fully connected operator packs
            /// them on every run.</summary>
            public bool Dynamic;
            public void Dispose() => Packed.Dispose();
        }

        public static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan, XnnFp16Plan.NodeInfo info)
        {
            var st = info.State as State ?? new State();
            info.State = st;
            var p = (TfLiteFullyConnectedParams)node.BuiltinData!;
            var input = GetInput(c, node, 0);
            var filter = GetInput(c, node, 1);
            var output = GetOutput(c, node, 0);
            st.N = filter.Dims[0];
            st.K = filter.Dims[1];
            Ensure(st.K > 0 && input.NumElements % st.K == 0);
            long m = input.NumElements / st.K;
            st.PackedDone = false;
            var bias = node.Inputs.Length > 2 && node.Inputs[2] >= 0 ? GetInput(c, node, 2) : null;
            static bool Static(TfLiteTensor t) => IsConstantTensor(t) || t.QuasiStatic;
            st.Dynamic = !Static(filter) || (bias != null && !Static(bias));
            if (IsConstantTensor(filter) && !st.Dynamic) Pack(st, plan, node);
            node.Temporaries = [];
            output.Type = TfLiteType.Float32;
            int[] shape;
            if (p.KeepNumDims)
            {
                shape = (int[])input.Dims.Clone();
                shape[^1] = st.N;
            }
            else shape = [(int)m, st.N];
            return c.ResizeTensor(output, shape);
        }

        private static void Pack(State st, XnnFp16Plan plan, TfLiteNode node)
        {
            var k = plan.Kernels!;
            ushort* w = plan.Half(node.Inputs[1]);
            ushort* b = node.Inputs.Length > 2 && node.Inputs[2] >= 0 ? plan.Half(node.Inputs[2]) : null;
            var dst = (ushort*)st.Packed.Ensure(k.PackedGemmSize(st.N, st.K) * 2 + 64);
            k.PackGemm(st.N, st.K, w, st.K, 1, b, dst);
            st.PackedDone = true;
        }

        public static void Eval(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan, XnnFp16Plan.NodeInfo info)
        {
            var st = (State)info.State!;
            var filter = GetInput(c, node, 1);
            if (st.Dynamic || !st.PackedDone || (!IsConstantTensor(filter) && st.PackedSource != (nint)filter.Data))
            {
                Pack(st, plan, node);
                st.PackedSource = (nint)filter.Data;
            }
            var p = (TfLiteFullyConnectedParams)node.BuiltinData!;
            XnnActivationRange(node, p.Activation, out float min, out float max);
            long m = GetInput(c, node, 0).NumElements / st.K;
            ushort* x = plan.Half(node.Inputs[0]);
            ushort* y = plan.HalfOut(node.Outputs[0]);
            Gemm(plan.Kernels!, c.CpuBackendContext, m, st.N, st.K, x, st.K, (ushort*)st.Packed.Ptr, y, st.N, Bounds(min, max));
            plan.Commit(node.Outputs[0]);
        }
    }

    private struct GemmTask : IRangeTask
    {
        public XnnF16Kernels K;
        public ushort* A, W, C;
        public long M, Tiles;
        public int N, Kc, Mr, NChunks, NChunk;
        public long AStride, CStride;
        public bool OneRow;
        public XnnF16Native.MinMax P;

        public void Run(long start, long end)
        {
            var p = P;
            int kp = K.PaddedK(Kc);
            for (long task = start; task < end; task++)
            {
                long chunk = task % NChunks, tile = task / NChunks;
                int n0 = (int)chunk * NChunk, nc = Math.Min(NChunk, N - n0);
                long row0 = tile * Mr;
                int mr = (int)Math.Min(Mr, M - row0);
                K.Gemm(OneRow, mr, nc, Kc, A + row0 * AStride, AStride, W + (long)(n0 / K.Nr) * K.Nr * (kp + 1), C + row0 * CStride + n0, CStride, &p);
            }
        }
    }

    /// <summary>C[m][n] = A[m][k] x packed (XnnF16Kernels.PackGemm), the 1-row kernel for a 1-row GEMM.</summary>
    internal static void Gemm(XnnF16Kernels k, CpuBackendContext ctx, long m, int n, int kc, ushort* a, long aStride, ushort* packed,
        ushort* c, long cStride, XnnF16Native.MinMax bounds)
    {
        bool oneRow = m == 1;
        int mr = oneRow ? 1 : k.Mr;
        long tiles = (m + mr - 1) / mr;
        int threads = ThreadsFor(ctx, m * n * kc);
        int panels = (n + k.Nr - 1) / k.Nr;
        int chunks = threads > 1 && tiles < threads * 2 ? Math.Min(panels, threads) : 1;
        int perChunk = (panels + chunks - 1) / chunks * k.Nr;
        chunks = (n + perChunk - 1) / perChunk;
        var t = new GemmTask
        {
            K = k, A = a, W = packed, C = c, M = m, Tiles = tiles, N = n, Kc = kc, Mr = mr, NChunks = chunks, NChunk = perChunk,
            AStride = aStride, CStride = cStride, OneRow = oneRow, P = bounds,
        };
        long total = tiles * chunks;
        if (threads > 1 && total > 1) ctx.ExecuteRanges((int)Math.Min(threads, total), total, ref t);
        else t.Run(0, total);
    }

    // ---------------------------------------------------------------- BATCH_MATMUL (runtime right-hand side)

    private static class BmmF16
    {
        internal sealed class State : IDisposable
        {
            public readonly NativeScratch Packed = new(), Transposed = new();
            public void Dispose()
            {
                Packed.Dispose();
                Transposed.Dispose();
            }
        }

        public static void Eval(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan, XnnFp16Plan.NodeInfo info)
        {
            var st = info.State as State ?? new State();
            info.State = st;
            var p = (TfLiteBatchMatMulParams)node.BuiltinData!;
            var lhs = GetInput(c, node, 0);
            var rhs = GetInput(c, node, 1);
            var output = GetOutput(c, node, 0);
            var k = plan.Kernels!;
            int ra = lhs.Dims.Length, rb = rhs.Dims.Length, ro = output.Dims.Length;
            int m = p.AdjX ? lhs.Dims[ra - 1] : lhs.Dims[ra - 2];
            int kk = p.AdjX ? lhs.Dims[ra - 2] : lhs.Dims[ra - 1];
            int n = p.AdjY ? rhs.Dims[rb - 2] : rhs.Dims[rb - 1];
            ushort* a = plan.Half(node.Inputs[0]);
            ushort* b = plan.Half(node.Inputs[1]);
            ushort* y = plan.HalfOut(node.Outputs[0]);
            long aBatches = lhs.NumElements / ((long)m * kk), bBatches = rhs.NumElements / ((long)kk * n);
            if (p.AdjX)
            {
                // The delegate transposes the left-hand side first (a static_transpose node: exact).
                var t = (ushort*)st.Transposed.Ensure(lhs.NumElements * 2 + 128);
                for (long bi = 0; bi < aBatches; bi++)
                    for (int i = 0; i < m; i++)
                        for (int j = 0; j < kk; j++) t[(bi * m + i) * kk + j] = a[(bi * kk + j) * m + i];
                a = t;
            }
            long per = k.PackedGemmSize(n, kk);
            var packed = (ushort*)st.Packed.Ensure(per * bBatches * 2 + 64);
            for (long bi = 0; bi < bBatches; bi++)
            {
                ushort* src = b + bi * kk * n;
                // gio for [K][N] (x16_packw_gemm_gio), goi for the transposed [N][K].
                if (p.AdjY) k.PackGemm(n, kk, src, kk, 1, null, packed + per * bi);
                else k.PackGemm(n, kk, src, 1, n, null, packed + per * bi);
            }
            // Output batch index -> lhs / rhs batch (numpy broadcasting of the batch dimensions).
            Span<int> od = stackalloc int[Math.Max(ro - 2, 1)];
            int nb = ro - 2;
            long outBatches = 1;
            for (int i = 0; i < nb; i++) outBatches *= od[i] = output.Dims[i];
            var bounds = Bounds(float.NegativeInfinity, float.PositiveInfinity);
            for (long ob = 0; ob < outBatches; ob++)
            {
                long ai = 0, bi2 = 0, rem = ob;
                long aMul = 1, bMul = 1;
                for (int d = nb - 1; d >= 0; d--)
                {
                    int idx = (int)(rem % od[d]);
                    rem /= od[d];
                    int da = d - (nb - (ra - 2)), db = d - (nb - (rb - 2));
                    if (da >= 0) { int sz = lhs.Dims[da]; ai += (sz == 1 ? 0 : idx) * aMul; aMul *= sz; }
                    if (db >= 0) { int sz = rhs.Dims[db]; bi2 += (sz == 1 ? 0 : idx) * bMul; bMul *= sz; }
                }
                Gemm(k, c.CpuBackendContext, m, n, kk, a + ai * m * kk, kk, packed + per * bi2, y + ob * m * n, n, bounds);
            }
            plan.Commit(node.Outputs[0]);
        }
    }

    // ---------------------------------------------------------------- binary elementwise

    private static class BinaryF16
    {
        public static void Eval(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan, XnnFp16Plan.NodeInfo info)
        {
            var op = info.Op switch
            {
                BuiltinOperator.Add => XnnF16Native.BinaryOp.Add,
                BuiltinOperator.Sub => XnnF16Native.BinaryOp.Sub,
                BuiltinOperator.Mul => XnnF16Native.BinaryOp.Mul,
                BuiltinOperator.Div => XnnF16Native.BinaryOp.Div,
                BuiltinOperator.Maximum => XnnF16Native.BinaryOp.Max,
                BuiltinOperator.Minimum => XnnF16Native.BinaryOp.Min,
                BuiltinOperator.Prelu => XnnF16Native.BinaryOp.Prelu,
                _ => XnnF16Native.BinaryOp.SquaredDifference,
            };
            var act = node.BuiltinData switch
            {
                TfLiteAddParams p => p.Activation, TfLiteSubParams p => p.Activation, TfLiteMulParams p => p.Activation,
                TfLiteDivParams p => p.Activation, _ => TfLiteFusedActivation.None,
            };
            var a = GetInput(c, node, 0);
            var b = GetInput(c, node, 1);
            var o = GetOutput(c, node, 0);
            var k = plan.Kernels!;
            ushort* pa = plan.Half(node.Inputs[0]);
            ushort* pb = plan.Half(node.Inputs[1]);
            ushort* py = plan.HalfOut(node.Outputs[0]);
            Broadcast(k, op, a.Dims, b.Dims, o.Dims, pa, pb, py);
            if (act != TfLiteFusedActivation.None)
            {
                // xnn_define_binary with output bounds adds a clamp node after the operator.
                CalculateActivationRange(act, true, out float min, out float max);
                var mm = Bounds(min, max);
                k.Unary(XnnF16Native.UnaryOp.Clamp, o.NumElements, py, py, (ushort*)&mm);
            }
            plan.Commit(node.Outputs[0]);
        }

        /// <summary>y = op(a, b) with numpy broadcasting: rows of the innermost dimension with the op kernel, or opc /
        /// ropc where one side is a single element along it.</summary>
        internal static void Broadcast(XnnF16Kernels k, XnnF16Native.BinaryOp op, int[] da, int[] db, int[] dout, ushort* a, ushort* b, ushort* y)
        {
            int r = dout.Length;
            long total = 1;
            foreach (int d in dout) total *= d;
            if (total == 0) return;
            if (r == 0) { k.Binary(op, 0, 1, a, b, y); return; }
            Span<long> sa = stackalloc long[r], sb = stackalloc long[r];
            long ma = 1, mb = 1;
            for (int i = r - 1; i >= 0; i--)
            {
                int ia = i - (r - da.Length), ib = i - (r - db.Length);
                int na = ia >= 0 ? da[ia] : 1, nb = ib >= 0 ? db[ib] : 1;
                sa[i] = na == 1 ? 0 : ma;
                sb[i] = nb == 1 ? 0 : mb;
                ma *= na;
                mb *= nb;
            }
            long aCount = ma, bCount = mb;
            int inner = dout[r - 1];
            if (aCount == total && bCount == total) { k.Binary(op, 0, total, a, b, y); return; }
            if (bCount == 1) { k.Binary(op, 1, total, a, b, y); return; }
            if (aCount == 1) { k.Binary(op, 2, total, b, a, y); return; }
            long rows = total / inner;
            Span<int> idx = stackalloc int[r];
            for (long row = 0; row < rows; row++)
            {
                long rem = row, oa = 0, ob = 0;
                for (int i = r - 2; i >= 0; i--)
                {
                    long v = rem % dout[i];
                    rem /= dout[i];
                    oa += v * sa[i];
                    ob += v * sb[i];
                }
                ushort* ra = a + oa, rb = b + ob, ry = y + row * inner;
                bool aRow = sa[r - 1] != 0, bRow = sb[r - 1] != 0;
                if (aRow && bRow) k.Binary(op, 0, inner, ra, rb, ry);
                else if (aRow) k.Binary(op, 1, inner, ra, rb, ry);
                else if (bRow) k.Binary(op, 2, inner, rb, ra, ry);
                else k.Binary(op, 0, 1, ra, rb, ry);
            }
        }
    }

    // ---------------------------------------------------------------- unary elementwise

    private static class UnaryF16
    {
        public static void Eval(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan, XnnFp16Plan.NodeInfo info)
        {
            var k = plan.Kernels!;
            var input = GetInput(c, node, 0);
            ushort* x = plan.Half(node.Inputs[0]);
            ushort* y = plan.HalfOut(node.Outputs[0]);
            long n = input.NumElements;
            ushort* prm = stackalloc ushort[4];
            var op = info.Unary;
            switch (op)
            {
                case XnnF16Native.UnaryOp.Clamp:
                {
                    float min, max;
                    if (node.BuiltinData is TfLitePoolParams pp) XnnActivationRange(node, pp.Activation, out min, out max);
                    else (min, max) = info.Op switch
                    {
                        BuiltinOperator.Relu => (0f, float.PositiveInfinity),
                        BuiltinOperator.Relu6 => (0f, 6f),
                        BuiltinOperator.ReluN1To1 => (-1f, 1f),
                        _ => (float.NegativeInfinity, float.PositiveInfinity),
                    };
                    prm[0] = XnnF16Native.Half(min);
                    prm[1] = XnnF16Native.Half(max);
                    break;
                }
                case XnnF16Native.UnaryOp.LeakyRelu:
                    prm[0] = XnnF16Native.Half(((TfLiteLeakyReluParams)node.BuiltinData!).Alpha);
                    break;
                case XnnF16Native.UnaryOp.Elu:
                    // xnn_init_f16_elu_scalar_params(prescale 1, alpha 1, beta 1).
                    prm[0] = prm[1] = prm[2] = XnnF16Native.Half(1.0f);
                    break;
            }
            if (n > 0) k.Unary(op, n, x, y, prm);
            plan.Commit(node.Outputs[0]);
        }
    }

    // ---------------------------------------------------------------- AVERAGE_POOL_2D

    private static class AvgPoolF16
    {
        /// <summary>One pooling pass's indirection (taps of every output pixel of one batch image, column-major: the
        /// input offset in bytes, or the zero buffer) and per-pixel multipliers f16(1 / valid taps).</summary>
        internal sealed class Pass : IDisposable
        {
            public readonly NativeScratch Ind = new(), Mult = new();
            public int Key = -1;
            public void Dispose()
            {
                Ind.Dispose();
                Mult.Dispose();
            }
        }

        internal sealed class State : IDisposable
        {
            public readonly NativeScratch Mid = new(), Zero = new();
            public readonly Pass First = new(), Second = new();
            public void Dispose()
            {
                Mid.Dispose();
                Zero.Dispose();
                First.Dispose();
                Second.Dispose();
            }
        }

        public static void Eval(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan, XnnFp16Plan.NodeInfo info)
        {
            var st = info.State as State ?? new State();
            info.State = st;
            var p = (TfLitePoolParams)node.BuiltinData!;
            var input = GetInput(c, node, 0);
            var output = GetOutput(c, node, 0);
            int b = input.Dims[0], h = input.Dims[1], w = input.Dims[2], ch = input.Dims[3];
            int oh = output.Dims[1], ow = output.Dims[2];
            var pad = PaddingUtil.ComputePaddingHeightWidth(p.StrideHeight, p.StrideWidth, 1, 1, h, w, p.FilterHeight, p.FilterWidth,
                p.Padding, out _, out _);
            XnnActivationRange(node, p.Activation, out float min, out float max);
            ushort* x = plan.Half(node.Inputs[0]);
            ushort* y = plan.HalfOut(node.Outputs[0]);
            var zero = (ushort*)st.Zero.Ensure((long)ch * 2 + 256);
            new Span<byte>(zero, ch * 2 + 256).Clear();
            var k = plan.Kernels!;
            var ctx = c.CpuBackendContext;
            if (!XnnAvgPool.ShouldDecompose(p.FilterHeight, p.FilterWidth, p.StrideHeight, p.StrideWidth, h, w, p.Padding == TfLitePadding.Same,
                    out bool horizontalFirst))
            {
                Pool(k, ctx, st.First, zero, x, y, b, h, w, ch, p.FilterHeight, p.FilterWidth, p.StrideHeight, p.StrideWidth, pad.Height, pad.Width,
                    oh, ow, min, max);
            }
            else if (horizontalFirst)
            {
                // decompose_separable_pooling_node: pass 1 unclamped, pass 2 with the activation; the intermediate is f16.
                var mid = (ushort*)st.Mid.Ensure((long)b * h * ow * ch * 2 + 128);
                Pool(k, ctx, st.First, zero, x, mid, b, h, w, ch, 1, p.FilterWidth, 1, p.StrideWidth, 0, pad.Width, h, ow,
                    float.NegativeInfinity, float.PositiveInfinity);
                Pool(k, ctx, st.Second, zero, mid, y, b, h, ow, ch, p.FilterHeight, 1, p.StrideHeight, 1, pad.Height, 0, oh, ow, min, max);
            }
            else
            {
                var mid = (ushort*)st.Mid.Ensure((long)b * oh * w * ch * 2 + 128);
                Pool(k, ctx, st.First, zero, x, mid, b, h, w, ch, p.FilterHeight, 1, p.StrideHeight, 1, pad.Height, 0, oh, w,
                    float.NegativeInfinity, float.PositiveInfinity);
                Pool(k, ctx, st.Second, zero, mid, y, b, oh, w, ch, 1, p.FilterWidth, 1, p.StrideWidth, 0, pad.Width, oh, ow, min, max);
            }
            plan.Commit(node.Outputs[0]);
        }

        private struct PoolTask : IRangeTask
        {
            public XnnF16Kernels K;
            public ushort* In, Out, Zero, Mult;
            public nint* Ind;
            public int InH, InW, C, OutH, OutW, Taps;
            public ushort Min, Max;

            public void Run(long start, long end)
            {
                ushort* prm = stackalloc ushort[4];
                prm[0] = 0x3C00; // the per-pixel multipliers replace the scale
                prm[1] = Min;
                prm[2] = Max;
                for (long r = start; r < end; r++)
                {
                    int bb = (int)(r / OutH), oy = (int)(r % OutH);
                    K.AvgPool(OutW, Taps, C, (ushort**)(Ind + (long)oy * OutW * Taps), (nuint)(In + (long)bb * InH * InW * C), Zero,
                        Mult + (long)oy * OutW, Out + ((long)bb * OutH + oy) * OutW * C, (nuint)(Taps * sizeof(nint)), (nuint)(C * 2), prm);
                }
            }
        }

        /// <summary>XNNPACK's average pooling with xnn_f16_avgpool_minmax_ukernel_9p (taps column-major, the zero buffer for
        /// padded taps; the multiplier f16(1 / valid taps): TF SAME counts only the taps inside the input, otherwise
        /// every window is whole), one micro-kernel call per output row.</summary>
        internal static void Pool(XnnF16Kernels k, CpuBackendContext ctx, Pass pass, ushort* zero, ushort* input, ushort* output, int batches,
            int inH, int inW, int c, int kh, int kw, int sh, int sw, int padTop, int padLeft, int outH, int outW, float min, float max)
        {
            int taps = kh * kw;
            int key = HashCode.Combine(HashCode.Combine(inH, inW, c, kh, kw), HashCode.Combine(sh, sw, padTop, padLeft, outH, outW), (nint)zero);
            if (pass.Key != key)
            {
                var ind = (nint*)pass.Ind.Ensure((long)outH * outW * taps * sizeof(nint) + 64);
                var mult = (ushort*)pass.Mult.Ensure((long)outH * outW * 2 + 64);
                for (int oy = 0; oy < outH; oy++)
                    for (int ox = 0; ox < outW; ox++)
                    {
                        int y0 = oy * sh - padTop, x0 = ox * sw - padLeft;
                        int ys = Math.Max(y0, 0), ye = Math.Min(y0 + kh, inH), xs = Math.Max(x0, 0), xe = Math.Min(x0 + kw, inW);
                        mult[(long)oy * outW + ox] = XnnF16Native.Half(1.0f / (float)((ye - ys) * (xe - xs)));
                        nint* e = ind + ((long)oy * outW + ox) * taps;
                        for (int t = 0; t < taps; t++)
                        {
                            int iy = y0 + t % kh, ix = x0 + t / kh;
                            e[t] = (uint)iy < (uint)inH && (uint)ix < (uint)inW ? (nint)(((long)iy * inW + ix) * c * 2) : (nint)zero;
                        }
                    }
                pass.Key = key;
            }
            var task = new PoolTask
            {
                K = k, In = input, Out = output, Zero = zero, Mult = (ushort*)pass.Mult.Ptr, Ind = (nint*)pass.Ind.Ptr, InH = inH, InW = inW, C = c,
                OutH = outH, OutW = outW, Taps = taps, Min = XnnF16Native.Half(min), Max = XnnF16Native.Half(max),
            };
            long rows = (long)batches * outH;
            int threads = ThreadsFor(ctx, rows * outW * taps * c);
            if (threads > 1 && rows > 1) ctx.ExecuteRanges((int)Math.Min(threads, rows), rows, ref task);
            else task.Run(0, rows);
        }
    }

    // ---------------------------------------------------------------- SOFTMAX

    private static class SoftmaxF16
    {
        public static void Eval(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan)
        {
            var k = plan.Kernels!;
            var input = GetInput(c, node, 0);
            int n = input.Dims.Length == 0 ? 1 : input.Dims[^1];
            long rows = n == 0 ? 0 : input.NumElements / n;
            ushort* x = plan.Half(node.Inputs[0]);
            ushort* y = plan.HalfOut(node.Outputs[0]);
            for (long r = 0; r < rows; r++)
            {
                ushort* xr = x + r * n, yr = y + r * n;
                // rmax from -inf: vmaxph keeps the larger (exact).
                float mx = float.NegativeInfinity;
                ushort mbits = 0xFC00;
                for (int i = 0; i < n; i++)
                {
                    float v = (float)BitConverter.UInt16BitsToHalf(xr[i]);
                    if (v > mx) { mx = v; mbits = xr[i]; }
                }
                float sum = k.RaddStoreExpMinusMax(n, xr, mbits, yr);
                ushort scale = XnnF16Native.Half(1.0f / sum); // compute_reciprocal_f16
                k.Binary(XnnF16Native.BinaryOp.Mul, 1, n, yr, &scale, yr);
            }
            plan.Commit(node.Outputs[0]);
        }
    }

    // ---------------------------------------------------------------- MEAN / SUM

    private static class ReduceF16
    {
        internal sealed class State : IDisposable
        {
            public readonly NativeScratch Workspace = new(), Zero = new();
            public void Dispose()
            {
                Workspace.Dispose();
                Zero.Dispose();
            }
        }

        public static void Eval(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan, XnnFp16Plan.NodeInfo info)
        {
            var st = info.State as State ?? new State();
            info.State = st;
            var k = plan.Kernels!;
            var input = GetInput(c, node, 0);
            var axes = GetInput(c, node, 1);
            var output = GetOutput(c, node, 0);
            int rank = input.Dims.Length;
            Span<bool> reduced = stackalloc bool[Math.Max(rank, 1)];
            int* ax = (int*)axes.Data;
            for (long i = 0; i < axes.NumElements; i++)
            {
                int a = ax[i];
                if (a < 0) a += rank;
                reduced[a] = true;
            }
            Span<long> s = stackalloc long[6];
            XnnReduce.Normalize(input.Dims, reduced[..rank], s, out bool contiguous, out long count);
            float scale = info.Kind == XnnF16Kind.Mean ? 1.0f / count : 1.0f;
            ushort* x = plan.Half(node.Inputs[0]);
            ushort* y = plan.HalfOut(node.Outputs[0]);
            long outputs = output.NumElements;
            var ws = (float*)st.Workspace.Ensure(Math.Max(outputs, 1) * 4 + 64);
            new Span<float>(ws, (int)outputs).Clear();
            if (contiguous)
            {
                long st4 = s[5], st3 = s[4] * st4, st2 = s[3] * st3, st1 = s[2] * st2, st0 = s[1] * st1;
                for (long o = 0; o < outputs; o++)
                {
                    long i4 = o % s[4], i2 = o / s[4] % s[2], i0 = o / (s[4] * s[2]);
                    for (long i1 = 0; i1 < s[1]; i1++)
                        for (long i3 = 0; i3 < s[3]; i3++)
                            k.Rsum(s[5], x + i0 * st0 + i1 * st1 + i2 * st2 + i3 * st3 + i4 * st4, ws + o, scale);
                }
            }
            else
            {
                long st4 = s[5], st3 = s[4] * st4, st2 = s[3] * st3, st1 = s[2] * st2, st0 = s[1] * st1;
                var zero = (ushort*)st.Zero.Ensure(s[5] * 2 + 256);
                new Span<byte>(zero, (int)(s[5] * 2 + 256)).Clear();
                for (long i1 = 0; i1 < s[1]; i1++)
                    for (long i3 = 0; i3 < s[3]; i3++)
                        k.Rdsum(s[5], s[4], s[2], s[0], x + i1 * st1 + i3 * st3, st4 * 2, st2 * 2, st0 * 2, zero, ws + (i1 * s[3] + i3) * s[5], scale);
            }
            XnnF16Native.FromF32(plan.Tier, ws, y, outputs);
            plan.Commit(node.Outputs[0]);
        }
    }
}
