// Ports of the XNNPACK f16 operators the TFLite XNNPACK delegate defines under FORCE_FP16 for the converts, the
// deconvolutions and the odml composites (XnnFp16Plan):
//   tflite/delegates/xnnpack/xnnpack_delegate.cc (VisitUnaryNode: CAST / QUANTIZE / DEQUANTIZE as xnn_unary_convert;
//     VisitTransposeConvNode, VisitMediaPipeDeconvolutionNode: xnn_define_deconvolution_2d; VisitRmsNormCompositeNode,
//     VisitSwigluCompositeNode with the fp16 datatype),
//   XNNPACK src/operators/unary-elementwise-nc.c (get_config: fp16 -> qint8 has the f16_qs8 vcvt micro-kernels, qint8 ->
//     fp16 the AVX2 qs8_f16 one; the other pairs, and CPUs without them, the reference kernel of
//     src/reference/unary-elementwise.cc), src/qs8-f16-vcvt/avx2.c.in, src/microparams-init.c
//     (xnn_init_qs8_f16_cvt_scalar_params: the scale rounded to f16),
//   src/operators/resize-bilinear-nhwc.c + src/indirection.c (xnn_indirection_init_resize_bilinear2d_hwc_f16: four
//     pixel pointers and the f16 weights alpha_x, alpha_y per output pixel; Arm64 only: x86 has no f16 ibilinear_chw),
//   src/operators/deconvolution-nhwc.c (the f16 GEMM config's IGEMM; is_subconv2d: a stride above 1 and neither stride
//     above the kernel splits the output into stride_h x stride_w sub-convolutions), src/indirection.c
//     (xnn_indirection_init_subconv2d / xnn_indirection_init_deconv2d), src/packing.cc (xnn_pack_f32_to_f16_deconv_goki_w,
//     xnn_pack_f16_deconv_goki_w: per sub-kernel the taps in ky, kx order).
// Port note: the indirection buffers hold input offsets of one batch image (the IGEMM's a_offset selects the image);
// XNNPACK tiles the output pixels differently for its thread pool, which changes no output (each output pixel is one
// micro-kernel row either way).
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using LiteRT.Schema.Tflite;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal static unsafe partial class XnnF16Ops
{
    // ---------------------------------------------------------------- CAST / QUANTIZE / DEQUANTIZE

    private static class ConvertF16
    {
        /// <summary>A float CAST: the f32 tensor is an f16 value, so the convert is elided (f32 -> f16: the f16 value of
        /// the input, which the partition boundary or the producer rounded; f16 -> f32: the input's f16 values).</summary>
        public static void Cast(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan)
        {
            var x = GetInput(c, node, 0);
            var y = GetOutput(c, node, 0);
            long n = x.NumElements;
            if (y.Type == TfLiteType.Float16)
            {
                ushort* h = plan.Half(node.Inputs[0]);
                System.Buffer.MemoryCopy(h, y.Data, n * 2, n * 2);
                return;
            }
            ushort* o = plan.HalfOut(node.Outputs[0]);
            System.Buffer.MemoryCopy(x.Data, o, n * 2, n * 2);
            plan.Commit(node.Outputs[0]);
        }

        /// <summary>fp16 -> qint8 / quint8 (XnnConvert.QuantizeHalf: the f16_qs8 micro-kernels, or the reference).</summary>
        public static void Quantize(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan, XnnFp16Plan.NodeInfo info)
        {
            var x = GetInput(c, node, 0);
            var y = GetOutput(c, node, 0);
            long n = x.NumElements;
            var scratch = info.State as NativeScratch ?? new NativeScratch();
            info.State = scratch;
            var k = plan.Kernels!;
            if (y.Type == TfLiteType.Int8 && k.HasQs8Converts)
            {
                // Arm64: xnn_f16_qs8_vcvt_ukernel__neonfp16arith (f16 arithmetic).
                if (n > 0) k.F16ToQs8(n, plan.Half(node.Inputs[0]), (sbyte*)y.Data, XnnF16Native.Half(1.0f / y.Params.Scale), (short)y.Params.ZeroPoint);
                return;
            }
            var f = (float*)scratch.Ensure(n * 4 + 64);
            XnnF16Native.ToF32(plan.Tier, plan.Half(node.Inputs[0]), f, n);
            XnnConvert.QuantizeHalf(f, y.Data, n, y.Params.Scale, y.Params.ZeroPoint, y.Type == TfLiteType.UInt8, c.CpuBackendContext);
        }

        /// <summary>
        /// qint8 / quint8 -> fp16: on AVX2 CPUs xnn_qs8_f16_vcvt_ukernel__avx2_u16 for int8 ((x - zp) in int32, to f32,
        /// times the scale rounded to f16, vcvtps2ph); otherwise (uint8, or no AVX2) the reference kernel ((x - zp) · scale
        /// in f32, rounded to f16).
        /// </summary>
        public static void Dequantize(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan)
        {
            var x = GetInput(c, node, 0);
            long n = x.NumElements;
            ushort* o = plan.HalfOut(node.Outputs[0]);
            float scale = x.Params.Scale;
            int zp = x.Params.ZeroPoint;
            if (x.Type == TfLiteType.Int8 && plan.Kernels!.HasQs8Converts)
            {
                // Arm64: xnn_qs8_f16_vcvt_ukernel__neonfp16arith.
                if (n > 0) plan.Kernels.Qs8ToF16(n, (sbyte*)x.Data, o, (short)zp, XnnF16Native.Half(scale));
            }
            else if (x.Type == TfLiteType.Int8 && plan.Tier is >= XnnF16Tier.Avx2 and <= XnnF16Tier.AmxFp16)
            {
                float s16 = (float)BitConverter.UInt16BitsToHalf(XnnF16Native.Half(scale));
                sbyte* q = (sbyte*)x.Data;
                for (long i = 0; i < n; i++) o[i] = XnnF16Native.Half((q[i] - zp) * s16);
            }
            else
            {
                float zf = zp;
                for (long i = 0; i < n; i++)
                {
                    float v = x.Type == TfLiteType.Int8 ? ((sbyte*)x.Data)[i] : x.Data[i];
                    o[i] = XnnF16Native.Half((v - zf) * scale);
                }
            }
            plan.Commit(node.Outputs[0]);
        }
    }

    // ---------------------------------------------------------------- TRANSPOSE_CONV / Convolution2DTransposeBias

    private static class DeconvF16
    {
        internal struct Phase
        {
            public int Oy0, Ox0, My, Mx, Sy, Sx, Taps, TilesPerRow;
            public ushort* Packed;
            public nint* Ind;
        }

        internal sealed class State : IDisposable
        {
            public Phase[] Phases = [];
            public int[] RowStart = []; // prefix sums of the phases' rows (one batch image)
            public int N, H, W, Cin, OH, OW, Cout, Kh, Kw, Sh, Sw, PadTop, PadLeft, Mr;
            public bool OneRow, PackedDone;
            public int[][] Ky = [], Kx = [];
            public readonly List<NativeScratch> Buffers = [];
            public readonly NativeScratch Zero = new();
            public void Dispose()
            {
                foreach (var b in Buffers) b.Dispose();
                Buffers.Clear();
                Zero.Dispose();
            }
        }

        private static int InputIndex(XnnFp16Plan.NodeInfo info) => info.Op == BuiltinOperator.TransposeConv ? 2 : 0;
        private static int BiasIndex(TfLiteNode node, XnnFp16Plan.NodeInfo info) =>
            info.Op == BuiltinOperator.TransposeConv ? (node.Inputs.Length > 3 ? node.Inputs[3] : -1) : node.Inputs[2];

        public static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan, XnnFp16Plan.NodeInfo info)
        {
            var old = info.State as State;
            old?.Dispose();
            var st = new State();
            info.State = st;
            var input = GetInput(c, node, InputIndex(info));
            var filter = GetInput(c, node, 1);
            var output = GetOutput(c, node, 0);
            (st.N, st.H, st.W, st.Cin) = (input.Dims[0], input.Dims[1], input.Dims[2], input.Dims[3]);
            (st.OH, st.OW, st.Cout) = (output.Dims[1], output.Dims[2], output.Dims[3]);
            (st.Kh, st.Kw) = (filter.Dims[1], filter.Dims[2]);
            if (info.Op == BuiltinOperator.TransposeConv)
            {
                var p = (TfLiteTransposeConvParams)node.BuiltinData!;
                (st.Sh, st.Sw) = (p.StrideHeight, p.StrideWidth);
                var pad = PaddingUtil.ComputePaddingHeightWidth(st.Sh, st.Sw, 1, 1, st.OH, st.OW, st.Kh, st.Kw, p.Padding, out _, out _);
                (st.PadTop, st.PadLeft) = (pad.Height, pad.Width);
            }
            else (st.Sh, st.Sw, st.PadTop, st.PadLeft) = MediaPipeTransposeConvKernel.Geometry(node);
            var k = plan.Kernels!;
            // is_subconv2d (dilation 1).
            bool subconv = Math.Max(st.Sh, st.Sw) > 1 && st.Sw <= st.Kw && st.Sh <= st.Kh;
            // xnn_get_heuristic_mr_igemm: of the batch size for the sub-convolutions (reshape_subconv2d_path), of the
            // output size otherwise (reshape_igemm_path).
            st.Mr = k.HeuristicMr(subconv ? st.N : (long)st.OH * st.OW);
            st.OneRow = st.Mr == 1;
            int py0 = subconv ? st.Sh : 1, px0 = subconv ? st.Sw : 1;
            var phases = new List<Phase>();
            var kys = new List<int[]>();
            var kxs = new List<int[]>();
            for (int py = 0; py < py0; py++)
                for (int px = 0; px < px0; px++)
                {
                    var ph = new Phase { Sy = py0, Sx = px0 };
                    ph.Oy0 = subconv ? ((py - st.PadTop % st.Sh) % st.Sh + st.Sh) % st.Sh : 0;
                    ph.Ox0 = subconv ? ((px - st.PadLeft % st.Sw) % st.Sw + st.Sw) % st.Sw : 0;
                    ph.My = ph.Oy0 < st.OH ? (st.OH - ph.Oy0 + py0 - 1) / py0 : 0;
                    ph.Mx = ph.Ox0 < st.OW ? (st.OW - ph.Ox0 + px0 - 1) / px0 : 0;
                    if (ph.My == 0 || ph.Mx == 0) continue;
                    var ky = new List<int>();
                    var kx = new List<int>();
                    for (int y = subconv ? py : 0; y < st.Kh; y += subconv ? st.Sh : 1)
                        for (int x = subconv ? px : 0; x < st.Kw; x += subconv ? st.Sw : 1) { ky.Add(y); kx.Add(x); }
                    ph.Taps = ky.Count;
                    ph.TilesPerRow = (ph.Mx + st.Mr - 1) / st.Mr;
                    phases.Add(ph);
                    kys.Add(ky.ToArray());
                    kxs.Add(kx.ToArray());
                }
            st.Phases = phases.ToArray();
            st.Ky = kys.ToArray();
            st.Kx = kxs.ToArray();
            st.RowStart = new int[st.Phases.Length + 1];
            for (int i = 0; i < st.Phases.Length; i++) st.RowStart[i + 1] = st.RowStart[i] + st.Phases[i].My;
            var zero = (ushort*)st.Zero.Ensure((long)st.Cin * 2 + 256);
            new Span<byte>(zero, st.Cin * 2 + 256).Clear();
            long pixelBytes = (long)st.Cin * 2;
            for (int i = 0; i < st.Phases.Length; i++)
            {
                ref var ph = ref st.Phases[i];
                int[] ky = st.Ky[i], kx = st.Kx[i];
                var indBuf = new NativeScratch();
                st.Buffers.Add(indBuf);
                long entries = (long)ph.My * ph.TilesPerRow * ph.Taps * st.Mr;
                var ind = (nint*)indBuf.Ensure(entries * sizeof(nint) + 64);
                ph.Ind = ind;
                for (int j = 0; j < ph.My; j++)
                {
                    int oy = ph.Oy0 + j * ph.Sy;
                    for (int q = 0; q < ph.TilesPerRow; q++)
                        for (int t = 0; t < ph.Taps; t++)
                            for (int r = 0; r < st.Mr; r++)
                            {
                                int col = Math.Min(q * st.Mr + r, ph.Mx - 1);
                                int ox = ph.Ox0 + col * ph.Sx;
                                int y = oy + st.PadTop - ky[t], x = ox + st.PadLeft - kx[t];
                                nint v = (nint)zero;
                                if (y >= 0 && x >= 0 && y % st.Sh == 0 && x % st.Sw == 0)
                                {
                                    int iy = y / st.Sh, ix = x / st.Sw;
                                    if (iy < st.H && ix < st.W) v = (nint)(((long)iy * st.W + ix) * pixelBytes);
                                }
                                ind[(((long)j * ph.TilesPerRow + q) * ph.Taps + t) * st.Mr + r] = v;
                            }
                }
                var packBuf = new NativeScratch();
                st.Buffers.Add(packBuf);
                ph.Packed = (ushort*)packBuf.Ensure(k.PackedConvSize(st.Cout, ph.Taps, st.Cin) * 2 + 64);
            }
            st.PackedDone = false;
            if (IsConstantTensor(filter)) Pack(st, plan, node, info);
            node.Temporaries = [];
            return TfLiteStatus.Ok;
        }

        private static void Pack(State st, XnnFp16Plan plan, TfLiteNode node, XnnFp16Plan.NodeInfo info)
        {
            var k = plan.Kernels!;
            ushort* w = plan.Half(node.Inputs[1]);
            int bi = BiasIndex(node, info);
            ushort* b = bi >= 0 ? plan.Half(bi) : null;
            for (int i = 0; i < st.Phases.Length; i++)
            {
                ref var ph = ref st.Phases[i];
                int[] ky = st.Ky[i], kx = st.Kx[i];
                // The sub-kernel [oc][tap][ic] from the OHWI filter.
                var tmp = new ushort[(long)st.Cout * ph.Taps * st.Cin];
                for (int oc = 0; oc < st.Cout; oc++)
                    for (int t = 0; t < ph.Taps; t++)
                        new ReadOnlySpan<ushort>(w + (((long)oc * st.Kh + ky[t]) * st.Kw + kx[t]) * st.Cin, st.Cin)
                            .CopyTo(tmp.AsSpan((int)(((long)oc * ph.Taps + t) * st.Cin), st.Cin));
                fixed (ushort* pt = tmp) k.PackConv(st.Cout, ph.Taps, st.Cin, pt, b, ph.Packed);
            }
            st.PackedDone = true;
        }

        private struct Task : IRangeTask
        {
            public XnnF16Kernels K;
            public Phase[] Phases;
            public int[] RowStart;
            public ushort* In, Out, Zero;
            public int H, W, Cin, OH, OW, Cout, Mr;
            public bool OneRow;
            public XnnF16Native.MinMax P;

            public void Run(long start, long end)
            {
                var p = P;
                int perImage = RowStart[^1];
                for (long r = start; r < end; r++)
                {
                    int b = (int)(r / perImage), rem = (int)(r % perImage);
                    int pi = 0;
                    while (RowStart[pi + 1] <= rem) pi++;
                    var ph = Phases[pi];
                    int j = rem - RowStart[pi];
                    int oy = ph.Oy0 + j * ph.Sy;
                    nuint aOffset = (nuint)(In + (long)b * H * W * Cin);
                    for (int q = 0; q < ph.TilesPerRow; q++)
                    {
                        int col0 = q * Mr, mr = Math.Min(Mr, ph.Mx - col0);
                        int ox = ph.Ox0 + col0 * ph.Sx;
                        K.Igemm(OneRow, mr, Cout, Cin, ph.Taps, (ushort**)(ph.Ind + ((long)j * ph.TilesPerRow + q) * ph.Taps * Mr), ph.Packed,
                            Out + (((long)b * OH + oy) * OW + ox) * Cout, (long)ph.Sx * Cout, aOffset, Zero, &p);
                    }
                }
            }
        }

        public static void Eval(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan, XnnFp16Plan.NodeInfo info)
        {
            var st = (State)info.State!;
            if (!st.PackedDone) Pack(st, plan, node, info); // static filter and bias (a quasi-static one is ready now)
            float min = float.NegativeInfinity, max = float.PositiveInfinity;
            if (info.Op == BuiltinOperator.TransposeConv)
                XnnActivationRange(node, ((TfLiteTransposeConvParams)node.BuiltinData!).Activation, out min, out max);
            ushort* x = plan.Half(node.Inputs[InputIndex(info)]);
            int outT = node.Outputs[0];
            ushort* y = plan.HalfOut(outT);
            var t = new Task
            {
                K = plan.Kernels!, Phases = st.Phases, RowStart = st.RowStart, In = x, Out = y, Zero = (ushort*)st.Zero.Ptr, H = st.H, W = st.W,
                Cin = st.Cin, OH = st.OH, OW = st.OW, Cout = st.Cout, Mr = st.Mr, OneRow = st.OneRow, P = Bounds(min, max),
            };
            long rows = (long)st.N * st.RowStart[^1];
            var ctx = c.CpuBackendContext;
            long work = 0;
            foreach (var ph in st.Phases) work += (long)ph.My * ph.Mx * ph.Taps;
            int threads = ThreadsFor(ctx, work * st.N * st.Cin * st.Cout);
            if (threads > 1 && rows > 1) ctx.ExecuteRanges((int)Math.Min(threads, rows), rows, ref t);
            else t.Run(0, rows);
            plan.Commit(outT);
        }
    }

    // ---------------------------------------------------------------- RESIZE_BILINEAR (Arm64)

    private static class ResizeF16
    {
        internal sealed class State : IDisposable
        {
            public readonly NativeScratch Ind = new(), W = new();
            public int Key = -1;
            public void Dispose()
            {
                Ind.Dispose();
                W.Dispose();
            }
        }

        private struct Task : IRangeTask
        {
            public XnnF16Kernels K;
            public ushort* In, Out, W;
            public nint* Ind;
            public int InH, InW, C, OutH, OutW;

            public void Run(long start, long end)
            {
                for (long r = start; r < end; r++)
                {
                    int b = (int)(r / OutH), oy = (int)(r % OutH);
                    long p0 = (long)oy * OutW;
                    K.Ibilinear(OutW, C, (ushort**)(Ind + p0 * 4), (nuint)(In + (long)b * InH * InW * C), W + p0 * 2,
                        Out + ((long)b * OutH + oy) * OutW * C);
                }
            }
        }

        public static void Eval(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan, XnnFp16Plan.NodeInfo info)
        {
            var st = info.State as State ?? new State();
            info.State = st;
            var p = (TfLiteResizeBilinearParams)node.BuiltinData!;
            var input = GetInput(c, node, 0);
            var output = GetOutput(c, node, 0);
            int n = input.Dims[0], ih = input.Dims[1], iw = input.Dims[2], ch = input.Dims[3], oh = output.Dims[1], ow = output.Dims[2];
            int key = HashCode.Combine(ih, iw, ch, oh, ow, p.AlignCorners, p.HalfPixelCenters);
            if (st.Key != key)
            {
                // xnn_indirection_init_resize_bilinear2d_hwc_f16 (align_corners, or tensorflow_legacy without half pixel
                // centers); the pointers are offsets from the batch image.
                bool legacy = !p.AlignCorners && !p.HalfPixelCenters;
                int wAdj = p.AlignCorners && ow != 1 ? 1 : 0, hAdj = p.AlignCorners && oh != 1 ? 1 : 0;
                float ws = (float)(iw - wAdj) / (float)(ow - wAdj), hs = (float)(ih - hAdj) / (float)(oh - hAdj);
                float ho = 0.5f * hs - 0.5f, wo = 0.5f * ws - 0.5f;
                var ind = (nint*)st.Ind.Ensure((long)oh * ow * 4 * sizeof(nint) + 64);
                var w = (ushort*)st.W.Ensure((long)oh * ow * 4 + 64);
                static float Min(float a, float b) => b < a ? b : a; // math_min_f32
                static float Max(float a, float b) => b < a ? a : b; // math_max_f32
                for (int oy = 0; oy < oh; oy++)
                {
                    float y = legacy || p.AlignCorners ? Min((float)oy * hs, (float)(ih - 1)) : Min(Max((float)oy * hs + ho, 0.0f), (float)(ih - 1));
                    int top = (int)y, bottom = Math.Min(top + 1, ih - 1);
                    float ay = y - (float)top;
                    for (int ox = 0; ox < ow; ox++)
                    {
                        float x = legacy || p.AlignCorners ? Min((float)ox * ws, (float)(iw - 1)) : Min(Max((float)ox * ws + wo, 0.0f), (float)(iw - 1));
                        int left = (int)x, right = Math.Min(left + 1, iw - 1);
                        float ax = x - (float)left;
                        long e = ((long)oy * ow + ox) * 4;
                        long pix = (long)ch * 2;
                        ind[e] = (nint)(((long)top * iw + left) * pix);
                        ind[e + 1] = (nint)(((long)top * iw + right) * pix);
                        ind[e + 2] = (nint)(((long)bottom * iw + left) * pix);
                        ind[e + 3] = (nint)(((long)bottom * iw + right) * pix);
                        w[e / 2] = XnnF16Native.Half(ax);
                        w[e / 2 + 1] = XnnF16Native.Half(ay);
                    }
                }
                st.Key = key;
            }
            var t = new Task
            {
                K = plan.Kernels!, In = plan.Half(node.Inputs[0]), Out = plan.HalfOut(node.Outputs[0]), W = (ushort*)st.W.Ptr, Ind = (nint*)st.Ind.Ptr,
                InH = ih, InW = iw, C = ch, OutH = oh, OutW = ow,
            };
            long rows = (long)n * oh;
            var ctx = c.CpuBackendContext;
            int threads = ThreadsFor(ctx, rows * ow * ch);
            if (rows > 0 && ch > 0)
            {
                if (threads > 1 && rows > 1) ctx.ExecuteRanges((int)Math.Min(threads, rows), rows, ref t);
                else t.Run(0, rows);
            }
            plan.Commit(node.Outputs[0]);
        }
    }

    // ---------------------------------------------------------------- odml.rms_norm / odml.swiglu

    private static class CompositeF16
    {
        /// <summary>The rms_norm lowering's Prepare as for FLOAT16 tensors (its f16 scratch); the output stays float32.</summary>
        public static TfLiteStatus PrepareRmsNorm(TfLiteContext c, TfLiteNode node, KernelPrepareFn? original)
        {
            var input = GetInput(c, node, 0);
            var weight = node.Inputs.Length > 1 && node.Inputs[1] >= 0 ? GetInput(c, node, 1) : null;
            var (ti, tw) = (input.Type, weight?.Type ?? TfLiteType.NoType);
            input.Type = TfLiteType.Float16;
            if (weight != null) weight.Type = TfLiteType.Float16;
            try { return original?.Invoke(c, node) ?? TfLiteStatus.Ok; }
            finally
            {
                input.Type = ti;
                if (weight != null) weight.Type = tw;
            }
        }

        /// <summary>
        /// VisitRmsNormCompositeNode with the fp16 datatype: the lowering's FLOAT16 form (f32 variance of the widened input,
        /// inv_rms converted to f16, f16 multiplies; fp32 multiply for eps &lt;= 2.5e-10) on the f16 values of the input
        /// and the weight (static: PACK_TO_FP16), its f16 output the value.
        /// </summary>
        public static void RmsNorm(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan)
        {
            var lowering = (OdmlComposites.RmsNorm)IfKernel.LoweringOf(node)!;
            var input = GetInput(c, node, 0);
            var output = GetOutput(c, node, 0);
            var weight = lowering.HasWeight ? GetInput(c, node, 1) : null;
            TfLiteType ti = input.Type, to = output.Type, tw = weight?.Type ?? TfLiteType.NoType;
            byte* di = input.Data, dout = output.Data, dw = weight == null ? null : weight.Data;
            byte* x16 = (byte*)plan.Half(node.Inputs[0]);
            byte* w16 = weight != null ? (byte*)plan.Half(node.Inputs[1]) : null;
            byte* y16 = (byte*)plan.HalfOut(node.Outputs[0]);
            input.Type = TfLiteType.Float16;
            input.Data = x16;
            output.Type = TfLiteType.Float16;
            output.Data = y16;
            if (weight != null)
            {
                weight.Type = TfLiteType.Float16;
                weight.Data = w16;
            }
            try { lowering.Eval(c, node); }
            finally
            {
                input.Type = ti;
                input.Data = di;
                output.Type = to;
                output.Data = dout;
                if (weight != null)
                {
                    weight.Type = tw;
                    weight.Data = dw;
                }
            }
            plan.Commit(node.Outputs[0]);
        }

        /// <summary>VisitSwigluCompositeNode with the fp16 datatype: even split, the f16 sigmoid · gate / approximate GELU /
        /// GELU, times up (XNNPACK's f16 micro-kernels of the tier).</summary>
        public static void Swiglu(TfLiteContext c, TfLiteNode node, XnnFp16Plan plan, XnnFp16Plan.NodeInfo info)
        {
            var lowering = (OdmlComposites.Swiglu)IfKernel.LoweringOf(node)!;
            var k = plan.Kernels!;
            var output = GetOutput(c, node, 0);
            long count = output.NumElements;
            int gate = output.Dims[^1];
            long rows = gate == 0 ? 0 : count / gate;
            ushort* x = plan.Half(node.Inputs[0]);
            ushort* up = lowering.HasSecondInput ? plan.Half(node.Inputs[1]) : null;
            ushort* o = plan.HalfOut(node.Outputs[0]);
            if (count > 0)
            {
                ushort* gp = x;
                if (!lowering.HasSecondInput)
                {
                    var scratch = info.State as NativeScratch ?? new NativeScratch();
                    info.State = scratch;
                    gp = (ushort*)scratch.Ensure(count * 2 + 64);
                    for (long r = 0; r < rows; r++) System.Buffer.MemoryCopy(x + r * 2 * gate, gp + r * gate, gate * 2L, gate * 2L);
                }
                ushort* prm = stackalloc ushort[4];
                switch (lowering.Activation)
                {
                    case OdmlComposites.GluActivation.Silu:
                        k.Unary(XnnF16Native.UnaryOp.Sigmoid, count, gp, o, prm);
                        k.Binary(XnnF16Native.BinaryOp.Mul, 0, count, gp, o, o);
                        break;
                    case OdmlComposites.GluActivation.GeluTanh:
                        k.Unary(XnnF16Native.UnaryOp.ApproxGelu, count, gp, o, prm);
                        break;
                    default:
                        k.Unary(XnnF16Native.UnaryOp.Gelu, count, gp, o, prm);
                        break;
                }
                if (lowering.HasSecondInput) k.Binary(XnnF16Native.BinaryOp.Mul, 0, count, o, up, o);
                else
                    for (long r = 0; r < rows; r++) k.Binary(XnnF16Native.BinaryOp.Mul, 0, gate, o + r * gate, x + r * 2 * gate + gate, o + r * gate);
            }
            plan.Commit(node.Outputs[0]);
        }
    }
}
