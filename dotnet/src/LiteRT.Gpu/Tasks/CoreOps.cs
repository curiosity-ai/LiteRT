// Ports of tflite/delegates/gpu/common/tasks/{conv_generic.cc (as conv_powervr), depthwise_conv.cc,
// fully_connected.cc, pooling.cc, softmax.cc, concat_xy.cc / concat_z.cc, reshape.cc, transpose.cc, padding.cc,
// reduce.cc, resize.cc, matmul (via conv_generic)}.
// Port note: upstream picks among several code generators per op and device (e.g. ConvPowerVR / ConvBuffer1x1 /
// Winograd, ConcatZ / ConcatXY) and tunes block sizes. The port has one straightforward kernel per op: one work
// item per output slice, reading the shared slice layout. Numerics follow the TfLite CPU reference kernels
// (e.g. average pooling divides by the in-bounds element count, bilinear resize uses ComputeInterpolationValues).
using System.Text;
using LiteRT.Gpu.Common;

namespace LiteRT.Gpu.Tasks;

/// <summary>An operation with one kernel over the output tensor, its code and arguments built by the subclass.</summary>
public abstract class SimpleOperation : GpuOperation
{
    protected readonly List<KernelArg> ArgList = [];
    protected BHWC Dst;
    protected string Source = "";

    protected SimpleOperation(Node node, CalculationsPrecision precision) : base(precision)
    {
        Node = node;
        Dst = node.Outputs[0].Shape;
    }

    public override string Code => Source;
    public override IReadOnlyList<KernelArg> Args => ArgList;
    public override (int X, int Y, int Z) Grid => (Dst.W * Dst.B, Dst.H, Dst.Slices);

    protected void AddTensor(Value v)
    {
        ArgList.Add(new TensorArg(v));
        ArgList.Add(ShapeArg(v.Shape));
        ArgList.Add(new IntArg(v.Shape.C));
    }

    /// <summary>Kernel header: output coordinates (x, Y, S, b) with the bounds check.</summary>
    protected const string Head = """
          int X = get_global_id(0), Y = get_global_id(1), S = get_global_id(2);
          if (X >= dshape.x * dshape.w || Y >= dshape.y || S >= dshape.z) return;
          int x = X / dshape.w, b = X % dshape.w;
        """;

    protected const string Store = "dst[TIDX(x, Y, S, b, dshape.x, dshape.y, dshape.w)] = mask_lanes(r, S, dchan);";

    protected static string F(float v) => ElementwiseOperation.F(v);

    /// <summary>[O][...][I] weights to FLT4 groups: entry ((os * inner + k) * IS + is) * 4 + l holds W[os*4 + 0..3][k][is*4 + l].</summary>
    protected static float[] PackOI(float[] w, int o, int inner, int i)
    {
        int os = (o + 3) / 4, iS = (i + 3) / 4;
        var r = new float[(long)os * inner * iS * 16];
        for (int oc = 0; oc < o; oc++)
            for (int k = 0; k < inner; k++)
                for (int ic = 0; ic < i; ic++)
                    r[((((long)(oc >> 2) * inner + k) * iS + (ic >> 2)) * 4 + (ic & 3)) * 4 + (oc & 3)] = w[((long)oc * inner + k) * i + ic];
        return r;
    }

    protected static float[] BiasOrZero(float[]? bias, int n) => PadToSlices(bias ?? new float[n]);

    /// <summary>
    /// The accumulator declaration of the convolution-like kernels. F32 keeps the port's float code (bias as the
    /// initial value); the F16 precisions follow conv_generic.cc / depthwise_conv.cc / fully_connected.cc:
    /// <c>ACCUM_FLT4 r = INIT_ACCUM_FLT4(0.0f)</c>, the bias added after <c>TO_FLT4(r)</c>.
    /// </summary>
    protected string AccumInit => Precision == CalculationsPrecision.F32 ? "FLT4 r = bias[S];" : "ACCUM_FLT4 r = INIT_ACCUM_FLT4(0.0f);";

    /// <summary>The F16 precisions' result <c>res = TO_FLT4(r) + bias</c> of the convolution-like kernels.</summary>
    protected string AccumResult => Precision == CalculationsPrecision.F32 ? "" : "FLT4 res = TO_FLT4(r) + bias[S];";

    /// <summary>The store of the convolution-like kernels' result.</summary>
    protected string AccumStore => Precision == CalculationsPrecision.F32 ? Store : Store.Replace("mask_lanes(r,", "mask_lanes(res,");

    /// <summary>
    /// One input slice <c>v</c> times the I4O4 weights <c>wp[0..3]</c> (wp[k] = 4 outputs of input channel k), added
    /// to <c>r</c>: F32 as one sum (the port's float code), F32_F16 as conv_generic.cc's
    /// <c>r += TO_ACCUM_TYPE(S.x * F0 + S.y * F1 + S.z * F2 + S.w * F3)</c>, F16 as its four <c>r += F * S.c</c>.
    /// </summary>
    protected string MacI4O4(string wp, string v) => Precision switch
    {
        CalculationsPrecision.F32 => $"r += {wp}[0] * {v}.x + {wp}[1] * {v}.y + {wp}[2] * {v}.z + {wp}[3] * {v}.w;",
        CalculationsPrecision.F32_F16 => $"r += TO_ACCUM_TYPE({v}.x * {wp}[0] + {v}.y * {wp}[1] + {v}.z * {wp}[2] + {v}.w * {wp}[3]);",
        _ => $"r += {wp}[0] * {v}.x; r += {wp}[1] * {v}.y; r += {wp}[2] * {v}.z; r += {wp}[3] * {v}.w;",
    };
}

/// <summary>CONV_2D: one work item per output slice, accumulating over taps and input slices.</summary>
public sealed class Convolution2DOperation : SimpleOperation
{
    public Convolution2DOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var a = (Convolution2DAttributes)node.Attributes!;
        Source = Prelude + $$"""
            __kernel void main_function(__global FLT4* src, int4 sshape, int schan, __global FLT4* w, __global FLT4* bias,
                                        __global FLT4* dst, int4 dshape, int dchan) {
            {{Head}}
              {{AccumInit}}
              for (int ky = 0; ky < {{a.KH}}; ky++) {
                int iy = Y * {{a.StrideH}} - {{a.PadTop}} + ky * {{a.DilationH}};
                if (iy < 0 || iy >= sshape.y) continue;
                for (int kx = 0; kx < {{a.KW}}; kx++) {
                  int ix = x * {{a.StrideW}} - {{a.PadLeft}} + kx * {{a.DilationW}};
                  if (ix < 0 || ix >= sshape.x) continue;
                  __global FLT4* wp = w + ((S * {{a.KH}} + ky) * {{a.KW}} + kx) * sshape.z * 4;
                  for (int s = 0; s < sshape.z; s++, wp += 4) {
                    FLT4 v = src[TIDX(ix, iy, s, b, sshape.x, sshape.y, sshape.w)];
                    {{MacI4O4("wp", "v")}}
                  }
                }
              }
              {{AccumResult}}
              {{AccumStore}}
            }
            """;
        AddTensor(node.Inputs[0]);
        ArgList.Add(new ConstBufferArg(PackOI(a.Weights, a.O, a.KH * a.KW, a.I)));
        ArgList.Add(new ConstBufferArg(BiasOrZero(a.Bias, a.O)));
        ArgList.Add(new TensorArg(node.Outputs[0]));
        ArgList.Add(ShapeArg(Dst));
        ArgList.Add(new IntArg(Dst.C));
    }
}

/// <summary>DEPTHWISE_CONV_2D: output channel oc reads input channel oc / M.</summary>
public sealed class DepthwiseConvolutionOperation : SimpleOperation
{
    public DepthwiseConvolutionOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var a = (DepthwiseConvolution2DAttributes)node.Attributes!;
        int oc = a.Channels * a.DepthMultiplier, os = (oc + 3) / 4, taps = a.KH * a.KW;
        // Weights per (output slice, tap) as one FLT4.
        var w = new float[(long)os * taps * 4];
        for (int t = 0; t < taps; t++)
            for (int c = 0; c < oc; c++)
                w[((long)(c >> 2) * taps + t) * 4 + (c & 3)] = a.Weights[(long)t * oc + c];
        string read = a.DepthMultiplier == 1
            ? "FLT4 v = src[TIDX(ix, iy, S, b, sshape.x, sshape.y, sshape.w)];"
            : $"""
              int c0 = S * 4;
              FLT4 v = (FLT4)(read_scalar(src, sshape, b, iy, ix, min(c0 / {a.DepthMultiplier}, schan - 1)),
                              read_scalar(src, sshape, b, iy, ix, min((c0 + 1) / {a.DepthMultiplier}, schan - 1)),
                              read_scalar(src, sshape, b, iy, ix, min((c0 + 2) / {a.DepthMultiplier}, schan - 1)),
                              read_scalar(src, sshape, b, iy, ix, min((c0 + 3) / {a.DepthMultiplier}, schan - 1)));
              """;
        // depthwise_conv.cc: r += TO_ACCUM_TYPE(src_final * f) in the F16 precisions.
        string wv = $"w[S * {taps} + ky * {a.KW} + kx]";
        string dwMac = Precision == CalculationsPrecision.F32 ? $"r += {wv} * v;" : $"r += TO_ACCUM_TYPE(v * {wv});";
        Source = Prelude + $$"""
            __kernel void main_function(__global FLT4* src, int4 sshape, int schan, __global FLT4* w, __global FLT4* bias,
                                        __global FLT4* dst, int4 dshape, int dchan) {
            {{Head}}
              {{AccumInit}}
              for (int ky = 0; ky < {{a.KH}}; ky++) {
                int iy = Y * {{a.StrideH}} - {{a.PadTop}} + ky * {{a.DilationH}};
                if (iy < 0 || iy >= sshape.y) continue;
                for (int kx = 0; kx < {{a.KW}}; kx++) {
                  int ix = x * {{a.StrideW}} - {{a.PadLeft}} + kx * {{a.DilationW}};
                  if (ix < 0 || ix >= sshape.x) continue;
                  {{read}}
                  {{dwMac}}
                }
              }
              {{AccumResult}}
              {{AccumStore}}
            }
            """;
        AddTensor(node.Inputs[0]);
        ArgList.Add(new ConstBufferArg(w));
        ArgList.Add(new ConstBufferArg(BiasOrZero(a.Bias, oc)));
        ArgList.Add(new TensorArg(node.Outputs[0]));
        ArgList.Add(ShapeArg(Dst));
        ArgList.Add(new IntArg(Dst.C));
    }
}

/// <summary>FULLY_CONNECTED: output row r (in B, H, W order) reads input row r, whose channels are the K inputs.</summary>
public sealed class FullyConnectedOperation : SimpleOperation
{
    public FullyConnectedOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var a = (FullyConnectedAttributes)node.Attributes!;
        // fully_connected.cc: FLT4 partial = v.x * w0; partial += v.y * w1; ...; s += TO_ACCUM_TYPE(partial).
        // Port note: one work item sums every input slice in order (upstream splits them over WG_Y threads).
        string fcMac = Precision == CalculationsPrecision.F32
            ? MacI4O4("wp", "v")
            : "FLT4 partial = v.x * wp[0]; partial += v.y * wp[1]; partial += v.z * wp[2]; partial += v.w * wp[3]; r += TO_ACCUM_TYPE(partial);";
        Source = Prelude + $$"""
            __kernel void main_function(__global FLT4* src, int4 sshape, int schan, __global FLT4* w, __global FLT4* bias,
                                        __global FLT4* dst, int4 dshape, int dchan) {
            {{Head}}
              int row = (b * dshape.y + Y) * dshape.x + x;
              int ix = row % sshape.x; row /= sshape.x;
              int iy = row % sshape.y; int ib = row / sshape.y;
              {{AccumInit}}
              __global FLT4* wp = w + S * sshape.z * 4;
              for (int s = 0; s < sshape.z; s++, wp += 4) {
                FLT4 v = src[TIDX(ix, iy, s, ib, sshape.x, sshape.y, sshape.w)];
                {{fcMac}}
              }
              {{AccumResult}}
              {{AccumStore}}
            }
            """;
        AddTensor(node.Inputs[0]);
        ArgList.Add(new ConstBufferArg(PackOI(a.Weights, a.N, 1, a.K)));
        ArgList.Add(new ConstBufferArg(BiasOrZero(a.Bias, a.N)));
        ArgList.Add(new TensorArg(node.Outputs[0]));
        ArgList.Add(ShapeArg(Dst));
        ArgList.Add(new IntArg(Dst.C));
    }
}

/// <summary>AVERAGE_POOL_2D / MAX_POOL_2D over the in-bounds part of each window.</summary>
public sealed partial class Pooling2DOperation : SimpleOperation
{
    public Pooling2DOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var a = (Pooling2DAttributes)node.Attributes!;
        if (a.OutputIndices)
        {
            WithIndices(node, a);
            return;
        }
        // pooling.cc: average pooling accumulates in float (Read<float>, TO_FLT4(r / window_size)); max in FLT.
        string init = a.Max ? "FLT4 r = INIT_FLT4(-FLT_MAX);" : "float4 sum = (float4)(0.0f);";
        string acc = a.Max ? "r = max(r, v);" : "sum += convert_float4(v);";
        string fin = a.Max ? "" : "FLT4 r = TO_FLT4(sum / (float)max(count, 1));";
        Source = Prelude + $$"""
            __kernel void main_function(__global FLT4* src, int4 sshape, int schan, __global FLT4* dst, int4 dshape, int dchan) {
            {{Head}}
              {{init}}
              int count = 0;
              for (int ky = 0; ky < {{a.KH}}; ky++) {
                int iy = Y * {{a.StrideH}} - {{a.PadTop}} + ky;
                if (iy < 0 || iy >= sshape.y) continue;
                for (int kx = 0; kx < {{a.KW}}; kx++) {
                  int ix = x * {{a.StrideW}} - {{a.PadLeft}} + kx;
                  if (ix < 0 || ix >= sshape.x) continue;
                  FLT4 v = src[TIDX(ix, iy, S, b, sshape.x, sshape.y, sshape.w)];
                  {{acc}}
                  count++;
                }
              }
              {{fin}}
              {{Store}}
            }
            """;
        AddTensor(node.Inputs[0]);
        ArgList.Add(new TensorArg(node.Outputs[0]));
        ArgList.Add(ShapeArg(Dst));
        ArgList.Add(new IntArg(Dst.C));
    }
}

public sealed partial class Pooling2DOperation
{
    /// <summary>
    /// GetMaxPoolingKernelCode with <c>output_indices</c>: per lane, the first in-bounds maximum above −10000 and its
    /// row-major window index ky · kernel_w + kx (0 when no position beats the initial value), like upstream.
    /// </summary>
    private void WithIndices(Node node, Pooling2DAttributes a)
    {
        Source = Prelude + $$"""
            __kernel void main_function(__global FLT4* src, int4 sshape, int schan, __global FLT4* dst, int4 dshape, int dchan,
                                        __global {{(StoredAsFloat(node.Outputs[1]) ? "float4" : "FLT4")}}* dst_indices) {
            {{Head}}
              FLT4 r = INIT_FLT4(-10000.0f);
              int4 indexes = (int4)(0);
              for (int ky = 0; ky < {{a.KH}}; ky++) {
                int iy = Y * {{a.StrideH}} - {{a.PadTop}} + ky;
                if (iy < 0 || iy >= sshape.y) continue;
                for (int kx = 0; kx < {{a.KW}}; kx++) {
                  int ix = x * {{a.StrideW}} - {{a.PadLeft}} + kx;
                  if (ix < 0 || ix >= sshape.x) continue;
                  FLT4 v = src[TIDX(ix, iy, S, b, sshape.x, sshape.y, sshape.w)];
                  int index_counter = ky * {{a.KW}} + kx;
                  if (v.x > r.x) { indexes.x = index_counter; r.x = v.x; }
                  if (v.y > r.y) { indexes.y = index_counter; r.y = v.y; }
                  if (v.z > r.z) { indexes.z = index_counter; r.z = v.z; }
                  if (v.w > r.w) { indexes.w = index_counter; r.w = v.w; }
                }
              }
              {{Store}}
              dst_indices[TIDX(x, Y, S, b, dshape.x, dshape.y, dshape.w)] = {{(StoredAsFloat(node.Outputs[1]) ? "mask_lanes_f32(convert_float4(indexes), S, dchan)" : "mask_lanes(TO_FLT4(indexes), S, dchan)")}};
            }
            """;
        AddTensor(node.Inputs[0]);
        ArgList.Add(new TensorArg(node.Outputs[0]));
        ArgList.Add(ShapeArg(Dst));
        ArgList.Add(new IntArg(Dst.C));
        ArgList.Add(new TensorArg(node.Outputs[1]));
    }
}

/// <summary>SOFTMAX over channels: exp((x - max) * beta) / sum, like the reference kernel.</summary>
public sealed class SoftmaxOperation : SimpleOperation
{
    public SoftmaxOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var a = (SoftmaxAttributes)node.Attributes!;
        Source = Prelude + $$"""
            __kernel void main_function(__global FLT4* src, int4 sshape, int schan, __global FLT4* dst, int4 dshape, int dchan) {
            {{Head}}
              float m = -FLT_MAX;
              for (int c = 0; c < schan; c++) m = max(m, (float)read_scalar(src, sshape, b, Y, x, c));
              float sum = 0.0f;
              for (int c = 0; c < schan; c++) sum += exp(((float)read_scalar(src, sshape, b, Y, x, c) - m) * {{F(a.Beta)}});
              FLT4 r = TO_FLT4(exp((convert_float4(src[TIDX(x, Y, S, b, sshape.x, sshape.y, sshape.w)]) - m) * {{F(a.Beta)}}) / sum);
              {{Store}}
            }
            """;
        AddTensor(node.Inputs[0]);
        ArgList.Add(new TensorArg(node.Outputs[0]));
        ArgList.Add(ShapeArg(Dst));
        ArgList.Add(new IntArg(Dst.C));
    }
}

/// <summary>Shared code of the per-channel remapping kernels (concat, reshape, transpose, pad).</summary>
public abstract class ChannelMapOperation : SimpleOperation
{
    protected ChannelMapOperation(Node node, CalculationsPrecision precision) : base(node, precision) { }

    /// <summary>Builds a kernel whose <paramref name="lane"/> code sets <c>v</c> for output coordinates o[0..3] = (b, y, x, c).</summary>
    protected void Build(string parameters, string lane, string prologue = "")
    {
        Source = Prelude + $$"""
            __kernel void main_function({{parameters}} __global FLT4* dst, int4 dshape, int dchan) {
            {{Head}}
            {{prologue}}
              FLT vs[4];
              for (int l = 0; l < 4; l++) {
                int o[4] = {b, Y, x, S * 4 + l};
                FLT v = INIT_FLT(0.0f);
                if (o[3] < dchan) {
            {{lane}}
                }
                vs[l] = v;
              }
              FLT4 r = (FLT4)(vs[0], vs[1], vs[2], vs[3]);
              {{Store}}
            }
            """;
    }

    /// <summary>Row-major (host order) index of output element o, which equals its index in any reshape of the output.</summary>
    protected const string LinearIndex = "int L = ((o[0] * dshape.y + o[1]) * dshape.x + o[2]) * dchan + o[3];";

    /// <summary>Code decomposing <c>L</c> into TfLite-order coordinates <c>{name}0 .. {name}{r-1}</c> of <paramref name="dims"/>.</summary>
    protected static string Decompose(int[] dims, string name)
    {
        var sb = new StringBuilder($"int {name}[{Math.Max(dims.Length, 1)}]; {{ int R = L;");
        for (int d = dims.Length - 1; d >= 0; d--) sb.Append(d == 0 ? $" {name}[0] = R;" : $" {name}[{d}] = R % {dims[d]}; R /= {dims[d]};");
        return sb.Append(" }").ToString();
    }

    /// <summary>read_scalar of a rank-r tensor from TfLite-order coordinate expressions.</summary>
    protected static string ReadTfl(string src, string shape, IReadOnlyList<string> coords, string fn = "read_scalar")
    {
        var pos = Bhwc.Positions(coords.Count);
        var bhwc = new[] { "0", "0", "0", "0" };
        for (int d = 0; d < coords.Count; d++) bhwc[pos[d]] = coords[d];
        return $"{fn}({src}, {shape}, {bhwc[0]}, {bhwc[1]}, {bhwc[2]}, {bhwc[3]})";
    }

    /// <summary>
    /// Scalar accumulation of the port's per-channel kernels (matmul, grouped convolution): FLT in F32 (the port's
    /// float code); in the F16 precisions an ACCUM_FLT sum of FLT products, as the vector kernels'
    /// <c>r += TO_ACCUM_TYPE(...)</c>. Port note: upstream runs these through conv_generic's vector loops.
    /// </summary>
    protected string AccDecl => Precision == CalculationsPrecision.F32 ? "FLT acc = INIT_FLT(0.0f);" : "ACCUM_FLT acc = 0.0f;";
    protected string Acc(string product) => Precision == CalculationsPrecision.F32 ? $"acc += {product};" : $"acc += TO_ACCUM_FLT({product});";
    protected string AccValue => Precision == CalculationsPrecision.F32 ? "acc" : "(FLT)acc";

    protected void AddOutput()
    {
        ArgList.Add(new TensorArg(Node.Outputs[0]));
        ArgList.Add(ShapeArg(Dst));
        ArgList.Add(new IntArg(Dst.C));
    }
}

/// <summary>CONCATENATION along a BHWC axis.</summary>
public sealed class ConcatOperation : ChannelMapOperation
{
    public ConcatOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        int axis = ((ConcatAttributes)node.Attributes!).Axis;
        var p = new StringBuilder();
        var lane = new StringBuilder();
        int offset = 0;
        for (int i = 0; i < node.Inputs.Count; i++)
        {
            var s = node.Inputs[i].Shape;
            p.Append($"__global FLT4* src{i}, int4 sh{i}, int ch{i}, ");
            int end = offset + Bhwc.Dim(s, axis);
            string cond = i == node.Inputs.Count - 1 ? "" : $"if (o[{axis}] < {end}) ";
            lane.Append($"      {(i == 0 ? "" : "else ")}{cond}{{ o[{axis}] -= {offset}; v = read_scalar(src{i}, sh{i}, o[0], o[1], o[2], o[3]); }}\n");
            offset = end;
            AddTensor(node.Inputs[i]);
        }
        Build(p.ToString(), lane.ToString());
        AddOutput();
    }
}

/// <summary>RESHAPE: the element at the same row-major BHWC index.</summary>
public sealed class ReshapeOperation : ChannelMapOperation
{
    public ReshapeOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        Build("__global FLT4* src, int4 sshape, int schan,", """
                  int L = ((o[0] * dshape.y + o[1]) * dshape.x + o[2]) * dchan + o[3];
                  int sc = L % schan; L /= schan;
                  int sx = L % sshape.x; L /= sshape.x;
                  int sy = L % sshape.y;
                  v = read_scalar(src, sshape, L / sshape.y, sy, sx, sc);
            """);
        AddTensor(node.Inputs[0]);
        AddOutput();
    }
}

/// <summary>TRANSPOSE: input position Perm[k] takes output coordinate k.</summary>
public sealed class TransposeOperation : ChannelMapOperation
{
    public TransposeOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var p = ((TransposeAttributes)node.Attributes!).Perm;
        Build("__global FLT4* src, int4 sshape, int schan,", $$"""
                  int i[4];
                  i[{{p[0]}}] = o[0]; i[{{p[1]}}] = o[1]; i[{{p[2]}}] = o[2]; i[{{p[3]}}] = o[3];
                  v = read_scalar(src, sshape, i[0], i[1], i[2], i[3]);
            """);
        AddTensor(node.Inputs[0]);
        AddOutput();
    }
}

/// <summary>PAD / PADV2 (constant mode).</summary>
public sealed class PadOperation : ChannelMapOperation
{
    public PadOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var a = (PadAttributes)node.Attributes!;
        Build("__global FLT4* src, int4 sshape, int schan,", $$"""
                  int ib = o[0] - {{a.Before[0]}}, iy = o[1] - {{a.Before[1]}}, ix = o[2] - {{a.Before[2]}}, ic = o[3] - {{a.Before[3]}};
                  if (ib >= 0 && ib < sshape.w && iy >= 0 && iy < sshape.y && ix >= 0 && ix < sshape.x && ic >= 0 && ic < schan)
                    v = read_scalar(src, sshape, ib, iy, ix, ic);
                  else v = INIT_FLT({{F(a.Value)}});
            """);
        AddTensor(node.Inputs[0]);
        AddOutput();
    }
}

/// <summary>MEAN / SUM / REDUCE_PROD / REDUCE_MAX / REDUCE_MIN over a set of BHWC axes.</summary>
public sealed class ReduceOperation : ChannelMapOperation
{
    public ReduceOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var ax = ((ReduceAttributes)node.Attributes!).Axes;
        var s = node.Inputs[0].Shape;
        int[] keep = [ax[0] ? 1 : s.B, ax[1] ? 1 : s.H, ax[2] ? 1 : s.W, ax[3] ? 1 : s.C];
        int[] n = [ax[0] ? s.B : 1, ax[1] ? s.H : 1, ax[2] ? s.W : 1, ax[3] ? s.C : 1];
        long count = (long)n[0] * n[1] * n[2] * n[3];
        (string init, string acc, string fin) = node.Type switch
        {
            OperationType.Mean => ("0.0f", "a += e;", $"v = (FLT)(a / {F(count)});"),
            OperationType.ReduceSum => ("0.0f", "a += e;", "v = (FLT)a;"),
            OperationType.ReduceProduct => ("1.0f", "a *= e;", "v = (FLT)a;"),
            OperationType.ReduceMaximum => ("-FLT_MAX", "a = max(a, e);", "v = (FLT)a;"),
            OperationType.ReduceMinimum => ("FLT_MAX", "a = min(a, e);", "v = (FLT)a;"),
            _ => throw new GpuDelegateException($"No reduce code for {node.Type}."),
        };
        // The output's row-major index equals that of the keep-dims shape; decompose it there. reduce.cc accumulates
        // half sources in float (GetAccumType).
        Build("__global FLT4* src, int4 sshape, int schan,", $$"""
                  int L = ((o[0] * dshape.y + o[1]) * dshape.x + o[2]) * dchan + o[3];
                  int kc = L % {{keep[3]}}; L /= {{keep[3]}};
                  int kx = L % {{keep[2]}}; L /= {{keep[2]}};
                  int ky = L % {{keep[1]}}; int kb = L / {{keep[1]}};
                  float a = {{init}};
                  for (int rb = 0; rb < {{n[0]}}; rb++)
                    for (int ry = 0; ry < {{n[1]}}; ry++)
                      for (int rx = 0; rx < {{n[2]}}; rx++)
                        for (int rc = 0; rc < {{n[3]}}; rc++) {
                          float e = read_scalar(src, sshape, kb + rb, ky + ry, kx + rx, kc + rc);
                          {{acc}}
                        }
                  {{fin}}
            """);
        AddTensor(node.Inputs[0]);
        AddOutput();
    }
}

/// <summary>
/// MEAN_STDDEV_NORMALIZATION (tasks/mean_stddev_normalization.cc): (x - mean) · rsqrt(variance + 1e-8) over the
/// channels, two-step variance (mean of squared deviations), accumulated in float.
/// </summary>
public sealed class MeanStddevNormalizationOperation : ChannelMapOperation
{
    public MeanStddevNormalizationOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        Build("__global FLT4* src, int4 sshape, int schan,", """
                  float sum = 0.0f;
                  for (int c = 0; c < schan; c++) sum += read_scalar(src, sshape, o[0], o[1], o[2], c);
                  float mean = sum / (float)schan;
                  float var = 0.0f;
                  for (int c = 0; c < schan; c++) { float d = read_scalar(src, sshape, o[0], o[1], o[2], c) - mean; var += d * d; }
                  var /= (float)schan;
                  v = (FLT)((read_scalar(src, sshape, o[0], o[1], o[2], o[3]) - mean) * rsqrt(var + 1.0e-8f));
            """);
        AddTensor(node.Inputs[0]);
        AddOutput();
    }
}

/// <summary>
/// The BASIC-kernel LSTM cell (tasks/lstm.cc). Input 0 is activ_temp [B, 4·C] holding the input gate, new input,
/// forget gate and output gate pre-activations; LstmCellState computes new_state = sigmoid(r0) · tanh(r1) +
/// sigmoid(r2) · prev_state from input 1 (prev_state); LstmCellActivation computes sigmoid(r3) · tanh(new_state) from
/// input 1 (the new state).
/// </summary>
public sealed class LstmCellOperation : ChannelMapOperation
{
    public LstmCellOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        const string Sig = "INIT_FLT(1.0f) / (INIT_FLT(1.0f) + exp(INIT_FLT(-1.0f) * {0}))";
        string R(int g) => $"read_scalar(act, ashape, o[0], 0, 0, o[3] + {g} * dchan)";
        string body = node.Type == OperationType.LstmCellState
            ? $$"""
                  FLT input_gate = {{string.Format(Sig, R(0))}};
                  FLT new_input = tanh({{R(1)}});
                  FLT forget_gate = {{string.Format(Sig, R(2))}};
                  v = input_gate * new_input + forget_gate * read_scalar(st, sshape, o[0], 0, 0, o[3]);
            """
            : $$"""
                  FLT output_gate = {{string.Format(Sig, R(3))}};
                  v = output_gate * tanh(read_scalar(st, sshape, o[0], 0, 0, o[3]));
            """;
        Build("__global FLT4* act, int4 ashape, int achan, __global FLT4* st, int4 sshape, int schan,", body);
        AddTensor(node.Inputs[0]);
        AddTensor(node.Inputs[1]);
        AddOutput();
    }
}

/// <summary>RESIZE_BILINEAR / RESIZE_NEAREST_NEIGHBOR (reference/resize_bilinear.h, resize_nearest_neighbor.h).</summary>
public sealed class ResizeOperation : SimpleOperation
{
    public ResizeOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var a = (Resize2DAttributes)node.Attributes!;
        var s = node.Inputs[0].Shape;
        float Scale(int inSize, int outSize) =>
            a.AlignCorners && outSize > 1 ? (inSize - 1) / (float)(outSize - 1) : inSize / (float)outSize;
        float sy = Scale(s.H, Dst.H), sx = Scale(s.W, Dst.W);
        string body;
        if (a.Bilinear)
        {
            // resize.cc / ReadBilinear: coordinates and interpolation in float, TO_FLT4 of the result.
            string scaled(string v, float sc) => a.HalfPixelCenters ? $"((float){v} + 0.5f) * {F(sc)} - 0.5f" : $"(float){v} * {F(sc)}";
            body = $$"""
                  float fy = {{scaled("Y", sy)}}, fx = {{scaled("x", sx)}};
                  int y0 = max((int)floor(fy), 0), y1 = min((int)ceil(fy), sshape.y - 1);
                  int x0 = max((int)floor(fx), 0), x1 = min((int)ceil(fx), sshape.x - 1);
                  float dy = fy - y0, dx = fx - x0;
                  FLT4 r = TO_FLT4(convert_float4(src[TIDX(x0, y0, S, b, sshape.x, sshape.y, sshape.w)]) * (1 - dy) * (1 - dx) +
                           convert_float4(src[TIDX(x0, y1, S, b, sshape.x, sshape.y, sshape.w)]) * dy * (1 - dx) +
                           convert_float4(src[TIDX(x1, y0, S, b, sshape.x, sshape.y, sshape.w)]) * (1 - dy) * dx +
                           convert_float4(src[TIDX(x1, y1, S, b, sshape.x, sshape.y, sshape.w)]) * dy * dx);
                """;
        }
        else
        {
            string offset = a.HalfPixelCenters ? "0.5f" : "0.0f";
            string near(string v, float sc, string size)
            {
                string e = a.AlignCorners ? $"(int)round(((float){v} + {offset}) * {F(sc)})" : $"(int)floor(((float){v} + {offset}) * {F(sc)})";
                e = $"min({e}, {size} - 1)";
                return a.HalfPixelCenters ? $"max({e}, 0)" : e;
            }
            body = $"  FLT4 r = src[TIDX({near("x", sx, "sshape.x")}, {near("Y", sy, "sshape.y")}, S, b, sshape.x, sshape.y, sshape.w)];";
        }
        Source = Prelude + $$"""
            __kernel void main_function(__global FLT4* src, int4 sshape, int schan, __global FLT4* dst, int4 dshape, int dchan) {
            {{Head}}
            {{body}}
              {{Store}}
            }
            """;
        AddTensor(node.Inputs[0]);
        ArgList.Add(new TensorArg(node.Outputs[0]));
        ArgList.Add(ShapeArg(Dst));
        ArgList.Add(new IntArg(Dst.C));
    }
}

/// <summary>
/// BATCH_MATMUL of A [.., M, K] and B [.., K, N] with broadcast batch dimensions. Both operands are rank-matched by
/// the parser so that M / K sit at W and C of A, K / N at W and C of B (transposed operands swap them).
/// </summary>
public sealed class MatMulOperation : ChannelMapOperation
{
    public MatMulOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var a = (MatMulAttributes)node.Attributes!;
        if (a.Rank2)
        {
            // Rank-2 operands: rows sit on the batch axis (port: Bhwc.Positions(2) = [B, C]).
            string rA = a.AdjX ? "read_scalar(srcA, shA, k, 0, 0, o[0])" : "read_scalar(srcA, shA, o[0], 0, 0, k)";
            string rB = a.AdjY ? "read_scalar(srcB, shB, o[3], 0, 0, k)" : "read_scalar(srcB, shB, k, 0, 0, o[3])";
            string kd = a.AdjX ? "shA.w" : "chA";
            Build("__global FLT4* srcA, int4 shA, int chA, __global FLT4* srcB, int4 shB, int chB,", $$"""
                      {{AccDecl}}
                      for (int k = 0; k < {{kd}}; k++) {{Acc(rA + " * " + rB)}}
                      v = {{AccValue}};
                """);
            AddTensor(node.Inputs[0]);
            AddTensor(node.Inputs[1]);
            AddOutput();
            return;
        }
        string readA = a.AdjX ? "read_scalar(srcA, shA, ab, ay, k, o[2])" : "read_scalar(srcA, shA, ab, ay, o[2], k)";
        string readB = a.AdjY ? "read_scalar(srcB, shB, bb, by, o[3], k)" : "read_scalar(srcB, shB, bb, by, k, o[3])";
        string kDim = a.AdjX ? "shA.x" : "chA";
        Build("__global FLT4* srcA, int4 shA, int chA, __global FLT4* srcB, int4 shB, int chB,", $$"""
                  int ab = shA.w == 1 ? 0 : o[0], ay = shA.y == 1 ? 0 : o[1];
                  int bb = shB.w == 1 ? 0 : o[0], by = shB.y == 1 ? 0 : o[1];
                  {{AccDecl}}
                  for (int k = 0; k < {{kDim}}; k++) {{Acc(readA + " * " + readB)}}
                  v = {{AccValue}};
            """);
        AddTensor(node.Inputs[0]);
        AddTensor(node.Inputs[1]);
        AddOutput();
    }
}
