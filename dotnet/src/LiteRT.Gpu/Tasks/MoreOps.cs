// Ports of tflite/delegates/gpu/common/tasks/{strided_slice.cc, split.cc (as slices), concat (PACK), tile.cc,
// padding.cc (mirror modes), space_to_depth.cc / depth_to_space.cc, cumsum.cc, gather.cc, add.cc (ADD_N),
// convolution_transposed.cc, conv_generic.cc (grouped)}.
// Port note: as in CoreOps.cs, one direct kernel per op over the slice layout instead of upstream's generators.
using System.Text;
using LiteRT.Gpu.Common;

namespace LiteRT.Gpu.Tasks;

/// <summary>SLICE / STRIDED_SLICE / SPLIT / SPLIT_V / UNPACK: input coordinate = start + i * stride per TfLite axis.</summary>
public sealed class SliceOperation : ChannelMapOperation
{
    public SliceOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var a = (SliceAttributes)node.Attributes!;
        var coords = new string[a.Starts.Length];
        for (int d = 0; d < coords.Length; d++) coords[d] = $"({a.Starts[d]} + t[{d}] * {a.Strides[d]})";
        Build("__global FLT4* src, int4 sshape, int schan,", $"""
                  {LinearIndex}
                  {Decompose(a.Counts, "t")}
                  v = {ReadTfl("src", "sshape", coords)};
            """);
        AddTensor(node.Inputs[0]);
        AddOutput();
    }
}

/// <summary>PACK: output axis <c>Axis</c> selects the input; the other coordinates index it.</summary>
public sealed class PackOperation : ChannelMapOperation
{
    public PackOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var a = (PackAttributes)node.Attributes!;
        var p = new StringBuilder();
        var lane = new StringBuilder();
        var coords = new List<string>();
        for (int d = 0; d < a.OutDims.Length; d++) if (d != a.Axis) coords.Add($"t[{d}]");
        for (int i = 0; i < node.Inputs.Count; i++)
        {
            p.Append($"__global FLT4* src{i}, int4 sh{i}, int ch{i}, ");
            lane.Append($"      {(i == 0 ? "" : "else ")}if (t[{a.Axis}] == {i}) v = {ReadTfl($"src{i}", $"sh{i}", coords)};\n");
            AddTensor(node.Inputs[i]);
        }
        Build(p.ToString(), $"""
                  {LinearIndex}
                  {Decompose(a.OutDims, "t")}
            {lane}
            """);
        AddOutput();
    }
}

/// <summary>TILE: input coordinate = output coordinate modulo the input extent.</summary>
public sealed class TileOperation : ChannelMapOperation
{
    public TileOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        Build("__global FLT4* src, int4 sshape, int schan,",
            "      v = read_scalar(src, sshape, o[0] % sshape.w, o[1] % sshape.y, o[2] % sshape.x, o[3] % schan);");
        AddTensor(node.Inputs[0]);
        AddOutput();
    }
}

/// <summary>MIRROR_PAD (REFLECT / SYMMETRIC), mirror_pad.cc GetInputDimension.</summary>
public sealed class MirrorPadOperation : ChannelMapOperation
{
    public MirrorPadOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var a = (PadAttributes)node.Attributes!;
        int off = a.Mode == PadMode.Symmetric ? 1 : 0;
        string M(int k, string size) => $"mirror(o[{k}] - {a.Before[k]}, {size})";
        Build("__global FLT4* src, int4 sshape, int schan,", $"      v = read_scalar(src, sshape, {M(0, "sshape.w")}, {M(1, "sshape.y")}, {M(2, "sshape.x")}, {M(3, "schan")});");
        Source = Source.Replace("__kernel void main_function", $$"""
            int mirror(int i, int n) {
              if (i < 0) return -i - {{off}};
              if (i >= n) return 2 * n - 2 + {{off}} - i;
              return i;
            }
            __kernel void main_function
            """);
        AddTensor(node.Inputs[0]);
        AddOutput();
    }
}

/// <summary>DEPTH_TO_SPACE / SPACE_TO_DEPTH (reference depth_to_space.h / space_to_depth.h channel order).</summary>
public sealed class SpaceDepthOperation : ChannelMapOperation
{
    public SpaceDepthOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        int bs = ((SpaceDepthAttributes)node.Attributes!).BlockSize;
        string code = node.Type == OperationType.DepthToSpace
            ? $"      v = read_scalar(src, sshape, o[0], o[1] / {bs}, o[2] / {bs}, ((o[1] % {bs}) * {bs} + o[2] % {bs}) * dchan + o[3]);"
            : $"""
                    int off = o[3] / schan;
                    v = read_scalar(src, sshape, o[0], o[1] * {bs} + off / {bs}, o[2] * {bs} + off % {bs}, o[3] % schan);
              """;
        Build("__global FLT4* src, int4 sshape, int schan,", code);
        AddTensor(node.Inputs[0]);
        AddOutput();
    }
}

/// <summary>CUMSUM along a BHWC axis, summed in the reference kernel's order (in float, like cumsum.cc).</summary>
public sealed class CumsumOperation : ChannelMapOperation
{
    public CumsumOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var a = (CumsumAttributes)node.Attributes!;
        int n = Bhwc.Dim(node.Inputs[0].Shape, a.Axis);
        string loop = a.Reverse
            ? $"for (int k = {n} - 1; k >= o[{a.Axis}]{(a.Exclusive ? " + 1" : "")}; k--)"
            : $"for (int k = 0; k {(a.Exclusive ? "<" : "<=")} o[{a.Axis}]; k++)";
        Build("__global FLT4* src, int4 sshape, int schan,", $$"""
                  int i[4] = {o[0], o[1], o[2], o[3]};
                  float acc = 0.0f;
                  {{loop}} { i[{{a.Axis}}] = k; acc += read_scalar(src, sshape, i[0], i[1], i[2], i[3]); }
                  v = (FLT)acc;
            """);
        AddTensor(node.Inputs[0]);
        AddOutput();
    }
}

/// <summary>GATHER (batch_dims 0) with constant or runtime int32 indices.</summary>
public sealed class GatherOperation : ChannelMapOperation
{
    public GatherOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var a = (GatherAttributes)node.Attributes!;
        int ri = a.IndexDims.Length;
        var flat = new StringBuilder("0");
        for (int d = 0; d < ri; d++) flat = new StringBuilder($"({flat}) * {a.IndexDims[d]} + t[{a.Axis + d}]");
        var coords = new List<string>();
        for (int d = 0; d < a.Axis; d++) coords.Add($"t[{d}]");
        coords.Add("k");
        for (int d = a.Axis + 1; d < a.InRank; d++) coords.Add($"t[{d - 1 + ri}]");
        bool runtime = node.Inputs.Count == 2;
        string index;
        if (runtime)
        {
            var ic = new List<string>();
            for (int d = 0; d < ri; d++) ic.Add($"t[{a.Axis + d}]");
            index = $"(int){ReadTfl("idx", "ishape", ic, ReadScalarFn(node.Inputs[1]))}";
        }
        else index = $"(int)idx[{flat}]";
        // Port note: runtime indices are clamped to the axis (the CPU kernel reports out-of-range indices).
        // Constant indices stay float in every precision (exact integers).
        Build($"__global FLT4* src, int4 sshape, int schan, {(runtime ? $"__global {Ptr(node.Inputs[1])}* idx, int4 ishape, int ichan" : "__global float* idx")},", $"""
                  {LinearIndex}
                  {Decompose(a.OutDims, "t")}
                  int k = clamp({index}, 0, {a.AxisSize - 1});
                  v = {ReadTfl("src", "sshape", coords)};
            """);
        AddTensor(node.Inputs[0]);
        if (runtime) AddTensor(node.Inputs[1]);
        else
        {
            var f = new float[Math.Max(1, a.Indices.Length)];
            for (int i = 0; i < a.Indices.Length; i++) f[i] = a.Indices[i];
            ArgList.Add(new ConstBufferArg(f, Float32: true));
        }
        AddOutput();
    }
}

/// <summary>ADD_N: sum of same-shape inputs, in input order.</summary>
public sealed class AddNOperation : SimpleOperation
{
    public AddNOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var p = new StringBuilder();
        var sum = new StringBuilder();
        for (int i = 0; i < node.Inputs.Count; i++)
        {
            p.Append($"__global FLT4* src{i}, ");
            sum.Append(i == 0 ? "" : " + ").Append($"src{i}[id]");
            ArgList.Add(new TensorArg(node.Inputs[i]));
        }
        Source = Prelude + $$"""
            __kernel void main_function({{p}}__global FLT4* dst, int4 dshape, int dchan) {
            {{Head}}
              int id = TIDX(x, Y, S, b, dshape.x, dshape.y, dshape.w);
              FLT4 r = {{sum}};
              {{Store}}
            }
            """;
        ArgList.Add(new TensorArg(node.Outputs[0]));
        ArgList.Add(ShapeArg(Dst));
        ArgList.Add(new IntArg(Dst.C));
    }
}

/// <summary>TRANSPOSE_CONV as a gather: output (y, x) takes input (y + pad - ky) / stride where that divides.</summary>
public sealed class ConvolutionTransposedOperation : SimpleOperation
{
    public ConvolutionTransposedOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var a = (ConvolutionTransposedAttributes)node.Attributes!;
        Source = Prelude + $$"""
            __kernel void main_function(__global FLT4* src, int4 sshape, int schan, __global FLT4* w, __global FLT4* bias,
                                        __global FLT4* dst, int4 dshape, int dchan) {
            {{Head}}
              {{AccumInit}}
              for (int ky = 0; ky < {{a.KH}}; ky++) {
                int ty = Y + {{a.PadTop}} - ky;
                if (ty < 0 || ty % {{a.StrideH}} != 0) continue;
                int iy = ty / {{a.StrideH}};
                if (iy >= sshape.y) continue;
                for (int kx = 0; kx < {{a.KW}}; kx++) {
                  int tx = x + {{a.PadLeft}} - kx;
                  if (tx < 0 || tx % {{a.StrideW}} != 0) continue;
                  int ix = tx / {{a.StrideW}};
                  if (ix >= sshape.x) continue;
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

/// <summary>Grouped CONV_2D: output channel oc reads the I input channels of group oc / (O / groups).</summary>
public sealed class GroupedConvolutionOperation : ChannelMapOperation
{
    public GroupedConvolutionOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var a = (Convolution2DAttributes)node.Attributes!;
        int opg = a.O / a.Groups;
        Build("__global FLT4* src, int4 sshape, int schan, __global FLT* w, __global FLT* bias,", $$"""
                  int oc = o[3], g = oc / {{opg}};
                  {{(Precision == CalculationsPrecision.F32 ? "FLT acc = bias[oc];" : AccDecl)}}
                  for (int ky = 0; ky < {{a.KH}}; ky++) {
                    int iy = o[1] * {{a.StrideH}} - {{a.PadTop}} + ky * {{a.DilationH}};
                    if (iy < 0 || iy >= sshape.y) continue;
                    for (int kx = 0; kx < {{a.KW}}; kx++) {
                      int ix = o[2] * {{a.StrideW}} - {{a.PadLeft}} + kx * {{a.DilationW}};
                      if (ix < 0 || ix >= sshape.x) continue;
                      __global FLT* wp = w + ((oc * {{a.KH}} + ky) * {{a.KW}} + kx) * {{a.I}};
                      for (int ic = 0; ic < {{a.I}}; ic++) {{Acc($"read_scalar(src, sshape, o[0], iy, ix, g * {a.I} + ic) * wp[ic]")}}
                    }
                  }
                  v = {{(Precision == CalculationsPrecision.F32 ? "acc" : "(FLT)acc + bias[oc]")}};
            """);
        AddTensor(node.Inputs[0]);
        ArgList.Add(new ConstBufferArg(a.Weights));
        ArgList.Add(new ConstBufferArg(BiasOrZero(a.Bias, a.O)));
        AddOutput();
    }
}

/// <summary>SELECT / SELECT_V2: cond != 0 ? x : y, each operand broadcast (operands are rank-aligned by the parser).</summary>
public sealed class SelectOperation : SimpleOperation
{
    public SelectOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        Source = Prelude + $$"""
            FLT4 read_bcast(__global FLT4* p, int4 sh, int c, int x, int y, int s, int b) {
              int xx = sh.x == 1 ? 0 : x, yy = sh.y == 1 ? 0 : y, ss = sh.z == 1 ? 0 : s, bb = sh.w == 1 ? 0 : b;
              FLT4 v = p[TIDX(xx, yy, ss, bb, sh.x, sh.y, sh.w)];
              return c == 1 ? (FLT4)(v.x) : v;
            }
            __kernel void main_function(__global FLT4* cnd, int4 cshape, int cchan, __global FLT4* src0, int4 s0shape, int s0chan,
                                        __global FLT4* src1, int4 s1shape, int s1chan, __global FLT4* dst, int4 dshape, int dchan) {
            {{Head}}
              FLT4 c = read_bcast(cnd, cshape, cchan, x, Y, S, b);
              FLT4 a = read_bcast(src0, s0shape, s0chan, x, Y, S, b);
              FLT4 e = read_bcast(src1, s1shape, s1chan, x, Y, S, b);
              FLT4 r = (FLT4)(c.x != 0 ? a.x : e.x, c.y != 0 ? a.y : e.y, c.z != 0 ? a.z : e.z, c.w != 0 ? a.w : e.w);
              {{Store}}
            }
            """;
        for (int i = 0; i < 3; i++) AddTensor(node.Inputs[i]);
        ArgList.Add(new TensorArg(node.Outputs[0]));
        ArgList.Add(ShapeArg(Dst));
        ArgList.Add(new IntArg(Dst.C));
    }
}

/// <summary>ONE_HOT: on_value where the index equals the coordinate along the new axis, off_value elsewhere.</summary>
public sealed class OneHotOperation : ChannelMapOperation
{
    public OneHotOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var a = (OneHotAttributes)node.Attributes!;
        var coords = new List<string>();
        for (int d = 0; d < a.OutDims.Length; d++) if (d != a.Axis) coords.Add($"t[{d}]");
        Build($"__global {Ptr(node.Inputs[0])}* src, int4 sshape, int schan,", $"""
                  {LinearIndex}
                  {Decompose(a.OutDims, "t")}
                  int iv = (int){ReadTfl("src", "sshape", coords, ReadScalarFn(node.Inputs[0]))};
                  v = iv == t[{a.Axis}] ? INIT_FLT({F(a.On)}) : INIT_FLT({F(a.Off)});
            """);
        AddTensor(node.Inputs[0]);
        AddOutput();
    }
}

/// <summary>
/// Port of tasks/max_unpooling.cc: output (X, Y) reads the input cell (X + pad) / stride and keeps each lane whose
/// row-major window index equals the stored index (pad = <c>padding.appended</c>, as upstream passes it).
/// </summary>
public sealed class MaxUnpoolingOperation : SimpleOperation
{
    public MaxUnpoolingOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        var a = (MaxUnpooling2DAttributes)node.Attributes!;
        Source = Prelude + $$"""
            __kernel void main_function(__global FLT4* src, int4 sshape, int schan, __global {{Ptr(node.Inputs[1])}}* ind_t, int4 ishape, int ichan,
                                        __global FLT4* dst, int4 dshape, int dchan) {
            {{Head}}
              int src_x = (x + {{a.PadW}}) / {{a.StrideW}};
              int t_x = x - (src_x * {{a.StrideW}} - {{a.PadW}});
              int src_y = (Y + {{a.PadH}}) / {{a.StrideH}};
              int t_y = Y - (src_y * {{a.StrideH}} - {{a.PadH}});
              int t_index = t_y * {{a.KW}} + t_x;
              bool inside = src_x >= 0 && src_x < sshape.x && src_y >= 0 && src_y < sshape.y;
              src_x = clamp(src_x, 0, sshape.x - 1);
              src_y = clamp(src_y, 0, sshape.y - 1);
              FLT4 v = src[TIDX(src_x, src_y, S, b, sshape.x, sshape.y, sshape.w)];
              int4 ind = convert_int4(ind_t[TIDX(src_x, src_y, S, b, ishape.x, ishape.y, ishape.w)]);
              v *= (FLT)(inside ? 1 : 0);
              ind *= inside ? 1 : 0;
              FLT4 r;
              r.x = t_index == ind.x ? v.x : INIT_FLT(0.0f);
              r.y = t_index == ind.y ? v.y : INIT_FLT(0.0f);
              r.z = t_index == ind.z ? v.z : INIT_FLT(0.0f);
              r.w = t_index == ind.w ? v.w : INIT_FLT(0.0f);
              {{Store}}
            }
            """;
        AddTensor(node.Inputs[0]);
        AddTensor(node.Inputs[1]);
        ArgList.Add(new TensorArg(node.Outputs[0]));
        ArgList.Add(ShapeArg(Dst));
        ArgList.Add(new IntArg(Dst.C));
    }
}

/// <summary>
/// Port of tasks/resampler.cc: bilinear interpolation of src at warp's (x, y) coordinates, reading zero outside the
/// source (the kernel variant without hardware zero clamp).
/// </summary>
public sealed class ResamplerOperation : SimpleOperation
{
    public ResamplerOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(node, precision)
    {
        Source = Prelude + $$"""
            __kernel void main_function(__global FLT4* src, int4 sshape, int schan, __global FLT4* warp, int4 wshape, int wchan,
                                        __global FLT4* dst, int4 dshape, int dchan) {
            {{Head}}
              float2 f_coords = convert_float4(warp[TIDX(x, Y, 0, b, wshape.x, wshape.y, wshape.w)]).xy;
              float2 f_coords_floor = floor(f_coords);
              int4 st;
              st.xy = convert_int2(f_coords_floor);
              st.zw = st.xy + (int2)(1, 1);
              float2 t = f_coords - f_coords_floor;
              bool stx_in = st.x >= 0 && st.x < sshape.x;
              bool stz_in = st.z >= 0 && st.z < sshape.x;
              bool sty_in = st.y >= 0 && st.y < sshape.y;
              bool stw_in = st.w >= 0 && st.w < sshape.y;
              float4 src0 = (stx_in && sty_in) ? convert_float4(src[TIDX(st.x, st.y, S, b, sshape.x, sshape.y, sshape.w)]) : (float4)(0.0f);
              float4 src1 = (stz_in && sty_in) ? convert_float4(src[TIDX(st.z, st.y, S, b, sshape.x, sshape.y, sshape.w)]) : (float4)(0.0f);
              float4 src2 = (stx_in && stw_in) ? convert_float4(src[TIDX(st.x, st.w, S, b, sshape.x, sshape.y, sshape.w)]) : (float4)(0.0f);
              float4 src3 = (stz_in && stw_in) ? convert_float4(src[TIDX(st.z, st.w, S, b, sshape.x, sshape.y, sshape.w)]) : (float4)(0.0f);
              FLT4 r = (FLT4)(mix(mix(src0, src1, t.x), mix(src2, src3, t.x), t.y));
              {{Store}}
            }
            """;
        AddTensor(node.Inputs[0]);
        AddTensor(node.Inputs[1]);
        ArgList.Add(new TensorArg(node.Outputs[0]));
        ArgList.Add(ShapeArg(Dst));
        ArgList.Add(new IntArg(Dst.C));
    }
}
