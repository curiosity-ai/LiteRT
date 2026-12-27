// Port of tflite/delegates/gpu/common/tasks/elementwise.cc (GetOneInputCode / GetTwoInputCode) and relu.cc.
using LiteRT.Gpu.Common;

namespace LiteRT.Gpu.Tasks;

public sealed class ElementwiseOperation : GpuOperation
{
    private readonly List<KernelArg> _args = [];
    private readonly string _code;
    private readonly BHWC _dst;

    public ElementwiseOperation(Node node, CalculationsPrecision precision = CalculationsPrecision.F32) : base(precision)
    {
        Node = node;
        _dst = node.Outputs[0].Shape;
        var attr = node.Attributes as ElementwiseAttributes;
        string op;
        string second;
        string param;
        if (node.Inputs.Count == 2)
        {
            op = TwoInputCode(node.Type);
            second = "read_bcast(src1, s1shape, s1chan, x, Y, S, b)";
            param = "__global FLT4* src1, int4 s1shape, int s1chan,";
        }
        else if (attr?.Linear != null)
        {
            op = TwoInputCode(node.Type);
            second = "lin[S]";
            param = "__global FLT4* lin,";
        }
        else if (attr?.Scalar != null)
        {
            op = TwoInputCode(node.Type);
            second = "INIT_FLT4(scalar)";
            param = "float scalar,";
        }
        else
        {
            op = OneInputCode(node, precision);
            second = "";
            param = "";
        }
        if (attr?.RuntimeTensorIsSecond == true) op = op.Replace("$1", "§").Replace("$2", "$1").Replace("§", "$2");
        string body = op.Replace("$0", "r").Replace("$1", "in0").Replace("$2", "in1");
        // Only CAST reads or writes float-stored integer values (its input / output may be int32).
        var in0v = node.Inputs[0];
        var outv = node.Outputs[0];
        _code = Prelude + $$"""
            FLT4 read_bcast(__global FLT4* p, int4 sh, int c, int x, int y, int s, int b) {
              int xx = sh.x == 1 ? 0 : x, yy = sh.y == 1 ? 0 : y, ss = sh.z == 1 ? 0 : s, bb = sh.w == 1 ? 0 : b;
              FLT4 v = p[TIDX(xx, yy, ss, bb, sh.x, sh.y, sh.w)];
              return c == 1 ? (FLT4)(v.x) : v;
            }
            FLT4 read_bcast_f32(__global float4* p, int4 sh, int c, int x, int y, int s, int b) {
              int xx = sh.x == 1 ? 0 : x, yy = sh.y == 1 ? 0 : y, ss = sh.z == 1 ? 0 : s, bb = sh.w == 1 ? 0 : b;
              FLT4 v = TO_FLT4(p[TIDX(xx, yy, ss, bb, sh.x, sh.y, sh.w)]);
              return c == 1 ? (FLT4)(v.x) : v;
            }
            __kernel void main_function(__global {{Ptr(in0v)}}* src0, int4 s0shape, int s0chan, {{param}}
                                        __global {{Ptr(outv)}}* dst, int4 dshape, int dchan) {
              int X = get_global_id(0), Y = get_global_id(1), S = get_global_id(2);
              if (X >= dshape.x * dshape.w || Y >= dshape.y || S >= dshape.z) return;
              int x = X / dshape.w, b = X % dshape.w;
              FLT4 in0 = {{(Mismatch(in0v) ? "read_bcast_f32" : "read_bcast")}}(src0, s0shape, s0chan, x, Y, S, b);
              {{(second.Length > 0 ? $"FLT4 in1 = {second};" : "")}}
              FLT4 r;
              {{body}}
              {{StoreTo(outv, "dst", "TIDX(x, Y, S, b, dshape.x, dshape.y, dshape.w)", "r", "S", "dchan")}}
            }
            """;
        var s0 = node.Inputs[0].Shape;
        _args.Add(new TensorArg(node.Inputs[0]));
        _args.Add(ShapeArg(s0));
        _args.Add(new IntArg(s0.C));
        if (node.Inputs.Count == 2)
        {
            var s1 = node.Inputs[1].Shape;
            _args.Add(new TensorArg(node.Inputs[1]));
            _args.Add(ShapeArg(s1));
            _args.Add(new IntArg(s1.C));
        }
        else if (attr?.Linear != null) _args.Add(new ConstBufferArg(PadToSlices(attr.Linear)));
        else if (attr?.Scalar != null) _args.Add(new FloatArg(attr.Scalar.Value));
        _args.Add(new TensorArg(node.Outputs[0]));
        _args.Add(ShapeArg(_dst));
        _args.Add(new IntArg(_dst.C));
    }

    public override string Code => _code;
    public override IReadOnlyList<KernelArg> Args => _args;
    public override (int X, int Y, int Z) Grid => (_dst.W * _dst.B, _dst.H, _dst.Slices);

    /// <summary>GetOneInputCode (precise, non-native variants: the port builds F32 programs).</summary>
    private static string OneInputCode(Node node, CalculationsPrecision precision) => node.Type switch
    {
        OperationType.Abs => "$0 = fabs($1);",
        OperationType.Cast => node.Attributes switch
        {
            // cast.cc: float -> int32 truncates, anything -> bool is (x != 0); integer / bool values are exact floats.
            LiteRT.Runtime.TfLiteType.Int32 => "$0 = trunc($1);",
            LiteRT.Runtime.TfLiteType.Bool => Lanes("$1.{0} != INIT_FLT(0.0f)"),
            _ => "$0 = $1;",
        },
        OperationType.Ceil => "$0 = ceil($1);",
        OperationType.Copy => "$0 = $1;",
        OperationType.Cos => "$0 = cos($1);",
        OperationType.Elu => """
            $0.x = $1.x < INIT_FLT(0.0f) ? expm1($1.x) : $1.x;
            $0.y = $1.y < INIT_FLT(0.0f) ? expm1($1.y) : $1.y;
            $0.z = $1.z < INIT_FLT(0.0f) ? expm1($1.z) : $1.z;
            $0.w = $1.w < INIT_FLT(0.0f) ? expm1($1.w) : $1.w;
            """,
        OperationType.Exp => "$0 = exp($1);",
        OperationType.Floor => "$0 = floor($1);",
        OperationType.Gelu when node.Attributes is "approximate" =>
            "$0 = INIT_FLT4(0.5f) * $1 * (INIT_FLT4(1.0f) + tanh(INIT_FLT4(0.7978845608f) * ($1 + INIT_FLT4(0.044715f) * $1 * $1 * $1)));",
        OperationType.Gelu => "$0 = INIT_FLT4(0.5f) * $1 * erfc($1 * INIT_FLT4(-0.70710678118654752440f));",
        OperationType.HardSwish => "$0 = $1 * clamp($1 * INIT_FLT(0.16666667f) + INIT_FLT(0.5f), INIT_FLT4(0.0f), INIT_FLT4(1.0f));",
        OperationType.Log => "$0 = log($1);",
        OperationType.Neg => "$0 = -($1);",
        OperationType.Rsqrt => "$0 = rsqrt($1);",
        OperationType.Sigmoid => "$0 = INIT_FLT4(1.0f) / (INIT_FLT4(1.0f) + exp(-($1)));",
        OperationType.Sign => "$0 = sign($1);",
        OperationType.Sin => "$0 = sin($1);",
        OperationType.Sqrt => "$0 = sqrt($1);",
        OperationType.Square => "$0 = $1 * $1;",
        OperationType.Tanh => "$0 = tanh($1);",
        OperationType.Relu => ReluCode((ReLUAttributes)node.Attributes!),
        OperationType.QuantizeAndDequantize => QuantizeAndDequantizeCode((QuantizeAndDequantizeAttributes)node.Attributes!, precision),
        _ => throw new GpuDelegateException($"No elementwise code for {node.Type}."),
    };

    /// <summary>
    /// quantize_and_dequantize.cc CreateQuantizeAndDequantize: the attributes as floats (F32) or halves (the INIT_FLT4
    /// of the literals rounds them as <c>half(float)</c> does); in the F16 precisions a scale below the smallest normal
    /// half (2^-14 ~ 0.000062f) is raised to 0.000062f.
    /// </summary>
    private static string QuantizeAndDequantizeCode(QuantizeAndDequantizeAttributes a, CalculationsPrecision precision)
    {
        float scale = precision != CalculationsPrecision.F32 && a.Scale < 0.000062f ? 0.000062f : a.Scale;
        return $$"""
            {
              FLT4 clamped_value = min(INIT_FLT4({{F(a.Max)}}), max(INIT_FLT4({{F(a.Min)}}), $1));
              FLT4 quantized_value = round((clamped_value - INIT_FLT4({{F(a.Min)}})) / INIT_FLT4({{F(scale)}}));
              $0 = quantized_value * INIT_FLT4({{F(scale)}}) + INIT_FLT4({{F(a.Min)}});
            }
            """;
    }

    /// <summary>relu.cc CreateReLU.</summary>
    private static string ReluCode(ReLUAttributes a)
    {
        string min = a.Alpha != 0 ? $"min($1 * INIT_FLT({F(a.Alpha)}), INIT_FLT(0.0f))" : $"INIT_FLT4({F(a.ActivationMin)})";
        return a.Clip != 0 ? $"$0 = clamp($1, {min}, INIT_FLT4({F(a.Clip)}));" : $"$0 = max($1, {min});";
    }

    /// <summary>A C float literal (always with a decimal point or exponent, e.g. 0.0f, -1.0f, 1E-05f).</summary>
    internal static string F(float v)
    {
        string s = v.ToString("R", System.Globalization.CultureInfo.InvariantCulture);
        if (float.IsPositiveInfinity(v)) return "INFINITY";
        if (float.IsNegativeInfinity(v)) return "(-INFINITY)";
        if (!s.Contains('.') && !s.Contains('E')) s += ".0";
        return s + "f";
    }

    /// <summary>Upstream's per-component form <c>$0.x = ...; $0.y = ...</c> ({0} = component).</summary>
    private static string Lanes(string expr) =>
        string.Concat("xyzw".Select(c => $"$0.{c} = {string.Format(expr, c)};\n"));

    /// <summary>GetTwoInputCode.</summary>
    private static string TwoInputCode(OperationType t) => t switch
    {
        OperationType.Equal => Lanes("$1.{0} == $2.{0}"),
        OperationType.NotEqual => Lanes("$1.{0} != $2.{0}"),
        OperationType.Greater => Lanes("$1.{0} > $2.{0}"),
        OperationType.GreaterEqual => Lanes("$1.{0} >= $2.{0}"),
        OperationType.Less => Lanes("$1.{0} < $2.{0}"),
        OperationType.LessEqual => Lanes("$1.{0} <= $2.{0}"),
        OperationType.LogicalAnd => Lanes("($1.{0} != 0) && ($2.{0} != 0)"),
        OperationType.Add => "$0 = $1 + $2;",
        OperationType.Div => "$0 = $1 / $2;",
        OperationType.FloorDiv => "$0 = floor($1 / $2);",
        OperationType.FloorMod => "$0 = $1 - floor($1 / $2) * $2;",
        OperationType.Maximum => "$0 = max($1, $2);",
        OperationType.Minimum => "$0 = min($1, $2);",
        OperationType.Mul => "$0 = $1 * $2;",
        OperationType.Pow => "$0 = pow($1, $2);",
        OperationType.Prelu => "$0 = max($1, INIT_FLT4(0.0f)) + $2 * min($1, INIT_FLT4(0.0f));",
        OperationType.SquaredDiff => "$0 = ($1 - $2) * ($1 - $2);",
        OperationType.Sub => "$0 = $1 - $2;",
        _ => throw new GpuDelegateException($"No two-input code for {t}."),
    };
}
