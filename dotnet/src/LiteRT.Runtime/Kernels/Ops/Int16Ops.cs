// 16x8 quantization (int16 activations, int8 weights). Bit-exact ports of the reference kernels:
//   reference_integer_ops::FullyConnected / FullyConnectedPerChannel (int16, float-scale rounding),
//   reference_integer_ops::ConvPerChannel (int16, int32 or int64 accumulators),
//   reference_integer_ops::DepthwiseConvPerChannel (int16, int64 accumulators),
//   reference_integer_ops::Tanh / Logistic (int16, sigmoid_table_uint16),
//   reference_ops::SoftmaxInt16 with the LUTPopulate<int16_t> tables (activations.cc).
// Port note: dot products use exact SIMD sums (SubByteDot.DotI16I8, int16 x int8 products widen without
// overflow); the int32-accumulator variants truncate the exact sum, which equals the reference's wrapping
// int32 arithmetic. Requantization is the reference code.
using LiteRT.Runtime.Kernels.Internal;
using static LiteRT.Runtime.Kernels.KernelUtil;
using static LiteRT.Runtime.Kernels.Internal.QuantizationUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal static unsafe class Int16Kernels
{
    /// <summary>Tests: scalar reference dot products and no channel vectorization (per thread).</summary>
    [ThreadStatic] internal static bool ForceReference;

    private static long Dot(short* x, sbyte* f, int n)
    {
        if (!ForceReference) return SubByteDot.DotI16I8(x, f, n);
        long s = 0;
        for (int i = 0; i < n; i++) s += x[i] * f[i];
        return s;
    }

    /// <summary>The accumulator type follows the quantized bias type (int32, else int64), like upstream.</summary>
    public static bool UseInt32Accumulator(TfLiteTensor? bias, TfLiteType optionBiasType)
    {
        if (optionBiasType is not (TfLiteType.NoType or TfLiteType.Float32))
        {
            Ensure(optionBiasType is TfLiteType.Int32 or TfLiteType.Int64);
            Ensure(bias == null || bias.Type == optionBiasType);
            return optionBiasType == TfLiteType.Int32;
        }
        return bias != null && bias.Type == TfLiteType.Int32;
    }

    private static long BiasAt(TfLiteTensor? bias, int i) =>
        bias == null ? 0 : bias.Type == TfLiteType.Int64 ? ((long*)bias.Data)[i] : ((int*)bias.Data)[i];

    // ------------------------------------------------------------------- FULLY_CONNECTED
    /// <summary>FullyConnectedInt16 / FullyConnectedPerChannelInt16 (kReference): round(acc · s_in·s_w / s_out).</summary>
    public static void FullyConnected(TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias, TfLiteTensor output,
        bool int32Acc, int actMin, int actMax)
    {
        int depth = filter.Dims[1], units = filter.Dims[0];
        int batches = (int)(input.NumElements / depth);
        short* inp = (short*)input.Data;
        sbyte* w = (sbyte*)filter.Data;
        short* o = (short*)output.Data;
        int inOff = -input.Params.ZeroPoint, wOff = -filter.Params.ZeroPoint, outOff = output.Params.ZeroPoint;
        var affine = filter.Quantization.Affine;
        bool perChannel = affine != null && affine.Scale.Length > 1;
        if (perChannel) wOff = 0; // per-channel weights are symmetric by spec
        double sIn = input.Params.Scale, sOut = output.Params.Scale;
        for (int b = 0; b < batches; b++)
            for (int oc = 0; oc < units; oc++)
            {
                short* x = inp + (long)b * depth;
                sbyte* f = w + (long)oc * depth;
                // Σ (f + wOff)(x + inOff) = Σ f·x + wOff·Σ x + inOff·Σ f + depth·wOff·inOff (exact in int64).
                long acc64 = Dot(x, f, depth);
                if (wOff != 0 || inOff != 0)
                {
                    long sx = 0, sf = 0;
                    for (int d = 0; d < depth; d++) { sx += x[d]; sf += f[d]; }
                    acc64 += wOff * sx + inOff * sf + (long)depth * wOff * inOff;
                }
                int acc32 = unchecked((int)acc64);
                if (bias != null)
                {
                    if (int32Acc) acc32 = unchecked(acc32 + (int)BiasAt(bias, oc));
                    else acc64 += BiasAt(bias, oc);
                }
                double fs = perChannel ? affine!.Scale[oc] : filter.Params.Scale;
                double eff = sIn * fs / sOut;
                double accD = int32Acc ? acc32 : acc64;
                int v = (int)Math.Round(accD * eff, MidpointRounding.AwayFromZero);
                v += outOff;
                v = Math.Max(v, actMin);
                v = Math.Min(v, actMax);
                o[(long)b * units + oc] = (short)v;
            }
    }

    // ------------------------------------------------------------------- CONV_2D
    /// <summary>reference_integer_ops::ConvPerChannel for int16 input (no input offset; zero point 0).</summary>
    public static void Conv(TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias, TfLiteTensor output, TfLiteConvParams p,
        TfLitePaddingValues pad, int[] mult, int[] shift, int actMin, int actMax, bool int32Acc)
    {
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], inC = input.Dims[3];
        int outC = filter.Dims[0], fh = filter.Dims[1], fw = filter.Dims[2], fIn = filter.Dims[3];
        int outH = output.Dims[1], outW = output.Dims[2];
        int groups = inC / fIn, perGroup = outC / groups;
        short* inp = (short*)input.Data;
        sbyte* w = (sbyte*)filter.Data;
        short* o = (short*)output.Data;
        for (int b = 0; b < batches; b++)
            for (int oy = 0; oy < outH; oy++)
            {
                int iy0 = oy * p.StrideHeight - pad.Height;
                for (int ox = 0; ox < outW; ox++)
                {
                    int ix0 = ox * p.StrideWidth - pad.Width;
                    for (int oc = 0; oc < outC; oc++)
                    {
                        int g = oc / perGroup;
                        long acc64 = 0;
                        int acc32 = 0;
                        for (int ky = 0; ky < fh; ky++)
                        {
                            int iy = iy0 + p.DilationHeightFactor * ky;
                            if ((uint)iy >= (uint)inH) continue;
                            if (p.DilationWidthFactor == 1 && groups == 1)
                            {
                                // In-bounds taps of this filter row are one contiguous run of input and filter.
                                int kxs = Math.Max(0, -ix0), kxe = Math.Min(fw, inW - ix0);
                                if (kxe > kxs)
                                    acc64 += Dot(inp + (((long)b * inH + iy) * inW + ix0 + kxs) * inC,
                                        w + (((long)oc * fh + ky) * fw + kxs) * fIn, (kxe - kxs) * fIn);
                                continue;
                            }
                            for (int kx = 0; kx < fw; kx++)
                            {
                                int ix = ix0 + p.DilationWidthFactor * kx;
                                if ((uint)ix >= (uint)inW) continue;
                                short* x = inp + (((long)b * inH + iy) * inW + ix) * inC + g * fIn;
                                sbyte* f = w + (((long)oc * fh + ky) * fw + kx) * fIn;
                                acc64 += Dot(x, f, fIn);
                            }
                        }
                        acc32 = unchecked((int)acc64);
                        int v;
                        if (int32Acc)
                        {
                            if (bias != null) acc32 = unchecked(acc32 + (int)BiasAt(bias, oc));
                            v = MultiplyByQuantizedMultiplier(acc32, mult[oc], shift[oc]);
                        }
                        else
                        {
                            if (bias != null) acc64 += BiasAt(bias, oc);
                            v = MultiplyByQuantizedMultiplier(acc64, mult[oc], shift[oc]);
                        }
                        v = Math.Max(v, actMin);
                        v = Math.Min(v, actMax);
                        o[(((long)b * outH + oy) * outW + ox) * outC + oc] = (short)v;
                    }
                }
            }
    }

    // ------------------------------------------------------------------- DEPTHWISE_CONV_2D
    /// <summary>reference_integer_ops::DepthwiseConvPerChannel for int16 input (int64 accumulators and bias).</summary>
    public static void Depthwise(TfLiteTensor input, TfLiteTensor filter, TfLiteTensor? bias, TfLiteTensor output,
        TfLiteDepthwiseConvParams p, TfLitePaddingValues pad, int dm, int[] mult, int[] shift, int actMin, int actMax)
    {
        int batches = input.Dims[0], inH = input.Dims[1], inW = input.Dims[2], inC = input.Dims[3];
        int fh = filter.Dims[1], fw = filter.Dims[2];
        int outH = output.Dims[1], outW = output.Dims[2], outC = output.Dims[3];
        short* inp = (short*)input.Data;
        sbyte* w = (sbyte*)filter.Data;
        short* o = (short*)output.Data;
        bool vec = !ForceReference && System.Runtime.Intrinsics.X86.Avx2.IsSupported && fh * fw <= 512 && (dm == 1 || outC <= 4096);
        int* accV = stackalloc int[8];
        // Input channel of each output channel (oc / dm), computed once.
        int* icOf = stackalloc int[vec && dm != 1 ? outC : 1];
        if (vec && dm != 1) for (int oc = 0; oc < outC; oc++) icOf[oc] = oc / dm;
        for (int b = 0; b < batches; b++)
            for (int oy = 0; oy < outH; oy++)
                for (int ox = 0; ox < outW; ox++)
                {
                    int c0 = 0;
                    if (vec)
                    {
                        // Σ over taps of int16 x int8 products (|·| < 2^22, at most 512 taps): exact in int32 lanes.
                        int ix0 = ox * p.StrideWidth - pad.Width, iy0 = oy * p.StrideHeight - pad.Height;
                        long obase = (((long)b * outH + oy) * outW + ox) * outC;
                        for (; c0 + 8 <= outC; c0 += 8)
                        {
                            var acc = System.Runtime.Intrinsics.Vector256<int>.Zero;
                            for (int ky = 0; ky < fh; ky++)
                            {
                                int iy = iy0 + p.DilationHeightFactor * ky;
                                if ((uint)iy >= (uint)inH) continue;
                                for (int kx = 0; kx < fw; kx++)
                                {
                                    int ix = ix0 + p.DilationWidthFactor * kx;
                                    if ((uint)ix >= (uint)inW) continue;
                                    short* xp = inp + (((long)b * inH + iy) * inW + ix) * inC;
                                    var xv = dm == 1 ? System.Runtime.Intrinsics.X86.Avx2.ConvertToVector256Int32(xp + c0)
                                        : System.Runtime.Intrinsics.Vector256.Create((int)xp[icOf[c0]], xp[icOf[c0 + 1]], xp[icOf[c0 + 2]],
                                            xp[icOf[c0 + 3]], xp[icOf[c0 + 4]], xp[icOf[c0 + 5]], xp[icOf[c0 + 6]], xp[icOf[c0 + 7]]);
                                    var fv = System.Runtime.Intrinsics.X86.Avx2.ConvertToVector256Int32(w + ((long)ky * fw + kx) * outC + c0);
                                    acc += xv * fv;
                                }
                            }
                            System.Runtime.Intrinsics.Vector256.Store(acc, accV);
                            for (int j = 0; j < 8; j++)
                            {
                                int oc = c0 + j;
                                long a = accV[j];
                                if (bias != null) a += BiasAt(bias, oc);
                                int v = MultiplyByQuantizedMultiplier(a, mult[oc], shift[oc]);
                                v = Math.Max(v, actMin);
                                v = Math.Min(v, actMax);
                                o[obase + oc] = (short)v;
                            }
                        }
                    }
                    for (int oc = c0; oc < outC; oc++)
                        {
                            int ic = oc / dm;
                            int ix0 = ox * p.StrideWidth - pad.Width, iy0 = oy * p.StrideHeight - pad.Height;
                            long acc = 0;
                            for (int ky = 0; ky < fh; ky++)
                                for (int kx = 0; kx < fw; kx++)
                                {
                                    int ix = ix0 + p.DilationWidthFactor * kx, iy = iy0 + p.DilationHeightFactor * ky;
                                    if ((uint)ix >= (uint)inW || (uint)iy >= (uint)inH) continue;
                                    acc += (long)w[((long)ky * fw + kx) * outC + oc] * inp[(((long)b * inH + iy) * inW + ix) * inC + ic];
                                }
                            if (bias != null) acc += BiasAt(bias, oc);
                            int v = MultiplyByQuantizedMultiplier(acc, mult[oc], shift[oc]);
                            v = Math.Max(v, actMin);
                            v = Math.Min(v, actMax);
                            o[(((long)b * outH + oy) * outW + ox) * outC + oc] = (short)v;
                        }
                }
    }

    // ------------------------------------------------------------------- TANH / LOGISTIC
    private static readonly ushort[] SigmoidTableUint16 =
    [
        32768, 33451, 34133, 34813, 35493, 36169, 36843, 37513, 38180, 38841, 39498,
        40149, 40794, 41432, 42064, 42688, 43304, 43912, 44511, 45102, 45683, 46255,
        46817, 47369, 47911, 48443, 48964, 49475, 49975, 50464, 50942, 51409, 51865,
        52311, 52745, 53169, 53581, 53983, 54374, 54755, 55125, 55485, 55834, 56174,
        56503, 56823, 57133, 57433, 57724, 58007, 58280, 58544, 58800, 59048, 59288,
        59519, 59743, 59959, 60168, 60370, 60565, 60753, 60935, 61110, 61279, 61441,
        61599, 61750, 61896, 62036, 62172, 62302, 62428, 62549, 62666, 62778, 62886,
        62990, 63090, 63186, 63279, 63368, 63454, 63536, 63615, 63691, 63765, 63835,
        63903, 63968, 64030, 64090, 64148, 64204, 64257, 64308, 64357, 64405, 64450,
        64494, 64536, 64576, 64614, 64652, 64687, 64721, 64754, 64786, 64816, 64845,
        64873, 64900, 64926, 64950, 64974, 64997, 65019, 65039, 65060, 65079, 65097,
        65115, 65132, 65149, 65164, 65179, 65194, 65208, 65221, 65234, 65246, 65258,
        65269, 65280, 65291, 65301, 65310, 65319, 65328, 65337, 65345, 65352, 65360,
        65367, 65374, 65381, 65387, 65393, 65399, 65404, 65410, 65415, 65420, 65425,
        65429, 65433, 65438, 65442, 65445, 65449, 65453, 65456, 65459, 65462, 65465,
        65468, 65471, 65474, 65476, 65479, 65481, 65483, 65485, 65488, 65489, 65491,
        65493, 65495, 65497, 65498, 65500, 65501, 65503, 65504, 65505, 65507, 65508,
        65509, 65510, 65511, 65512, 65513, 65514, 65515, 65516, 65517, 65517, 65518,
        65519, 65520, 65520, 65521, 65522, 65522, 65523, 65523, 65524, 65524, 65525,
        65525, 65526, 65526, 65526, 65527, 65527, 65528, 65528, 65528, 65529, 65529,
        65529, 65529, 65530, 65530, 65530, 65530, 65531, 65531, 65531, 65531, 65531,
        65532, 65532, 65532, 65532, 65532, 65532, 65533, 65533, 65533, 65533, 65533,
        65533, 65533, 65533, 65534, 65534, 65534, 65534, 65534, 65534, 65534, 65534,
        65534, 65534, 65535,
    ];

    /// <summary>quantization_util.cc CheckedLog2.</summary>
    public static bool CheckedLog2(float x, out int log2)
    {
        float xLog2 = MathF.Log(x) * (1.0f / MathF.Log(2.0f));
        float rounded = MathF.Round(xLog2, MidpointRounding.AwayFromZero);
        log2 = (int)rounded;
        return MathF.Abs(xLog2 - rounded) < 1e-3f;
    }

    public sealed class TanhLogisticData { public int InputMultiplier, InputLeftShift; }

    /// <summary>TanhPrepare / SigmoidPrepare, int16 branch.</summary>
    public static TanhLogisticData PrepareTanhLogistic(TfLiteTensor input, TfLiteTensor output, bool tanh)
    {
        const int kInputIntegerBits = 3, kOutputFractionalBits = 15;
        if (!tanh)
        {
            Ensure(output.Params.Scale == 1.0f / 32768);
            EnsureEq(output.Params.ZeroPoint, 0);
        }
        EnsureEq(input.Params.ZeroPoint, 0);
        EnsureEq(output.Params.ZeroPoint, 0);
        var d = new TanhLogisticData();
        bool pot = CheckedLog2(input.Params.Scale, out int inLog2);
        d.InputLeftShift = (15 - kInputIntegerBits) + inLog2;
        pot &= tanh ? (d.InputLeftShift == 0 || d.InputLeftShift == 1) : d.InputLeftShift == 0;
        if (!pot)
        {
            double multiplier = input.Params.Scale * 4096.0 * 3.0;
            d.InputLeftShift = 0;
            while (multiplier <= 32767.0 / 2.0 && d.InputLeftShift <= 30)
            {
                d.InputLeftShift++;
                multiplier *= 2.0;
            }
            d.InputMultiplier = (int)multiplier;
        }
        Ensure(CheckedLog2(output.Params.Scale, out int outLog2));
        EnsureEq(outLog2, -kOutputFractionalBits);
        return d;
    }

    /// <summary>reference_integer_ops::Tanh / Logistic (int16).</summary>
    public static void TanhLogistic(TanhLogisticData d, TfLiteTensor input, TfLiteTensor output, bool tanh)
    {
        int inputMultiplier = d.InputMultiplier, inputLeftShift = d.InputLeftShift;
        if (inputMultiplier == 0)
        {
            inputMultiplier = 3 << inputLeftShift;
            inputLeftShift = 0;
        }
        int round = inputLeftShift > 0 ? 1 << (inputLeftShift - 1) : 0;
        long n = input.NumElements;
        short* src = (short*)input.Data;
        short* dst = (short*)output.Data;
        var table = SigmoidTableUint16;
        for (long i = 0; i < n; i++)
        {
            int inputData = (src[i] * inputMultiplier + round) >> inputLeftShift;
            uint abs = (uint)Math.Abs(inputData);
            if (tanh)
            {
                uint uh = abs >> 8;
                int result;
                if (uh >= 255) result = 0xFFFF << 8;
                else
                {
                    uint ua = table[uh], ub = table[uh + 1];
                    uint ut = abs & 0xFF;
                    result = unchecked((int)((ua << 8) + ut * (ub - ua)));
                }
                result = inputData >= 0
                    ? result - (1 << (14 + 9)) + (1 << (9 - 2))
                    : -result + (1 << (14 + 9)) + (1 << (9 - 2)) - 1;
                result >>= 9 - 1;
                dst[i] = unchecked((short)result);
            }
            else
            {
                uint uh = abs >> 9;
                uint result;
                if (uh >= 255) result = 0x7FFF << 10;
                else
                {
                    uint ua = table[uh], ub = table[uh + 1];
                    uint ut = abs & 0x1ff;
                    result = (ua << 9) + ut * (ub - ua);
                }
                result = inputData >= 0 ? result + (1 << 9) : (1u << (16 + 9)) - result + (1 << 9) - 1;
                result >>= 10;
                dst[i] = unchecked((short)result);
            }
        }
    }

    // ------------------------------------------------------------------- SOFTMAX
    public sealed class SoftmaxData
    {
        public readonly short[] ExpLut = new short[513];
        public readonly short[] OneOverOnePlusXLut = new short[513];
        public int InputMultiplier, InputLeftShift;
    }

    /// <summary>detail::LUTPopulateInt16&lt;double&gt; (internal/common.h).</summary>
    private static void LutPopulateInt16(double inputScale, int inputZeroPoint, double outputScale, int outputZeroPoint,
        Func<double, double> transform, short[] lut)
    {
        static double Round(double v) => Math.Round(v, MidpointRounding.AwayFromZero);
        double inputMin = inputScale * (short.MinValue - inputZeroPoint);
        double inputMax = inputScale * (short.MaxValue - inputZeroPoint);
        double outputMin = outputScale * (short.MinValue - outputZeroPoint);
        double outputMax = outputScale * (short.MaxValue - outputZeroPoint);
        const int nbSteps = 512;
        double step = (inputMax - inputMin) / nbSteps;
        double halfStep = step / 2;
        double outputScalingInv = (double)(short.MaxValue - short.MinValue + 1) / (outputMax - outputMin);
        double tableMin = short.MinValue, tableMax = short.MaxValue;
        for (int i = 0; i < nbSteps; i++)
        {
            double val = transform(inputMin + i * step);
            double valMidpoint = transform(inputMin + i * step + halfStep);
            double valNext = transform(inputMin + (i + 1) * step);
            double sampleVal = Round(val * outputScalingInv);
            double midpointInterpVal = Round((valNext * outputScalingInv + Round(val * outputScalingInv)) / 2);
            double midpointVal = Round(valMidpoint * outputScalingInv);
            double midpointErr = midpointInterpVal - midpointVal;
            double bias = Round(midpointErr / 2);
            lut[i] = (short)Math.Min(Math.Max(sampleVal - bias, tableMin), tableMax);
        }
        lut[nbSteps] = (short)Math.Min(Math.Max(Round(transform(inputMax) * outputScalingInv), tableMin), tableMax);
    }

    /// <summary>LUTLookup (int16 → int16 with interpolation).</summary>
    private static short LutLookup(short value, short[] lut)
    {
        int index = (ushort)(256 + (value >> 7));
        int offset = value & 0x7f;
        int baseV = lut[index];
        int slope = lut[index + 1] - lut[index];
        int delta = (slope * offset + 64) >> 7;
        return unchecked((short)(baseV + delta));
    }

    /// <summary>SoftmaxPrepare, int16 branch.</summary>
    public static SoftmaxData PrepareSoftmax(TfLiteTensor input, TfLiteTensor output, float beta)
    {
        EnsureEq(output.Params.ZeroPoint, 0);
        Ensure(Math.Abs(output.Params.Scale - 1f / 32768) <= 0.001f * 1f / 32768);
        EnsureEq(input.Params.ZeroPoint, 0);
        var d = new SoftmaxData();
        const int range = short.MaxValue - short.MinValue;
        LutPopulateInt16(10.0 / range, short.MaxValue, 2.0 / range, 0, Math.Exp, d.ExpLut);
        LutPopulateInt16(1.0 / range, short.MinValue, 2.0 / range, 0, v => 1.0 / (1.0 + v), d.OneOverOnePlusXLut);
        double rescale = (double)input.Params.Scale * beta / (10.0 / 65535.0);
        QuantizeMultiplier(rescale, out d.InputMultiplier, out d.InputLeftShift);
        return d;
    }

    /// <summary>reference_ops::SoftmaxInt16.</summary>
    public static void Softmax(SoftmaxData d, TfLiteTensor input, TfLiteTensor output)
    {
        int depth = input.Dims[^1];
        long outer = input.NumElements / depth;
        short* inp = (short*)input.Data;
        short* o = (short*)output.Data;
        for (long i = 0; i < outer; i++)
        {
            short* x = inp + i * depth;
            short* y = o + i * depth;
            short maxInRow = short.MinValue;
            for (int c = 0; c < depth; c++) maxInRow = Math.Max(maxInRow, x[c]);
            int sumOfExps = 0;
            for (int c = 0; c < depth; c++)
            {
                int inputDiff = x[c] - maxInRow;
                int scaledDiff = MultiplyByQuantizedMultiplier(inputDiff, d.InputMultiplier, d.InputLeftShift);
                int sym = scaledDiff + 32767;
                short sat = (short)Math.Min(Math.Max(sym, -32768), 32767);
                y[c] = LutLookup(sat, d.ExpLut);
                sumOfExps += y[c];
            }
            int headroomPlusOne = System.Numerics.BitOperations.LeadingZeroCount((uint)sumOfExps);
            int shiftedSum = (int)((((long)sumOfExps << (headroomPlusOne - 1)) + (1 << 13)) >> 14);
            int symShiftedSum = shiftedSum + (-((1 << 15) + (1 << 16)));
            short satSym = (short)Math.Min(Math.Max(symShiftedSum, -32768), 32767);
            short reciprocal = LutLookup(satSym, d.OneOverOnePlusXLut);
            int rightShift = 31 - headroomPlusOne;
            long round = 1L << (rightShift - 1);
            for (int c = 0; c < depth; c++)
            {
                int result = (int)(((long)y[c] * reciprocal + round) >> rightShift);
                y[c] = (short)Math.Min(Math.Max(result, 0), 32767);
            }
        }
    }
}
