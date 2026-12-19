// Ports of the full-integer (8x8 -> 16) LSTM of tflite/kernels:
//   lstm.cc / unidirectional_sequence_lstm.cc  PopulateQuantizedLstmParams8x8_16,
//                                              PopulatePrecomputedZPTimesWeightsWithBias
//   lstm_eval.cc                               CalculateLstmGateInteger8x8_16, UpdateLstmCellInteger,
//                                              CalculateLstmOutputInteger8x8_16, LstmStepInteger8x8_16,
//                                              EvalInteger8x8_16
//   internal/reference/portable_tensor_utils.cc  the int8 / int16 tensor_utils kernels they call
// All arithmetic is integer, so the results are bit-exact.
using LiteRT.Runtime.Kernels.Internal;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal static unsafe class LstmInteger
{
    /// <summary>Port of <c>lstm_eval::IntegerLstmParameter</c> (8x8 -> 16 fields).</summary>
    public sealed class Params
    {
        public int InputToInputA, InputToInputB, RecurrentToInputA, RecurrentToInputB, CellToInputA, CellToInputB;
        public int InputToForgetA, InputToForgetB, RecurrentToForgetA, RecurrentToForgetB, CellToForgetA, CellToForgetB;
        public int InputToCellA, InputToCellB, RecurrentToCellA, RecurrentToCellB;
        public int InputToOutputA, InputToOutputB, RecurrentToOutputA, RecurrentToOutputB, CellToOutputA, CellToOutputB;
        public int ProjA, ProjB, HiddenA, HiddenB;
        public int LnInputA, LnInputB, LnForgetA, LnForgetB, LnCellA, LnCellB, LnOutputA, LnOutputB;
        public short QuantizedCellClip;
        public sbyte QuantizedProjClip;
        public int CellScale, HiddenZp;
        public int InputVarianceGuard, ForgetVarianceGuard, CellVarianceGuard, OutputVarianceGuard;
        public int[]? InputToInputBias, RecurrentToInputBias, InputToForgetBias, RecurrentToForgetBias;
        public int[]? InputToCellBias, RecurrentToCellBias, InputToOutputBias, RecurrentToOutputBias, ProjectionBias;
        // Scratch (sized in Prepare): 4 gate buffers + tanh buffer (int16), hidden (int8), accumulators (int32).
        public short[] Gates = [];
        public sbyte[] Hidden = [];
        public int[] Accum = [];
    }

    private static void Quantize(double real, out int a, out int b) => QuantizationUtil.QuantizeMultiplier(real, out a, out b);

    private static bool CheckedLog2(float x, out int log2)
    {
        double xLog2 = Math.Log(x) * (1.0 / Math.Log(2.0));
        log2 = (int)Math.Round(xLog2);
        return Math.Abs(xLog2 - log2) < 1e-3;
    }

    private static float Scale(TfLiteTensor? t) => t?.Params.Scale ?? 1f;

    /// <summary>PopulateQuantizedLstmParams8x8_16.</summary>
    public static Params Populate(TfLiteContext c, TfLiteNode n, bool useLayerNorm, float cellClip, float projClip)
    {
        TfLiteTensor? Opt(int i) => GetOptionalInputTensor(c, n, i);
        TfLiteTensor In(int i) => GetInput(c, n, i);
        var p = new Params();
        var cellState = GetVariableInput(c, n, LstmTensors.CellState);
        var output = GetOutput(c, n, 0);
        Ensure(cellState.Quantization.Type != TfLiteQuantizationType.NoQuantization);
        Ensure(output.Quantization.Type != TfLiteQuantizationType.NoQuantization);
        float cellStateScale = cellState.Quantization.Affine!.Scale[0];
        float projScale = output.Quantization.Affine!.Scale[0];
        p.QuantizedCellClip = cellClip > 0 ? (short)Math.Min(Math.Max(cellClip / cellStateScale, -32768.0f), 32767.0f) : (short)0;
        p.QuantizedProjClip = projClip > 0 ? (sbyte)Math.Min(Math.Max(projClip / projScale, -128.0f), 127.0f) : (sbyte)0;
        var input = In(LstmTensors.Input);
        var i2i = Opt(LstmTensors.InputToInputWeights);
        var i2f = In(LstmTensors.InputToForgetWeights);
        var i2c = In(LstmTensors.InputToCellWeights);
        var i2o = In(LstmTensors.InputToOutputWeights);
        var r2i = Opt(LstmTensors.RecurrentToInputWeights);
        var r2f = In(LstmTensors.RecurrentToForgetWeights);
        var r2c = In(LstmTensors.RecurrentToCellWeights);
        var r2o = In(LstmTensors.RecurrentToOutputWeights);
        var c2i = Opt(LstmTensors.CellToInputWeights);
        var c2f = Opt(LstmTensors.CellToForgetWeights);
        var c2o = Opt(LstmTensors.CellToOutputWeights);
        TfLiteTensor? lni = null, lnf = null, lnc = null, lno = null;
        if (n.Inputs.Length == 24)
        {
            lni = Opt(LstmTensors.InputLayerNorm); lnf = Opt(LstmTensors.ForgetLayerNorm);
            lnc = Opt(LstmTensors.CellLayerNorm); lno = Opt(LstmTensors.OutputLayerNorm);
        }
        var proj = Opt(LstmTensors.ProjectionWeights);
        var outputState = GetVariableInput(c, n, LstmTensors.OutputState);
        bool useCifg = i2i == null, usePeephole = c2o != null, useProjection = proj != null;

        var interScale = new float[5];
        var interZp = new int[5];
        for (int i = 0; i < 4; i++)
        {
            if (useLayerNorm)
            {
                var t = c.GetTensor(n.Intermediates[i]);
                interScale[i] = t.Quantization.Affine!.Scale[0];
                interZp[i] = t.Quantization.Affine.ZeroPoint[0];
            }
            else
            {
                interScale[i] = (float)Math.Pow(2, -12);
                interZp[i] = 0;
            }
        }
        var hidden = c.GetTensor(n.Intermediates[4]);
        interScale[4] = hidden.Quantization.Affine!.Scale[0];
        interZp[4] = hidden.Quantization.Affine.ZeroPoint[0];

        // The scales are floats and combined in float (as upstream); pow(2, x) terms are double.
        float i2iS = 1f, r2iS = 1f, c2iS = 1f, c2fS = 1f, c2oS = 1f, projS = 1f;
        float lnI = 1f, lnF = 1f, lnC = 1f, lnO = 1f;
        if (!useCifg) { i2iS = Scale(i2i); r2iS = Scale(r2i); }
        if (usePeephole)
        {
            if (!useCifg) c2iS = Scale(c2i);
            c2fS = Scale(c2f);
            c2oS = Scale(c2o);
        }
        if (useLayerNorm)
        {
            if (!useCifg) lnI = Scale(lni);
            lnF = Scale(lnf); lnC = Scale(lnc); lnO = Scale(lno);
        }
        if (useProjection) projS = Scale(proj);
        float osS = outputState.Params.Scale;
        float i2fS = i2f.Params.Scale, i2cS = i2c.Params.Scale, i2oS = i2o.Params.Scale;
        float r2fS = r2f.Params.Scale, r2cS = r2c.Params.Scale, r2oS = r2o.Params.Scale;
        EnsureMsg(CheckedLog2(cellState.Params.Scale, out int cellScale), "The cell state scale must be a power of two.");
        Ensure(cellScale <= -9);
        p.CellScale = cellScale;
        float inS = input.Params.Scale;
        float eI2i = 1f, eR2i = 1f, eC2i = 1f, eC2f = 1f, eC2o = 1f;
        if (!useCifg)
        {
            eI2i = i2iS * inS / interScale[0];
            eR2i = r2iS * osS / interScale[0];
        }
        float eI2f = i2fS * inS / interScale[1];
        float eR2f = r2fS * osS / interScale[1];
        float eI2c = i2cS * inS / interScale[2];
        float eR2c = r2cS * osS / interScale[2];
        float eI2o = i2oS * inS / interScale[3];
        float eR2o = r2oS * osS / interScale[3];
        float eHidden = (float)(Math.Pow(2, -15) / interScale[4] * Math.Pow(2, -15));
        float eProj = projS * interScale[4] / osS;
        if (usePeephole)
        {
            if (!useCifg) eC2i = (float)(Math.Pow(2, cellScale) * c2iS / interScale[0]);
            eC2f = (float)(Math.Pow(2, cellScale) * c2fS / interScale[1]);
            eC2o = (float)(Math.Pow(2, cellScale) * c2oS / interScale[3]);
        }
        Quantize(eI2i, out p.InputToInputA, out p.InputToInputB);
        Quantize(eR2i, out p.RecurrentToInputA, out p.RecurrentToInputB);
        Quantize(eC2i, out p.CellToInputA, out p.CellToInputB);
        Quantize(eI2f, out p.InputToForgetA, out p.InputToForgetB);
        Quantize(eR2f, out p.RecurrentToForgetA, out p.RecurrentToForgetB);
        Quantize(eC2f, out p.CellToForgetA, out p.CellToForgetB);
        Quantize(eI2c, out p.InputToCellA, out p.InputToCellB);
        Quantize(eR2c, out p.RecurrentToCellA, out p.RecurrentToCellB);
        Quantize(eI2o, out p.InputToOutputA, out p.InputToOutputB);
        Quantize(eR2o, out p.RecurrentToOutputA, out p.RecurrentToOutputB);
        Quantize(eC2o, out p.CellToOutputA, out p.CellToOutputB);
        Quantize(eProj, out p.ProjA, out p.ProjB);
        Quantize(eHidden, out p.HiddenA, out p.HiddenB);
        Quantize(lnI, out p.LnInputA, out p.LnInputB);
        Quantize(lnF, out p.LnForgetA, out p.LnForgetB);
        Quantize(lnC, out p.LnCellA, out p.LnCellB);
        Quantize(lnO, out p.LnOutputA, out p.LnOutputB);
        p.HiddenZp = interZp[4];
        if (!useCifg) p.InputVarianceGuard = Math.Max(1, (int)(10000 * lnI));
        p.ForgetVarianceGuard = Math.Max(1, (int)(10000 * lnF));
        p.CellVarianceGuard = Math.Max(1, (int)(10000 * lnC));
        p.OutputVarianceGuard = Math.Max(1, (int)(10000 * lnO));

        // PopulatePrecomputedZPTimesWeightsWithBias (with layer norm the gate biases are applied there instead).
        int inZp = -input.Params.ZeroPoint, osZp = -outputState.Params.ZeroPoint;
        TfLiteTensor? Bias(int i) => useLayerNorm ? null : Opt(i);
        p.InputToForgetBias = ZpTimesWeight(inZp, i2f, Bias(LstmTensors.ForgetGateBias));
        p.RecurrentToForgetBias = ZpTimesWeight(osZp, r2f, null);
        p.InputToCellBias = ZpTimesWeight(inZp, i2c, Bias(LstmTensors.CellGateBias));
        p.RecurrentToCellBias = ZpTimesWeight(osZp, r2c, null);
        p.InputToOutputBias = ZpTimesWeight(inZp, i2o, Bias(LstmTensors.OutputGateBias));
        p.RecurrentToOutputBias = ZpTimesWeight(osZp, r2o, null);
        p.InputToInputBias = ZpTimesWeight(inZp, i2i, Bias(LstmTensors.InputGateBias));
        p.RecurrentToInputBias = ZpTimesWeight(osZp, r2i, null);
        p.ProjectionBias = ZpTimesWeight(p.HiddenZp, proj, Opt(LstmTensors.ProjectionBias));
        return p;
    }

    /// <summary>PrecomputeZeroPointTimesWeightWithBias: bias + zero_point · Σ_row weights.</summary>
    private static int[]? ZpTimesWeight(int zeroPoint, TfLiteTensor? weight, TfLiteTensor? bias)
    {
        if (weight == null) return null;
        EnsureEq(weight.Dims.Length, 2);
        int rows = weight.Dims[0], cols = weight.Dims[1];
        var o = new int[rows];
        if (bias != null) new ReadOnlySpan<int>(bias.Data, rows).CopyTo(o);
        if (zeroPoint != 0)
        {
            sbyte* w = (sbyte*)weight.Data;
            for (int r = 0; r < rows; r++)
            {
                int sum = 0;
                for (int k = 0; k < cols; k++) sum += *w++;
                o[r] += sum * zeroPoint;
            }
        }
        return o;
    }

    // ------------------------------------------------------------------ tensor_utils (portable)

    /// <summary>MatrixBatchVectorMultiplyAccumulate (int8 x int8 + bias -> rescale + zp, accumulated, saturated to int16/int8).</summary>
    private static void MatVecAccumulate(sbyte* input, int[]? bias, sbyte* weights, int multiplier, int shift, int nBatch, int nInput,
        int nOutput, int outputZp, short* output)
    {
        fixed (int* bp = bias)
            for (int b = 0; b < nBatch; b++)
                for (int row = 0; row < nOutput; row++)
                {
                    int acc = bp[row];
                    sbyte* x = input + b * nInput;
                    sbyte* w = weights + (long)row * nInput;
                    for (int col = 0; col < nInput; col++) acc += x[col] * w[col];
                    acc = QuantizationUtil.MultiplyByQuantizedMultiplier(acc, multiplier, shift);
                    acc += outputZp;
                    acc += output[b * nOutput + row];
                    output[b * nOutput + row] = (short)Math.Clamp(acc, short.MinValue, short.MaxValue);
                }
    }

    private static void MatVecAccumulate(sbyte* input, int[]? bias, sbyte* weights, int multiplier, int shift, int nBatch, int nInput,
        int nOutput, int outputZp, sbyte* output)
    {
        fixed (int* bp = bias)
            for (int b = 0; b < nBatch; b++)
                for (int row = 0; row < nOutput; row++)
                {
                    int acc = bp[row];
                    sbyte* x = input + b * nInput;
                    sbyte* w = weights + (long)row * nInput;
                    for (int col = 0; col < nInput; col++) acc += x[col] * w[col];
                    acc = QuantizationUtil.MultiplyByQuantizedMultiplier(acc, multiplier, shift);
                    acc += outputZp;
                    acc += output[b * nOutput + row];
                    // The clamp bounds are the int8 limits held in int16 variables, as upstream.
                    output[b * nOutput + row] = (sbyte)Math.Clamp(acc, sbyte.MinValue, sbyte.MaxValue);
                }
    }

    private static void VectorBatchVectorCwiseProductAccumulate(short* vector, int vSize, short* batchVector, int nBatch,
        int multiplier, int shift, short* result)
    {
        for (int b = 0; b < nBatch; b++)
            for (int v = 0; v < vSize; v++)
            {
                int prod = vector[v] * *batchVector++;
                prod = QuantizationUtil.MultiplyByQuantizedMultiplier(prod, multiplier, shift);
                int o = prod + *result;
                *result++ = (short)Math.Max(Math.Min(32767, o), -32768);
            }
    }

    private static void ApplyLayerNorm(short* input, short* weights, int* bias, int scaleA, int scaleB, int varianceLimit, int nBatch,
        int nInput, short* output)
    {
        const int kTwoToPower20 = 1 << 20;
        for (int i = 0; i < nBatch; i++)
        {
            long sum = 0, sumSq = 0;
            for (int j = 0; j < nInput; j++)
            {
                int val = input[i * nInput + j];
                sum += val;
                sumSq += val * val;
            }
            int mean = (int)(sum * 1024 / nInput);
            int temp = kTwoToPower20 / nInput;
            long variance = sumSq * temp - (long)mean * mean;
            int variance2 = (int)(variance / kTwoToPower20);
            if (variance2 < 1) variance2 = varianceLimit;
            FixedPoint.GetInvSqrtQuantizedMultiplierExp(variance2, -1, out int invA, out int invB);
            for (int j = 0; j < nInput; j++)
            {
                int index = i * nInput + j;
                int shifted = 1024 * input[index] - mean;
                int rescaled = QuantizationUtil.MultiplyByQuantizedMultiplier(shifted, invA, invB);
                // int32 arithmetic widened afterwards, as upstream (`int64_t val3 = rescaled * w + bias`).
                long val3 = unchecked(rescaled * weights[j] + bias[j]);
                int val4 = (int)((val3 > 0 ? val3 + 512 : val3 - 512) / 1024);
                int val5 = QuantizationUtil.MultiplyByQuantizedMultiplier(val4, scaleA, scaleB + 12);
                output[index] = (short)Math.Clamp(val5, short.MinValue, short.MaxValue);
            }
        }
    }

    private static void ApplySigmoid(short* input, int count, short* output)
    {
        for (int i = 0; i < count; i++) output[i] = FixedPoint16.Logistic(input[i], 3);
    }

    private static void ApplyTanh(int integerBits, short* input, int count, short* output)
    {
        for (int i = 0; i < count; i++) output[i] = FixedPoint16.Tanh(input[i], integerBits);
    }

    internal static void CwiseMul(short* a, short* b, int count, int shift, short* output)
    {
        for (int i = 0; i < count; i++) output[i] = (short)QuantizationUtil.RoundingDivideByPOT(a[i] * b[i], shift);
    }

    private static void CwiseMul(short* a, short* b, int multiplier, int shift, int count, int outputZp, sbyte* output)
    {
        for (int i = 0; i < count; i++)
        {
            int v = QuantizationUtil.MultiplyByQuantizedMultiplier(a[i] * b[i], multiplier, shift) + outputZp;
            output[i] = (sbyte)Math.Min(Math.Max(-128, v), 127);
        }
    }

    private static void CwiseAdd(short* a, short* b, int count, short* output)
    {
        for (int i = 0; i < count; i++) output[i] = (short)Math.Clamp(a[i] + b[i], short.MinValue, short.MaxValue);
    }

    // ------------------------------------------------------------------ lstm_eval.cc

    private static void Gate(sbyte* input, sbyte* i2g, int[]? i2gBias, int i2gA, int i2gB, sbyte* outputState, sbyte* r2g,
        int[]? r2gBias, int r2gA, int r2gB, short* cellState, short* c2g, int c2gA, int c2gB, short* ln, int* lnBias, int lnA, int lnB,
        int varianceGuard, int nBatch, int nInput, int nOutput, int nCell, bool sigmoid, short* gate)
    {
        new Span<short>(gate, nBatch * nCell).Clear();
        MatVecAccumulate(input, i2gBias, i2g, i2gA, i2gB, nBatch, nInput, nCell, 0, gate);
        MatVecAccumulate(outputState, r2gBias, r2g, r2gA, r2gB, nBatch, nOutput, nCell, 0, gate);
        // Port note: upstream passes n_output as the peephole vector size (equal to n_cell without projection).
        if (c2g != null) VectorBatchVectorCwiseProductAccumulate(c2g, nOutput, cellState, nBatch, c2gA, c2gB, gate);
        if (ln != null) ApplyLayerNorm(gate, ln, lnBias, lnA, lnB, varianceGuard, nBatch, nCell, gate);
        if (sigmoid) ApplySigmoid(gate, nBatch * nCell, gate);
        else ApplyTanh(3, gate, nBatch * nCell, gate);
    }

    internal static void UpdateCell(int nBatch, int nCell, short* cellState, int cellStateScale, short* inputGate, short* forgetGate,
        short* cellGate, bool useCifg, short clip)
    {
        int count = nBatch * nCell;
        short* scratch = forgetGate;
        CwiseMul(forgetGate, cellState, count, 15, cellState);
        if (useCifg)
        {
            for (int i = 0; i < count; i++) scratch[i] = (short)(32767 - forgetGate[i]); // Sub1Vector
            CwiseMul(scratch, cellGate, count, 30 + cellStateScale, scratch);
        }
        else CwiseMul(inputGate, cellGate, count, 30 + cellStateScale, scratch);
        CwiseAdd(cellState, scratch, count, cellState);
        if (clip > 0)
            for (int i = 0; i < count; i++) cellState[i] = Math.Max(Math.Min(clip, cellState[i]), (short)-clip);
    }

    public struct Weights
    {
        public sbyte* I2i, I2f, I2c, I2o, R2i, R2f, R2c, R2o, Proj;
        public short* C2i, C2f, C2o, LnI, LnF, LnC, LnO;
        public int* BiasI, BiasF, BiasC, BiasO;
    }

    private static void Step(Params p, in Weights w, sbyte* input, int nBatch, int nCell, int nInput, int nOutput, sbyte* outputState,
        int outputStateZp, short* cellState, sbyte* output)
    {
        int nb = nBatch * nCell;
        bool useCifg = w.I2i == null;
        fixed (short* g = p.Gates)
        fixed (sbyte* hidden = p.Hidden)
        {
            short* ig = g, fg = g + nb, cg = g + 2 * nb, og = g + 3 * nb, s0 = g + 4 * nb;
            if (!useCifg)
                Gate(input, w.I2i, p.InputToInputBias, p.InputToInputA, p.InputToInputB, outputState, w.R2i, p.RecurrentToInputBias,
                    p.RecurrentToInputA, p.RecurrentToInputB, cellState, w.C2i, p.CellToInputA, p.CellToInputB, w.LnI, w.BiasI,
                    p.LnInputA, p.LnInputB, p.InputVarianceGuard, nBatch, nInput, nOutput, nCell, true, ig);
            Gate(input, w.I2f, p.InputToForgetBias, p.InputToForgetA, p.InputToForgetB, outputState, w.R2f, p.RecurrentToForgetBias,
                p.RecurrentToForgetA, p.RecurrentToForgetB, cellState, w.C2f, p.CellToForgetA, p.CellToForgetB, w.LnF, w.BiasF,
                p.LnForgetA, p.LnForgetB, p.ForgetVarianceGuard, nBatch, nInput, nOutput, nCell, true, fg);
            Gate(input, w.I2c, p.InputToCellBias, p.InputToCellA, p.InputToCellB, outputState, w.R2c, p.RecurrentToCellBias,
                p.RecurrentToCellA, p.RecurrentToCellB, cellState, null, 0, 0, w.LnC, w.BiasC, p.LnCellA, p.LnCellB,
                p.CellVarianceGuard, nBatch, nInput, nOutput, nCell, false, cg);
            UpdateCell(nBatch, nCell, cellState, p.CellScale, ig, fg, cg, useCifg, p.QuantizedCellClip);
            Gate(input, w.I2o, p.InputToOutputBias, p.InputToOutputA, p.InputToOutputB, outputState, w.R2o, p.RecurrentToOutputBias,
                p.RecurrentToOutputA, p.RecurrentToOutputB, cellState, w.C2o, p.CellToOutputA, p.CellToOutputB, w.LnO, w.BiasO,
                p.LnOutputA, p.LnOutputB, p.OutputVarianceGuard, nBatch, nInput, nOutput, nCell, true, og);
            // CalculateLstmOutputInteger8x8_16
            ApplyTanh(15 + p.CellScale, cellState, nb, s0);
            if (w.Proj != null)
            {
                CwiseMul(og, s0, p.HiddenA, p.HiddenB, nb, -p.HiddenZp, hidden);
                new Span<sbyte>(outputState, nBatch * nOutput).Clear();
                MatVecAccumulate(hidden, p.ProjectionBias, w.Proj, p.ProjA, p.ProjB, nBatch, nCell, nOutput, outputStateZp, outputState);
                if (p.QuantizedProjClip > 0)
                    for (int i = 0; i < nBatch * nOutput; i++)
                        outputState[i] = Math.Max(Math.Min(p.QuantizedProjClip, outputState[i]), (sbyte)-p.QuantizedProjClip);
            }
            else CwiseMul(og, s0, p.HiddenA, p.HiddenB, nb, p.HiddenZp, outputState);
        }
        Buffer.MemoryCopy(outputState, output, nBatch * nOutput, nBatch * nOutput);
    }

    /// <summary>EvalInteger8x8_16 (forward sequence; time-major steps use the whole batch, as upstream).</summary>
    public static void Eval(Params p, in Weights w, TfLiteTensor input, bool timeMajor, TfLiteTensor outputState, TfLiteTensor cellState,
        TfLiteTensor output, int nCell, int nOutput)
    {
        int maxTime, nBatch;
        if (input.Dims.Length == 2) { maxTime = 1; nBatch = input.Dims[0]; }
        else
        {
            maxTime = timeMajor ? input.Dims[0] : input.Dims[1];
            nBatch = timeMajor ? input.Dims[1] : input.Dims[0];
        }
        int nInput = input.Dims[^1];
        int outLead = output.Dims[^1];
        int osZp = outputState.Params.ZeroPoint;
        EnsureScratch(p, nBatch, nCell);
        sbyte* x = (sbyte*)input.Data, o = (sbyte*)output.Data, os = (sbyte*)outputState.Data;
        short* cs = (short*)cellState.Data;
        if (timeMajor || input.Dims.Length == 2)
        {
            for (int t = 0; t < maxTime; t++)
                Step(p, w, x + (long)t * nBatch * nInput, nBatch, nCell, nInput, nOutput, os, osZp, cs, o + (long)t * nBatch * outLead);
        }
        else
        {
            for (int b = 0; b < nBatch; b++)
                for (int t = 0; t < maxTime; t++)
                {
                    long off = (long)b * maxTime + t;
                    Step(p, w, x + off * nInput, 1, nCell, nInput, nOutput, os + (long)b * outLead, osZp, cs + (long)b * nCell,
                        o + off * outLead);
                }
        }
    }

    private static void EnsureScratch(Params p, int nBatch, int nCell)
    {
        int nb = nBatch * nCell;
        if (p.Gates.Length < 5 * nb) p.Gates = new short[5 * nb];
        if (p.Hidden.Length < nb) p.Hidden = new sbyte[nb];
    }
}
