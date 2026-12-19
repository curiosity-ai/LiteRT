// Ports of the full-integer 8x8 -> 8 LSTM (LSTM op with 12 intermediates) of tflite/kernels:
//   lstm.cc                                   PopulateQuantizedLstmParams8x8_8
//   lstm_eval.cc                              CalculateLstmGateInteger8x8_8, CalculateLstmOutputInteger8x8_8,
//                                             LstmStepInteger8x8_8, EvalInteger8x8_8
//   internal/reference/portable_tensor_utils.cc  MatrixBatchVectorMultiply (int8 / int16 inputs),
//                                             TwoGateSaturatingAdd, ApplyLayerNormFloat, ApplySigmoidFloat,
//                                             ApplyTanhFloat
// The layer norm and activations of this variant are computed in float (as upstream); the float
// expressions keep upstream's types and evaluation order, and MathF.Exp / MathF.Tanh / MathF.Sqrt map to
// the same libm / SSE operations, so the results are bit-exact.
using LiteRT.Runtime.Kernels.Internal;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal static unsafe class LstmInteger8x8_8
{
    /// <summary>The 8x8 -> 8 fields of <c>lstm_eval::IntegerLstmParameter</c>.</summary>
    public sealed class Params
    {
        public int InputToForgetA, InputToForgetB, RecurrentToForgetA, RecurrentToForgetB;
        public int InputToCellA, InputToCellB, RecurrentToCellA, RecurrentToCellB;
        public int InputToOutputA, InputToOutputB, RecurrentToOutputA, RecurrentToOutputB;
        public int ProjA, ProjB;
        public int LnForgetA, LnForgetB, LnCellA, LnCellB, LnOutputA, LnOutputB;
        /// <summary>intermediate_scale_a[8] followed by intermediate_scale_b[8], laid out like the upstream struct
        /// (LstmStepInteger8x8_8 reads intermediate_scale_a[11], which is intermediate_scale_b[3]).</summary>
        public readonly int[] IntermediateScale = new int[16];
        public readonly int[] IntermediateZp = new int[12];
        public short QuantizedCellClip;
        public sbyte QuantizedProjClip;
        // Scratch (scratch0/1 int8, scratch2..4 int16), sized in Prepare.
        public sbyte[] Scratch8 = [];
        public short[] Scratch16 = [];

        public int ScaleA(int i) => IntermediateScale[i];
        public int ScaleB(int i) => IntermediateScale[8 + i];
    }

    private static void Quantize(double real, out int a, out int b) => QuantizationUtil.QuantizeMultiplier(real, out a, out b);

    /// <summary>PopulateQuantizedLstmParams8x8_8.</summary>
    public static Params Populate(TfLiteContext c, TfLiteNode n, float cellClip, float projClip, int nBatch, int nCell)
    {
        TfLiteTensor? Opt(int i) => GetOptionalInputTensor(c, n, i);
        TfLiteTensor In(int i) => GetInput(c, n, i);
        var input = In(LstmTensors.Input);
        var i2f = In(LstmTensors.InputToForgetWeights);
        var i2c = In(LstmTensors.InputToCellWeights);
        var i2o = In(LstmTensors.InputToOutputWeights);
        var r2f = In(LstmTensors.RecurrentToForgetWeights);
        var r2c = In(LstmTensors.RecurrentToCellWeights);
        var r2o = In(LstmTensors.RecurrentToOutputWeights);
        TfLiteTensor? lnf = null, lnc = null, lno = null;
        if (n.Inputs.Length == 24)
        {
            lnf = Opt(LstmTensors.ForgetLayerNorm);
            lnc = Opt(LstmTensors.CellLayerNorm);
            lno = Opt(LstmTensors.OutputLayerNorm);
        }
        var proj = Opt(LstmTensors.ProjectionWeights);
        var projBias = Opt(LstmTensors.ProjectionBias);
        // Port note: LstmStepInteger8x8_8 always runs the CIFG cell with layer norm and a biased projection
        // (it dereferences those tensors unconditionally, and ignores the input gate and the peepholes).
        // The port requires the tensors it reads instead of reading null pointers.
        EnsureMsg(lnf != null && lnc != null && lno != null, "The 8x8->8 integer LSTM needs layer normalization.");
        EnsureMsg(proj != null && projBias != null, "The 8x8->8 integer LSTM needs projection weights and bias.");
        var outputState = GetVariableInput(c, n, LstmTensors.OutputState);
        var cellState = GetVariableInput(c, n, LstmTensors.CellState);
        var output = GetOutput(c, n, 0);

        var p = new Params();
        float inputScale = input.Params.Scale;
        float outputStateScale = outputState.Params.Scale;
        var interScale = new float[12];
        for (int i = 0; i < 12; i++)
        {
            var t = c.GetTensor(n.Intermediates[i]);
            var a = t.Quantization.Affine;
            EnsureMsg(a != null && a.Scale.Length > 0 && a.ZeroPoint.Length > 0, "LSTM intermediate tensors need quantization.");
            interScale[i] = a!.Scale[0];
            p.IntermediateZp[i] = a.ZeroPoint[0];
        }
        // Effective scales (float, as upstream).
        float eI2f = i2f.Params.Scale * inputScale / interScale[4];
        float eR2f = r2f.Params.Scale * outputStateScale / interScale[5];
        float eI2c = i2c.Params.Scale * inputScale / interScale[7];
        float eR2c = r2c.Params.Scale * outputStateScale / interScale[8];
        float eI2o = i2o.Params.Scale * inputScale / interScale[10];
        float eR2o = r2o.Params.Scale * outputStateScale / interScale[11];
        float eProj = (float)(proj.Params.Scale * Math.Pow(2, -15) / outputStateScale);
        Quantize(eI2f, out p.InputToForgetA, out p.InputToForgetB);
        Quantize(eR2f, out p.RecurrentToForgetA, out p.RecurrentToForgetB);
        Quantize(eI2c, out p.InputToCellA, out p.InputToCellB);
        Quantize(eR2c, out p.RecurrentToCellA, out p.RecurrentToCellB);
        Quantize(eI2o, out p.InputToOutputA, out p.InputToOutputB);
        Quantize(eR2o, out p.RecurrentToOutputA, out p.RecurrentToOutputB);
        Quantize(eProj, out p.ProjA, out p.ProjB);
        Quantize(lnf.Params.Scale, out p.LnForgetA, out p.LnForgetB);
        Quantize(lnc.Params.Scale, out p.LnCellA, out p.LnCellB);
        Quantize(lno.Params.Scale, out p.LnOutputA, out p.LnOutputB);
        // Scales from Wx and Wh to Wx + Wh.
        int[] from = [1, 2, 4, 5, 7, 8, 10, 11], to = [0, 0, 3, 3, 6, 6, 9, 9];
        for (int i = 0; i < 8; i++)
        {
            float s = interScale[from[i]] / interScale[to[i]];
            Quantize(s, out p.IntermediateScale[i], out p.IntermediateScale[8 + i]);
        }
        var cellAffine = cellState.Quantization.Affine;
        var projAffine = output.Quantization.Affine;
        Ensure(cellAffine != null && projAffine != null);
        Ensure((double)cellAffine!.Scale[0] == 1.0 / 32768);
        p.QuantizedCellClip = cellClip > 0.0 && cellClip < 1.0
            ? (short)Math.Min(Math.Max(cellClip / cellAffine.Scale[0], -32768.0f), 32767.0f) : (short)0;
        p.QuantizedProjClip = projClip > 0.0 ? (sbyte)Math.Min(Math.Max(projClip / projAffine!.Scale[0], -128.0f), 127.0f) : (sbyte)0;
        p.Scratch8 = new sbyte[2 * nBatch * nCell];
        p.Scratch16 = new short[3 * nBatch * nCell];
        return p;
    }

    // ------------------------------------------------------------------ tensor_utils

    /// <summary>PortableMatrixBatchVectorMultiply (int8 input with zero point → int8 gate output).</summary>
    private static void MatrixBatchVectorMultiply(sbyte* input, int inputZp, sbyte* weights, int scaleA, int scaleB, int nBatch,
        int nInput, int nCell, sbyte* gateOutput, sbyte gateOutputZp)
    {
        for (int batch = 0; batch < nBatch; batch++)
        {
            sbyte* x = input + (long)batch * nInput;
            for (int row = 0; row < nCell; row++)
            {
                sbyte* w = weights + (long)row * nInput;
                int acc = 0;
                for (int col = 0; col < nInput; col++) acc += (x[col] - inputZp) * w[col];
                acc = QuantizationUtil.MultiplyByQuantizedMultiplier(acc, scaleA, scaleB);
                acc += gateOutputZp;
                gateOutput[batch * nCell + row] = (sbyte)Math.Clamp(acc, sbyte.MinValue, sbyte.MaxValue);
            }
        }
    }

    /// <summary>PortableMatrixBatchVectorMultiply (int16 hidden → int8 projection output, int64 accumulator).</summary>
    private static void MatrixBatchVectorMultiply(short* hidden, sbyte* weights, int scaleA, int scaleB, int* bias, int nBatch,
        int nHidden, int nOutput, int outputZp, sbyte* projOutput)
    {
        for (int batch = 0; batch < nBatch; batch++)
        {
            short* h = hidden + (long)batch * nHidden;
            for (int row = 0; row < nOutput; row++)
            {
                sbyte* w = weights + (long)row * nHidden;
                long acc = bias[row];
                // The int64 accumulator cannot wrap here, so upstream's saturation checks never fire.
                for (int col = 0; col < nHidden; col++) acc += h[col] * w[col];
                long r = QuantizationUtil.MultiplyByQuantizedMultiplier(acc, scaleA, scaleB);
                r += outputZp;
                projOutput[batch * nOutput + row] = (sbyte)Math.Clamp(r, sbyte.MinValue, sbyte.MaxValue);
            }
        }
    }

    /// <summary>PortableTwoGateSaturatingAdd.</summary>
    private static void TwoGateSaturatingAdd(sbyte* input, sbyte inputZp, sbyte* recurrent, sbyte recurrentZp, int inputA, int inputB,
        int recurrentA, int recurrentB, int count, short* output)
    {
        for (int i = 0; i < count; i++)
        {
            int x = input[i] - inputZp;
            int h = recurrent[i] - recurrentZp;
            int xs = QuantizationUtil.MultiplyByQuantizedMultiplier(x, inputA, inputB);
            int hs = QuantizationUtil.MultiplyByQuantizedMultiplier(h, recurrentA, recurrentB);
            output[i] = (short)Math.Clamp(hs + xs, short.MinValue, short.MaxValue);
        }
    }

    /// <summary>PortableApplyLayerNormFloat.</summary>
    private static void ApplyLayerNormFloat(short* input, short* weights, int scaleA, int scaleB, int* bias, int nBatch, int nInput,
        short* output)
    {
        float layerNormScale = (float)(scaleA * Math.Pow(2.0, (double)(scaleB - 31)));
        float biasScale = (float)Math.Pow(2.0, -10) * layerNormScale;
        float twoPow12 = (float)Math.Pow(2, 12);
        for (int batch = 0; batch < nBatch; batch++)
        {
            short* x = input + (long)batch * nInput;
            short* o = output + (long)batch * nInput;
            float sum = 0f, sumSq = 0f;
            for (int i = 0; i < nInput; i++)
            {
                float v = x[i];
                sum += v;
                sumSq += v * v;
            }
            float mean = sum / nInput;
            float variance = sumSq / nInput - mean * mean;
            float stddevInv = variance == 0 ? 1.0f / MathF.Sqrt(1e-8f) : 1.0f / MathF.Sqrt(variance);
            for (int i = 0; i < nInput; i++)
            {
                float normalized = (x[i] - mean) * stddevInv;
                float weighted = normalized * weights[i] * layerNormScale + bias[i] * biasScale;
                // round(float) widened to double is exact, so MathF.Round(AwayFromZero) matches std::round.
                int q = (int)MathF.Round(weighted * twoPow12, MidpointRounding.AwayFromZero);
                o[i] = (short)Math.Min(short.MaxValue, Math.Max(short.MinValue, q));
            }
        }
    }

    /// <summary>PortableApplySigmoidFloat.</summary>
    private static void ApplySigmoidFloat(short* input, int count, short* output)
    {
        float inScale = (float)Math.Pow(2, -12), outScale = (float)Math.Pow(2, 15);
        for (int i = 0; i < count; i++)
        {
            float x = input[i] * inScale;
            float y = 1.0f / (1.0f + MathF.Exp(-x));
            int q = (int)(y * outScale);
            output[i] = (short)Math.Min(short.MaxValue, Math.Max(short.MinValue, q));
        }
    }

    /// <summary>PortableApplyTanhFloat.</summary>
    private static void ApplyTanhFloat(short* input, int count, int integerBits, short* output)
    {
        double inScale = Math.Pow(2.0, integerBits);
        float outScale = (float)Math.Pow(2, 15);
        for (int i = 0; i < count; i++)
        {
            float x = (float)(input[i] * inScale);
            float y = MathF.Tanh(x);
            int q = (int)(y * outScale);
            output[i] = (short)Math.Min(short.MaxValue, Math.Max(short.MinValue, q));
        }
    }

    // ------------------------------------------------------------------ lstm_eval.cc

    /// <summary>CalculateLstmGateInteger8x8_8.</summary>
    private static void Gate(sbyte* input, int inputZp, sbyte* i2g, int i2gA, int i2gB, int ixwA, int ixwB, int ixwZp,
        sbyte* outputState, int outputStateZp, sbyte* r2g, int r2gA, int r2gB, int oxwA, int oxwB, int oxwZp,
        short* ln, int lnA, int lnB, int* bias, int nBatch, int nInput, int nOutput, int nCell, bool sigmoid, short* gate,
        sbyte* scratch0, sbyte* scratch1)
    {
        MatrixBatchVectorMultiply(input, inputZp, i2g, i2gA, i2gB, nBatch, nInput, nCell, scratch0, (sbyte)ixwZp);
        MatrixBatchVectorMultiply(outputState, outputStateZp, r2g, r2gA, r2gB, nBatch, nOutput, nCell, scratch1, (sbyte)oxwZp);
        TwoGateSaturatingAdd(scratch0, (sbyte)ixwZp, scratch1, (sbyte)oxwZp, ixwA, ixwB, oxwA, oxwB, nBatch * nCell, gate);
        ApplyLayerNormFloat(gate, ln, lnA, lnB, bias, nBatch, nCell, gate);
        if (sigmoid) ApplySigmoidFloat(gate, nBatch * nCell, gate);
        else ApplyTanhFloat(gate, nBatch * nCell, -12, gate);
    }

    public struct Weights
    {
        public sbyte* I2f, I2c, I2o, R2f, R2c, R2o, Proj;
        public short* LnF, LnC, LnO;
        public int* BiasF, BiasC, BiasO, ProjBias;
    }

    /// <summary>LstmStepInteger8x8_8.</summary>
    private static void Step(Params p, in Weights w, sbyte* input, int inputZp, int nBatch, int nCell, int nInput, int nOutput,
        sbyte* outputState, int outputStateZp, short* cellState, sbyte* output)
    {
        int nb = nBatch * nCell;
        var z = p.IntermediateZp;
        fixed (sbyte* s8 = p.Scratch8)
        fixed (short* s16 = p.Scratch16)
        {
            sbyte* scratch0 = s8, scratch1 = s8 + nb;
            short* forget = s16, cell = s16 + nb, outGate = s16 + 2 * nb;
            Gate(input, inputZp, w.I2f, p.InputToForgetA, p.InputToForgetB, p.ScaleA(2), p.ScaleB(2), z[4],
                outputState, outputStateZp, w.R2f, p.RecurrentToForgetA, p.RecurrentToForgetB, p.ScaleA(3), p.ScaleB(3), z[5],
                w.LnF, p.LnForgetA, p.LnForgetB, w.BiasF, nBatch, nInput, nOutput, nCell, true, forget, scratch0, scratch1);
            Gate(input, inputZp, w.I2c, p.InputToCellA, p.InputToCellB, p.ScaleA(4), p.ScaleB(4), z[7],
                outputState, outputStateZp, w.R2c, p.RecurrentToCellA, p.RecurrentToCellB, p.ScaleA(5), p.ScaleB(5), z[8],
                w.LnC, p.LnCellA, p.LnCellB, w.BiasC, nBatch, nInput, nOutput, nCell, false, cell, scratch0, scratch1);
            LstmInteger.UpdateCell(nBatch, nCell, cellState, -15, null, forget, cell, true, p.QuantizedCellClip);
            // Upstream passes intermediate_scale_a[11] (= intermediate_scale_b[3]), intermediate_scale_b[7] and
            // intermediate_zp[7] for the recurrent part of the output gate; the port reproduces that.
            Gate(input, inputZp, w.I2o, p.InputToOutputA, p.InputToOutputB, p.ScaleA(6), p.ScaleB(6), z[10],
                outputState, outputStateZp, w.R2o, p.RecurrentToOutputA, p.RecurrentToOutputB, p.IntermediateScale[11], p.ScaleB(7), z[7],
                w.LnO, p.LnOutputA, p.LnOutputB, w.BiasO, nBatch, nInput, nOutput, nCell, true, outGate, scratch0, scratch1);
            // CalculateLstmOutputInteger8x8_8 (scratch = scratch2, the forget gate buffer).
            short* scratch = forget;
            ApplyTanhFloat(cellState, nb, -15, scratch);
            LstmInteger.CwiseMul(outGate, scratch, nb, 15 + 15 - 15, scratch);
            MatrixBatchVectorMultiply(scratch, w.Proj, p.ProjA, p.ProjB, w.ProjBias, nBatch, nCell, nOutput, outputStateZp, outputState);
            if (p.QuantizedProjClip > 0)
            {
                int clip = p.QuantizedProjClip;
                for (int i = 0; i < nBatch * nOutput; i++)
                    outputState[i] = (sbyte)Math.Max(Math.Min(clip, (int)outputState[i]), -clip);
            }
        }
        Buffer.MemoryCopy(outputState, output, nBatch * nOutput, nBatch * nOutput);
    }

    /// <summary>EvalInteger8x8_8 (always time-major, forward).</summary>
    public static void Eval(Params p, in Weights w, TfLiteTensor input, TfLiteTensor outputState, TfLiteTensor cellState,
        TfLiteTensor output, int nCell, int nOutput)
    {
        int maxTime, nBatch;
        if (input.Dims.Length == 2) { maxTime = 1; nBatch = input.Dims[0]; }
        else { maxTime = input.Dims[0]; nBatch = input.Dims[1]; }
        int nInput = input.Dims[^1];
        int outLead = output.Dims[^1];
        int inputZp = input.Params.ZeroPoint, osZp = outputState.Params.ZeroPoint;
        if (p.Scratch8.Length < 2 * nBatch * nCell) p.Scratch8 = new sbyte[2 * nBatch * nCell];
        if (p.Scratch16.Length < 3 * nBatch * nCell) p.Scratch16 = new short[3 * nBatch * nCell];
        sbyte* x = (sbyte*)input.Data, o = (sbyte*)output.Data, os = (sbyte*)outputState.Data;
        short* cs = (short*)cellState.Data;
        for (int t = 0; t < maxTime; t++)
            Step(p, w, x + (long)t * nBatch * nInput, inputZp, nBatch, nCell, nInput, nOutput, os, osZp, cs,
                o + (long)t * nBatch * outLead);
    }
}
