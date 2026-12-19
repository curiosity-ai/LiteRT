// Port of the BASIC kernel of tflite/kernels/lstm.cc (namespace basic) with optimized_ops::LstmCell
// (float) and optimized_ops::LstmCell<4> (uint8 external / int16 internal), from
// tflite/kernels/internal/optimized/optimized_ops.h.
using LiteRT.Runtime.Kernels.Internal;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal static unsafe class LstmBasic
{
    private const int InputData = 0, PrevActivation = 1, InputWeights = 2, InputBiases = 3, PrevState = 4;
    private const int OutputActivation = 0, OutputState = 1, ConcatTemp = 2, ActivationTemp = 3;

    public static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n)
    {
        Ensure(n.Inputs.Length == 5);
        Ensure(n.Outputs.Length == 4);
        var input = GetInput(c, n, InputData);
        var prevActivation = GetInput(c, n, PrevActivation);
        var weights = GetInput(c, n, InputWeights);
        var bias = GetInput(c, n, InputBiases);
        var prevState = GetInput(c, n, PrevState);
        EnsureEq(input.Dims.Length, 2);
        int batches = input.Dims[0], inputDepth = input.Dims[1];
        EnsureEq(prevActivation.Dims.Length, 2);
        EnsureEq(prevActivation.Dims[0], batches);
        int activationDepth = prevActivation.Dims[1];
        int totalDepth = inputDepth + activationDepth;
        EnsureEq(weights.Dims.Length, 2);
        EnsureEq(weights.Dims[0], 4 * activationDepth);
        EnsureEq(weights.Dims[1], totalDepth);
        EnsureEq(bias.Dims.Length, 1);
        EnsureEq(bias.Dims[0], 4 * activationDepth);
        EnsureEq(prevState.Dims.Length, 2);
        EnsureEq(prevState.Dims[0], batches);
        EnsureEq(prevState.Dims[1], activationDepth);
        var s = c.ResizeTensor(GetOutput(c, n, OutputActivation), CopyDims(prevActivation));
        if (s != TfLiteStatus.Ok) return s;
        s = c.ResizeTensor(GetOutput(c, n, OutputState), CopyDims(prevState));
        if (s != TfLiteStatus.Ok) return s;
        s = c.ResizeTensor(GetOutput(c, n, ConcatTemp), [batches, totalDepth]);
        if (s != TfLiteStatus.Ok) return s;
        s = c.ResizeTensor(GetOutput(c, n, ActivationTemp), [batches, 4 * activationDepth]);
        if (s != TfLiteStatus.Ok) return s;
        // The previous activation / state are written back in Eval, so they must survive between invocations.
        prevActivation.AllocationType = TfLiteAllocationType.ArenaRwPersistent;
        prevState.AllocationType = TfLiteAllocationType.ArenaRwPersistent;
        return TfLiteStatus.Ok;
    }

    public static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n)
    {
        var input = GetInput(c, n, InputData);
        var prevActivation = GetInput(c, n, PrevActivation);
        var weights = GetInput(c, n, InputWeights);
        var bias = GetInput(c, n, InputBiases);
        var prevState = GetInput(c, n, PrevState);
        var activationOut = GetOutput(c, n, OutputActivation);
        var stateOut = GetOutput(c, n, OutputState);
        var concat = GetOutput(c, n, ConcatTemp);
        var activationTemp = GetOutput(c, n, ActivationTemp);
        int batches = input.Dims[0], inputDepth = input.Dims[1], outputDepth = prevActivation.Dims[1];
        int totalDepth = inputDepth + outputDepth;
        if (input.Type == TfLiteType.Float32 && prevActivation.Type == TfLiteType.Float32 && weights.Type == TfLiteType.Float32 &&
            bias.Type == TfLiteType.Float32 && prevState.Type == TfLiteType.Float32 && stateOut.Type == TfLiteType.Float32 &&
            activationOut.Type == TfLiteType.Float32 && concat.Type == TfLiteType.Float32 && activationTemp.Type == TfLiteType.Float32)
        {
            float* x = (float*)input.Data, pa = (float*)prevActivation.Data, w = (float*)weights.Data, bi = (float*)bias.Data;
            float* ps = (float*)prevState.Data, os = (float*)stateOut.Data, oa = (float*)activationOut.Data;
            float* cat = (float*)concat.Data, at = (float*)activationTemp.Data;
            for (int b = 0; b < batches; b++)
            {
                Buffer.MemoryCopy(x + b * inputDepth, cat + b * totalDepth, inputDepth * 4, inputDepth * 4);
                Buffer.MemoryCopy(pa + b * outputDepth, cat + b * totalDepth + inputDepth, outputDepth * 4, outputDepth * 4);
            }
            int fcOut = 4 * outputDepth;
            for (int b = 0; b < batches; b++)
                for (int o = 0; o < fcOut; o++)
                {
                    float sum = 0;
                    float* wr = w + (long)o * totalDepth, xr = cat + (long)b * totalDepth;
                    for (int k = 0; k < totalDepth; k++) sum += wr[k] * xr[k];
                    at[b * fcOut + o] = sum + bi[o];
                }
            static float Logistic(float v) => 1f / (1f + MathF.Exp(-v));
            for (int b = 0; b < batches; b++)
                for (int i = 0; i < outputDepth; i++)
                {
                    float* g = at + b * fcOut;
                    float state = Logistic(g[i]) * MathF.Tanh(g[outputDepth + i]) + Logistic(g[2 * outputDepth + i]) * ps[b * outputDepth + i];
                    os[b * outputDepth + i] = state;
                    oa[b * outputDepth + i] = Logistic(g[3 * outputDepth + i]) * MathF.Tanh(state);
                }
        }
        else if (input.Type == TfLiteType.UInt8 && prevActivation.Type == TfLiteType.UInt8 && weights.Type == TfLiteType.UInt8 &&
                 bias.Type == TfLiteType.Int32 && prevState.Type == TfLiteType.Int16 && stateOut.Type == TfLiteType.Int16 &&
                 activationOut.Type == TfLiteType.UInt8 && concat.Type == TfLiteType.UInt8 && activationTemp.Type == TfLiteType.Int16)
        {
            double log2 = Math.Log(stateOut.Params.Scale) / Math.Log(2.0);
            int stateScaleLog2 = (int)Math.Round(log2);
            EnsureMsg(Math.Abs(log2 - stateScaleLog2) < 1e-3, "The internal state of a LSTM cell must have a power-of-two scale.");
            EnsureMsg(15 + stateScaleLog2 == 4, "The only case of quantized LstmCell currently supported is with StateIntegerBits==4");
            QuantizationUtil.QuantizeMultiplier(4096.0 * bias.Params.Scale, out int accMult, out int accShift);
            int wZp = weights.Params.ZeroPoint;
            byte* x = input.Data, pa = prevActivation.Data, w = weights.Data, cat = concat.Data, oa = activationOut.Data;
            int* bi = (int*)bias.Data;
            short* ps = (short*)prevState.Data, os = (short*)stateOut.Data, at = (short*)activationTemp.Data;
            for (int b = 0; b < batches; b++)
            {
                Buffer.MemoryCopy(x + b * inputDepth, cat + b * totalDepth, inputDepth, inputDepth);
                Buffer.MemoryCopy(pa + b * outputDepth, cat + b * totalDepth + inputDepth, outputDepth, outputDepth);
            }
            // cpu_backend_gemm: Σ (w − w_zp)(x − 128) + bias, rescaled, saturated to int16.
            int fcOut = 4 * outputDepth;
            for (int b = 0; b < batches; b++)
                for (int o = 0; o < fcOut; o++)
                {
                    int acc = bi[o];
                    byte* wr = w + (long)o * totalDepth, xr = cat + (long)b * totalDepth;
                    for (int k = 0; k < totalDepth; k++) acc += (wr[k] - wZp) * (xr[k] - 128);
                    // Port note: on x86 cpu_backend_gemm runs this GEMM with ruy, whose requantization is
                    // SaturatingRoundingDoublingHighMul followed by a round-half-up right shift (not gemmlowp's
                    // round-half-away-from-zero RoundingDivideByPOT); reproduced to match upstream's outputs.
                    int v = QuantizationUtil.SaturatingRoundingDoublingHighMul(unchecked(acc * (1 << Math.Max(accShift, 0))), accMult);
                    int rs = Math.Max(-accShift, 0);
                    if (rs > 0) v = (int)(((long)v + (1L << (rs - 1))) >> rs);
                    at[b * fcOut + o] = (short)Math.Clamp(v, short.MinValue, short.MaxValue);
                }
            const int stateBits = 4;
            for (int b = 0; b < batches; b++)
            {
                short* g = at + b * fcOut;
                for (int i = 0; i < outputDepth; i++)
                {
                    short inputGate = FixedPoint16.Logistic(g[i], 3);
                    short modulation = FixedPoint16.Tanh(g[outputDepth + i], 3);
                    short forgetGate = FixedPoint16.Logistic(g[2 * outputDepth + i], 3);
                    short outputGate = FixedPoint16.Logistic(g[3 * outputDepth + i], 3);
                    short inputTimesModulation = FixedPoint16.Mul(inputGate, modulation);
                    short prevTimesForget = FixedPoint16.Mul(forgetGate, ps[b * outputDepth + i]);
                    short newState = FixedPoint16.SaturatingAdd(FixedPoint16.MulByPot(inputTimesModulation, -stateBits), prevTimesForget);
                    short newStateF3 = FixedPoint16.MulByPot(newState, stateBits - 3);
                    short activ = FixedPoint16.Mul(outputGate, FixedPoint16.Tanh(newStateF3, 3));
                    os[b * outputDepth + i] = newState;
                    int rescaled = QuantizationUtil.RoundingDivideByPOT((short)activ, 8);
                    oa[b * outputDepth + i] = (byte)(128 + Math.Max(-128, Math.Min(127, rescaled)));
                }
            }
        }
        else
        {
            throw new TfLiteException("Unsupported combination of data types for LstmCell");
        }
        Buffer.MemoryCopy(activationOut.Data, prevActivation.Data, activationOut.Bytes, activationOut.Bytes);
        Buffer.MemoryCopy(stateOut.Data, prevState.Data, stateOut.Bytes, stateOut.Bytes);
        return TfLiteStatus.Ok;
    }
}
