// Ports of tflite/kernels/basic_rnn.cc, unidirectional_sequence_rnn.cc, bidirectional_sequence_rnn.cc
// (float paths) and tflite/kernels/internal/kernel_utils.cc RnnBatchStep.
using System.Numerics.Tensors;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal static unsafe class RnnUtil
{
    /// <summary>
    /// kernel_utils::RnnBatchStep (float): out = act(bias + W·x + Waux·aux + R·h); h = out.
    /// Port note: each output is one fused dot-product chain per weight row (TensorPrimitives.Dot) rather
    /// than three batched matrix products; the float sums differ only in rounding order.
    /// </summary>
    public static void BatchStep(float* input, float* inputWeights, float* auxInput, float* auxWeights, float* recurrentWeights,
        float* bias, int inputSize, int auxInputSize, int numUnits, int batchSize, int outputLeadingDim,
        TfLiteFusedActivation activation, float* hidden, float* output)
    {
        for (int k = 0; k < batchSize; k++)
        {
            var x = new ReadOnlySpan<float>(input + (long)k * inputSize, inputSize);
            var h = new ReadOnlySpan<float>(hidden + (long)k * numUnits, numUnits);
            float* o = output + (long)k * outputLeadingDim;
            for (int u = 0; u < numUnits; u++)
            {
                float acc = bias[u] + TensorPrimitives.Dot(new ReadOnlySpan<float>(inputWeights + (long)u * inputSize, inputSize), x);
                if (auxInputSize > 0)
                    acc += TensorPrimitives.Dot(new ReadOnlySpan<float>(auxWeights + (long)u * auxInputSize, auxInputSize),
                        new ReadOnlySpan<float>(auxInput + (long)k * auxInputSize, auxInputSize));
                acc += TensorPrimitives.Dot(new ReadOnlySpan<float>(recurrentWeights + (long)u * numUnits, numUnits), h);
                o[u] = acc;
            }
        }
        for (int k = 0; k < batchSize; k++)
        {
            float* o = output + (long)k * outputLeadingDim;
            LstmEvalFloat.ApplyActivationToVector(o, numUnits, activation, o);
            new ReadOnlySpan<float>(o, numUnits).CopyTo(new Span<float>(hidden + (long)k * numUnits, numUnits));
        }
    }

    public static float* F(TfLiteTensor? t) => t == null ? null : (float*)t.Data;

    public static void EnsureFloatWeights(TfLiteTensor input, TfLiteTensor weights, string op)
    {
        EnsureTypesEq(input.Type, TfLiteType.Float32);
        EnsureMsg(weights.Type == TfLiteType.Float32, $"Hybrid {op} (int8 weights) is not supported yet by the C# port.");
    }
}

/// <summary>Port of basic_rnn.cc (RNN).</summary>
public static unsafe class RnnKernel
{
    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(n.Inputs.Length, 5);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0); var w = GetInput(c, n, 1); var r = GetInput(c, n, 2);
            var bias = GetInput(c, n, 3); var hidden = GetVariableInput(c, n, 4);
            int batch = input.Dims[0], units = w.Dims[0];
            EnsureEq(input.Dims[1], w.Dims[1]);
            EnsureEq(w.Dims[0], bias.Dims[0]);
            EnsureEq(r.Dims[0], bias.Dims[0]);
            EnsureEq(r.Dims[1], bias.Dims[0]);
            EnsureTypesEq(input.Type, TfLiteType.Float32);
            EnsureTypesEq(w.Type, r.Type);
            EnsureEq(NumDimensions(hidden), 2);
            EnsureEq(hidden.Dims[0], batch);
            EnsureEq(hidden.Dims[1], units);
            RnnUtil.EnsureFloatWeights(input, w, "RNN");
            return c.ResizeTensor(GetOutput(c, n, 0), [batch, units]);
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteRNNParams)n.BuiltinData!;
            var input = GetInput(c, n, 0); var w = GetInput(c, n, 1); var r = GetInput(c, n, 2);
            var bias = GetInput(c, n, 3); var hidden = GetVariableInput(c, n, 4); var output = GetOutput(c, n, 0);
            int batch = input.Dims[0], inSize = input.Dims[1], units = w.Dims[0];
            RnnUtil.BatchStep((float*)input.Data, (float*)w.Data, null, null, (float*)r.Data, (float*)bias.Data, inSize, 0, units,
                batch, units, p.Activation, (float*)hidden.Data, (float*)output.Data);
            return TfLiteStatus.Ok;
        },
    };
}

/// <summary>Port of unidirectional_sequence_rnn.cc (float).</summary>
public static unsafe class UnidirectionalSequenceRnnKernel
{
    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            var p = (TfLiteSequenceRNNParams)n.BuiltinData!;
            EnsureEq(n.Inputs.Length, 5);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0); var w = GetInput(c, n, 1); var r = GetInput(c, n, 2);
            var bias = GetInput(c, n, 3); var hidden = GetVariableInput(c, n, 4);
            EnsureEq(NumDimensions(input), 3);
            int batch = p.TimeMajor ? input.Dims[1] : input.Dims[0];
            int maxTime = p.TimeMajor ? input.Dims[0] : input.Dims[1];
            int units = w.Dims[0];
            EnsureEq(input.Dims[2], w.Dims[1]);
            EnsureEq(w.Dims[0], bias.Dims[0]);
            EnsureEq(r.Dims[0], bias.Dims[0]);
            EnsureEq(r.Dims[1], bias.Dims[0]);
            EnsureTypesEq(w.Type, r.Type);
            EnsureEq(NumDimensions(hidden), 2);
            EnsureEq(hidden.Dims[0], batch);
            EnsureEq(hidden.Dims[1], units);
            RnnUtil.EnsureFloatWeights(input, w, "UNIDIRECTIONAL_SEQUENCE_RNN");
            return c.ResizeTensor(GetOutput(c, n, 0), p.TimeMajor ? [maxTime, batch, units] : [batch, maxTime, units]);
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteSequenceRNNParams)n.BuiltinData!;
            var input = GetInput(c, n, 0); var w = GetInput(c, n, 1); var r = GetInput(c, n, 2);
            var bias = GetInput(c, n, 3); var hidden = GetVariableInput(c, n, 4); var output = GetOutput(c, n, 0);
            int batch = p.TimeMajor ? input.Dims[1] : input.Dims[0];
            int maxTime = p.TimeMajor ? input.Dims[0] : input.Dims[1];
            int inSize = input.Dims[2], units = w.Dims[0];
            float* x = (float*)input.Data, o = (float*)output.Data, h = (float*)hidden.Data;
            float* wp = (float*)w.Data, rp = (float*)r.Data, bp = (float*)bias.Data;
            if (p.TimeMajor)
            {
                for (int s = 0; s < maxTime; s++)
                    RnnUtil.BatchStep(x + (long)s * inSize * batch, wp, null, null, rp, bp, inSize, 0, units, batch, units, p.Activation,
                        h, o + (long)s * units * batch);
            }
            else
            {
                for (int b = 0; b < batch; b++)
                    for (int s = 0; s < maxTime; s++)
                        RnnUtil.BatchStep(x + (long)b * inSize * maxTime + (long)s * inSize, wp, null, null, rp, bp, inSize, 0, units, 1,
                            units, p.Activation, h + (long)b * units, o + (long)b * units * maxTime + (long)s * units);
            }
            return TfLiteStatus.Ok;
        },
    };
}

/// <summary>Port of bidirectional_sequence_rnn.cc (float).</summary>
public static unsafe class BidirectionalSequenceRnnKernel
{
    private const int Input = 0, FwWeights = 1, FwRecurrent = 2, FwBias = 3, FwHidden = 4, BwWeights = 5, BwRecurrent = 6, BwBias = 7,
        BwHidden = 8, AuxInput = 9, FwAuxWeights = 10, BwAuxWeights = 11;

    public static TfLiteRegistration Register() => new()
    {
        Prepare = (c, n) =>
        {
            var p = (TfLiteBidirectionalSequenceRNNParams)n.BuiltinData!;
            EnsureEq(n.Inputs.Length, 12);
            EnsureEq(NumOutputs(n), p.MergeOutputs ? 1 : 2);
            var input = GetInput(c, n, Input);
            var fwW = GetInput(c, n, FwWeights); var fwR = GetInput(c, n, FwRecurrent); var fwB = GetInput(c, n, FwBias);
            var fwH = GetVariableInput(c, n, FwHidden);
            var bwW = GetInput(c, n, BwWeights); var bwR = GetInput(c, n, BwRecurrent); var bwB = GetInput(c, n, BwBias);
            var bwH = GetVariableInput(c, n, BwHidden);
            var aux = GetOptionalInputTensor(c, n, AuxInput);
            var fwAux = GetOptionalInputTensor(c, n, FwAuxWeights);
            var bwAux = GetOptionalInputTensor(c, n, BwAuxWeights);
            Ensure((fwAux == null) == (bwAux == null));
            EnsureTypesEq(input.Type, TfLiteType.Float32);
            EnsureTypesEq(fwW.Type, fwR.Type);
            EnsureTypesEq(bwW.Type, bwR.Type);
            RnnUtil.EnsureFloatWeights(input, fwW, "BIDIRECTIONAL_SEQUENCE_RNN");
            EnsureEq(NumDimensions(input), 3);
            bool tm = p.TimeMajor;
            int batch = tm ? input.Dims[1] : input.Dims[0], maxTime = tm ? input.Dims[0] : input.Dims[1];
            int fwUnits = fwW.Dims[0], bwUnits = bwW.Dims[0];
            EnsureEq(input.Dims[2], fwW.Dims[1]);
            EnsureEq(fwB.Dims[0], fwUnits);
            EnsureEq(bwB.Dims[0], bwUnits);
            EnsureEq(fwR.Dims[0], fwB.Dims[0]);
            EnsureEq(fwR.Dims[1], fwB.Dims[0]);
            EnsureEq(bwR.Dims[0], bwB.Dims[0]);
            EnsureEq(bwR.Dims[1], bwB.Dims[0]);
            EnsureEq(NumDimensions(fwH), 2);
            EnsureEq(fwH.Dims[0], batch);
            EnsureEq(fwH.Dims[1], fwUnits);
            EnsureEq(NumDimensions(bwH), 2);
            EnsureEq(bwH.Dims[0], batch);
            EnsureEq(bwH.Dims[1], bwUnits);
            if (aux != null)
            {
                EnsureEq(aux.Dims[0], input.Dims[0]);
                EnsureEq(aux.Dims[1], input.Dims[1]);
            }
            if (fwAux != null)
            {
                EnsureEq(fwAux.Dims[0], fwUnits);
                EnsureEq(bwAux!.Dims[0], bwUnits);
                EnsureEq(aux!.Dims[2], fwAux.Dims[1]);
                EnsureEq(aux.Dims[2], bwAux.Dims[1]);
            }
            var s = c.ResizeTensor(GetOutput(c, n, 0),
                [tm ? maxTime : batch, tm ? batch : maxTime, p.MergeOutputs ? fwUnits + bwUnits : fwUnits]);
            if (s != TfLiteStatus.Ok || p.MergeOutputs) return s;
            return c.ResizeTensor(GetOutput(c, n, 1), [tm ? maxTime : batch, tm ? batch : maxTime, bwUnits]);
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteBidirectionalSequenceRNNParams)n.BuiltinData!;
            var input = GetInput(c, n, Input);
            var fwW = GetInput(c, n, FwWeights); var fwR = GetInput(c, n, FwRecurrent); var fwB = GetInput(c, n, FwBias);
            var fwH = GetVariableInput(c, n, FwHidden);
            var bwW = GetInput(c, n, BwWeights); var bwR = GetInput(c, n, BwRecurrent); var bwB = GetInput(c, n, BwBias);
            var bwH = GetVariableInput(c, n, BwHidden);
            var aux = GetOptionalInputTensor(c, n, AuxInput);
            var fwAux = GetOptionalInputTensor(c, n, FwAuxWeights);
            var bwAux = GetOptionalInputTensor(c, n, BwAuxWeights);
            var fwOut = GetOutput(c, n, 0);
            var bwOut = p.MergeOutputs ? null : GetOutput(c, n, 1);
            // Eval: with an aux input but no aux weights the op runs in "non-stacking" mode, where the
            // backward cell reads the aux input instead of the regular input.
            bool nonStacking = fwAux == null && aux != null;
            var bwInput = nonStacking ? aux! : input;
            var realAux = nonStacking ? null : aux;
            EvalFloat(p, input, bwInput, fwW, fwR, fwB, bwW, bwR, bwB, realAux, fwAux, bwAux, fwH, fwOut, bwH, bwOut);
            return TfLiteStatus.Ok;
        },
    };

    private static void EvalFloat(TfLiteBidirectionalSequenceRNNParams p, TfLiteTensor input, TfLiteTensor bwInput, TfLiteTensor fwW,
        TfLiteTensor fwR, TfLiteTensor fwB, TfLiteTensor bwW, TfLiteTensor bwR, TfLiteTensor bwB, TfLiteTensor? aux, TfLiteTensor? fwAux,
        TfLiteTensor? bwAux, TfLiteTensor fwH, TfLiteTensor fwOut, TfLiteTensor bwH, TfLiteTensor? bwOut)
    {
        bool tm = p.TimeMajor;
        int batch = tm ? input.Dims[1] : input.Dims[0], maxTime = tm ? input.Dims[0] : input.Dims[1];
        int inSize = input.Dims[2], auxSize = aux != null ? aux.Dims[2] : 0;
        int fwUnits = fwW.Dims[0], bwUnits = bwW.Dims[0];
        int fwStep = p.MergeOutputs ? fwUnits + bwUnits : fwUnits;
        int bwStep = p.MergeOutputs ? fwUnits + bwUnits : bwUnits;
        float* x = (float*)input.Data, bx = (float*)bwInput.Data, ax = RnnUtil.F(aux);
        float* fo = (float*)fwOut.Data;
        float* bo = p.MergeOutputs ? fo + fwUnits : (float*)bwOut!.Data;
        float* fwAuxW = RnnUtil.F(fwAux), bwAuxW = RnnUtil.F(bwAux);
        if (tm)
        {
            for (int s = 0; s < maxTime; s++)
                // Upstream offsets the time-major aux input by input_size (not aux_input_size); kept as-is.
                RnnUtil.BatchStep(x + (long)s * inSize * batch, (float*)fwW.Data, ax != null ? ax + (long)s * inSize * batch : null,
                    fwAuxW, (float*)fwR.Data, (float*)fwB.Data, inSize, auxSize, fwUnits, batch, fwStep, p.Activation,
                    (float*)fwH.Data, fo + (long)s * fwStep * batch);
            for (int s = maxTime - 1; s >= 0; s--)
                RnnUtil.BatchStep(bx + (long)s * inSize * batch, (float*)bwW.Data, ax != null ? ax + (long)s * inSize * batch : null,
                    bwAuxW, (float*)bwR.Data, (float*)bwB.Data, inSize, auxSize, bwUnits, batch, bwStep, p.Activation,
                    (float*)bwH.Data, bo + (long)s * bwStep * batch);
        }
        else
        {
            for (int b = 0; b < batch; b++)
            {
                for (int s = 0; s < maxTime; s++)
                    RnnUtil.BatchStep(x + (long)b * inSize * maxTime + (long)s * inSize, (float*)fwW.Data,
                        ax != null ? ax + (long)b * auxSize * maxTime + (long)s * auxSize : null, fwAuxW, (float*)fwR.Data,
                        (float*)fwB.Data, inSize, auxSize, fwUnits, 1, fwStep, p.Activation, (float*)fwH.Data + (long)b * fwUnits,
                        fo + (long)b * fwStep * maxTime + (long)s * fwStep);
                // Upstream's batch-major backward pass reads `input` (not bw_input); kept as-is.
                for (int s = maxTime - 1; s >= 0; s--)
                    RnnUtil.BatchStep(x + (long)b * inSize * maxTime + (long)s * inSize, (float*)bwW.Data,
                        ax != null ? ax + (long)b * auxSize * maxTime + (long)s * auxSize : null, bwAuxW, (float*)bwR.Data,
                        (float*)bwB.Data, inSize, auxSize, bwUnits, 1, bwStep, p.Activation, (float*)bwH.Data + (long)b * bwUnits,
                        bo + (long)b * bwStep * maxTime + (long)s * bwStep);
            }
        }
    }
}

/// <summary>Port of svdf.cc + reference_ops::EvalFloatSVDF (float).</summary>
public static unsafe class SvdfKernel
{
    private sealed class OpData { public float[] Scratch = []; }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new OpData(),
        Prepare = (c, n) =>
        {
            var p = (TfLiteSVDFParams)n.BuiltinData!;
            EnsureEq(NumOutputs(n), 1);
            EnsureEq(n.Inputs.Length, 5);
            var input = GetInput(c, n, 0); var wf = GetInput(c, n, 1); var wt = GetInput(c, n, 2);
            var bias = GetOptionalInputTensor(c, n, 3); var state = GetVariableInput(c, n, 4);
            EnsureMsg(input.Type == TfLiteType.Float32 && wf.Type == TfLiteType.Float32 && wt.Type == TfLiteType.Float32,
                "Hybrid / integer SVDF is not supported yet by the C# port.");
            int rank = p.Rank, batch = input.Dims[0], filters = wf.Dims[0];
            Ensure(rank != 0);
            EnsureEq(filters % rank, 0);
            int units = filters / rank, memory = wt.Dims[1];
            EnsureEq(input.Dims[1], wf.Dims[1]);
            EnsureEq(wt.Dims[0], filters);
            if (bias != null) EnsureEq(bias.Dims[0], units);
            EnsureEq(NumDimensions(state), 2);
            EnsureEq(state.Dims[0], batch);
            EnsureEq(state.Dims[1], memory * filters);
            return c.ResizeTensor(GetOutput(c, n, 0), [batch, units]);
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteSVDFParams)n.BuiltinData!;
            var input = GetInput(c, n, 0); var wf = GetInput(c, n, 1); var wt = GetInput(c, n, 2);
            var bias = GetOptionalInputTensor(c, n, 3); var state = GetVariableInput(c, n, 4);
            var output = GetOutput(c, n, 0);
            int rank = p.Rank, batch = input.Dims[0], inSize = input.Dims[1], filters = wf.Dims[0];
            int units = filters / rank, memory = wt.Dims[1];
            var d = (OpData)n.UserData!;
            if (d.Scratch.Length < batch * filters) d.Scratch = new float[batch * filters];
            float* st = (float*)state.Data, x = (float*)input.Data, w = (float*)wf.Data, t = (float*)wt.Data;
            float* o = (float*)output.Data;
            long stateSize = (long)batch * memory * filters;
            // Shift the state left by one (the oldest activation drops out).
            Buffer.MemoryCopy(st + 1, st, (stateSize - 1) * 4, (stateSize - 1) * 4);
            fixed (float* scratch = d.Scratch)
            {
                // scratch = weights_feature · input; written to the newest state slot of each filter.
                for (int b = 0; b < batch; b++)
                    for (int f = 0; f < filters; f++)
                        scratch[b * filters + f] = TensorPrimitives.Dot(new ReadOnlySpan<float>(w + (long)f * inSize, inSize),
                            new ReadOnlySpan<float>(x + (long)b * inSize, inSize));
                for (int i = 0; i < batch * filters; i++) st[(long)i * memory + memory - 1] = scratch[i];
                // ApplyTimeWeightsBiasAndActivation
                for (int b = 0; b < batch; b++)
                    for (int f = 0; f < filters; f++)
                        scratch[b * filters + f] = TensorPrimitives.Dot(new ReadOnlySpan<float>(t + (long)f * memory, memory),
                            new ReadOnlySpan<float>(st + ((long)b * filters + f) * memory, memory));
                for (int i = 0; i < batch * units; i++)
                {
                    float sum = 0f;
                    for (int r = 0; r < rank; r++) sum += scratch[i * rank + r];
                    o[i] = sum;
                }
            }
            if (bias != null)
                for (int b = 0; b < batch; b++)
                    for (int u = 0; u < units; u++) o[b * units + u] += ((float*)bias.Data)[u];
            LstmEvalFloat.ApplyActivationToVector(o, batch * units, p.Activation, o);
            return TfLiteStatus.Ok;
        },
    };
}
