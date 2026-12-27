// Ports of tflite/kernels/basic_rnn.cc, unidirectional_sequence_rnn.cc, bidirectional_sequence_rnn.cc
// (float paths) and tflite/kernels/internal/kernel_utils.cc RnnBatchStep.
using System.Numerics.Tensors;
using System.Runtime.Intrinsics;
using LiteRT.Runtime.Kernels.Internal;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

internal static unsafe class RnnUtil
{
    /// <summary>
    /// NeonVectorVectorDotProduct (neon_tensor_utils.cc; x86 builds run it through NEON_2_SSE): four lane sums of
    /// a·b over the first n / 4 · 4 values (multiply, then add: vmlaq_f32 is mulps + addps), the lanes added in order,
    /// then the rest one by one. NeonMatrixBatchVectorMultiplyAccumulate (float) computes each row the same way.
    /// </summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveOptimization)]
    internal static float NeonDot(float* a, float* b, int n)
    {
        var acc = System.Runtime.Intrinsics.Vector128<float>.Zero;
        int i = 0;
        for (; i <= n - 4; i += 4)
            acc += System.Runtime.Intrinsics.Vector128.Load(a + i) * System.Runtime.Intrinsics.Vector128.Load(b + i);
        float r = acc[0] + acc[1] + acc[2] + acc[3];
        for (; i < n; i++) r += a[i] * b[i];
        return r;
    }

    /// <summary>NeonReductionSumVector (float) for one output: four lane sums, added in order, then the rest.</summary>
    internal static float NeonSum(float* v, int n)
    {
        var acc = System.Runtime.Intrinsics.Vector128<float>.Zero;
        int i = 0;
        for (; i <= n - 4; i += 4) acc += System.Runtime.Intrinsics.Vector128.Load(v + i);
        float r = acc[0] + acc[1] + acc[2] + acc[3];
        for (; i < n; i++) r += v[i];
        return r;
    }

    /// <summary>
    /// NeonMatrixBatchVectorMultiplyAccumulate (float, one batch row): result[r] += four lane sums of m[r,·]·v over
    /// the first cols / 4 · 4 values (mulps + addps), the lanes added in order (AccumulateNeonLane on x86), then each
    /// remaining product added to result[r] in turn. Four rows run side by side (their sums are independent).
    /// </summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveOptimization)]
    internal static void NeonMatVecAccumulate(float* matrix, int rows, int cols, float* v, float* result)
    {
        int post = cols & ~3;
        int r = 0;
        for (; r + 8 <= rows; r += 8)
        {
            // Eight rows side by side (independent add chains).
            float* m0 = matrix + (long)r * cols;
            long cs = cols;
            Vector128<float> a0 = default, a1 = default, a2 = default, a3 = default, a4 = default, a5 = default, a6 = default, a7 = default;
            for (int c = 0; c < post; c += 4)
            {
                var x = Vector128.Load(v + c);
                float* p = m0 + c;
                a0 += Vector128.Load(p) * x;
                a1 += Vector128.Load(p + cs) * x;
                a2 += Vector128.Load(p + 2 * cs) * x;
                a3 += Vector128.Load(p + 3 * cs) * x;
                a4 += Vector128.Load(p + 4 * cs) * x;
                a5 += Vector128.Load(p + 5 * cs) * x;
                a6 += Vector128.Load(p + 6 * cs) * x;
                a7 += Vector128.Load(p + 7 * cs) * x;
            }
            Finish(a0, m0, cols, post, v, result + r);
            Finish(a1, m0 + cs, cols, post, v, result + r + 1);
            Finish(a2, m0 + 2 * cs, cols, post, v, result + r + 2);
            Finish(a3, m0 + 3 * cs, cols, post, v, result + r + 3);
            Finish(a4, m0 + 4 * cs, cols, post, v, result + r + 4);
            Finish(a5, m0 + 5 * cs, cols, post, v, result + r + 5);
            Finish(a6, m0 + 6 * cs, cols, post, v, result + r + 6);
            Finish(a7, m0 + 7 * cs, cols, post, v, result + r + 7);
        }
        for (; r + 4 <= rows; r += 4)
        {
            float* m0 = matrix + (long)r * cols, m1 = m0 + cols, m2 = m1 + cols, m3 = m2 + cols;
            var a0 = System.Runtime.Intrinsics.Vector128<float>.Zero;
            var a1 = a0;
            var a2 = a0;
            var a3 = a0;
            for (int c = 0; c < post; c += 4)
            {
                var x = System.Runtime.Intrinsics.Vector128.Load(v + c);
                a0 += System.Runtime.Intrinsics.Vector128.Load(m0 + c) * x;
                a1 += System.Runtime.Intrinsics.Vector128.Load(m1 + c) * x;
                a2 += System.Runtime.Intrinsics.Vector128.Load(m2 + c) * x;
                a3 += System.Runtime.Intrinsics.Vector128.Load(m3 + c) * x;
            }
            float r0 = result[r] + (a0[0] + a0[1] + a0[2] + a0[3]);
            float r1 = result[r + 1] + (a1[0] + a1[1] + a1[2] + a1[3]);
            float r2 = result[r + 2] + (a2[0] + a2[1] + a2[2] + a2[3]);
            float r3 = result[r + 3] + (a3[0] + a3[1] + a3[2] + a3[3]);
            for (int c = post; c < cols; c++)
            {
                r0 += m0[c] * v[c];
                r1 += m1[c] * v[c];
                r2 += m2[c] * v[c];
                r3 += m3[c] * v[c];
            }
            result[r] = r0;
            result[r + 1] = r1;
            result[r + 2] = r2;
            result[r + 3] = r3;
        }
        for (; r < rows; r++)
        {
            float* m0 = matrix + (long)r * cols;
            var a0 = System.Runtime.Intrinsics.Vector128<float>.Zero;
            for (int c = 0; c < post; c += 4)
                a0 += System.Runtime.Intrinsics.Vector128.Load(m0 + c) * System.Runtime.Intrinsics.Vector128.Load(v + c);
            float r0 = result[r] + (a0[0] + a0[1] + a0[2] + a0[3]);
            for (int c = post; c < cols; c++) r0 += m0[c] * v[c];
            result[r] = r0;
        }
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static void Finish(Vector128<float> acc, float* row, int cols, int post, float* v, float* result)
    {
        float r0 = *result + (acc[0] + acc[1] + acc[2] + acc[3]);
        for (int c = post; c < cols; c++) r0 += row[c] * v[c];
        *result = r0;
    }

    /// <summary>
    /// kernel_utils::RnnBatchStep (float): out = bias, += W·x, += Waux·aux, += R·h (tensor_utils::
    /// MatrixBatchVectorMultiplyAccumulate, which x86 builds run as NeonMatrixBatchVectorMultiplyAccumulate), then the
    /// activation; h = out.
    /// </summary>
    public static void BatchStep(float* input, float* inputWeights, float* auxInput, float* auxWeights, float* recurrentWeights,
        float* bias, int inputSize, int auxInputSize, int numUnits, int batchSize, int outputLeadingDim,
        TfLiteFusedActivation activation, float* hidden, float* output)
    {
        for (int k = 0; k < batchSize; k++)
        {
            float* o = output + (long)k * outputLeadingDim;
            new ReadOnlySpan<float>(bias, numUnits).CopyTo(new Span<float>(o, numUnits));
            NeonMatVecAccumulate(inputWeights, numUnits, inputSize, input + (long)k * inputSize, o);
        }
        if (auxInputSize > 0)
            for (int k = 0; k < batchSize; k++)
                NeonMatVecAccumulate(auxWeights, numUnits, auxInputSize, auxInput + (long)k * auxInputSize, output + (long)k * outputLeadingDim);
        for (int k = 0; k < batchSize; k++)
            NeonMatVecAccumulate(recurrentWeights, numUnits, numUnits, hidden + (long)k * numUnits, output + (long)k * outputLeadingDim);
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
        EnsureMsg(weights.Type is TfLiteType.Float32 or TfLiteType.Int8, $"{op}: {weights.Type.GetName()} weights are not supported.");
    }

    /// <summary>Int8 weights of one RNN cell plus quantization scratch (hybrid path).</summary>
    public sealed class Hybrid
    {
        public LstmEvalHybrid.W Input, Aux, Recurrent;
        public bool Asymmetric;
        public byte[] Q = [];
        public float[] Sf = [];
        public int[] Zp = [];
        public static Hybrid? For(TfLiteTensor w, TfLiteTensor? aux, TfLiteTensor r, bool asym) => w.Type != TfLiteType.Int8 ? null :
            new Hybrid { Input = LstmEvalHybrid.Make(w), Aux = LstmEvalHybrid.Make(aux), Recurrent = LstmEvalHybrid.Make(r), Asymmetric = asym };
    }

    /// <summary>kernel_utils::RnnBatchStep (hybrid): bias, then each non-zero input quantized and multiplied in turn.</summary>
    public static void BatchStepHybrid(Hybrid h, float* input, float* auxInput, float* bias, int inputSize, int auxInputSize, int numUnits,
        int batchSize, int outputLeadingDim, TfLiteFusedActivation activation, float* hidden, float* output)
    {
        int maxLen = Math.Max(Math.Max(inputSize, auxInputSize), numUnits);
        if (h.Q.Length < batchSize * maxLen) h.Q = new byte[batchSize * maxLen];
        if (h.Sf.Length < batchSize) { h.Sf = new float[batchSize]; h.Zp = new int[batchSize]; }
        fixed (byte* q = h.Q)
        fixed (float* sf = h.Sf)
        fixed (int* zp = h.Zp)
        {
            if (outputLeadingDim == numUnits)
            {
                for (int k = 0; k < batchSize; k++) new ReadOnlySpan<float>(bias, numUnits).CopyTo(new Span<float>(output + (long)k * numUnits, numUnits));
                Accumulate(h.Input, input, batchSize, inputSize, numUnits, q, sf, zp, h.Asymmetric, output);
                if (auxInput != null) Accumulate(h.Aux, auxInput, batchSize, auxInputSize, numUnits, q, sf, zp, h.Asymmetric, output);
                Accumulate(h.Recurrent, hidden, batchSize, numUnits, numUnits, q, sf, zp, h.Asymmetric, output);
                LstmEvalFloat.ApplyActivationToVector(output, numUnits * batchSize, activation, output);
                new ReadOnlySpan<float>(output, numUnits * batchSize).CopyTo(new Span<float>(hidden, numUnits * batchSize));
                return;
            }
            for (int k = 0; k < batchSize; k++)
            {
                float* o = output + (long)k * outputLeadingDim;
                new ReadOnlySpan<float>(bias, numUnits).CopyTo(new Span<float>(o, numUnits));
                Accumulate(h.Input, input + (long)k * inputSize, 1, inputSize, numUnits, q, sf, zp, h.Asymmetric, o);
                if (auxInput != null)
                    Accumulate(h.Aux, auxInput + (long)k * auxInputSize, 1, auxInputSize, numUnits, q, sf, zp, h.Asymmetric, o);
                Accumulate(h.Recurrent, hidden + (long)k * numUnits, 1, numUnits, numUnits, q, sf, zp, h.Asymmetric, o);
                LstmEvalFloat.ApplyActivationToVector(o, numUnits, activation, o);
                new ReadOnlySpan<float>(o, numUnits).CopyTo(new Span<float>(hidden + (long)k * numUnits, numUnits));
            }
        }
    }

    /// <summary>Quantizes <paramref name="x"/> rows and accumulates W·q into <paramref name="output"/>.</summary>
    public static void QuantizedMatVec(Hybrid h, in LstmEvalHybrid.W w, float* x, int batch, int size, int rows, float* output)
    {
        if (h.Q.Length < batch * size) h.Q = new byte[batch * size];
        if (h.Sf.Length < batch) { h.Sf = new float[batch]; h.Zp = new int[batch]; }
        fixed (byte* q = h.Q)
        fixed (float* sf = h.Sf)
        fixed (int* zp = h.Zp)
        {
            LstmEvalHybrid.Quantize(x, batch, size, q, sf, zp, h.Asymmetric);
            LstmEvalHybrid.MatVec(w, rows, size, q, sf, zp, batch, output);
        }
    }

    private static void Accumulate(in LstmEvalHybrid.W w, float* x, int batch, int size, int units, byte* q, float* sf, int* zp, bool asym,
        float* output)
    {
        if (LstmEvalFloat.IsZeroVector(x, batch * size)) return;
        LstmEvalHybrid.Quantize(x, batch, size, q, sf, zp, asym);
        LstmEvalHybrid.MatVec(w, units, size, q, sf, zp, batch, output);
    }
}

/// <summary>Port of basic_rnn.cc (RNN).</summary>
public static unsafe class RnnKernel
{
    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new RnnUtil.Hybrid[1],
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
            var hy = (RnnUtil.Hybrid?[])n.UserData!;
            if (w.Type == TfLiteType.Int8)
            {
                hy[0] ??= RnnUtil.Hybrid.For(w, null, r, p.AsymmetricQuantizeInputs);
                RnnUtil.BatchStepHybrid(hy[0]!, (float*)input.Data, null, (float*)bias.Data, inSize, 0, units, batch, units, p.Activation,
                    (float*)hidden.Data, (float*)output.Data);
                return TfLiteStatus.Ok;
            }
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
        Init = (c, n, b) => new RnnUtil.Hybrid[1],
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
            if (w.Type == TfLiteType.Int8)
            {
                var hy = (RnnUtil.Hybrid?[])n.UserData!;
                var h0 = hy[0] ??= RnnUtil.Hybrid.For(w, null, r, p.AsymmetricQuantizeInputs)!;
                if (p.TimeMajor)
                    for (int s = 0; s < maxTime; s++)
                        RnnUtil.BatchStepHybrid(h0, x + (long)s * inSize * batch, null, bp, inSize, 0, units, batch, units, p.Activation, h,
                            o + (long)s * units * batch);
                else
                    for (int b = 0; b < batch; b++)
                        for (int s = 0; s < maxTime; s++)
                            RnnUtil.BatchStepHybrid(h0, x + (long)b * inSize * maxTime + (long)s * inSize, null, bp, inSize, 0, units, 1,
                                units, p.Activation, h + (long)b * units, o + (long)b * units * maxTime + (long)s * units);
                return TfLiteStatus.Ok;
            }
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

    private sealed class OpData { public RnnUtil.Hybrid? Fw, Bw; }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new OpData(),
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
            Ensure(fwW.Type is TfLiteType.Float32 or TfLiteType.Int8);
            EnsureTypesEq(bwW.Type, fwW.Type);
            var od = (OpData)n.UserData!;
            od.Fw = od.Bw = null;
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
            if (fwW.Type == TfLiteType.Int8)
            {
                var od = (OpData)n.UserData!;
                od.Fw ??= RnnUtil.Hybrid.For(fwW, realAux != null ? fwAux : null, fwR, p.AsymmetricQuantizeInputs);
                od.Bw ??= RnnUtil.Hybrid.For(bwW, realAux != null ? bwAux : null, bwR, p.AsymmetricQuantizeInputs);
                EvalHybrid(p, input, bwInput, fwB, bwB, realAux, fwW.Dims[0], bwW.Dims[0], od.Fw!, od.Bw!, fwH, fwOut, bwH, bwOut);
                return TfLiteStatus.Ok;
            }
            EvalFloat(p, input, bwInput, fwW, fwR, fwB, bwW, bwR, bwB, realAux, fwAux, bwAux, fwH, fwOut, bwH, bwOut);
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>Port of bidirectional_sequence_rnn.cc EvalHybrid (int8 weights, kernel_utils::RnnBatchStep hybrid).</summary>
    private static void EvalHybrid(TfLiteBidirectionalSequenceRNNParams p, TfLiteTensor input, TfLiteTensor bwInput, TfLiteTensor fwB,
        TfLiteTensor bwB, TfLiteTensor? aux, int fwUnits, int bwUnits, RnnUtil.Hybrid fw, RnnUtil.Hybrid bw, TfLiteTensor fwH,
        TfLiteTensor fwOut, TfLiteTensor bwH, TfLiteTensor? bwOut)
    {
        bool tm = p.TimeMajor;
        int batch = tm ? input.Dims[1] : input.Dims[0], maxTime = tm ? input.Dims[0] : input.Dims[1];
        int inSize = input.Dims[2], auxSize = aux != null ? aux.Dims[2] : 0;
        int fwStep = p.MergeOutputs ? fwUnits + bwUnits : fwUnits;
        int bwStep = p.MergeOutputs ? fwUnits + bwUnits : bwUnits;
        float* x = (float*)input.Data, bx = (float*)bwInput.Data, ax = RnnUtil.F(aux);
        float* fo = (float*)fwOut.Data;
        float* bo = p.MergeOutputs ? fo + fwUnits : (float*)bwOut!.Data;
        float* fb = (float*)fwB.Data, bb = (float*)bwB.Data;
        if (tm)
        {
            // Port note: upstream's time-major hybrid path wraps both passes in an extra `for t < max_time`
            // loop (each pass runs max_time times, advancing the hidden state); reproduced as-is.
            for (int t = 0; t < maxTime; t++)
            {
                for (int s = 0; s < maxTime; s++)
                    RnnUtil.BatchStepHybrid(fw, x + (long)s * inSize * batch, ax != null ? ax + (long)s * inSize * batch : null, fb,
                        inSize, auxSize, fwUnits, batch, fwStep, p.Activation, (float*)fwH.Data, fo + (long)s * fwStep * batch);
                for (int s = maxTime - 1; s >= 0; s--)
                    RnnUtil.BatchStepHybrid(bw, bx + (long)s * inSize * batch, ax != null ? ax + (long)s * inSize * batch : null, bb,
                        inSize, auxSize, bwUnits, batch, bwStep, p.Activation, (float*)bwH.Data, bo + (long)s * bwStep * batch);
            }
        }
        else
        {
            for (int b = 0; b < batch; b++)
            {
                // Upstream offsets the batch-major aux input by input_size (not aux_input_size); kept as-is.
                for (int s = 0; s < maxTime; s++)
                    RnnUtil.BatchStepHybrid(fw, x + (long)b * inSize * maxTime + (long)s * inSize,
                        ax != null ? ax + (long)b * inSize * maxTime + (long)s * inSize : null, fb, inSize, auxSize, fwUnits, 1, fwStep,
                        p.Activation, (float*)fwH.Data + (long)b * fwUnits, fo + (long)b * fwStep * maxTime + (long)s * fwStep);
                for (int s = maxTime - 1; s >= 0; s--)
                    RnnUtil.BatchStepHybrid(bw, x + (long)b * inSize * maxTime + (long)s * inSize,
                        ax != null ? ax + (long)b * inSize * maxTime + (long)s * inSize : null, bb, inSize, auxSize, bwUnits, 1, bwStep,
                        p.Activation, (float*)bwH.Data + (long)b * bwUnits, bo + (long)b * bwStep * maxTime + (long)s * bwStep);
            }
        }
    }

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
    private sealed class OpData
    {
        public float[] Scratch = [];
        public RnnUtil.Hybrid? Hybrid;   // int8 weights_feature
        public float[]? FloatWeightsTime; // dequantized int8 weights_time (computed once, as upstream)
        public bool Integer;
        public int Scale1A, Scale1B, Scale2A, Scale2B;
        public int[] IntScratch = [], OutputTemp = [];
    }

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
            Ensure(input.Type is TfLiteType.Float32 or TfLiteType.Int8);
            var od = (OpData)n.UserData!;
            od.Integer = input.Type == TfLiteType.Int8;
            if (!od.Integer)
                Ensure(wf.Type is TfLiteType.Float32 or TfLiteType.Int8 && wt.Type is TfLiteType.Float32 or TfLiteType.Int8);
            od.Hybrid = null;
            od.FloatWeightsTime = null;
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
            var output = GetOutput(c, n, 0);
            if (od.Integer)
            {
                // Full-integer SVDF: int8 input / weights_feature, int16 weights_time / state, int32 bias.
                EnsureTypesEq(wf.Type, TfLiteType.Int8);
                EnsureTypesEq(wt.Type, TfLiteType.Int16);
                EnsureTypesEq(state.Type, TfLiteType.Int16);
                if (bias != null) EnsureTypesEq(bias.Type, TfLiteType.Int32);
                foreach (var t in new[] { input, wf, state, wt, output })
                    Ensure(t.Quantization.Type != TfLiteQuantizationType.NoQuantization);
                double s1 = (double)input.Quantization.Affine!.Scale[0] * wf.Quantization.Affine!.Scale[0] / state.Quantization.Affine!.Scale[0];
                double s2 = (double)state.Quantization.Affine!.Scale[0] * wt.Quantization.Affine!.Scale[0] / output.Quantization.Affine!.Scale[0];
                QuantizationUtil.QuantizeMultiplier(s1, out od.Scale1A, out od.Scale1B);
                QuantizationUtil.QuantizeMultiplier(s2, out od.Scale2A, out od.Scale2B);
                od.IntScratch = new int[batch * filters];
                od.OutputTemp = new int[batch * units];
            }
            return c.ResizeTensor(output, [batch, units]);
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
            if (d.Integer)
            {
                // Currently supports only ReLU (the activation is otherwise unused: outputs clamp to int8).
                EnsureEq((int)p.Activation, (int)TfLiteFusedActivation.Relu);
                EvalIntegerSvdf(p, input, wf, wt, bias, state, output, d);
                return TfLiteStatus.Ok;
            }
            if (d.Scratch.Length < batch * filters) d.Scratch = new float[batch * filters];
            if (wt.Type == TfLiteType.Int8 && d.FloatWeightsTime == null)
            {
                d.FloatWeightsTime = new float[wt.NumElements];
                for (int i = 0; i < d.FloatWeightsTime.Length; i++) d.FloatWeightsTime[i] = ((sbyte*)wt.Data)[i] * wt.Params.Scale;
            }
            if (wf.Type == TfLiteType.Int8) d.Hybrid ??= RnnUtil.Hybrid.For(wf, null, wf, p.AsymmetricQuantizeInputs);
            fixed (float* fwt = d.FloatWeightsTime)
            {
            float* st = (float*)state.Data, x = (float*)input.Data, w = (float*)wf.Data, t = wt.Type == TfLiteType.Int8 ? fwt : (float*)wt.Data;
            float* o = (float*)output.Data;
            long stateSize = (long)batch * memory * filters;
            // Shift the state left by one (the oldest activation drops out).
            Buffer.MemoryCopy(st + 1, st, (stateSize - 1) * 4, (stateSize - 1) * 4);
            fixed (float* scratch = d.Scratch)
            {
                // scratch = weights_feature · input; written to the newest state slot of each filter.
                if (d.Hybrid != null)
                {
                    // EvalHybridSVDF: quantize the input rows (if non-zero) and accumulate into a zeroed scratch.
                    new Span<float>(scratch, batch * filters).Clear();
                    if (!LstmEvalFloat.IsZeroVector(x, batch * inSize))
                        RnnUtil.QuantizedMatVec(d.Hybrid, d.Hybrid.Input, x, batch, inSize, filters, scratch);
                }
                else
                    // tensor_utils::MatrixBatchVectorMultiplyAccumulate (float; NEON_2_SSE on x86) into a zeroed scratch.
                    for (int b = 0; b < batch; b++)
                        for (int f = 0; f < filters; f++)
                            scratch[b * filters + f] = RnnUtil.NeonDot(w + (long)f * inSize, x + (long)b * inSize, inSize);
                for (int i = 0; i < batch * filters; i++) st[(long)i * memory + memory - 1] = scratch[i];
                // ApplyTimeWeightsBiasAndActivation
                // (BatchVectorBatchVectorDotProduct = VectorVectorDotProduct per filter, then ReductionSumVector: both the
                // NEON functions on x86.)
                for (int b = 0; b < batch; b++)
                    for (int f = 0; f < filters; f++)
                        scratch[b * filters + f] = RnnUtil.NeonDot(t + (long)f * memory, st + ((long)b * filters + f) * memory, memory);
                for (int i = 0; i < batch * units; i++) o[i] = RnnUtil.NeonSum(scratch + (long)i * rank, rank);
            }
            if (bias != null)
                for (int b = 0; b < batch; b++)
                    for (int u = 0; u < units; u++) o[b * units + u] += ((float*)bias.Data)[u];
            LstmEvalFloat.ApplyActivationToVector(o, batch * units, p.Activation, o);
            }
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>Port of reference_ops::EvalIntegerSVDF (tflite/kernels/internal/reference/svdf.h).</summary>
    private static void EvalIntegerSvdf(TfLiteSVDFParams p, TfLiteTensor input, TfLiteTensor wf, TfLiteTensor wt, TfLiteTensor? bias,
        TfLiteTensor state, TfLiteTensor output, OpData d)
    {
        int rank = p.Rank, batch = input.Dims[0], nInput = input.Dims[1], filters = wf.Dims[0];
        int units = filters / rank, memory = wt.Dims[1];
        int inZp = input.Quantization.Affine!.ZeroPoint[0], outZp = output.Quantization.Affine!.ZeroPoint[0];
        short* st = (short*)state.Data;
        long stateSize = (long)batch * memory * filters;
        Buffer.MemoryCopy(st + 1, st, (stateSize - 1) * 2, (stateSize - 1) * 2);
        sbyte* x = (sbyte*)input.Data, w = (sbyte*)wf.Data;
        // Feature matmul into the newest state slot of each filter.
        short* result = st + (memory - 1);
        for (int b = 0; b < batch; b++)
        {
            sbyte* m = w;
            for (int r = 0; r < filters; r++)
            {
                int dot = 0;
                sbyte* v = x + (long)b * nInput;
                for (int c = 0; c < nInput; c++) dot += *m++ * (*v++ - inZp);
                dot = QuantizationUtil.MultiplyByQuantizedMultiplier(dot, d.Scale1A, d.Scale1B);
                *result = (short)Math.Min(Math.Max((int)short.MinValue, dot), short.MaxValue);
                result += memory;
            }
        }
        short* t = (short*)wt.Data;
        fixed (int* scratch = d.IntScratch, temp = d.OutputTemp)
        {
            // Time: BatchVectorBatchVectorDotProduct per batch.
            for (int b = 0; b < batch; b++)
            {
                short* sb = st + (long)b * memory * filters;
                for (int f = 0; f < filters; f++)
                {
                    int sum = 0;
                    short* v1 = t + (long)f * memory, v2 = sb + (long)f * memory;
                    for (int i = 0; i < memory; i++) sum += v1[i] * v2[i];
                    scratch[b * filters + f] = sum;
                }
            }
            // Reduce, add bias, rescale.
            for (int i = 0; i < batch * units; i++)
            {
                int sum = 0;
                for (int r = 0; r < rank; r++) sum += scratch[i * rank + r];
                temp[i] = sum;
            }
            if (bias != null)
                for (int b = 0; b < batch; b++)
                    for (int u = 0; u < units; u++) temp[b * units + u] += ((int*)bias.Data)[u];
            sbyte* o = (sbyte*)output.Data;
            for (int i = 0; i < batch * units; i++)
            {
                int x2 = QuantizationUtil.MultiplyByQuantizedMultiplier(temp[i], d.Scale2A, d.Scale2B) + outZp;
                o[i] = (sbyte)Math.Min(Math.Max(-128, x2), 127);
            }
        }
    }
}
