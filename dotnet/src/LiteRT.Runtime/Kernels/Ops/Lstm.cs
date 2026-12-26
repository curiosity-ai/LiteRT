// Port of tflite/kernels/unidirectional_sequence_lstm.cc (float path) and the float parts of
// tflite/kernels/lstm_eval.cc / lstm_shared.h.
using System.Numerics.Tensors;
using System.Runtime.Intrinsics.X86;
using LiteRT.Runtime.Kernels.Internal;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

/// <summary>Tensor indices of the full LSTM kernel (lstm_shared.h).</summary>
internal static class LstmTensors
{
    public const int Input = 0;
    public const int InputToInputWeights = 1, InputToForgetWeights = 2, InputToCellWeights = 3, InputToOutputWeights = 4;
    public const int RecurrentToInputWeights = 5, RecurrentToForgetWeights = 6, RecurrentToCellWeights = 7, RecurrentToOutputWeights = 8;
    public const int CellToInputWeights = 9, CellToForgetWeights = 10, CellToOutputWeights = 11;
    public const int InputGateBias = 12, ForgetGateBias = 13, CellGateBias = 14, OutputGateBias = 15;
    public const int ProjectionWeights = 16, ProjectionBias = 17;
    public const int OutputState = 18, CellState = 19;
    public const int InputLayerNorm = 20, ForgetLayerNorm = 21, CellLayerNorm = 22, OutputLayerNorm = 23;
}

/// <summary>Port of the float functions of lstm_eval.cc.</summary>
internal static unsafe class LstmEvalFloat
{
    /// <summary>Packed (GEMM-ready) copy of a constant weight matrix, re-packed if its data changes.</summary>
    public sealed class Weights : IDisposable
    {
        public readonly PackedMatrix Packed = new();
        /// <summary>Exact mode: scratch of <see cref="EigenGemm"/>.</summary>
        public readonly EigenGemm.Workspace EigenScratch = new();
        public nint Source;
        public float* Raw; // diagonal (1-D) weights are used unpacked
        public bool Constant;

        public void Update(TfLiteTensor? t)
        {
            if (t == null) { Raw = null; return; }
            Raw = (float*)t.Data;
            Constant = IsConstantTensor(t);
            if (t.Dims.Length != 2) return;
            if (Source == (nint)t.Data && IsConstantTensor(t)) return;
            Packed.PackRowMajorNK((float*)t.Data, t.Dims[0], t.Dims[1], t.Dims[1]);
            Source = (nint)t.Data;
        }

        public void Dispose()
        {
            Packed.Dispose();
            EigenScratch.Dispose();
        }
    }

    /// <summary>
    /// lstm_eval.cc MatrixBatchVectorMultiplyAccumulate: output = W·vector + result. Exact mode evaluates
    /// optimized_ops::FullyConnected as upstream's x86 builds do (cpu_backend_gemm → Eigen: <see cref="EigenGemm"/>;
    /// one batch: the bias is <paramref name="result"/>, BiasAndClamp; more: the clamped product, then += result).
    /// </summary>
    public static void MatrixBatchVectorMultiplyAccumulate(Weights w, float* vector, float* result, float* output,
        int mRows, int mCols, int nBatch, CpuBackendContext ctx)
    {
        if (ctx.ExactRequantization)
        {
            EigenGemm.Run(w.Raw, vector, output, mRows, mCols, nBatch, w.EigenScratch, w.Constant, ctx);
            int total = mRows * nBatch;
            if (nBatch == 1)
                for (int i = 0; i < total; i++) output[i] = MathF.Max(MathF.Min(output[i] + result[i], float.MaxValue), float.MinValue);
            else
                for (int i = 0; i < total; i++) output[i] = MathF.Max(MathF.Min(output[i], float.MaxValue), float.MinValue) + result[i];
            return;
        }
        if (nBatch == 1)
        {
            Gemm.Run(1, mRows, mCols, vector, mCols, w.Packed, output, mRows, result, float.MinValue, float.MaxValue, ctx);
            return;
        }
        Gemm.Run(nBatch, mRows, mCols, vector, mCols, w.Packed, output, mRows, null, float.MinValue, float.MaxValue, ctx);
        int n = mRows * nBatch;
        TensorPrimitives.Add(new ReadOnlySpan<float>(output, n), new ReadOnlySpan<float>(result, n), new Span<float>(output, n));
    }

    private static void VectorBatchVectorAssign(float* vector, int vSize, int nBatch, float* batchVector)
    {
        var src = new ReadOnlySpan<float>(vector, vSize);
        for (int b = 0; b < nBatch; b++) src.CopyTo(new Span<float>(batchVector + (long)b * vSize, vSize));
    }

    private static void VectorBatchVectorCwiseProductAccumulate(float* vector, int vSize, float* batchVector, int nBatch, float* result)
    {
        for (int b = 0; b < nBatch; b++)
            for (int v = 0; v < vSize; v++)
                result[(long)b * vSize + v] += vector[v] * batchVector[(long)b * vSize + v];
    }

    /// <summary>PortableMeanStddevNormalization.</summary>
    internal static void MeanStddevNormalization(float* input, float* output, int vSize, int nBatch)
    {
        for (int b = 0; b < nBatch; b++)
        {
            float sum = 0;
            for (int i = 0; i < vSize; i++) sum += input[i];
            float mean = sum / vSize;
            float sumDiffSq = 0;
            for (int i = 0; i < vSize; i++)
            {
                float d = input[i] - mean;
                sumDiffSq += d * d;
            }
            float variance = sumDiffSq / vSize;
            float stddevInv = 1.0f / MathF.Sqrt(variance + 1e-8f);
            for (int i = 0; i < vSize; i++) output[i] = (input[i] - mean) * stddevInv;
            input += vSize;
            output += vSize;
        }
    }

    /// <summary>
    /// tensor_utils::ApplyActivationToVector (float). Tanh and sigmoid are Eigen's (ApplyTanhToVector /
    /// ApplySigmoidToVector map the vectors and assign <c>.tanh()</c> / <c>.logistic()</c>), as upstream's x86 builds
    /// compile them.
    /// </summary>
    public static void ApplyActivationToVector(float* vector, int vSize, TfLiteFusedActivation activation, float* result)
    {
        var src = new ReadOnlySpan<float>(vector, vSize);
        var dst = new Span<float>(result, vSize);
        switch (activation)
        {
            case TfLiteFusedActivation.None: return; // upstream leaves `result` untouched
            case TfLiteFusedActivation.Relu: TensorPrimitives.Max(src, 0f, dst); return;
            case TfLiteFusedActivation.ReluN1To1: TensorPrimitives.Clamp(src, -1f, 1f, dst); return;
            case TfLiteFusedActivation.Relu6: TensorPrimitives.Clamp(src, 0f, 6f, dst); return;
            case TfLiteFusedActivation.Tanh: EigenMath.TanhAssign(vector, result, vSize); return;
            case TfLiteFusedActivation.SignBit:
                for (int i = 0; i < vSize; i++) result[i] = float.IsNegative(vector[i]) ? 1f : 0f;
                return;
            case TfLiteFusedActivation.Sigmoid: EigenMath.LogisticAssign(vector, result, vSize); return;
        }
    }

    private static void CwiseClipping(float* v, int n, float clip) =>
        TensorPrimitives.Clamp(new ReadOnlySpan<float>(v, n), -clip, clip, new Span<float>(v, n));

    /// <summary>CalculateLstmGateFloat.</summary>
    private static void CalculateLstmGate(float* input, Weights inputToGate, float* auxInput, Weights? auxToGate,
        float* outputState, Weights recurrentToGate, float* cellState, float* cellToGate, float* layerNorm, float* gateBias,
        int nBatch, int nInput, int nAux, int nOutput, int nCell, TfLiteFusedActivation activation, float* gate,
        bool inputAllZeros, bool auxAllZeros, float* output, bool recurrentIsDiag, CpuBackendContext ctx)
    {
        bool usePeephole = cellToGate != null;
        bool useLayerNorm = layerNorm != null;
        int total = nCell * nBatch;
        if (useLayerNorm) new Span<float>(gate, total).Clear();
        else VectorBatchVectorAssign(gateBias, nCell, nBatch, gate);
        float* acc = gate;
        if (!inputAllZeros)
        {
            MatrixBatchVectorMultiplyAccumulate(inputToGate, input, acc, output, nCell, nInput, nBatch, ctx);
            { float* tmp = acc; acc = output; output = tmp; }
        }
        if (!auxAllZeros)
        {
            MatrixBatchVectorMultiplyAccumulate(auxToGate!, auxInput, acc, output, nCell, nAux, nBatch, ctx);
            { float* tmp = acc; acc = output; output = tmp; }
        }
        if (recurrentIsDiag)
        {
            VectorBatchVectorCwiseProductAccumulate(recurrentToGate.Raw, nCell, outputState, nBatch, acc);
            { float* tmp = acc; acc = output; output = tmp; }
        }
        else
        {
            MatrixBatchVectorMultiplyAccumulate(recurrentToGate, outputState, acc, output, nCell, nOutput, nBatch, ctx);
        }
        if (usePeephole) VectorBatchVectorCwiseProductAccumulate(cellToGate, nCell, cellState, nBatch, output);
        if (useLayerNorm)
        {
            MeanStddevNormalization(output, output, nCell, nBatch);
            for (int b = 0; b < nBatch; b++)
                for (int i = 0; i < nCell; i++)
                    output[(long)b * nCell + i] = layerNorm[i] * output[(long)b * nCell + i];
            for (int b = 0; b < nBatch; b++)
                for (int i = 0; i < nCell; i++)
                    output[(long)b * nCell + i] += gateBias[i];
        }
        ApplyActivationToVector(output, total, activation, gate);
    }

    /// <summary>UpdateLstmCellFloat.</summary>
    internal static void UpdateLstmCell(int nBatch, int nCell, float* cellState, float* inputGate, float* forgetGate,
        float* cellGate, bool useCifg, float clip)
    {
        int n = nBatch * nCell;
        var cs = new Span<float>(cellState, n);
        TensorPrimitives.Multiply(new ReadOnlySpan<float>(forgetGate, n), cs, cs);
        if (useCifg)
        {
            float* scratch = forgetGate;
            for (int i = 0; i < n; i++) scratch[i] = 1.0f - forgetGate[i];
            for (int i = 0; i < n; i++) cellState[i] += cellGate[i] * scratch[i];
        }
        else
        {
            for (int i = 0; i < n; i++) cellState[i] += cellGate[i] * inputGate[i];
        }
        if (clip > 0.0f) CwiseClipping(cellState, n, clip);
    }

    /// <summary>CalculateLstmOutputFloat.</summary>
    private static void CalculateLstmOutput(int nBatch, int nCell, int nOutput, float* cellState, float* outputGate,
        TfLiteFusedActivation activation, Weights? projection, float* projectionBias, float projClip, float* outputState,
        float* scratch, float* projectionBiasScratch, CpuBackendContext ctx)
    {
        int n = nBatch * nCell;
        ApplyActivationToVector(cellState, n, activation, scratch);
        TensorPrimitives.Multiply(new ReadOnlySpan<float>(outputGate, n), new ReadOnlySpan<float>(scratch, n), new Span<float>(scratch, n));
        if (projection != null)
        {
            if (projectionBias != null) VectorBatchVectorAssign(projectionBias, nOutput, nBatch, projectionBiasScratch);
            else new Span<float>(projectionBiasScratch, nBatch * nOutput).Clear();
            MatrixBatchVectorMultiplyAccumulate(projection, scratch, projectionBiasScratch, outputState, nOutput, nCell, nBatch, ctx);
            if (projClip > 0.0f) CwiseClipping(outputState, nBatch * nOutput, projClip);
        }
        else
        {
            new ReadOnlySpan<float>(scratch, nBatch * nOutput).CopyTo(new Span<float>(outputState, nBatch * nOutput));
        }
    }

    internal static bool IsZeroVector(float* v, int n)
    {
        for (int i = 0; i < n; i++) if (v[i] != 0) return false;
        return true;
    }

    /// <summary>All weights of one LSTM direction.</summary>
    public sealed class Cell : IDisposable
    {
        public readonly Weights InputToInput = new(), InputToForget = new(), InputToCell = new(), InputToOutput = new();
        public readonly Weights RecurrentToInput = new(), RecurrentToForget = new(), RecurrentToCell = new(), RecurrentToOutput = new();
        public readonly Weights AuxToInput = new(), AuxToForget = new(), AuxToCell = new(), AuxToOutput = new();
        public readonly Weights Projection = new();
        public float* CellToInput, CellToForget, CellToOutput;
        public float* InputLn, ForgetLn, CellLn, OutputLn;
        public float* InputBias, ForgetBias, CellBias, OutputBias, ProjectionBias;
        public bool UseCifg, HasAux, HasProjection;
        public bool InDiag, FDiag, CDiag, ODiag;

        public void Dispose()
        {
            foreach (var w in new[] { InputToInput, InputToForget, InputToCell, InputToOutput, RecurrentToInput, RecurrentToForget,
                         RecurrentToCell, RecurrentToOutput, AuxToInput, AuxToForget, AuxToCell, AuxToOutput, Projection })
                w.Dispose();
        }
    }

    /// <summary>LstmStepFloat.</summary>
    public static void Step(Cell w, float* input, float* auxInput, TfLiteFusedActivation activation, float cellClip, float projClip,
        int nBatch, int nCell, int nInput, int nAux, int nOutput, int outputBatchLeadingDim,
        float* outputState, float* cellState, float* scratch0, float* scratch1, float* scratch2, float* scratch3, float* scratch4,
        float* output, CpuBackendContext ctx)
    {
        float* inputGate = scratch0, forgetGate = scratch1, cellGate = scratch2, outputGate = scratch3, acc = scratch4;
        bool inZero = IsZeroVector(input, nBatch * nInput);
        bool auxZero = auxInput == null || IsZeroVector(auxInput, nBatch * nAux);
        if (!w.UseCifg)
            CalculateLstmGate(input, w.InputToInput, auxInput, w.AuxToInput, outputState, w.RecurrentToInput, cellState,
                w.CellToInput, w.InputLn, w.InputBias, nBatch, nInput, nAux, nOutput, nCell, TfLiteFusedActivation.Sigmoid,
                inputGate, inZero, auxZero, acc, w.InDiag, ctx);
        CalculateLstmGate(input, w.InputToForget, auxInput, w.AuxToForget, outputState, w.RecurrentToForget, cellState,
            w.CellToForget, w.ForgetLn, w.ForgetBias, nBatch, nInput, nAux, nOutput, nCell, TfLiteFusedActivation.Sigmoid,
            forgetGate, inZero, auxZero, acc, w.FDiag, ctx);
        CalculateLstmGate(input, w.InputToCell, auxInput, w.AuxToCell, outputState, w.RecurrentToCell, null, null,
            w.CellLn, w.CellBias, nBatch, nInput, nAux, nOutput, nCell, activation, cellGate, inZero, auxZero, acc, w.CDiag, ctx);
        UpdateLstmCell(nBatch, nCell, cellState, inputGate, forgetGate, cellGate, w.UseCifg, cellClip);
        CalculateLstmGate(input, w.InputToOutput, auxInput, w.AuxToOutput, outputState, w.RecurrentToOutput, cellState,
            w.CellToOutput, w.OutputLn, w.OutputBias, nBatch, nInput, nAux, nOutput, nCell, TfLiteFusedActivation.Sigmoid,
            outputGate, inZero, auxZero, acc, w.ODiag, ctx);
        CalculateLstmOutput(nBatch, nCell, nOutput, cellState, outputGate, activation, w.HasProjection ? w.Projection : null,
            w.ProjectionBias, projClip, outputState, cellGate, acc, ctx);
        for (int b = 0; b < nBatch; b++)
            new ReadOnlySpan<float>(outputState + (long)b * nOutput, nOutput)
                .CopyTo(new Span<float>(output + (long)b * outputBatchLeadingDim, nOutput));
    }

    /// <summary>EvalFloat: runs the whole sequence.</summary>
    public static void Eval(Cell w, TfLiteTensor input, TfLiteTensor? auxInput, TfLiteFusedActivation activation, float cellClip,
        float projClip, bool forwardSequence, bool timeMajor, int outputOffset, TfLiteTensor scratchBuffer,
        TfLiteTensor outputStateT, TfLiteTensor cellStateT, TfLiteTensor outputT, int nCell, int nOutput, CpuBackendContext ctx)
    {
        Ensure(input.Dims.Length is >= 2 and <= 3);
        int maxTime, nBatch;
        if (input.Dims.Length == 3)
        {
            maxTime = timeMajor ? input.Dims[0] : input.Dims[1];
            nBatch = timeMajor ? input.Dims[1] : input.Dims[0];
        }
        else { maxTime = 1; nBatch = input.Dims[0]; }
        int nInput = input.Dims[^1];
        int nAux = auxInput != null ? auxInput.Dims[^1] : 0;
        float* sb = (float*)scratchBuffer.Data;
        float* inputGate = null, cellGate, forgetGate, outputGate, acc;
        long nb = (long)nCell * nBatch;
        if (w.UseCifg) { cellGate = sb; forgetGate = sb + nb; outputGate = sb + 2 * nb; acc = sb + 3 * nb; }
        else { inputGate = sb; cellGate = sb + nb; forgetGate = sb + 2 * nb; outputGate = sb + 3 * nb; acc = sb + 4 * nb; }
        int outLead = outputT.Dims[^1];
        float* inp = (float*)input.Data;
        float* aux = auxInput != null ? (float*)auxInput.Data : null;
        float* outp = (float*)outputT.Data;
        float* os = (float*)outputStateT.Data, cs = (float*)cellStateT.Data;
        if (timeMajor)
        {
            long inStep = (long)nBatch * nInput, auxStep = (long)nBatch * nAux, outStep = (long)nBatch * outLead;
            for (int t = 0; t < maxTime; t++)
            {
                int tr = forwardSequence ? t : maxTime - t - 1;
                Step(w, inp + tr * inStep, aux != null ? aux + tr * auxStep : null, activation, cellClip, projClip, nBatch, nCell,
                    nInput, nAux, nOutput, outLead, os, cs, inputGate, forgetGate, cellGate, outputGate, acc,
                    outp + tr * outStep + outputOffset, ctx);
            }
        }
        else
        {
            for (int b = 0; b < nBatch; b++)
                for (int t = 0; t < maxTime; t++)
                {
                    int tr = forwardSequence ? t : maxTime - t - 1;
                    long off = (long)b * maxTime + tr;
                    Step(w, inp + off * nInput, aux != null ? aux + off * nAux : null, activation, cellClip, projClip, 1, nCell,
                        nInput, nAux, nOutput, outLead, os + (long)b * outLead, cs + (long)b * nCell,
                        inputGate != null ? inputGate + (long)b * nCell : null, forgetGate + (long)b * nCell,
                        cellGate + (long)b * nCell, outputGate + (long)b * nCell, acc, outp + off * outLead + outputOffset, ctx);
                }
        }
    }
}

/// <summary>Port of unidirectional_sequence_lstm.cc (float; hybrid and integer variants are not yet ported).</summary>
public static unsafe class UnidirectionalSequenceLstmKernel
{
    private sealed class OpData : IDisposable
    {
        public int ScratchIndex = -1;
        public bool UseLayerNorm, Hybrid, Integer;
        public LstmEvalHybrid.Cell? HybridCell;
        public LstmInteger.Params? IntegerParams;
        public LstmInteger8x8_8.Params? Integer8Params;
        public readonly LstmEvalFloat.Cell Cell = new();
        public readonly EigenGemm.Workspace BasicScratch = new();
        public void Dispose()
        {
            Cell.Dispose();
            BasicScratch.Dispose();
        }
    }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new OpData(),
        Free = (c, d) => (d as OpData)?.Dispose(),
        Prepare = Prepare,
        Invoke = Eval,
    };

    private static TfLiteStatus Prepare(TfLiteContext c, TfLiteNode n)
    {
        var d = (OpData)n.UserData!;
        var p = (TfLiteUnidirectionalSequenceLSTMParams)n.BuiltinData!;
        if (p.BasicKernel) return LstmBasic.Prepare(c, n);
        if (n.Inputs.Length == 24) d.UseLayerNorm = GetOptionalInputTensor(c, n, LstmTensors.ForgetLayerNorm) != null;
        else if (n.Inputs.Length == 20) d.UseLayerNorm = false;
        else Fail($"The LSTM Full kernel expects 20 or 24 inputs. Got {n.Inputs.Length} inputs");
        EnsureEq(n.Outputs.Length, 1);
        var input = GetInput(c, n, LstmTensors.Input);
        Ensure(input.Dims.Length > 1);
        var i2o = GetInput(c, n, LstmTensors.InputToOutputWeights);
        d.Integer = input.Type == TfLiteType.Int8;
        if (d.Integer)
        {
            // Full-integer LSTM: 5 intermediates select the 8x8 -> 16 kernel; the LSTM op (lstm.cc) also has
            // the 8x8 -> 8 variant with 12 intermediates.
            if (p.IsLstmOp) Ensure(n.Intermediates.Length is 5 or 12);
            else Ensure(n.Intermediates.Length == 5);
            EnsureTypesEq(i2o.Type, TfLiteType.Int8);
        }
        else
            EnsureMsg(input.Type == TfLiteType.Float32 && i2o.Type is TfLiteType.Float32 or TfLiteType.Int8,
                $"LSTM with {input.Type.GetName()} input is not supported.");
        d.Hybrid = !d.Integer && i2o.Type == TfLiteType.Int8;
        d.HybridCell = null;
        // lstm.cc (LSTM op) takes one time step [batch, input]; the sequence op takes rank-3 input.
        if (p.IsLstmOp) EnsureEq(input.Dims.Length, 2);
        else EnsureEq(input.Dims.Length, 3);
        int nBatch = input.Dims.Length == 2 ? input.Dims[0] : p.TimeMajor ? input.Dims[1] : input.Dims[0];
        int nInput = input.Dims[^1];
        EnsureEq(i2o.Dims.Length, 2);
        int nCell = i2o.Dims[0];
        EnsureEq(i2o.Dims[1], nInput);
        var r2o = GetInput(c, n, LstmTensors.RecurrentToOutputWeights);
        bool r2oDiag = r2o.Dims.Length == 1;
        if (!r2oDiag) EnsureEq(r2o.Dims.Length, 2);
        EnsureEq(r2o.Dims[0], nCell);
        int nOutput = r2oDiag ? r2o.Dims[0] : r2o.Dims[1];
        CheckInputTensorDimensions(c, n, nInput, nOutput, nCell, d.UseLayerNorm);

        var output = GetOutput(c, n, 0);
        var os = GetInput(c, n, LstmTensors.OutputState);
        var cs = GetInput(c, n, LstmTensors.CellState);
        Ensure(os.IsVariable && cs.IsVariable);
        EnsureEq(os.NumElements, (long)nBatch * nOutput);
        EnsureEq(cs.NumElements, (long)nBatch * nCell);
        var outShape = CopyDims(input);
        outShape[^1] = nOutput;
        if (!d.Integer) output.Type = TfLiteType.Float32;
        var s = c.ResizeTensor(output, outShape);
        if (s != TfLiteStatus.Ok) return s;
        if (d.Integer)
        {
            d.IntegerParams = null;
            d.Integer8Params = null;
            if (n.Intermediates.Length == 12) d.Integer8Params = LstmInteger8x8_8.Populate(c, n, p.CellClip, p.ProjClip, nBatch, nCell);
            else d.IntegerParams = LstmInteger.Populate(c, n, d.UseLayerNorm, p.CellClip, p.ProjClip);
            return TfLiteStatus.Ok;
        }

        if (d.ScratchIndex < 0) c.AddTensors(1, out d.ScratchIndex);
        n.Temporaries = [d.ScratchIndex];
        var scratch = c.GetTensor(d.ScratchIndex);
        scratch.Type = input.Type;
        scratch.AllocationType = TfLiteAllocationType.ArenaRw;
        bool useCifg = GetOptionalInputTensor(c, n, LstmTensors.InputToInputWeights) == null;
        return c.ResizeTensor(scratch, [nBatch, nCell * (useCifg ? 4 : 5) + 16]);
    }

    /// <summary>CheckInputTensorDimensions (float subset).</summary>
    private static void CheckInputTensorDimensions(TfLiteContext c, TfLiteNode n, int nInput, int nOutput, int nCell, bool useLayerNorm)
    {
        var p = (TfLiteUnidirectionalSequenceLSTMParams)n.BuiltinData!;
        Ensure(p.CellClip >= 0);
        Ensure(p.ProjClip >= 0);
        void CheckWeights(int idx, int cols, bool optional)
        {
            var t = optional ? GetOptionalInputTensor(c, n, idx) : GetInput(c, n, idx);
            if (t == null) return;
            if (t.Dims.Length == 1) { EnsureEq(t.Dims[0], nCell); return; }
            EnsureEq(t.Dims.Length, 2);
            EnsureEq(t.Dims[0], nCell);
            EnsureEq(t.Dims[1], cols);
        }
        CheckWeights(LstmTensors.InputToInputWeights, nInput, true);
        CheckWeights(LstmTensors.InputToForgetWeights, nInput, false);
        CheckWeights(LstmTensors.InputToCellWeights, nInput, false);
        CheckWeights(LstmTensors.RecurrentToInputWeights, nOutput, true);
        CheckWeights(LstmTensors.RecurrentToForgetWeights, nOutput, false);
        CheckWeights(LstmTensors.RecurrentToCellWeights, nOutput, false);
        var i2i = GetOptionalInputTensor(c, n, LstmTensors.InputToInputWeights);
        var r2i = GetOptionalInputTensor(c, n, LstmTensors.RecurrentToInputWeights);
        EnsureMsg((i2i == null) == (r2i == null), "input-to-input and recurrent-to-input weights must both be present or absent");
        bool useCifg = i2i == null;
        foreach (int idx in new[] { LstmTensors.CellToInputWeights, LstmTensors.CellToForgetWeights, LstmTensors.CellToOutputWeights })
        {
            var t = GetOptionalInputTensor(c, n, idx);
            if (t != null) { EnsureEq(t.Dims.Length, 1); EnsureEq(t.Dims[0], nCell); }
        }
        var c2i = GetOptionalInputTensor(c, n, LstmTensors.CellToInputWeights);
        var c2f = GetOptionalInputTensor(c, n, LstmTensors.CellToForgetWeights);
        var c2o = GetOptionalInputTensor(c, n, LstmTensors.CellToOutputWeights);
        bool peepholeOk = ((c2i != null || useCifg) && c2f != null && c2o != null) || (c2i == null && c2f == null && c2o == null);
        Ensure(peepholeOk);
        var ib = GetOptionalInputTensor(c, n, LstmTensors.InputGateBias);
        if (useCifg) Ensure(ib == null);
        else { Ensure(ib != null); EnsureEq(ib!.Dims[0], nCell); }
        foreach (int idx in new[] { LstmTensors.ForgetGateBias, LstmTensors.CellGateBias, LstmTensors.OutputGateBias })
        {
            var t = GetInput(c, n, idx);
            EnsureEq(t.Dims.Length, 1);
            EnsureEq(t.Dims[0], nCell);
        }
        var proj = GetOptionalInputTensor(c, n, LstmTensors.ProjectionWeights);
        if (proj != null)
        {
            EnsureEq(proj.Dims.Length, 2);
            EnsureEq(proj.Dims[0], nOutput);
            EnsureEq(proj.Dims[1], nCell);
        }
        var projBias = GetOptionalInputTensor(c, n, LstmTensors.ProjectionBias);
        if (projBias != null) { EnsureEq(projBias.Dims.Length, 1); EnsureEq(projBias.Dims[0], nOutput); }
        Ensure(proj != null || projBias == null);
        if (useLayerNorm)
        {
            var iln = GetOptionalInputTensor(c, n, LstmTensors.InputLayerNorm);
            if (useCifg) Ensure(iln == null);
            else { Ensure(iln != null); EnsureEq(iln!.Dims[0], nCell); }
            foreach (int idx in new[] { LstmTensors.ForgetLayerNorm, LstmTensors.CellLayerNorm, LstmTensors.OutputLayerNorm })
            {
                var t = GetInput(c, n, idx);
                EnsureEq(t.Dims.Length, 1);
                EnsureEq(t.Dims[0], nCell);
            }
        }
    }

    private static float* Ptr(TfLiteTensor? t) => t == null ? null : (float*)t.Data;

    private static TfLiteStatus Eval(TfLiteContext c, TfLiteNode n)
    {
        var d = (OpData)n.UserData!;
        var p = (TfLiteUnidirectionalSequenceLSTMParams)n.BuiltinData!;
        if (p.BasicKernel) return LstmBasic.Eval(c, n, d.BasicScratch);
        if (d.Hybrid) return EvalHybrid(c, n, d, p);
        if (d.Integer) return EvalInteger(c, n, d, p);
        var w = d.Cell;
        TfLiteTensor? Opt(int i) => GetOptionalInputTensor(c, n, i);
        var i2i = Opt(LstmTensors.InputToInputWeights);
        w.UseCifg = i2i == null;
        w.InputToInput.Update(i2i);
        w.InputToForget.Update(GetInput(c, n, LstmTensors.InputToForgetWeights));
        w.InputToCell.Update(GetInput(c, n, LstmTensors.InputToCellWeights));
        var i2o = GetInput(c, n, LstmTensors.InputToOutputWeights);
        w.InputToOutput.Update(i2o);
        var r2i = Opt(LstmTensors.RecurrentToInputWeights);
        var r2f = GetInput(c, n, LstmTensors.RecurrentToForgetWeights);
        var r2c = GetInput(c, n, LstmTensors.RecurrentToCellWeights);
        var r2o = GetInput(c, n, LstmTensors.RecurrentToOutputWeights);
        w.RecurrentToInput.Update(r2i); w.RecurrentToForget.Update(r2f); w.RecurrentToCell.Update(r2c); w.RecurrentToOutput.Update(r2o);
        // Port note: upstream marks recurrent weights diagonal via `diagonal_recurrent_tensors`; the
        // shape (1-D) decides here, which is equivalent for valid models.
        w.InDiag = r2i != null && r2i.Dims.Length == 1;
        w.FDiag = r2f.Dims.Length == 1; w.CDiag = r2c.Dims.Length == 1; w.ODiag = r2o.Dims.Length == 1;
        w.CellToInput = Ptr(Opt(LstmTensors.CellToInputWeights));
        w.CellToForget = Ptr(Opt(LstmTensors.CellToForgetWeights));
        w.CellToOutput = Ptr(Opt(LstmTensors.CellToOutputWeights));
        if (d.UseLayerNorm)
        {
            w.InputLn = Ptr(Opt(LstmTensors.InputLayerNorm)); w.ForgetLn = Ptr(Opt(LstmTensors.ForgetLayerNorm));
            w.CellLn = Ptr(Opt(LstmTensors.CellLayerNorm)); w.OutputLn = Ptr(Opt(LstmTensors.OutputLayerNorm));
        }
        else w.InputLn = w.ForgetLn = w.CellLn = w.OutputLn = null;
        w.InputBias = Ptr(Opt(LstmTensors.InputGateBias));
        w.ForgetBias = Ptr(GetInput(c, n, LstmTensors.ForgetGateBias));
        w.CellBias = Ptr(GetInput(c, n, LstmTensors.CellGateBias));
        w.OutputBias = Ptr(GetInput(c, n, LstmTensors.OutputGateBias));
        var proj = Opt(LstmTensors.ProjectionWeights);
        w.HasProjection = proj != null;
        w.Projection.Update(proj);
        w.ProjectionBias = Ptr(Opt(LstmTensors.ProjectionBias));
        w.HasAux = false;

        var input = GetInput(c, n, LstmTensors.Input);
        var os = GetInput(c, n, LstmTensors.OutputState);
        var cs = GetInput(c, n, LstmTensors.CellState);
        var output = GetOutput(c, n, 0);
        int nCell = i2o.Dims[0];
        int nOutput = w.ODiag ? r2o.Dims[0] : r2o.Dims[1];
        LstmEvalFloat.Eval(w, input, null, p.Activation, p.CellClip, p.ProjClip, forwardSequence: true, p.TimeMajor, 0,
            c.GetTensor(d.ScratchIndex), os, cs, output, nCell, nOutput, c.CpuBackendContext);
        return TfLiteStatus.Ok;
    }

    private static TfLiteStatus EvalInteger(TfLiteContext c, TfLiteNode n, OpData d, TfLiteUnidirectionalSequenceLSTMParams p)
    {
        TfLiteTensor? Opt(int i) => GetOptionalInputTensor(c, n, i);
        sbyte* S8(TfLiteTensor? t) => t == null ? null : (sbyte*)t.Data;
        short* S16(TfLiteTensor? t) => t == null ? null : (short*)t.Data;
        int* S32(TfLiteTensor? t) => t == null ? null : (int*)t.Data;
        bool ln = n.Inputs.Length == 24;
        var w = new LstmInteger.Weights
        {
            I2i = S8(Opt(LstmTensors.InputToInputWeights)), I2f = S8(Opt(LstmTensors.InputToForgetWeights)),
            I2c = S8(Opt(LstmTensors.InputToCellWeights)), I2o = S8(Opt(LstmTensors.InputToOutputWeights)),
            R2i = S8(Opt(LstmTensors.RecurrentToInputWeights)), R2f = S8(Opt(LstmTensors.RecurrentToForgetWeights)),
            R2c = S8(Opt(LstmTensors.RecurrentToCellWeights)), R2o = S8(Opt(LstmTensors.RecurrentToOutputWeights)),
            C2i = S16(Opt(LstmTensors.CellToInputWeights)), C2f = S16(Opt(LstmTensors.CellToForgetWeights)),
            C2o = S16(Opt(LstmTensors.CellToOutputWeights)),
            LnI = ln ? S16(Opt(LstmTensors.InputLayerNorm)) : null, LnF = ln ? S16(Opt(LstmTensors.ForgetLayerNorm)) : null,
            LnC = ln ? S16(Opt(LstmTensors.CellLayerNorm)) : null, LnO = ln ? S16(Opt(LstmTensors.OutputLayerNorm)) : null,
            BiasI = S32(Opt(LstmTensors.InputGateBias)), BiasF = S32(Opt(LstmTensors.ForgetGateBias)),
            BiasC = S32(Opt(LstmTensors.CellGateBias)), BiasO = S32(Opt(LstmTensors.OutputGateBias)),
            Proj = S8(Opt(LstmTensors.ProjectionWeights)),
        };
        var i2o = GetInput(c, n, LstmTensors.InputToOutputWeights);
        var r2o = GetInput(c, n, LstmTensors.RecurrentToOutputWeights);
        if (d.Integer8Params != null)
        {
            var w8 = new LstmInteger8x8_8.Weights
            {
                I2f = w.I2f, I2c = w.I2c, I2o = w.I2o, R2f = w.R2f, R2c = w.R2c, R2o = w.R2o, Proj = w.Proj,
                LnF = w.LnF, LnC = w.LnC, LnO = w.LnO, BiasF = w.BiasF, BiasC = w.BiasC, BiasO = w.BiasO,
                ProjBias = S32(Opt(LstmTensors.ProjectionBias)),
            };
            LstmInteger8x8_8.Eval(d.Integer8Params, w8, GetInput(c, n, LstmTensors.Input), GetInput(c, n, LstmTensors.OutputState),
                GetInput(c, n, LstmTensors.CellState), GetOutput(c, n, 0), i2o.Dims[0], r2o.Dims[1]);
            return TfLiteStatus.Ok;
        }
        // The LSTM op (one time step) runs time-major, as upstream.
        LstmInteger.Eval(d.IntegerParams!, w, GetInput(c, n, LstmTensors.Input), p.TimeMajor || p.IsLstmOp,
            GetInput(c, n, LstmTensors.OutputState), GetInput(c, n, LstmTensors.CellState), GetOutput(c, n, 0), i2o.Dims[0], r2o.Dims[1]);
        return TfLiteStatus.Ok;
    }

    private static TfLiteStatus EvalHybrid(TfLiteContext c, TfLiteNode n, OpData d, TfLiteUnidirectionalSequenceLSTMParams p)
    {
        TfLiteTensor? Opt(int i) => GetOptionalInputTensor(c, n, i);
        var h = d.HybridCell;
        if (h == null)
        {
            // Constant int8 weights: row sums are computed once (compute_row_sums in upstream's OpData).
            h = new LstmEvalHybrid.Cell { Asymmetric = p.AsymmetricQuantizeInputs };
            var i2i = Opt(LstmTensors.InputToInputWeights);
            h.UseCifg = i2i == null;
            h.InputToInput = LstmEvalHybrid.Make(i2i);
            h.InputToForget = LstmEvalHybrid.Make(GetInput(c, n, LstmTensors.InputToForgetWeights));
            h.InputToCell = LstmEvalHybrid.Make(GetInput(c, n, LstmTensors.InputToCellWeights));
            h.InputToOutput = LstmEvalHybrid.Make(GetInput(c, n, LstmTensors.InputToOutputWeights));
            float* Diag(TfLiteTensor? t) => t != null && t.Dims.Length == 1 ? (float*)t.Data : null;
            var r2i = Opt(LstmTensors.RecurrentToInputWeights);
            var r2f = GetInput(c, n, LstmTensors.RecurrentToForgetWeights);
            var r2c = GetInput(c, n, LstmTensors.RecurrentToCellWeights);
            var r2o = GetInput(c, n, LstmTensors.RecurrentToOutputWeights);
            h.RecurrentToInputDiag = Diag(r2i); h.RecurrentToForgetDiag = Diag(r2f);
            h.RecurrentToCellDiag = Diag(r2c); h.RecurrentToOutputDiag = Diag(r2o);
            if (h.RecurrentToInputDiag == null) h.RecurrentToInput = LstmEvalHybrid.Make(r2i);
            if (h.RecurrentToForgetDiag == null) h.RecurrentToForget = LstmEvalHybrid.Make(r2f);
            if (h.RecurrentToCellDiag == null) h.RecurrentToCell = LstmEvalHybrid.Make(r2c);
            if (h.RecurrentToOutputDiag == null) h.RecurrentToOutput = LstmEvalHybrid.Make(r2o);
            h.CellToInput = LstmEvalHybrid.Make(Opt(LstmTensors.CellToInputWeights));
            h.CellToForget = LstmEvalHybrid.Make(Opt(LstmTensors.CellToForgetWeights));
            h.CellToOutput = LstmEvalHybrid.Make(Opt(LstmTensors.CellToOutputWeights));
            h.Projection = LstmEvalHybrid.Make(Opt(LstmTensors.ProjectionWeights));
            d.HybridCell = h;
        }
        if (d.UseLayerNorm)
        {
            h.InputLn = Ptr(Opt(LstmTensors.InputLayerNorm)); h.ForgetLn = Ptr(Opt(LstmTensors.ForgetLayerNorm));
            h.CellLn = Ptr(Opt(LstmTensors.CellLayerNorm)); h.OutputLn = Ptr(Opt(LstmTensors.OutputLayerNorm));
        }
        h.InputBias = Ptr(Opt(LstmTensors.InputGateBias));
        h.ForgetBias = Ptr(GetInput(c, n, LstmTensors.ForgetGateBias));
        h.CellBias = Ptr(GetInput(c, n, LstmTensors.CellGateBias));
        h.OutputBias = Ptr(GetInput(c, n, LstmTensors.OutputGateBias));
        h.ProjectionBias = Ptr(Opt(LstmTensors.ProjectionBias));
        var r2oT = GetInput(c, n, LstmTensors.RecurrentToOutputWeights);
        int nCell = GetInput(c, n, LstmTensors.InputToOutputWeights).Dims[0];
        int nOutput = r2oT.Dims.Length == 1 ? r2oT.Dims[0] : r2oT.Dims[1];
        LstmEvalHybrid.Eval(h, GetInput(c, n, LstmTensors.Input), null, p.Activation, p.CellClip, p.ProjClip, p.TimeMajor, true, 0,
            GetInput(c, n, LstmTensors.OutputState), GetInput(c, n, LstmTensors.CellState), GetOutput(c, n, 0), nCell, nOutput);
        return TfLiteStatus.Ok;
    }
}

/// <summary>Port of bidirectional_sequence_lstm.cc (float; no layer norm, as upstream).</summary>
public static unsafe class BidirectionalSequenceLstmKernel
{
    private const int FwBase = 0, BwBase = 17; // weight index = base + LstmTensors.* (1..17)
    private const int FwOutputState = 35, FwCellState = 36, BwOutputState = 37, BwCellState = 38;
    private const int AuxInput = 39, FwAux = 40, BwAux = 44;

    private sealed class OpData : IDisposable
    {
        public int FwScratch = -1, BwScratch = -1;
        public readonly LstmEvalFloat.Cell Fw = new(), Bw = new();
        public bool Hybrid;
        public LstmEvalHybrid.Cell? HybridFw, HybridBw;
        public void Dispose() { Fw.Dispose(); Bw.Dispose(); }
    }

    /// <summary>One direction's int8 weights for lstm_eval::EvalHybrid (row sums computed once).</summary>
    private static LstmEvalHybrid.Cell LoadHybrid(TfLiteContext c, TfLiteNode n, int bas, int auxBase, bool useAux, bool asym)
    {
        TfLiteTensor? Opt(int i) => GetOptionalInputTensor(c, n, bas + i);
        var h = new LstmEvalHybrid.Cell { Asymmetric = asym };
        var i2i = Opt(LstmTensors.InputToInputWeights);
        h.UseCifg = i2i == null;
        h.InputToInput = LstmEvalHybrid.Make(i2i);
        h.InputToForget = LstmEvalHybrid.Make(GetInput(c, n, bas + LstmTensors.InputToForgetWeights));
        h.InputToCell = LstmEvalHybrid.Make(GetInput(c, n, bas + LstmTensors.InputToCellWeights));
        h.InputToOutput = LstmEvalHybrid.Make(GetInput(c, n, bas + LstmTensors.InputToOutputWeights));
        h.RecurrentToInput = LstmEvalHybrid.Make(Opt(LstmTensors.RecurrentToInputWeights));
        h.RecurrentToForget = LstmEvalHybrid.Make(GetInput(c, n, bas + LstmTensors.RecurrentToForgetWeights));
        h.RecurrentToCell = LstmEvalHybrid.Make(GetInput(c, n, bas + LstmTensors.RecurrentToCellWeights));
        h.RecurrentToOutput = LstmEvalHybrid.Make(GetInput(c, n, bas + LstmTensors.RecurrentToOutputWeights));
        h.CellToInput = LstmEvalHybrid.Make(Opt(LstmTensors.CellToInputWeights));
        h.CellToForget = LstmEvalHybrid.Make(Opt(LstmTensors.CellToForgetWeights));
        h.CellToOutput = LstmEvalHybrid.Make(Opt(LstmTensors.CellToOutputWeights));
        h.Projection = LstmEvalHybrid.Make(Opt(LstmTensors.ProjectionWeights));
        if (useAux)
        {
            h.AuxToInput = LstmEvalHybrid.Make(GetOptionalInputTensor(c, n, auxBase));
            h.AuxToForget = LstmEvalHybrid.Make(GetInput(c, n, auxBase + 1));
            h.AuxToCell = LstmEvalHybrid.Make(GetInput(c, n, auxBase + 2));
            h.AuxToOutput = LstmEvalHybrid.Make(GetInput(c, n, auxBase + 3));
        }
        h.InputBias = Ptr(Opt(LstmTensors.InputGateBias));
        h.ForgetBias = Ptr(GetInput(c, n, bas + LstmTensors.ForgetGateBias));
        h.CellBias = Ptr(GetInput(c, n, bas + LstmTensors.CellGateBias));
        h.OutputBias = Ptr(GetInput(c, n, bas + LstmTensors.OutputGateBias));
        h.ProjectionBias = Ptr(Opt(LstmTensors.ProjectionBias));
        return h;
    }

    private static float* Ptr(TfLiteTensor? t) => t == null ? null : (float*)t.Data;

    /// <summary>Loads one direction's weights; returns (nCell, nOutput).</summary>
    private static (int, int) Load(TfLiteContext c, TfLiteNode n, LstmEvalFloat.Cell w, int bas, int auxBase, bool useAux)
    {
        TfLiteTensor? Opt(int i) => GetOptionalInputTensor(c, n, bas + i);
        var i2i = Opt(LstmTensors.InputToInputWeights);
        w.UseCifg = i2i == null;
        w.InputToInput.Update(i2i);
        w.InputToForget.Update(GetInput(c, n, bas + LstmTensors.InputToForgetWeights));
        w.InputToCell.Update(GetInput(c, n, bas + LstmTensors.InputToCellWeights));
        var i2o = GetInput(c, n, bas + LstmTensors.InputToOutputWeights);
        w.InputToOutput.Update(i2o);
        w.RecurrentToInput.Update(Opt(LstmTensors.RecurrentToInputWeights));
        w.RecurrentToForget.Update(GetInput(c, n, bas + LstmTensors.RecurrentToForgetWeights));
        w.RecurrentToCell.Update(GetInput(c, n, bas + LstmTensors.RecurrentToCellWeights));
        var r2o = GetInput(c, n, bas + LstmTensors.RecurrentToOutputWeights);
        w.RecurrentToOutput.Update(r2o);
        w.InDiag = w.FDiag = w.CDiag = w.ODiag = false;
        w.CellToInput = Ptr(Opt(LstmTensors.CellToInputWeights));
        w.CellToForget = Ptr(Opt(LstmTensors.CellToForgetWeights));
        w.CellToOutput = Ptr(Opt(LstmTensors.CellToOutputWeights));
        w.InputLn = w.ForgetLn = w.CellLn = w.OutputLn = null;
        w.InputBias = Ptr(Opt(LstmTensors.InputGateBias));
        w.ForgetBias = Ptr(GetInput(c, n, bas + LstmTensors.ForgetGateBias));
        w.CellBias = Ptr(GetInput(c, n, bas + LstmTensors.CellGateBias));
        w.OutputBias = Ptr(GetInput(c, n, bas + LstmTensors.OutputGateBias));
        var proj = Opt(LstmTensors.ProjectionWeights);
        w.HasProjection = proj != null;
        w.Projection.Update(proj);
        w.ProjectionBias = Ptr(Opt(LstmTensors.ProjectionBias));
        w.HasAux = useAux;
        if (useAux)
        {
            w.AuxToInput.Update(GetOptionalInputTensor(c, n, auxBase));
            w.AuxToForget.Update(GetInput(c, n, auxBase + 1));
            w.AuxToCell.Update(GetInput(c, n, auxBase + 2));
            w.AuxToOutput.Update(GetInput(c, n, auxBase + 3));
        }
        return (i2o.Dims[0], r2o.Dims[1]);
    }

    public static TfLiteRegistration Register() => new()
    {
        Init = (c, n, b) => new OpData(),
        Free = (c, d) => (d as OpData)?.Dispose(),
        Prepare = (c, n) =>
        {
            var d = (OpData)n.UserData!;
            var p = (TfLiteBidirectionalSequenceLSTMParams)n.BuiltinData!;
            EnsureEq(n.Inputs.Length, 48);
            EnsureEq(n.Outputs.Length, p.MergeOutputs ? 1 : 2);
            var input = GetInput(c, n, 0);
            EnsureEq(input.Dims.Length, 3);
            var fwI2o = GetInput(c, n, FwBase + LstmTensors.InputToOutputWeights);
            EnsureTypesEq(input.Type, TfLiteType.Float32);
            Ensure(fwI2o.Type is TfLiteType.Float32 or TfLiteType.Int8);
            d.Hybrid = fwI2o.Type == TfLiteType.Int8;
            d.HybridFw = d.HybridBw = null;
            bool tm = p.TimeMajor;
            int maxTime = tm ? input.Dims[0] : input.Dims[1], nBatch = tm ? input.Dims[1] : input.Dims[0];
            int nInput = input.Dims[2];
            int fwCell = fwI2o.Dims[0];
            EnsureEq(fwI2o.Dims[1], nInput);
            int fwOut = GetInput(c, n, FwBase + LstmTensors.RecurrentToOutputWeights).Dims[1];
            var bwI2o = GetInput(c, n, BwBase + LstmTensors.InputToOutputWeights);
            int bwCell = bwI2o.Dims[0];
            int bwOut = GetInput(c, n, BwBase + LstmTensors.RecurrentToOutputWeights).Dims[1];
            var aux = GetOptionalInputTensor(c, n, AuxInput);
            if (aux != null)
            {
                EnsureEq(aux.Dims[0], input.Dims[0]);
                EnsureEq(aux.Dims[1], input.Dims[1]);
            }
            foreach (var (si, size) in new[] { (FwOutputState, fwOut), (FwCellState, fwCell), (BwOutputState, bwOut), (BwCellState, bwCell) })
            {
                var st = GetVariableInput(c, n, si);
                EnsureEq(st.NumElements, (long)nBatch * size);
            }
            int fwOutSize = p.MergeOutputs ? fwOut + bwOut : fwOut;
            var s = c.ResizeTensor(GetOutput(c, n, 0), [input.Dims[0], input.Dims[1], fwOutSize]);
            if (s != TfLiteStatus.Ok) return s;
            if (!p.MergeOutputs)
            {
                s = c.ResizeTensor(GetOutput(c, n, 1), [input.Dims[0], input.Dims[1], bwOut]);
                if (s != TfLiteStatus.Ok) return s;
            }
            if (d.FwScratch < 0) { c.AddTensors(1, out d.FwScratch); c.AddTensors(1, out d.BwScratch); }
            n.Temporaries = [d.FwScratch, d.BwScratch];
            bool fwCifg = GetOptionalInputTensor(c, n, FwBase + LstmTensors.InputToInputWeights) == null;
            bool bwCifg = GetOptionalInputTensor(c, n, BwBase + LstmTensors.InputToInputWeights) == null;
            // As upstream: the forward scratch has 16 floats of padding per batch row, the backward one none.
            foreach (var (idx, cells, cifg, pad) in new[] { (d.FwScratch, fwCell, fwCifg, 16), (d.BwScratch, bwCell, bwCifg, 0) })
            {
                var t = c.GetTensor(idx);
                t.Type = TfLiteType.Float32;
                t.AllocationType = TfLiteAllocationType.ArenaRw;
                s = c.ResizeTensor(t, [nBatch, cells * (cifg ? 4 : 5) + pad]);
                if (s != TfLiteStatus.Ok) return s;
            }
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var d = (OpData)n.UserData!;
            var p = (TfLiteBidirectionalSequenceLSTMParams)n.BuiltinData!;
            var input = GetInput(c, n, 0);
            var aux = GetOptionalInputTensor(c, n, AuxInput);
            bool useAux = GetOptionalInputTensor(c, n, FwAux + 1) != null;
            // Non-stacking mode: an aux input without aux weights is the backward cell's input.
            bool nonStacking = !useAux && aux != null;
            var bwInput = nonStacking ? aux! : input;
            var realAux = nonStacking ? null : aux;
            if (d.Hybrid)
            {
                d.HybridFw ??= LoadHybrid(c, n, FwBase, FwAux, useAux, p.AsymmetricQuantizeInputs);
                d.HybridBw ??= LoadHybrid(c, n, BwBase, BwAux, useAux, p.AsymmetricQuantizeInputs);
                int hfCell = GetInput(c, n, FwBase + LstmTensors.InputToOutputWeights).Dims[0];
                int hfOut = GetInput(c, n, FwBase + LstmTensors.RecurrentToOutputWeights).Dims[1];
                int hbCell = GetInput(c, n, BwBase + LstmTensors.InputToOutputWeights).Dims[0];
                int hbOut = GetInput(c, n, BwBase + LstmTensors.RecurrentToOutputWeights).Dims[1];
                var hfo = GetOutput(c, n, 0);
                var hbo = p.MergeOutputs ? hfo : GetOutput(c, n, 1);
                LstmEvalHybrid.Eval(d.HybridFw, input, realAux, p.Activation, p.CellClip, p.ProjClip, p.TimeMajor, true, 0,
                    GetVariableInput(c, n, FwOutputState), GetVariableInput(c, n, FwCellState), hfo, hfCell, hfOut);
                LstmEvalHybrid.Eval(d.HybridBw, bwInput, realAux, p.Activation, p.CellClip, p.ProjClip, p.TimeMajor, false,
                    p.MergeOutputs ? hfOut : 0, GetVariableInput(c, n, BwOutputState), GetVariableInput(c, n, BwCellState), hbo, hbCell, hbOut);
                return TfLiteStatus.Ok;
            }
            var (fwCell, fwOut) = Load(c, n, d.Fw, FwBase, FwAux, useAux);
            var (bwCell, bwOut) = Load(c, n, d.Bw, BwBase, BwAux, useAux);
            var fwOutput = GetOutput(c, n, 0);
            var bwOutput = p.MergeOutputs ? fwOutput : GetOutput(c, n, 1);
            int bwOffset = p.MergeOutputs ? fwOut : 0;
            LstmEvalFloat.Eval(d.Fw, input, realAux, p.Activation, p.CellClip, p.ProjClip, forwardSequence: true, p.TimeMajor, 0,
                c.GetTensor(d.FwScratch), GetVariableInput(c, n, FwOutputState), GetVariableInput(c, n, FwCellState), fwOutput,
                fwCell, fwOut, c.CpuBackendContext);
            LstmEvalFloat.Eval(d.Bw, bwInput, realAux, p.Activation, p.CellClip, p.ProjClip, forwardSequence: false, p.TimeMajor, bwOffset,
                c.GetTensor(d.BwScratch), GetVariableInput(c, n, BwOutputState), GetVariableInput(c, n, BwCellState), bwOutput,
                bwCell, bwOut, c.CpuBackendContext);
            return TfLiteStatus.Ok;
        },
    };
}

/// <summary>
/// Port of lstm_eval.cc LstmStepHybrid / EvalHybrid: float activations, int8 weights (per-tensor scale).
/// Inputs and the output state are re-quantized per batch row every step (BatchQuantizeFloats); each matrix
/// product is result += (float)(Σ w·q − row_sum·zp) · (input_sf · weight_scale), as the portable kernel.
/// </summary>
internal static unsafe class LstmEvalHybrid
{
    public struct W
    {
        public sbyte* Data;
        public float Scale;
        public int[]? RowSums;
        public readonly bool Present => Data != null;
    }

    public sealed class Cell
    {
        public W InputToInput, InputToForget, InputToCell, InputToOutput;
        public W RecurrentToInput, RecurrentToForget, RecurrentToCell, RecurrentToOutput;
        public W CellToInput, CellToForget, CellToOutput, Projection;
        public W AuxToInput, AuxToForget, AuxToCell, AuxToOutput;
        public float* RecurrentToInputDiag, RecurrentToForgetDiag, RecurrentToCellDiag, RecurrentToOutputDiag;
        public float* InputLn, ForgetLn, CellLn, OutputLn;
        public float* InputBias, ForgetBias, CellBias, OutputBias, ProjectionBias;
        public bool UseCifg, Asymmetric;
        // Scratch (sized in Prepare/first Eval).
        public byte[] QInput = [], QState = [], QScratch = [], QAux = [];
        public float[] InputSf = [], StateSf = [], ScratchSf = [], AuxSf = [], Recovered = [];
        /// <summary>The gate scratch buffer, 64-byte aligned and laid out like upstream's scratch_buffer tensor (the
        /// alignment of each gate decides which values Eigen's logistic assignment computes as packets).</summary>
        public readonly NativeScratch GateScratch = new();
        public int[] InputZp = [], StateZp = [], ScratchZp = [], AuxZp = [];
    }

    public static W Make(TfLiteTensor? t)
    {
        if (t == null) return default;
        var w = new W { Data = (sbyte*)t.Data, Scale = t.Params.Scale };
        if (t.Dims.Length == 2)
        {
            int rows = t.Dims[0], cols = t.Dims[1];
            w.RowSums = new int[rows];
            for (int r = 0; r < rows; r++)
            {
                int s = 0;
                for (int k = 0; k < cols; k++) s += w.Data[(long)r * cols + k];
                w.RowSums[r] = s;
            }
        }
        return w;
    }

    internal static void Quantize(float* x, int nBatch, int n, byte* q, float* sf, int* zp, bool asym)
    {
        for (int b = 0; b < nBatch; b++)
        {
            HybridUtil.QuantizeRow(x + (long)b * n, n, q + (long)b * n, n, asym, out sf[b], out int o);
            zp[b] = asym ? o : 0;
        }
    }

    /// <summary>MatrixBatchVectorMultiplyAccumulate (hybrid, with matrix scale).</summary>
    internal static void MatVec(in W w, int rows, int cols, byte* q, float* sf, int* zp, int nBatch, float* result)
    {
        int* s4 = stackalloc int[4];
        for (int b = 0; b < nBatch; b++)
        {
            float scale = sf[b] * w.Scale;
            byte* v = q + (long)b * cols;
            float* res = result + (long)b * rows;
            int r = 0;
            if (Avx2.IsSupported && cols >= 16 && cols < 1024)
            {
                for (; r + 4 <= rows; r += 4)
                {
                    SubByteDot.DotI8Biased4(w.Data + (long)r * cols, cols, v, cols, s4);
                    for (int j = 0; j < 4; j++) res[r + j] += (s4[j] - w.RowSums![r + j] * zp[b]) * scale;
                }
            }
            for (; r < rows; r++)
            {
                sbyte* row = w.Data + (long)r * cols;
                int dot = SubByteDot.DotI8Biased(row, v, cols);
                dot -= w.RowSums![r] * zp[b];
                result[(long)b * rows + r] += dot * scale;
            }
        }
    }

    private static void Gate(Cell c, in W inW, in W auxW, in W recW, float* recDiag, in W cellW, float* ln, float* bias, byte* qIn,
        float* inSf, int* inZp, byte* qAux, float* auxSf, int* auxZp, byte* qState, float* stateSf, int* stateZp, float* outputState,
        float* cellState, int nBatch, int nInput, int nAux, int nOutput, int nCell, TfLiteFusedActivation act, float* gate, bool inZero,
        bool auxZero, bool stateZero)
    {
        int total = nBatch * nCell;
        if (ln != null) new Span<float>(gate, total).Clear();
        else for (int b = 0; b < nBatch; b++) new ReadOnlySpan<float>(bias, nCell).CopyTo(new Span<float>(gate + (long)b * nCell, nCell));
        if (!inZero) MatVec(inW, nCell, nInput, qIn, inSf, inZp, nBatch, gate);
        if (!auxZero) MatVec(auxW, nCell, nAux, qAux, auxSf, auxZp, nBatch, gate);
        if (!stateZero)
        {
            if (recDiag != null)
                for (int b = 0; b < nBatch; b++)
                    for (int i = 0; i < nCell; i++) gate[(long)b * nCell + i] += recDiag[i] * outputState[(long)b * nCell + i];
            else MatVec(recW, nCell, nOutput, qState, stateSf, stateZp, nBatch, gate);
        }
        if (cellW.Present)
        {
            fixed (float* rec = c.Recovered)
            {
                for (int i = 0; i < nCell; i++) rec[i] = cellW.Data[i] * cellW.Scale;
                for (int b = 0; b < nBatch; b++)
                    for (int i = 0; i < nCell; i++) gate[(long)b * nCell + i] += rec[i] * cellState[(long)b * nCell + i];
            }
        }
        if (ln != null)
        {
            LstmEvalFloat.MeanStddevNormalization(gate, gate, nCell, nBatch);
            for (int b = 0; b < nBatch; b++)
                for (int i = 0; i < nCell; i++) gate[(long)b * nCell + i] = ln[i] * gate[(long)b * nCell + i];
            for (int b = 0; b < nBatch; b++)
                for (int i = 0; i < nCell; i++) gate[(long)b * nCell + i] += bias[i];
        }
        LstmEvalFloat.ApplyActivationToVector(gate, total, act, gate);
    }

    /// <summary>LstmStepHybrid; <paramref name="ig"/> .. <paramref name="og"/> are the gate scratch rows of this step.</summary>
    public static void Step(Cell c, float* input, float* auxInput, int nAux, TfLiteFusedActivation activation, float cellClip,
        float projClip, int nBatch, int nCell, int nInput, int nOutput, int outputLeadingDim, float* outputState, float* cellState,
        float* output, float* ig, float* fg, float* cg, float* og)
    {
        int nb = nBatch * nCell;
        EnsureScratch(c, nBatch, nCell, nInput, nOutput, nAux);
        fixed (byte* qIn = c.QInput, qSt = c.QState, qSc = c.QScratch, qAux = c.QAux)
        fixed (float* inSf = c.InputSf, stSf = c.StateSf, scSf = c.ScratchSf, auxSf = c.AuxSf)
        fixed (int* inZp = c.InputZp, stZp = c.StateZp, scZp = c.ScratchZp, auxZp = c.AuxZp)
        {
            // CalculateLstmOutputHybrid's scratch0 is the cell gate scratch.
            float* s0 = cg;
            bool inZero = LstmEvalFloat.IsZeroVector(input, nBatch * nInput);
            bool auxZero = auxInput == null || LstmEvalFloat.IsZeroVector(auxInput, nBatch * nAux);
            bool stZero = LstmEvalFloat.IsZeroVector(outputState, nBatch * nOutput);
            if (!inZero) Quantize(input, nBatch, nInput, qIn, inSf, inZp, c.Asymmetric);
            if (!auxZero) Quantize(auxInput, nBatch, nAux, qAux, auxSf, auxZp, c.Asymmetric);
            if (!stZero) Quantize(outputState, nBatch, nOutput, qSt, stSf, stZp, c.Asymmetric);
            if (!c.UseCifg)
                Gate(c, c.InputToInput, c.AuxToInput, c.RecurrentToInput, c.RecurrentToInputDiag, c.CellToInput, c.InputLn, c.InputBias,
                    qIn, inSf, inZp, qAux, auxSf, auxZp, qSt, stSf, stZp, outputState, cellState, nBatch, nInput, nAux, nOutput, nCell,
                    TfLiteFusedActivation.Sigmoid, ig, inZero, auxZero, stZero);
            Gate(c, c.InputToForget, c.AuxToForget, c.RecurrentToForget, c.RecurrentToForgetDiag, c.CellToForget, c.ForgetLn,
                c.ForgetBias, qIn, inSf, inZp, qAux, auxSf, auxZp, qSt, stSf, stZp, outputState, cellState, nBatch, nInput, nAux, nOutput,
                nCell, TfLiteFusedActivation.Sigmoid, fg, inZero, auxZero, stZero);
            Gate(c, c.InputToCell, c.AuxToCell, c.RecurrentToCell, c.RecurrentToCellDiag, default, c.CellLn, c.CellBias, qIn, inSf, inZp,
                qAux, auxSf, auxZp, qSt, stSf, stZp, outputState, cellState, nBatch, nInput, nAux, nOutput, nCell, activation, cg, inZero,
                auxZero, stZero);
            LstmEvalFloat.UpdateLstmCell(nBatch, nCell, cellState, ig, fg, cg, c.UseCifg, cellClip);
            Gate(c, c.InputToOutput, c.AuxToOutput, c.RecurrentToOutput, c.RecurrentToOutputDiag, c.CellToOutput, c.OutputLn,
                c.OutputBias, qIn, inSf, inZp, qAux, auxSf, auxZp, qSt, stSf, stZp, outputState, cellState, nBatch, nInput, nAux, nOutput,
                nCell, TfLiteFusedActivation.Sigmoid, og, inZero, auxZero, stZero);
            // CalculateLstmOutputHybrid
            LstmEvalFloat.ApplyActivationToVector(cellState, nb, activation, s0);
            for (int i = 0; i < nb; i++) s0[i] = og[i] * s0[i];
            if (c.Projection.Present)
            {
                for (int b = 0; b < nBatch; b++)
                {
                    float* dst = outputState + (long)b * nOutput;
                    if (c.ProjectionBias != null) new ReadOnlySpan<float>(c.ProjectionBias, nOutput).CopyTo(new Span<float>(dst, nOutput));
                    else new Span<float>(dst, nOutput).Clear();
                }
                if (!LstmEvalFloat.IsZeroVector(s0, nb))
                {
                    Quantize(s0, nBatch, nCell, qSc, scSf, scZp, c.Asymmetric);
                    MatVec(c.Projection, nOutput, nCell, qSc, scSf, scZp, nBatch, outputState);
                }
                if (projClip > 0)
                    for (int i = 0; i < nBatch * nOutput; i++) outputState[i] = Math.Clamp(outputState[i], -projClip, projClip);
            }
            else new ReadOnlySpan<float>(s0, nBatch * nOutput).CopyTo(new Span<float>(outputState, nBatch * nOutput));
        }
        for (int b = 0; b < nBatch; b++)
            new ReadOnlySpan<float>(outputState + (long)b * nOutput, nOutput).CopyTo(new Span<float>(output + (long)b * outputLeadingDim, nOutput));
    }

    private static void EnsureScratch(Cell c, int nBatch, int nCell, int nInput, int nOutput, int nAux)
    {
        if (c.QAux.Length < nBatch * nAux) c.QAux = new byte[nBatch * nAux];
        if (c.AuxSf.Length < nBatch) { c.AuxSf = new float[nBatch]; c.AuxZp = new int[nBatch]; }
        if (c.QInput.Length < nBatch * nInput) c.QInput = new byte[nBatch * nInput];
        if (c.QState.Length < nBatch * nOutput) c.QState = new byte[nBatch * nOutput];
        if (c.QScratch.Length < nBatch * nCell) c.QScratch = new byte[nBatch * nCell];
        if (c.InputSf.Length < nBatch)
        {
            c.InputSf = new float[nBatch]; c.StateSf = new float[nBatch]; c.ScratchSf = new float[nBatch];
            c.InputZp = new int[nBatch]; c.StateZp = new int[nBatch]; c.ScratchZp = new int[nBatch];
        }
        if (c.Recovered.Length < nCell) c.Recovered = new float[nCell];
    }

    /// <summary>EvalHybrid: the same time / batch loops as EvalFloat (forward or reversed time, output offset).</summary>
    public static void Eval(Cell c, TfLiteTensor input, TfLiteTensor? auxInput, TfLiteFusedActivation activation, float cellClip,
        float projClip, bool timeMajor, bool forwardSequence, int outputOffset, TfLiteTensor outputStateT, TfLiteTensor cellStateT,
        TfLiteTensor outputT, int nCell, int nOutput)
    {
        int maxTime, nBatch;
        if (input.Dims.Length == 3)
        {
            maxTime = timeMajor ? input.Dims[0] : input.Dims[1];
            nBatch = timeMajor ? input.Dims[1] : input.Dims[0];
        }
        else { maxTime = 1; nBatch = input.Dims[0]; }
        int nInput = input.Dims[^1];
        int nAux = auxInput != null ? auxInput.Dims[^1] : 0;
        int outLead = outputT.Dims[^1];
        float* inp = (float*)input.Data, outp = (float*)outputT.Data;
        float* aux = auxInput != null ? (float*)auxInput.Data : null;
        float* os = (float*)outputStateT.Data, cs = (float*)cellStateT.Data;
        // EvalHybrid's scratch pointers: [input,] cell, forget, output gate, n_cell * n_batch each.
        long nb = (long)nCell * nBatch;
        float* sb = (float*)c.GateScratch.Ensure(4 * nb * sizeof(float));
        float* ig = null, cg, fg, og;
        if (c.UseCifg) { cg = sb; fg = sb + nb; og = sb + 2 * nb; }
        else { ig = sb; cg = sb + nb; fg = sb + 2 * nb; og = sb + 3 * nb; }
        if (timeMajor)
        {
            for (int t = 0; t < maxTime; t++)
            {
                int tr = forwardSequence ? t : maxTime - t - 1;
                Step(c, inp + (long)tr * nBatch * nInput, aux != null ? aux + (long)tr * nBatch * nAux : null, nAux, activation, cellClip,
                    projClip, nBatch, nCell, nInput, nOutput, outLead, os, cs, outp + (long)tr * nBatch * outLead + outputOffset,
                    ig, fg, cg, og);
            }
        }
        else
        {
            for (int b = 0; b < nBatch; b++)
                for (int t = 0; t < maxTime; t++)
                {
                    int tr = forwardSequence ? t : maxTime - t - 1;
                    long off = (long)b * maxTime + tr;
                    long g = (long)b * nCell;
                    Step(c, inp + off * nInput, aux != null ? aux + off * nAux : null, nAux, activation, cellClip, projClip, 1, nCell,
                        nInput, nOutput, outLead, os + (long)b * nOutput, cs + (long)b * nCell, outp + off * outLead + outputOffset,
                        ig != null ? ig + g : null, fg + g, cg + g, og + g);
                }
        }
    }
}
