// Port of tflite/delegates/gpu/common/lstm_parser.cc (ParseLSTMAttributes: the full-kernel LSTM decomposed into
// FULLY_CONNECTED / elementwise nodes) and LSTMOperationParser of model_builder.cc, with the variable-state
// write-back of BuildModelEnforceIO / CopyVariableTensorOutputs (ObjectReader::AddUpdate).
using LiteRT.Runtime;

namespace LiteRT.Gpu.Common;

/// <summary>
/// Parsers whose op updates variable input tensors in place (upstream
/// <c>TFLiteOperationParser::GetNewValueIdsForVariableInputNodes</c>): node input index -> value holding the new state.
/// </summary>
internal interface IVariableInputParser
{
    IReadOnlyDictionary<int, Value> NewVariableInputValues { get; }
}

/// <summary>LSTMOperationParser (full kernel).</summary>
internal sealed unsafe class LstmOperationParser : IOperationParser, IVariableInputParser
{
    // lstm_shared.h (full kernel) tensor indices.
    private const int Input = 0, InputToInputW = 1, InputToForgetW = 2, InputToCellW = 3, InputToOutputW = 4,
        RecurrentToInputW = 5, RecurrentToForgetW = 6, RecurrentToCellW = 7, RecurrentToOutputW = 8,
        CellToInputW = 9, CellToForgetW = 10, CellToOutputW = 11, InputGateBias = 12, ForgetGateBias = 13,
        CellGateBias = 14, OutputGateBias = 15, ProjectionW = 16, ProjectionBias = 17, OutputState = 18, CellState = 19,
        InputLayerNorm = 20, ForgetLayerNorm = 21, CellLayerNorm = 22, OutputLayerNorm = 23;

    private readonly Dictionary<int, Value> _newValues = [];
    public IReadOnlyDictionary<int, Value> NewVariableInputValues => _newValues;

    public void IsSupported(TfLiteContext context, TfLiteNode node, TfLiteRegistration reg)
    {
        ModelBuilder.CheckMaxSupportedOpVersion(reg, 4);
        var p = (TfLiteUnidirectionalSequenceLSTMParams)node.BuiltinData!;
        if (p.BasicKernel)
        {
            // gpu_compatibility.cc, kTfLiteLSTMBasicKernel: 3 runtime inputs, 2 constants, 4 outputs.
            if (node.Inputs.Length != 5 || node.Outputs.Length != 4) throw new GpuDelegateException("BasicLSTM expects 5 inputs and 4 outputs.");
            for (int i = 0; i < 5; i++)
            {
                bool constant = context.GetTensor(node.Inputs[i]).AllocationType == TfLiteAllocationType.MmapRo;
                if (constant != (i is 2 or 3)) throw new GpuDelegateException("BasicLSTM expects constant weights and bias and runtime inputs / states.");
            }
            var at = context.GetTensor(node.Outputs[3]);
            if (at.Dims.Length > 0 && at.Dims[^1] % 4 != 0) throw new GpuDelegateException("BasicLSTM activation depth must be a multiple of 4.");
            if (p.Activation != TfLiteFusedActivation.Tanh) throw new GpuDelegateException($"Only TANH activation is supported. but node has {p.Activation}");
            if (p.CellClip != 0) throw new GpuDelegateException("cell_clip is not supported.");
            if (p.ProjClip != 0) throw new GpuDelegateException("proj_clip is not supported.");
            if (context.GetTensor(node.Inputs[2]).Type != TfLiteType.Float32) throw new GpuDelegateException("Only float BasicLSTM weights are supported.");
            return;
        }
        // gpu_compatibility.cc kTfLiteBuiltinLstm, full kernel.
        if (node.Inputs.Length != 20 && node.Inputs.Length != 24)
            throw new GpuDelegateException($"Expected 20 or 24 input tensors, but node has {node.Inputs.Length} input(s).");
        if (node.Outputs.Length != 1) throw new GpuDelegateException($"Expected 1 output tensor, but node has {node.Outputs.Length} output(s).");
        if (p.Activation is not (TfLiteFusedActivation.Sigmoid or TfLiteFusedActivation.Tanh))
            throw new GpuDelegateException($"Only sigmoid or tanh activation is supported, but node has {p.Activation}");
        // ParseLSTMAttributes: batched execution is not supported.
        var cs = context.GetTensor(node.Inputs[CellState]);
        if (cs.Dims.Length == 0 || cs.Dims[0] != 1) throw new GpuDelegateException("Batched execution is not supported for LSTM");
        if (!cs.IsVariable || !context.GetTensor(node.Inputs[OutputState]).IsVariable)
            throw new GpuDelegateException("LSTM state tensors must be variable tensors.");
        for (int i = 1; i < node.Inputs.Length; i++)
        {
            if (i is OutputState or CellState || node.Inputs[i] < 0) continue;
            var t = context.GetTensor(node.Inputs[i]);
            if (t.AllocationType != TfLiteAllocationType.MmapRo) throw new GpuDelegateException("LSTM weights must be constant.");
            if (!ObjectReader.IsReadableConstant(t)) throw new GpuDelegateException($"Unsupported LSTM weight type {t.Type}.");
        }
    }

    private static bool Has(TfLiteNode n, int i) => i < n.Inputs.Length && n.Inputs[i] >= 0;

    public void Parse(TfLiteNode tfNode, TfLiteRegistration reg, GraphFloat32 graph, ObjectReader reader)
    {
        var p = (TfLiteUnidirectionalSequenceLSTMParams)tfNode.BuiltinData!;
        if (p.BasicKernel)
        {
            ParseBasic(tfNode, graph, reader);
            return;
        }
        bool cifg = !Has(tfNode, InputToInputW), peephole = Has(tfNode, CellToForgetW);
        bool norm = Has(tfNode, ForgetLayerNorm), projection = Has(tfNode, ProjectionW);

        var oldCell = reader.ValueFor(tfNode.Inputs[CellState]);
        var oldOutput = reader.ValueFor(tfNode.Inputs[OutputState]);

        var forget = Gate(graph, reader, tfNode, oldOutput, oldCell, InputToForgetW, RecurrentToForgetW, CellToForgetW, ForgetGateBias,
            ForgetLayerNorm, TfLiteFusedActivation.Sigmoid, peephole, norm);
        Value input;
        if (cifg)
        {
            // input_gate = 1 - forget_gate.
            input = Similar(graph, forget);
            var n = graph.NewNode(OperationType.Sub, new ElementwiseAttributes { Scalar = 1.0f, RuntimeTensorIsSecond = true });
            GraphFloat32.AddConsumer(n, forget);
            GraphFloat32.SetProducer(n, input);
        }
        else
        {
            input = Gate(graph, reader, tfNode, oldOutput, oldCell, InputToInputW, RecurrentToInputW, CellToInputW, InputGateBias,
                InputLayerNorm, TfLiteFusedActivation.Sigmoid, peephole, norm);
        }
        // The cell gate has no peephole connection.
        var cellGate = Gate(graph, reader, tfNode, oldOutput, oldCell, InputToCellW, RecurrentToCellW, -1, CellGateBias,
            CellLayerNorm, p.Activation, false, norm);
        var newCell = CellStateUpdate(graph, forget, input, cellGate, oldCell, p.CellClip);
        var output = Gate(graph, reader, tfNode, oldOutput, newCell, InputToOutputW, RecurrentToOutputW, CellToOutputW, OutputGateBias,
            OutputLayerNorm, TfLiteFusedActivation.Sigmoid, peephole, norm);
        var newOutput = OutputStateUpdate(graph, reader, tfNode, oldOutput, output, newCell, p.Activation, projection, p.ProjClip);

        // Copy the updated output state to the op's output.
        var copy = graph.NewNode(OperationType.Copy);
        GraphFloat32.AddConsumer(copy, newOutput);
        reader.AddOutput(copy, tfNode.Outputs[0]);

        _newValues.Clear();
        _newValues[CellState] = newCell;
        _newValues[OutputState] = newOutput;
    }

    /// <summary>
    /// ParseBasic: CONCAT(input, prev_activ) -> FULLY_CONNECTED -> LSTM(activ_temp, prev_state) giving new_state and
    /// activation. Port note: upstream's LSTM task writes both outputs; the port's tasks have one output each, so the
    /// cell is two operations (LstmCellState, then LstmCellActivation reading the new state).
    /// </summary>
    private static void ParseBasic(TfLiteNode tfNode, GraphFloat32 graph, ObjectReader reader)
    {
        var concat = graph.NewNode(OperationType.Concat, new ConcatAttributes { Axis = 3 });
        reader.AddInput(concat, 0);
        reader.AddInput(concat, 1);
        reader.AddOutput(concat, tfNode.Outputs[2]);
        var concatTemp = concat.Outputs[0];
        var fc = FullyConnected(graph, reader, tfNode, 2, 3);
        GraphFloat32.AddConsumer(fc, concatTemp);
        reader.AddOutput(fc, tfNode.Outputs[3]);
        var activTemp = fc.Outputs[0];
        var state = graph.NewNode(OperationType.LstmCellState);
        GraphFloat32.AddConsumer(state, activTemp);
        reader.AddInput(state, 4);
        reader.AddOutput(state, tfNode.Outputs[1]);
        var activation = graph.NewNode(OperationType.LstmCellActivation);
        GraphFloat32.AddConsumer(activation, activTemp);
        GraphFloat32.AddConsumer(activation, state.Outputs[0]);
        reader.AddOutput(activation, tfNode.Outputs[0]);
        // Port note: the CPU kernel (basic::Eval) copies activation_out / state_out into the prev_activation /
        // prev_state inputs after every invoke; upstream's GPU delegate does not, so its results differ from the CPU
        // kernel from the second invoke on. The port writes them back like the CPU kernel (as variable updates).
        foreach (var (src, input) in new[] { (activation.Outputs[0], 1), (state.Outputs[0], 4) })
        {
            var copy = graph.NewNode(OperationType.Copy);
            GraphFloat32.AddConsumer(copy, src);
            var update = graph.NewValue(src.Shape, tfNode.Inputs[input]);
            GraphFloat32.SetProducer(copy, update);
            graph.VariableUpdates.Add(update);
        }
    }

    private static Value Similar(GraphFloat32 graph, Value v) => graph.NewValue(v.Shape);

    /// <summary>
    /// GetFullyConnectedNode: weights [N, K] as in TfLite. Per-tensor int8 weights are upstream's FULLY_CONNECTED_INT8,
    /// whose kernel uses scale · (q − zero_point) computed in float. Port note: the port dequantizes them once here, with
    /// the same float arithmetic, and runs the float FULLY_CONNECTED task.
    /// </summary>
    private static Node FullyConnected(GraphFloat32 graph, ObjectReader reader, TfLiteNode tfNode, int weights, int bias)
    {
        var wt = reader.GetInputTensor(weights);
        float[] w;
        if (wt.Type == TfLiteType.Int8 && wt.Quantization.Affine is not { Scale.Length: > 1 })
        {
            w = new float[wt.NumElements];
            float scale = wt.Params.Scale;
            int zp = wt.Params.ZeroPoint;
            var q = new ReadOnlySpan<sbyte>(wt.Data, w.Length);
            for (int i = 0; i < w.Length; i++) w[i] = scale * (q[i] - zp);
        }
        else w = reader.ConstantFloats(weights);
        return graph.NewNode(OperationType.FullyConnected, new FullyConnectedAttributes
        {
            Weights = w, N = wt.Dims[0], K = wt.Dims[1],
            Bias = bias >= 0 && Has(tfNode, bias) ? reader.ConstantFloats(bias) : null,
        });
    }

    /// <summary>BuildLstmGate.</summary>
    private static Value Gate(GraphFloat32 graph, ObjectReader reader, TfLiteNode tfNode, Value outputState, Value cellState,
        int inputWeights, int recurrentWeights, int cellWeights, int bias, int normWeights, TfLiteFusedActivation activation,
        bool peephole, bool norm)
    {
        var inputTimesWeights = Similar(graph, cellState);
        {
            var n = FullyConnected(graph, reader, tfNode, inputWeights, norm ? -1 : bias);
            reader.AddInput(n, Input);
            GraphFloat32.SetProducer(n, inputTimesWeights);
        }
        var stateTimesWeights = Similar(graph, cellState);
        {
            var n = FullyConnected(graph, reader, tfNode, recurrentWeights, -1);
            GraphFloat32.AddConsumer(n, outputState);
            GraphFloat32.SetProducer(n, stateTimesWeights);
        }
        Value? cellTimesWeights = null;
        if (peephole)
        {
            cellTimesWeights = Similar(graph, cellState);
            var n = graph.NewNode(OperationType.Mul, new ElementwiseAttributes { Linear = reader.ConstantFloats(cellWeights) });
            GraphFloat32.AddConsumer(n, cellState);
            GraphFloat32.SetProducer(n, cellTimesWeights);
        }
        // Port note: upstream's ADD takes the two (or three) products at once; the port's ADD is binary, so the
        // peephole term is a second ADD ((a + b) + c, the same summation order).
        var sum = Similar(graph, cellState);
        var add = graph.NewNode(OperationType.Add);
        GraphFloat32.AddConsumer(add, inputTimesWeights);
        GraphFloat32.AddConsumer(add, stateTimesWeights);
        GraphFloat32.SetProducer(add, sum);
        if (cellTimesWeights != null)
        {
            var sum3 = Similar(graph, cellState);
            add = graph.NewNode(OperationType.Add);
            GraphFloat32.AddConsumer(add, sum);
            GraphFloat32.AddConsumer(add, cellTimesWeights);
            GraphFloat32.SetProducer(add, sum3);
            sum = sum3;
        }
        if (!norm)
        {
            ModelBuilder.MaybeFuseActivation(activation, graph, add);
            return sum;
        }
        var normalized = Similar(graph, sum);
        {
            var n = graph.NewNode(OperationType.MeanStddevNormalization);
            GraphFloat32.AddConsumer(n, sum);
            GraphFloat32.SetProducer(n, normalized);
        }
        var reweighted = Similar(graph, normalized);
        {
            var n = graph.NewNode(OperationType.Mul, new ElementwiseAttributes { Linear = reader.ConstantFloats(normWeights) });
            GraphFloat32.AddConsumer(n, normalized);
            GraphFloat32.SetProducer(n, reweighted);
        }
        var gate = Similar(graph, reweighted);
        {
            var n = graph.NewNode(OperationType.Add, new ElementwiseAttributes { Linear = reader.ConstantFloats(bias) });
            GraphFloat32.AddConsumer(n, reweighted);
            GraphFloat32.SetProducer(n, gate);
            ModelBuilder.MaybeFuseActivation(activation, graph, n);
        }
        return gate;
    }

    /// <summary>BuildCellStateUpdate.</summary>
    private static Value CellStateUpdate(GraphFloat32 graph, Value forget, Value input, Value cellGate, Value cellState, float cellClip)
    {
        var stateContrib = Similar(graph, cellGate);
        var n = graph.NewNode(OperationType.Mul);
        GraphFloat32.AddConsumer(n, forget);
        GraphFloat32.AddConsumer(n, cellState);
        GraphFloat32.SetProducer(n, stateContrib);
        var gateContrib = Similar(graph, cellGate);
        n = graph.NewNode(OperationType.Mul);
        GraphFloat32.AddConsumer(n, input);
        GraphFloat32.AddConsumer(n, cellGate);
        GraphFloat32.SetProducer(n, gateContrib);
        var newState = Similar(graph, cellGate);
        n = graph.NewNode(OperationType.Add);
        GraphFloat32.AddConsumer(n, stateContrib);
        GraphFloat32.AddConsumer(n, gateContrib);
        GraphFloat32.SetProducer(n, newState);
        return cellClip > 0 ? Clip(graph, newState, cellClip) : newState;
    }

    /// <summary>MINIMUM(x, clip) then MAXIMUM(·, -clip).</summary>
    private static Value Clip(GraphFloat32 graph, Value x, float clip)
    {
        var maxClipped = Similar(graph, x);
        var n = graph.NewNode(OperationType.Minimum, new ElementwiseAttributes { Scalar = clip });
        GraphFloat32.AddConsumer(n, x);
        GraphFloat32.SetProducer(n, maxClipped);
        var clipped = Similar(graph, maxClipped);
        n = graph.NewNode(OperationType.Maximum, new ElementwiseAttributes { Scalar = -clip });
        GraphFloat32.AddConsumer(n, maxClipped);
        GraphFloat32.SetProducer(n, clipped);
        return clipped;
    }

    /// <summary>BuildOutputStateUpdate.</summary>
    private static Value OutputStateUpdate(GraphFloat32 graph, ObjectReader reader, TfLiteNode tfNode, Value outputState, Value outputGate,
        Value cellState, TfLiteFusedActivation activation, bool projection, float projClip)
    {
        var activated = Similar(graph, cellState);
        var n = graph.NewNode(activation == TfLiteFusedActivation.Tanh ? OperationType.Tanh : OperationType.Sigmoid);
        GraphFloat32.AddConsumer(n, cellState);
        GraphFloat32.SetProducer(n, activated);
        var newOutput = Similar(graph, cellState);
        n = graph.NewNode(OperationType.Mul);
        GraphFloat32.AddConsumer(n, activated);
        GraphFloat32.AddConsumer(n, outputGate);
        GraphFloat32.SetProducer(n, newOutput);
        if (!projection) return newOutput;
        var projected = Similar(graph, outputState);
        n = FullyConnected(graph, reader, tfNode, ProjectionW, ProjectionBias);
        GraphFloat32.AddConsumer(n, newOutput);
        GraphFloat32.SetProducer(n, projected);
        return projClip > 0 ? Clip(graph, projected, projClip) : projected;
    }
}
