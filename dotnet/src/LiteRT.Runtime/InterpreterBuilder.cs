// Port of tflite/core/interpreter_builder.{h,cc}.
using LiteRT.Schema.Tflite;

namespace LiteRT.Runtime;

public sealed unsafe class InterpreterBuilder
{
    private const int SupportedSchemaVersion = 3;
    private readonly FlatBufferModel _model;
    private readonly IOpResolver _resolver;
    private readonly IErrorReporter _errorReporter;
    private readonly List<TfLiteRegistration?> _opIndexToRegistration = [];
    private int _numThreads = -1;

    public InterpreterBuilder(FlatBufferModel model, IOpResolver resolver, IErrorReporter? errorReporter = null)
    {
        _model = model;
        _resolver = resolver;
        _errorReporter = errorReporter ?? new DefaultErrorReporter { WriteToStderr = true };
    }

    public InterpreterBuilder SetNumThreads(int numThreads)
    {
        if (numThreads < -1) throw new ArgumentOutOfRangeException(nameof(numThreads), "num_threads should be >= 0 or just -1 to let TFLite runtime set the value.");
        _numThreads = numThreads;
        return this;
    }

    public static BuiltinOperator GetBuiltinCode(OperatorCode code) =>
        (BuiltinOperator)Math.Max((int)code.BuiltinCode, (int)code.DeprecatedBuiltinCode);

    private void BuildLocalIndexToRegistrationMapping()
    {
        _opIndexToRegistration.Clear();
        var codes = _model.Model.OperatorCodes;
        for (int i = 0; i < codes.Length; i++)
        {
            var opcode = codes[i];
            var builtin = GetBuiltinCode(opcode);
            int version = opcode.Version;
            TfLiteRegistration? reg;
            if (builtin == BuiltinOperator.Custom)
            {
                string name = opcode.CustomCode ?? "";
                reg = _resolver.FindOp(name, version);
                if (reg == null)
                {
                    // Upstream creates an "unresolved custom op" placeholder; Prepare fails later.
                    reg = new TfLiteRegistration { BuiltinCode = BuiltinOperator.Custom, CustomName = name, Version = version };
                }
            }
            else
            {
                reg = _resolver.FindOp(builtin, version);
                if (reg == null)
                {
                    _errorReporter.Report($"Didn't find op for builtin opcode '{builtin}' version '{version}'. " +
                                          "An older version of this builtin might be supported.");
                    throw new TfLiteException($"Unsupported builtin op {builtin} (version {version}).", TfLiteStatus.UnresolvedOps);
                }
            }
            _opIndexToRegistration.Add(reg);
        }
    }

    private static void ValidateQuantTensorIndex(int index, string name, bool optional, int numTensors)
    {
        if (optional && index == -1) return;
        if (index < 0 || index >= numTensors)
            throw new TfLiteException($"MultiAxisQuantization {name} tensor index must be in range [0, {numTensors}){(optional ? ", or -1 if optional" : "")}. Was {index}.");
    }

    private TfLiteQuantization ParseQuantization(QuantizationParameters q, int[] dims, int numTensors)
    {
        var result = new TfLiteQuantization { Type = TfLiteQuantizationType.NoQuantization };
        if (q.IsNull) return result;
        if (q.DetailsType == QuantizationDetailsType.MultiAxisQuantization)
        {
            var m = q.DetailsAsMultiAxisQuantization;
            if (m.IsNull || !m.HasQuantizedDimensions) throw new TfLiteException("Invalid MultiAxisQuantization parameters.");
            ValidateQuantTensorIndex(m.Scales, "scales", false, numTensors);
            ValidateQuantTensorIndex(m.ZeroPoints, "zero_points", true, numTensors);
            if (m.BlockSize < 0) throw new TfLiteException($"MultiAxisQuantization block_size must be non-negative. Was {m.BlockSize}.");
            var qds = m.QuantizedDimensions;
            if (qds.Length == 0) throw new TfLiteException("MultiAxisQuantization must have at least one quantized dimension.");
            for (int i = 0; i < qds.Length; i++)
                if (qds[i] < 0 || (dims.Length > 0 && qds[i] >= dims.Length))
                    throw new TfLiteException($"MultiAxisQuantization quantized_dimensions must be in range [0, {dims.Length}). Value {qds[i]} at index {i} is invalid.");
            result.Type = TfLiteQuantizationType.MultiAxisQuantization;
            result.Params = new TfLiteMultiAxisQuantization { Scales = m.Scales, ZeroPoints = m.ZeroPoints, BlockSize = m.BlockSize, QuantizedDimensions = qds.ToArray() };
            return result;
        }
        if (q.DetailsType == QuantizationDetailsType.BlockwiseQuantization)
        {
            var b = q.DetailsAsBlockwiseQuantization;
            if (b.IsNull) throw new TfLiteException("Blockwise quantization details are missing.");
            // `block_shape` supersedes `block_size` and must have one entry per dimension.
            var bsh = b.BlockShape;
            if (b.HasBlockShape && bsh.Length > 0)
            {
                if (dims.Length > 0 && bsh.Length != dims.Length)
                    throw new TfLiteException($"BlockwiseQuantization block_shape must have one entry per dimension. Expected {dims.Length} entries, got {bsh.Length}.");
                for (int i = 0; i < bsh.Length; i++)
                    if (bsh[i] <= 0)
                        throw new TfLiteException($"BlockwiseQuantization block_shape entries must be positive. Value {bsh[i]} at index {i} is invalid.");
                result.Type = TfLiteQuantizationType.BlockwiseQuantizationV2;
                result.Params = new TfLiteBlockwiseQuantizationV2
                {
                    Scale = b.Scales, ZeroPoint = b.ZeroPoints, BlockSize = b.BlockSize,
                    QuantizedDimension = q.QuantizedDimension, BlockShape = bsh.ToArray(),
                };
                return result;
            }
            result.Type = TfLiteQuantizationType.BlockwiseQuantization;
            result.Params = new TfLiteBlockwiseQuantization
            {
                Scale = b.Scales, ZeroPoint = b.ZeroPoints, BlockSize = b.BlockSize, QuantizedDimension = q.QuantizedDimension,
            };
            return result;
        }
        var scale = q.Scale;
        if (scale.Length == 0) return result;
        if (!q.HasZeroPoint) throw new TfLiteException("Quantization parameters has non-null scale but null zero_point.");
        var zp = q.ZeroPoint;
        if (scale.Length != zp.Length)
            throw new TfLiteException($"QuantizationParam has {zp.Length} zero_point values and {scale.Length} scale values. Must have same number.");
        int qd = q.QuantizedDimension;
        if (qd < 0 || (dims.Length > 0 && qd >= dims.Length))
            throw new TfLiteException($"quantized_dimension must be in range [0, {dims.Length}). Was {qd}.");
        if (scale.Length != 1 && dims.Length > 0 && scale.Length != dims[qd])
            throw new TfLiteException($"num_scales must be 1 for per-layer quantization, or {dims[qd]} for per-axis quantization, but got {scale.Length}.");
        var affine = new TfLiteAffineQuantization
        {
            Scale = scale.ToArray(),
            ZeroPoint = new int[zp.Length],
            QuantizedDimension = qd,
        };
        for (int i = 0; i < zp.Length; i++) affine.ZeroPoint[i] = (int)zp[i];
        result.Type = TfLiteQuantizationType.AffineQuantization;
        result.Params = affine;
        return result;
    }

    private static TfLiteSparsity? ParseSparsity(SparsityParameters sp)
    {
        if (sp.IsNull) return null;
        var s = new TfLiteSparsity
        {
            TraversalOrder = sp.TraversalOrder.ToArray(),
            BlockMap = sp.BlockMap.ToArray(),
        };
        var dm = sp.DimMetadata;
        s.DimMetadata = new TfLiteDimensionMetadata[dm.Length];
        for (int i = 0; i < dm.Length; i++)
        {
            var d = dm[i];
            var md = new TfLiteDimensionMetadata { Sparse = d.Format == DimensionType.SparseCsr, DenseSize = d.DenseSize };
            if (md.Sparse)
            {
                md.ArraySegments = ReadSparseIndexVector(d.ArraySegmentsType, d);
                md.ArrayIndices = ReadSparseIndexVector(d.ArrayIndicesType, d, indices: true);
            }
            s.DimMetadata[i] = md;
        }
        return s;
    }

    private static int[] ReadSparseIndexVector(SparseIndexVectorType type, DimensionMetadata d, bool indices = false)
    {
        int[] Conv<T>(ReadOnlySpan<T> v) where T : unmanaged, IConvertible
        {
            var r = new int[v.Length];
            for (int i = 0; i < v.Length; i++) r[i] = Convert.ToInt32(v[i]);
            return r;
        }
        return type switch
        {
            SparseIndexVectorType.Int32Vector => (indices ? d.ArrayIndicesAsInt32Vector : d.ArraySegmentsAsInt32Vector).Values.ToArray(),
            SparseIndexVectorType.Uint16Vector => Conv((indices ? d.ArrayIndicesAsUint16Vector : d.ArraySegmentsAsUint16Vector).Values),
            SparseIndexVectorType.Uint8Vector => Conv((indices ? d.ArrayIndicesAsUint8Vector : d.ArraySegmentsAsUint8Vector).Values),
            _ => [],
        };
    }

    private void ParseTensors(Schema.Tflite.SubGraph sg, Subgraph subgraph)
    {
        var buffers = _model.Model.Buffers;
        var tensors = sg.Tensors;
        for (int i = 0; i < tensors.Length; i++)
        {
            var t = tensors[i];
            int[] dims = t.Shape.ToArray();
            var type = TfLiteTypeExtensions.FromSchema(t.Type);
            var quant = ParseQuantization(t.Quantization, dims, tensors.Length);
            string? name = t.Name;

            byte* bufferPtr = null;
            long bufferSize = 0;
            bool hasRo = false;
            if (t.Buffer != 0)
            {
                if (t.Buffer >= buffers.Length)
                    throw new TfLiteException($"Tensor {i} specifies out of range buffer {t.Buffer} (only {buffers.Length} buffers).");
                var b = buffers[(int)t.Buffer];
                if (!b.IsNull)
                {
                    if (b.HasData)
                    {
                        var data = b.Data;
                        fixed (byte* p = data) bufferPtr = p; // model memory is unmanaged; pointer stays valid
                        bufferSize = data.Length;
                        hasRo = true;
                    }
                    else if (b.Offset > 1)
                    {
                        var data = _model.GetBufferData(b);
                        fixed (byte* p = data) bufferPtr = p;
                        bufferSize = data.Length;
                        hasRo = true;
                    }
                }
            }
            int[]? dimsSignature = t.HasShapeSignature ? t.ShapeSignature.ToArray() : null;
            if (hasRo)
            {
                if (t.IsVariable || t.ExternalBuffer != 0)
                    throw new TfLiteException($"Tensor {i} is a variable tensor with buffer or external buffer. It's not supported now.");
                subgraph.SetTensorParametersReadOnly(i, type, name, dims, quant, bufferPtr, bufferSize, _model, ParseSparsity(t.Sparsity));
            }
            else
            {
                subgraph.SetTensorParametersReadWrite(i, type, name, dims, quant, t.IsVariable, dimsSignature, t.ExternalBuffer);
            }
        }
    }

    private void ParseNodes(Schema.Tflite.SubGraph sg, Subgraph subgraph)
    {
        var ops = sg.Operators;
        var squareOf = new Dictionary<int, int>();
        var squaredDiffs = SquaredDifferenceSources(sg, subgraph);
        for (int i = 0; i < ops.Length; i++)
        {
            var op = ops[i];
            int index = (int)op.OpcodeIndex;
            if (index < 0 || index >= _opIndexToRegistration.Count)
                throw new TfLiteException($"Missing registration for opcode_index {index}");
            var reg = _opIndexToRegistration[index] ?? throw new TfLiteException($"Skipping op for opcode_index {index}");
            object? builtinData = null;
            ReadOnlyMemory<byte> initData = default;
            bool hasInit = false;
            if (reg.BuiltinCode == BuiltinOperator.Custom)
            {
                if (op.HasCustomOptions)
                {
                    initData = op.CustomOptions.ToArray();
                    hasInit = true;
                }
                else if (op.LargeCustomOptionsOffset > 1)
                {
                    ulong off = op.LargeCustomOptionsOffset, size = op.LargeCustomOptionsSize;
                    if (off > (ulong)_model.Length || size > (ulong)_model.Length - off)
                        throw new TfLiteException($"Custom Option Offset for opcode_index {index} is out of bound");
                    initData = new ReadOnlySpan<byte>(_model.BasePointer + off, checked((int)size)).ToArray();
                    hasInit = true;
                }
            }
            else
            {
                if (op.HasCustomOptions)
                    _errorReporter.Report($"Found builtin operator {reg.BuiltinCode} with custom options.");
                builtinData = BuiltinOptionsParser.Parse(reg.BuiltinCode, op);
            }
            int[] inputs = op.Inputs.ToArray(), outputs = op.Outputs.ToArray();
            inputs = LinkSquaredReduceInput(subgraph, reg.BuiltinCode, builtinData, inputs, outputs, squareOf);
            if (reg.BuiltinCode is BuiltinOperator.Mean or BuiltinOperator.Sum && inputs.Length == 2 && inputs[0] >= 0
                && squaredDiffs.TryGetValue(inputs[0], out var sd))
                inputs = [inputs[0], inputs[1], sd.X, sd.Mu];
            subgraph.AddNodeWithParameters(inputs, outputs, op.Intermediates.ToArray(),
                initData, hasInit, builtinData, reg);
        }
    }

    /// <summary>
    /// Port note: upstream's default CPU path (XNNPACK) rewrites mul(x, x) to sqr(x) and reduce_mean / reduce_sum of it
    /// to reduce_mean_squared / reduce_sum_squared(x) (subgraph.c), which sums fma(x, x, acc). To reproduce that the
    /// port gives a float MEAN / SUM whose input is the output of MUL(x, x) (no fused activation) x as a third input,
    /// so the planner keeps x alive; the reduce kernel uses it outside exact mode.
    /// </summary>
    /// <summary>
    /// XNNPACK's optimize_common_subgraphs_reduce_sqrdiff_to_square: reduce_mean / reduce_sum(squared_difference(x, mu))
    /// becomes reduce_*_squared(sub(x, mu)) when the graph already computes sub(x, mu) and the squared difference has no
    /// other consumer. Maps each such SQUARED_DIFFERENCE output to its (x, mu).
    /// Port note: the SUB may run after the reduction (the converter emits it there); the port's reduction recomputes
    /// x − mu itself (the same rounded difference), so it gets x and mu as its third and fourth inputs.
    /// </summary>
    private Dictionary<int, (int X, int Mu)> SquaredDifferenceSources(Schema.Tflite.SubGraph sg, Subgraph subgraph)
    {
        var result = new Dictionary<int, (int, int)>();
        var ops = sg.Operators;
        var subs = new Dictionary<(int, int), (int Position, int Output)>();
        var consumers = new Dictionary<int, int>();
        for (int i = 0; i < ops.Length; i++)
        {
            var op = ops[i];
            foreach (int t in op.Inputs.ToArray()) if (t >= 0) consumers[t] = consumers.GetValueOrDefault(t) + 1;
            var reg = (int)op.OpcodeIndex < _opIndexToRegistration.Count ? _opIndexToRegistration[(int)op.OpcodeIndex] : null;
            if (reg?.BuiltinCode != BuiltinOperator.Sub || op.Inputs.Length != 2 || op.Outputs.Length != 1) continue;
            if (BuiltinOptionsParser.Parse(BuiltinOperator.Sub, op) is not TfLiteSubParams { Activation: TfLiteFusedActivation.None }) continue;
            int a = op.Inputs[0], b = op.Inputs[1], o = op.Outputs[0];
            if (a < 0 || b < 0 || subgraph.Tensor(o).Type != TfLiteType.Float32) continue;
            subs.TryAdd((a, b), (i, o));
        }
        var graphOutputs = new HashSet<int>(sg.Outputs.ToArray());
        for (int i = 0; i < ops.Length; i++)
        {
            var op = ops[i];
            var reg = (int)op.OpcodeIndex < _opIndexToRegistration.Count ? _opIndexToRegistration[(int)op.OpcodeIndex] : null;
            if (reg?.BuiltinCode != BuiltinOperator.SquaredDifference || op.Inputs.Length != 2 || op.Outputs.Length != 1) continue;
            int o = op.Outputs[0];
            if (subgraph.Tensor(o).Type != TfLiteType.Float32 || consumers.GetValueOrDefault(o) != 1 || graphOutputs.Contains(o)) continue;
            if (subs.ContainsKey((op.Inputs[0], op.Inputs[1]))) result[o] = (op.Inputs[0], op.Inputs[1]);
        }
        return result;
    }

    private static int[] LinkSquaredReduceInput(Subgraph subgraph, BuiltinOperator code, object? builtinData, int[] inputs,
        int[] outputs, Dictionary<int, int> squareOf)
    {
        if (code == BuiltinOperator.Mul && inputs.Length == 2 && inputs[0] == inputs[1] && inputs[0] >= 0 && outputs.Length == 1
            && builtinData is TfLiteMulParams { Activation: TfLiteFusedActivation.None }
            && subgraph.Tensor(inputs[0]).Type == TfLiteType.Float32)
            squareOf[outputs[0]] = inputs[0];
        else if (code is BuiltinOperator.Mean or BuiltinOperator.Sum && inputs.Length == 2 && inputs[0] >= 0
            && squareOf.TryGetValue(inputs[0], out int x) && subgraph.Tensor(inputs[0]).Type == TfLiteType.Float32)
            return [inputs[0], inputs[1], x];
        return inputs;
    }

    /// <summary>Port of <c>InterpreterBuilder::operator()</c>.</summary>
    private readonly List<TfLiteDelegate> _delegates = [];

    /// <summary>Port of <c>InterpreterBuilder::AddDelegate</c>: applied in order when the interpreter is built.</summary>
    public InterpreterBuilder AddDelegate(TfLiteDelegate @delegate)
    {
        _delegates.Add(@delegate);
        return this;
    }

    public Interpreter Build()
    {
        var model = _model.Model;
        if (model.IsNull) throw new TfLiteException("Null pointer passed in as model.");
        if (model.Version != SupportedSchemaVersion)
            throw new TfLiteException($"Model provided has model identifier '{model.Version}', should be '{SupportedSchemaVersion}'");
        BuildLocalIndexToRegistrationMapping();

        var subgraphs = model.Subgraphs;
        if (subgraphs.Length == 0) throw new TfLiteException("No subgraph in the model.");

        var interpreter = new Interpreter(_errorReporter);
        try
        {
            interpreter.SetNumThreads(_numThreads);
            interpreter.AddSubgraphs(subgraphs.Length);
            for (int si = 0; si < subgraphs.Length; si++)
            {
                var sg = subgraphs[si];
                var modified = interpreter.Subgraph(si);
                modified.Name = sg.Name ?? "";
                modified.AddTensors(sg.Tensors.Length, out _);
                ParseTensors(sg, modified);
                modified.SetInputs(sg.Inputs.ToArray());
                modified.SetOutputs(sg.Outputs.ToArray());
                ParseNodes(sg, modified);
                var variables = new List<int>();
                for (int ti = 0; ti < modified.Tensors.Count; ti++)
                    if (modified.Tensor(ti).IsVariable) variables.Add(ti);
                modified.SetVariables(variables);
            }
            interpreter.SetSignatureDefs(ParseSignatureDefs(model));
            interpreter.Model = _model;
            // InterpreterBuilder::ApplyDelegates (user delegates added with AddDelegate, in order).
            foreach (var d in _delegates)
            {
                var ds = interpreter.ModifyGraphWithDelegate(d);
                if (ds != TfLiteStatus.Ok)
                {
                    _errorReporter.Report("Failed to apply delegates.");
                    throw new TfLiteException($"Failed to apply delegates ({ds}).", ds);
                }
            }
        }
        catch
        {
            interpreter.Dispose();
            throw;
        }
        return interpreter;
    }

    private static List<SignatureDef> ParseSignatureDefs(Model model)
    {
        var result = new List<SignatureDef>();
        var defs = model.SignatureDefs;
        for (int i = 0; i < defs.Length; i++)
        {
            var d = defs[i];
            var sd = new SignatureDef
            {
                SignatureKey = d.SignatureKey ?? "",
                SubgraphIndex = (int)d.SubgraphIndex,
            };
            var ins = d.Inputs;
            for (int k = 0; k < ins.Length; k++) sd.Inputs.Add((ins[k].Name ?? "", (int)ins[k].TensorIndex));
            var outs = d.Outputs;
            for (int k = 0; k < outs.Length; k++) sd.Outputs.Add((outs[k].Name ?? "", (int)outs[k].TensorIndex));
            result.Add(sd);
        }
        return result;
    }
}

/// <summary>Port of <c>Interpreter::SignatureDef</c>.</summary>
public sealed class SignatureDef
{
    public string SignatureKey = "";
    public int SubgraphIndex;
    /// <summary>Ordered (name, tensor index) pairs as declared in the model.</summary>
    public List<(string Name, int TensorIndex)> Inputs = [];
    public List<(string Name, int TensorIndex)> Outputs = [];
}
