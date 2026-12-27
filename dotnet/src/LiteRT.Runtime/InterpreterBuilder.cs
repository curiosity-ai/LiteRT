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

    private readonly InterpreterOptions? _options;

    public InterpreterBuilder(FlatBufferModel model, IOpResolver resolver, IErrorReporter? errorReporter = null)
    {
        _model = model;
        _resolver = resolver;
        _errorReporter = errorReporter ?? new DefaultErrorReporter { WriteToStderr = true };
    }

    /// <summary>Port of the constructor with <c>options_experimental</c>: a copy of <paramref name="options"/> shapes
    /// how the model is read (<see cref="InterpreterOptions.CompressQuantizationZeroPoints"/>) and is applied to the
    /// interpreter it builds (<c>ApplyOptionsImpl</c>).</summary>
    public InterpreterBuilder(FlatBufferModel model, IOpResolver resolver, IErrorReporter? errorReporter, InterpreterOptions? options)
        : this(model, resolver, errorReporter)
    {
        _options = options?.Clone();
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
        // If all of the zero points are the same, a single value is stored (guarded by an experimental option for
        // compatibility with delegates that may assume per-channel zero-point arrays).
        bool allZeroPointsSame = false;
        if (_options is { CompressQuantizationZeroPoints: true } && zp.Length > 0)
        {
            allZeroPointsSame = true;
            for (int i = 1; i < zp.Length && allZeroPointsSame; i++) allZeroPointsSame &= zp[i] == zp[0];
        }
        var affine = new TfLiteAffineQuantization
        {
            Scale = scale.ToArray(),
            ZeroPoint = new int[allZeroPointsSame ? 1 : zp.Length],
            QuantizedDimension = qd,
        };
        for (int i = 0; i < affine.ZeroPoint.Length; i++) affine.ZeroPoint[i] = (int)zp[i];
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
            int numAddSpecializations = 0;
            if (_specializations != null)
                foreach (var spec in _specializations)
                    if (spec.SignatureKey.Length > 0) numAddSpecializations++;
            interpreter.SetNumThreads(_numThreads);
            interpreter.AddSubgraphs(subgraphs.Length + numAddSpecializations);
            interpreter.Model = _model;
            if (_options != null && interpreter.ApplyOptions(_options) != TfLiteStatus.Ok)
                throw new TfLiteException("Failed to apply the interpreter options.");
            for (int si = 0; si < subgraphs.Length; si++) BuildSubgraph(subgraphs[si], interpreter.Subgraph(si));
            // The XNNPACK delegate reads the "reduced_precision_support" metadata (Subgraph::GetModelMetadata).
            if (ReducedPrecision.AllowsFp16(_model.GetMetadata(ReducedPrecision.Key)))
                for (int si = 0; si < interpreter.SubgraphsSize; si++) interpreter.Subgraph(si).ReducedPrecisionFp16 = true;
            var signatureDefs = ParseSignatureDefs(model);
            if (_specializations != null) ApplySubgraphSpecializations(interpreter, signatureDefs, subgraphs.Length, _specializations);
            interpreter.SetSignatureDefs(signatureDefs);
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
            // Apply the interpreter options again for dynamic allocation (the tensors exist now).
            if (_options is { DynamicAllocationForLargeTensors: > 0 }) interpreter.ApplyOptions(_options);
        }
        catch
        {
            interpreter.Dispose();
            throw;
        }
        return interpreter;
    }

    /// <summary>Port of <c>BuildSubgraph</c>: parses the flatbuffer subgraph into <paramref name="modified"/> (tensors,
    /// inputs / outputs, nodes, variables, name).</summary>
    private void BuildSubgraph(Schema.Tflite.SubGraph sg, Subgraph modified)
    {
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

    /// <summary>
    /// Port of <c>InterpreterBuilder::SubgraphSpecialization</c>: an instance of a flatbuffer subgraph with other shapes.
    /// Add mode (a <see cref="SignatureKey"/>): a new subgraph parsed from the source, exposed as a new SignatureDef with
    /// the names of <see cref="SourceSignatureKey"/> (or of the source subgraph's signature, else placeholder names).
    /// Replace mode (no key): the source subgraph itself.
    /// </summary>
    public sealed class SubgraphSpecialization
    {
        /// <summary>Index of the flatbuffer subgraph to specialize.</summary>
        public int SourceSubgraphIndex;
        /// <summary>Add mode: key of the new SignatureDef. Empty selects Replace mode.</summary>
        public string SignatureKey = "";
        /// <summary>Add mode: SignatureDef whose input / output names the new SignatureDef mirrors. Optional.</summary>
        public string SourceSignatureKey = "";
        /// <summary>(position in the subgraph's inputs, new dims). Inputs that are not listed keep their shape.</summary>
        public List<(int Position, int[] Dims)> InputDims = [];
        /// <summary>(tensor index, new dims) for other tensors, set without running Prepare. A constant may only be
        /// listed together with an entry in <see cref="ConstantOverrides"/> (or with its own dims).</summary>
        public List<(int TensorIndex, int[] Dims)> TensorDims = [];
        /// <summary>(tensor index, new contents) for dense constants; copied into memory owned by the subgraph.</summary>
        public List<(int TensorIndex, byte[] Bytes)> ConstantOverrides = [];
    }

    private List<SubgraphSpecialization>? _specializations;

    /// <summary>Port of <c>SetSubgraphSpecializations</c>: the specializations to apply when the interpreter is built
    /// (replaces earlier ones; an empty list clears them).</summary>
    public InterpreterBuilder SetSubgraphSpecializations(IEnumerable<SubgraphSpecialization> specializations)
    {
        var list = specializations.ToList();
        _specializations = list.Count == 0 ? null : list;
        return this;
    }

    private TfLiteException SpecializationError(string message)
    {
        _errorReporter.Report(message);
        return new TfLiteException(message);
    }

    /// <summary>Port of <c>ApplySubgraphSpecializations</c>.</summary>
    private void ApplySubgraphSpecializations(Interpreter interpreter, List<SignatureDef> signatureDefs, int numModelSubgraphs,
        List<SubgraphSpecialization> specializations)
    {
        var subgraphs = _model.Model.Subgraphs;
        int nextSubgraphIndex = numModelSubgraphs;

        // Keys must not collide with each other or with the model's own signatures.
        for (int i = 0; i < specializations.Count; i++)
        {
            string key = specializations[i].SignatureKey;
            if (key.Length == 0) continue;
            foreach (var existing in signatureDefs)
                if (existing.SignatureKey == key)
                    throw SpecializationError($"Subgraph specialization key '{key}' collides with an existing signature.");
            for (int j = 0; j < i; j++)
                if (specializations[j].SignatureKey == key)
                    throw SpecializationError($"Subgraph specialization key '{key}' is used more than once.");
        }

        foreach (var spec in specializations)
        {
            int sourceIndex = spec.SourceSubgraphIndex;
            if (sourceIndex < 0 || sourceIndex >= numModelSubgraphs)
                throw SpecializationError($"Subgraph specialization source index {sourceIndex} is out of range [0, {numModelSubgraphs}).");
            bool isAdd = spec.SignatureKey.Length > 0;
            Subgraph target;
            int targetIndex = sourceIndex;
            if (isAdd)
            {
                targetIndex = nextSubgraphIndex++;
                target = interpreter.Subgraph(targetIndex);
                BuildSubgraph(subgraphs[sourceIndex], target);
            }
            else
            {
                target = interpreter.Subgraph(sourceIndex);
            }
            int numTensors = target.Tensors.Count;

            // Constant contents first: an entry may also change the tensor's dims (taken from TensorDims), which
            // resizing a read-only tensor cannot do.
            foreach (var (tensorIndex, bytes) in spec.ConstantOverrides)
            {
                if (tensorIndex < 0 || tensorIndex >= numTensors)
                    throw SpecializationError($"Subgraph specialization tensor index {tensorIndex} is out of range for subgraph {sourceIndex}.");
                var tensor = target.Tensor(tensorIndex);
                // A constant stored in an external buffer has no data yet and is not read-only at this point; it is only
                // known by its external buffer id.
                bool isExternalConstant = target.ExternalTensorBufferIds.ContainsKey(tensorIndex);
                if ((tensor.AllocationType != TfLiteAllocationType.MmapRo && !isExternalConstant) || tensor.IsVariable
                    || tensor.Sparsity != null || tensor.Type is TfLiteType.String or TfLiteType.Resource or TfLiteType.Variant)
                    throw SpecializationError($"Subgraph specialization cannot override tensor {tensorIndex} of subgraph {sourceIndex}: not a dense constant.");
                int[] dims = (int[])tensor.Dims.Clone();
                foreach (var (dimsIndex, newDims) in spec.TensorDims)
                    if (dimsIndex == tensorIndex) dims = (int[])newDims.Clone();
                // The copy is owned by the subgraph (the tensor's allocation owner keeps it alive); 16 bytes of padding
                // like SetTensorParametersReadOnly's aligned copies.
                const int ExtraAllocationBytes = 16;
                var buffer = GC.AllocateArray<byte>(bytes.Length + ExtraAllocationBytes, pinned: true);
                bytes.CopyTo(buffer, 0);
                try
                {
                    fixed (byte* data = buffer)
                        target.SetTensorParametersReadOnly(tensorIndex, tensor.Type, tensor.Name, dims, tensor.Quantization, data,
                            bytes.Length, buffer);
                }
                catch (TfLiteException)
                {
                    throw SpecializationError($"Subgraph specialization failed to override constant tensor {tensorIndex} of subgraph {sourceIndex}.");
                }
                // SetTensorParametersReadOnly keeps the previous size when the type and dims are unchanged in upstream;
                // the contents' size is the tensor's size.
                tensor.Bytes = bytes.Length;
                // The tensor no longer aliases the model buffer: its contents must not be loaded from the external
                // buffer later.
                target.ExternalTensorBufferIds.Remove(tensorIndex);
            }

            foreach (var (tensorIndex, dims) in spec.TensorDims)
            {
                if (tensorIndex < 0 || tensorIndex >= numTensors)
                    throw SpecializationError($"Subgraph specialization tensor index {tensorIndex} is out of range for subgraph {sourceIndex}.");
                var tensor = target.Tensor(tensorIndex);
                // A constant whose contents were not overridden above, including one that is still to be loaded from an
                // external buffer of a fixed size.
                if (tensor.AllocationType == TfLiteAllocationType.MmapRo || target.ExternalTensorBufferIds.ContainsKey(tensorIndex))
                {
                    if (!tensor.Dims.AsSpan().SequenceEqual(dims))
                        throw SpecializationError($"Subgraph specialization cannot reshape constant tensor {tensorIndex} of subgraph {sourceIndex} without new contents.");
                    continue;
                }
                // ResizeInputTensor only records the new dims of this one tensor; it does not propagate them.
                if (target.ResizeInputTensor(tensorIndex, dims) != TfLiteStatus.Ok)
                    throw SpecializationError($"Subgraph specialization failed to resize tensor {tensorIndex} of subgraph {sourceIndex}.");
            }

            var inputTensors = target.Inputs;
            foreach (var (inputPosition, dims) in spec.InputDims)
            {
                if (inputPosition < 0 || inputPosition >= inputTensors.Count)
                    throw SpecializationError($"Subgraph specialization input position {inputPosition} is out of range for subgraph {sourceIndex} with {inputTensors.Count} inputs.");
                if (target.ResizeInputTensor(inputTensors[inputPosition], dims) != TfLiteStatus.Ok)
                    throw SpecializationError($"Subgraph specialization failed to resize input {inputPosition} of subgraph {sourceIndex}.");
            }

            if (!isAdd) continue;

            // Mirror the source signature's aliases. Tensor indices are identical in the clone because it was parsed
            // from the same flatbuffer subgraph.
            var newDef = new SignatureDef { SignatureKey = spec.SignatureKey, SubgraphIndex = targetIndex };
            SignatureDef? sourceDef = null;
            foreach (var existing in signatureDefs)
            {
                if (spec.SourceSignatureKey.Length > 0)
                {
                    if (existing.SignatureKey == spec.SourceSignatureKey)
                    {
                        sourceDef = existing;
                        break;
                    }
                }
                else if (existing.SubgraphIndex == sourceIndex)
                {
                    sourceDef = existing;
                    break;
                }
            }
            if (spec.SourceSignatureKey.Length > 0 && sourceDef == null)
                throw SpecializationError($"Subgraph specialization source signature '{spec.SourceSignatureKey}' not found.");
            if (sourceDef != null)
            {
                if (sourceDef.SubgraphIndex != sourceIndex)
                    throw SpecializationError($"Subgraph specialization source signature '{sourceDef.SignatureKey}' does not refer to subgraph {sourceIndex}.");
                newDef.Inputs = [.. sourceDef.Inputs];
                newDef.Outputs = [.. sourceDef.Outputs];
            }
            else
            {
                // No SignatureDef to mirror: name the aliases like Interpreter::CreatePlaceholderSignatureDef does (the
                // tensor's name, else input<i> / output<i>); optional (-1) entries have no tensor.
                static void AddAliases(Subgraph target, IReadOnlyList<int> indices, string prefix, List<(string, int)> aliases)
                {
                    for (int i = 0; i < indices.Count; i++)
                    {
                        int tensorIndex = indices[i];
                        if (tensorIndex < 0 || tensorIndex >= target.Tensors.Count) continue;
                        string? name = target.Tensor(tensorIndex).Name;
                        aliases.Add((string.IsNullOrEmpty(name) ? prefix + i : name, tensorIndex));
                    }
                }
                AddAliases(target, target.Inputs, "input", newDef.Inputs);
                AddAliases(target, target.Outputs, "output", newDef.Outputs);
            }
            signatureDefs.Add(newDef);
        }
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
