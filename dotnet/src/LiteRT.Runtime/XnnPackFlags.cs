// Port of the TFLITE_XNNPACK_DELEGATE_FLAG_* constants (tflite/delegates/xnnpack/xnnpack_delegate.h) and of what the
// delegate does with them (xnnpack_delegate.cc), as far as the port reproduces it. The default mode's kernels are the
// XNNPACK delegate's arithmetic for the nodes the delegate takes; these flags decide some of that.
using LiteRT.Schema.Tflite;

namespace LiteRT.Runtime;

/// <summary>Port of the <c>TFLITE_XNNPACK_DELEGATE_FLAG_*</c> values.</summary>
[Flags]
public enum XnnPackFlags : uint
{
    None = 0,
    /// <summary>Signed 8-bit quantized inference (also the dynamic-range / int4-weight operators).</summary>
    Qs8 = 0x1,
    /// <summary>Unsigned 8-bit quantized inference.</summary>
    Qu8 = 0x2,
    /// <summary>FP16 inference for FP32 operators.</summary>
    ForceFp16 = 0x4,
    /// <summary>FULLY_CONNECTED with dynamic (runtime) float weights or bias.</summary>
    DynamicFullyConnected = 0x8,
    /// <summary>Deprecated: variable operators are always supported.</summary>
    VariableOperators = 0x10,
    TransientIndirectionBuffer = 0x20,
    EnableLatestOperators = 0x40,
    /// <summary>Deprecated: subgraph reshaping is the default.</summary>
    EnableSubgraphReshaping = 0x80,
    SlowConsistentArithmetic = 0x200,
    DisableSubgraphReshaping = 0x400,
    DisableDynamicallyQuantizedOps = 0x800,

    /// <summary><c>TfLiteXNNPackDelegateOptionsDefault().flags</c> of upstream's CPU builds (the ai-edge-litert wheel:
    /// QS8 | QU8; checked against its CompiledModel and its interpreter's default delegate).</summary>
    Default = Qs8 | Qu8,
}

/// <summary>Which flag values the port reproduces for a model.</summary>
public static class XnnPackFlagsSupport
{
    /// <summary>Flags without an effect on results: deprecated ones (always on), memory / reshaping behaviour, and
    /// ENABLE_LATEST_OPERATORS, which this delegate version reads nowhere.</summary>
    public const XnnPackFlags NoNumericEffect = XnnPackFlags.VariableOperators | XnnPackFlags.TransientIndirectionBuffer |
                                                XnnPackFlags.EnableLatestOperators | XnnPackFlags.EnableSubgraphReshaping;

    /// <summary>
    /// Null when the port reproduces upstream's results with <paramref name="flags"/> on <paramref name="model"/>,
    /// else the reason. Reproduced: <see cref="XnnPackFlags.DynamicFullyConnected"/>, the flags without numeric effect,
    /// clearing <see cref="XnnPackFlags.Qs8"/> / <see cref="XnnPackFlags.Qu8"/> for a model without (u)int8 quantized
    /// tensors, and <see cref="XnnPackFlags.ForceFp16"/> on x86-64 Linux for models whose float32 XNNPACK nodes are
    /// among the operators XnnFp16Plan covers (the default mode then runs XNNPACK's f16 subgraph; the delegate's
    /// failures on a BATCH_MATMUL with a constant right-hand side, MediaPipe's argmax pooling / unpooling and the
    /// lowered odml.scaled_dot_product_attention are reported as such). Not reproduced (the delegate then runs other
    /// kernels than the port's default mode): FORCE_FP16 on Arm64 or for float32 variable nodes, dynamically quantized
    /// FULLY_CONNECTED / CONV_2D / DEPTHWISE_CONV_2D / TRANSPOSE_CONV / BATCH_MATMUL, an odml composite reading an fp32
    /// fallback's output (XnnFp16Plan.Build reports what it finds only with the interpreter's tensors); clearing QS8 / QU8 for a model with such tensors (the builtin
    /// kernels for those nodes), SLOW_CONSISTENT_ARITHMETIC, DISABLE_SUBGRAPH_RESHAPING and
    /// DISABLE_DYNAMICALLY_QUANTIZED_OPS.
    /// </summary>
    public static string? Check(FlatBufferModel? model, XnnPackFlags flags)
    {
        const XnnPackFlags never = XnnPackFlags.SlowConsistentArithmetic | XnnPackFlags.DisableSubgraphReshaping |
                                   XnnPackFlags.DisableDynamicallyQuantizedOps;
        if ((flags & never) != 0) return $"XNNPACK flags {flags & never} are not implemented by the port.";
        const XnnPackFlags known = XnnPackFlags.Qs8 | XnnPackFlags.Qu8 | XnnPackFlags.ForceFp16 | XnnPackFlags.DynamicFullyConnected |
                                   NoNumericEffect | never;
        if ((flags & ~known) != 0) return $"Unknown XNNPACK flags 0x{(uint)(flags & ~known):x}.";
        bool fp16 = (flags & XnnPackFlags.ForceFp16) != 0, qs8 = (flags & XnnPackFlags.Qs8) != 0, qu8 = (flags & XnnPackFlags.Qu8) != 0;
        if (!fp16 && qs8 && qu8) return null;
        if (model == null) return "XNNPACK flags without QS8 / QU8 or with FORCE_FP16 need the model to check.";
        foreach (var sg in model.Model.Subgraphs)
            foreach (var t in sg.Tensors)
            {
                bool quantized = !t.Quantization.IsNull && t.Quantization.Scale.Length > 0;
                if (!qs8 && quantized && t.Type is TensorType.Int8 or TensorType.Int4)
                    return "XNNPACK flags without QS8 (int8 nodes on the builtin kernels) are not implemented by the port.";
                if (!qu8 && quantized && t.Type == TensorType.Uint8)
                    return "XNNPACK flags without QU8 (uint8 nodes on the builtin kernels) are not implemented by the port.";
            }
        if (fp16 && CheckForceFp16(model, flags) is string why) return why;
        return null;
    }

    /// <summary>FORCE_FP16 (XnnFp16Plan): the machine and the operators with float32 tensors.</summary>
    private static string? CheckForceFp16(FlatBufferModel model, XnnPackFlags flags)
    {
        var m = model.Model;
        bool anyFloat = false;
        foreach (var sg in m.Subgraphs)
            foreach (var t in sg.Tensors)
                if (t.Type == TensorType.Float32) anyFloat = true;
        if (!anyFloat) return null;
        if (Kernels.Internal.Optimized.XnnF16Native.DefaultTier == Kernels.Internal.Optimized.XnnF16Tier.None)
            return "XNNPACK's FORCE_FP16 (FP16 inference of the float32 operators) is reproduced by the port on x86-64 Linux only.";
        var codes = m.OperatorCodes;
        var buffers = m.Buffers;
        foreach (var sg in m.Subgraphs)
        {
            var tensors = sg.Tensors;
            bool IsF32(int i) => i >= 0 && tensors[i].Type == TensorType.Float32;
            bool IsConst(int i)
            {
                if (i < 0) return false;
                uint b = tensors[i].Buffer;
                if (b == 0 || b >= buffers.Length) return false;
                var buf = buffers[(int)b];
                return buf.Data.Length > 0 || buf.Offset > 1;
            }
            foreach (var op in sg.Operators)
            {
                var code = InterpreterBuilder.GetBuiltinCode(codes[(int)op.OpcodeIndex]);
                var ins = op.Inputs;
                var outs = op.Outputs;
                bool f = false;
                foreach (int i in ins) f |= IsF32(i);
                foreach (int o in outs) f |= IsF32(o);
                if (!f) continue;
                bool IsQuantizedConst(int i) => i >= 0 && IsConst(i) && tensors[i].Type is TensorType.Int8 or TensorType.Int4 or TensorType.Int2;
                switch (code)
                {
                    case BuiltinOperator.VarHandle or BuiltinOperator.ReadVariable or BuiltinOperator.AssignVariable:
                        return $"XNNPACK's FORCE_FP16 is not reproduced by the port for {BuiltinOperatorNames.Name(code)} nodes with float32 tensors.";
                    case BuiltinOperator.FullyConnected or BuiltinOperator.Conv2D or BuiltinOperator.DepthwiseConv2D or BuiltinOperator.BatchMatmul
                        when ins.Length >= 2 && IsF32(ins[0]) && IsQuantizedConst(ins[1]):
                    case BuiltinOperator.TransposeConv when ins.Length >= 3 && IsF32(ins[2]) && IsQuantizedConst(ins[1]):
                        return $"XNNPACK's FORCE_FP16 is not reproduced by the port for a dynamically quantized {BuiltinOperatorNames.Name(code)} " +
                               "(float input, integer weights: XNNPACK's qd8 convert of the f16 input).";
                    case BuiltinOperator.Custom when codes[(int)op.OpcodeIndex].CustomCode is "MaxPoolingWithArgmax2D" or "MaxUnpooling2D":
                        return "XNNPACK's delegate fails with FORCE_FP16 on MediaPipe's MaxPoolingWithArgmax2D / MaxUnpooling2D (fp32-only " +
                               "argmax pooling / unpooling nodes); upstream's CompiledModel fails too.";
                    case BuiltinOperator.BatchMatmul when ins.Length == 2 && IsF32(ins[0]) && IsF32(ins[1]) && IsConst(ins[1]):
                        // Upstream: xnn_define_batch_matrix_multiply rejects the fp16 left-hand side with the FP32 static
                        // (PACK_TO_FP16) right-hand side, so the delegate, and the CompiledModel, fail.
                        return "XNNPACK's delegate fails with FORCE_FP16 on a BATCH_MATMUL with a constant float right-hand side " +
                               "(xnn_define_batch_matrix_multiply: fp16 x fp32 static weights); upstream's CompiledModel fails too.";
                }
            }
        }
        return null;
    }
}
