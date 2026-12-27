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
    /// and clearing <see cref="XnnPackFlags.Qs8"/> / <see cref="XnnPackFlags.Qu8"/> for a model without (u)int8
    /// quantized tensors. Not reproduced (the delegate then runs other kernels than the port's default mode):
    /// FORCE_FP16 for a model with float32 tensors (XNNPACK's f16 kernels), clearing QS8 / QU8 for a model with such
    /// tensors (the builtin kernels for those nodes), SLOW_CONSISTENT_ARITHMETIC, DISABLE_SUBGRAPH_RESHAPING and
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
                if (fp16 && t.Type == TensorType.Float32)
                    return "XNNPACK's FORCE_FP16 (FP16 inference of the float32 operators) is not implemented by the port.";
                bool quantized = !t.Quantization.IsNull && t.Quantization.Scale.Length > 0;
                if (!qs8 && quantized && t.Type is TensorType.Int8 or TensorType.Int4)
                    return "XNNPACK flags without QS8 (int8 nodes on the builtin kernels) are not implemented by the port.";
                if (!qu8 && quantized && t.Type == TensorType.Uint8)
                    return "XNNPACK flags without QU8 (uint8 nodes on the builtin kernels) are not implemented by the port.";
            }
        return null;
    }
}
