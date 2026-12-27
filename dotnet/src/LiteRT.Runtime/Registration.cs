// Port of TfLiteRegistration (tflite/core/c/common.h).
using LiteRT.Schema.Tflite;

namespace LiteRT.Runtime;

public delegate object? KernelInitFn(TfLiteContext context, TfLiteNode node, ReadOnlySpan<byte> buffer);
public delegate void KernelFreeFn(TfLiteContext context, object? userData);
public delegate TfLiteStatus KernelPrepareFn(TfLiteContext context, TfLiteNode node);
public delegate TfLiteStatus KernelInvokeFn(TfLiteContext context, TfLiteNode node);

/// <summary>Port of <c>TfLiteRegistration</c>.</summary>
public sealed class TfLiteRegistration
{
    public KernelInitFn? Init;
    public KernelFreeFn? Free;
    public KernelPrepareFn? Prepare;
    public KernelInvokeFn? Invoke;
    public BuiltinOperator BuiltinCode;
    public string? CustomName;
    public int Version = 1;
    public TfLiteInPlaceOp InplaceOperator;

    public TfLiteRegistration Clone() => (TfLiteRegistration)MemberwiseClone();

    /// <summary>Port of <c>GetTFLiteOpName</c>.</summary>
    public string OpName => BuiltinCode switch
    {
        BuiltinOperator.Custom => CustomName ?? "UnknownCustomOp",
        BuiltinOperator.Delegate when CustomName != null => CustomName,
        _ => BuiltinOperatorNames.Name(BuiltinCode),
    };
}
