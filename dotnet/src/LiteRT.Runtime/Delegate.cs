// Port of the delegate interface of tflite/core/c/common.h (TfLiteDelegate, TfLiteDelegateFlags,
// TfLiteDelegateParams, kTfLiteNullBufferHandle).
// Port note: the C struct of function pointers plus `data_` becomes an abstract class; a delegate keeps its own
// state in fields of the derived class.
namespace LiteRT.Runtime;

/// <summary>Port of <c>TfLiteDelegateFlags</c>.</summary>
[Flags]
public enum TfLiteDelegateFlags : long
{
    None = 0,
    /// <summary>The delegate can handle dynamic-sized tensors (it re-prepares on resize).</summary>
    AllowDynamicTensors = 1,
    /// <summary>Requires AllowDynamicTensors: the runtime propagates shapes before the delegate kernel's Prepare.</summary>
    RequirePropagatedShapes = 2,
    /// <summary>The delegate profiles per operator (the runtime does not add an event per delegate node).</summary>
    PerOperatorProfiling = 4,
    /// <summary>Hint that the whole graph is delegated to this delegate (skips the pre-delegation Prepare pass).</summary>
    HintFullyDelegatedToSingleDelegate = 8,
}

/// <summary>Port of <c>TfLiteDelegate</c>.</summary>
public abstract class TfLiteDelegate
{
    public TfLiteDelegateFlags Flags { get; protected set; }

    /// <summary>
    /// Invoked by ModifyGraphWithDelegate with the delegate view of the context (GetExecutionPlan,
    /// GetNodeAndRegistration, ReplaceNodeSubsetsWithDelegateKernels and PreviewDelegatePartitioning are available).
    /// </summary>
    public abstract TfLiteStatus Prepare(TfLiteContext context);

    /// <summary>Copies the delegate's buffer for <paramref name="bufferHandle"/> into <paramref name="tensor"/>'s CPU data.</summary>
    public virtual TfLiteStatus CopyFromBufferHandle(TfLiteContext context, int bufferHandle, TfLiteTensor tensor) =>
        TfLiteStatus.DelegateDataNotFound;

    /// <summary>Copies <paramref name="tensor"/>'s CPU data into the delegate's buffer for <paramref name="bufferHandle"/>.</summary>
    public virtual TfLiteStatus CopyToBufferHandle(TfLiteContext context, int bufferHandle, TfLiteTensor tensor) =>
        TfLiteStatus.DelegateDataNotFound;

    /// <summary>Frees the buffer handle; sets it to <see cref="TfLiteConstants.NullBufferHandle"/>.</summary>
    public virtual void FreeBufferHandle(TfLiteContext context, ref int bufferHandle) =>
        bufferHandle = TfLiteConstants.NullBufferHandle;
}

/// <summary>
/// Port of <c>TfLiteDelegateParams</c>: the node subset a delegate kernel replaces. It is the delegate node's
/// <see cref="TfLiteNode.BuiltinData"/>; upstream also hands it to the kernel's init function as its buffer.
/// </summary>
public sealed class TfLiteDelegateParams
{
    public required TfLiteDelegate Delegate { get; init; }
    public required int[] NodesToReplace { get; init; }
    public required int[] InputTensors { get; init; }
    public required int[] OutputTensors { get; init; }
}
