// Port of TfLiteContext (tflite/core/c/common.h). The function-pointer table of the C
// struct becomes methods that forward to the owning Subgraph.
namespace LiteRT.Runtime;

public sealed class TfLiteContext
{
    private readonly Subgraph _subgraph;

    internal TfLiteContext(Subgraph subgraph) => _subgraph = subgraph;

    public Subgraph Subgraph => _subgraph;

    /// <summary><c>context->tensors</c>. The list may grow (AddTensors); don't cache it across calls that add tensors.</summary>
    public List<TfLiteTensor> Tensors => _subgraph.TensorsInternal;

    public int TensorsSize => _subgraph.TensorsInternal.Count;

    public TfLiteTensor GetTensor(int index) => _subgraph.TensorsInternal[index];

    /// <summary><c>context->ResizeTensor</c>. Takes ownership of <paramref name="newSize"/>.</summary>
    public TfLiteStatus ResizeTensor(TfLiteTensor tensor, int[] newSize) => _subgraph.ResizeTensor(tensor, newSize);
    public TfLiteStatus ResizeTensorLike(TfLiteTensor tensor, ReadOnlySpan<int> dims) => _subgraph.ResizeTensorLike(tensor, dims);

    /// <summary><c>context->AddTensors</c>.</summary>
    public TfLiteStatus AddTensors(int tensorsToAdd, out int firstNewTensorIndex) =>
        _subgraph.AddTensors(tensorsToAdd, out firstNewTensorIndex);

    /// <summary><c>context->ReportError</c>.</summary>
    public void ReportError(string message) => _subgraph.ReportError(message);

    /// <summary><c>context->recommended_num_threads</c>.</summary>
    public int RecommendedNumThreads => _subgraph.RecommendedNumThreads;

    /// <summary>Port of <c>CpuBackendContext::GetFromContext</c>.</summary>
    public CpuBackendContext CpuBackendContext => _subgraph.CpuBackendContext;

    /// <summary><c>context->allow_fp32_relax_to_fp16</c>.</summary>
    public bool AllowFp32RelaxToFp16 { get; internal set; }

    // ---- delegate context (valid only inside TfLiteDelegate.Prepare, like upstream's SwitchToDelegateContext) ----

    /// <summary><c>context->GetExecutionPlan</c>: node indices in execution order (a copy).</summary>
    public int[] GetExecutionPlan() => _subgraph.GetExecutionPlanForDelegate();

    /// <summary><c>context->GetNodeAndRegistration</c>.</summary>
    public (TfLiteNode Node, TfLiteRegistration Registration) GetNodeAndRegistration(int nodeIndex) =>
        _subgraph.GetNodeAndRegistrationForDelegate(nodeIndex);

    /// <summary><c>context->ReplaceNodeSubsetsWithDelegateKernels</c>.</summary>
    public TfLiteStatus ReplaceNodeSubsetsWithDelegateKernels(TfLiteRegistration registration, IReadOnlyList<int> nodesToReplace,
        TfLiteDelegate @delegate) => _subgraph.ReplaceNodeSubsetsWithDelegateKernels(registration, nodesToReplace, @delegate);

    /// <summary><c>context->PreviewDelegatePartitioning</c>.</summary>
    public TfLiteStatus PreviewDelegatePartitioning(IReadOnlyList<int> nodesToReplace, out List<TfLiteDelegateParams> partitions) =>
        _subgraph.PreviewDelegatePartitioning(nodesToReplace, out partitions);

    /// <summary>Access to sibling subgraphs (control-flow ops).</summary>
    public IReadOnlyList<Subgraph> Subgraphs => _subgraph.Subgraphs;
}
