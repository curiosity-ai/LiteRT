// Port of litert/cc/litert_custom_op_kernel.h and litert/runtime/custom_op_dispatcher.cc.
using LiteRT.Runtime;

namespace LiteRT;

/// <summary>
/// Port of <c>litert::CustomOpKernel</c>: a user kernel for a model's custom op, registered with
/// <see cref="Options.AddCustomOpKernel(CustomOpKernel)"/>. The runtime calls <see cref="Init"/> with the op's
/// custom options, <see cref="GetOutputLayouts"/> when shapes are (re)planned and <see cref="Run"/> on every
/// inference, with host-memory tensor buffers that view the interpreter's tensors.
/// </summary>
public abstract class CustomOpKernel
{
    public abstract string OpName { get; }
    public abstract int OpVersion { get; }
    public abstract void Init(ReadOnlySpan<byte> initData);
    /// <summary>Fills <paramref name="outputLayouts"/> (one per output) from the input layouts.</summary>
    public abstract void GetOutputLayouts(IReadOnlyList<Layout> inputLayouts, Layout[] outputLayouts);
    public abstract void Run(IReadOnlyList<TensorBuffer> inputs, IReadOnlyList<TensorBuffer> outputs);
    public abstract void Destroy();
}

/// <summary>Port of <c>CustomOpDispatcher</c>: adapts a <see cref="CustomOpKernel"/> to an interpreter registration.</summary>
internal static unsafe class CustomOpDispatcher
{
    private sealed class NodeState
    {
        public TensorBuffer[] Inputs = [];
        public TensorBuffer[] Outputs = [];
    }

    public static TfLiteRegistration Create(CustomOpKernel kernel) => new()
    {
        CustomName = kernel.OpName,
        Init = (c, n, buffer) =>
        {
            var data = buffer.ToArray();
            Wrap(() => kernel.Init(data));
            return new NodeState();
        },
        Free = (c, d) =>
        {
            if (d is NodeState s) foreach (var b in s.Inputs.Concat(s.Outputs)) b.Dispose();
            Wrap(kernel.Destroy);
        },
        Prepare = (c, n) =>
        {
            var layouts = new Layout[n.Inputs.Length];
            for (int i = 0; i < layouts.Length; i++) layouts[i] = new Layout((int[])c.GetTensor(n.Inputs[i]).Dims.Clone());
            var outLayouts = new Layout[n.Outputs.Length];
            Wrap(() => kernel.GetOutputLayouts(layouts, outLayouts));
            for (int i = 0; i < outLayouts.Length; i++)
            {
                if (outLayouts[i].Dimensions == null) throw new TfLiteException($"{kernel.OpName}: output layout {i} not set.");
                var s = c.ResizeTensor(c.GetTensor(n.Outputs[i]), (int[])outLayouts[i].Dimensions.Clone());
                if (s != TfLiteStatus.Ok) return s;
            }
            return TfLiteStatus.Ok;
        },
        Invoke = (c, n) =>
        {
            var st = (NodeState)n.UserData!;
            Refresh(c, n.Inputs, ref st.Inputs);
            Refresh(c, n.Outputs, ref st.Outputs);
            Wrap(() => kernel.Run(st.Inputs, st.Outputs));
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>Host-memory buffers over the node's tensors; rebuilt only when a tensor's storage or shape changed.</summary>
    private static void Refresh(TfLiteContext c, int[] tensors, ref TensorBuffer[] buffers)
    {
        if (buffers.Length != tensors.Length) buffers = new TensorBuffer[tensors.Length];
        for (int i = 0; i < tensors.Length; i++)
        {
            var t = c.GetTensor(tensors[i]);
            var b = buffers[i];
            if (b != null && b.Pointer == t.Data && b.Size == t.Bytes && b.TensorType.Layout.Equals(new Layout(t.Dims))) continue;
            b?.Dispose();
            buffers[i] = TensorBuffer.CreateFromHostMemory(new RankedTensorType((ElementType)t.Type, new Layout((int[])t.Dims.Clone())),
                t.Data, t.Bytes);
        }
    }

    private static void Wrap(Action a)
    {
        try { a(); }
        catch (LiteRtException e) { throw new TfLiteException(e.Message); }
    }
}
