// Port of tflite/delegates/gpu/common/selectors/operation_selector.cc (GPUOperationFromNode), for the port's tasks.
using LiteRT.Gpu.Common;

namespace LiteRT.Gpu.Tasks;

public static class OperationSelector
{
    private static readonly Dictionary<OperationType, Func<Node, GpuOperation>> Extra = [];

    /// <summary>Registers the task for an operation type (tasks beyond elementwise plug in here).</summary>
    public static void Register(OperationType type, Func<Node, GpuOperation> factory) => Extra[type] = factory;

    public static GpuOperation FromNode(Node node)
    {
        if (Extra.TryGetValue(node.Type, out var f)) return f(node);
        return node.Type switch
        {
            OperationType.Abs or OperationType.Add or OperationType.Copy or OperationType.Cos or OperationType.Div
                or OperationType.Elu or OperationType.Exp or OperationType.Floor or OperationType.Gelu
                or OperationType.HardSwish or OperationType.Log or OperationType.Maximum or OperationType.Minimum
                or OperationType.Mul or OperationType.Neg or OperationType.Pow or OperationType.Relu or OperationType.Rsqrt
                or OperationType.Sigmoid or OperationType.Sign or OperationType.Sin or OperationType.Sqrt
                or OperationType.Square or OperationType.SquaredDiff or OperationType.Sub or OperationType.Tanh
                => new ElementwiseOperation(node),
            _ => throw new GpuDelegateException($"No GPU task for {node.Type}."),
        };
    }
}
