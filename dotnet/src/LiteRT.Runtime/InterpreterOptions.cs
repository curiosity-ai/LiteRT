// Port of tflite/interpreter_options.h.
namespace LiteRT.Runtime;

/// <summary>Port of <c>tflite::InterpreterOptions</c> (experimental runtime options, applied with
/// <see cref="Interpreter.ApplyOptions"/>).</summary>
public sealed class InterpreterOptions
{
    /// <summary>Keep every intermediate tensor alive (debugging); disables arena memory reuse.</summary>
    public bool PreserveAllTensors { get; set; }

    /// <summary>Release dynamic intermediate tensors once the last op that uses them has run.</summary>
    public bool EnsureDynamicTensorsAreReleased { get; set; }

    /// <summary>Size threshold (bytes) of <see cref="OptimizeMemoryForLargeTensors"/>; 0 when disabled.</summary>
    public int DynamicAllocationForLargeTensors { get; private set; }

    /// <summary>
    /// Port of <c>OptimizeMemoryForLargeTensors</c>: intermediate tensors of at least <paramref name="value"/>
    /// bytes are allocated just before the op that produces them and released after their last use, instead of
    /// being planned in the arena (lower peak memory, some latency cost). Also enables
    /// <see cref="EnsureDynamicTensorsAreReleased"/>.
    /// </summary>
    public void OptimizeMemoryForLargeTensors(int value = 1 << 20)
    {
        if (value > 0)
        {
            DynamicAllocationForLargeTensors = value;
            EnsureDynamicTensorsAreReleased = true;
        }
    }

    /// <summary>Port of <c>SetDisableDelegateClustering</c>: delegates partition the graph without clustering
    /// independent nodes (<c>Subgraph::DisableDelegateClustering</c>).</summary>
    public bool DisableDelegateClustering { get; set; }

    /// <summary>Port of <c>SetCompressQuantizationZeroPoints</c>: the <see cref="InterpreterBuilder"/> stores a
    /// per-channel quantization whose zero points are all identical with a single zero point (the kernels broadcast it).
    /// Takes effect only through the builder's options (the tensors are parsed when the interpreter is built).</summary>
    public bool CompressQuantizationZeroPoints { get; set; }

    /// <summary>
    /// Port note (no upstream equivalent): requantize int8 CONV_2D / DEPTHWISE_CONV_2D / FULLY_CONNECTED / ADD / SUB / MUL
    /// outputs with the reference kernels' fixed-point MultiplyByQuantizedMultiplier, bit-exact with
    /// upstream's builtin kernels. The default (false) uses XNNPACK's fp32 requantization
    /// (<c>(float)acc · scale</c>, round half to even), the arithmetic of upstream's default CPU path, which
    /// is faster and differs from the builtin kernels by at most one quantization step per op.
    /// Null keeps the process default (<see cref="CpuBackendContext.DefaultExactRequantization"/>).
    /// </summary>
    public bool? ExactRequantization { get; set; }

    /// <summary>
    /// The XNNPACK delegate flags of upstream's default CPU path that the default mode follows (CpuOptions::SetXNNPackFlags);
    /// null keeps <see cref="XnnPackFlags.Default"/>. <see cref="Interpreter.ApplyOptions"/> refuses values the port does
    /// not reproduce for the model (<see cref="XnnPackFlagsSupport.Check"/>). With
    /// <see cref="XnnPackFlags.DynamicFullyConnected"/> a float FULLY_CONNECTED with runtime weights or bias runs
    /// XNNPACK's arithmetic; without it the builtin kernel's, as upstream's default delegate leaves such nodes to it.
    /// </summary>
    public XnnPackFlags? XnnPackFlags { get; set; }

    public InterpreterOptions Clone() => (InterpreterOptions)MemberwiseClone();
}
