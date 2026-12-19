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

    public InterpreterOptions Clone() => (InterpreterOptions)MemberwiseClone();
}
