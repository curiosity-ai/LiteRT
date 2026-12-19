using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using Xunit;

namespace LiteRT.Tests;

/// <summary>
/// The Invoke hot path must not allocate managed memory (CLAUDE.md): every golden model is run
/// single-threaded until warm and the allocated bytes of further invokes must be zero.
/// </summary>
public class AllocationTests
{
    private static readonly string GoldenDir = Path.Combine(AppContext.BaseDirectory, "golden");

    // Ops whose output shape depends on input values, and control flow, which (like upstream)
    // re-plans subgraph memory and resizes tensors on every invoke.
    private static readonly string[] DynamicByNature =
    [
        "if_", "while_", "where_indices", "segment_sum", "unsorted_segment", "resource_variable",
        "fill_range", "broadcast_args", "gather", "scatter_nd", "reverse_sequence", "floor_div_int32", "unique",
    ];

    public static IEnumerable<object[]> Models() =>
        Directory.GetFiles(GoldenDir, "*.tflite").Select(Path.GetFileNameWithoutExtension)
            .Where(n => !DynamicByNature.Any(p => n!.StartsWith(p)))
            .Order().Select(n => new object[] { n! });

    [Theory]
    [MemberData(nameof(Models))]
    public void InvokeDoesNotAllocate(string name)
    {
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenDir, name + ".tflite"));
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).SetNumThreads(1).Build();
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        for (int i = 0; i < 50; i++) it.Invoke();
        // Take the best of a few rounds: tiered JIT can allocate once while it swaps in optimized code.
        long best = long.MaxValue;
        for (int round = 0; round < 4 && best > 0; round++)
        {
            long a0 = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < 10; i++) it.Invoke();
            best = Math.Min(best, GC.GetAllocatedBytesForCurrentThread() - a0);
        }
        Assert.Equal(0, best);
    }
}
