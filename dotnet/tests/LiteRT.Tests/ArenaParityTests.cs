// Arena-size parity with upstream: tests/golden/arena_sizes.json holds the size of the non-persistent arena
// upstream's interpreter (builtin kernels) commits for each single-subgraph golden model
// (tools/golden/arena_sizes.py). The port runs the same ArenaPlanner over the same tensors, so its arena may
// only be smaller: by up to one alignment unit at the end, or by the kernel scratch that upstream keeps in
// arena temporaries and the port keeps in OpData (im2col, hybrid quantization buffers).
using System.Text.Json;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using Xunit;

namespace LiteRT.Tests;

public class ArenaParityTests
{
    private static readonly string GoldenDir = Path.Combine(AppContext.BaseDirectory, "golden");

    public static TheoryData<string, long> Models()
    {
        var data = new TheoryData<string, long>();
        var path = Path.Combine(GoldenDir, "arena_sizes.json");
        foreach (var kv in JsonSerializer.Deserialize<Dictionary<string, long>>(File.ReadAllText(path))!)
            if (File.Exists(Path.Combine(GoldenDir, kv.Key + ".tflite"))) data.Add(kv.Key, kv.Value);
        return data;
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void ArenaIsNotLargerThanUpstream(string name, long upstreamArena)
    {
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenDir, name + ".tflite"));
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).SetNumThreads(1).Build();
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        var (arena, _) = it.GetMemoryAllocInfo();
        Assert.True(arena <= upstreamArena, $"{name}: arena {arena} B > upstream {upstreamArena} B");
    }
}
