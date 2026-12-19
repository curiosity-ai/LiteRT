// Port of tflite/profiling/profile_buffer_test.cc, plus interpreter profiling checks
// (subgraph.cc: "Invoke" / "AllocateTensors" default events, one OPERATOR_INVOKE_EVENT per node).
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using LiteRT.Runtime.Profiling;
using Xunit;

namespace LiteRT.Tests;

public class ProfilerTests
{
    [Fact]
    public void Empty()
    {
        var buffer = new ProfileBuffer(10, true);
        Assert.Equal(0, buffer.Size);
    }

    [Fact]
    public void AddEvent()
    {
        var buffer = new ProfileBuffer(10, true);
        uint h = buffer.BeginEvent("hello", ProfileEventType.Default, 42, 0);
        Assert.Equal(1, buffer.Size);
        var e = buffer.At(0)!.Value;
        Assert.Equal("hello", e.Tag);
        Assert.Equal(42, e.EventMetadata);
        Thread.Sleep(2);
        buffer.EndEvent(h);
        Assert.True(buffer.At(0)!.Value.ElapsedTime >= 1000);
    }

    [Fact]
    public void EndEventWithMetadata()
    {
        var buffer = new ProfileBuffer(10, true);
        uint h = buffer.BeginEvent("hello", ProfileEventType.Default, 42, 0);
        buffer.EndEvent(h, 7, 9);
        var e = buffer.At(0)!.Value;
        Assert.Equal(7, e.EventMetadata);
        Assert.Equal(9, e.ExtraEventMetadata);
    }

    [Fact]
    public void OverFlow()
    {
        const int maxSize = 4;
        var buffer = new ProfileBuffer(maxSize, true);
        string[] names = ["first", "second", "third", "fourth"];
        for (int i = 0; i < 2 * maxSize; i++)
        {
            buffer.BeginEvent(names[i % 4], ProfileEventType.Default, i, 0);
            Assert.Equal(Math.Min(i + 1, maxSize), buffer.Size);
        }
        for (int j = 0; j < buffer.Size; j++)
        {
            var e = buffer.At(j)!.Value;
            Assert.Equal(names[j % 4], e.Tag);
            Assert.Equal(j, e.EventMetadata);
        }
    }

    [Fact]
    public void DynamicIncrease()
    {
        const int maxInitial = 4;
        var buffer = new ProfileBuffer(maxInitial, true, allowDynamicExpansion: true);
        for (int i = 0; i < 2 * maxInitial; i++)
        {
            buffer.BeginEvent("e", ProfileEventType.Default, i, 0);
            Assert.Equal(i + 1, buffer.Size);
        }
        for (int j = 0; j < buffer.Size; j++) Assert.Equal(j, buffer.At(j)!.Value.EventMetadata);
    }

    [Fact]
    public void Enable()
    {
        var buffer = new ProfileBuffer(10, false);
        Assert.Equal(ProfileBuffer.InvalidEventHandle, buffer.BeginEvent("hello", ProfileEventType.Default, 0, 0));
        Assert.Equal(0, buffer.Size);
        buffer.SetEnabled(true);
        buffer.BeginEvent("hello", ProfileEventType.Default, 0, 0);
        Assert.Equal(1, buffer.Size);
    }

    [Fact]
    public void InterpreterReportsInvokeAndOperatorEvents()
    {
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, "e2e_cnn.tflite"));
        using var it = new InterpreterBuilder(model, new BuiltinOpResolver()).SetNumThreads(1).Build();
        var profiler = new BufferedProfiler(1024);
        it.SetProfiler(profiler);
        Assert.Same(profiler, it.GetProfiler());
        profiler.StartProfiling();
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        profiler.StopProfiling();
        var events = profiler.GetProfileEvents();
        Assert.Contains(events, e => e.Tag == "AllocateTensors" && e.EventType == ProfileEventType.Default);
        Assert.Single(events, e => e.Tag == "Invoke" && e.EventType == ProfileEventType.Default);
        var ops = events.Where(e => e.EventType == ProfileEventType.OperatorInvokeEvent).ToList();
        var plan = it.ExecutionPlan;
        Assert.Equal(plan.Count, ops.Count);
        var sg = it.PrimarySubgraph;
        for (int i = 0; i < plan.Count; i++)
        {
            Assert.Equal(plan[i], ops[i].EventMetadata);
            Assert.Equal(0, ops[i].ExtraEventMetadata);
            Assert.Equal(sg.NodeAndRegistration(plan[i]).Item2.OpName, ops[i].Tag);
        }
        // Profiling an invoke does not allocate once the op names are cached.
        profiler.Reset();
        profiler.StartProfiling();
        it.Invoke();
        long a0 = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 5; i++) it.Invoke();
        Assert.Equal(0, GC.GetAllocatedBytesForCurrentThread() - a0);
        it.SetProfiler(null);
        Assert.Null(it.GetProfiler());
    }
}
