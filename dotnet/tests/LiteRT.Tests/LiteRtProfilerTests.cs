// Ports of litert/runtime/profiler_test.cc (LiteRtProfilerT), litert/runtime/profiler_summarizer_test.cc,
// litert/cc/litert_profiler_test.cc (GetProfileSummary) and compiled_model_test.cc's WithProfiler /
// GetOutputTensorShapes-with-profiling cases, plus the RuntimeOptions.EnableProfiling switch.
using LiteRT.Runtime.Profiling;
using Xunit;
using LProfiler = LiteRT.Profiler;

namespace LiteRT.Tests;

public sealed class LiteRtProfilerTests
{
    private static string Upstream(string name) => Path.Combine(AppContext.BaseDirectory, "testdata", "upstream", name);

    private static void SimulateWork(int us = 10) => Thread.Sleep(TimeSpan.FromMicroseconds(Math.Max(us, 1000)));

    [Fact]
    public void ProfilerConstruction()
    {
        var profiler = new LProfiler();
        Assert.False(profiler.IsProfiling);
        Assert.Empty(profiler.GetEvents());
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, Assert.Throws<LiteRtException>(() => new LProfiler(0)).Status);
    }

    [Fact]
    public void StartStopIsProfiling()
    {
        var profiler = new LProfiler();
        Assert.False(profiler.IsProfiling);
        profiler.StartProfiling();
        Assert.True(profiler.IsProfiling);
        profiler.StopProfiling();
        Assert.False(profiler.IsProfiling);
        profiler.StartProfiling();
        Assert.True(profiler.IsProfiling);
    }

    [Fact]
    public void NoEventsWhenNotProfiling()
    {
        var profiler = new LProfiler();
        uint handle = profiler.BeginEvent("TestEvent", ProfileEventType.Default, 0, 0);
        Assert.Equal(0u, handle);
        profiler.EndEvent(handle);
        Assert.Empty(profiler.GetEvents());
    }

    [Fact]
    public void SingleEventRecording()
    {
        var profiler = new LProfiler();
        profiler.StartProfiling();
        profiler.SetCurrentEventSource(ProfiledEventSource.LiteRt);
        uint handle = profiler.BeginEvent("SingleEvent", ProfileEventType.Default, 123, 456);
        SimulateWork(100);
        profiler.EndEvent(handle);
        profiler.StopProfiling();
        var ev = Assert.Single(profiler.GetEvents());
        Assert.Equal("SingleEvent", ev.Tag);
        Assert.Equal(ProfilerEventType.Default, ev.EventType);
        Assert.Equal(123ul, ev.EventMetadata1);
        Assert.Equal(456ul, ev.EventMetadata2);
        Assert.Equal(ProfiledEventSource.LiteRt, ev.EventSource);
        Assert.True(ev.ElapsedTimeUs > 0);
    }

    [Fact]
    public void MultipleEventRecording()
    {
        var profiler = new LProfiler();
        profiler.StartProfiling();
        uint h1 = profiler.BeginEvent("Event1", ProfileEventType.Default, 1, 0);
        profiler.EndEvent(h1);
        uint h2 = profiler.BeginEvent("Event2", ProfileEventType.OperatorInvokeEvent, 2, 0);
        profiler.EndEvent(h2);
        profiler.StopProfiling();
        var events = profiler.GetEvents();
        Assert.Equal(2, events.Count);
        Assert.Equal(("Event1", 1ul), (events[0].Tag, events[0].EventMetadata1));
        Assert.Equal(("Event2", 2ul), (events[1].Tag, events[1].EventMetadata1));
        Assert.Equal(ProfilerEventType.OperatorInvokeEvent, events[1].EventType);
    }

    [Fact]
    public void EventSourceAttribution()
    {
        var profiler = new LProfiler();
        profiler.StartProfiling();
        profiler.SetCurrentEventSource(ProfiledEventSource.LiteRt);
        profiler.EndEvent(profiler.BeginEvent("LiteRT_Event", ProfileEventType.Default, 0, 0));
        profiler.SetCurrentEventSource(ProfiledEventSource.TfliteInterpreter);
        profiler.EndEvent(profiler.BeginEvent("Interpreter_Event", ProfileEventType.OperatorInvokeEvent, 0, 0));
        profiler.SetCurrentEventSource(ProfiledEventSource.TfliteInterpreter);
        profiler.EndEvent(profiler.BeginEvent("Delegate_Event", ProfileEventType.DelegateOperatorInvokeEvent, 0, 0));
        profiler.StopProfiling();
        var events = profiler.GetEvents();
        Assert.Equal(3, events.Count);
        Assert.Equal(("LiteRT_Event", ProfiledEventSource.LiteRt), (events[0].Tag, events[0].EventSource));
        Assert.Equal(("Interpreter_Event", ProfiledEventSource.TfliteInterpreter), (events[1].Tag, events[1].EventSource));
        Assert.Equal(("Delegate_Event", ProfiledEventSource.TfliteDelegate), (events[2].Tag, events[2].EventSource));
    }

    /// <summary>Upstream records no source for handle 0 (the first event), which therefore reads LiteRt.</summary>
    [Fact]
    public void FirstEventHasTheDefaultSource()
    {
        var profiler = new LProfiler();
        profiler.StartProfiling();
        profiler.SetCurrentEventSource(ProfiledEventSource.TfliteInterpreter);
        profiler.EndEvent(profiler.BeginEvent("first", ProfileEventType.Default, 0, 0));
        profiler.EndEvent(profiler.BeginEvent("second", ProfileEventType.Default, 0, 0));
        var events = profiler.GetEvents();
        Assert.Equal(ProfiledEventSource.LiteRt, events[0].EventSource);
        Assert.Equal(ProfiledEventSource.TfliteInterpreter, events[1].EventSource);
    }

    [Fact]
    public void ResetFunctionality()
    {
        var profiler = new LProfiler();
        profiler.StartProfiling();
        profiler.EndEvent(profiler.BeginEvent("EventBeforeReset", ProfileEventType.Default, 0, 0));
        profiler.StopProfiling();
        Assert.Single(profiler.GetEvents());
        profiler.Reset();
        Assert.False(profiler.IsProfiling);
        Assert.Empty(profiler.GetEvents());
        profiler.StartProfiling();
        profiler.EndEvent(profiler.BeginEvent("EventAfterReset", ProfileEventType.Default, 0, 0));
        profiler.StopProfiling();
        Assert.Equal("EventAfterReset", Assert.Single(profiler.GetEvents()).Tag);
    }

    [Fact]
    public void MaxEventsHandling()
    {
        var profiler = new LProfiler(2);
        profiler.StartProfiling();
        for (int i = 1; i <= 3; i++) profiler.EndEvent(profiler.BeginEvent($"E{i}", ProfileEventType.Default, i, 0));
        profiler.StopProfiling();
        var events = profiler.GetEvents();
        Assert.Equal(2, events.Count);
        Assert.Contains(events, e => e.Tag == "E2");
        Assert.Contains(events, e => e.Tag is "E1" or "E3");
    }

    private sealed record HookCall(ProfilerHookType Type, byte[] Data, object? UserData);

    private static void TestHook(ProfilerHookType type, ReadOnlySpan<byte> data, object? userData)
    {
        if (userData is List<HookCall> records) records.Add(new HookCall(type, data.ToArray(), userData));
    }

    [Fact]
    public void RegisterAndTriggerSingleHook()
    {
        var profiler = new LProfiler();
        var records = new List<HookCall>();
        profiler.RegisterHook(TestHook, records);
        byte[] payload = "runtime_data\0"u8.ToArray();
        profiler.TriggerHook(ProfilerHookType.RuntimeStart);
        profiler.TriggerHook(ProfilerHookType.RuntimeStop, payload);
        profiler.TriggerHook(ProfilerHookType.StopAndProcess);
        profiler.TriggerHook(ProfilerHookType.CompilerStart);
        profiler.TriggerHook(ProfilerHookType.CompilerStop);
        Assert.Equal([ProfilerHookType.RuntimeStart, ProfilerHookType.RuntimeStop, ProfilerHookType.StopAndProcess,
            ProfilerHookType.CompilerStart, ProfilerHookType.CompilerStop], records.Select(r => r.Type));
        Assert.Equal(payload, records[1].Data);
        Assert.All(records.Where((_, i) => i != 1), r => Assert.Empty(r.Data));
        Assert.All(records, r => Assert.Same(records, r.UserData));
    }

    [Fact]
    public void RegisterMultipleHooksAndNullHook()
    {
        var profiler = new LProfiler();
        var r1 = new List<HookCall>();
        var r2 = new List<HookCall>();
        profiler.RegisterHook(TestHook, r1);
        profiler.RegisterHook(null, null);
        profiler.RegisterHook(TestHook, r2);
        profiler.TriggerHook(ProfilerHookType.RuntimeStart);
        Assert.Equal(ProfilerHookType.RuntimeStart, Assert.Single(r1).Type);
        Assert.Equal(ProfilerHookType.RuntimeStart, Assert.Single(r2).Type);
        new LProfiler().TriggerHook(ProfilerHookType.StopAndProcess); // no hooks
    }

    /// <summary>profiler_summarizer_test.cc CompareWithTfliteSummarizer: one operator event of 500 us.</summary>
    [Fact]
    public void SummarizerCountsOperatorEvents()
    {
        var s = new ProfileSummarizer();
        s.Process(new ProfileEvent { Tag = "Op1", EventType = ProfileEventType.OperatorInvokeEvent, BeginTimestampUs = 1000, ElapsedTime = 500 });
        var stat = Assert.Single(s.Stats);
        Assert.Equal("Op1", stat.Key);
        Assert.Equal((1L, 500L, 500L, 500L), (stat.Value.Count, stat.Value.TotalTimeUs, stat.Value.MinTimeUs, stat.Value.MaxTimeUs));
        string output = s.GetOutputString();
        Assert.Contains("Op1", output);
        Assert.Contains("0.500", output);
        // printf layout: "%60s %10.3f %10.3f %10.3f %9.3f%% %9.3f%% %10.3f %14d   %s".
        Assert.Contains($"{"Op1",60} {"0.000",10} {"0.500",10} {"0.500",10} {"100.000",9}% {"100.000",9}% {"0.000",10} {1,14}   [Builtin]:0\n", output);
        Assert.EndsWith("\nTimings (microseconds): count=1 curr=500\nMemory (bytes): count=0\n1 nodes observed\n", output);
        Assert.StartsWith(new string('=', 69) + " Run Order " + new string('=', 70) + "\n", output);
        Assert.DoesNotContain("Delegate Statistics", output);
        s.Process(new ProfileEvent { Tag = "Op2", EventType = ProfileEventType.DelegateOperatorInvokeEvent, ElapsedTime = 7 });
        s.Process(new ProfileEvent { Tag = "Op3", EventType = ProfileEventType.DelegateProfiledOperatorInvokeEvent, ElapsedTime = 3, EventMetadata = 4 });
        Assert.Equal(["Op2", "Delegate/Op3"], s.DelegateStats.Keys.OrderByDescending(k => k.Length == 3));
        Assert.Equal(["Delegate/Op3", "Op1"], s.Stats.Keys);
        output = s.GetOutputString();
        Assert.Contains("Delegate Statistics", output);
        Assert.Contains("[Delegate]:4", output);
        Assert.Contains($"{"Op2",-80} {1,10} {"7.00",10} {7,10} {7,10} {7,10}\n", output);
    }

    /// <summary>profiler_summarizer_test.cc GetProfileSummary and litert_profiler_test.cc: the summary accumulates the
    /// events recorded since the last one, across Reset.</summary>
    [Fact]
    public void ProfileSummaryAccumulates()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Upstream("simple_model.tflite"));
        var options = Options.Create();
        options.Runtime.SetEnableProfiling(true);
        using var compiled = CompiledModel.Create(env, model, options);
        var profiler = compiled.GetProfiler()!;
        profiler.StartProfiling();
        profiler.EndEvent(profiler.BeginEvent("Op1", ProfileEventType.OperatorInvokeEvent, 0, 0));
        profiler.StopProfiling();
        Assert.Contains("Op1", profiler.GetProfileSummary());
        profiler.Reset();
        profiler.StartProfiling();
        profiler.EndEvent(profiler.BeginEvent("Op2", ProfileEventType.DelegateOperatorInvokeEvent, 0, 0));
        profiler.StopProfiling();
        Assert.Single(profiler.GetEvents());
        string summary = profiler.GetProfileSummary();
        Assert.Contains("Op2", summary);
        Assert.Contains("Op1", summary);
        Assert.Contains("nodes observed", summary);
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, Assert.Throws<LiteRtException>(() => new LProfiler().GetProfileSummary()).Status);
    }

    [Theory]
    [InlineData(null)]
    [InlineData(false)]
    public void NoProfilerWithoutEnableProfiling(bool? enable)
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Upstream("simple_model.tflite"));
        var options = Options.Create();
        if (enable is bool e) options.Runtime.SetEnableProfiling(e);
        using var compiled = CompiledModel.Create(env, model, options);
        Assert.Null(compiled.GetProfiler());
        Assert.Null(compiled.Interpreter.GetProfiler());
    }

    /// <summary>compiled_model_test.cc WithProfiler: a run records LiteRT's buffer-registration and buffer-sync events,
    /// the interpreter's Invoke and one operator event per node; the summary lists the nodes.</summary>
    [Fact]
    public void CompiledModelRunIsProfiled()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Upstream("simple_model.tflite"));
        var options = Options.Create();
        options.Runtime.SetEnableProfiling(true);
        using var compiled = CompiledModel.Create(env, model, options);
        var profiler = compiled.GetProfiler()!;
        Assert.Same(profiler, compiled.Interpreter.GetProfiler());
        var hooks = new List<HookCall>();
        profiler.RegisterHook(TestHook, hooks);
        var inputs = compiled.CreateInputBuffers();
        var outputs = compiled.CreateOutputBuffers();
        inputs[0].Write<float>([1, 2]);
        inputs[1].Write<float>([10, 20]);
        compiled.Run(inputs, outputs); // not profiling: nothing recorded
        Assert.Equal(0, profiler.NumEvents);
        profiler.StartProfiling();
        compiled.Run(inputs, outputs);
        profiler.StopProfiling();
        var got = new float[2];
        outputs[0].Read<float>(got);
        Assert.Equal([11f, 22f], got);
        var events = profiler.GetEvents();
        Assert.True(profiler.NumEvents > 2);
        var tags = events.Select(e => e.Tag).ToList();
        int reg = tags.IndexOf("LiteRT::Run[buffer registration]"), invoke = tags.IndexOf("Invoke"), sync = tags.IndexOf("LiteRT::Run[Buffer sync]");
        Assert.True(reg >= 0 && invoke > reg && sync > invoke, string.Join(", ", tags));
        var op = Assert.Single(events, e => e.EventType == ProfilerEventType.OperatorInvokeEvent);
        Assert.Equal("ADD", op.Tag);
        Assert.Equal(0ul, op.EventMetadata2); // subgraph index
        Assert.All(events, e => Assert.Equal(ProfiledEventSource.LiteRt, e.EventSource));
        Assert.Equal([ProfilerHookType.RuntimeStart, ProfilerHookType.RuntimeStop, ProfilerHookType.RuntimeStart, ProfilerHookType.RuntimeStop],
            hooks.Select(h => h.Type));
        string summary = profiler.GetProfileSummary();
        Assert.Contains("[Builtin]:0", summary);
        Assert.Contains("1 nodes observed", summary);
        foreach (var b in inputs.Concat(outputs)) b.Dispose();
        compiled.Dispose();
        Assert.Equal(ProfilerHookType.StopAndProcess, hooks[^1].Type);
    }

    /// <summary>compiled_model_test.cc: GetOutputTensorShapes records nothing until it allocates.</summary>
    [Fact]
    public void OutputLayoutsWithAllocationAreProfiled()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Upstream("simple_model.tflite"));
        var options = Options.Create();
        options.Runtime.SetEnableProfiling(true);
        using var compiled = CompiledModel.Create(env, model, options);
        var profiler = compiled.GetProfiler()!;
        profiler.StartProfiling();
        compiled.GetOutputTensorLayouts(0, updateAllocation: false);
        Assert.Equal(0, profiler.NumEvents);
        compiled.GetOutputTensorLayouts(0, updateAllocation: true);
        Assert.True(profiler.NumEvents > 0);
        Assert.Contains(profiler.GetEvents(), e => e.Tag == "AllocateTensors");
        profiler.StopProfiling();
    }
}
