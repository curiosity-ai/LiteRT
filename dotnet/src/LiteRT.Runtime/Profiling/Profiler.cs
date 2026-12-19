// Ports of tflite/core/api/profiler.h (Profiler, EventType), tflite/core/subgraph.h (SubgraphAwareProfiler),
// tflite/profiling/profile_buffer.{h,cc} (ProfileEvent, ProfileBuffer) and tflite/profiling/buffered_profiler.h.
// Port note: ProfileEvent memory-usage fields (memory::GetMemoryUsage) are not recorded. EventSourceProfiler is a
// .NET addition: it forwards events to an EventSource ("LiteRT") for dotnet-trace / PerfView / EventListener.
using System.Diagnostics;
using System.Diagnostics.Tracing;

namespace LiteRT.Runtime.Profiling;

/// <summary>Port of <c>tflite::Profiler::EventType</c>.</summary>
[Flags]
public enum ProfileEventType : ulong
{
    Default = 1,
    OperatorInvokeEvent = 1 << 1,
    DelegateOperatorInvokeEvent = 1 << 2,
    DelegateProfiledOperatorInvokeEvent = 1 << 3,
    GeneralRuntimeInstrumentationEvent = 1 << 4,
    TelemetryEvent = 1 << 5,
    TelemetryReportSettings = 1 << 6,
    TelemetryDelegateEvent = 1 << 7,
    TelemetryDelegateReportSettings = 1 << 8,
}

/// <summary>Port of <c>tflite::Profiler</c>. Event tags are interned strings (op names, "Invoke", ...).</summary>
public abstract class Profiler
{
    public abstract uint BeginEvent(string tag, ProfileEventType eventType, long eventMetadata1, long eventMetadata2);
    public uint BeginEvent(string tag, ProfileEventType eventType, long eventMetadata) => BeginEvent(tag, eventType, eventMetadata, 0);
    public abstract void EndEvent(uint eventHandle);
    public virtual void EndEvent(uint eventHandle, long eventMetadata1, long eventMetadata2) => EndEvent(eventHandle);
    public void AddEvent(string tag, ProfileEventType eventType, ulong elapsedTime, long eventMetadata) =>
        AddEvent(tag, eventType, elapsedTime, eventMetadata, 0);
    public virtual void AddEvent(string tag, ProfileEventType eventType, ulong metric, long eventMetadata1, long eventMetadata2) { }
}

/// <summary>Port of <c>Subgraph::SubgraphAwareProfiler</c>: passes the subgraph index as the second metadata.</summary>
internal sealed class SubgraphAwareProfiler(Profiler profiler, long subgraphIndex) : Profiler
{
    public Profiler Inner => profiler;
    public override uint BeginEvent(string tag, ProfileEventType eventType, long eventMetadata1, long eventMetadata2) =>
        profiler.BeginEvent(tag, eventType, eventMetadata1, subgraphIndex);
    public override void EndEvent(uint eventHandle) => profiler.EndEvent(eventHandle);
    public override void EndEvent(uint eventHandle, long eventMetadata1, long eventMetadata2) =>
        profiler.EndEvent(eventHandle, eventMetadata1, eventMetadata2);
    public override void AddEvent(string tag, ProfileEventType eventType, ulong metric, long eventMetadata1, long eventMetadata2) =>
        profiler.AddEvent(tag, eventType, metric, eventMetadata1, subgraphIndex);
}

/// <summary>Port of <c>tflite::profiling::ProfileEvent</c>.</summary>
public struct ProfileEvent
{
    public string Tag;
    public ulong BeginTimestampUs;
    /// <summary>Elapsed time in microseconds (or the metric of an AddEvent).</summary>
    public ulong ElapsedTime;
    public ProfileEventType EventType;
    public long EventMetadata;
    public long ExtraEventMetadata;
}

/// <summary>Port of <c>tflite::profiling::ProfileBuffer</c>: a ring buffer of events (no allocation per event).</summary>
public sealed class ProfileBuffer
{
    public const uint InvalidEventHandle = uint.MaxValue - 1;

    private bool _enabled;
    private uint _currentIndex;
    private ProfileEvent[] _events;
    private readonly bool _allowDynamicExpansion;

    public ProfileBuffer(uint maxNumEntries, bool enabled, bool allowDynamicExpansion = false)
    {
        _enabled = enabled;
        _events = new ProfileEvent[maxNumEntries];
        _allowDynamicExpansion = allowDynamicExpansion;
    }

    private static ulong NowMicros() => (ulong)(Stopwatch.GetTimestamp() / (Stopwatch.Frequency / 1_000_000.0));

    public uint BeginEvent(string tag, ProfileEventType eventType, long eventMetadata1, long eventMetadata2)
    {
        if (!_enabled) return InvalidEventHandle;
        ulong timestamp = NowMicros();
        var (index, drop) = GetNextEntryIndex();
        if (drop) return (uint)index;
        ref var e = ref _events[index];
        e.Tag = tag;
        e.EventType = eventType;
        e.EventMetadata = eventMetadata1;
        e.ExtraEventMetadata = eventMetadata2;
        e.BeginTimestampUs = timestamp;
        e.ElapsedTime = 0;
        _currentIndex++;
        return (uint)index;
    }

    public void SetEnabled(bool enabled) => _enabled = enabled;

    public void EndEvent(uint eventHandle, long? eventMetadata1 = null, long? eventMetadata2 = null)
    {
        if (!_enabled || eventHandle == InvalidEventHandle || eventHandle > _currentIndex) return;
        uint maxSize = (uint)_events.Length;
        if (_currentIndex > maxSize + eventHandle) return;
        ref var e = ref _events[eventHandle % maxSize];
        e.ElapsedTime = NowMicros() - e.BeginTimestampUs;
        if (eventMetadata1 is { } m1) e.EventMetadata = m1;
        if (eventMetadata2 is { } m2) e.ExtraEventMetadata = m2;
    }

    public void AddEvent(string tag, ProfileEventType eventType, ulong elapsedTime, long eventMetadata1, long eventMetadata2)
    {
        if (!_enabled) return;
        var (index, drop) = GetNextEntryIndex();
        if (drop) return;
        ref var e = ref _events[index];
        e.Tag = tag;
        e.EventType = eventType;
        e.EventMetadata = eventMetadata1;
        e.ExtraEventMetadata = eventMetadata2;
        e.BeginTimestampUs = 0;
        e.ElapsedTime = elapsedTime;
        _currentIndex++;
    }

    public int Size => _currentIndex >= _events.Length ? _events.Length : (int)_currentIndex;

    public void Reset()
    {
        _enabled = false;
        _currentIndex = 0;
    }

    /// <summary>Port of <c>At</c>: events in recording order (oldest first once the ring has wrapped).</summary>
    public ProfileEvent? At(int index)
    {
        if (index < 0 || index >= Size) return null;
        uint maxSize = (uint)_events.Length;
        uint start = _currentIndex > maxSize ? _currentIndex % maxSize : maxSize;
        return _events[(index + start) % maxSize];
    }

    private (int Index, bool Drop) GetNextEntryIndex()
    {
        int index = (int)(_currentIndex % (uint)_events.Length);
        if (_currentIndex == 0 || index != 0) return (index, false);
        if (!_allowDynamicExpansion) return ((int)_currentIndex, true); // "Dropping ProfileBuffer event."
        Array.Resize(ref _events, (int)_currentIndex * 2);
        return ((int)_currentIndex, false);
    }
}

/// <summary>Port of <c>tflite::profiling::BufferedProfiler</c>.</summary>
public class BufferedProfiler : Profiler
{
    private readonly ProfileBuffer _buffer;
    private const ulong SupportedEventTypes = ~(ulong)(ProfileEventType.GeneralRuntimeInstrumentationEvent | ProfileEventType.TelemetryEvent |
        ProfileEventType.TelemetryReportSettings | ProfileEventType.TelemetryDelegateEvent | ProfileEventType.TelemetryDelegateReportSettings);

    public BufferedProfiler(uint maxNumInitialEntries, bool allowDynamicBufferIncrease = false) =>
        _buffer = new ProfileBuffer(maxNumInitialEntries, enabled: false, allowDynamicBufferIncrease);

    private static bool ShouldAddEvent(ProfileEventType t) => ((ulong)t & SupportedEventTypes) != 0;

    public override uint BeginEvent(string tag, ProfileEventType eventType, long eventMetadata1, long eventMetadata2) =>
        ShouldAddEvent(eventType) ? _buffer.BeginEvent(tag, eventType, eventMetadata1, eventMetadata2) : ProfileBuffer.InvalidEventHandle;

    public override void EndEvent(uint eventHandle) => _buffer.EndEvent(eventHandle);

    public override void EndEvent(uint eventHandle, long eventMetadata1, long eventMetadata2) =>
        _buffer.EndEvent(eventHandle, eventMetadata1, eventMetadata2);

    public override void AddEvent(string tag, ProfileEventType eventType, ulong elapsedTime, long eventMetadata1, long eventMetadata2)
    {
        if (ShouldAddEvent(eventType)) _buffer.AddEvent(tag, eventType, elapsedTime, eventMetadata1, eventMetadata2);
    }

    public void StartProfiling() => _buffer.SetEnabled(true);
    public void StopProfiling() => _buffer.SetEnabled(false);
    public void Reset() => _buffer.Reset();

    public List<ProfileEvent> GetProfileEvents()
    {
        var r = new List<ProfileEvent>(_buffer.Size);
        for (int i = 0; i < _buffer.Size; i++) r.Add(_buffer.At(i)!.Value);
        return r;
    }
}

/// <summary>Forwards profiler events to the "LiteRT" <see cref="EventSource"/> (start / stop pairs per event).</summary>
public sealed class EventSourceProfiler : Profiler
{
    public override uint BeginEvent(string tag, ProfileEventType eventType, long eventMetadata1, long eventMetadata2)
    {
        var log = LiteRtEventSource.Log;
        if (!log.IsEnabled()) return ProfileBuffer.InvalidEventHandle;
        if (eventType == ProfileEventType.OperatorInvokeEvent) log.OperatorStart(tag, eventMetadata1, eventMetadata2);
        else log.RegionStart(tag, (long)eventType, eventMetadata1, eventMetadata2);
        return (uint)eventType;
    }

    public override void EndEvent(uint eventHandle)
    {
        if (eventHandle == ProfileBuffer.InvalidEventHandle) return;
        if (eventHandle == (uint)ProfileEventType.OperatorInvokeEvent) LiteRtEventSource.Log.OperatorStop();
        else LiteRtEventSource.Log.RegionStop();
    }
}

[EventSource(Name = "LiteRT")]
internal sealed class LiteRtEventSource : EventSource
{
    public static readonly LiteRtEventSource Log = new();

    [Event(1, Level = EventLevel.Informational, Opcode = EventOpcode.Start)]
    public void OperatorStart(string op, long nodeIndex, long subgraphIndex) => WriteEvent(1, op, nodeIndex, subgraphIndex);

    [Event(2, Level = EventLevel.Informational, Opcode = EventOpcode.Stop)]
    public void OperatorStop() => WriteEvent(2);

    [Event(3, Level = EventLevel.Informational, Opcode = EventOpcode.Start)]
    public void RegionStart(string tag, long eventType, long metadata1, long metadata2) => WriteEvent(3, tag, eventType, metadata1, metadata2);

    [Event(4, Level = EventLevel.Informational, Opcode = EventOpcode.Stop)]
    public void RegionStop() => WriteEvent(4);
}
