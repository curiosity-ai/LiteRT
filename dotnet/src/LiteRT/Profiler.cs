// Port of litert/runtime/profiler.{h,cc} (LiteRtProfilerT) with litert/cc/litert_profiler.h (litert::Profiler) and the
// checks of litert/c/litert_profiler.cc; the event types of litert/c/litert_profiler_event.h and
// litert/c/litert_profiler_types.h; and litert/runtime/profiler_summarizer.{h,cc} (LiteRtProfileSummarizer).
// Port notes: tags are .NET strings (immutable, so the profiler keeps no copies of them); the memory-usage fields of
// an event are not recorded (zero; the port's ProfileBuffer does not call memory::GetMemoryUsage); builtin kernels
// have no profiling_string, so a node's type in the summary is its tag.
using System.Globalization;
using System.Text;
using RP = LiteRT.Runtime.Profiling;

namespace LiteRT;

/// <summary>Port of <c>LiteRtProfilerEventType</c> (the values of <c>tflite::Profiler::EventType</c>).</summary>
[Flags]
public enum ProfilerEventType : ulong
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

/// <summary>Port of <c>ProfiledEventSource</c>.</summary>
public enum ProfiledEventSource
{
    LiteRt,
    TfliteInterpreter,
    TfliteDelegate,
}

/// <summary>Port of <c>LiteRtMemoryUsage</c>.</summary>
public readonly record struct MemoryUsage(ulong TotalAllocatedBytes, ulong InUseAllocatedBytes, ulong PrivateFootprintBytes);

/// <summary>Port of <c>ProfiledEventData</c>.</summary>
public readonly record struct ProfiledEventData(
    string Tag, ProfilerEventType EventType, ulong StartTimestampUs, ulong ElapsedTimeUs, MemoryUsage BeginMemUsage,
    MemoryUsage EndMemUsage, ulong EventMetadata1, ulong EventMetadata2, ProfiledEventSource EventSource);

/// <summary>Port of <c>LiteRtHookType</c>.</summary>
public enum ProfilerHookType
{
    RuntimeStart = 0,
    RuntimeStop = 1,
    CompilerStart = 2,
    CompilerStop = 3,
    StopAndProcess = 4,
}

/// <summary>Port of <c>LiteRtHook</c>: called with the hook type, its payload and the registered user data.</summary>
public delegate void ProfilerHook(ProfilerHookType type, ReadOnlySpan<byte> data, object? userData);

/// <summary>
/// Port of <c>LiteRtProfilerT</c> / <c>litert::Profiler</c>: a TFLite profiler that records events in a
/// <see cref="RP.ProfileBuffer"/> while profiling is on, tags each with its source and summarizes the operator events.
/// A <see cref="CompiledModel"/> created with <c>RuntimeOptions.SetEnableProfiling(true)</c> owns one
/// (<see cref="CompiledModel.GetProfiler"/>), attached to its interpreter.
/// </summary>
public sealed class Profiler : RP.Profiler
{
    /// <summary>Upstream's default <c>max_num_events</c>.</summary>
    public const int DefaultMaxNumEvents = 1024 * 10;

    private readonly RP.ProfileBuffer _buffer;
    private bool _profilingEnabled;
    private ProfiledEventSource _currentEventSource = ProfiledEventSource.LiteRt;
    // Event handle -> source of the events begun while profiling (cleared by StartProfiling / Reset).
    private readonly Dictionary<uint, ProfiledEventSource> _activeEventSources = [];
    private readonly ProfileSummarizer _summarizer = new();
    private int _lastProcessedEventIndex;
    private readonly List<(ProfilerHook? Hook, object? UserData)> _hooks = [];
    private readonly Lock _hooksLock = new();
    private readonly CompiledModel? _compiledModel;

    /// <summary>Port of <c>LiteRtCreateProfiler(size)</c>: a profiler holding up to <paramref name="maxNumEvents"/>
    /// events. Throws <see cref="LiteRtStatus.ErrorInvalidArgument"/> unless the size is positive.</summary>
    public Profiler(int maxNumEvents = DefaultMaxNumEvents)
    {
        if (maxNumEvents <= 0) throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "profiler size must be positive.");
        _buffer = new RP.ProfileBuffer((uint)maxNumEvents, enabled: false);
    }

    internal Profiler(int maxNumEvents, CompiledModel compiledModel) : this(maxNumEvents) => _compiledModel = compiledModel;

    /// <inheritdoc/>
    public override uint BeginEvent(string tag, RP.ProfileEventType eventType, long eventMetadata1, long eventMetadata2)
    {
        if (!_profilingEnabled) return 0; // an invalid handle
        uint handle = _buffer.BeginEvent(tag, eventType, eventMetadata1, eventMetadata2);
        if (handle != 0)
        {
            var source = _currentEventSource;
            if (eventType is RP.ProfileEventType.DelegateOperatorInvokeEvent or RP.ProfileEventType.DelegateProfiledOperatorInvokeEvent)
                source = ProfiledEventSource.TfliteDelegate;
            _activeEventSources[handle] = source;
        }
        return handle;
    }

    /// <inheritdoc/>
    public override void EndEvent(uint eventHandle)
    {
        if (!_profilingEnabled) return;
        _buffer.EndEvent(eventHandle);
    }

    /// <inheritdoc/>
    public override void AddEvent(string tag, RP.ProfileEventType eventType, ulong metric, long eventMetadata1, long eventMetadata2)
    {
        if (!_profilingEnabled) return;
        _buffer.AddEvent(tag, eventType, metric, eventMetadata1, eventMetadata2);
    }

    /// <summary>Port of <c>StartProfiling</c>: clears the previous events and starts recording.</summary>
    public void StartProfiling()
    {
        _buffer.Reset();
        _activeEventSources.Clear();
        _currentEventSource = ProfiledEventSource.LiteRt;
        _profilingEnabled = true;
        _buffer.SetEnabled(true);
    }

    /// <summary>Port of <c>StopProfiling</c>: no new events are recorded; the recorded ones stay.</summary>
    public void StopProfiling()
    {
        _profilingEnabled = false;
        _buffer.SetEnabled(false);
    }

    /// <summary>Port of <c>Reset</c>: clears the events. As upstream's, it does not change <see cref="IsProfiling"/>,
    /// but the buffer stops recording until the next <see cref="StartProfiling"/> (ProfileBuffer::Reset disables it).</summary>
    public void Reset()
    {
        _buffer.Reset();
        _activeEventSources.Clear();
        _currentEventSource = ProfiledEventSource.LiteRt;
        _lastProcessedEventIndex = 0;
    }

    /// <summary>Port of <c>IsProfiling</c>.</summary>
    public bool IsProfiling => _profilingEnabled;

    /// <summary>Port of <c>GetNumEvents</c>.</summary>
    public int NumEvents => _buffer.Size;

    /// <summary>Port of <c>GetEvents</c> / <c>GetProfiledEvents</c>: the recorded events, oldest first. Port of
    /// upstream's lookup too: an event's source is the one recorded under its position's handle (LiteRt when none).</summary>
    public IReadOnlyList<ProfiledEventData> GetEvents()
    {
        var result = new ProfiledEventData[_buffer.Size];
        for (int i = 0; i < result.Length; i++)
        {
            var e = _buffer.At(i)!.Value;
            result[i] = new ProfiledEventData(e.Tag, (ProfilerEventType)e.EventType, e.BeginTimestampUs, e.ElapsedTime, default, default,
                unchecked((ulong)e.EventMetadata), unchecked((ulong)e.ExtraEventMetadata),
                _activeEventSources.GetValueOrDefault((uint)i, ProfiledEventSource.LiteRt));
        }
        return result;
    }

    /// <summary>Port of <c>SetCurrentEventSource</c>: the source of the events begun from now on (delegate operator
    /// events are always <see cref="ProfiledEventSource.TfliteDelegate"/>).</summary>
    public void SetCurrentEventSource(ProfiledEventSource eventSource) => _currentEventSource = eventSource;

    /// <summary>
    /// Port of <c>litert::Profiler::GetProfileSummary()</c>: the operator statistics of every event recorded since the
    /// last summary, accumulated over the profiler's life (LiteRtProfileSummarizer). Throws
    /// <see cref="LiteRtStatus.ErrorInvalidArgument"/> for a profiler without a compiled model.
    /// </summary>
    public string GetProfileSummary()
    {
        if (_compiledModel == null)
            throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "No compiled model associated with profiler.");
        int size = _buffer.Size;
        for (int i = _lastProcessedEventIndex; i < size; i++) _summarizer.Process(_buffer.At(i)!.Value);
        if (size > _lastProcessedEventIndex) _lastProcessedEventIndex = size;
        return _summarizer.GetOutputString();
    }

    /// <summary>Port of <c>GetProfiledEventsString</c>.</summary>
    public string GetProfiledEventsString()
    {
        var sb = new StringBuilder();
        foreach (var e in GetEvents())
            sb.Append(CultureInfo.InvariantCulture,
                $"tag:{e.Tag} type:{(ulong)e.EventType} source:{(int)e.EventSource} start time:{e.StartTimestampUs} elapsed time:{e.ElapsedTimeUs} begin mem usage:{e.BeginMemUsage.TotalAllocatedBytes} end mem usage:{e.EndMemUsage.TotalAllocatedBytes} meta1:{e.EventMetadata1} meta2:{e.EventMetadata2}\n");
        return sb.ToString();
    }

    /// <summary>Port of <c>RegisterHook</c> (a null hook is kept and skipped).</summary>
    public void RegisterHook(ProfilerHook? hook, object? userData)
    {
        lock (_hooksLock) _hooks.Add((hook, userData));
    }

    /// <summary>Port of <c>TriggerHook</c>: calls every registered hook, in registration order.</summary>
    public void TriggerHook(ProfilerHookType type, ReadOnlySpan<byte> data = default)
    {
        lock (_hooksLock)
            for (int i = 0; i < _hooks.Count; i++)
                _hooks[i].Hook?.Invoke(type, data, _hooks[i].UserData);
    }

    internal ProfileSummarizer Summarizer => _summarizer;
}

/// <summary>Port of <c>litert::profiling::OpStat</c>.</summary>
internal sealed class OpStat
{
    public long Count;
    public long TotalTimeUs;
    public long MinTimeUs = -1;
    public long MaxTimeUs = -1;
    public long FirstRunTimeUs;

    public void Update(long timeUs)
    {
        if (Count == 0)
        {
            FirstRunTimeUs = timeUs;
            MinTimeUs = timeUs;
            MaxTimeUs = timeUs;
        }
        else
        {
            MinTimeUs = Math.Min(MinTimeUs, timeUs);
            MaxTimeUs = Math.Max(MaxTimeUs, timeUs);
        }
        TotalTimeUs += timeUs;
        Count++;
    }
}

/// <summary>Port of <c>litert::profiling::LiteRtProfileSummarizer</c>.</summary>
internal sealed class ProfileSummarizer
{
    private sealed class NodeInfo
    {
        public string NodeType = "";
        public string NodeName = "";
        public long FirstStartTimeUs;
        public long FirstExecutionTimeUs;
        public long TotalTimeUs;
        public int Count;
    }

    // std::map<std::string, OpStat>: ordered by key bytes.
    private readonly SortedDictionary<string, OpStat> _stats = new(StringComparer.Ordinal);
    private readonly SortedDictionary<string, OpStat> _delegateStats = new(StringComparer.Ordinal);
    private readonly List<NodeInfo> _nodeStats = [];
    private readonly Dictionary<string, int> _nodeIndexMap = [];

    public IReadOnlyDictionary<string, OpStat> Stats => _stats;
    public IReadOnlyDictionary<string, OpStat> DelegateStats => _delegateStats;

    private static OpStat Stat(SortedDictionary<string, OpStat> map, string key)
    {
        if (!map.TryGetValue(key, out var s)) map[key] = s = new OpStat();
        return s;
    }

    private NodeInfo Node(string key, string type, string name, in RP.ProfileEvent e)
    {
        if (!_nodeIndexMap.TryGetValue(key, out int index))
        {
            _nodeStats.Add(new NodeInfo
            {
                NodeType = type, NodeName = name, FirstStartTimeUs = (long)e.BeginTimestampUs, FirstExecutionTimeUs = (long)e.ElapsedTime,
            });
            _nodeIndexMap[key] = index = _nodeStats.Count - 1;
        }
        return _nodeStats[index];
    }

    /// <summary>Port of <c>ProcessProfiles</c> for one event.</summary>
    public void Process(in RP.ProfileEvent e)
    {
        long elapsed = (long)e.ElapsedTime;
        if (e.EventType == RP.ProfileEventType.OperatorInvokeEvent)
        {
            long nodeIndex = e.EventMetadata, subgraphIndex = e.ExtraEventMetadata;
            // Port note: upstream appends "/" + the registration's profiling_string, which no port kernel has.
            string type = e.Tag;
            Stat(_stats, type).Update(elapsed);
            var node = Node($"{subgraphIndex}-[Builtin]:{nodeIndex}", type, $"[Builtin]:{nodeIndex}", e);
            node.TotalTimeUs += elapsed;
            node.Count++;
        }
        else if (e.EventType == RP.ProfileEventType.DelegateOperatorInvokeEvent)
        {
            Stat(_delegateStats, e.Tag).Update(elapsed);
        }
        else if (e.EventType == RP.ProfileEventType.DelegateProfiledOperatorInvokeEvent)
        {
            string opName = "Delegate/" + e.Tag;
            Stat(_delegateStats, opName).Update(elapsed);
            Stat(_stats, opName).Update(elapsed);
            long nodeIndex = e.EventMetadata, subgraphIndex = e.ExtraEventMetadata;
            var node = Node($"{subgraphIndex}-{opName}:{nodeIndex}", opName, $"[Delegate]:{nodeIndex}", e);
            node.TotalTimeUs += elapsed;
            node.Count++;
        }
    }

    private static string Header(string title, int totalWidth)
    {
        string label = $" {title} ";
        int remaining = Math.Max(0, totalWidth - label.Length);
        int left = remaining / 2, right = remaining - left;
        return new string('=', left) + label + new string('=', right) + "\n";
    }

    private static string F(double v, int precision) => v.ToString("F" + precision.ToString(CultureInfo.InvariantCulture), CultureInfo.InvariantCulture);

    // printf "%60s %10s %10s %10s %10s %10s %10s %14s   %s\n"
    private static string NodeHeaderLine() =>
        $"{"[node type]",60} {"[start]",10} {"[first]",10} {"[avg ms]",10} {"[%]",10} {"[cdf%]",10} {"[mem KB]",10} {"[times called]",14}   [Name]\n";

    private void AppendNodes(StringBuilder output, IEnumerable<NodeInfo> nodes, long minStartTimeUs, double safeTotalTimeUs)
    {
        double cdfUs = 0;
        foreach (var node in nodes)
        {
            cdfUs += node.TotalTimeUs;
            double avgMs = (double)node.TotalTimeUs / node.Count / 1000.0;
            double startMs = node.FirstStartTimeUs >= minStartTimeUs ? (double)(node.FirstStartTimeUs - minStartTimeUs) / 1000.0 : 0.0;
            double firstMs = node.FirstExecutionTimeUs / 1000.0;
            double pct = node.TotalTimeUs / safeTotalTimeUs * 100.0;
            double cdfPct = cdfUs / safeTotalTimeUs * 100.0;
            // "%60s %10.3f %10.3f %10.3f %9.3f%% %9.3f%% %10.3f %14d   %s\n"
            output.Append(CultureInfo.InvariantCulture,
                $"{node.NodeType,60} {F(startMs, 3),10} {F(firstMs, 3),10} {F(avgMs, 3),10} {F(pct, 3),9}% {F(cdfPct, 3),9}% {F(0.0, 3),10} {node.Count,14}   {node.NodeName}\n");
        }
    }

    /// <summary>Port of <c>GetOutputString</c>.</summary>
    public string GetOutputString()
    {
        var output = new StringBuilder();
        long totalTimeUs = 0;
        foreach (var node in _nodeStats) totalTimeUs += node.TotalTimeUs;
        double safeTotalTimeUs = totalTimeUs > 0 ? totalTimeUs : 1.0;
        long minStartTimeUs = long.MaxValue;
        foreach (var node in _nodeStats)
            if (node.FirstStartTimeUs > 0 && node.FirstStartTimeUs < minStartTimeUs) minStartTimeUs = node.FirstStartTimeUs;
        if (minStartTimeUs == long.MaxValue) minStartTimeUs = 0;

        // 1. Run Order
        output.Append(Header("Run Order", 150)).Append(NodeHeaderLine());
        AppendNodes(output, _nodeStats, minStartTimeUs, safeTotalTimeUs);

        // 2. Top by Computation Time (stable sort, longest first)
        output.Append('\n').Append(Header("Top by Computation Time", 150)).Append(NodeHeaderLine());
        AppendNodes(output, _nodeStats.OrderByDescending(n => n.TotalTimeUs), minStartTimeUs, safeTotalTimeUs);

        output.Append(CultureInfo.InvariantCulture, $"\nNumber of nodes executed: {_nodeStats.Count}\n\n").Append(Header("Summary by node type", 130));
        // "%60s %10s %10s %10s %10s %10s %14s\n"
        output.Append($"{"[Node type]",60} {"[count]",10} {"[avg ms]",10} {"[avg %]",10} {"[cdf %]",10} {"[mem KB]",10} {"[times called]",14}\n");
        double cdf = 0;
        foreach (var (name, stat) in _stats.OrderByDescending(kv => kv.Value.TotalTimeUs))
        {
            cdf += stat.TotalTimeUs;
            double avgMs = (double)stat.TotalTimeUs / stat.Count / 1000.0;
            double pct = stat.TotalTimeUs / safeTotalTimeUs * 100.0;
            double cdfPct = cdf / safeTotalTimeUs * 100.0;
            int nodeCount = 0;
            foreach (var node in _nodeStats) if (node.NodeType == name) nodeCount++;
            // "%60s %10d %10.3f %9.3f%% %9.3f%% %10.3f %14" PRId64 "\n"
            output.Append(CultureInfo.InvariantCulture,
                $"{name,60} {nodeCount,10} {F(avgMs, 3),10} {F(pct, 3),9}% {F(cdfPct, 3),9}% {F(0.0, 3),10} {stat.Count,14}\n");
        }

        // 4. Delegate Statistics (optional)
        if (_delegateStats.Count > 0)
        {
            output.Append('\n').Append(Header("Delegate Statistics", 135));
            // "%-80s %10s %10s %10s %10s %10s\n"
            output.Append($"{"Op Name",-80} {"Count",10} {"Avg(us)",10} {"Min(us)",10} {"Max(us)",10} {"Total(us)",10}\n");
            foreach (var (name, stat) in _delegateStats)
            {
                double avg = (double)stat.TotalTimeUs / stat.Count;
                output.Append(CultureInfo.InvariantCulture,
                    $"{name,-80} {stat.Count,10} {F(avg, 2),10} {stat.MinTimeUs,10} {stat.MaxTimeUs,10} {stat.TotalTimeUs,10}\n");
            }
        }

        // 5. Timings
        output.Append(CultureInfo.InvariantCulture,
            $"\nTimings (microseconds): count={_nodeStats.Count} curr={totalTimeUs}\nMemory (bytes): count=0\n{_nodeStats.Count} nodes observed\n");
        return output.ToString();
    }
}
