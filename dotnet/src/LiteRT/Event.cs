// Port of litert/cc/litert_event.h (CPU-side events).
// Port note: on the CPU runtime, events synchronize host code with buffer producers / consumers. Managed events
// are host events (signalled by Signal()); sync-fence events wrap a pollable file descriptor (Linux sync_file,
// eventfd, ...). OpenCL / EGL events arrive with the GPU phase.
using System.Runtime.InteropServices;

namespace LiteRT;

/// <summary>Port of <c>litert::Event</c>.</summary>
public sealed class Event : IDisposable
{
    /// <summary>Port of <c>Event::Type</c> (values of <c>LiteRtEventType</c>).</summary>
    public enum EventType
    {
        Unknown = 0,
        SyncFenceFd = 1,
        OpenCl = 2,
        EglSyncFence = 3,
        EglNativeSyncFence = 4,
        Custom = 5,
    }

    private readonly ManualResetEventSlim? _host;
    private int _fd;
    private readonly bool _ownsFd;
    private object? _custom;
    private int _disposed;

    private Event(EventType type, ManualResetEventSlim? host, int fd, bool ownsFd)
    {
        Type = type;
        _host = host;
        _fd = fd;
        _ownsFd = ownsFd;
    }

    public EventType Type { get; }

    /// <summary>Port of <c>Event::CreateFromSyncFenceFd</c>.</summary>
    public static Event CreateFromSyncFenceFd(Environment env, int syncFenceFd, bool ownsFd)
    {
        if (syncFenceFd < 0) throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Invalid sync fence fd.");
        return new Event(EventType.SyncFenceFd, null, syncFenceFd, ownsFd);
    }

    /// <summary>Port of <c>Event::CreateManaged</c>: a host event, signalled with <see cref="Signal"/>.</summary>
    public static Event CreateManaged(Environment env, EventType type)
    {
        if (type is not (EventType.Custom or EventType.SyncFenceFd))
            throw new LiteRtException(LiteRtStatus.ErrorUnsupported, $"Managed {type} events need the GPU runtime.");
        return new Event(type, new ManualResetEventSlim(false), -1, false);
    }

    /// <summary>Port of <c>Event::SetCustomEvent</c>.</summary>
    public void SetCustomEvent(object customEvent)
    {
        if (Type != EventType.Custom) throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Not a custom event.");
        _custom = customEvent;
    }

    /// <summary>Port of <c>Event::GetCustomNativeEvent</c>.</summary>
    public object? GetCustomNativeEvent() => Type == EventType.Custom ? _custom
        : throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Not a custom event.");

    /// <summary>Port of <c>Event::GetSyncFenceFd</c>.</summary>
    public int GetSyncFenceFd() => Type == EventType.SyncFenceFd && _fd >= 0 ? _fd
        : throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Event has no sync fence fd.");

    /// <summary>Port of <c>Event::Wait</c> (<paramref name="timeoutMs"/> = -1 waits forever).</summary>
    public void Wait(long timeoutMs = -1)
    {
        if (_host != null)
        {
            if (!_host.Wait(timeoutMs < 0 ? Timeout.Infinite : (int)Math.Min(timeoutMs, int.MaxValue)))
                throw new LiteRtException(LiteRtStatus.ErrorTimeoutExpired, "Event wait timed out.");
            return;
        }
        if (_fd >= 0)
        {
            if (!PollFd(_fd, timeoutMs)) throw new LiteRtException(LiteRtStatus.ErrorTimeoutExpired, "Event wait timed out.");
            return;
        }
        throw new LiteRtException(LiteRtStatus.ErrorUnsupported, $"Cannot wait on a {Type} event.");
    }

    /// <summary>Port of <c>Event::Signal</c> (managed events).</summary>
    public void Signal()
    {
        if (_host == null) throw new LiteRtException(LiteRtStatus.ErrorUnsupported, "Only managed events can be signalled.");
        _host.Set();
    }

    /// <summary>Port of <c>Event::IsSignaled</c>.</summary>
    public bool IsSignaled
    {
        get
        {
            if (_host != null) return _host.IsSet;
            if (_fd >= 0) return PollFd(_fd, 0);
            throw new LiteRtException(LiteRtStatus.ErrorUnsupported, $"Cannot query a {Type} event.");
        }
    }

    /// <summary>Port of <c>Event::DupFd</c>.</summary>
    public int DupFd()
    {
        int fd = GetSyncFenceFd();
        if (!OperatingSystem.IsLinux() && !OperatingSystem.IsMacOS())
            throw new LiteRtException(LiteRtStatus.ErrorUnsupported, "DupFd needs a POSIX system.");
        int d = Native.dup(fd);
        if (d < 0) throw new LiteRtException(LiteRtStatus.ErrorRuntimeFailure, "dup failed.");
        return d;
    }

    private static bool PollFd(int fd, long timeoutMs)
    {
        if (!OperatingSystem.IsLinux() && !OperatingSystem.IsMacOS())
            throw new LiteRtException(LiteRtStatus.ErrorUnsupported, "Sync fence fds need a POSIX system.");
        var p = new Native.PollFd { fd = fd, events = Native.POLLIN };
        int r = Native.poll(ref p, 1, timeoutMs < 0 ? -1 : (int)Math.Min(timeoutMs, int.MaxValue));
        if (r < 0) throw new LiteRtException(LiteRtStatus.ErrorRuntimeFailure, "poll failed.");
        return r > 0;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _host?.Dispose();
        if (_ownsFd && _fd >= 0 && (OperatingSystem.IsLinux() || OperatingSystem.IsMacOS())) Native.close(_fd);
        _fd = -1;
    }

    private static class Native
    {
        public const short POLLIN = 1;

        [StructLayout(LayoutKind.Sequential)]
        public struct PollFd { public int fd; public short events; public short revents; }

        [DllImport("libc", SetLastError = true)] public static extern int poll(ref PollFd fds, nuint nfds, int timeout);
        [DllImport("libc", SetLastError = true)] public static extern int dup(int fd);
        [DllImport("libc", SetLastError = true)] public static extern int close(int fd);
    }
}
