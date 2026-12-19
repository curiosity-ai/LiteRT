// Port of tflite/kernels/cpu_backend_context.{h,cc} and cpu_backend_threadpool.h.
// Port note: ruy/gemmlowp/pthreadpool thread pools are replaced by WorkerPool, a persistent
// spin-then-block fork-join pool. Task partitioning is deterministic in *what* each task
// computes, so results never depend on which thread ran a task.
using System.Runtime.CompilerServices;

namespace LiteRT.Runtime;

/// <summary>Work split into contiguous ranges of [0, total): task t runs [total*t/n, total*(t+1)/n).</summary>
public interface IRangeTask
{
    void Run(long start, long end);
}

public sealed class CpuBackendContext : IDisposable
{
    private int _maxNumThreads = -1;
    private WorkerPool? _pool;

    /// <summary>-1 means "use all logical cores" (upstream default for CompiledModel CPU).</summary>
    public int MaxNumThreads
    {
        get => _maxNumThreads;
        set
        {
            _maxNumThreads = value;
            if (_pool != null && _pool.Size != EffectiveNumThreads)
            {
                _pool.Dispose();
                _pool = null;
            }
        }
    }

    /// <summary>Process default of <see cref="ExactRequantization"/>: true when the environment variable
    /// <c>LITERT_EXACT_REQUANTIZATION</c> is <c>1</c>.</summary>
    public static bool DefaultExactRequantization { get; set; } =
        System.Environment.GetEnvironmentVariable("LITERT_EXACT_REQUANTIZATION") == "1";

    /// <summary>See <see cref="InterpreterOptions.ExactRequantization"/>; read by kernels in Prepare.</summary>
    public bool ExactRequantization { get; set; } = DefaultExactRequantization;

    public int EffectiveNumThreads => _maxNumThreads <= 0 ? Environment.ProcessorCount : _maxNumThreads;

    /// <summary>Port of <c>cpu_backend_threadpool::Execute</c>: runs tasks 0..taskCount-1 using up to
    /// <see cref="EffectiveNumThreads"/> threads (the calling thread participates).</summary>
    public void Execute(int taskCount, Action<int> task)
    {
        var t = new ActionTask { Task = task };
        ExecuteRanges(taskCount, taskCount, ref t);
    }

    private struct ActionTask : IRangeTask
    {
        public Action<int> Task;
        public void Run(long start, long end) { for (long i = start; i < end; i++) Task((int)i); }
    }

    /// <summary>
    /// Allocation-free fork-join: splits [0, <paramref name="total"/>) into <paramref name="taskCount"/>
    /// deterministic ranges and runs <paramref name="body"/> on each. The body lives on the caller's stack,
    /// which stays alive because the call blocks until every task has finished.
    /// </summary>
    public unsafe void ExecuteRanges<T>(int taskCount, long total, ref T body) where T : struct, IRangeTask
    {
        if (taskCount <= 0 || total <= 0) return;
        if (taskCount == 1 || EffectiveNumThreads == 1)
        {
            if (taskCount == 1) { body.Run(0, total); return; }
            for (int i = 0; i < taskCount; i++) body.Run(total * i / taskCount, total * (i + 1) / taskCount);
            return;
        }
        _pool ??= new WorkerPool(EffectiveNumThreads);
        _pool.Run(taskCount, total, &Trampoline<T>, Unsafe.AsPointer(ref body));
    }

    private static unsafe void Trampoline<T>(void* state, long start, long end) where T : struct, IRangeTask
        => Unsafe.AsRef<T>(state).Run(start, end);

    public void Dispose()
    {
        _pool?.Dispose();
        _pool = null;
    }
}

/// <summary>
/// Persistent fork-join pool: <c>Size - 1</c> worker threads plus the caller. Workers spin briefly
/// waiting for a new job generation before blocking, giving microsecond dispatch latency for
/// back-to-back kernel launches (like pthreadpool / ruy).
/// </summary>
internal sealed unsafe class WorkerPool : IDisposable
{
    /// <summary>How long idle workers spin before blocking (2 ms).</summary>
    private static readonly long SpinTicks = System.Diagnostics.Stopwatch.Frequency / 500;
    private readonly Thread[] _threads;
    private readonly SemaphoreSlim _wake = new(0);
    /// <summary>Generation counter on its own cache line: idle workers poll it, nothing else is written next to it.</summary>
    private PaddedInt _gen;
    private volatile bool _shutdown;
    private delegate*<void*, long, long, void> _fn;
    private void* _state;
    private long _total;
    private int _taskCount;
    /// <summary>
    /// Per-participant task ranges, one cache line each (a shared array of claim flags made every claim and every
    /// steal scan bounce one line between cores): participant w owns [Next, End) and takes tasks by incrementing
    /// its Next; idle participants steal by incrementing another's Next.
    /// </summary>
    private readonly Slot[] _slots;

    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Explicit, Size = 128)]
    private struct Slot
    {
        [System.Runtime.InteropServices.FieldOffset(0)] public int Next;
        [System.Runtime.InteropServices.FieldOffset(4)] public int End;
        /// <summary>The generation this participant last finished (the caller joins on these, not on a shared
        /// counter that every worker would write while the others poll next to it).</summary>
        [System.Runtime.InteropServices.FieldOffset(8)] public int Done;
    }

    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Explicit, Size = 192)]
    private struct PaddedInt
    {
        [System.Runtime.InteropServices.FieldOffset(64)] public int Value;
    }
    private int _sleepers;
    private Exception? _error;
    private readonly object _runLock = new();

    public WorkerPool(int size)
    {
        Size = size;
        _slots = new Slot[size];
        _threads = new Thread[size - 1];
        for (int i = 0; i < _threads.Length; i++)
        {
            _threads[i] = new Thread(WorkerLoop) { IsBackground = true, Name = $"LiteRT worker {i + 1}" };
            _threads[i].Start(i + 1);
        }
    }

    public int Size { get; }

    public void Run(int taskCount, long total, delegate*<void*, long, long, void> fn, void* state)
    {
        lock (_runLock)
        {
            _fn = fn;
            _state = state;
            _total = total;
            _taskCount = taskCount;
            for (int w = 0; w < Size; w++)
            {
                _slots[w].Next = (int)((long)taskCount * w / Size);
                _slots[w].End = (int)((long)taskCount * (w + 1) / Size);
            }
            _error = null;
            int gen = _gen.Value + 1;
            Volatile.Write(ref _gen.Value, gen);
            int sleepers = Volatile.Read(ref _sleepers);
            if (sleepers > 0) _wake.Release(sleepers);
            Work(0);
            // Join: poll each worker's Done (one pause per poll) for up to half the workers' spin budget, then back
            // off. (SpinWait.SpinOnce escalates to Thread.Yield / Sleep(0) after a few polls.)
            long giveUp = 0;
            int polls = 0;
            for (int w = 1; w < Size; w++)
            {
                while (Volatile.Read(ref _slots[w].Done) != gen)
                {
                    if ((++polls & 63) == 0)
                    {
                        long now = System.Diagnostics.Stopwatch.GetTimestamp();
                        if (giveUp == 0) giveUp = now + SpinTicks / 2;
                        else if (now > giveUp) Thread.Yield();
                    }
                    Thread.SpinWait(1);
                }
            }
            _fn = null;
            _state = null;
            if (_error is { } e) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(e);
        }
    }

    /// <summary>
    /// Runs this participant's share. Static assignment: participant w (0 = caller) runs tasks
    /// [w·count/Size, (w + 1)·count/Size), so consecutive ops that split rows the same way keep each row range on
    /// the same core (its L2 already holds the previous op's output); then it steals from the other ranges.
    /// </summary>
    private void Work(int participant)
    {
        var fn = _fn;
        void* state = _state;
        long total = _total;
        int count = _taskCount;
        try
        {
            for (int q = 0; q < Size; q++)
            {
                // Own range first, then the others' (in order after this participant).
                int w = participant + q < Size ? participant + q : participant + q - Size;
                ref Slot slot = ref _slots[w];
                int end = slot.End;
                while (Volatile.Read(ref slot.Next) < end)
                {
                    int i = Interlocked.Increment(ref slot.Next) - 1;
                    if (i >= end) break;
                    fn(state, total * i / count, total * (i + 1) / count);
                }
            }
        }
        catch (Exception e)
        {
            Interlocked.CompareExchange(ref _error, e, null);
            for (int w = 0; w < Size; w++) Volatile.Write(ref _slots[w].Next, _slots[w].End);
        }
    }

    private void WorkerLoop(object? id)
    {
        int participant = (int)id!;
        int seen = 0;
        while (true)
        {
            long spinUntil = System.Diagnostics.Stopwatch.GetTimestamp() + SpinTicks;
            int spins = 0;
            while (Volatile.Read(ref _gen.Value) == seen && !_shutdown)
            {
                // Spin for a fixed time budget (like ruy / pthreadpool), so the serial ops between
                // two parallel kernels do not put the workers to sleep: waking a blocked thread
                // costs tens of microseconds, more than most kernels take.
                if ((++spins & 15) != 0 || System.Diagnostics.Stopwatch.GetTimestamp() < spinUntil)
                {
                    Thread.SpinWait(1);
                    continue;
                }
                Interlocked.Increment(ref _sleepers);
                if (Volatile.Read(ref _gen.Value) == seen && !_shutdown) _wake.Wait(10);
                Interlocked.Decrement(ref _sleepers);
                spinUntil = System.Diagnostics.Stopwatch.GetTimestamp() + SpinTicks;
            }
            if (_shutdown) return;
            seen = Volatile.Read(ref _gen.Value);
            Work(participant);
            Volatile.Write(ref _slots[participant].Done, seen);
        }
    }

    public void Dispose()
    {
        _shutdown = true;
        _wake.Release(_threads.Length);
        foreach (var t in _threads) t.Join();
        _wake.Dispose();
    }
}
