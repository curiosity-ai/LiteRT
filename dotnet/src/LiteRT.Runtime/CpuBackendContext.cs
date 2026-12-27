// Port of tflite/kernels/cpu_backend_context.{h,cc} and cpu_backend_threadpool.h.
// Port note: ruy/gemmlowp/pthreadpool thread pools are replaced by WorkerPool, a persistent
// spin-then-block fork-join pool. Task partitioning is deterministic in *what* each task
// computes, so results never depend on which thread ran a task.
using System.Runtime.CompilerServices;
using LiteRT.Runtime.Kernels.Internal.Optimized;

namespace LiteRT.Runtime;

/// <summary>Work split into contiguous ranges of [0, total): task t runs [total*t/n, total*(t+1)/n).</summary>
public interface IRangeTask
{
    void Run(long start, long end);
}

/// <summary>
/// Like <see cref="IRangeTask"/>, plus the index of the participant running the task (0 = the calling thread, below
/// <see cref="CpuBackendContext.EffectiveNumThreads"/>), for per-thread scratch that persists across the tasks one
/// participant runs within a job (e.g. a ring of input rows that consecutive output rows share).
/// </summary>
public interface IParticipantRangeTask
{
    void Run(int participant, long start, long end);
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

    /// <summary>See <see cref="InterpreterOptions.XnnPackFlags"/>: the XNNPACK delegate flags the default mode follows;
    /// read by kernels in Prepare.</summary>
    public XnnPackFlags XnnPackFlags { get; set; } = XnnPackFlags.Default;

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
        _pool.Run(taskCount, total, &Trampoline<T>, Unsafe.AsPointer(ref body), XnnFpu.Active);
    }

    /// <summary>
    /// <see cref="ExecuteRanges{T}"/> for bodies that need the participant index. Each participant runs its own
    /// static share of the tasks in order (task t of [w·n/P, (w + 1)·n/P) for participant w), so fine-grained tasks
    /// (e.g. one output row each) cost no more than one range per thread; participants that run out of work take
    /// single tasks from the back of the others' shares, which balances cores that run at different speeds.
    /// </summary>
    public unsafe void ExecuteParticipantRanges<T>(int taskCount, long total, ref T body) where T : struct, IParticipantRangeTask
    {
        if (taskCount <= 0 || total <= 0) return;
        if (taskCount == 1 || EffectiveNumThreads == 1)
        {
            if (taskCount == 1) { body.Run(0, 0, total); return; }
            for (int i = 0; i < taskCount; i++) body.Run(0, total * i / taskCount, total * (i + 1) / taskCount);
            return;
        }
        _pool ??= new WorkerPool(EffectiveNumThreads);
        _pool.Run(taskCount, total, &ParticipantTrampoline<T>, Unsafe.AsPointer(ref body), XnnFpu.Active);
    }

    private static unsafe void Trampoline<T>(void* state, int participant, long start, long end) where T : struct, IRangeTask
        => Unsafe.AsRef<T>(state).Run(start, end);

    private static unsafe void ParticipantTrampoline<T>(void* state, int participant, long start, long end)
        where T : struct, IParticipantRangeTask
        => Unsafe.AsRef<T>(state).Run(participant, start, end);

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
/// <remarks>
/// Scheduling follows pthreadpool: participant w owns the tasks [w·n/P, (w + 1)·n/P) and runs them front to back;
/// once its share is done it takes single tasks from the back of the other shares. A job is complete when all of
/// its tasks have run, not when every worker has checked in: a worker that is off its CPU (preempted by another
/// process, or its vCPU descheduled by the host) while it has no task does not hold up the job; the others run its
/// share. Tasks are claimed with a compare-and-swap on a word that also holds the job's generation, so a worker that
/// wakes up after its job completed claims nothing (it may still read the old job's fields, but never calls them).
/// </remarks>
internal sealed unsafe class WorkerPool : IDisposable
{
    /// <summary>How long idle workers spin before blocking (2 ms).</summary>
    private static readonly long SpinTicks = System.Diagnostics.Stopwatch.Frequency / 500;
    /// <summary>
    /// Idle workers call <see cref="Thread.Yield"/> (sched_yield) every 5 us while they spin, so that another runnable
    /// thread waiting for this CPU runs while the worker has nothing to do, rather than at the next scheduler tick,
    /// which mostly lands in the middle of a task and stalls the whole job until the worker is back (a burst of
    /// another process cost a whole invoke its full length). Mutable for A/B experiments; 0 disables it.
    /// </summary>
    internal static long YieldTicks = System.Diagnostics.Stopwatch.Frequency / 200_000;
    /// <summary>Most items per job (front and back of a share are 16-bit fields of the claim word); jobs with more
    /// tasks group consecutive tasks into items.</summary>
    private const int MaxItems = 0xFFFF;
    private readonly Thread[] _threads;
    private readonly SemaphoreSlim _wake = new(0);
    /// <summary>Generation counter on its own cache line: idle workers poll it, nothing else is written next to it.</summary>
    private PaddedInt _gen;
    private volatile bool _shutdown;
    private delegate*<void*, int, long, long, void> _fn;
    private void* _state;
    private bool _ftz;
    private long _total;
    private int _taskCount;
    /// <summary>Tasks per item (1 unless the job has more than <see cref="MaxItems"/> tasks).</summary>
    private int _perItem;
    /// <summary>Items issued over the pool's lifetime; the current job is complete when the participants'
    /// <see cref="Slot.Completed"/> counters add up to it.</summary>
    private long _issued;
    /// <summary>
    /// Per-participant shares, one cache line each (a shared array of claim flags made every claim and every
    /// steal scan bounce one line between cores).
    /// </summary>
    private readonly Slot[] _slots;

    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Explicit, Size = 128)]
    private struct Slot
    {
        /// <summary>(generation &lt;&lt; 32) | (front &lt;&lt; 16) | back: the unclaimed items [front, back) of this share.</summary>
        [System.Runtime.InteropServices.FieldOffset(0)] public long Claim;
        /// <summary>Items this participant has finished over the pool's lifetime (written only by its owner, on
        /// its own cache line; the caller joins on the sum).</summary>
        [System.Runtime.InteropServices.FieldOffset(64)] public long Completed;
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

    /// <summary>Runs a job; <paramref name="ftz"/>: the workers run its tasks with MXCSR FTZ + DAZ (the caller's
    /// <see cref="XnnFpu"/> scope, like pthreadpool's PTHREADPOOL_FLAG_DISABLE_DENORMALS).</summary>
    public void Run(int taskCount, long total, delegate*<void*, int, long, long, void> fn, void* state, bool ftz = false)
    {
        lock (_runLock)
        {
            _fn = fn;
            _state = state;
            _ftz = ftz;
            _total = total;
            _taskCount = taskCount;
            int perItem = (taskCount + MaxItems - 1) / MaxItems;
            int items = (taskCount + perItem - 1) / perItem;
            _perItem = perItem;
            _error = null;
            int gen = _gen.Value + 1;
            for (int w = 0; w < Size; w++)
            {
                long front = (long)items * w / Size, back = (long)items * (w + 1) / Size;
                Volatile.Write(ref _slots[w].Claim, ((long)gen << 32) | (front << 16) | back);
            }
            long target = _issued += items;
            // Full fence: the store of the generation must be visible before _sleepers is read (a worker
            // increments _sleepers and then re-reads the generation before it blocks; with a plain store the load
            // could pass it, and both sides would miss each other until the worker's wait timed out).
            Interlocked.Exchange(ref _gen.Value, gen);
            int sleepers = Volatile.Read(ref _sleepers);
            if (sleepers > 0) _wake.Release(sleepers);
            Work(0, gen);
            // Join on finished items (one pause per poll) for up to half the workers' spin budget, then back off.
            // (SpinWait.SpinOnce escalates to Thread.Yield / Sleep(0) after a few polls.)
            long giveUp = 0;
            int polls = 0;
            while (true)
            {
                long sum = 0;
                for (int w = 0; w < Size; w++) sum += Volatile.Read(ref _slots[w].Completed);
                if (sum == target) break;
                if ((++polls & 63) == 0)
                {
                    long now = System.Diagnostics.Stopwatch.GetTimestamp();
                    if (giveUp == 0) giveUp = now + SpinTicks / 2;
                    else if (now > giveUp) Thread.Yield();
                }
                Thread.SpinWait(1);
            }
            _fn = null;
            _state = null;
            if (_error is { } e) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(e);
        }
    }

    /// <summary>
    /// Runs this participant's share of job <paramref name="gen"/> front to back, then single items from the back of
    /// the other shares (in order after this participant). The static shares keep consecutive ops that split rows the
    /// same way on the same core (its L2 already holds the previous op's output).
    /// </summary>
    private void Work(int participant, int gen)
    {
        // The caller (participant 0) is already inside its scope.
        if (participant != 0 && _ftz)
        {
            uint csr = XnnFpu.WorkerEnter();
            try { WorkCore(participant, gen); }
            finally { XnnFpu.WorkerExit(csr); }
            return;
        }
        WorkCore(participant, gen);
    }

    private void WorkCore(int participant, int gen)
    {
        var fn = _fn;
        void* state = _state;
        long total = _total;
        int count = _taskCount, perItem = _perItem;
        ref long completed = ref _slots[participant].Completed;
        for (int q = 0; q < Size; q++)
        {
            int w = participant + q < Size ? participant + q : participant + q - Size;
            ref long claim = ref _slots[w].Claim;
            while (true)
            {
                long c = Volatile.Read(ref claim);
                int front = (int)(c >> 16) & 0xFFFF, back = (int)c & 0xFFFF;
                if ((int)(c >> 32) != gen || front >= back) break;
                // The owner takes the front item, others the back one.
                int item = q == 0 ? front : back - 1;
                if (Interlocked.CompareExchange(ref claim, q == 0 ? c + 0x10000 : c - 1, c) != c) continue;
                // Once claimed, the job cannot complete before this item is counted, so fn / state are this job's.
                if (_error is null)
                {
                    try
                    {
                        int t1 = Math.Min(count, (item + 1) * perItem);
                        for (int t = item * perItem; t < t1; t++) fn(state, participant, total * t / count, total * (t + 1) / count);
                    }
                    catch (Exception e) { Interlocked.CompareExchange(ref _error, e, null); }
                }
                Volatile.Write(ref completed, completed + 1);
            }
        }
    }

    private void WorkerLoop(object? id)
    {
        int participant = (int)id!;
        // New threads inherit the creator's MXCSR, and the pool can be created inside an XnnFpu scope.
        XnnFpu.ClearOnThisThread();
        int seen = 0;
        while (true)
        {
            long idleStart = System.Diagnostics.Stopwatch.GetTimestamp();
            long spinUntil = idleStart + SpinTicks;
            long nextYield = YieldTicks > 0 ? idleStart + YieldTicks : long.MaxValue;
            int spins = 0;
            while (Volatile.Read(ref _gen.Value) == seen && !_shutdown)
            {
                // Spin for a fixed time budget (like ruy / pthreadpool), so the serial ops between
                // two parallel kernels do not put the workers to sleep: waking a blocked thread
                // costs tens of microseconds, more than most kernels take.
                if ((++spins & 15) != 0)
                {
                    Thread.SpinWait(1);
                    continue;
                }
                long now = System.Diagnostics.Stopwatch.GetTimestamp();
                if (now >= nextYield)
                {
                    Thread.Yield();
                    nextYield = now + YieldTicks;
                }
                if (now < spinUntil)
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
            Work(participant, seen);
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
