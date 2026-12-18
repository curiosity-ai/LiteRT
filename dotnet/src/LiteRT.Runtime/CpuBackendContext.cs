// Port of tflite/kernels/cpu_backend_context.{h,cc} and cpu_backend_threadpool.h.
// Port note: ruy/gemmlowp thread pools are replaced by a small dedicated pool with
// deterministic task partitioning; GEMM is provided by Kernels/Internal/Optimized.
namespace LiteRT.Runtime;

public sealed class CpuBackendContext : IDisposable
{
    private int _maxNumThreads = -1;
    private readonly ThreadPoolExecutor _pool = new();

    /// <summary>-1 means "use all logical cores" (upstream default for CompiledModel CPU).</summary>
    public int MaxNumThreads
    {
        get => _maxNumThreads;
        set => _maxNumThreads = value;
    }

    public int EffectiveNumThreads => _maxNumThreads <= 0 ? Environment.ProcessorCount : _maxNumThreads;

    /// <summary>Port of <c>cpu_backend_threadpool::Execute</c>: runs <paramref name="taskCount"/>
    /// tasks, using up to <see cref="EffectiveNumThreads"/> threads.</summary>
    public void Execute(int taskCount, Action<int> task)
    {
        if (taskCount <= 0) return;
        if (taskCount == 1 || EffectiveNumThreads == 1)
        {
            for (int i = 0; i < taskCount; i++) task(i);
            return;
        }
        _pool.Run(taskCount, Math.Min(taskCount, EffectiveNumThreads), task);
    }

    public void Dispose() => _pool.Dispose();
}

/// <summary>
/// A lightweight fork-join executor. The calling thread participates; tasks are claimed via
/// an interlocked counter so partitioning is deterministic in *what* each task computes
/// (results never depend on which thread ran a task).
/// </summary>
internal sealed class ThreadPoolExecutor : IDisposable
{
    public void Run(int taskCount, int parallelism, Action<int> task)
    {
        int next = -1;
        ExceptionHolder? error = null;
        void Worker()
        {
            try
            {
                int i;
                while ((i = Interlocked.Increment(ref next)) < taskCount)
                    task(i);
            }
            catch (Exception e)
            {
                Interlocked.CompareExchange(ref error, new ExceptionHolder(e), null);
            }
        }

        if (parallelism <= 1)
        {
            Worker();
        }
        else
        {
            using var countdown = new CountdownEvent(parallelism - 1);
            for (int t = 0; t < parallelism - 1; t++)
            {
                ThreadPool.UnsafeQueueUserWorkItem(static s =>
                {
                    var (w, c) = s;
                    try { w(); } finally { c.Signal(); }
                }, ((Action)Worker, countdown), preferLocal: false);
            }
            Worker();
            countdown.Wait();
        }
        if (error is not null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(error.Exception);
    }

    private sealed class ExceptionHolder(Exception e)
    {
        public Exception Exception { get; } = e;
    }

    public void Dispose() { }
}
