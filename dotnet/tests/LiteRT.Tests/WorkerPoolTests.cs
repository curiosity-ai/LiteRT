// Tests of the CPU backend's thread pool (CpuBackendContext.ExecuteRanges, the port's replacement for the
// cpu_backend_threadpool / pthreadpool schedulers): every element runs exactly once whatever the stealing order, and
// an exception in one task reaches the caller without breaking the pool.
using LiteRT.Runtime;
using Xunit;

namespace LiteRT.Tests;

public class WorkerPoolTests
{
    private unsafe struct CountRanges : IRangeTask
    {
        public int* Hits;
        public long Total;
        public void Run(long start, long end)
        {
            Assert.True(0 <= start && start < end && end <= Total);
            // Uneven unit cost so that idle participants steal.
            if ((start & 7) == 0) Thread.SpinWait(2000);
            for (long i = start; i < end; i++) Interlocked.Increment(ref Hits[i]);
        }
    }

    [Theory]
    [InlineData(4, 1, 1)]
    [InlineData(4, 3, 3)]
    [InlineData(4, 16, 1000)]
    [InlineData(4, 7, 7)]
    [InlineData(3, 64, 100)]
    [InlineData(2, 5, 1 << 20)]
    [InlineData(4, 70000, 70000)] // more tasks than one claim word holds: grouped into items
    public unsafe void ExecuteRangesCoversEveryElementOnce(int threads, int tasks, long total)
    {
        using var ctx = new CpuBackendContext { MaxNumThreads = threads };
        var hits = new int[total];
        fixed (int* h = hits)
            for (int rep = 0; rep < 50; rep++)
            {
                Array.Clear(hits);
                var body = new CountRanges { Hits = h, Total = total };
                ctx.ExecuteRanges(tasks, total, ref body);
                Assert.True(hits.All(x => x == 1), $"rep {rep}");
            }
    }

    private unsafe struct CountParticipants : IParticipantRangeTask
    {
        public int* Hits;
        public long Total;
        public int Threads;
        public void Run(int participant, long start, long end)
        {
            Assert.True(0 <= participant && participant < Threads, $"participant {participant}");
            Assert.True(0 <= start && start < end && end <= Total);
            if ((start & 7) == 0) Thread.SpinWait(500);
            for (long i = start; i < end; i++) Interlocked.Increment(ref Hits[i]);
        }
    }

    /// <summary>Participant-indexed tasks (one per output row in the int8 depthwise kernel), including jobs with more
    /// tasks than fit the claim word (grouped into items).</summary>
    [Theory]
    [InlineData(4, 112, 112)]
    [InlineData(4, 3, 3)]
    [InlineData(3, 1000, 5000)]
    [InlineData(4, 70000, 70000)]
    [InlineData(1, 9, 9)]
    public unsafe void ExecuteParticipantRangesCoversEveryElementOnce(int threads, int tasks, long total)
    {
        using var ctx = new CpuBackendContext { MaxNumThreads = threads };
        var hits = new int[total];
        fixed (int* h = hits)
            for (int rep = 0; rep < 10; rep++)
            {
                Array.Clear(hits);
                var body = new CountParticipants { Hits = h, Total = total, Threads = threads };
                ctx.ExecuteParticipantRanges(tasks, total, ref body);
                Assert.True(hits.All(x => x == 1), $"rep {rep}");
            }
    }

    private static int s_currentJob;

    private unsafe struct JobCheck : IRangeTask
    {
        public int Job;
        public int* Hits;
        public void Run(long start, long end)
        {
            // A worker that woke up late must never run a task of a job that has already completed (its body lives
            // on the caller's stack and is gone by then).
            if (Volatile.Read(ref s_currentJob) != Job) throw new InvalidOperationException($"stale task of job {Job}");
            if ((Job + start) % 5 == 0) Thread.SpinWait(50);
            for (long i = start; i < end; i++) Interlocked.Increment(ref Hits[i]);
        }
    }

    /// <summary>Many short jobs back to back: jobs complete when their tasks are done (not when every worker has
    /// checked in), so workers often arrive after their job is over; they must claim nothing of it.</summary>
    [Theory]
    [InlineData(4, 1)]
    [InlineData(4, 4)]
    [InlineData(4, 9)]
    [InlineData(3, 2)]
    public unsafe void BackToBackJobsNeverRunStaleTasks(int threads, int tasks)
    {
        using var ctx = new CpuBackendContext { MaxNumThreads = threads };
        int* hits = stackalloc int[16];
        for (int job = 1; job <= 20000; job++)
        {
            new Span<int>(hits, 16).Clear();
            Volatile.Write(ref s_currentJob, job);
            var body = new JobCheck { Job = job, Hits = hits };
            ctx.ExecuteRanges(tasks, 16, ref body);
            for (int i = 0; i < 16; i++) Assert.Equal(1, hits[i]);
            if (job % 1000 == 0) Thread.Sleep(3); // let the workers block, so that some jobs start with sleepers
        }
    }

    private struct Throws : IRangeTask
    {
        public void Run(long start, long end)
        {
            if (start <= 5 && 5 < end) throw new InvalidOperationException("unit 5");
        }
    }

    [Fact]
    public void ExceptionReachesCallerAndPoolStaysUsable()
    {
        using var ctx = new CpuBackendContext { MaxNumThreads = 4 };
        var t = new Throws();
        Assert.Throws<InvalidOperationException>(() => ctx.ExecuteRanges(16, 16, ref t));
        // The next job runs normally.
        ExecuteRangesCoversEveryElementOnce(4, 16, 1000);
        unsafe
        {
            var hits = new int[100];
            fixed (int* h = hits)
            {
                var body = new CountRanges { Hits = h, Total = 100 };
                ctx.ExecuteRanges(8, 100, ref body);
            }
            Assert.True(hits.All(x => x == 1));
        }
    }
}
