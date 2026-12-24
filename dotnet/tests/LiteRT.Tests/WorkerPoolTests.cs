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
