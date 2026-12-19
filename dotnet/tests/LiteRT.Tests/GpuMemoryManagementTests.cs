// Port of tflite/delegates/gpu/common/memory_management_test.cc (size_t records, ported strategies).
using LiteRT.Gpu.Common;
using Xunit;

namespace LiteRT.Tests;

public class GpuMemoryManagementTests
{
    private static TensorUsageRecord R(long size, int first, int last) => new(size, first, last);

    private static void Expect(IReadOnlyList<TensorUsageRecord> r, MemoryStrategy s, int[] ids, long[] sizes)
    {
        var a = MemoryManagement.AssignObjectsToTensors(r, s);
        Assert.Equal(ids, a.ObjectIds);
        Assert.Equal(sizes, a.ObjectSizes);
    }

    [Fact]
    public void EmptyRecords()
    {
        foreach (var s in Enum.GetValues<MemoryStrategy>())
        {
            var a = MemoryManagement.AssignObjectsToTensors([], s);
            Assert.Empty(a.ObjectIds);
            Assert.Empty(a.ObjectSizes);
        }
        var o = MemoryManagement.AssignOffsetsToTensors([], MemoryStrategy.GreedyBySize);
        Assert.Empty(o.Offsets);
        Assert.Equal(0, o.TotalSize);
    }

    [Fact]
    public void OneRecord()
    {
        TensorUsageRecord[] r = [R(16, 0, 1)];
        foreach (var s in Enum.GetValues<MemoryStrategy>()) Expect(r, s, [0], [16]);
        var o = MemoryManagement.AssignOffsetsToTensors(r, MemoryStrategy.GreedyBySize);
        Assert.Equal([0L], o.Offsets);
        Assert.Equal(16, o.TotalSize);
    }

    [Fact]
    public void ChainRecords()
    {
        TensorUsageRecord[] r = [R(16, 0, 1), R(8, 1, 2), R(64, 2, 3), R(32, 3, 4), R(8, 4, 5)];
        Expect(r, MemoryStrategy.Naive, [0, 1, 2, 3, 4], [16, 8, 64, 32, 8]);
        Expect(r, MemoryStrategy.Equality, [0, 1, 2, 3, 1], [16, 8, 64, 32]);
        Expect(r, MemoryStrategy.GreedyInOrder, [0, 1, 0, 1, 0], [64, 32]);
        Expect(r, MemoryStrategy.GreedyByBreadth, [0, 1, 0, 1, 0], [64, 32]);
        Expect(r, MemoryStrategy.GreedyBySize, [0, 1, 0, 1, 0], [64, 32]);
        var o = MemoryManagement.AssignOffsetsToTensors(r, MemoryStrategy.GreedyBySize);
        Assert.Equal([0L, 64, 0, 64, 0], o.Offsets);
        Assert.Equal(96, o.TotalSize);
    }

    [Fact]
    public void ComplexRecords()
    {
        TensorUsageRecord[] r = [R(32, 0, 1), R(32, 1, 4), R(8, 2, 5), R(16, 3, 5), R(8, 4, 5), R(64, 5, 7), R(8, 6, 8), R(8, 7, 8), R(16, 8, 9)];
        Expect(r, MemoryStrategy.Naive, [0, 1, 2, 3, 4, 5, 6, 7, 8], [32, 32, 8, 16, 8, 64, 8, 8, 16]);
        Expect(r, MemoryStrategy.Equality, [0, 1, 2, 3, 4, 5, 4, 2, 3], [32, 32, 8, 16, 8, 64]);
        Expect(r, MemoryStrategy.GreedyInOrder, [0, 1, 0, 2, 3, 1, 3, 2, 0], [32, 64, 16, 8]);
        Expect(r, MemoryStrategy.GreedyByBreadth, [0, 4, 2, 1, 3, 0, 2, 3, 1], [64, 16, 8, 8, 32]);
        Expect(r, MemoryStrategy.GreedyBySize, [1, 0, 2, 1, 3, 0, 1, 2, 0], [64, 32, 8, 8]);
        // GREEDY_BEST keeps the smaller total: by-size (112) vs by-breadth (128).
        Expect(r, MemoryStrategy.GreedyBest, [1, 0, 2, 1, 3, 0, 1, 2, 0], [64, 32, 8, 8]);
        var o = MemoryManagement.AssignOffsetsToTensors(r, MemoryStrategy.GreedyBySize);
        Assert.Equal([0L, 32, 80, 64, 88, 0, 64, 72, 0], o.Offsets);
        Assert.Equal(96, o.TotalSize);
    }

    [Fact]
    public void OffsetAssignmentWithAlignment()
    {
        TensorUsageRecord[] r = [R(16, 0, 1), R(8, 1, 2), R(64, 2, 3), R(32, 3, 4), R(8, 4, 5)];
        var o = MemoryManagement.AssignOffsetsToTensors(r, MemoryStrategy.GreedyBySize, 128);
        Assert.Equal([0L, 128, 0, 128, 0], o.Offsets);
        Assert.Equal(160, o.TotalSize);
    }
}
