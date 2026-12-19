// Port of tflite/simple_memory_arena.{h,cc}.
using System.Runtime.InteropServices;

namespace LiteRT.Runtime.Memory;

/// <summary>Port of <c>ArenaAllocWithUsageInterval</c>.</summary>
public struct ArenaAllocWithUsageInterval : IComparable<ArenaAllocWithUsageInterval>
{
    public long Offset;
    public long Size;
    public int Tensor;
    public int FirstNode;
    public int LastNode;

    public static ArenaAllocWithUsageInterval Empty => new() { Tensor = -1, FirstNode = -1, LastNode = -1 };

    public void Reset() => this = Empty;

    /// <summary>Upstream <c>operator&lt;</c>: by offset.</summary>
    public readonly int CompareTo(ArenaAllocWithUsageInterval other) => Offset.CompareTo(other.Offset);
}

/// <summary>Port of <c>ResizableAlignedBuffer</c>. Growth preserves contents (AlignedRealloc).</summary>
public sealed unsafe class ResizableAlignedBuffer : IDisposable
{
    private byte* _ptr;
    private long _size;

    public ResizableAlignedBuffer(int alignment) => Alignment = alignment;

    public int Alignment { get; }
    public long Size => _size;
    public byte* Pointer => _ptr;

    public bool Resize(long newSize)
    {
        if (newSize <= _size) return false;
        byte* p = (byte*)NativeMemory.AlignedAlloc((nuint)newSize, (nuint)Alignment);
        if (_ptr != null)
        {
            Buffer.MemoryCopy(_ptr, p, newSize, _size);
            NativeMemory.AlignedFree(_ptr);
        }
        _ptr = p;
        _size = newSize;
        return true;
    }

    public void Release()
    {
        if (_ptr == null) return;
        NativeMemory.AlignedFree(_ptr);
        _ptr = null;
        _size = 0;
    }

    public void Dispose() => Release();
}

/// <summary>
/// Port of <c>SimpleMemoryArena</c>: a best-fit offset allocator over a single growable buffer,
/// aware of tensor lifetimes (first/last node).
/// </summary>
public sealed unsafe class SimpleMemoryArena : IDisposable
{
    private bool _committed;
    private long _highWaterMark;
    private readonly ResizableAlignedBuffer _buffer;
    private readonly List<ArenaAllocWithUsageInterval> _activeAllocs = [];

    public SimpleMemoryArena(int arenaAlignment) => _buffer = new ResizableAlignedBuffer(arenaAlignment);

    public long BufferSize => _buffer.Size;
    public long RequiredBufferSize => _highWaterMark;
    public nint BasePointer => (nint)_buffer.Pointer;

    public void PurgeAfter(int node) => _activeAllocs.RemoveAll(a => a.FirstNode > node);

    public void PurgeActiveAllocs(int node) => _activeAllocs.RemoveAll(a => a.LastNode < node);

    public void CalculateActiveAllocs(List<ArenaAllocWithUsageInterval> allocs, int node)
    {
        _activeAllocs.Clear();
        foreach (var a in allocs)
            if (a.FirstNode <= node && a.LastNode >= node)
                _activeAllocs.Add(a);
        _activeAllocs.Sort();
    }

    public void ResetAllocs() => _activeAllocs.Clear();

    private static long AlignTo(long alignment, long offset)
    {
        long rem = offset % alignment;
        return rem == 0 ? offset : checked(offset + (alignment - rem));
    }

    public void Allocate(int alignment, long size, int tensor, int firstNode, int lastNode,
                         ref ArenaAllocWithUsageInterval newAlloc)
    {
        if (alignment == 0 || alignment > _buffer.Alignment)
            throw new TfLiteException("Invalid arena alignment.");
        newAlloc.Tensor = tensor;
        newAlloc.FirstNode = firstNode;
        newAlloc.LastNode = lastNode;
        newAlloc.Size = size;
        if (size == 0)
        {
            newAlloc.Offset = 0;
            return;
        }
        const long NotAssigned = long.MaxValue;
        long bestOffset = NotAssigned;
        long bestOffsetFit = NotAssigned;
        long currentOffset = 0;

        foreach (var alloc in _activeAllocs)
        {
            if (alloc.LastNode < firstNode || alloc.FirstNode > lastNode)
                continue;
            long alignedCurrentOffset = AlignTo(alignment, currentOffset);
            long alignedCurrentEnd = checked(alignedCurrentOffset + size);
            if (alignedCurrentEnd <= alloc.Offset && alloc.Offset - alignedCurrentOffset < bestOffsetFit)
            {
                bestOffset = alignedCurrentOffset;
                bestOffsetFit = alloc.Offset - currentOffset;
            }
            currentOffset = Math.Max(currentOffset, checked(alloc.Offset + alloc.Size));
            if (bestOffsetFit == 0) break;
        }
        if (bestOffset == NotAssigned)
            bestOffset = AlignTo(alignment, currentOffset);

        _highWaterMark = Math.Max(_highWaterMark, checked(bestOffset + size));
        newAlloc.Offset = bestOffset;

        // std::upper_bound insertion keeps active_allocs_ sorted.
        int lo = 0, hi = _activeAllocs.Count;
        while (lo < hi)
        {
            int mid = (lo + hi) >>> 1;
            if (newAlloc.CompareTo(_activeAllocs[mid]) < 0) hi = mid; else lo = mid + 1;
        }
        _activeAllocs.Insert(lo, newAlloc);
    }

    /// <summary>Returns whether the underlying buffer moved.</summary>
    public bool Commit()
    {
        _committed = false;
        bool reallocated = _buffer.Resize(_highWaterMark);
        _committed = true;
        return reallocated;
    }

    public byte* ResolveAlloc(in ArenaAllocWithUsageInterval alloc)
    {
        if (!_committed) throw new TfLiteException("Arena not committed.");
        if (_buffer.Size < alloc.Offset + alloc.Size) throw new TfLiteException("Arena allocation out of range.");
        return alloc.Size == 0 ? null : _buffer.Pointer + alloc.Offset;
    }

    public void ClearPlan()
    {
        _committed = false;
        _highWaterMark = 0;
        _activeAllocs.Clear();
    }

    public void ReleaseBuffer()
    {
        _committed = false;
        _buffer.Release();
    }

    public void Dispose() => ReleaseBuffer();
}
