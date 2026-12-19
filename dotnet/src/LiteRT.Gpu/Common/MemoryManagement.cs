// Port of tflite/delegates/gpu/common/memory_management.{h,cc} and memory_management/{types.h, internal.{h,cc},
// naive_assignment.h, equality_assignment.h, greedy_in_order_assignment.h, greedy_by_breadth_assignment.cc,
// greedy_by_size_assignment.cc} for size_t tensor sizes (the BUFFER storage case).
// Port note: MINCOSTFLOW, the reallocation-graph variant of GREEDY_IN_ORDER and the multidimensional (texture)
// versions are not ported; the OpenCL inference context only uses GREEDY_BEST / GREEDY_BY_SIZE for buffers.
namespace LiteRT.Gpu.Common;

/// <summary>Port of <c>TensorUsageRecord&lt;size_t&gt;</c>: a tensor's size and the tasks it lives across.</summary>
public readonly record struct TensorUsageRecord(long TensorSize, int FirstTask, int LastTask);

/// <summary>Port of <c>ObjectsAssignment&lt;size_t&gt;</c>.</summary>
public sealed class ObjectsAssignment
{
    public int[] ObjectIds = [];
    public List<long> ObjectSizes = [];
    public long TotalSize => ObjectSizes.Sum();
}

/// <summary>Port of <c>OffsetsAssignment</c>.</summary>
public sealed class OffsetsAssignment
{
    public long[] Offsets = [];
    public long TotalSize;
}

/// <summary>Port of <c>MemoryStrategy</c> (ported strategies).</summary>
public enum MemoryStrategy { Naive, Equality, GreedyInOrder, GreedyByBreadth, GreedyBySize, GreedyBest }

public static class MemoryManagement
{
    public const int NotAssigned = -1;
    private const long NoDist = long.MaxValue;

    /// <summary>Port of <c>AssignObjectsToTensors</c>.</summary>
    public static ObjectsAssignment AssignObjectsToTensors(IReadOnlyList<TensorUsageRecord> records, MemoryStrategy strategy) => strategy switch
    {
        MemoryStrategy.Naive => Naive(records),
        MemoryStrategy.Equality => EqualityWithHash(records),
        MemoryStrategy.GreedyInOrder => GreedyInOrder(records),
        MemoryStrategy.GreedyByBreadth => GreedyByBreadth(records),
        MemoryStrategy.GreedyBySize => GreedyBySizeDistPriority(records),
        MemoryStrategy.GreedyBest => BestGreedy(records),
        _ => throw new GpuDelegateException($"MemoryStrategy {strategy} is not supported."),
    };

    /// <summary>Port of <c>AssignOffsetsToTensors</c> (GREEDY_BY_SIZE offsets; other strategies via objects).</summary>
    public static OffsetsAssignment AssignOffsetsToTensors(IReadOnlyList<TensorUsageRecord> records, MemoryStrategy strategy, long baseAddrAlignBytes = 1)
    {
        if (strategy == MemoryStrategy.GreedyBySize) return GreedyBySizeOffsets(records, baseAddrAlignBytes);
        var objects = AssignObjectsToTensors(records, strategy);
        // ObjectsToOffsets: objects laid out one after another.
        var objectOffsets = new long[objects.ObjectSizes.Count];
        long total = 0;
        for (int i = 0; i < objectOffsets.Length; i++)
        {
            objectOffsets[i] = total;
            total += objects.ObjectSizes[i];
        }
        return new OffsetsAssignment { Offsets = objects.ObjectIds.Select(id => objectOffsets[id]).ToArray(), TotalSize = total };
    }

    private static ObjectsAssignment Naive(IReadOnlyList<TensorUsageRecord> r) => new()
    {
        ObjectIds = Enumerable.Range(0, r.Count).ToArray(),
        ObjectSizes = r.Select(x => x.TensorSize).ToList(),
    };

    private static ObjectsAssignment NewAssignment(int n)
    {
        var a = new ObjectsAssignment { ObjectIds = new int[n] };
        Array.Fill(a.ObjectIds, NotAssigned);
        return a;
    }

    /// <summary>Queue of objects in use ordered like <c>QueueRecord</c>: smallest last task, then smallest object id.</summary>
    private static PriorityQueue<int, (int LastTask, int Id)> InUse() => new();

    private static ObjectsAssignment EqualityWithHash(IReadOnlyList<TensorUsageRecord> r)
    {
        var a = NewAssignment(r.Count);
        var pool = new Dictionary<long, List<int>>();
        var inUse = InUse();
        for (int i = 0; i < r.Count; i++)
        {
            while (inUse.TryPeek(out int id, out var key) && key.LastTask < r[i].FirstTask)
            {
                inUse.Dequeue();
                long size = a.ObjectSizes[id];
                if (!pool.TryGetValue(size, out var l)) pool[size] = l = [];
                l.Add(id);
            }
            long t = r[i].TensorSize;
            if (!pool.TryGetValue(t, out var free) || free.Count == 0)
            {
                a.ObjectIds[i] = a.ObjectSizes.Count;
                a.ObjectSizes.Add(t);
            }
            else
            {
                a.ObjectIds[i] = free[^1];
                free.RemoveAt(free.Count - 1);
            }
            inUse.Enqueue(a.ObjectIds[i], (r[i].LastTask, a.ObjectIds[i]));
        }
        return a;
    }

    private static ObjectsAssignment GreedyInOrder(IReadOnlyList<TensorUsageRecord> r)
    {
        var a = NewAssignment(r.Count);
        // Pool of free objects ordered by (size, id) as PoolRecord.
        var pool = new SortedSet<(long Size, int Id)>();
        var inUse = InUse();
        for (int i = 0; i < r.Count; i++)
        {
            while (inUse.TryPeek(out int id, out var key) && key.LastTask < r[i].FirstTask)
            {
                inUse.Dequeue();
                pool.Add((a.ObjectSizes[id], id));
            }
            long t = r[i].TensorSize;
            (long Size, int Id)? best = null;
            if (pool.Count > 0)
            {
                // Smallest object with size >= t, or the largest smaller one if it wastes less.
                long diff = 0;
                var ge = pool.GetViewBetween((t, int.MinValue), (long.MaxValue, int.MaxValue));
                if (ge.Count > 0)
                {
                    best = ge.Min;
                    diff = ge.Min.Size - t;
                }
                var lt = pool.GetViewBetween((long.MinValue, int.MinValue), (t - 1, int.MaxValue));
                if (lt.Count > 0 && (best == null || t - lt.Max.Size < diff)) best = lt.Max;
            }
            if (best == null)
            {
                a.ObjectIds[i] = a.ObjectSizes.Count;
                a.ObjectSizes.Add(t);
            }
            else
            {
                int shared = best.Value.Id;
                pool.Remove(best.Value);
                a.ObjectIds[i] = shared;
                a.ObjectSizes[shared] = Math.Max(a.ObjectSizes[shared], t);
            }
            inUse.Enqueue(a.ObjectIds[i], (r[i].LastTask, a.ObjectIds[i]));
        }
        return a;
    }

    /// <summary>Port of <c>CalculateTaskProfiles</c>: per task, the live records by decreasing size (stable).</summary>
    private static List<(TensorUsageRecord Rec, int Idx)>[] TaskProfiles(IReadOnlyList<TensorUsageRecord> r)
    {
        int numTasks = 0;
        foreach (var x in r) numTasks = Math.Max(numTasks, x.LastTask + 1);
        var p = new List<(TensorUsageRecord, int)>[numTasks];
        for (int t = 0; t < numTasks; t++) p[t] = [];
        for (int i = 0; i < r.Count; i++)
            for (int t = r[i].FirstTask; t <= r[i].LastTask; t++) p[t].Add((r[i], i));
        for (int t = 0; t < numTasks; t++) p[t] = p[t].OrderByDescending(x => x.Item1.TensorSize).ToList();
        return p;
    }

    /// <summary>Port of <c>CalculatePositionalMaximums</c>.</summary>
    private static List<long> PositionalMaximums(IReadOnlyList<TensorUsageRecord> r)
    {
        var max = new List<long>();
        foreach (var profile in TaskProfiles(r))
            for (int i = 0; i < profile.Count; i++)
                if (i < max.Count) max[i] = Math.Max(max[i], profile[i].Rec.TensorSize);
                else max.Add(profile[i].Rec.TensorSize);
        return max;
    }

    private static ObjectsAssignment GreedyByBreadth(IReadOnlyList<TensorUsageRecord> r)
    {
        var profiles = TaskProfiles(r);
        // Tasks by decreasing breadth, ties by increasing task id (stable_sort over the reversed range).
        var order = Enumerable.Range(0, profiles.Length).Select(t => (Breadth: profiles[t].Sum(x => x.Rec.TensorSize), Task: t))
            .OrderByDescending(x => x.Breadth).ToList();
        var a = NewAssignment(r.Count);
        // Per object, its records ordered by first task (std::set ordered by first_task).
        var schedules = new List<SortedList<int, TensorUsageRecord>>();
        foreach (var (_, task) in order)
        {
            foreach (var (rec, idx) in profiles[task])
            {
                if (a.ObjectIds[idx] != NotAssigned) continue;
                int n = schedules.Count, bestObject = n;
                for (int obj = 0; obj < n; obj++)
                {
                    if (bestObject != n)
                    {
                        long bestSize = a.ObjectSizes[bestObject], cur = a.ObjectSizes[obj];
                        if (bestSize < rec.TensorSize)
                        {
                            if (cur <= bestSize) continue;
                        }
                        else if (cur < rec.TensorSize || cur >= bestSize) continue;
                    }
                    var keys = schedules[obj].Keys;
                    int lb = LowerBound(keys, rec.FirstTask);
                    bool ok = !(lb < keys.Count && keys[lb] <= rec.LastTask);
                    if (ok && lb > 0 && schedules[obj].Values[lb - 1].LastTask >= rec.FirstTask) ok = false;
                    if (ok) bestObject = obj;
                }
                if (bestObject == n)
                {
                    schedules.Add(new SortedList<int, TensorUsageRecord> { [rec.FirstTask] = rec });
                    a.ObjectSizes.Add(rec.TensorSize);
                }
                else
                {
                    schedules[bestObject][rec.FirstTask] = rec;
                    a.ObjectSizes[bestObject] = Math.Max(a.ObjectSizes[bestObject], rec.TensorSize);
                }
                a.ObjectIds[idx] = bestObject;
            }
        }
        if (a.ObjectIds.Any(id => id == NotAssigned)) throw new GpuDelegateException("Error while calculating the assignment.");
        return a;
    }

    private static int LowerBound(IList<int> keys, int v)
    {
        int lo = 0, hi = keys.Count;
        while (lo < hi)
        {
            int mid = (lo + hi) >> 1;
            if (keys[mid] < v) lo = mid + 1; else hi = mid;
        }
        return lo;
    }

    private sealed class SizeDistPriorityInfo
    {
        public int Position;
        public long TensorSize;
        public List<long> Dist = [];
        public long BestDist = NoDist;
        public int BestObject = NotAssigned;
        public int TensorUsageId;

        /// <summary><c>operator&gt;</c>: earlier position, then smaller best distance, then larger size.</summary>
        public bool GreaterThan(SizeDistPriorityInfo o) =>
            Position < o.Position || (Position == o.Position && (BestDist < o.BestDist || (BestDist == o.BestDist && TensorSize > o.TensorSize)));

        public void RecalcBestDist()
        {
            BestDist = NoDist;
            for (int obj = 0; obj < Dist.Count; obj++)
                if (Dist[obj] < BestDist)
                {
                    BestDist = Dist[obj];
                    BestObject = obj;
                }
        }
    }

    private static ObjectsAssignment GreedyBySizeDistPriority(IReadOnlyList<TensorUsageRecord> r)
    {
        var positionalMax = PositionalMaximums(r);
        int n = r.Count;
        var info = new SizeDistPriorityInfo[n];
        for (int rec = 0; rec < n; rec++)
        {
            info[rec] = new SizeDistPriorityInfo { TensorUsageId = rec, TensorSize = r[rec].TensorSize };
            int pos = 0;
            while (pos < positionalMax.Count && positionalMax[pos] >= info[rec].TensorSize) pos++;
            if (pos == 0) throw new GpuDelegateException("Variable pos must be positive.");
            info[rec].Position = pos - 1;
        }
        var a = NewAssignment(n);
        for (int it = 0; it < n; it++)
        {
            int bestInfo = NotAssigned;
            for (int i = 0; i < n; i++)
            {
                if (a.ObjectIds[info[i].TensorUsageId] != NotAssigned) continue;
                if (bestInfo == NotAssigned || info[i].GreaterThan(info[bestInfo])) bestInfo = i;
            }
            if (bestInfo == NotAssigned) throw new GpuDelegateException("Invalid value for variable best_info_id.");
            int bestRec = info[bestInfo].TensorUsageId;
            int bestObj = info[bestInfo].BestObject;
            bool newObject = false;
            if (info[bestInfo].BestDist == NoDist)
            {
                newObject = true;
                bestObj = a.ObjectSizes.Count;
                a.ObjectIds[bestRec] = bestObj;
                a.ObjectSizes.Add(r[bestRec].TensorSize);
            }
            else
            {
                a.ObjectIds[bestRec] = bestObj;
                a.ObjectSizes[bestObj] = Math.Max(a.ObjectSizes[bestObj], r[bestRec].TensorSize);
            }
            for (int i = 0; i < n; i++)
            {
                int rec = info[i].TensorUsageId;
                if (a.ObjectIds[rec] != NotAssigned) continue;
                if (!newObject && info[i].Dist[bestObj] == NoDist) continue;
                long dist = NoDist;
                if (r[rec].LastTask < r[bestRec].FirstTask) dist = r[bestRec].FirstTask - r[rec].LastTask;
                else if (r[bestRec].LastTask < r[rec].FirstTask) dist = r[rec].FirstTask - r[bestRec].LastTask;
                if (newObject) info[i].Dist.Add(dist);
                else if (dist == NoDist)
                {
                    info[i].Dist[bestObj] = NoDist;
                    if (info[i].BestObject == bestObj) info[i].RecalcBestDist();
                }
                else info[i].Dist[bestObj] = Math.Min(info[i].Dist[bestObj], dist);
                if (dist < info[i].BestDist)
                {
                    info[i].BestDist = dist;
                    info[i].BestObject = bestObj;
                }
            }
        }
        return a;
    }

    /// <summary>Port of <c>BestGreedy</c>: the smaller of GREEDY_BY_SIZE and GREEDY_BY_BREADTH.</summary>
    private static ObjectsAssignment BestGreedy(IReadOnlyList<TensorUsageRecord> r)
    {
        var a = GreedyBySizeDistPriority(r);
        try
        {
            var b = GreedyByBreadth(r);
            if (b.TotalSize < a.TotalSize) return b;
        }
        catch (GpuDelegateException) { }
        return a;
    }

    /// <summary>Port of <c>GreedyBySizeAssignment</c> (offsets in one arena, aligned).</summary>
    private static OffsetsAssignment GreedyBySizeOffsets(IReadOnlyList<TensorUsageRecord> r, long align)
    {
        int n = r.Count;
        var res = new OffsetsAssignment { Offsets = new long[n] };
        var ordered = Enumerable.Range(0, n).OrderByDescending(i => r[i].TensorSize).ToList();
        var allocs = new List<int>();
        foreach (int idx in ordered)
        {
            var rec = r[idx];
            long bestDiff = NoDist, bestOffset = NoDist, prevOffset = 0;
            foreach (int id in allocs)
            {
                if (r[id].LastTask < rec.FirstTask || r[id].FirstTask > rec.LastTask) continue;
                long cur = res.Offsets[id];
                if (cur >= prevOffset)
                {
                    long diff = cur - prevOffset;
                    if (diff >= rec.TensorSize && diff < bestDiff)
                    {
                        bestDiff = diff;
                        bestOffset = prevOffset;
                    }
                }
                prevOffset = Math.Max(prevOffset, (cur + r[id].TensorSize + align - 1) / align * align);
            }
            if (bestOffset == NoDist) bestOffset = prevOffset;
            int at = 0;
            while (at < allocs.Count && res.Offsets[allocs[at]] <= bestOffset) at++;
            allocs.Insert(at, idx);
            res.Offsets[idx] = bestOffset;
            res.TotalSize = Math.Max(res.TotalSize, bestOffset + rec.TensorSize);
        }
        return res;
    }
}
