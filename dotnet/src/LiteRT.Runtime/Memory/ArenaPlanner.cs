// Port of tflite/arena_planner.{h,cc} and tflite/graph_info.h (GraphInfo interface).
namespace LiteRT.Runtime.Memory;

/// <summary>Port of <c>GraphInfo</c>.</summary>
public interface IGraphInfo
{
    int NumTensors { get; }
    TfLiteTensor Tensor(int index);
    int NumExecutionNodes { get; }
    /// <summary>Number of nodes in the graph, including ones replaced by delegates (<c>num_total_nodes</c>).</summary>
    int NumTotalNodes => NumExecutionNodes;
    /// <summary>Original node index of execution-plan entry <paramref name="executionIndex"/> (<c>node_index</c>).</summary>
    int NodeIndex(int executionIndex) => executionIndex;
    TfLiteNode Node(int executionIndex);
    TfLiteRegistration Registration(int executionIndex);
    IReadOnlyList<int> Inputs { get; }
    IReadOnlyList<int> Outputs { get; }
    IReadOnlyList<int> Variables { get; }
}

/// <summary>Port of <c>MemoryPlanner</c>.</summary>
public interface IMemoryPlanner : IDisposable
{
    void ResetAllocations();
    void ResetAllocationsAfter(int node);
    void PlanAllocations();
    void ExecuteAllocations(int firstNode, int lastNode);
    void ReleaseNonPersistentMemory();
    void AcquireNonPersistentMemory();
    bool HasNonPersistentMemory { get; }
    (long arenaSize, long persistentArenaSize) GetAllocInfo();
}

/// <summary>
/// Port of <c>ArenaPlanner</c>: plans tensor lifetimes over the execution plan and assigns
/// arena offsets (greedy by size), sharing in-place-capable tensors.
/// </summary>
public sealed unsafe class ArenaPlanner : IMemoryPlanner
{
    private const int LastActiveNodeUndefined = int.MaxValue;
    private const int NodeNotAssigned = int.MaxValue;
    private const int ScalarTensorBytes = 4;

    private readonly IGraphInfo _graph;
    private readonly SimpleMemoryArena _arena = new(TfLiteConstants.DefaultTensorAlignment);
    private readonly SimpleMemoryArena _persistentArena = new(TfLiteConstants.DefaultTensorAlignment);
    private readonly bool _preserveAllTensors;
    private readonly int _tensorAlignment;
    private bool _hasNonPersistentMemory;
    private int _lastActiveNode = LastActiveNodeUndefined;

    private readonly List<ArenaAllocWithUsageInterval> _allocs = [];
    private readonly List<int> _allocNode = [];
    private readonly List<int> _deallocNode = [];
    private readonly List<HashSet<int>> _nodesToTensors = [];
    private int[] _refcounts = [];
    private readonly Dictionary<int, int> _actualTensorId = [];

    public ArenaPlanner(IGraphInfo graph, bool preserveAllTensors, int tensorAlignment)
    {
        _graph = graph;
        _preserveAllTensors = preserveAllTensors;
        _tensorAlignment = tensorAlignment;
    }

    public void Dispose()
    {
        _arena.ReleaseBuffer();
        _persistentArena.ReleaseBuffer();
    }

    public bool HasNonPersistentMemory => _hasNonPersistentMemory;

    public (long arenaSize, long persistentArenaSize) GetAllocInfo() => (_arena.BufferSize, _persistentArena.BufferSize);

    private static void Resize<T>(List<T> list, int size, T value)
    {
        if (list.Count > size) list.RemoveRange(size, list.Count - size);
        while (list.Count < size) list.Add(value);
    }

    public void ResetAllocations()
    {
        _arena.ClearPlan();
        _persistentArena.ClearPlan();
        _allocs.Clear();
        Resize(_allocs, _graph.NumTensors, ArenaAllocWithUsageInterval.Empty);
        _lastActiveNode = LastActiveNodeUndefined;
    }

    public void ResetAllocationsAfter(int node)
    {
        for (int i = 0; i < _allocs.Count; ++i)
        {
            if (_allocs[i].FirstNode > node && _allocs[i].Size > 0)
            {
                var tensor = _graph.Tensor(i);
                if (tensor.AllocationType == TfLiteAllocationType.ArenaRw)
                {
                    _allocs[i] = ArenaAllocWithUsageInterval.Empty;
                    tensor.Data = null;
                }
            }
        }
        if (_lastActiveNode > node)
            _arena.CalculateActiveAllocs(_allocs, node);
        else
            _arena.PurgeAfter(node);
        _lastActiveNode = node;
    }

    private int FindSharedTensor(int tensorIndex) =>
        _actualTensorId.TryGetValue(tensorIndex, out int actual) ? actual : tensorIndex;

    private bool InputTensorCanBeShared(TfLiteTensor input, TfLiteTensor output, int inputId, int outputId, bool tensorChanged)
    {
        if (tensorChanged)
        {
            if (input.Bytes != output.Bytes || input.Bytes <= ScalarTensorBytes) return false;
            if (_refcounts[inputId] > 1) return false;
        }
        foreach (int i in _graph.Inputs) if (i == inputId) return false;
        foreach (int o in _graph.Outputs) if (o == outputId) return false;
        if (input.AllocationType != output.AllocationType && input.AllocationType != TfLiteAllocationType.ArenaRw)
            return false;
        if (_preserveAllTensors) return false;
        return true;
    }

    private void IdentifyInPlaceTensors()
    {
        _actualTensorId.Clear();
        int numNodes = _graph.NumExecutionNodes;
        int[] pending = (int[])_refcounts.Clone();
        for (int i = 0; i < numNodes; ++i)
        {
            var reg = _graph.Registration(i);
            var node = _graph.Node(i);
            foreach (int t in node.Inputs)
                if (t != TfLiteConstants.OptionalTensor) --pending[FindSharedTensor(t)];
            if (node.Outputs.Length < 1) continue;
            bool tensorChanged = (reg.InplaceOperator & TfLiteInPlaceOp.DataUnmodified) == 0;
            if (reg.InplaceOperator == TfLiteInPlaceOp.None) continue;
            int inputId = -1;
            int outputId = node.Outputs[0];
            var outputTensor = _graph.Tensor(outputId);
            int loopEnd = Math.Min(TfLiteConstants.MaxSharableOpInputs, node.Inputs.Length);
            for (int k = 0; k < loopEnd; ++k)
            {
                if (node.Inputs[k] == TfLiteConstants.OptionalTensor) continue;
                bool shareable = ((int)reg.InplaceOperator & ((int)TfLiteInPlaceOp.Input0Shared << k)) != 0;
                if (shareable && InputTensorCanBeShared(_graph.Tensor(node.Inputs[k]), outputTensor, node.Inputs[k], outputId, tensorChanged))
                {
                    inputId = node.Inputs[k];
                    break;
                }
            }
            if (inputId == -1) continue;
            int actualOutputTensorId = FindSharedTensor(inputId);
            if (tensorChanged)
            {
                if (_refcounts[actualOutputTensorId] > 1) continue;
                if (pending[actualOutputTensorId] > 0) continue;
            }
            _actualTensorId[outputId] = actualOutputTensorId;
            pending[actualOutputTensorId] += pending[outputId];
        }
    }

    public void PlanAllocations()
    {
        int numTensors = _graph.NumTensors;
        ResetAllocations();
        _allocNode.Clear(); Resize(_allocNode, numTensors, NodeNotAssigned);
        _deallocNode.Clear(); Resize(_deallocNode, numTensors, NodeNotAssigned);
        _nodesToTensors.Clear();
        for (int i = 0; i < Math.Max(_graph.NumExecutionNodes, 1); i++) _nodesToTensors.Add([]);
        _refcounts = new int[numTensors];

        void Allocate(int node, int tensor)
        {
            if (_allocNode[tensor] != NodeNotAssigned) return;
            if (_deallocNode[tensor] != NodeNotAssigned) throw new TfLiteException("Tensor deallocated before allocation.");
            _allocNode[tensor] = node;
        }
        void Deallocate(int node, int tensor)
        {
            if (_allocNode[tensor] == NodeNotAssigned) return;
            if (_deallocNode[tensor] != NodeNotAssigned) throw new TfLiteException("Tensor deallocated twice.");
            _deallocNode[tensor] = node;
        }

        foreach (int t in _graph.Outputs)
            if (t != TfLiteConstants.OptionalTensor) ++_refcounts[t];
        foreach (int t in _graph.Variables)
        {
            ++_refcounts[t];
            Allocate(0, t);
            _nodesToTensors[0].Add(t);
        }
        foreach (int t in _graph.Inputs)
        {
            if (t == TfLiteConstants.OptionalTensor) continue;
            ++_refcounts[t];
            Allocate(0, t);
            _nodesToTensors[0].Add(t);
        }
        int[] refcounts = (int[])_refcounts.Clone();
        int numNodes = _graph.NumExecutionNodes;
        for (int i = 0; i < numNodes; ++i)
            foreach (int t in _graph.Node(i).Inputs)
                if (t != TfLiteConstants.OptionalTensor) ++_refcounts[t];

        IdentifyInPlaceTensors();

        for (int i = 0; i < numNodes; ++i)
            foreach (int t in _graph.Node(i).Inputs)
                if (t != TfLiteConstants.OptionalTensor) ++refcounts[FindSharedTensor(t)];

        for (int i = 0; i < numNodes; ++i)
        {
            var node = _graph.Node(i);
            foreach (int t in node.Outputs)
            {
                if (t == TfLiteConstants.OptionalTensor) continue;
                _nodesToTensors[i].Add(t);
                Allocate(i, t);
            }
            if (!_preserveAllTensors)
            {
                foreach (int t0 in node.Inputs)
                {
                    if (t0 == TfLiteConstants.OptionalTensor) continue;
                    int t = FindSharedTensor(t0);
                    if (--refcounts[t] == 0) Deallocate(i, t);
                }
            }
        }
    }

    public void ExecuteAllocations(int firstNode, int lastNode)
    {
        int numTensors = _graph.NumTensors;
        if (numTensors < _allocs.Count) throw new TfLiteException("Tensor count shrank.");
        Resize(_allocNode, numTensors, NodeNotAssigned);
        Resize(_deallocNode, numTensors, NodeNotAssigned);
        Resize(_allocs, numTensors, ArenaAllocWithUsageInterval.Empty);
        int numNodes = _graph.NumExecutionNodes;
        for (int i = firstNode; i <= lastNode && i < numNodes; ++i)
        {
            foreach (int t in _graph.Node(i).Temporaries)
            {
                _allocNode[t] = i;
                _nodesToTensors[i].Add(t);
                if (!_preserveAllTensors) _deallocNode[t] = i;
            }
        }

        var tensorsAllocated = new List<int>();
        CalculateAllocations(firstNode, lastNode, tensorsAllocated);
        bool reallocated = Commit();
        if (reallocated)
        {
            for (int i = 0; i < numTensors; ++i) ResolveTensorAllocation(i);
        }
        else
        {
            foreach (int t in tensorsAllocated) ResolveTensorAllocation(t);
        }
    }

    public void ReleaseNonPersistentMemory()
    {
        _arena.ReleaseBuffer();
        _hasNonPersistentMemory = false;
        for (int i = 0; i < _graph.NumTensors; ++i)
        {
            var t = _graph.Tensor(i);
            if (t.AllocationType == TfLiteAllocationType.ArenaRw) t.Data = null;
        }
    }

    public void AcquireNonPersistentMemory()
    {
        _arena.Commit();
        _hasNonPersistentMemory = true;
        for (int i = 0; i < _graph.NumTensors; ++i)
            if (_graph.Tensor(i).AllocationType == TfLiteAllocationType.ArenaRw)
                ResolveTensorAllocation(i);
    }

    private bool Commit()
    {
        bool a = _arena.Commit();
        _hasNonPersistentMemory = true;
        bool b = _persistentArena.Commit();
        return a | b;
    }

    private void CreateTensorAllocationVector(List<int> tensors)
    {
        int Compare(int idx1, int idx2)
        {
            if (idx1 == idx2) return 0;
            bool whole1 = _allocNode[idx1] == 0 && _deallocNode[idx1] == NodeNotAssigned;
            bool whole2 = _allocNode[idx2] == 0 && _deallocNode[idx2] == NodeNotAssigned;
            if (whole1) return whole2 ? idx1.CompareTo(idx2) : -1;
            if (whole2) return 1;
            long s1 = _graph.Tensor(idx1).Bytes, s2 = _graph.Tensor(idx2).Bytes;
            if (s1 != s2) return s2.CompareTo(s1);
            int c = _allocNode[idx1].CompareTo(_allocNode[idx2]);
            // Port note: std::sort leaves equal elements unordered; break ties by index for determinism.
            return c != 0 ? c : idx1.CompareTo(idx2);
        }
        tensors.Sort(Compare);
    }

    private void CalculateAllocations(int firstNode, int lastNode, List<int> tensorsAllocated)
    {
        var toAllocate = new List<int>();
        for (int i = firstNode; i <= lastNode && i < _nodesToTensors.Count; ++i)
        {
            // Port note: unordered_set iteration order is irrelevant; the list is sorted below.
            var set = _nodesToTensors[i];
            var sorted = new List<int>(set);
            sorted.Sort();
            toAllocate.AddRange(sorted);
        }
        foreach (int ti in toAllocate)
        {
            var t = _graph.Tensor(ti);
            if (t.AllocationType == TfLiteAllocationType.ArenaRw)
            {
                if (_allocs[ti].Size < t.Bytes) tensorsAllocated.Add(ti);
            }
            else if (t.AllocationType == TfLiteAllocationType.ArenaRwPersistent)
            {
                tensorsAllocated.Add(ti);
            }
        }
        if (tensorsAllocated.Count == 0)
        {
            _lastActiveNode = lastNode;
            return;
        }
        if (firstNode < _lastActiveNode)
        {
            _arena.ResetAllocs();
            _lastActiveNode = firstNode;
        }
        else
        {
            _arena.PurgeActiveAllocs(firstNode);
        }
        CreateTensorAllocationVector(tensorsAllocated);
        foreach (int ti in tensorsAllocated)
        {
            var t = _graph.Tensor(ti);
            if (_actualTensorId.TryGetValue(ti, out int root))
            {
                var rt = _graph.Tensor(root);
                if (rt.AllocationType != TfLiteAllocationType.ArenaRw || rt.Bytes != t.Bytes)
                    _actualTensorId.Remove(ti);
                else
                    continue;
            }
            if (t.AllocationType == TfLiteAllocationType.ArenaRw)
            {
                var a = _allocs[ti];
                _arena.Allocate(_tensorAlignment, t.Bytes, ti, _allocNode[ti], _deallocNode[ti], ref a);
                _allocs[ti] = a;
            }
            if (t.AllocationType == TfLiteAllocationType.ArenaRwPersistent && _allocs[ti].Size == 0)
            {
                if (_allocs[ti].Size < t.Bytes)
                {
                    var a = _allocs[ti];
                    _persistentArena.Allocate(_tensorAlignment, t.Bytes, ti, _allocNode[ti], int.MaxValue, ref a);
                    _allocs[ti] = a;
                }
            }
        }
        _lastActiveNode = lastNode;
    }

    private static bool SameArena(TfLiteTensor root, TfLiteTensor t) =>
        (root.AllocationType == TfLiteAllocationType.ArenaRw && t.AllocationType == TfLiteAllocationType.ArenaRw) ||
        (root.AllocationType == TfLiteAllocationType.ArenaRwPersistent && t.AllocationType == TfLiteAllocationType.ArenaRwPersistent);

    private void ResolveTensorAllocation(int tensorIndex)
    {
        var tensor = _graph.Tensor(tensorIndex);
        int rootIndex = _actualTensorId.TryGetValue(tensorIndex, out int r) ? r : tensorIndex;
        var root = _graph.Tensor(rootIndex);
        if (rootIndex != tensorIndex && SameArena(root, tensor))
        {
            ResolveTensorAllocation(rootIndex);
            tensor.Data = root.Data;
            return;
        }
        if (tensor.AllocationType == TfLiteAllocationType.ArenaRw)
        {
            if (_allocs[tensorIndex].Size != 0)
                tensor.Data = _arena.ResolveAlloc(_allocs[tensorIndex]);
        }
        if (tensor.AllocationType == TfLiteAllocationType.ArenaRwPersistent)
            tensor.Data = _persistentArena.ResolveAlloc(_allocs[tensorIndex]);
    }
}
