// Delegate API tests: graph partitioning (port of tflite/graph_info_test.cc cases) and
// ModifyGraphWithDelegate / ReplaceNodeSubsetsWithDelegateKernels / buffer handles with a CPU test delegate
// (in the spirit of the delegate tests in tflite/core/interpreter_test.cc).
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using LiteRT.Runtime.Memory;
using LiteRT.Schema.Tflite;
using Xunit;

namespace LiteRT.Tests;

public class GraphPartitionTests
{
    /// <summary>Port of graph_info_test.cc SimpleTestGraph.</summary>
    private sealed class SimpleTestGraph : IGraphInfo
    {
        private readonly List<TfLiteNode> _nodes = [];
        private readonly List<TfLiteTensor> _tensors = [];
        private readonly int _offset;
        public SimpleTestGraph(int[] inputs, int[] outputs, (int[] In, int[] Out, bool SideEffect)[] nodes, int nodeIndexOffset = 0)
        {
            Inputs = inputs;
            Outputs = outputs;
            _offset = nodeIndexOffset;
            Need(inputs);
            Need(outputs);
            for (int i = 0; i < nodeIndexOffset; i++) _nodes.Add(new TfLiteNode());
            foreach (var (i, o, se) in nodes)
            {
                Need(i);
                Need(o);
                _nodes.Add(new TfLiteNode { Inputs = i, Outputs = o, MightHaveSideEffect = se });
            }
        }
        private void Need(int[] t)
        {
            foreach (int x in t)
                while (_tensors.Count <= x) _tensors.Add(new TfLiteTensor());
        }
        public int NumTensors => _tensors.Count;
        public TfLiteTensor Tensor(int index) => _tensors[index];
        public int NumExecutionNodes => _nodes.Count - _offset;
        public int NumTotalNodes => _nodes.Count;
        public int NodeIndex(int executionIndex) => executionIndex + _offset;
        public TfLiteNode Node(int executionIndex) => _nodes[executionIndex + _offset];
        public TfLiteRegistration Registration(int executionIndex) => new();
        public IReadOnlyList<int> Inputs { get; }
        public IReadOnlyList<int> Outputs { get; }
        public IReadOnlyList<int> Variables { get; } = [];
    }

    private static List<NodeSubset> Partition(SimpleTestGraph g, int[] nodes, bool greedily = true, (int, int)[]? edges = null)
    {
        var subsets = new List<NodeSubset>();
        Assert.Equal(TfLiteStatus.Ok, GraphPartitioning.PartitionGraphIntoIndependentNodeSubsets(g, nodes, subsets, greedily, edges));
        return subsets;
    }

    private static void Expect(List<NodeSubset> got, params (NodeSubset.SubsetType Type, int[] Nodes, int[] In, int[] Out)[] want)
    {
        Assert.Equal(want.Length, got.Count);
        for (int i = 0; i < want.Length; i++)
        {
            Assert.Equal(want[i].Type, got[i].Type);
            Assert.Equal(want[i].Nodes, got[i].Nodes);
            Assert.Equal(want[i].In, got[i].InputTensors);
            Assert.Equal(want[i].Out, got[i].OutputTensors);
        }
    }

    private const NodeSubset.SubsetType P = NodeSubset.SubsetType.TfPartition, N = NodeSubset.SubsetType.TfNonPartition;

    [Fact]
    public void Nodes0PartitionNodes0() => Assert.Empty(Partition(new SimpleTestGraph([], [], []), []));

    [Fact]
    public void Nodes1PartitionNodes0() =>
        Expect(Partition(new SimpleTestGraph([0], [1], [([0], [1], false)]), []), (N, [0], [0], [1]));

    [Fact]
    public void Nodes1PartitionNodes0WithOffset() =>
        Expect(Partition(new SimpleTestGraph([0], [1], [([0], [1], false)], nodeIndexOffset: 1), []), (N, [1], [0], [1]));

    [Fact]
    public void Nodes2PartitionNodes1() =>
        Expect(Partition(new SimpleTestGraph([0], [2], [([0], [1], false), ([1], [2], false)]), [1]),
            (N, [0], [0], [1]), (P, [1], [1], [2]));

    [Fact]
    public void Nodes3PartitionNodes2() =>
        Expect(Partition(new SimpleTestGraph([0], [3], [([0], [1], false), ([1], [2], false), ([1, 2], [3], false)]), [0, 2]),
            (P, [0], [0], [1]), (N, [1], [1], [2]), (P, [2], [1, 2], [3]));

    [Fact]
    public void Nodes3PartitionNodes2Greedily() =>
        Expect(Partition(new SimpleTestGraph([0], [2, 3], [([0], [1], false), ([1], [2], false), ([1], [3], false)]), [0, 2]),
            (P, [0, 2], [0], [1, 3]), (N, [1], [1], [2]));

    [Fact]
    public void Nodes3PartitionNodes2ClusteredNonGreedily() =>
        Expect(Partition(new SimpleTestGraph([0], [2, 3], [([0], [1], false), ([1], [2], false), ([1], [3], false)]), [0, 2], greedily: false),
            (P, [0], [0], [1]), (N, [1], [1], [2]), (P, [2], [1], [3]));

    [Fact]
    public void ComplexGreedily() =>
        Expect(Partition(new SimpleTestGraph([0], [4, 7],
                [([0], [1], false), ([1], [2, 5], false), ([2], [3], false), ([3], [4], false), ([5], [6], false), ([6], [7], false)]),
                [0, 1, 4, 5]),
            (P, [0, 1, 4, 5], [0], [2, 7]), (N, [2, 3], [2], [4]));

    [Fact]
    public void ComplexNonGreedily() =>
        Expect(Partition(new SimpleTestGraph([0], [4, 7],
                [([0], [1], false), ([1], [2, 5], false), ([2], [3], false), ([3], [4], false), ([5], [6], false), ([6], [7], false)]),
                [0, 1, 4, 5], greedily: false),
            (P, [0, 1], [0], [2, 5]), (N, [2, 3], [2], [4]), (P, [4, 5], [5], [7]));

    /// <summary>Port of Nodes4PartitionNodes3_WithControlDependency: side-effecting ops keep their order.</summary>
    [Fact]
    public void Nodes4PartitionNodes3WithControlDependency() =>
        Expect(Partition(new SimpleTestGraph([0], [4],
                [([0], [1], true), ([1], [2], true), ([2], [3], false), ([1, 3], [], true), ([1], [4], true)]),
                [0, 1, 3, 4]),
            (P, [0, 1], [0], [1, 2]), (N, [2], [2], [3]), (P, [3, 4], [1, 3], [4]));

    [Fact]
    public void InvalidNodesToPartitionRejected()
    {
        var g = new SimpleTestGraph([0], [1], [([0], [1], false)]);
        Assert.Equal(TfLiteStatus.Error, GraphPartitioning.PartitionGraphIntoIndependentNodeSubsets(g, [1], [], true));
        Assert.Equal(TfLiteStatus.Error, GraphPartitioning.PartitionGraphIntoIndependentNodeSubsets(g, [-1], [], true));
    }

    [Fact]
    public void UnscheduledNodesRejected()
    {
        // A self control edge makes node 1 unschedulable.
        var g = new SimpleTestGraph([0, 1], [2], [([0], [2], false), ([1], [3], false)]);
        Assert.Equal(TfLiteStatus.Error, GraphPartitioning.PartitionGraphIntoIndependentNodeSubsets(g, [0, 1], [], true, [(1, 1)]));
    }

    [Fact]
    public void InvalidControlEdgesRejected()
    {
        var g = new SimpleTestGraph([0], [1], [([0], [1], false)]);
        Assert.Equal(TfLiteStatus.Error, GraphPartitioning.PartitionGraphIntoIndependentNodeSubsets(g, [0], [], true, [(0, 1)]));
    }
}

public unsafe class DelegateTests
{
    /// <summary>
    /// A CPU delegate that claims float ADD / MUL nodes (same-shape operands, no fused activation) and evaluates
    /// each claimed partition itself; with buffer handles it keeps partition outputs in its own buffers and marks
    /// the CPU copies stale, so the runtime has to call CopyFromBufferHandle before CPU nodes or the caller read them.
    /// </summary>
    private sealed class TestDelegate(bool useBufferHandles = false, bool failPrepare = false) : TfLiteDelegate
    {
        public readonly Dictionary<int, float[]> Buffers = [];
        public readonly bool UseBufferHandles = useBufferHandles;
        public int CopiesFromBufferHandle;
        public int KernelsCreated;

        public override TfLiteStatus Prepare(TfLiteContext context)
        {
            if (failPrepare) return TfLiteStatus.Error;
            var claimed = new List<int>();
            foreach (int n in context.GetExecutionPlan())
            {
                var (node, reg) = context.GetNodeAndRegistration(n);
                if (reg.BuiltinCode is BuiltinOperator.Add or BuiltinOperator.Mul &&
                    context.GetTensor(node.Inputs[0]).Type == TfLiteType.Float32) claimed.Add(n);
            }
            var registration = new TfLiteRegistration
            {
                CustomName = "TestDelegate",
                Init = (c, node, _) => new Kernel(this, c, (TfLiteDelegateParams)node.BuiltinData!),
                Invoke = (c, node) => ((Kernel)node.UserData!).Invoke(c),
            };
            return context.ReplaceNodeSubsetsWithDelegateKernels(registration, claimed, this);
        }

        public override TfLiteStatus CopyFromBufferHandle(TfLiteContext context, int bufferHandle, TfLiteTensor tensor)
        {
            CopiesFromBufferHandle++;
            Buffers[bufferHandle].AsSpan().CopyTo(tensor.AsSpan<float>());
            return TfLiteStatus.Ok;
        }

        private sealed class Kernel
        {
            private readonly TestDelegate _d;
            private readonly List<(BuiltinOperator Op, int A, int B, int Out)> _ops = [];
            private readonly HashSet<int> _outputs;

            public Kernel(TestDelegate d, TfLiteContext c, TfLiteDelegateParams p)
            {
                _d = d;
                d.KernelsCreated++;
                _outputs = [.. p.OutputTensors];
                foreach (int n in p.NodesToReplace)
                {
                    var (node, reg) = c.GetNodeAndRegistration(n);
                    _ops.Add((reg.BuiltinCode, node.Inputs[0], node.Inputs[1], node.Outputs[0]));
                }
            }

            public TfLiteStatus Invoke(TfLiteContext c)
            {
                var local = new Dictionary<int, float[]>();
                float[] Read(int t)
                {
                    if (local.TryGetValue(t, out var v)) return v;
                    var tensor = c.GetTensor(t);
                    // Stale tensors of this delegate (outputs of its other partitions) live in its own buffers: the
                    // runtime only copies back for nodes of other delegates / the CPU.
                    if (tensor.DataIsStale && tensor.Delegate == _d) return _d.Buffers[tensor.BufferHandle];
                    return tensor.AsSpan<float>().ToArray();
                }
                foreach (var (op, a, b, o) in _ops)
                {
                    var x = Read(a);
                    var y = Read(b);
                    if (x.Length != y.Length) return TfLiteStatus.Error;
                    var r = new float[x.Length];
                    for (int i = 0; i < r.Length; i++) r[i] = op == BuiltinOperator.Add ? x[i] + y[i] : x[i] * y[i];
                    local[o] = r;
                    if (!_outputs.Contains(o)) continue;
                    var t = c.GetTensor(o);
                    if (_d.UseBufferHandles)
                    {
                        t.BufferHandle = o;
                        _d.Buffers[o] = r;
                        t.DataIsStale = true;
                    }
                    else r.AsSpan().CopyTo(t.AsSpan<float>());
                }
                return TfLiteStatus.Ok;
            }
        }
    }

    private static (Interpreter It, FlatBufferModel Model) Build(TfLiteDelegate? d)
    {
        var model = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, "delegate_chain.tflite"));
        var b = new InterpreterBuilder(model, new BuiltinOpResolver());
        if (d != null) b.AddDelegate(d);
        var it = b.Build();
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        return (it, model);
    }

    private static void RunAndCheck(Interpreter it)
    {
        var io = Npz.Load(Path.Combine(GoldenTests.GoldenDir, "delegate_chain.npz"));
        io["input_0"].Data.CopyTo(it.InputTensor(0).AsBytes());
        Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        for (int o = 0; o < it.Outputs.Count; o++)
        {
            var expected = io[$"output_{o}"].AsFloat();
            var actual = it.OutputTensor(o).AsSpan<float>();
            for (int i = 0; i < expected.Length; i++) Assert.True(MathF.Abs(expected[i] - actual[i]) <= 1e-5f, $"output {o}[{i}]");
        }
    }

    [Fact]
    public void DelegateReplacesClaimedPartitions()
    {
        var d = new TestDelegate();
        var (it, model) = Build(d);
        using var _ = model;
        using var __ = it;
        var sg = it.PrimarySubgraph;
        // Nodes: 0 ADD, 1 MUL, 2 RELU, 3 ADD, 4 TANH, 5 MUL, 6 ADD. Greedy partitioning pulls node 6 into the first
        // partition: [D{0,1,6}, RELU, D{3}, TANH, D{5}].
        Assert.Equal(5, sg.ExecutionPlan.Count);
        Assert.Equal(3, d.KernelsCreated);
        var kinds = sg.ExecutionPlan.Select(n => sg.NodeAndRegistration(n).registration.BuiltinCode).ToArray();
        Assert.Equal([BuiltinOperator.Delegate, BuiltinOperator.Relu, BuiltinOperator.Delegate, BuiltinOperator.Tanh, BuiltinOperator.Delegate], kinds);
        var first = (TfLiteDelegateParams)sg.NodeAndRegistration(sg.ExecutionPlan[0]).node.BuiltinData!;
        Assert.Equal([0, 1, 6], first.NodesToReplace);
        Assert.True(sg.HasDelegates);
        Assert.False(sg.IsFullyDelegated);
        RunAndCheck(it);
    }

    [Fact]
    public void StaleDelegateOutputsAreCopiedBackOnDemand()
    {
        var d = new TestDelegate(useBufferHandles: true);
        var (it, model) = Build(d);
        using var _ = model;
        using var __ = it;
        RunAndCheck(it);
        // RELU / TANH read z / w and the graph outputs v / u were read back: each stale tensor is copied once.
        Assert.True(d.CopiesFromBufferHandle >= 4, $"{d.CopiesFromBufferHandle} copies");
        foreach (int o in it.Outputs) Assert.False(it.PrimarySubgraph.Tensor(o).DataIsStale);
    }

    [Fact]
    public void RemoveAllDelegatesRestoresTheExecutionPlan()
    {
        var (it, model) = Build(new TestDelegate());
        using var _ = model;
        using var __ = it;
        Assert.Equal(TfLiteStatus.Ok, it.RemoveAllDelegates());
        Assert.Equal(7, it.PrimarySubgraph.ExecutionPlan.Count);
        Assert.False(it.PrimarySubgraph.HasDelegates);
        RunAndCheck(it);
    }

    [Fact]
    public void FailingDelegateLeavesTheGraphOnCpu()
    {
        // The builder fails like upstream's; applied to a built interpreter, the error restores the CPU graph.
        using var m = FlatBufferModel.BuildFromFile(Path.Combine(GoldenTests.GoldenDir, "delegate_chain.tflite"));
        Assert.Throws<TfLiteException>(() => new InterpreterBuilder(m, new BuiltinOpResolver()).AddDelegate(new TestDelegate(failPrepare: true)).Build());
        var (it, model) = Build(null);
        using var _ = model;
        using var __ = it;
        Assert.Equal(TfLiteStatus.DelegateError, it.ModifyGraphWithDelegate(new TestDelegate(failPrepare: true)));
        Assert.Equal(7, it.PrimarySubgraph.ExecutionPlan.Count);
        Assert.False(it.PrimarySubgraph.HasDelegates);
        RunAndCheck(it);
    }

    [Fact]
    public void ResizeUndoesAndAllocateRedoesDelegation()
    {
        var d = new TestDelegate();
        var (it, model) = Build(d);
        using var _ = model;
        using var __ = it;
        // A static-shape delegate leaves the graph immutable; resizing undoes the delegation.
        Assert.Equal(TfLiteStatus.Ok, it.ResizeInputTensor(it.Inputs[0], [1, 4, 4, 8]));
        Assert.Equal(TfLiteStatus.Ok, it.ResizeInputTensor(it.Inputs[0], [1, 4, 4, 8])); // same dims: no-op
        it.PrimarySubgraph.ResizeInputTensor(it.Inputs[0], [1, 4, 8, 4]);
        Assert.Equal(7, it.PrimarySubgraph.ExecutionPlan.Count);
        it.PrimarySubgraph.ResizeInputTensor(it.Inputs[0], [1, 4, 4, 8]);
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        Assert.Equal(5, it.PrimarySubgraph.ExecutionPlan.Count);
        RunAndCheck(it);
    }

    [Fact]
    public void DelegateOnlyContextFunctionsAreForbiddenOutsidePrepare()
    {
        var (it, model) = Build(null);
        using var _ = model;
        using var __ = it;
        Assert.Throws<TfLiteException>(() => it.PrimarySubgraph.Context.GetExecutionPlan());
    }
}
