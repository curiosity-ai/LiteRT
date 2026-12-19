// Port of tflite/graph_info.{h,cc}: NodeSubset and PartitionGraphIntoIndependentNodeSubsets.
using LiteRT.Runtime.Memory;

namespace LiteRT.Runtime;

/// <summary>Port of <c>NodeSubset</c>.</summary>
public sealed class NodeSubset
{
    public enum SubsetType { TfUnexplored = 0, TfPartition, TfNonPartition }
    public SubsetType Type = SubsetType.TfUnexplored;
    /// <summary>Original node indices (not execution-plan indices).</summary>
    public List<int> Nodes = [];
    public List<int> InputTensors = [];
    public List<int> OutputTensors = [];
}

public static class GraphPartitioning
{
    private const int EpochNotReady = -1, EpochAlwaysReady = -2;

    /// <summary>
    /// Port of <c>PartitionGraphIntoIndependentNodeSubsets</c>: splits the execution plan into subsets whose nodes
    /// are all (or all not) in <paramref name="nodesToPartition"/>, in dependency order. With
    /// <paramref name="greedily"/>, schedulable nodes of the current subset's type are pulled forward; ops with
    /// side effects keep their relative order (implicit control edges) unless <paramref name="controlEdges"/> is given.
    /// </summary>
    public static TfLiteStatus PartitionGraphIntoIndependentNodeSubsets(IGraphInfo info, IReadOnlyList<int> nodesToPartition,
        List<NodeSubset> nodeSubsets, bool greedily, IReadOnlyList<(int From, int To)>? controlEdges = null,
        bool disableNodeFusion = false)
    {
        foreach (int n in nodesToPartition)
            if (n < 0 || n >= info.NumTotalNodes) return TfLiteStatus.Error;
        var edges = new List<(int From, int To)>();
        if (controlEdges == null)
        {
            if (greedily)
            {
                for (int last = -1, i = 0; i < info.NumExecutionNodes; i++)
                {
                    if (!info.Node(i).MightHaveSideEffect) continue;
                    if (last != -1) edges.Add((last, i));
                    last = i;
                }
            }
        }
        else edges.AddRange(controlEdges);
        foreach (var (from, to) in edges)
            if (from < 0 || from >= info.NumExecutionNodes || to < 0 || to >= info.NumExecutionNodes) return TfLiteStatus.Error;
        return new Partitioner(info, nodesToPartition, nodeSubsets, greedily, edges, disableNodeFusion).Partition();
    }

    private sealed class Partitioner
    {
        private readonly IGraphInfo _info;
        private readonly List<NodeSubset> _subsets;
        private readonly NodeSubset.SubsetType[] _nodeType;
        private readonly bool _greedily, _disableNodeFusion;
        private readonly List<(int From, int To)> _edges;
        private int[] _tensorEpochs = [], _nodeEpochs = [], _incomingEdges = [];

        public Partitioner(IGraphInfo info, IReadOnlyList<int> nodesToPartition, List<NodeSubset> subsets, bool greedily,
            List<(int, int)> edges, bool disableNodeFusion)
        {
            _info = info;
            _subsets = subsets;
            _greedily = greedily;
            _disableNodeFusion = disableNodeFusion;
            _nodeType = new NodeSubset.SubsetType[info.NumTotalNodes];
            Array.Fill(_nodeType, NodeSubset.SubsetType.TfNonPartition);
            foreach (int n in nodesToPartition) _nodeType[n] = NodeSubset.SubsetType.TfPartition;
            // Uniquefy (sort + unique) like upstream.
            _edges = edges.Distinct().OrderBy(e => e.Item1).ThenBy(e => e.Item2).ToList();
        }

        public TfLiteStatus Partition()
        {
            _subsets.Clear();
            _tensorEpochs = new int[_info.NumTensors];
            Array.Fill(_tensorEpochs, EpochAlwaysReady);
            _nodeEpochs = new int[_info.NumExecutionNodes];
            Array.Fill(_nodeEpochs, EpochNotReady);
            _incomingEdges = new int[_info.NumExecutionNodes];
            foreach (var e in _edges) _incomingEdges[e.To]++;
            for (int i = 0; i < _info.NumExecutionNodes; i++)
                foreach (int o in _info.Node(i).Outputs)
                    if (o != TfLiteConstants.OptionalTensor) _tensorEpochs[o] = EpochNotReady;
            while (true)
            {
                BuildNodeSubset();
                if (_subsets[^1].Nodes.Count == 0)
                {
                    _subsets.RemoveAt(_subsets.Count - 1);
                    break;
                }
            }
            if (Array.IndexOf(_nodeEpochs, EpochNotReady) >= 0) return TfLiteStatus.Error;
            foreach (int output in _info.Outputs)
            {
                int epoch = _tensorEpochs[output];
                if (epoch == EpochAlwaysReady) continue;
                if (epoch < 0 || epoch >= _subsets.Count) return TfLiteStatus.Error;
                _subsets[epoch].OutputTensors.Add(output);
            }
            foreach (var s in _subsets)
            {
                s.InputTensors = s.InputTensors.Distinct().Order().ToList();
                s.OutputTensors = s.OutputTensors.Distinct().Order().ToList();
            }
            return TfLiteStatus.Ok;
        }

        private bool UpdateNode(int nodeIndex)
        {
            var node = _info.Node(nodeIndex);
            var current = _subsets[^1];
            if (_disableNodeFusion && current.Nodes.Count > 0) return false;
            int currentEpoch = _subsets.Count - 1;
            if (_nodeEpochs[nodeIndex] != EpochNotReady) return false;
            foreach (int i in node.Inputs)
                if (i != TfLiteConstants.OptionalTensor && _tensorEpochs[i] == EpochNotReady) return false;
            if (_incomingEdges[nodeIndex] != 0) return false;
            int original = _info.NodeIndex(nodeIndex);
            if (current.Type == NodeSubset.SubsetType.TfUnexplored) current.Type = _nodeType[original];
            if (current.Type != _nodeType[original]) return false;
            _nodeEpochs[nodeIndex] = currentEpoch;
            current.Nodes.Add(original);
            foreach (int o in node.Outputs)
                if (o != TfLiteConstants.OptionalTensor) _tensorEpochs[o] = currentEpoch;
            foreach (int i in node.Inputs)
            {
                if (i == TfLiteConstants.OptionalTensor) continue;
                int inputEpoch = _tensorEpochs[i];
                if (inputEpoch != currentEpoch)
                {
                    current.InputTensors.Add(i);
                    if (inputEpoch >= 0) _subsets[inputEpoch].OutputTensors.Add(i);
                }
            }
            foreach (var e in _edges)
                if (e.From == nodeIndex) _incomingEdges[e.To]--;
            return true;
        }

        private void BuildNodeSubset()
        {
            _subsets.Add(new NodeSubset());
            while (true)
            {
                bool didSomething = false;
                for (int n = 0; n < _info.NumExecutionNodes; n++)
                {
                    if (UpdateNode(n)) didSomething = true;
                    else if (didSomething && !_greedily) return;
                }
                if (!didSomething) return;
            }
        }
    }
}
