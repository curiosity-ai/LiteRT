// Ports of tflite/kernels/densify.cc (+ the sparse→dense half of
// tflite/kernels/internal/utils/sparsity_format_converter.cc, reference_ops::Densify) and
// tflite/kernels/fake_quant.cc (reference_ops::FakeQuant, NudgeQuantizationRange, FakeQuantizeArray).
using static LiteRT.Runtime.Kernels.KernelUtil;

namespace LiteRT.Runtime.Kernels.Ops;

public static unsafe class SparseKernels
{
    private sealed class DensifyData { public bool Initialized; }

    public static TfLiteRegistration RegisterDensify() => new()
    {
        Init = (c, n, b) => new DensifyData(),
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 1);
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            Ensure(input.Type != TfLiteType.String);
            Ensure(IsConstantTensor(input));
            Ensure(input.Sparsity != null);
            output.Type = input.Type;
            output.Name = "Densify_output";
            output.AllocationType = TfLiteAllocationType.ArenaRwPersistent;
            output.QuasiStatic = true;
            return c.ResizeTensor(output, (int[])input.Dims.Clone());
        },
        Invoke = (c, n) =>
        {
            var d = (DensifyData)n.UserData!;
            if (d.Initialized) return TfLiteStatus.Ok;
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            int es = input.Type switch
            {
                TfLiteType.Float32 => 4,
                TfLiteType.Float16 => 2,
                TfLiteType.Int8 => 1,
                _ => 0,
            };
            EnsureMsg(es != 0, $"Type {input.Type.GetName()} not supported.");
            new FormatConverter(input.Dims, input.Sparsity!).SparseToDense(input.Data, output.NumElements, output.Data, es);
            d.Initialized = true;
            return TfLiteStatus.Ok;
        },
    };

    /// <summary>Port of <c>sparsity::FormatConverter</c> (sparse → dense direction).</summary>
    internal sealed class FormatConverter
    {
        private readonly int[] _denseShape, _traversalOrder, _blockMap, _blockSize = [];
        private readonly bool[] _sparse;
        private readonly int[][] _segments, _indices;
        private readonly int[] _levelSize;
        private readonly long _denseSize;

        public FormatConverter(int[] shape, TfLiteSparsity sparsity)
        {
            _denseShape = shape;
            _denseSize = 1;
            foreach (int d in shape) _denseSize *= d;
            _traversalOrder = sparsity.TraversalOrder;
            _blockMap = sparsity.BlockMap;
            var dm = sparsity.DimMetadata;
            int levels = dm.Length;
            if (_traversalOrder.Length != levels || _traversalOrder.Length != shape.Length + _blockMap.Length)
            {
                _traversalOrder = [];
                _blockMap = [];
                _sparse = [];
                _segments = _indices = [];
                _levelSize = [];
                return;
            }
            _sparse = new bool[levels];
            _segments = new int[levels][];
            _indices = new int[levels][];
            _levelSize = new int[levels];
            for (int i = 0; i < levels; i++)
            {
                _sparse[i] = dm[i].Sparse;
                _levelSize[i] = dm[i].DenseSize;
                _segments[i] = dm[i].ArraySegments;
                _indices[i] = dm[i].ArrayIndices;
            }
            int rank = shape.Length;
            _blockSize = new int[_blockMap.Length];
            for (int i = 0, bd = 0; i < rank; i++)
            {
                if (bd < _blockMap.Length && _blockMap[bd] == i && rank + bd < _traversalOrder.Length)
                {
                    int orig = _traversalOrder[rank + bd];
                    EnsureMsg(orig >= 0 && orig < levels && dm[orig].DenseSize > 0, "Invalid sparsity metadata.");
                    _blockSize[bd] = dm[orig].DenseSize;
                    bd++;
                }
            }
        }

        public void SparseToDense(byte* src, long destSize, byte* dst, int es)
        {
            EnsureMsg(destSize == _denseSize, $"unexpected buffer size for densified data, expected {_denseSize}.");
            new Span<byte>(dst, checked((int)(destSize * es))).Clear();
            EnsureMsg(_traversalOrder.Length == _denseShape.Length + _blockMap.Length && _sparse.Length == _traversalOrder.Length,
                "Invalid sparsity metadata.");
            var indices = new int[_traversalOrder.Length];
            int srcPtr = 0;
            Populate(src, indices, 0, 0, ref srcPtr, dst, es);
        }

        private void Populate(byte* src, int[] indices, int level, int prevIdx, ref int srcPtr, byte* dst, int es)
        {
            if (level == indices.Length)
            {
                int rank = _denseShape.Length;
                Span<int> orig = stackalloc int[rank];
                int i = 0;
                for (; i < rank; i++) orig[_traversalOrder[i]] = indices[i];
                for (; i < indices.Length; i++)
                {
                    int blockIdx = _traversalOrder[i] - rank;
                    int od = _blockMap[blockIdx];
                    orig[od] = orig[od] * _blockSize[blockIdx] + indices[i];
                }
                long flat = 0, sub = 1;
                for (int k = rank - 1; k >= 0; k--)
                {
                    flat += orig[k] * sub;
                    sub *= _denseShape[k];
                }
                Buffer.MemoryCopy(src + (long)srcPtr * es, dst + flat * es, es, es);
                srcPtr++;
                return;
            }
            if (!_sparse[level])
            {
                int size = _levelSize[level];
                for (int i = 0; i < size; i++)
                {
                    indices[level] = i;
                    Populate(src, indices, level + 1, prevIdx * size + i, ref srcPtr, dst, es);
                }
            }
            else if (prevIdx + 1 < _segments[level].Length)
            {
                var seg = _segments[level];
                var idx = _indices[level];
                for (int i = seg[prevIdx]; i < seg[prevIdx + 1]; i++)
                {
                    if (i < idx.Length)
                    {
                        indices[level] = idx[i];
                        Populate(src, indices, level + 1, i, ref srcPtr, dst, es);
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------- FAKE_QUANT
    public static TfLiteRegistration RegisterFakeQuant() => new()
    {
        Prepare = (c, n) =>
        {
            EnsureEq(NumInputs(n), 1);
            EnsureEq(NumOutputs(n), 1);
            var p = (TfLiteFakeQuantParams)n.BuiltinData!;
            EnsureMsg(!p.NarrowRange, "narrow_range FakeQuant is not currently supported at runtime. " +
                "narrow_range is only meant to be applied to weights, not activations");
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            output.Type = input.Type;
            return c.ResizeTensor(output, (int[])input.Dims.Clone());
        },
        Invoke = (c, n) =>
        {
            var p = (TfLiteFakeQuantParams)n.BuiltinData!;
            var input = GetInput(c, n, 0);
            var output = GetOutput(c, n, 0);
            // NudgeQuantizationRange (quant_min = 0, quant_max = 2^bits - 1).
            float qmin = 0, qmax = (1 << p.NumBits) - 1;
            float scale = (p.Max - p.Min) / (qmax - qmin);
            float zpFromMin = qmin - p.Min / scale;
            ushort zp = zpFromMin < qmin ? (ushort)qmin : zpFromMin > qmax ? (ushort)qmax : (ushort)Internal.QuantizationUtil.TfLiteRound(zpFromMin);
            float nudgedMin = (qmin - zp) * scale;
            float nudgedMax = (qmax - zp) * scale;
            // FakeQuantizeArray
            float inv = 1.0f / scale;
            float* x = (float*)input.Data, y = (float*)output.Data;
            long count = output.NumElements;
            for (long i = 0; i < count; i++)
            {
                float clamped = Math.Min(nudgedMax, Math.Max(nudgedMin, x[i]));
                float shifted = clamped - nudgedMin;
                y[i] = Internal.QuantizationUtil.TfLiteRound(shifted * inv) * scale + nudgedMin;
            }
            return TfLiteStatus.Ok;
        },
    };
}
