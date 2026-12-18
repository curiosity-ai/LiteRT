using LiteRT.Runtime.Kernels.Ops;
using LiteRT.Schema.Tflite;

namespace LiteRT.Runtime.Kernels;

public sealed partial class BuiltinOpResolver
{
    static partial void RegisterShapeOpsImpl(Action<BuiltinOperator, TfLiteRegistration> add)
    {
        add(BuiltinOperator.Reshape, ReshapeKernel.Register());
        add(BuiltinOperator.Squeeze, SqueezeKernel.Register());
        add(BuiltinOperator.ExpandDims, ExpandDimsKernel.Register());
        add(BuiltinOperator.Shape, ShapeKernel.Register());
        add(BuiltinOperator.Rank, RankKernel.Register());
        add(BuiltinOperator.ZerosLike, ZerosLikeKernel.Register());
        add(BuiltinOperator.Cast, CastKernel.Register());
        add(BuiltinOperator.Fill, FillKernel.Register());
        add(BuiltinOperator.Range, RangeKernel.Register());
        add(BuiltinOperator.Concatenation, ConcatenationKernel.Register());
        add(BuiltinOperator.Pack, PackKernel.Register());
        add(BuiltinOperator.Unpack, UnpackKernel.Register());
        add(BuiltinOperator.Split, SplitKernel.Register());
        add(BuiltinOperator.SplitV, SplitVKernel.Register());
        add(BuiltinOperator.Tile, TileKernel.Register());
        add(BuiltinOperator.BroadcastTo, BroadcastToKernel.Register());
        add(BuiltinOperator.Transpose, TransposeKernel.Register());
        add(BuiltinOperator.Slice, SliceKernel.Register());
        add(BuiltinOperator.StridedSlice, StridedSliceKernel.Register());
        add(BuiltinOperator.Gather, GatherKernel.Register());
        add(BuiltinOperator.Pad, PadKernel.Register());
        add(BuiltinOperator.Padv2, PadKernel.Register());
        add(BuiltinOperator.MirrorPad, PadKernel.RegisterMirrorPad());

        add(BuiltinOperator.Mean, ReduceKernel.Register(ReduceKernel.ReduceType.Mean));
        add(BuiltinOperator.Sum, ReduceKernel.Register(ReduceKernel.ReduceType.Sum));
        add(BuiltinOperator.ReduceMax, ReduceKernel.Register(ReduceKernel.ReduceType.Max));
        add(BuiltinOperator.ReduceMin, ReduceKernel.Register(ReduceKernel.ReduceType.Min));
        add(BuiltinOperator.ReduceProd, ReduceKernel.Register(ReduceKernel.ReduceType.Prod));
        add(BuiltinOperator.ReduceAny, ReduceKernel.Register(ReduceKernel.ReduceType.Any));
        add(BuiltinOperator.ReduceAll, ReduceKernel.Register(ReduceKernel.ReduceType.All));
        add(BuiltinOperator.ArgMax, ArgMinMaxKernel.Register(true));
        add(BuiltinOperator.ArgMin, ArgMinMaxKernel.Register(false));

        add(BuiltinOperator.Equal, ComparisonKernel.Register(ComparisonKernel.Cmp.Equal));
        add(BuiltinOperator.NotEqual, ComparisonKernel.Register(ComparisonKernel.Cmp.NotEqual));
        add(BuiltinOperator.Less, ComparisonKernel.Register(ComparisonKernel.Cmp.Less));
        add(BuiltinOperator.LessEqual, ComparisonKernel.Register(ComparisonKernel.Cmp.LessEqual));
        add(BuiltinOperator.Greater, ComparisonKernel.Register(ComparisonKernel.Cmp.Greater));
        add(BuiltinOperator.GreaterEqual, ComparisonKernel.Register(ComparisonKernel.Cmp.GreaterEqual));
        add(BuiltinOperator.LogicalAnd, LogicalKernel.Register(true));
        add(BuiltinOperator.LogicalOr, LogicalKernel.Register(false));
        add(BuiltinOperator.Select, SelectKernel.Register(false));
        add(BuiltinOperator.SelectV2, SelectKernel.Register(true));

        add(BuiltinOperator.BatchMatmul, BatchMatMulKernel.Register());
        add(BuiltinOperator.ResizeBilinear, ResizeKernel.Register(true));
        add(BuiltinOperator.ResizeNearestNeighbor, ResizeKernel.Register(false));
        add(BuiltinOperator.L2Normalization, L2NormKernel.Register());
        add(BuiltinOperator.Quantize, QuantizeKernel.Register());
        add(BuiltinOperator.Dequantize, DequantizeKernel.Register());
    }
}
