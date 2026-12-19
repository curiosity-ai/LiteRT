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
        add(BuiltinOperator.TransposeConv, TransposeConvKernel.Register());
        add(BuiltinOperator.SpaceToDepth, SpaceDepthKernels.RegisterSpaceToDepth());
        add(BuiltinOperator.DepthToSpace, SpaceDepthKernels.RegisterDepthToSpace());
        add(BuiltinOperator.SpaceToBatchNd, SpaceBatchKernels.RegisterSpaceToBatch());
        add(BuiltinOperator.BatchToSpaceNd, SpaceBatchKernels.RegisterBatchToSpace());
        add(BuiltinOperator.GatherNd, GatherScatterNdKernels.RegisterGatherNd());
        add(BuiltinOperator.ScatterNd, GatherScatterNdKernels.RegisterScatterNd());
        add(BuiltinOperator.OneHot, OneHotKernel.Register());
        add(BuiltinOperator.Cumsum, CumsumKernel.Register());
        add(BuiltinOperator.TopkV2, TopKKernel.Register());
        add(BuiltinOperator.Where, WhereKernel.Register());
        add(BuiltinOperator.ReverseV2, ReverseKernels.RegisterReverseV2());
        add(BuiltinOperator.ReverseSequence, ReverseKernels.RegisterReverseSequence());
        add(BuiltinOperator.DynamicUpdateSlice, UpdateLookupKernels.RegisterDynamicUpdateSlice());
        add(BuiltinOperator.EmbeddingLookup, UpdateLookupKernels.RegisterEmbeddingLookup());
        add(BuiltinOperator.AddN, UpdateLookupKernels.RegisterAddN());
        add(BuiltinOperator.BroadcastArgs, UpdateLookupKernels.RegisterBroadcastArgs());
        add(BuiltinOperator.LocalResponseNormalization, LrnAtan2Kernels.RegisterLrn());
        add(BuiltinOperator.Atan2, LrnAtan2Kernels.RegisterAtan2());
        add(BuiltinOperator.MatrixDiag, MatrixDiagKernels.RegisterMatrixDiag());
        add(BuiltinOperator.MatrixSetDiag, MatrixDiagKernels.RegisterMatrixSetDiag());
        add(BuiltinOperator.SegmentSum, SegmentKernels.RegisterSegmentSum());
        add(BuiltinOperator.UnsortedSegmentSum, SegmentKernels.RegisterUnsorted(SegmentKernels.Kind.Sum));
        add(BuiltinOperator.UnsortedSegmentProd, SegmentKernels.RegisterUnsorted(SegmentKernels.Kind.Prod));
        add(BuiltinOperator.UnsortedSegmentMax, SegmentKernels.RegisterUnsorted(SegmentKernels.Kind.Max));
        add(BuiltinOperator.UnsortedSegmentMin, SegmentKernels.RegisterUnsorted(SegmentKernels.Kind.Min));
        add(BuiltinOperator.Bucketize, SegmentKernels.RegisterBucketize());
        add(BuiltinOperator.Unique, UniqueKernel.Register());
        add(BuiltinOperator.Hashtable, HashtableKernels.RegisterHashtable());
        add(BuiltinOperator.Densify, SparseKernels.RegisterDensify());
        add(BuiltinOperator.FakeQuant, SparseKernels.RegisterFakeQuant());
        add(BuiltinOperator.HashtableLookup, TextKernels.RegisterHashtableLookup());
        add(BuiltinOperator.SkipGram, TextKernels.RegisterSkipGram());
        add(BuiltinOperator.LshProjection, TextKernels.RegisterLshProjection());
        add(BuiltinOperator.EmbeddingLookupSparse, TextKernels.RegisterEmbeddingLookupSparse());
        add(BuiltinOperator.HashtableFind, HashtableKernels.RegisterFind());
        add(BuiltinOperator.HashtableImport, HashtableKernels.RegisterImport());
        add(BuiltinOperator.HashtableSize, HashtableKernels.RegisterSize());
        add(BuiltinOperator.SparseToDense, SparseToDenseKernel.Register());
        add(BuiltinOperator.BitwiseXor, BitwiseKernels.RegisterBitwiseXor());
        add(BuiltinOperator.RightShift, BitwiseKernels.RegisterRightShift());
        add(BuiltinOperator.Bitcast, BitcastKernel.Register());
        add(BuiltinOperator.Real, ComplexKernels.RegisterReal());
        add(BuiltinOperator.Imag, ComplexKernels.RegisterImag());
        add(BuiltinOperator.ComplexAbs, ComplexKernels.RegisterComplexAbs());
        add(BuiltinOperator.Rfft2D, Rfft2dKernel.Register());
        add(BuiltinOperator.NonMaxSuppressionV4, NonMaxSuppressionKernel.Register());
        add(BuiltinOperator.NonMaxSuppressionV5, NonMaxSuppressionKernel.Register());
        add(BuiltinOperator.RandomUniform, RandomKernels.RegisterRandomUniform());
        add(BuiltinOperator.RandomStandardNormal, RandomKernels.RegisterRandomStandardNormal());
        add(BuiltinOperator.Multinomial, RandomKernels.RegisterMultinomial());
        add(BuiltinOperator.Conv3D, Conv3DKernel.Register());
        add(BuiltinOperator.Conv3DTranspose, Conv3DTransposeKernel.Register());
        add(BuiltinOperator.Dilate, DilateKernel.Register());
        add(BuiltinOperator.Rnn, RnnKernel.Register());
        add(BuiltinOperator.UnidirectionalSequenceRnn, UnidirectionalSequenceRnnKernel.Register());
        add(BuiltinOperator.BidirectionalSequenceRnn, BidirectionalSequenceRnnKernel.Register());
        add(BuiltinOperator.Svdf, SvdfKernel.Register());
#pragma warning disable CS0618 // deprecated in schema.fbs, still registered upstream
        add(BuiltinOperator.ReduceWindow, ReduceWindowKernel.Register());
#pragma warning restore CS0618
        add(BuiltinOperator.UnidirectionalSequenceLstm, UnidirectionalSequenceLstmKernel.Register());
        add(BuiltinOperator.Lstm, UnidirectionalSequenceLstmKernel.Register());
        add(BuiltinOperator.BidirectionalSequenceLstm, BidirectionalSequenceLstmKernel.Register());
        add(BuiltinOperator.If, IfKernel.Register());
        add(BuiltinOperator.While, WhileKernel.Register());
        add(BuiltinOperator.CallOnce, CallOnceKernel.Register());
        add(BuiltinOperator.VarHandle, ResourceVariableKernels.RegisterVarHandle());
        add(BuiltinOperator.ReadVariable, ResourceVariableKernels.RegisterReadVariable());
        add(BuiltinOperator.AssignVariable, ResourceVariableKernels.RegisterAssignVariable());
        add(BuiltinOperator.Dequantize, DequantizeKernel.Register());
    }
}
