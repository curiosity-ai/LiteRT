// Port of tflite/core/c/builtin_op_data.h (the subset used by ported kernels).
namespace LiteRT.Runtime;

/// <summary>Port of <c>TfLitePaddingValues</c>.</summary>
public struct TfLitePaddingValues
{
    public int Width;
    public int Height;
    public int WidthOffset;
    public int HeightOffset;
}

public sealed class TfLiteConvParams
{
    public TfLitePadding Padding;
    public int StrideWidth, StrideHeight;
    public int DilationWidthFactor, DilationHeightFactor;
    public TfLiteFusedActivation Activation;
    public TfLiteType QuantizedBiasType;
}

public sealed class TfLitePoolParams
{
    public TfLitePadding Padding;
    public int StrideWidth, StrideHeight;
    public int FilterWidth, FilterHeight;
    public TfLiteFusedActivation Activation;
    public TfLitePaddingValues ComputedPadding;
}

public sealed class TfLiteDepthwiseConvParams
{
    public TfLitePadding Padding;
    public int StrideWidth, StrideHeight;
    public int DepthMultiplier;
    public TfLiteFusedActivation Activation;
    public int DilationWidthFactor, DilationHeightFactor;
}

public sealed class TfLiteTransposeConvParams
{
    public TfLitePadding Padding;
    public int StrideWidth, StrideHeight;
    public TfLiteFusedActivation Activation;
    public TfLiteType QuantizedBiasType;
}

public sealed class TfLiteAddParams
{
    public TfLiteFusedActivation Activation;
    public bool PotScaleInt16;
}

public sealed class TfLiteSubParams
{
    public TfLiteFusedActivation Activation;
    public bool PotScaleInt16;
}

public sealed class TfLiteMulParams { public TfLiteFusedActivation Activation; }
public sealed class TfLiteDivParams { public TfLiteFusedActivation Activation; }

public enum TfLiteFullyConnectedWeightsFormat
{
    Default = 0,
    Shuffled4x16Int8 = 1,
}

public sealed class TfLiteFullyConnectedParams
{
    public TfLiteFusedActivation Activation;
    public TfLiteFullyConnectedWeightsFormat WeightsFormat;
    public bool KeepNumDims;
    public bool AsymmetricQuantizeInputs;
    public TfLiteType QuantizedBiasType;
}

public sealed class TfLiteSoftmaxParams { public float Beta; }
public sealed class TfLiteConcatenationParams { public int Axis; public TfLiteFusedActivation Activation; }
public sealed class TfLiteReshapeParams { public int[] Shape = []; public int NumDimensions; }
public sealed class TfLiteReducerParams { public bool KeepDims; }
public sealed class TfLiteSqueezeParams { public int[] SqueezeDims = []; }

public sealed class TfLiteStridedSliceParams
{
    public int BeginMask, EndMask, EllipsisMask, NewAxisMask, ShrinkAxisMask;
    public bool Offset;
}

public sealed class TfLiteGatherParams { public int Axis; public int BatchDims; }
public sealed class TfLiteSplitParams { public int NumSplits; }
public sealed class TfLiteSplitVParams { public int NumSplits; }
public sealed class TfLitePackParams { public int ValuesCount; public int Axis; }
public sealed class TfLiteUnpackParams { public int Num; public int Axis; }
public sealed class TfLiteResizeBilinearParams { public bool AlignCorners; public bool HalfPixelCenters; }
public sealed class TfLiteResizeNearestNeighborParams { public bool AlignCorners; public bool HalfPixelCenters; }
public sealed class TfLiteArgMaxParams { public TfLiteType OutputType; }
public sealed class TfLiteArgMinParams { public TfLiteType OutputType; }
public sealed class TfLiteL2NormParams { public TfLiteFusedActivation Activation; }
public sealed class TfLiteLeakyReluParams { public float Alpha; }
public sealed class TfLiteGeluParams { public bool Approximate; }
public sealed class TfLiteBatchMatMulParams { public bool AdjX, AdjY, AsymmetricQuantizeInputs; }
public sealed class TfLiteShapeParams { public TfLiteType OutType; }
public sealed class TfLiteCastParams { public TfLiteType InDataType, OutDataType; }
public sealed class TfLiteLocalResponseNormParams { public int Radius; public float Bias, Alpha, Beta; }
public sealed class TfLiteSpaceToDepthParams { public int BlockSize; }
public sealed class TfLiteDepthToSpaceParams { public int BlockSize; }
public sealed class TfLiteMirrorPaddingParams { public bool Symmetric; }
public sealed class TfLiteOneHotParams { public int Axis; }
public sealed class TfLiteCumsumParams { public bool Exclusive, Reverse; }
public sealed class TfLiteRankParams { }
public sealed class TfLiteTopKV2Params { }
public sealed class TfLiteReverseSequenceParams { public int SeqDim, BatchDim; }
public sealed class TfLiteBucketizeParams { public float[] Boundaries = []; }
public sealed class TfLiteConv3DParams
{
    public TfLitePadding Padding;
    public int StrideWidth, StrideHeight, StrideDepth;
    public int DilationWidthFactor = 1, DilationHeightFactor = 1, DilationDepthFactor = 1;
    public TfLiteFusedActivation Activation;
}
public sealed class TfLiteReduceWindowParams { public int ReduceFunction; }
public sealed class TfLiteRNNParams { public TfLiteFusedActivation Activation; public bool AsymmetricQuantizeInputs; }
public sealed class TfLiteSequenceRNNParams { public bool TimeMajor; public TfLiteFusedActivation Activation; public bool AsymmetricQuantizeInputs; }
public sealed class TfLiteBidirectionalSequenceRNNParams
{
    public bool TimeMajor, MergeOutputs, AsymmetricQuantizeInputs;
    public TfLiteFusedActivation Activation;
}
public sealed class TfLiteSVDFParams { public int Rank; public TfLiteFusedActivation Activation; public bool AsymmetricQuantizeInputs; }
public sealed class TfLiteBidirectionalSequenceLSTMParams
{
    public TfLiteFusedActivation Activation;
    public float CellClip, ProjClip;
    public bool MergeOutputs, TimeMajor, AsymmetricQuantizeInputs;
}
public sealed class TfLiteRandomParams { public long Seed, Seed2; }
public sealed class TfLiteUniqueParams { public TfLiteType IndexOutType = TfLiteType.Int32; }
public sealed class TfLiteIfParams { public int ThenSubgraphIndex, ElseSubgraphIndex; }
public sealed class TfLiteWhileParams { public int CondSubgraphIndex, BodySubgraphIndex; }
public sealed class TfLiteCallOnceParams { public int InitSubgraphIndex; }
public sealed class TfLiteVarHandleParams { public string? Container, SharedName; }
public sealed class TfLiteUnidirectionalSequenceLSTMParams
{
    public TfLiteFusedActivation Activation;
    public float CellClip, ProjClip;
    public bool TimeMajor, AsymmetricQuantizeInputs, DiagonalRecurrentTensors;
    /// <summary>Port note: the (non-sequence) LSTM op is parsed into these params; BASIC is its legacy kernel type.</summary>
    public bool IsLstmOp, BasicKernel;
}

/// <summary>Port of <c>TfLiteHashtableParams</c>.</summary>
public sealed class TfLiteHashtableParams { public int TableId; public TfLiteType KeyDtype, ValueDtype; }

/// <summary>Port of <c>TfLiteSkipGramParams</c>.</summary>
public sealed class TfLiteSkipGramParams { public int NgramSize, MaxSkipSize; public bool IncludeAllNgrams; }

/// <summary>Port of <c>TfLiteLSHProjectionType</c>.</summary>
public enum TfLiteLshProjectionType { Unknown = 0, Sparse = 1, Dense = 2 }

/// <summary>Port of <c>TfLiteLSHProjectionParams</c>.</summary>
public sealed class TfLiteLSHProjectionParams { public TfLiteLshProjectionType Type; }

/// <summary>Port of <c>TfLiteCombinerType</c>.</summary>
public enum TfLiteCombinerType { Sum = 0, Mean = 1, Sqrtn = 2 }

/// <summary>Port of <c>TfLiteEmbeddingLookupSparseParams</c>.</summary>
public sealed class TfLiteEmbeddingLookupSparseParams { public TfLiteCombinerType Combiner; }

/// <summary>Port of <c>TfLiteFakeQuantParams</c>.</summary>
public sealed class TfLiteFakeQuantParams { public float Min, Max; public int NumBits; public bool NarrowRange; }

public sealed class TfLiteStablehloGatherParams
{
    public long[] OffsetDims = [], CollapsedSliceDims = [], StartIndexMap = [], SliceSizes = [];
    public long IndexVectorDim;
    public bool IndicesAreSorted;
}

public sealed class TfLiteStablehloScatterParams
{
    public bool IndicesAreSorted, UniqueIndices;
    public long[] UpdateWindowDims = [], InsertedWindowDims = [], ScatterDimsToOperandDims = [];
    public long IndexVectorDim;
    public int UpdateComputationSubgraphIndex;
}

public sealed class TfLiteStablehloPadParams { public long[] EdgePaddingLow = [], EdgePaddingHigh = [], InteriorPadding = []; }

public sealed class TfLiteStablehloReduceWindowParams
{
    public long[] WindowDimensions = [], WindowStrides = [], BaseDilations = [], WindowDilations = [], Padding = [];
    public int BodySubgraphIndex;
}

/// <summary>Port of <c>TfLiteRngAlgorithm</c>.</summary>
public enum TfLiteRngAlgorithm { Default = 0, Philox = 1, Threefry = 2 }

public sealed class TfLiteStablehloRngBitGeneratorParams { public TfLiteRngAlgorithm Algorithm; }

public sealed class TfLiteStablehloCaseParams { public int[] BranchSubgraphIndices = []; }

public sealed class TfLiteStablehloCompositeParams { public string Name = ""; public int SubgraphIndex, Version; public byte[] Attributes = []; }
