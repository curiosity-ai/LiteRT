// Port of tflite/core/api/flatbuffer_conversions.cc (ParseOpData and helpers).
// Port note: upstream zero-initialises params when the options table is absent; the port
// mirrors that by constructing params with C# default field values (all zero/false).
using LiteRT.Schema.Tflite;
using S = LiteRT.Schema.Tflite;

namespace LiteRT.Runtime;

public static class BuiltinOptionsParser
{
    public static TfLiteFusedActivation ConvertActivation(ActivationFunctionType a) => a switch
    {
        ActivationFunctionType.None => TfLiteFusedActivation.None,
        ActivationFunctionType.Relu => TfLiteFusedActivation.Relu,
        ActivationFunctionType.ReluN1To1 => TfLiteFusedActivation.ReluN1To1,
        ActivationFunctionType.Relu6 => TfLiteFusedActivation.Relu6,
        ActivationFunctionType.Tanh => TfLiteFusedActivation.Tanh,
        ActivationFunctionType.SignBit => TfLiteFusedActivation.SignBit,
        _ => TfLiteFusedActivation.None,
    };

    public static TfLitePadding ConvertPadding(S.Padding p) => p switch
    {
        S.Padding.Same => TfLitePadding.Same,
        S.Padding.Valid => TfLitePadding.Valid,
        _ => TfLitePadding.Unknown,
    };

    private static TfLiteType OptionalType(TensorType t) => t == 0 ? TfLiteType.NoType : TfLiteTypeExtensions.FromSchema(t);

    /// <summary>Port of <c>ParseOpData</c>: returns the builtin params object for <paramref name="code"/>, or null.</summary>
    public static object? Parse(BuiltinOperator code, Operator op)
    {
        switch (code)
        {
            case BuiltinOperator.Conv2D:
            {
                var p = new TfLiteConvParams();
                var o = op.BuiltinOptionsAsConv2DOptions;
                if (!o.IsNull)
                {
                    p.Padding = ConvertPadding(o.Padding);
                    p.StrideWidth = o.StrideW;
                    p.StrideHeight = o.StrideH;
                    p.Activation = ConvertActivation(o.FusedActivationFunction);
                    p.DilationWidthFactor = o.DilationWFactor;
                    p.DilationHeightFactor = o.DilationHFactor;
                    p.QuantizedBiasType = OptionalType(o.QuantizedBiasType);
                }
                return p;
            }
            case BuiltinOperator.DepthwiseConv2D:
            {
                var p = new TfLiteDepthwiseConvParams();
                var o = op.BuiltinOptionsAsDepthwiseConv2DOptions;
                if (!o.IsNull)
                {
                    p.Padding = ConvertPadding(o.Padding);
                    p.StrideWidth = o.StrideW;
                    p.StrideHeight = o.StrideH;
                    p.DepthMultiplier = o.DepthMultiplier;
                    p.Activation = ConvertActivation(o.FusedActivationFunction);
                    p.DilationWidthFactor = o.DilationWFactor;
                    p.DilationHeightFactor = o.DilationHFactor;
                }
                return p;
            }
            case BuiltinOperator.TransposeConv:
            {
                var p = new TfLiteTransposeConvParams();
                var o = op.BuiltinOptionsAsTransposeConvOptions;
                if (!o.IsNull)
                {
                    p.Padding = ConvertPadding(o.Padding);
                    p.StrideWidth = o.StrideW;
                    p.StrideHeight = o.StrideH;
                    p.Activation = ConvertActivation(o.FusedActivationFunction);
                    p.QuantizedBiasType = OptionalType(o.QuantizedBiasType);
                }
                return p;
            }
            case BuiltinOperator.AveragePool2D:
            case BuiltinOperator.MaxPool2D:
            case BuiltinOperator.L2Pool2D:
            {
                var p = new TfLitePoolParams();
                var o = op.BuiltinOptionsAsPool2DOptions;
                if (!o.IsNull)
                {
                    p.Padding = ConvertPadding(o.Padding);
                    p.StrideWidth = o.StrideW;
                    p.StrideHeight = o.StrideH;
                    p.FilterWidth = o.FilterWidth;
                    p.FilterHeight = o.FilterHeight;
                    p.Activation = ConvertActivation(o.FusedActivationFunction);
                }
                return p;
            }
            case BuiltinOperator.Add:
            {
                var p = new TfLiteAddParams();
                var o = op.BuiltinOptionsAsAddOptions;
                if (!o.IsNull)
                {
                    p.Activation = ConvertActivation(o.FusedActivationFunction);
                    p.PotScaleInt16 = o.PotScaleInt16;
                }
                return p;
            }
            case BuiltinOperator.Sub:
            {
                var p = new TfLiteSubParams();
                var o = op.BuiltinOptionsAsSubOptions;
                if (!o.IsNull)
                {
                    p.Activation = ConvertActivation(o.FusedActivationFunction);
                    p.PotScaleInt16 = o.PotScaleInt16;
                }
                return p;
            }
            case BuiltinOperator.Mul:
            {
                var p = new TfLiteMulParams();
                var o = op.BuiltinOptionsAsMulOptions;
                if (!o.IsNull) p.Activation = ConvertActivation(o.FusedActivationFunction);
                return p;
            }
            case BuiltinOperator.Div:
            {
                var p = new TfLiteDivParams();
                var o = op.BuiltinOptionsAsDivOptions;
                if (!o.IsNull) p.Activation = ConvertActivation(o.FusedActivationFunction);
                return p;
            }
            case BuiltinOperator.FullyConnected:
            {
                var p = new TfLiteFullyConnectedParams();
                var o = op.BuiltinOptionsAsFullyConnectedOptions;
                if (!o.IsNull)
                {
                    p.Activation = ConvertActivation(o.FusedActivationFunction);
                    p.KeepNumDims = o.KeepNumDims;
                    p.AsymmetricQuantizeInputs = o.AsymmetricQuantizeInputs;
                    p.QuantizedBiasType = OptionalType(o.QuantizedBiasType);
                    p.WeightsFormat = o.WeightsFormat switch
                    {
                        FullyConnectedOptionsWeightsFormat.Default => TfLiteFullyConnectedWeightsFormat.Default,
                        FullyConnectedOptionsWeightsFormat.Shuffled4X16Int8 => TfLiteFullyConnectedWeightsFormat.Shuffled4x16Int8,
                        _ => throw new TfLiteException("Unhandled fully-connected weights format."),
                    };
                }
                return p;
            }
            case BuiltinOperator.Softmax:
            {
                var p = new TfLiteSoftmaxParams();
                var o = op.BuiltinOptionsAsSoftmaxOptions;
                if (!o.IsNull) p.Beta = o.Beta;
                return p;
            }
            case BuiltinOperator.Concatenation:
            {
                var p = new TfLiteConcatenationParams();
                var o = op.BuiltinOptionsAsConcatenationOptions;
                if (!o.IsNull)
                {
                    p.Activation = ConvertActivation(o.FusedActivationFunction);
                    p.Axis = o.Axis;
                }
                return p;
            }
            case BuiltinOperator.Reshape:
            {
                var p = new TfLiteReshapeParams();
                var o = op.BuiltinOptionsAsReshapeOptions;
                if (!o.IsNull && o.HasNewShape)
                {
                    var ns = o.NewShape;
                    if (ns.Length > 8) throw new TfLiteException("Found too many dimensions in the input array of operation 'reshape'.");
                    p.Shape = ns.ToArray();
                    p.NumDimensions = ns.Length;
                }
                return p;
            }
            case BuiltinOperator.Mean:
            case BuiltinOperator.Sum:
            case BuiltinOperator.ReduceMax:
            case BuiltinOperator.ReduceMin:
            case BuiltinOperator.ReduceProd:
            case BuiltinOperator.ReduceAny:
            case BuiltinOperator.ReduceAll:
            {
                var p = new TfLiteReducerParams();
                var o = op.BuiltinOptionsAsReducerOptions;
                if (!o.IsNull) p.KeepDims = o.KeepDims;
                return p;
            }
            case BuiltinOperator.Squeeze:
            {
                var p = new TfLiteSqueezeParams();
                var o = op.BuiltinOptionsAsSqueezeOptions;
                if (!o.IsNull && o.HasSqueezeDims)
                {
                    if (o.SqueezeDims.Length > 8) throw new TfLiteException("Too many squeeze dims.");
                    p.SqueezeDims = o.SqueezeDims.ToArray();
                }
                return p;
            }
            case BuiltinOperator.StridedSlice:
            {
                var p = new TfLiteStridedSliceParams();
                var o = op.BuiltinOptionsAsStridedSliceOptions;
                if (!o.IsNull)
                {
                    p.BeginMask = o.BeginMask;
                    p.EndMask = o.EndMask;
                    p.EllipsisMask = o.EllipsisMask;
                    p.NewAxisMask = o.NewAxisMask;
                    p.ShrinkAxisMask = o.ShrinkAxisMask;
                    p.Offset = o.Offset;
                }
                return p;
            }
            case BuiltinOperator.Gather:
            {
                var p = new TfLiteGatherParams();
                var o = op.BuiltinOptionsAsGatherOptions;
                if (!o.IsNull)
                {
                    p.Axis = o.Axis;
                    p.BatchDims = o.BatchDims;
                }
                return p;
            }
            case BuiltinOperator.Split:
            {
                var p = new TfLiteSplitParams();
                var o = op.BuiltinOptionsAsSplitOptions;
                if (!o.IsNull) p.NumSplits = o.NumSplits;
                return p;
            }
            case BuiltinOperator.SplitV:
            {
                var p = new TfLiteSplitVParams();
                var o = op.BuiltinOptionsAsSplitVOptions;
                if (!o.IsNull) p.NumSplits = o.NumSplits;
                return p;
            }
            case BuiltinOperator.Pack:
            {
                var p = new TfLitePackParams();
                var o = op.BuiltinOptionsAsPackOptions;
                if (!o.IsNull)
                {
                    p.ValuesCount = o.ValuesCount;
                    p.Axis = o.Axis;
                }
                return p;
            }
            case BuiltinOperator.Unpack:
            {
                var p = new TfLiteUnpackParams();
                var o = op.BuiltinOptionsAsUnpackOptions;
                if (!o.IsNull)
                {
                    p.Num = o.Num;
                    p.Axis = o.Axis;
                }
                return p;
            }
            case BuiltinOperator.ResizeBilinear:
            {
                var p = new TfLiteResizeBilinearParams();
                var o = op.BuiltinOptionsAsResizeBilinearOptions;
                if (!o.IsNull)
                {
                    p.AlignCorners = o.AlignCorners;
                    p.HalfPixelCenters = o.HalfPixelCenters;
                }
                return p;
            }
            case BuiltinOperator.ResizeNearestNeighbor:
            {
                var p = new TfLiteResizeNearestNeighborParams();
                var o = op.BuiltinOptionsAsResizeNearestNeighborOptions;
                if (!o.IsNull)
                {
                    p.AlignCorners = o.AlignCorners;
                    p.HalfPixelCenters = o.HalfPixelCenters;
                }
                return p;
            }
            case BuiltinOperator.ArgMax:
            {
                var p = new TfLiteArgMaxParams();
                var o = op.BuiltinOptionsAsArgMaxOptions;
                if (!o.IsNull) p.OutputType = TfLiteTypeExtensions.FromSchema(o.OutputType);
                return p;
            }
            case BuiltinOperator.ArgMin:
            {
                var p = new TfLiteArgMinParams();
                var o = op.BuiltinOptionsAsArgMinOptions;
                if (!o.IsNull) p.OutputType = TfLiteTypeExtensions.FromSchema(o.OutputType);
                return p;
            }
            case BuiltinOperator.L2Normalization:
            {
                var p = new TfLiteL2NormParams();
                var o = op.BuiltinOptionsAsL2NormOptions;
                if (!o.IsNull) p.Activation = ConvertActivation(o.FusedActivationFunction);
                return p;
            }
            case BuiltinOperator.LeakyRelu:
            {
                var p = new TfLiteLeakyReluParams();
                var o = op.BuiltinOptionsAsLeakyReluOptions;
                if (!o.IsNull) p.Alpha = o.Alpha;
                return p;
            }
            case BuiltinOperator.Gelu:
            {
                var p = new TfLiteGeluParams();
                var o = op.BuiltinOptionsAsGeluOptions;
                if (!o.IsNull) p.Approximate = o.Approximate;
                return p;
            }
            case BuiltinOperator.BatchMatmul:
            {
                var p = new TfLiteBatchMatMulParams();
                var o = op.BuiltinOptionsAsBatchMatMulOptions;
                if (!o.IsNull)
                {
                    p.AdjX = o.AdjX;
                    p.AdjY = o.AdjY;
                    p.AsymmetricQuantizeInputs = o.AsymmetricQuantizeInputs;
                }
                return p;
            }
            case BuiltinOperator.Shape:
            {
                var p = new TfLiteShapeParams();
                var o = op.BuiltinOptionsAsShapeOptions;
                if (!o.IsNull) p.OutType = TfLiteTypeExtensions.FromSchema(o.OutType);
                return p;
            }
            case BuiltinOperator.Cast:
            {
                var p = new TfLiteCastParams();
                var o = op.BuiltinOptionsAsCastOptions;
                if (!o.IsNull)
                {
                    p.InDataType = TfLiteTypeExtensions.FromSchema(o.InDataType);
                    p.OutDataType = TfLiteTypeExtensions.FromSchema(o.OutDataType);
                }
                return p;
            }
            case BuiltinOperator.LocalResponseNormalization:
            {
                var p = new TfLiteLocalResponseNormParams();
                var o = op.BuiltinOptionsAsLocalResponseNormalizationOptions;
                if (!o.IsNull)
                {
                    p.Radius = o.Radius;
                    p.Bias = o.Bias;
                    p.Alpha = o.Alpha;
                    p.Beta = o.Beta;
                }
                return p;
            }
            case BuiltinOperator.SpaceToDepth:
            {
                var p = new TfLiteSpaceToDepthParams();
                var o = op.BuiltinOptionsAsSpaceToDepthOptions;
                if (!o.IsNull) p.BlockSize = o.BlockSize;
                return p;
            }
            case BuiltinOperator.DepthToSpace:
            {
                var p = new TfLiteDepthToSpaceParams();
                var o = op.BuiltinOptionsAsDepthToSpaceOptions;
                if (!o.IsNull) p.BlockSize = o.BlockSize;
                return p;
            }
            case BuiltinOperator.MirrorPad:
            {
                var p = new TfLiteMirrorPaddingParams();
                var o = op.BuiltinOptionsAsMirrorPadOptions;
                if (!o.IsNull) p.Symmetric = o.Mode == MirrorPadMode.Symmetric;
                return p;
            }
            case BuiltinOperator.OneHot:
            {
                var p = new TfLiteOneHotParams();
                var o = op.BuiltinOptionsAsOneHotOptions;
                if (!o.IsNull) p.Axis = o.Axis;
                return p;
            }
            case BuiltinOperator.Cumsum:
            {
                var p = new TfLiteCumsumParams();
                var o = op.BuiltinOptionsAsCumsumOptions;
                if (!o.IsNull)
                {
                    p.Exclusive = o.Exclusive;
                    p.Reverse = o.Reverse;
                }
                return p;
            }
            case BuiltinOperator.If:
            {
                var o = op.BuiltinOptionsAsIfOptions;
                return o.IsNull ? new TfLiteIfParams() : new TfLiteIfParams { ThenSubgraphIndex = o.ThenSubgraphIndex, ElseSubgraphIndex = o.ElseSubgraphIndex };
            }
            case BuiltinOperator.While:
            {
                var o = op.BuiltinOptionsAsWhileOptions;
                return o.IsNull ? new TfLiteWhileParams() : new TfLiteWhileParams { CondSubgraphIndex = o.CondSubgraphIndex, BodySubgraphIndex = o.BodySubgraphIndex };
            }
            case BuiltinOperator.CallOnce:
            {
                var o = op.BuiltinOptionsAsCallOnceOptions;
                return o.IsNull ? new TfLiteCallOnceParams() : new TfLiteCallOnceParams { InitSubgraphIndex = o.InitSubgraphIndex };
            }
            case BuiltinOperator.VarHandle:
            {
                var o = op.BuiltinOptionsAsVarHandleOptions;
                return o.IsNull ? new TfLiteVarHandleParams() : new TfLiteVarHandleParams { Container = o.Container, SharedName = o.SharedName };
            }
            case BuiltinOperator.UnidirectionalSequenceLstm:
            {
                var p = new TfLiteUnidirectionalSequenceLSTMParams();
                var o = op.BuiltinOptionsAsUnidirectionalSequenceLSTMOptions;
                if (!o.IsNull)
                {
                    p.Activation = ConvertActivation(o.FusedActivationFunction);
                    p.CellClip = o.CellClip;
                    p.ProjClip = o.ProjClip;
                    p.TimeMajor = o.TimeMajor;
                    p.AsymmetricQuantizeInputs = o.AsymmetricQuantizeInputs;
                    p.DiagonalRecurrentTensors = o.DiagonalRecurrentTensors;
                }
                return p;
            }
            case BuiltinOperator.BidirectionalSequenceLstm:
            {
                var p = new TfLiteBidirectionalSequenceLSTMParams { TimeMajor = true };
                var o = op.BuiltinOptionsAsBidirectionalSequenceLSTMOptions;
                if (!o.IsNull)
                {
                    p.Activation = ConvertActivation(o.FusedActivationFunction);
                    p.CellClip = o.CellClip; p.ProjClip = o.ProjClip;
                    p.MergeOutputs = o.MergeOutputs; p.TimeMajor = o.TimeMajor;
                    p.AsymmetricQuantizeInputs = o.AsymmetricQuantizeInputs;
                }
                return p;
            }
            case BuiltinOperator.Lstm:
            {
                var p = new TfLiteUnidirectionalSequenceLSTMParams { IsLstmOp = true, TimeMajor = true };
                var o = op.BuiltinOptionsAsLSTMOptions;
                if (!o.IsNull)
                {
                    p.Activation = ConvertActivation(o.FusedActivationFunction);
                    p.CellClip = o.CellClip;
                    p.ProjClip = o.ProjClip;
                    p.BasicKernel = o.KernelType == LSTMKernelType.Basic;
                    p.AsymmetricQuantizeInputs = o.AsymmetricQuantizeInputs;
                }
                return p;
            }
            case BuiltinOperator.ReverseSequence:
            {
                var p = new TfLiteReverseSequenceParams();
                var o = op.BuiltinOptionsAsReverseSequenceOptions;
                if (!o.IsNull)
                {
                    p.SeqDim = o.SeqDim;
                    p.BatchDim = o.BatchDim;
                }
                return p;
            }
            case BuiltinOperator.Bucketize:
            {
                var p = new TfLiteBucketizeParams();
                var o = op.BuiltinOptionsAsBucketizeOptions;
                if (!o.IsNull && o.HasBoundaries) p.Boundaries = o.Boundaries.ToArray();
                return p;
            }
            case BuiltinOperator.Conv3D:
            case BuiltinOperator.Conv3DTranspose:
            {
                var p = new TfLiteConv3DParams();
                var o = op.BuiltinOptionsAsConv3DOptions;
                if (!o.IsNull)
                {
                    p.Padding = ConvertPadding(o.Padding);
                    p.StrideDepth = o.StrideD; p.StrideHeight = o.StrideH; p.StrideWidth = o.StrideW;
                    p.DilationDepthFactor = o.DilationDFactor; p.DilationHeightFactor = o.DilationHFactor;
                    p.DilationWidthFactor = o.DilationWFactor;
                    p.Activation = ConvertActivation(o.FusedActivationFunction);
                }
                return p;
            }
#pragma warning disable CS0618 // deprecated in schema.fbs, still registered upstream
            case BuiltinOperator.ReduceWindow:
#pragma warning restore CS0618
            {
                var p = new TfLiteReduceWindowParams();
                var o = op.BuiltinOptions2AsReduceWindowOptions;
                if (!o.IsNull) p.ReduceFunction = (int)o.ReduceFunction;
                return p;
            }
            case BuiltinOperator.Rnn:
            {
                var p = new TfLiteRNNParams();
                var o = op.BuiltinOptionsAsRNNOptions;
                if (!o.IsNull) { p.Activation = ConvertActivation(o.FusedActivationFunction); p.AsymmetricQuantizeInputs = o.AsymmetricQuantizeInputs; }
                return p;
            }
            case BuiltinOperator.UnidirectionalSequenceRnn:
            {
                var p = new TfLiteSequenceRNNParams();
                var o = op.BuiltinOptionsAsSequenceRNNOptions;
                if (!o.IsNull)
                {
                    p.TimeMajor = o.TimeMajor; p.Activation = ConvertActivation(o.FusedActivationFunction);
                    p.AsymmetricQuantizeInputs = o.AsymmetricQuantizeInputs;
                }
                return p;
            }
            case BuiltinOperator.BidirectionalSequenceRnn:
            {
                var p = new TfLiteBidirectionalSequenceRNNParams();
                var o = op.BuiltinOptionsAsBidirectionalSequenceRNNOptions;
                if (!o.IsNull)
                {
                    p.TimeMajor = o.TimeMajor; p.MergeOutputs = o.MergeOutputs; p.Activation = ConvertActivation(o.FusedActivationFunction);
                    p.AsymmetricQuantizeInputs = o.AsymmetricQuantizeInputs;
                }
                return p;
            }
            case BuiltinOperator.Svdf:
            {
                var p = new TfLiteSVDFParams();
                var o = op.BuiltinOptionsAsSVDFOptions;
                if (!o.IsNull)
                {
                    p.Rank = o.Rank; p.Activation = ConvertActivation(o.FusedActivationFunction);
                    p.AsymmetricQuantizeInputs = o.AsymmetricQuantizeInputs;
                }
                return p;
            }
            case BuiltinOperator.RandomUniform:
            case BuiltinOperator.RandomStandardNormal:
            case BuiltinOperator.Multinomial:
            {
                var p = new TfLiteRandomParams();
                var o = op.BuiltinOptionsAsRandomOptions;
                if (!o.IsNull) { p.Seed = o.Seed; p.Seed2 = o.Seed2; }
                return p;
            }
            case BuiltinOperator.FakeQuant:
            {
                var o = op.BuiltinOptionsAsFakeQuantOptions;
                return o.IsNull ? new TfLiteFakeQuantParams()
                    : new TfLiteFakeQuantParams { Min = o.Min, Max = o.Max, NumBits = o.NumBits, NarrowRange = o.NarrowRange };
            }
            case BuiltinOperator.StablehloGather:
            {
                var o = op.BuiltinOptions2AsStablehloGatherOptions;
                return new TfLiteStablehloGatherParams
                {
                    OffsetDims = o.OffsetDims.ToArray(), CollapsedSliceDims = o.CollapsedSliceDims.ToArray(),
                    StartIndexMap = o.StartIndexMap.ToArray(), SliceSizes = o.SliceSizes.ToArray(),
                    IndexVectorDim = o.IndexVectorDim, IndicesAreSorted = o.IndicesAreSorted,
                };
            }
            case BuiltinOperator.StablehloScatter:
            {
                var o = op.BuiltinOptions2AsStablehloScatterOptions;
                return new TfLiteStablehloScatterParams
                {
                    IndicesAreSorted = o.IndicesAreSorted, UniqueIndices = o.UniqueIndices,
                    UpdateWindowDims = o.UpdateWindowDims.ToArray(), InsertedWindowDims = o.InsertedWindowDims.ToArray(),
                    ScatterDimsToOperandDims = o.ScatterDimsToOperandDims.ToArray(), IndexVectorDim = o.IndexVectorDim,
                    UpdateComputationSubgraphIndex = o.UpdateComputationSubgraphIndex,
                };
            }
            case BuiltinOperator.StablehloPad:
            {
                var o = op.BuiltinOptions2AsStablehloPadOptions;
                return new TfLiteStablehloPadParams
                {
                    EdgePaddingLow = o.EdgePaddingLow.ToArray(), EdgePaddingHigh = o.EdgePaddingHigh.ToArray(),
                    InteriorPadding = o.InteriorPadding.ToArray(),
                };
            }
            case BuiltinOperator.StablehloReduceWindow:
            {
                var o = op.BuiltinOptions2AsStablehloReduceWindowOptions;
                return new TfLiteStablehloReduceWindowParams
                {
                    WindowDimensions = o.WindowDimensions.ToArray(), WindowStrides = o.WindowStrides.ToArray(),
                    BaseDilations = o.BaseDilations.ToArray(), WindowDilations = o.WindowDilations.ToArray(),
                    Padding = o.Padding.ToArray(), BodySubgraphIndex = o.BodySubgraphIndex,
                };
            }
            case BuiltinOperator.StablehloRngBitGenerator:
                return new TfLiteStablehloRngBitGeneratorParams
                {
                    Algorithm = (TfLiteRngAlgorithm)op.BuiltinOptions2AsStablehloRngBitGeneratorOptions.Algorithm,
                };
            case BuiltinOperator.StablehloCase:
                return new TfLiteStablehloCaseParams { BranchSubgraphIndices = op.BuiltinOptions2AsStablehloCaseOptions.BranchSubgraphIndices.ToArray() };
            case BuiltinOperator.StablehloComposite:
            {
                var o = op.BuiltinOptions2AsStableHLOCompositeOptions;
                return new TfLiteStablehloCompositeParams
                {
                    Name = o.Name ?? "", SubgraphIndex = o.DecompositionSubgraphIndex, Version = o.Version,
                    Attributes = o.CompositeAttributes.ToArray(),
                };
            }
            case BuiltinOperator.SkipGram:
            {
                var o = op.BuiltinOptionsAsSkipGramOptions;
                return o.IsNull ? new TfLiteSkipGramParams()
                    : new TfLiteSkipGramParams { NgramSize = o.NgramSize, MaxSkipSize = o.MaxSkipSize, IncludeAllNgrams = o.IncludeAllNgrams };
            }
            case BuiltinOperator.LshProjection:
            {
                var o = op.BuiltinOptionsAsLSHProjectionOptions;
                return new TfLiteLSHProjectionParams { Type = o.IsNull ? TfLiteLshProjectionType.Unknown : (TfLiteLshProjectionType)o.Type };
            }
            case BuiltinOperator.EmbeddingLookupSparse:
            {
                var o = op.BuiltinOptionsAsEmbeddingLookupSparseOptions;
                return new TfLiteEmbeddingLookupSparseParams { Combiner = o.IsNull ? TfLiteCombinerType.Sum : (TfLiteCombinerType)o.Combiner };
            }
            case BuiltinOperator.Hashtable:
            {
                var p = new TfLiteHashtableParams();
                var o = op.BuiltinOptionsAsHashtableOptions;
                if (!o.IsNull)
                {
                    p.TableId = o.TableId;
                    p.KeyDtype = TfLiteTypeExtensions.FromSchema(o.KeyDtype);
                    p.ValueDtype = TfLiteTypeExtensions.FromSchema(o.ValueDtype);
                }
                return p;
            }
            case BuiltinOperator.Unique:
            {
                var p = new TfLiteUniqueParams();
                var o = op.BuiltinOptionsAsUniqueOptions;
                if (!o.IsNull) p.IndexOutType = TfLiteTypeExtensions.FromSchema(o.IdxOutType);
                return p;
            }
            default:
                return null;
        }
    }
}
