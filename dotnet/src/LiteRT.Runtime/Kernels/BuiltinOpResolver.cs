// Port of tflite/core/kernels/register.{h,cc} (BuiltinOpResolver).
// Port note: upstream registers explicit [min,max] versions per op. Versions only gate
// features that the kernels themselves validate (types, options), so the port registers
// every implemented op for versions 1..MaxVersion.
using LiteRT.Runtime.Kernels.Ops;
using LiteRT.Schema.Tflite;

namespace LiteRT.Runtime.Kernels;

public sealed partial class BuiltinOpResolver : MutableOpResolver
{
    public const int MaxVersion = 16;

    public BuiltinOpResolver()
    {
        void Add(BuiltinOperator op, TfLiteRegistration r) => AddBuiltin(op, r, 1, MaxVersion);

        // Custom ops registered by upstream's BuiltinOpResolver (tflite/kernels/register.cc).
        AddCustom(DetectionPostprocessKernel.CustomName, DetectionPostprocessKernel.Register());
        AddCustom(NumericVerifyKernel.CustomName, NumericVerifyKernel.Register());
        AddCustom(MfccKernel.CustomName, MfccKernel.Register());
        AddCustom(AudioSpectrogramKernel.CustomName, AudioSpectrogramKernel.Register());
        AddCustom(HadamardRotationKernel.CustomName, HadamardRotationKernel.Register());
        // Port note: upstream runs the MediaPipe custom ops through the XNNPACK delegate (its default CPU path); the
        // port has no XNNPACK delegate, so their kernels are registered here.
        MediaPipeOps.AddMediaPipeOps(this);
        // Port note: likewise the custom op odml.scaled_dot_product_attention, which XNNPACK lowers itself (exact mode:
        // the genai reference kernel, upstream's GenAIOpsRegisterer).
        AddCustom(OdmlSdpaCustomKernel.CustomName, OdmlSdpaCustomKernel.Register());

        Add(BuiltinOperator.Add, AddKernel.Register());
        Add(BuiltinOperator.Sub, SubKernel.Register());
        Add(BuiltinOperator.Mul, MulKernel.Register());
        Add(BuiltinOperator.Div, DivKernel.Register());
        Add(BuiltinOperator.Maximum, MaximumMinimumKernel.RegisterMaximum());
        Add(BuiltinOperator.Minimum, MaximumMinimumKernel.RegisterMinimum());
        Add(BuiltinOperator.SquaredDifference, SquaredDifferenceKernel.Register());
        Add(BuiltinOperator.Pow, PowKernel.Register());
        Add(BuiltinOperator.FloorDiv, FloorDivKernel.Register());
        Add(BuiltinOperator.FloorMod, FloorModKernel.Register());

        Add(BuiltinOperator.Relu, ActivationsKernel.RegisterRelu());
        Add(BuiltinOperator.Relu6, ActivationsKernel.RegisterRelu6());
        Add(BuiltinOperator.ReluN1To1, ActivationsKernel.RegisterReluN1To1());
        Add(BuiltinOperator.Relu0To1, ActivationsKernel.RegisterRelu0To1());
        Add(BuiltinOperator.Logistic, ActivationsKernel.RegisterLogistic());
        Add(BuiltinOperator.Tanh, ActivationsKernel.RegisterTanh());
        Add(BuiltinOperator.HardSwish, ActivationsKernel.RegisterHardSwish());
        Add(BuiltinOperator.LeakyRelu, ActivationsKernel.RegisterLeakyRelu());
        Add(BuiltinOperator.Elu, ActivationsKernel.RegisterElu());
        Add(BuiltinOperator.Gelu, ActivationsKernel.RegisterGelu());
        Add(BuiltinOperator.Prelu, ActivationsKernel.RegisterPrelu());
        Add(BuiltinOperator.Softmax, ActivationsKernel.RegisterSoftmax());
        Add(BuiltinOperator.LogSoftmax, ActivationsKernel.RegisterLogSoftmax());

        Add(BuiltinOperator.Abs, UnaryKernels.RegisterAbs());
        Add(BuiltinOperator.Neg, UnaryKernels.RegisterNeg());
        Add(BuiltinOperator.Exp, UnaryKernels.RegisterExp());
        Add(BuiltinOperator.Log, UnaryKernels.RegisterLog());
        Add(BuiltinOperator.Sqrt, UnaryKernels.RegisterSqrt());
        Add(BuiltinOperator.Rsqrt, UnaryKernels.RegisterRsqrt());
        Add(BuiltinOperator.Square, UnaryKernels.RegisterSquare());
        Add(BuiltinOperator.Sin, UnaryKernels.RegisterSin());
        Add(BuiltinOperator.Cos, UnaryKernels.RegisterCos());
        Add(BuiltinOperator.Floor, UnaryKernels.RegisterFloor());
        Add(BuiltinOperator.Ceil, UnaryKernels.RegisterCeil());
        Add(BuiltinOperator.Round, UnaryKernels.RegisterRound());
        Add(BuiltinOperator.Sign, UnaryKernels.RegisterSign());
        Add(BuiltinOperator.LogicalNot, UnaryKernels.RegisterLogicalNot());

        Add(BuiltinOperator.FullyConnected, FullyConnectedKernel.Register());
        Add(BuiltinOperator.Conv2D, PackedDispatch.WrapPackedFilter(ConvKernel.Register(), 1));
        Add(BuiltinOperator.DepthwiseConv2D, PackedDispatch.WrapPackedFilter(DepthwiseConvKernel.Register(), 1));
        Add(BuiltinOperator.AveragePool2D, PoolingKernel.RegisterAverage());
        Add(BuiltinOperator.MaxPool2D, PoolingKernel.RegisterMax());
        Add(BuiltinOperator.L2Pool2D, PoolingKernel.RegisterL2());

        RegisterShapeOps(Add);
        RegisterHalfPaths(Add);
    }

    /// <summary>Gives the kernels that upstream instantiates for Eigen::half / Eigen::bfloat16 their 16-bit float paths.</summary>
    private void RegisterHalfPaths(Action<BuiltinOperator, TfLiteRegistration> add)
    {
        void Int16(BuiltinOperator op) { if (FindOp(op, 1) is { } r) add(op, HalfDispatch.AsInt16(r)); }
        void Half(BuiltinOperator op, Func<TfLiteContext, TfLiteNode, TfLiteStatus> prepare, Func<TfLiteContext, TfLiteNode, TfLiteStatus> eval)
        {
            if (FindOp(op, 1) is { } r) add(op, HalfDispatch.WithHalf(r, prepare, eval));
        }
        foreach (var op in new[] { BuiltinOperator.Concatenation, BuiltinOperator.Gather, BuiltinOperator.GatherNd, BuiltinOperator.Pad,
                     BuiltinOperator.Padv2, BuiltinOperator.ReverseV2, BuiltinOperator.Unpack })
            Int16(op);
        Half(BuiltinOperator.Tanh, HalfKernels.PrepareUnary, HalfKernels.Tanh);
        Half(BuiltinOperator.Logistic, HalfKernels.PrepareUnary, HalfKernels.Logistic);
        Half(BuiltinOperator.Sin, HalfKernels.PrepareUnary, HalfKernels.Sin);
        Half(BuiltinOperator.Cos, HalfKernels.PrepareUnary, HalfKernels.Cos);
        Half(BuiltinOperator.Floor, HalfKernels.PrepareUnary, HalfKernels.Floor);
        Half(BuiltinOperator.Round, HalfKernels.PrepareUnary, HalfKernels.Round);
        Half(BuiltinOperator.Neg, HalfKernels.PrepareUnary, HalfKernels.Neg);
        Half(BuiltinOperator.Gelu, HalfKernels.PrepareUnary, HalfKernels.Gelu);
        Half(BuiltinOperator.Softmax, HalfKernels.PrepareUnary, HalfKernels.Softmax);
        Half(BuiltinOperator.Add, HalfKernels.PrepareBinary, HalfKernels.Add);
        Half(BuiltinOperator.Mul, HalfKernels.PrepareBinary, HalfKernels.Mul);
        Half(BuiltinOperator.Maximum, HalfKernels.PrepareBinary, HalfKernels.Maximum);
        Half(BuiltinOperator.Minimum, HalfKernels.PrepareBinary, HalfKernels.Minimum);
        Half(BuiltinOperator.Atan2, HalfKernels.PrepareBinarySameShape, HalfKernels.Atan2);
        Half(BuiltinOperator.Equal, HalfKernels.PrepareCompare, HalfKernels.Equal);
        Half(BuiltinOperator.NotEqual, HalfKernels.PrepareCompare, HalfKernels.NotEqual);
        Half(BuiltinOperator.Less, HalfKernels.PrepareCompare, HalfKernels.Less);
        Half(BuiltinOperator.LessEqual, HalfKernels.PrepareCompare, HalfKernels.LessEqual);
        Half(BuiltinOperator.Greater, HalfKernels.PrepareCompare, HalfKernels.Greater);
        Half(BuiltinOperator.GreaterEqual, HalfKernels.PrepareCompare, HalfKernels.GreaterEqual);
        Half(BuiltinOperator.Sum, HalfKernels.PrepareSum, HalfKernels.Sum);
        // No builtin 16-bit path; XNNPACK's in the default mode.
        void XnnHalf(BuiltinOperator op, Func<TfLiteContext, TfLiteNode, TfLiteStatus> prepare, Func<TfLiteContext, TfLiteNode, TfLiteStatus> eval)
        {
            if (FindOp(op, 1) is { } r) add(op, HalfDispatch.WithXnnHalf(r, prepare, eval));
        }
        XnnHalf(BuiltinOperator.Sub, HalfKernels.PrepareXnnBinary, HalfKernels.SubXnn);
        XnnHalf(BuiltinOperator.Div, HalfKernels.PrepareXnnBinary, HalfKernels.DivXnn);
        XnnHalf(BuiltinOperator.Relu, HalfKernels.PrepareXnnUnary, HalfKernels.ReluXnn);
        if (FindOp(BuiltinOperator.Quantize, 1) is { } q) add(BuiltinOperator.Quantize, HalfDispatch.WidenHalfInput(q));
    }

    static partial void RegisterShapeOpsImpl(Action<BuiltinOperator, TfLiteRegistration> add);
    private static void RegisterShapeOps(Action<BuiltinOperator, TfLiteRegistration> add) => RegisterShapeOpsImpl(add);
}
