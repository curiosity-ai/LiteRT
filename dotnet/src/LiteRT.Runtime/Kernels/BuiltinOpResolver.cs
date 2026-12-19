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
    }

    static partial void RegisterShapeOpsImpl(Action<BuiltinOperator, TfLiteRegistration> add);
    private static void RegisterShapeOps(Action<BuiltinOperator, TfLiteRegistration> add) => RegisterShapeOpsImpl(add);
}
