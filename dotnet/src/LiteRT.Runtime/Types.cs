// Port of tflite/core/c/c_api_types.h and tflite/core/c/common.h (enums).
namespace LiteRT.Runtime;

/// <summary>Port of <c>TfLiteStatus</c>.</summary>
public enum TfLiteStatus
{
    Ok = 0,
    Error = 1,
    DelegateError = 2,
    ApplicationError = 3,
    DelegateDataNotFound = 4,
    DelegateDataWriteError = 5,
    DelegateDataReadError = 6,
    UnresolvedOps = 7,
    Cancelled = 8,
    OutputShapeNotKnown = 9,
}

/// <summary>Port of <c>TfLiteType</c> (numbering matches upstream and LiteRtElementType).</summary>
public enum TfLiteType
{
    NoType = 0,
    Float32 = 1,
    Int32 = 2,
    UInt8 = 3,
    Int64 = 4,
    String = 5,
    Bool = 6,
    Int16 = 7,
    Complex64 = 8,
    Int8 = 9,
    Float16 = 10,
    Float64 = 11,
    Complex128 = 12,
    UInt64 = 13,
    Resource = 14,
    Variant = 15,
    UInt32 = 16,
    UInt16 = 17,
    Int4 = 18,
    BFloat16 = 19,
    Int2 = 20,
    UInt4 = 21,
    Float8E4M3FN = 22,
    Float8E5M2 = 23,
}

/// <summary>Port of <c>TfLiteAllocationType</c>.</summary>
public enum TfLiteAllocationType
{
    MemNone = 0,
    MmapRo,
    ArenaRw,
    ArenaRwPersistent,
    Dynamic,
    PersistentRo,
    Custom,
    VariantObject,
    NonCpu,
}

/// <summary>Port of <c>TfLiteQuantizationType</c>.</summary>
public enum TfLiteQuantizationType
{
    NoQuantization = 0,
    AffineQuantization = 1,
    BlockwiseQuantization = 2,
    MultiAxisQuantization = 3,
    BlockwiseQuantizationV2 = 4,
}

/// <summary>Port of <c>TfLiteInPlaceOp</c> flags.</summary>
[Flags]
public enum TfLiteInPlaceOp
{
    None = 0,
    DataUnmodified = 1,
    InputCanBeSharedWithCorrespondingOutput = 2,
    Input0Shared = 4,
    Input1Shared = 8,
    Input2Shared = 16,
}

/// <summary>Port of <c>TfLiteFusedActivation</c>.</summary>
public enum TfLiteFusedActivation
{
    None = 0,
    Relu,
    ReluN1To1,
    Relu6,
    Tanh,
    SignBit,
    Sigmoid,
}

/// <summary>Port of <c>TfLitePadding</c>.</summary>
public enum TfLitePadding
{
    Unknown = 0,
    Same,
    Valid,
}

public static class TfLiteConstants
{
    /// <summary><c>kTfLiteOptionalTensor</c></summary>
    public const int OptionalTensor = -1;
    /// <summary><c>kTfLiteNullBufferHandle</c></summary>
    public const int NullBufferHandle = -1;
    /// <summary><c>kTfLiteMaxSharableOpInputs</c></summary>
    public const int MaxSharableOpInputs = 3;
    /// <summary><c>kDefaultTensorAlignment</c> / <c>kDefaultArenaAlignment</c></summary>
    public const int DefaultTensorAlignment = 64;
}

public static class TfLiteTypeExtensions
{
    /// <summary>Port of <c>GetSizeOfType</c> (util.cc). Returns 0 for sub-byte or variable-size types.</summary>
    public static int SizeOf(this TfLiteType type) => type switch
    {
        TfLiteType.Float32 => 4,
        TfLiteType.Int32 => 4,
        TfLiteType.UInt32 => 4,
        TfLiteType.UInt8 => 1,
        TfLiteType.Int8 => 1,
        TfLiteType.Int64 => 8,
        TfLiteType.UInt64 => 8,
        TfLiteType.Bool => 1,
        TfLiteType.Int16 => 2,
        TfLiteType.UInt16 => 2,
        TfLiteType.Complex64 => 8,
        TfLiteType.Complex128 => 16,
        TfLiteType.Float16 => 2,
        TfLiteType.BFloat16 => 2,
        TfLiteType.Float64 => 8,
        TfLiteType.Float8E4M3FN => 1,
        TfLiteType.Float8E5M2 => 1,
        _ => 0,
    };

    /// <summary>Number of bits per element for packed sub-byte types.</summary>
    public static int BitWidth(this TfLiteType type) => type switch
    {
        TfLiteType.Int4 or TfLiteType.UInt4 => 4,
        TfLiteType.Int2 => 2,
        _ => SizeOf(type) * 8,
    };

    /// <summary>Port of <c>TfLiteTypeGetName</c>.</summary>
    public static string GetName(this TfLiteType type) => type switch
    {
        TfLiteType.NoType => "NOTYPE",
        TfLiteType.Float32 => "FLOAT32",
        TfLiteType.UInt16 => "UINT16",
        TfLiteType.Int16 => "INT16",
        TfLiteType.UInt32 => "UINT32",
        TfLiteType.Int32 => "INT32",
        TfLiteType.UInt8 => "UINT8",
        TfLiteType.Int8 => "INT8",
        TfLiteType.Int64 => "INT64",
        TfLiteType.UInt64 => "UINT64",
        TfLiteType.Bool => "BOOL",
        TfLiteType.Complex64 => "COMPLEX64",
        TfLiteType.Complex128 => "COMPLEX128",
        TfLiteType.String => "STRING",
        TfLiteType.Float16 => "FLOAT16",
        TfLiteType.BFloat16 => "BFLOAT16",
        TfLiteType.Float64 => "FLOAT64",
        TfLiteType.Resource => "RESOURCE",
        TfLiteType.Variant => "VARIANT",
        TfLiteType.Int4 => "INT4",
        TfLiteType.UInt4 => "UINT4",
        TfLiteType.Int2 => "INT2",
        TfLiteType.Float8E4M3FN => "FLOAT8_E4M3FN",
        TfLiteType.Float8E5M2 => "FLOAT8_E5M2",
        _ => "Unknown type",
    };

    /// <summary>Port of <c>ConvertTensorType</c> (flatbuffer_conversions.cc).</summary>
    public static TfLiteType FromSchema(Schema.Tflite.TensorType t) => t switch
    {
        Schema.Tflite.TensorType.Float16 => TfLiteType.Float16,
        Schema.Tflite.TensorType.Bfloat16 => TfLiteType.BFloat16,
        Schema.Tflite.TensorType.Float32 => TfLiteType.Float32,
        Schema.Tflite.TensorType.Float64 => TfLiteType.Float64,
        Schema.Tflite.TensorType.Int16 => TfLiteType.Int16,
        Schema.Tflite.TensorType.Uint16 => TfLiteType.UInt16,
        Schema.Tflite.TensorType.Int32 => TfLiteType.Int32,
        Schema.Tflite.TensorType.Uint32 => TfLiteType.UInt32,
        Schema.Tflite.TensorType.Uint8 => TfLiteType.UInt8,
        Schema.Tflite.TensorType.Int8 => TfLiteType.Int8,
        Schema.Tflite.TensorType.Int64 => TfLiteType.Int64,
        Schema.Tflite.TensorType.Uint64 => TfLiteType.UInt64,
        Schema.Tflite.TensorType.String => TfLiteType.String,
        Schema.Tflite.TensorType.Bool => TfLiteType.Bool,
        Schema.Tflite.TensorType.Complex64 => TfLiteType.Complex64,
        Schema.Tflite.TensorType.Complex128 => TfLiteType.Complex128,
        Schema.Tflite.TensorType.Resource => TfLiteType.Resource,
        Schema.Tflite.TensorType.Variant => TfLiteType.Variant,
        Schema.Tflite.TensorType.Int4 => TfLiteType.Int4,
        Schema.Tflite.TensorType.Uint4 => TfLiteType.UInt4,
        Schema.Tflite.TensorType.Int2 => TfLiteType.Int2,
        Schema.Tflite.TensorType.Float8E4M3Fn => TfLiteType.Float8E4M3FN,
        Schema.Tflite.TensorType.Float8E5M2 => TfLiteType.Float8E5M2,
        _ => throw new TfLiteException($"Unsupported data type {(int)t} in tensor"),
    };
}

/// <summary>
/// Port note: upstream kernels propagate <c>TfLiteStatus</c> through <c>TF_LITE_ENSURE*</c>
/// macros. The port throws this exception from kernels instead; <see cref="Subgraph"/>
/// catches it at the op boundary, reports it, and converts it to a status.
/// </summary>
public sealed class TfLiteException : Exception
{
    public TfLiteStatus Status { get; }
    public TfLiteException(string message, TfLiteStatus status = TfLiteStatus.Error) : base(message) => Status = status;
}
