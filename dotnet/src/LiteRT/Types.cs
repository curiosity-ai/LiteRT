// Ports of litert/cc/litert_element_type.h, litert_layout.h, litert_ranked_tensor_type.h,
// litert_common.h (HwAccelerators) and litert_expected.h (as exceptions).
// Port note: the C++ API returns Expected<T>; the C# API throws LiteRtException instead.
using LiteRT.Runtime;

namespace LiteRT;

/// <summary>Port of <c>litert::ElementType</c> (numbering matches LiteRtElementType / TfLiteType).</summary>
public enum ElementType
{
    None = 0,
    Bool = TfLiteType.Bool,
    Int2 = TfLiteType.Int2,
    Int4 = TfLiteType.Int4,
    Int8 = TfLiteType.Int8,
    Int16 = TfLiteType.Int16,
    Int32 = TfLiteType.Int32,
    Int64 = TfLiteType.Int64,
    UInt4 = TfLiteType.UInt4,
    UInt8 = TfLiteType.UInt8,
    UInt16 = TfLiteType.UInt16,
    UInt32 = TfLiteType.UInt32,
    UInt64 = TfLiteType.UInt64,
    Float16 = TfLiteType.Float16,
    BFloat16 = TfLiteType.BFloat16,
    Float32 = TfLiteType.Float32,
    Float64 = TfLiteType.Float64,
    Complex64 = TfLiteType.Complex64,
    Complex128 = TfLiteType.Complex128,
    TfResource = TfLiteType.Resource,
    TfString = TfLiteType.String,
    TfVariant = TfLiteType.Variant,
}

/// <summary>Port of <c>litert::HwAccelerators</c>.</summary>
[Flags]
public enum HardwareAccelerator
{
    None = 0,
    Cpu = 1 << 0,
    Gpu = 1 << 1,
    Npu = 1 << 2,
}

/// <summary>Port of <c>litert::Status</c> error codes.</summary>
public enum LiteRtStatus
{
    Ok = 0,
    ErrorInvalidArgument = 1,
    ErrorMemoryAllocationFailure = 2,
    ErrorRuntimeFailure = 3,
    ErrorMissingInputTensor = 4,
    ErrorUnsupported = 5,
    ErrorNotFound = 6,
    ErrorTimeoutExpired = 7,
    ErrorWrongVersion = 8,
    ErrorUnknown = 9,
    ErrorAlreadyExists = 10,
    ErrorFailedPrecondition = 11,
    Cancelled = 100,
    ErrorFileIO = 500,
    ErrorInvalidFlatbuffer = 501,
    ErrorDynamicLoading = 502,
    ErrorSerialization = 503,
    ErrorCompilation = 504,
    ErrorIndexOOB = 1000,
    ErrorInvalidIrType = 1001,
    ErrorInvalidGraphInvariant = 1002,
    ErrorGraphModification = 1003,
    ErrorInvalidToolConfig = 1500,
}

public sealed class LiteRtException(LiteRtStatus status, string message) : Exception(message)
{
    public LiteRtStatus Status { get; } = status;
}

/// <summary>Port of <c>litert::Layout</c>.</summary>
public readonly record struct Layout(int[] Dimensions)
{
    public int Rank => Dimensions.Length;

    public long NumElements
    {
        get
        {
            long n = 1;
            foreach (int d in Dimensions) n *= d;
            return n;
        }
    }

    public bool HasStrides => false;
    public override string ToString() => "[" + string.Join(",", Dimensions) + "]";
    public bool Equals(Layout other) => Dimensions.AsSpan().SequenceEqual(other.Dimensions);
    public override int GetHashCode() => Dimensions.Aggregate(17, (h, d) => h * 31 + d);
}

/// <summary>Port of <c>litert::RankedTensorType</c>.</summary>
public readonly record struct RankedTensorType(ElementType ElementType, Layout Layout)
{
    /// <summary>Byte size of a tensor of this type (packed for sub-byte types).</summary>
    public long Bytes => Subgraph.BytesRequired((TfLiteType)ElementType, Layout.Dimensions);
}
