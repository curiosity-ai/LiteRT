// Port of TfLiteTensor and related structs from tflite/core/c/common.h / common.cc.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace LiteRT.Runtime;

/// <summary>Port of <c>TfLiteQuantizationParams</c> (legacy per-tensor params).</summary>
public struct TfLiteQuantizationParams
{
    public float Scale;
    public int ZeroPoint;
}

/// <summary>Port of <c>TfLiteAffineQuantization</c>.</summary>
public sealed class TfLiteAffineQuantization
{
    public float[] Scale = [];
    public int[] ZeroPoint = [];
    public int QuantizedDimension;
}

/// <summary>Port of <c>TfLiteBlockwiseQuantization</c>.</summary>
public sealed class TfLiteBlockwiseQuantization
{
    public int Scale;
    public int ZeroPoint = -1;
    public int BlockSize;
    public int QuantizedDimension;
}

/// <summary>Port of <c>TfLiteBlockwiseQuantizationV2</c> (N-D block shape).</summary>
public sealed class TfLiteBlockwiseQuantizationV2
{
    public int Scale;
    public int ZeroPoint = -1;
    public int BlockSize;
    public int QuantizedDimension;
    public int[] BlockShape = [];
}

/// <summary>Port of <c>TfLiteMultiAxisQuantization</c> (parsed; no builtin kernel consumes it).</summary>
public sealed class TfLiteMultiAxisQuantization
{
    public int Scales;
    public int ZeroPoints = -1;
    public int BlockSize;
    public int[] QuantizedDimensions = [];
}

/// <summary>Port of <c>TfLiteQuantization</c>.</summary>
public struct TfLiteQuantization
{
    public TfLiteQuantizationType Type;
    /// <summary><see cref="TfLiteAffineQuantization"/> or <see cref="TfLiteBlockwiseQuantization"/>.</summary>
    public object? Params;
    public readonly TfLiteAffineQuantization? Affine => Params as TfLiteAffineQuantization;
    public readonly TfLiteBlockwiseQuantization? Blockwise => Params as TfLiteBlockwiseQuantization;
    public readonly TfLiteBlockwiseQuantizationV2? BlockwiseV2 => Params as TfLiteBlockwiseQuantizationV2;
}

/// <summary>Port of <c>TfLiteDimensionMetadata</c>.</summary>
public sealed class TfLiteDimensionMetadata
{
    public bool Sparse; // kTfLiteDimSparseCSR when true, kTfLiteDimDense otherwise
    public int DenseSize;
    public int[] ArraySegments = [];
    public int[] ArrayIndices = [];
}

/// <summary>Port of <c>TfLiteSparsity</c>.</summary>
public sealed class TfLiteSparsity
{
    public int[] TraversalOrder = [];
    public int[] BlockMap = [];
    public TfLiteDimensionMetadata[] DimMetadata = [];
}

/// <summary>
/// Port of <c>TfLiteTensor</c>. Data lives in unmanaged memory (arena, model mapping, or
/// a dynamic allocation owned by the tensor) and is exposed as spans.
/// </summary>
public sealed unsafe class TfLiteTensor
{
    public TfLiteType Type;
    /// <summary><c>data.raw</c>. May be null before allocation.</summary>
    public byte* Data;
    public int[] Dims = [];
    public int[]? DimsSignature;
    public long Bytes;
    public TfLiteQuantizationParams Params;
    public TfLiteQuantization Quantization;
    public TfLiteAllocationType AllocationType;
    public string? Name;
    public bool IsVariable;
    /// <summary>The output of a DEQUANTIZE / DENSIFY of a constant: written by its first invoke, fixed afterwards. The
    /// XNNPACK delegate unpacks such tensors once and treats them as static weights (<c>quasi_static_tensors</c>).</summary>
    internal bool QuasiStatic;
    public TfLiteSparsity? Sparsity;
    /// <summary>Keeps the owner of MmapRo / custom memory alive.</summary>
    public object? AllocationOwner;
    /// <summary>For resource/variant tensors (port of <c>data.data</c> holding an object).</summary>
    public object? ObjectData;
    /// <summary>Delegate that produced this tensor (<c>tensor->delegate</c>), with its buffer handle and staleness.</summary>
    public TfLiteDelegate? Delegate;
    public int BufferHandle = TfLiteConstants.NullBufferHandle;
    /// <summary>The CPU data is out of date with respect to the delegate buffer (<c>data_is_stale</c>).</summary>
    public bool DataIsStale;

    private long _dynamicCapacity;

    public int NumDims => Dims.Length;

    /// <summary>Total number of elements (<c>NumElements</c> in kernel_util.h).</summary>
    public long NumElements
    {
        get
        {
            long n = 1;
            foreach (int d in Dims) n *= d;
            return n;
        }
    }

    public int Dim(int i) => Dims[i];

    public bool IsConstant => AllocationType == TfLiteAllocationType.MmapRo;
    public bool IsDynamic => AllocationType == TfLiteAllocationType.Dynamic;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Span<T> AsSpan<T>() where T : unmanaged
    {
        if (Data == null) return default;
        return new Span<T>(Data, checked((int)(Bytes / sizeof(T))));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ReadOnlySpan<T> AsReadOnlySpan<T>() where T : unmanaged => AsSpan<T>();

    public Span<byte> AsBytes() => AsSpan<byte>();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public T* DataAs<T>() where T : unmanaged => (T*)Data;

    /// <summary>Port of <c>TfLiteTensorRealloc</c>: (re)allocates dynamic memory preserving contents.</summary>
    internal void Realloc(long numBytes)
    {
        if (AllocationType != TfLiteAllocationType.Dynamic &&
            AllocationType != TfLiteAllocationType.PersistentRo &&
            AllocationType != TfLiteAllocationType.VariantObject)
            return;
        if (numBytes <= _dynamicCapacity && Data != null) return;
        void* p = NativeMemory.AlignedAlloc((nuint)Math.Max(numBytes, 1), TfLiteConstants.DefaultTensorAlignment);
        if (Data != null)
        {
            // Port note: Data may be borrowed (control-flow ops share buffers between subgraphs);
            // only memory this tensor allocated itself is freed.
            long keep = _dynamicCapacity > 0 ? _dynamicCapacity : Math.Max(Bytes, 0);
            Buffer.MemoryCopy(Data, p, numBytes, Math.Min(numBytes, keep));
            if (_dynamicCapacity > 0) NativeMemory.AlignedFree(Data);
        }
        Data = (byte*)p;
        _dynamicCapacity = numBytes;
    }

    /// <summary>
    /// Points this tensor at memory owned by someone else (the <c>tensor->data = other->data</c>
    /// assignments in the control-flow kernels), releasing any memory it owned.
    /// </summary>
    internal void BorrowData(byte* data)
    {
        if (_dynamicCapacity > 0 && Data != null && Data != data) NativeMemory.AlignedFree(Data);
        _dynamicCapacity = 0;
        Data = data;
    }

    /// <summary>Port of <c>TfLiteTensorResizeMaybeCopy(num_bytes, tensor, preserve_data=false)</c>.</summary>
    internal void ResizeMaybeCopy(long numBytes)
    {
        if (AllocationType != TfLiteAllocationType.Dynamic && AllocationType != TfLiteAllocationType.PersistentRo) return;
        Realloc(numBytes);
        Bytes = numBytes;
    }

    /// <summary>Port of <c>TfLiteTensorCopy</c>.</summary>
    internal static TfLiteStatus Copy(TfLiteTensor? src, TfLiteTensor? dst)
    {
        if (src == null || dst == null) return TfLiteStatus.Ok;
        if (src.Bytes != dst.Bytes) return TfLiteStatus.Error;
        if (ReferenceEquals(src, dst)) return TfLiteStatus.Ok;
        dst.Type = src.Type;
        dst.Dims = (int[])src.Dims.Clone();
        if (src.Bytes > 0) Buffer.MemoryCopy(src.Data, dst.Data, dst.Bytes, src.Bytes);
        return TfLiteStatus.Ok;
    }

    /// <summary>Port of <c>TfLiteTensorDataFree</c>.</summary>
    internal void FreeData()
    {
        if (_dynamicCapacity > 0 && Data != null)
            NativeMemory.AlignedFree(Data);
        _dynamicCapacity = 0;
        Data = null;
    }

    internal bool OwnsData => _dynamicCapacity > 0;

    public override string ToString() =>
        $"{Name ?? "<unnamed>"}: {Type.GetName()}[{string.Join(",", Dims)}] {AllocationType}";
}

/// <summary>Port of <c>TfLiteNode</c>.</summary>
public sealed class TfLiteNode
{
    public int[] Inputs = [];
    public int[] Outputs = [];
    public int[] Intermediates = [];
    public int[] Temporaries = [];
    /// <summary>Opaque per-node state returned by <see cref="TfLiteRegistration.Init"/>.</summary>
    public object? UserData;
    /// <summary>Parsed builtin options (e.g. <c>TfLiteConvParams</c>).</summary>
    public object? BuiltinData;
    /// <summary>Custom op initial data (custom_options).</summary>
    public ReadOnlyMemory<byte> CustomInitialData;
    public bool MightHaveSideEffect;
    /// <summary>The delegate that owns this node, for delegate kernel nodes (<c>node->delegate</c>).</summary>
    public TfLiteDelegate? Delegate;
    /// <summary>Default mode: the bounds of the clamp nodes XNNPACK merges into this node's output clamp
    /// (Subgraph.FuseXnnClamps), and whether this invocation applied them (KernelUtil.XnnActivationRange).</summary>
    internal bool XnnFusedClamp, XnnFusedApplied;
    internal float XnnFusedMin, XnnFusedMax;
    /// <summary>Default mode with XNNPACK's FORCE_FP16: how this node runs (XnnFp16Plan), null otherwise.</summary>
    internal XnnFp16Plan.NodeInfo? Fp16;
}
