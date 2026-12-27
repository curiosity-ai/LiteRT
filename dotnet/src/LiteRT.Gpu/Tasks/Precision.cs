// Ports of tflite/delegates/gpu/common/precision.{h,cc} (CalculationsPrecision, DeduceDataTypeFromPrecision),
// cl/cl_operation.cc (GetCommonOpenCLDefines), cl/api.cc (GetPrecision), cl/environment.cc (IsGpuSupportsPrecision)
// and api.cc (InferencePriority, GetPosition, IsValid, ResolveAutoPriority).
using LiteRT.Gpu.Cl;

namespace LiteRT.Gpu.Tasks;

/// <summary>
/// Port of <c>CalculationsPrecision</c>: F32 stores and computes in float; F32_F16 stores tensors and weights in half
/// and computes in half, accumulating the convolution / fully connected / depthwise / transposed-convolution sums in
/// float; F16 stores and computes in half.
/// </summary>
public enum CalculationsPrecision { F32, F32_F16, F16 }

/// <summary>Port of <c>InferencePriority</c> (TFLITE_GPU_INFERENCE_PRIORITY_* values).</summary>
public enum GpuInferencePriority { Auto = 0, MaxPrecision = 1, MinLatency = 2, MinMemoryUsage = 3 }

public static class GpuPrecision
{
    /// <summary>Port of <c>DeduceDataTypeFromPrecision</c>: whether tensors of this precision are stored in half.</summary>
    public static bool StoresHalf(CalculationsPrecision p) => p != CalculationsPrecision.F32;

    /// <summary>Port of <c>IsGpuSupportsPrecision</c> (environment.cc).</summary>
    public static bool IsSupported(GpuInfo info, CalculationsPrecision p) => p == CalculationsPrecision.F32 || info.SupportsFp16;

    /// <summary>Port of <c>IsValid(const InferenceOptions&amp;)</c>'s priority checks.</summary>
    public static bool IsValid(GpuInferencePriority p1, GpuInferencePriority p2, GpuInferencePriority p3)
    {
        if (p1 == GpuInferencePriority.Auto) return false;
        if (p2 == GpuInferencePriority.Auto && p3 != GpuInferencePriority.Auto) return false;
        if (p1 == p2 || p1 == p3) return false;
        if (p2 == p3 && p2 != GpuInferencePriority.Auto) return false;
        return true;
    }

    /// <summary>Port of <c>ResolveAutoPriority</c>.</summary>
    public static (GpuInferencePriority, GpuInferencePriority, GpuInferencePriority) ResolveAutoPriority(
        GpuInferencePriority p1, GpuInferencePriority p2, GpuInferencePriority p3)
    {
        if (p2 == GpuInferencePriority.Auto)
        {
            return p1 switch
            {
                GpuInferencePriority.MinLatency => (p1, GpuInferencePriority.MinMemoryUsage, GpuInferencePriority.MaxPrecision),
                GpuInferencePriority.MinMemoryUsage => (p1, GpuInferencePriority.MaxPrecision, GpuInferencePriority.MinLatency),
                GpuInferencePriority.MaxPrecision => (p1, GpuInferencePriority.MinLatency, GpuInferencePriority.MinMemoryUsage),
                _ => (p1, p2, p3),
            };
        }
        if (p3 == GpuInferencePriority.Auto)
        {
            int Pos(GpuInferencePriority p) => p1 == p ? 1 : p2 == p ? 2 : p3 == p ? 3 : 4;
            if (Pos(GpuInferencePriority.MinLatency) == 4) p3 = GpuInferencePriority.MinLatency;
            else if (Pos(GpuInferencePriority.MaxPrecision) == 4) p3 = GpuInferencePriority.MaxPrecision;
            else if (Pos(GpuInferencePriority.MinMemoryUsage) == 4) p3 = GpuInferencePriority.MinMemoryUsage;
        }
        return (p1, p2, p3);
    }

    /// <summary>
    /// Port of cl/api.cc <c>GetPrecision</c>: the position of MAX_PRECISION among the (resolved) priorities picks
    /// F32 (first), F32_F16 (second) or F16 (third / absent); a precision the device does not support is raised to
    /// F32_F16, then F32.
    /// </summary>
    public static CalculationsPrecision Select(GpuInfo info, GpuInferencePriority p1, GpuInferencePriority p2, GpuInferencePriority p3)
    {
        var precision = p1 == GpuInferencePriority.MaxPrecision ? CalculationsPrecision.F32
            : p2 == GpuInferencePriority.MaxPrecision ? CalculationsPrecision.F32_F16
            : CalculationsPrecision.F16;
        if (!IsSupported(info, precision))
        {
            precision = CalculationsPrecision.F32_F16;
            if (!IsSupported(info, precision)) precision = CalculationsPrecision.F32;
        }
        return precision;
    }

    /// <summary>
    /// Port of <c>GetCommonOpenCLDefines</c> (the precision-dependent part, plus the work-item macros).
    /// Port notes: the cl_khr_3d_image_writes pragma is left out (the port uses buffers only); <c>ACCUM_FLT</c>, the
    /// scalar accumulator type of the port's scalar-loop kernels (grouped convolution, matmul), is a port addition
    /// (float except in F16, like <c>ACCUM_FLT4</c>).
    /// </summary>
    public static string CommonDefines(CalculationsPrecision p)
    {
        const string common = """
            #define GLOBAL_ID_0 get_global_id(0)
            #define GLOBAL_ID_1 get_global_id(1)
            #define GLOBAL_ID_2 get_global_id(2)
            #define LOCAL_ID_0 get_local_id(0)
            #define LOCAL_ID_1 get_local_id(1)
            #define LOCAL_ID_2 get_local_id(2)
            #define INIT_FLOAT(value) (float)(value)
            #define INIT_FLOAT4(value) (float4)(value)
            #define INIT_INT(value) (int)(value)

            """;
        return common + p switch
        {
            CalculationsPrecision.F32 => """
                #define ACCUM_FLT4 float4
                #define INIT_ACCUM_FLT4(value) (float4)(value)
                #define ACCUM_FLT float
                #define FLT float
                #define FLT2 float2
                #define FLT3 float3
                #define FLT4 float4
                #define TO_FLT4 convert_float4
                #define TO_ACCUM_TYPE convert_float4
                #define TO_ACCUM_FLT convert_float
                #define TO_ACCUM_FLT4 convert_float4
                #define INIT_FLT(value) (float)(value)
                #define INIT_FLT4(value) (float4)(value)
                #define INIT_FLT4v4(v0, v1, v2, v3) (float4)(v0, v1, v2, v3)

                """,
            CalculationsPrecision.F16 => """
                #pragma OPENCL EXTENSION cl_khr_fp16 : enable
                #define ACCUM_FLT4 half4
                #define INIT_ACCUM_FLT4(value) (half4)(value)
                #define ACCUM_FLT half
                #define FLT half
                #define FLT2 half2
                #define FLT3 half3
                #define FLT4 half4
                #define TO_FLT4 convert_half4
                #define TO_ACCUM_TYPE convert_half4
                #define TO_ACCUM_FLT convert_half
                #define TO_ACCUM_FLT4 convert_half4
                #define INIT_FLT(value) (half)(value)
                #define INIT_FLT4(value) (half4)(value)
                #define INIT_FLT4v4(v0, v1, v2, v3) (half4)(v0, v1, v2, v3)

                """,
            _ => """
                #pragma OPENCL EXTENSION cl_khr_fp16 : enable
                #define ACCUM_FLT4 float4
                #define INIT_ACCUM_FLT4(value) (float4)(value)
                #define ACCUM_FLT float
                #define FLT half
                #define FLT2 half2
                #define FLT3 half3
                #define FLT4 half4
                #define TO_FLT4 convert_half4
                #define TO_ACCUM_TYPE convert_float4
                #define TO_ACCUM_FLT convert_float
                #define TO_ACCUM_FLT4 convert_float4
                #define INIT_FLT(value) (half)(value)
                #define INIT_FLT4(value) (half4)(value)
                #define INIT_FLT4v4(v0, v1, v2, v3) (half4)(v0, v1, v2, v3)

                """,
        };
    }
}
