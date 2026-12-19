// Port of tflite/delegates/gpu/cl/cl_errors.h (CLErrorCodeToString) and util.cc error helpers.
namespace LiteRT.Gpu.Cl;

/// <summary>An OpenCL call failed (upstream returns absl::UnknownError with the code name).</summary>
public sealed class GpuException(string message) : Exception(message);

internal static class ClErrors
{
    public const int Success = 0, PlatformNotFoundKhr = -1001;

    public static string ToString(int code) => code switch
    {
        0 => "Success", -1 => "Device not found", -2 => "Device unavailable", -3 => "Compiler not available",
        -4 => "Memory object allocation failure", -5 => "Out of resources", -6 => "Out of host memory",
        -7 => "Profiling information not available", -8 => "Memory copy overlap", -9 => "Image format mismatch",
        -10 => "Image format not supported", -11 => "Build program failure", -12 => "Mapping failure",
        -13 => "Misaligned sub-buffer offset", -14 => "Execution status error for events in wait list",
        -15 => "Compile program failure", -16 => "Linker not available", -17 => "Link program failure",
        -18 => "Device partition failed", -19 => "Kernel argument info not available",
        -30 => "Invalid value", -31 => "Invalid device type", -32 => "Invalid platform", -33 => "Invalid device",
        -34 => "Invalid context", -35 => "Invalid queue properties", -36 => "Invalid command queue",
        -37 => "Invalid host pointer", -38 => "Invalid memory object", -39 => "Invalid image format descriptor",
        -40 => "Invalid image size", -41 => "Invalid sampler", -42 => "Invalid binary", -43 => "Invalid build options",
        -44 => "Invalid program", -45 => "Invalid program executable", -46 => "Invalid kernel name",
        -47 => "Invalid kernel definition", -48 => "Invalid kernel", -49 => "Invalid argument index",
        -50 => "Invalid argument value", -51 => "Invalid argument size", -52 => "Invalid kernel arguments",
        -53 => "Invalid work dimension", -54 => "Invalid work group size", -55 => "Invalid work item size",
        -56 => "Invalid global offset", -57 => "Invalid event wait list", -58 => "Invalid event",
        -59 => "Invalid operation", -60 => "Invalid GL object", -61 => "Invalid buffer size", -62 => "Invalid mip level",
        -63 => "Invalid global work size", -64 => "Invalid property", -1001 => "No OpenCL platform (ICD) found",
        _ => $"Unknown OpenCL error {code}",
    };

    public static void Check(int code, string what)
    {
        if (code != Success) throw new GpuException($"{what} returned {code}: {ToString(code)}");
    }
}
