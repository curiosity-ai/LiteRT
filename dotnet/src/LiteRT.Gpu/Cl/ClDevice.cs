// Port of tflite/delegates/gpu/cl/cl_device.{h,cc} (CLDevice, CreateDefaultGPUDevice) and the parts of
// common/gpu_info.h the port uses.
using System.Text;

namespace LiteRT.Gpu.Cl;

/// <summary>Subset of upstream's GpuInfo: what the kernels and work-group selection need.</summary>
public sealed record GpuInfo(string Name, string Vendor, string Version, string OpenCLCVersion, string Extensions,
    bool IsGpu, int ComputeUnits, long MaxWorkGroupSize, long[] MaxWorkItemSizes, long GlobalMemSize, long LocalMemSize,
    long MaxMemAllocSize)
{
    public bool SupportsFp16 => Extensions.Contains("cl_khr_fp16", StringComparison.Ordinal);
}

public sealed unsafe class ClDevice
{
    public nint Id { get; }
    public nint Platform { get; }
    public GpuInfo Info { get; }

    private ClDevice(nint id, nint platform)
    {
        Id = id;
        Platform = platform;
        ulong type = Scalar<ulong>(id, OpenCL.DeviceType);
        var sizes = new long[3];
        nuint* ws = stackalloc nuint[3];
        if (OpenCL.GetDeviceInfo(id, OpenCL.DeviceMaxWorkItemSizes, (nuint)(3 * sizeof(nuint)), ws, null) == 0)
            for (int i = 0; i < 3; i++) sizes[i] = (long)ws[i];
        Info = new GpuInfo(String(id, OpenCL.DeviceName), String(id, OpenCL.DeviceVendor), String(id, OpenCL.DeviceVersion),
            String(id, OpenCL.DeviceOpenCLCVersion), String(id, OpenCL.DeviceExtensions), (type & OpenCL.DeviceTypeGpu) != 0,
            (int)Scalar<uint>(id, OpenCL.DeviceMaxComputeUnits), (long)Scalar<nuint>(id, OpenCL.DeviceMaxWorkGroupSize), sizes,
            (long)Scalar<ulong>(id, OpenCL.DeviceGlobalMemSize), (long)Scalar<ulong>(id, OpenCL.DeviceLocalMemSize),
            (long)Scalar<ulong>(id, OpenCL.DeviceMaxMemAllocSize));
    }

    private static T Scalar<T>(nint device, uint param) where T : unmanaged
    {
        T v = default;
        OpenCL.GetDeviceInfo(device, param, (nuint)sizeof(T), &v, null);
        return v;
    }

    private static string String(nint device, uint param)
    {
        nuint size;
        if (OpenCL.GetDeviceInfo(device, param, 0, null, &size) != 0 || size == 0) return "";
        var buf = new byte[(int)size];
        fixed (byte* p = buf) OpenCL.GetDeviceInfo(device, param, size, p, null);
        return Encoding.UTF8.GetString(buf).TrimEnd('\0');
    }

    /// <summary>
    /// Port of <c>CreateDefaultGPUDevice</c>: the first GPU of the platforms (upstream also ranks by a
    /// performance indicator on some vendors).
    /// Port note: with <paramref name="allowNonGpu"/> other OpenCL devices (e.g. pocl's CPU device) are accepted
    /// when no GPU exists, so the kernels can be validated on machines without a GPU. <paramref name="accept"/> (port
    /// extension) skips devices it rejects, e.g. to pick a device with cl_khr_fp16 among several OpenCL platforms.
    /// </summary>
    public static ClDevice CreateDefault(bool allowNonGpu = false, Func<GpuInfo, bool>? accept = null)
    {
        uint n;
        ClErrors.Check(OpenCL.GetPlatformIDs(0, null, &n), "clGetPlatformIDs");
        if (n == 0) throw new GpuException("No supported OpenCL platform.");
        var platforms = new nint[n];
        fixed (nint* p = platforms) ClErrors.Check(OpenCL.GetPlatformIDs(n, p, null), "clGetPlatformIDs");
        foreach (ulong type in allowNonGpu ? new[] { (ulong)OpenCL.DeviceTypeGpu, OpenCL.DeviceTypeAll } : [OpenCL.DeviceTypeGpu])
            foreach (var platform in platforms)
            {
                uint nd;
                if (OpenCL.GetDeviceIDs(platform, type, 0, null, &nd) != 0 || nd == 0) continue;
                var devices = new nint[nd];
                fixed (nint* d = devices)
                    if (OpenCL.GetDeviceIDs(platform, type, nd, d, null) != 0) continue;
                foreach (var id in devices)
                {
                    var device = new ClDevice(id, platform);
                    if (accept == null || accept(device.Info)) return device;
                }
            }
        throw new GpuException(accept != null ? "No accepted OpenCL device found."
            : allowNonGpu ? "No OpenCL device found." : "No GPU OpenCL device found.");
    }
}
