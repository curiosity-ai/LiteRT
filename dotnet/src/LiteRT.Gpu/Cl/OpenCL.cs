// OpenCL 1.2 / 2.0 entry points used by the port of tflite/delegates/gpu/cl (upstream loads them dynamically in
// opencl_wrapper.cc; here they are P/Invoke declarations bound to the system ICD loader on first use).
using System.Reflection;
using System.Runtime.InteropServices;

namespace LiteRT.Gpu.Cl;

internal static unsafe partial class OpenCL
{
    private const string Lib = "OpenCL";

    static OpenCL() => NativeLibrary.SetDllImportResolver(typeof(OpenCL).Assembly, Resolve);

    private static nint Resolve(string name, Assembly assembly, DllImportSearchPath? path)
    {
        if (name != Lib) return 0;
        string[] candidates = OperatingSystem.IsWindows() ? ["OpenCL.dll"]
            : OperatingSystem.IsMacOS() ? ["/System/Library/Frameworks/OpenCL.framework/OpenCL"]
            : ["libOpenCL.so.1", "libOpenCL.so", "/system/vendor/lib64/libOpenCL.so", "/system/lib64/libOpenCL.so"];
        foreach (var c in candidates)
            if (NativeLibrary.TryLoad(c, assembly, path, out nint h)) return h;
        return 0;
    }

    /// <summary>True when the OpenCL ICD loader can be loaded on this machine.</summary>
    public static bool IsAvailable
    {
        get
        {
            try
            {
                uint n;
                return GetPlatformIDs(0, null, &n) is 0 or ClErrors.PlatformNotFoundKhr;
            }
            catch (DllNotFoundException) { return false; }
            catch (EntryPointNotFoundException) { return false; }
        }
    }

    public const uint DeviceTypeCpu = 1 << 1, DeviceTypeGpu = 1 << 2, DeviceTypeAccelerator = 1 << 3, DeviceTypeAll = 0xFFFFFFFF;
    public const ulong MemReadWrite = 1 << 0, MemReadOnly = 1 << 2, MemCopyHostPtr = 1 << 5;
    public const uint PlatformName = 0x0902, PlatformVersion = 0x0901;
    public const uint DeviceType = 0x1000, DeviceMaxComputeUnits = 0x1002, DeviceMaxWorkGroupSize = 0x1004,
        DeviceMaxWorkItemSizes = 0x1005, DeviceGlobalMemSize = 0x101F, DeviceLocalMemSize = 0x1023, DeviceName = 0x102B,
        DeviceVendor = 0x102C, DeviceVersion = 0x102F, DeviceExtensions = 0x1030, DeviceMaxMemAllocSize = 0x1010,
        DeviceOpenCLCVersion = 0x103D;
    public const uint ProgramBuildLog = 0x1183;
    public const uint KernelWorkGroupSize = 0x11B0;
    public const ulong QueueProfilingEnable = 1 << 1;
    public const uint QueueProperties = 0x1093;
    public const uint ProfilingCommandStart = 0x1282, ProfilingCommandEnd = 0x1283;

    [LibraryImport(Lib, EntryPoint = "clGetPlatformIDs")]
    public static partial int GetPlatformIDs(uint numEntries, nint* platforms, uint* numPlatforms);
    [LibraryImport(Lib, EntryPoint = "clGetPlatformInfo")]
    public static partial int GetPlatformInfo(nint platform, uint param, nuint size, void* value, nuint* sizeRet);
    [LibraryImport(Lib, EntryPoint = "clGetDeviceIDs")]
    public static partial int GetDeviceIDs(nint platform, ulong deviceType, uint numEntries, nint* devices, uint* numDevices);
    [LibraryImport(Lib, EntryPoint = "clGetDeviceInfo")]
    public static partial int GetDeviceInfo(nint device, uint param, nuint size, void* value, nuint* sizeRet);
    [LibraryImport(Lib, EntryPoint = "clCreateContext")]
    public static partial nint CreateContext(nint* properties, uint numDevices, nint* devices, nint pfnNotify, nint userData, int* err);
    [LibraryImport(Lib, EntryPoint = "clReleaseContext")]
    public static partial int ReleaseContext(nint context);
    [LibraryImport(Lib, EntryPoint = "clCreateCommandQueue")]
    public static partial nint CreateCommandQueue(nint context, nint device, ulong properties, int* err);
    [LibraryImport(Lib, EntryPoint = "clReleaseCommandQueue")]
    public static partial int ReleaseCommandQueue(nint queue);
    [LibraryImport(Lib, EntryPoint = "clCreateBuffer")]
    public static partial nint CreateBuffer(nint context, ulong flags, nuint size, void* hostPtr, int* err);
    [LibraryImport(Lib, EntryPoint = "clReleaseMemObject")]
    public static partial int ReleaseMemObject(nint mem);
    [LibraryImport(Lib, EntryPoint = "clEnqueueWriteBuffer")]
    public static partial int EnqueueWriteBuffer(nint queue, nint buffer, uint blocking, nuint offset, nuint size, void* ptr,
        uint numEvents, nint* waitList, nint* evt);
    [LibraryImport(Lib, EntryPoint = "clEnqueueReadBuffer")]
    public static partial int EnqueueReadBuffer(nint queue, nint buffer, uint blocking, nuint offset, nuint size, void* ptr,
        uint numEvents, nint* waitList, nint* evt);
    [LibraryImport(Lib, EntryPoint = "clEnqueueCopyBuffer")]
    public static partial int EnqueueCopyBuffer(nint queue, nint src, nint dst, nuint srcOffset, nuint dstOffset, nuint size,
        uint numEvents, nint* waitList, nint* evt);
    [LibraryImport(Lib, EntryPoint = "clCreateProgramWithSource")]
    public static partial nint CreateProgramWithSource(nint context, uint count, byte** strings, nuint* lengths, int* err);
    [LibraryImport(Lib, EntryPoint = "clBuildProgram")]
    public static partial int BuildProgram(nint program, uint numDevices, nint* devices, byte* options, nint pfnNotify, nint userData);
    [LibraryImport(Lib, EntryPoint = "clGetProgramBuildInfo")]
    public static partial int GetProgramBuildInfo(nint program, nint device, uint param, nuint size, void* value, nuint* sizeRet);
    [LibraryImport(Lib, EntryPoint = "clReleaseProgram")]
    public static partial int ReleaseProgram(nint program);
    [LibraryImport(Lib, EntryPoint = "clCreateKernel")]
    public static partial nint CreateKernel(nint program, byte* name, int* err);
    [LibraryImport(Lib, EntryPoint = "clReleaseKernel")]
    public static partial int ReleaseKernel(nint kernel);
    [LibraryImport(Lib, EntryPoint = "clSetKernelArg")]
    public static partial int SetKernelArg(nint kernel, uint index, nuint size, void* value);
    [LibraryImport(Lib, EntryPoint = "clGetKernelWorkGroupInfo")]
    public static partial int GetKernelWorkGroupInfo(nint kernel, nint device, uint param, nuint size, void* value, nuint* sizeRet);
    [LibraryImport(Lib, EntryPoint = "clEnqueueNDRangeKernel")]
    public static partial int EnqueueNDRangeKernel(nint queue, nint kernel, uint workDim, nuint* globalOffset, nuint* globalSize,
        nuint* localSize, uint numEvents, nint* waitList, nint* evt);
    [LibraryImport(Lib, EntryPoint = "clFinish")]
    public static partial int Finish(nint queue);
    [LibraryImport(Lib, EntryPoint = "clFlush")]
    public static partial int Flush(nint queue);
    [LibraryImport(Lib, EntryPoint = "clWaitForEvents")]
    public static partial int WaitForEvents(uint numEvents, nint* events);
    [LibraryImport(Lib, EntryPoint = "clGetEventProfilingInfo")]
    public static partial int GetEventProfilingInfo(nint evt, uint param, nuint size, void* value, nuint* sizeRet);
    [LibraryImport(Lib, EntryPoint = "clReleaseEvent")]
    public static partial int ReleaseEvent(nint evt);
}
