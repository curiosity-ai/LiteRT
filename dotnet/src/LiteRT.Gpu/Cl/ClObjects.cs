// Ports of tflite/delegates/gpu/cl/{cl_context,cl_command_queue,buffer,cl_program,cl_kernel,environment}.{h,cc}.
using System.Text;

namespace LiteRT.Gpu.Cl;

/// <summary>Port of <c>CLContext</c>.</summary>
public sealed unsafe class ClContext : IDisposable
{
    public nint Handle { get; private set; }
    public ClDevice Device { get; }

    public ClContext(ClDevice device)
    {
        Device = device;
        int err;
        nint id = device.Id;
        nint* props = stackalloc nint[3] { 0x1084 /* CL_CONTEXT_PLATFORM */, device.Platform, 0 };
        Handle = OpenCL.CreateContext(props, 1, &id, 0, 0, &err);
        ClErrors.Check(err, "clCreateContext");
    }

    public void Dispose()
    {
        if (Handle != 0) OpenCL.ReleaseContext(Handle);
        Handle = 0;
    }
}

/// <summary>Port of <c>CLCommandQueue</c> / <c>ProfilingCommandQueue</c>.</summary>
public sealed unsafe class ClCommandQueue : IDisposable
{
    public nint Handle { get; private set; }
    public bool Profiling { get; }

    public ClCommandQueue(ClContext context, bool profiling = false)
    {
        int err;
        Profiling = profiling;
        Handle = OpenCL.CreateCommandQueue(context.Handle, context.Device.Id, profiling ? OpenCL.QueueProfilingEnable : 0, &err);
        ClErrors.Check(err, "clCreateCommandQueue");
    }

    /// <summary>
    /// Port of <c>CLCommandQueue::Dispatch</c>: <paramref name="workGroupsCount"/> groups of
    /// <paramref name="workGroupSize"/> work items in each dimension (global = groups · size).
    /// </summary>
    public void Dispatch(ClKernel kernel, (int X, int Y, int Z) workGroupsCount, (int X, int Y, int Z) workGroupSize)
    {
        nuint* global = stackalloc nuint[3];
        nuint* local = stackalloc nuint[3];
        global[0] = (nuint)(workGroupsCount.X * workGroupSize.X);
        global[1] = (nuint)(workGroupsCount.Y * workGroupSize.Y);
        global[2] = (nuint)(workGroupsCount.Z * workGroupSize.Z);
        local[0] = (nuint)workGroupSize.X;
        local[1] = (nuint)workGroupSize.Y;
        local[2] = (nuint)workGroupSize.Z;
        ClErrors.Check(OpenCL.EnqueueNDRangeKernel(Handle, kernel.Handle, 3, null, global, local, 0, null, null),
            $"clEnqueueNDRangeKernel ({kernel.Name})");
    }

    public void EnqueueWriteBuffer(nint memory, long sizeInBytes, void* data, bool async = false) =>
        ClErrors.Check(OpenCL.EnqueueWriteBuffer(Handle, memory, async ? 0u : 1u, 0, (nuint)sizeInBytes, data, 0, null, null),
            "clEnqueueWriteBuffer");

    public void EnqueueReadBuffer(nint memory, long sizeInBytes, void* data, bool async = false) =>
        ClErrors.Check(OpenCL.EnqueueReadBuffer(Handle, memory, async ? 0u : 1u, 0, (nuint)sizeInBytes, data, 0, null, null),
            "clEnqueueReadBuffer");

    public void WaitForCompletion() => ClErrors.Check(OpenCL.Finish(Handle), "clFinish");

    public void Dispose()
    {
        if (Handle != 0) OpenCL.ReleaseCommandQueue(Handle);
        Handle = 0;
    }
}

/// <summary>Port of <c>Buffer</c> (read-write device buffer).</summary>
public sealed unsafe class ClBuffer : IDisposable
{
    public nint Handle { get; private set; }
    public long Size { get; }

    public ClBuffer(ClContext context, long sizeInBytes, bool readOnly = false) : this(context, sizeInBytes, null, readOnly) { }

    internal ClBuffer(ClContext context, long sizeInBytes, void* initialData, bool readOnly)
    {
        int err;
        ulong flags = (readOnly ? OpenCL.MemReadOnly : OpenCL.MemReadWrite) | (initialData != null ? OpenCL.MemCopyHostPtr : 0);
        Handle = OpenCL.CreateBuffer(context.Handle, flags, (nuint)Math.Max(sizeInBytes, 4), initialData, &err);
        ClErrors.Check(err, "clCreateBuffer");
        Size = sizeInBytes;
    }

    public static ClBuffer Create<T>(ClContext context, ReadOnlySpan<T> data, bool readOnly = false) where T : unmanaged
    {
        fixed (T* p = data) return new ClBuffer(context, (long)data.Length * sizeof(T), p, readOnly);
    }

    public void Write<T>(ClCommandQueue queue, ReadOnlySpan<T> data) where T : unmanaged
    {
        fixed (T* p = data) queue.EnqueueWriteBuffer(Handle, (long)data.Length * sizeof(T), p);
    }

    public void Read<T>(ClCommandQueue queue, Span<T> data) where T : unmanaged
    {
        fixed (T* p = data) queue.EnqueueReadBuffer(Handle, (long)data.Length * sizeof(T), p);
    }

    public void Dispose()
    {
        if (Handle != 0) OpenCL.ReleaseMemObject(Handle);
        Handle = 0;
    }
}

/// <summary>Port of <c>CLProgram</c> / <c>CreateCLProgram</c> (build log in the error, like upstream).</summary>
public sealed unsafe class ClProgram : IDisposable
{
    public nint Handle { get; private set; }

    public ClProgram(ClContext context, string source, string options = "")
    {
        int err;
        var src = Encoding.UTF8.GetBytes(source + "\0");
        fixed (byte* s = src)
        {
            byte* ps = s;
            nuint len = (nuint)(src.Length - 1);
            Handle = OpenCL.CreateProgramWithSource(context.Handle, 1, &ps, &len, &err);
        }
        ClErrors.Check(err, "clCreateProgramWithSource");
        nint dev = context.Device.Id;
        var opt = Encoding.UTF8.GetBytes(options + "\0");
        int build;
        fixed (byte* o = opt) build = OpenCL.BuildProgram(Handle, 1, &dev, o, 0, 0);
        if (build != ClErrors.Success)
        {
            string log = BuildLog(dev);
            Dispose();
            throw new GpuException($"Failed to build program executable - {ClErrors.ToString(build)}\n{log}\n--- source ---\n{source}");
        }
    }

    private string BuildLog(nint device)
    {
        nuint size;
        if (OpenCL.GetProgramBuildInfo(Handle, device, OpenCL.ProgramBuildLog, 0, null, &size) != 0 || size == 0) return "";
        var buf = new byte[(int)size];
        fixed (byte* p = buf) OpenCL.GetProgramBuildInfo(Handle, device, OpenCL.ProgramBuildLog, size, p, null);
        return Encoding.UTF8.GetString(buf).TrimEnd('\0');
    }

    public void Dispose()
    {
        if (Handle != 0) OpenCL.ReleaseProgram(Handle);
        Handle = 0;
    }
}

/// <summary>Port of <c>CLKernel</c>: argument binding by index (SetMemory / SetBytes) or in order (…Auto).</summary>
public sealed unsafe class ClKernel : IDisposable
{
    public nint Handle { get; private set; }
    public string Name { get; }
    public long MaxWorkGroupSize { get; }
    private int _bindingCounter;

    public ClKernel(ClProgram program, string functionName, ClDevice device)
    {
        int err;
        var name = Encoding.UTF8.GetBytes(functionName + "\0");
        fixed (byte* n = name) Handle = OpenCL.CreateKernel(program.Handle, n, &err);
        ClErrors.Check(err, $"clCreateKernel ({functionName})");
        Name = functionName;
        nuint wg = 0;
        OpenCL.GetKernelWorkGroupInfo(Handle, device.Id, OpenCL.KernelWorkGroupSize, (nuint)sizeof(nuint), &wg, null);
        MaxWorkGroupSize = (long)wg;
    }

    public void ResetBindingCounter() => _bindingCounter = 0;

    public void SetMemory(int index, nint memory) =>
        ClErrors.Check(OpenCL.SetKernelArg(Handle, (uint)index, (nuint)sizeof(nint), &memory), $"clSetKernelArg {Name}[{index}]");

    public void SetMemoryAuto(nint memory) => SetMemory(_bindingCounter++, memory);

    public void SetBytes<T>(int index, T value) where T : unmanaged =>
        ClErrors.Check(OpenCL.SetKernelArg(Handle, (uint)index, (nuint)sizeof(T), &value), $"clSetKernelArg {Name}[{index}]");

    public void SetBytesAuto<T>(T value) where T : unmanaged => SetBytes(_bindingCounter++, value);

    public void Dispose()
    {
        if (Handle != 0) OpenCL.ReleaseKernel(Handle);
        Handle = 0;
    }
}

/// <summary>Port of <c>Environment</c> / <c>CreateEnvironment</c>: device, context and command queue.</summary>
public sealed class GpuEnvironment : IDisposable
{
    public ClDevice Device { get; }
    public ClContext Context { get; }
    public ClCommandQueue Queue { get; }

    private GpuEnvironment(ClDevice device, ClContext context, ClCommandQueue queue)
    {
        Device = device;
        Context = context;
        Queue = queue;
    }

    /// <summary>Creates the default environment; see <see cref="ClDevice.CreateDefault"/> for <paramref name="allowNonGpu"/>.</summary>
    public static GpuEnvironment Create(bool allowNonGpu = false, bool profiling = false, Func<GpuInfo, bool>? accept = null)
    {
        var device = ClDevice.CreateDefault(allowNonGpu, accept);
        var context = new ClContext(device);
        try
        {
            return new GpuEnvironment(device, context, new ClCommandQueue(context, profiling));
        }
        catch
        {
            context.Dispose();
            throw;
        }
    }

    /// <summary>Whether an OpenCL runtime library could be loaded.</summary>
    public static bool IsOpenClAvailable => OpenCL.IsAvailable;

    /// <summary>Tries to create an environment; null when OpenCL or a suitable device is missing.</summary>
    public static GpuEnvironment? TryCreate(bool allowNonGpu = false, Func<GpuInfo, bool>? accept = null)
    {
        if (!OpenCL.IsAvailable) return null;
        try { return Create(allowNonGpu, accept: accept); }
        catch (GpuException) { return null; }
    }

    public void Dispose()
    {
        Queue.Dispose();
        Context.Dispose();
    }
}
