// OpenCL runtime layer (port of tflite/delegates/gpu/cl): device discovery, buffers, program build, kernel
// dispatch. Runs on any OpenCL device (pocl's CPU device in containers); returns early when OpenCL is missing.
using LiteRT.Gpu.Cl;
using Xunit;

namespace LiteRT.Tests;

public class GpuClTests
{
    internal static GpuEnvironment? Env() => GpuEnvironment.TryCreate(allowNonGpu: true);

    [Fact]
    public void DeviceInfoIsPopulated()
    {
        using var env = Env();
        if (env == null) return; // no OpenCL device
        var info = env.Device.Info;
        Assert.False(string.IsNullOrEmpty(info.Name));
        Assert.StartsWith("OpenCL", info.Version);
        Assert.True(info.ComputeUnits > 0);
        Assert.True(info.MaxWorkGroupSize > 0);
    }

    [Fact]
    public void KernelDispatchRoundTrips()
    {
        using var env = Env();
        if (env == null) return;
        const string src = """
            __kernel void axpb(__global const float* x, __global float* y, float a, float b, int n) {
              int i = get_global_id(0);
              if (i < n) y[i] = a * x[i] + b;
            }
            """;
        using var program = new ClProgram(env.Context, src);
        using var kernel = new ClKernel(program, "axpb", env.Device);
        var x = Enumerable.Range(0, 1000).Select(i => (float)i).ToArray();
        using var bx = ClBuffer.Create<float>(env.Context, x);
        using var by = new ClBuffer(env.Context, x.Length * 4);
        kernel.ResetBindingCounter();
        kernel.SetMemoryAuto(bx.Handle);
        kernel.SetMemoryAuto(by.Handle);
        kernel.SetBytesAuto(2f);
        kernel.SetBytesAuto(1f);
        kernel.SetBytesAuto(x.Length);
        int wg = 64;
        env.Queue.Dispatch(kernel, ((x.Length + wg - 1) / wg, 1, 1), (wg, 1, 1));
        var y = new float[x.Length];
        by.Read<float>(env.Queue, y);
        for (int i = 0; i < x.Length; i++) Assert.Equal(2f * i + 1f, y[i]);
    }

    [Fact]
    public void BuildErrorsCarryTheCompilerLog()
    {
        using var env = Env();
        if (env == null) return;
        var e = Assert.Throws<GpuException>(() => new ClProgram(env.Context, "__kernel void broken(__global float* p) { p[0] = undefined_symbol; }"));
        Assert.Contains("undefined_symbol", e.Message);
    }
}
