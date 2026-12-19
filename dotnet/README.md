# LiteRT for .NET

A C# port of the [LiteRT](https://github.com/google-ai-edge/LiteRT) runtime (the TFLite interpreter plus
the LiteRT `CompiledModel` API, with a GPU delegate on OpenCL) for .NET 11. It loads `.tflite` models and runs them with C# kernels written
with `Vector128/256/512<T>`, hardware intrinsics (AVX2, AVX-512, VNNI, AdvSimd) and multithreading.

- **Numerics follow upstream.** Quantized kernels are bit-exact with upstream's reference kernels (same
  fixed-point math and rounding), except that int8 convolution, depthwise and fully-connected layers
  requantize by default like XNNPACK, upstream's default CPU path (faster; matches XNNPACK exactly and the
  builtin kernels within one quantization step per op). Set `options.Cpu.ExactRequantization = true`
  (or `LITERT_EXACT_REQUANTIZATION=1`) for bit-exact builtin-kernel results. Float kernels match to within
  a few ULP.
- **No managed allocations per invoke.** Tensors live in a 64-byte-aligned unmanaged arena that is planned
  like upstream's.
- **Packages:** `LiteRT` (public API), `LiteRT.Runtime` (interpreter and kernels), `LiteRT.Gpu` (GPU
  delegate on OpenCL), `LiteRT.Schema` (zero-copy `.tflite` reader).

## Usage

```csharp
using LiteRT;

using var env = LiteRT.Environment.Create();
using var model = Model.CreateFromFile("model.tflite");
var options = Options.Create();
options.Cpu.NumThreads = 4;
using var compiled = CompiledModel.Create(env, model, options);

TensorBuffer[] inputs = compiled.CreateInputBuffers();
TensorBuffer[] outputs = compiled.CreateOutputBuffers();
inputs[0].Write<float>(myInput);           // ReadOnlySpan<float>
compiled.Run(inputs, outputs);
var result = new float[outputSize];
outputs[0].Read<float>(result);
foreach (var b in inputs) b.Dispose();
foreach (var b in outputs) b.Dispose();
```

**GPU.** Request the GPU accelerator to run the supported part of the model on an OpenCL GPU (a port of
`tflite/delegates/gpu`); the remaining operations run on the CPU. With `Cpu` also set, a model stays on
the CPU when no GPU is available; with `Gpu` alone, `Create` throws instead.

```csharp
options.HardwareAccelerators = HardwareAccelerator.Gpu | HardwareAccelerator.Cpu;
using var compiled = CompiledModel.Create(env, model, options);
bool onGpu = compiled.IsGpuAccelerated;
```

The GPU kernels compute in fp32 and have not been tuned on real GPUs yet. On machines without a GPU, the
validation tests use pocl's OpenCL CPU device (`options.Gpu.AllowNonGpuDevices = true`). With the
`Interpreter`, apply `new LiteRT.Gpu.GpuDelegate()` through `ModifyGraphWithDelegate` or
`InterpreterBuilder.AddDelegate`.

There is also a lower-level `Interpreter`, which mirrors `tflite/core/interpreter.h`:

```csharp
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;

using var fb = FlatBufferModel.BuildFromFile("model.tflite");
using var interpreter = new InterpreterBuilder(fb, new BuiltinOpResolver()).SetNumThreads(4).Build();
interpreter.AllocateTensors();
interpreter.InputTensor(0).AsSpan<float>().Fill(0.5f);
interpreter.Invoke();
var output = interpreter.OutputTensor(0).AsSpan<float>();
```

## Performance notes

- **Warm-up.** The .NET JIT optimizes hot kernels after a few dozen invokes, so run about 100 warm-up
  invokes before measuring.
- **NativeAOT.** The libraries are trimming- and AOT-compatible. Publish with
  `-p:IlcInstructionSet=native`, or list the instruction sets of your target CPUs, for example
  `x86-64-v4`. The NativeAOT default is baseline x86-64, which turns off the AVX2 and AVX-512 kernels.
- **Fallback CPUs.** On CPUs without AVX2 or FMA the kernels fall back to 128-bit code paths.

Benchmarks against upstream (builtin kernels and XNNPACK) are in [`../to-do.md`](../to-do.md).

## Building

```bash
dotnet/build.sh            # installs the .NET 11 SDK if needed, builds, runs the tests
dotnet pack -c Release dotnet/LiteRT.slnx -o out/
```
