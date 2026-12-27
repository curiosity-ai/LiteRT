// Tests for the LiteRT CompiledModel API (port of litert/cc/litert_compiled_model_test.cc,
// adapted to golden models).
using Xunit;

namespace LiteRT.Tests;

public class CompiledModelTests
{
    private static string Golden(string name) => Path.Combine(GoldenTests.GoldenDir, name);

    [Theory]
    [InlineData("e2e_cnn")]
    [InlineData("e2e_mlp")]
    [InlineData("e2e_attention")]
    [InlineData("concat")]
    public void RunMatchesUpstream(string name) => RunAndCompare(name, null);

    /// <summary>Model::GetInputTensorType / GetOutputTensorType (from the flatbuffer) agree with the compiled model's
    /// types and, for these static models, with its interpreter's layouts, by index and by name.</summary>
    [Theory]
    [InlineData("e2e_cnn")]
    [InlineData("e2e_attention")]
    [InlineData("concat")]
    public void ModelTensorTypesMatchCompiledModel(string name)
    {
        using var model = Model.CreateFromFile(Golden(name + ".tflite"));
        using var compiled = CompiledModel.Create(Environment.Create(), model, HardwareAccelerator.Cpu);
        var sig = model.GetSignature(0);
        for (int i = 0; i < sig.InputNames.Count; i++)
        {
            var expected = compiled.GetInputTensorType(0, i);
            Assert.Equal(expected.ElementType, model.GetInputTensorType(0, i).ElementType);
            Assert.Equal(expected.Layout.Dimensions, model.GetInputTensorType(0, i).Layout.Dimensions);
            Assert.Equal(expected.Layout.Dimensions, model.GetInputTensorType(0, sig.InputNames[i]).Layout.Dimensions);
            Assert.Equal(expected.Layout, compiled.GetInputTensorLayout(0, i));
        }
        for (int i = 0; i < sig.OutputNames.Count; i++)
        {
            var expected = compiled.GetOutputTensorType(0, i);
            Assert.Equal(expected.ElementType, model.GetOutputTensorType(0, i).ElementType);
            Assert.Equal(expected.Layout.Dimensions, model.GetOutputTensorType(0, i).Layout.Dimensions);
            Assert.Equal(expected.Layout.Dimensions, model.GetOutputTensorType(0, sig.OutputNames[i]).Layout.Dimensions);
            Assert.Equal(expected.Layout, compiled.GetOutputTensorLayouts(0)[i]);
        }
        Assert.Throws<LiteRtException>(() => model.GetInputTensorType(0, sig.InputNames.Count));
        Assert.Throws<LiteRtException>(() => model.GetOutputTensorType(0, "no such output"));
    }

    /// <summary>The GPU accelerator (OpenCL; pocl's CPU device in containers) through the CompiledModel API.</summary>
    [Theory]
    [InlineData("e2e_cnn")]
    [InlineData("e2e_mlp")]
    [InlineData("e2e_attention")]
    [InlineData("e2e_decoder")]
    public void GpuAcceleratorRunMatchesUpstream(string name)
    {
        if (GpuClTests.Env() is not { } probe) return;
        probe.Dispose();
        var o = Options.Create();
        o.HardwareAccelerators = HardwareAccelerator.Gpu | HardwareAccelerator.Cpu;
        o.Gpu.AllowNonGpuDevices = true;
        RunAndCompare(name, o, gpu: true);
    }

    /// <summary>
    /// OpenCL tensor buffers (TensorBuffer.CreateManaged(env, OpenClBuffer, ...)): tensors the GPU partition reads or
    /// writes are bound on the device through buffer handles, others are copied; results match upstream. A later run
    /// with host buffers unbinds them.
    /// </summary>
    [Theory]
    [InlineData("e2e_cnn")]
    [InlineData("e2e_mlp")]
    [InlineData("e2e_attention")]
    [InlineData("e2e_decoder")]
    public void OpenClBuffersRunOnTheDevice(string name)
    {
        if (GpuClTests.Env() is not { } probe) return;
        probe.Dispose();
        var o = Options.Create();
        o.HardwareAccelerators = HardwareAccelerator.Gpu | HardwareAccelerator.Cpu;
        o.Gpu.AllowNonGpuDevices = true;
        RunAndCompare(name, o, gpu: true, deviceBuffers: true);
    }

    [Fact]
    public void OpenClBufferReadWrite()
    {
        if (GpuClTests.Env() is not { } probe) return;
        probe.Dispose();
        using var env = Environment.Create();
        var type = new RankedTensorType(ElementType.Float32, new Layout([2, 3]));
        using var b = TensorBuffer.CreateManaged(env, TensorBufferType.OpenClBuffer, type);
        Assert.Equal(TensorBufferType.OpenClBuffer, b.BufferType);
        Assert.Equal(new float[6], b.ToArray<float>());
        b.Write<float>([1, 2, 3, 4, 5, 6]);
        Assert.Equal([1f, 2, 3, 4, 5, 6], b.ToArray<float>());
        Assert.Throws<LiteRtException>(() => b.AsBytes());
    }

    [Fact]
    public void GpuOnlyWithoutDeviceOrSupportFails()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Golden("string_compare.tflite"));
        var o = Options.Create();
        o.HardwareAccelerators = HardwareAccelerator.Gpu;
        o.Gpu.AllowNonGpuDevices = true;
        // No device, or no supported operation (string tensors): GPU-only fails; with CPU it falls back.
        Assert.Throws<LiteRtException>(() => CompiledModel.Create(env, model, o));
        o.HardwareAccelerators |= HardwareAccelerator.Cpu;
        using var compiled = CompiledModel.Create(env, model, o);
        Assert.False(compiled.IsGpuAccelerated);
    }

    private static void RunAndCompare(string name, Options? options, bool gpu = false, bool deviceBuffers = false)
    {
        var io = Npz.Load(Golden(name + ".npz"));
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Golden(name + ".tflite"));
        using var compiled = options == null ? CompiledModel.Create(env, model, HardwareAccelerator.Cpu) : CompiledModel.Create(env, model, options);
        Assert.Equal(gpu, compiled.IsGpuAccelerated);
        Assert.True(model.NumSignatures >= 1);

        var inputs = compiled.CreateInputBuffers();
        var outputs = compiled.CreateOutputBuffers();
        var hostInputs = inputs;
        var hostOutputs = outputs;
        if (deviceBuffers)
        {
            TensorBuffer Device(TensorBuffer h, TensorBufferRequirements req) =>
                req.SupportedTypes.Contains(TensorBufferType.OpenClBuffer) ? TensorBuffer.CreateManaged(env, TensorBufferType.OpenClBuffer, h.TensorType) : h;
            inputs = inputs.Select((h, i) => Device(h, compiled.GetInputBufferRequirements(i))).ToArray();
            outputs = outputs.Select((h, i) => Device(h, compiled.GetOutputBufferRequirements(i))).ToArray();
            Assert.Contains(inputs.Concat(outputs), b => b.BufferType == TensorBufferType.OpenClBuffer);
        }
        // Signature inputs may be ordered differently from subgraph inputs: map via the tensor.
        var runner = compiled.Interpreter.GetSignatureRunner(model.GetSignature(0).Key == Model.DefaultSignatureKey ? null : model.GetSignature(0).Key)!;
        for (int i = 0; i < inputs.Length; i++)
        {
            var t = runner.InputTensor(i);
            int subgraphInput = compiled.Interpreter.Inputs.ToList().FindIndex(idx => compiled.Interpreter.Tensor(idx) == t);
            inputs[i].Write<byte>(io[$"input_{subgraphInput}"].Data);
        }
        compiled.Run(inputs, outputs);
        if (deviceBuffers)
        {
            // Run again on the same bindings, then once with host buffers (unbinds the device buffers).
            compiled.Run(inputs, outputs);
            int bound = compiled.Interpreter.Inputs.Concat(compiled.Interpreter.Outputs)
                .Count(t => compiled.Interpreter.GetBufferHandle(t).BufferHandle != LiteRT.Runtime.TfLiteConstants.NullBufferHandle);
            Assert.True(bound > 0, "no tensor was bound to a device buffer");
            for (int i = 0; i < inputs.Length; i++)
                if (!ReferenceEquals(inputs[i], hostInputs[i])) hostInputs[i].Write<float>(inputs[i].ToArray<float>());
            compiled.Run(hostInputs, hostOutputs);
            for (int o = 0; o < outputs.Length; o++)
                Assert.Equal(outputs[o].ToArray<float>(), hostOutputs[o].ToArray<float>());
        }
        for (int o = 0; o < outputs.Length; o++)
        {
            var t = runner.OutputTensor(o);
            int subgraphOutput = compiled.Interpreter.Outputs.ToList().FindIndex(idx => compiled.Interpreter.Tensor(idx) == t);
            var expected = io[$"output_{subgraphOutput}"].AsFloat();
            var actual = outputs[o].ToArray<float>();
            Assert.Equal(expected.Length, actual.Length);
            for (int k = 0; k < expected.Length; k++)
                Assert.True(Math.Abs(expected[k] - actual[k]) < (gpu ? 2e-4 * Math.Max(1, Math.Abs(expected[k])) : 1e-4), $"{name}[{k}]: {expected[k]} vs {actual[k]}");
        }
        Assert.True(compiled.LastInferenceDurationNanoseconds > 0);
        foreach (var b in inputs.Concat(outputs).Concat(hostInputs).Concat(hostOutputs).Distinct()) b.Dispose();
    }

    [Fact]
    public void ResizeInputTensorReallocates()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Golden("add.tflite"));
        using var compiled = CompiledModel.Create(env, model);
        // add.tflite has static shapes: only the non-strict resize accepts new ones.
        Assert.Throws<LiteRtException>(() => compiled.ResizeInputTensor(0, [1, 3, 4, 5]));
        compiled.ResizeInputTensorNonStrict(0, [1, 3, 4, 5]);
        compiled.ResizeInputTensorNonStrict(1, [1, 3, 4, 5]);
        var inputs = compiled.CreateInputBuffers();
        var outputs = compiled.CreateOutputBuffers();
        Assert.Equal([1, 3, 4, 5], outputs[0].TensorType.Layout.Dimensions);
        var a = Enumerable.Range(0, 60).Select(i => (float)i).ToArray();
        var b = Enumerable.Range(0, 60).Select(i => 0.5f).ToArray();
        inputs[0].Write<float>(a);
        inputs[1].Write<float>(b);
        compiled.Run(inputs, outputs);
        var r = outputs[0].ToArray<float>();
        for (int i = 0; i < 60; i++) Assert.Equal(i + 0.5f, r[i]);
    }

    [Fact]
    public void WarmRunDoesNotAllocate()
    {
        // The decode loop of an LLM calls Run once per token: positional and name-keyed Run must not allocate.
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Golden("add.tflite"));
        using var compiled = CompiledModel.Create(env, model);
        var inputs = compiled.CreateInputBuffers();
        var outputs = compiled.CreateOutputBuffers();
        var sig = model.GetSignature(0);
        var inMap = new Dictionary<string, TensorBuffer>();
        var outMap = new Dictionary<string, TensorBuffer>();
        for (int i = 0; i < inputs.Length; i++) inMap[sig.InputNames[i]] = inputs[i];
        for (int i = 0; i < outputs.Length; i++) outMap[sig.OutputNames[i]] = outputs[i];
        for (int i = 0; i < 20; i++)
        {
            compiled.Run(inputs, outputs);
            compiled.Run(sig.Key, inMap, outMap);
        }
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 100; i++) compiled.Run(inputs, outputs);
        long positional = GC.GetAllocatedBytesForCurrentThread() - before;
        before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 100; i++) compiled.Run(sig.Key, inMap, outMap);
        long named = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.Equal((0L, 0L), (positional, named));
    }

    /// <summary>TensorBuffer::Duplicate / Get / Clear: duplicated handles share the memory, tensor type and event of
    /// the underlying buffer, which outlives every handle but the last.</summary>
    [Fact]
    public void DuplicatedTensorBuffersShareTheUnderlyingBuffer()
    {
        var type = new RankedTensorType(ElementType.Float32, new Layout([2, 3]));
        var original = TensorBuffer.CreateManaged(type);
        original.Write<float>([1, 2, 3, 4, 5, 6]);
        var dup = original.Duplicate();
        Assert.Same(original.Get(), dup.Get());
        Assert.Equal(original.Size, dup.Size);
        Assert.Equal(TensorBufferType.HostMemory, dup.BufferType);
        dup.AsSpan<float>()[0] = 42;
        Assert.Equal(42f, original.AsSpan<float>()[0]);
        using var other = TensorBuffer.CreateManaged(type);
        Assert.NotSame(original.Get(), other.Get());
        // The event belongs to the underlying buffer.
        using var env = Environment.Create();
        original.SetEvent(Event.CreateManaged(env, Event.EventType.Custom));
        Assert.True(dup.HasEvent);
        dup.ClearEvent();
        Assert.False(original.HasEvent);
        // Disposing one handle keeps the buffer alive for the other.
        original.Dispose();
        Assert.Equal([42f, 2, 3, 4, 5, 6], dup.ToArray<float>());
        var dup2 = dup.Duplicate();
        dup.Dispose();
        Assert.Throws<ObjectDisposedException>(() => dup.Duplicate());
        dup2.Clear();
        Assert.All(dup2.ToArray<float>(), v => Assert.Equal(0f, v));
        dup2.Dispose();
    }

    /// <summary>CompiledModel::GetSignatureKeys / GetSignatureInputNames / GetInputBufferRequirements(signature key,
    /// input name).</summary>
    [Fact]
    public void SignatureQueriesByKey()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Golden("e2e_cnn.tflite"));
        using var compiled = CompiledModel.Create(env, model);
        var keys = compiled.GetSignatureKeys();
        Assert.Equal(model.Signatures.Select(s => s.Key), keys);
        var sig = model.GetSignature(0);
        Assert.Equal(sig.InputNames, compiled.GetSignatureInputNames(keys[0]));
        Assert.Equal(sig.OutputNames, compiled.GetSignatureOutputNames(keys[0]));
        var req = compiled.GetInputBufferRequirements(keys[0], sig.InputNames[0]);
        Assert.Equal([TensorBufferType.HostMemory], req.SupportedTypes);
        Assert.Equal(compiled.GetInputTensorType(keys[0], sig.InputNames[0]).Bytes, req.BufferSize);
        Assert.Throws<LiteRtException>(() => compiled.GetSignatureInputNames("no_such_signature"));
        Assert.Throws<LiteRtException>(() => compiled.GetInputBufferRequirements(keys[0], "no_such_input"));
    }

    /// <summary>FlatBufferModel::VerifyAndBuildFromBuffer on caller-owned memory reads the model in place.</summary>
    [Fact]
    public unsafe void FlatBufferModelFromCallerOwnedBuffer()
    {
        byte[] bytes = File.ReadAllBytes(Golden("e2e_cnn.tflite"));
        fixed (byte* p = bytes)
        {
            using var m = LiteRT.Runtime.FlatBufferModel.VerifyAndBuildFromBuffer(p, bytes.Length);
            Assert.True(m.BasePointer == p);
            Assert.True(m.HasTfliteIdentifier);
            Assert.Equal(bytes.Length, m.Length);
            byte[] corrupt = (byte[])bytes.Clone();
            corrupt.AsSpan(4, 4).Clear();
            bool rejected = false;
            fixed (byte* q = corrupt)
            {
                try { LiteRT.Runtime.FlatBufferModel.VerifyAndBuildFromBuffer(q, corrupt.Length).Dispose(); }
                catch (InvalidDataException) { rejected = true; }
            }
            Assert.True(rejected);
        }
    }

    [Fact]
    public void RejectsWrongInputCount()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Golden("relu.tflite"));
        using var compiled = CompiledModel.Create(env, model);
        var outputs = compiled.CreateOutputBuffers();
        var ex = Assert.Throws<LiteRtException>(() => compiled.Run([], outputs));
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, ex.Status);
    }

    [Fact]
    public void RejectsUnavailableAccelerator()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Golden("relu.tflite"));
        Assert.Throws<LiteRtException>(() => CompiledModel.Create(env, model, HardwareAccelerator.Npu));
        Assert.True((env.SupportedAccelerators & HardwareAccelerator.Cpu) != 0);
    }

    private static unsafe byte* Ptr(TensorBuffer b) { fixed (byte* p = b.AsBytes()) return p; }

    [Fact]
    public unsafe void AlignedBuffersAreBoundZeroCopy()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Golden("add.tflite"));
        using var compiled = CompiledModel.Create(env, model);
        var inputs = compiled.CreateInputBuffers();
        var outputs = compiled.CreateOutputBuffers();
        int n = (int)(inputs[0].Size / 4);
        inputs[0].Write<float>(Enumerable.Range(0, n).Select(i => (float)i).ToArray());
        inputs[1].Write<float>(Enumerable.Repeat(2f, n).ToArray());
        compiled.Run(inputs, outputs);
        var runner = compiled.Interpreter.GetSignatureRunner(null)!;
        Assert.True(runner.OutputTensor(0).Data == Ptr(outputs[0]));
        Assert.True(runner.InputTensor(0).Data == Ptr(inputs[0]) || runner.InputTensor(1).Data == Ptr(inputs[0]));
        var r = outputs[0].ToArray<float>();
        for (int i = 0; i < n; i++) Assert.Equal(i + 2f, r[i]);
        // Writing the bound input buffer and re-running needs no copies and sees the new data.
        inputs[1].Write<float>(Enumerable.Repeat(-1f, n).ToArray());
        compiled.Run(inputs, outputs);
        r = outputs[0].ToArray<float>();
        for (int i = 0; i < n; i++) Assert.Equal(i - 1f, r[i]);
    }

    [Fact]
    public unsafe void SwitchingBetweenBoundAndUnalignedBuffers()
    {
        var io = Npz.Load(Golden("e2e_cnn.npz"));
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Golden("e2e_cnn.tflite"));
        using var compiled = CompiledModel.Create(env, model);
        var expected = io["output_0"].AsFloat();
        var aligned = (compiled.CreateInputBuffers(), compiled.CreateOutputBuffers());
        // Unaligned host memory (offset by 4 bytes) cannot be bound and goes through staging copies.
        var inType = compiled.GetInputTensorType(0, 0);
        var outType = compiled.GetOutputTensorType(0, 0);
        var inMem = new byte[inType.Bytes + 64];
        var outMem = new byte[outType.Bytes + 64];
        fixed (byte* ip = inMem)
        fixed (byte* op = outMem)
        {
            byte* ipu = ip + ((64 - (nint)ip % 64) % 64) + 4;
            byte* opu = op + ((64 - (nint)op % 64) % 64) + 4;
            using var inU = TensorBuffer.CreateFromHostMemory(inType, ipu, inType.Bytes);
            using var outU = TensorBuffer.CreateFromHostMemory(outType, opu, outType.Bytes);
            for (int round = 0; round < 3; round++)
            {
                aligned.Item1[0].Write<byte>(io["input_0"].Data);
                compiled.Run(aligned.Item1, aligned.Item2);
                AssertClose(expected, aligned.Item2[0].ToArray<float>());
                inU.Write<byte>(io["input_0"].Data);
                compiled.Run([inU], [outU]);
                AssertClose(expected, outU.ToArray<float>());
            }
        }
        // The previously bound buffers can be disposed; the model keeps working with new ones.
        foreach (var b in aligned.Item1.Concat(aligned.Item2)) b.Dispose();
        var fresh = (compiled.CreateInputBuffers(), compiled.CreateOutputBuffers());
        fresh.Item1[0].Write<byte>(io["input_0"].Data);
        compiled.Run(fresh.Item1, fresh.Item2);
        AssertClose(expected, fresh.Item2[0].ToArray<float>());
    }

    [Fact]
    public void ResizeAfterZeroCopyRun()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Golden("add.tflite"));
        using var compiled = CompiledModel.Create(env, model);
        foreach (var shape in new[] { new[] { 1, 2, 2, 2 }, [2, 3, 4, 5], [1, 1, 1, 3] })
        {
            compiled.ResizeInputTensorNonStrict(0, shape);
            compiled.ResizeInputTensorNonStrict(1, shape);
            var inputs = compiled.CreateInputBuffers();
            var outputs = compiled.CreateOutputBuffers();
            int n = shape.Aggregate(1, (a, b) => a * b);
            inputs[0].Write<float>(Enumerable.Range(0, n).Select(i => (float)i).ToArray());
            inputs[1].Write<float>(Enumerable.Repeat(0.25f, n).ToArray());
            compiled.Run(inputs, outputs);
            var r = outputs[0].ToArray<float>();
            Assert.Equal(n, r.Length);
            for (int i = 0; i < n; i++) Assert.Equal(i + 0.25f, r[i]);
            foreach (var b in inputs.Concat(outputs)) b.Dispose();
        }
    }

    private static void AssertClose(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int k = 0; k < expected.Length; k++) Assert.True(Math.Abs(expected[k] - actual[k]) < 1e-4, $"[{k}]: {expected[k]} vs {actual[k]}");
    }

    // Port of litert_tensor_buffer_requirements_test.cc.
    [Fact]
    public void TensorBufferRequirementsCreateAndJoin()
    {
        var r1 = TensorBufferRequirements.Create([TensorBufferType.HostMemory, TensorBufferType.Ahwb], 1000);
        Assert.Equal(2, r1.SupportedTypes.Count);
        Assert.Equal(TensorBufferType.Ahwb, r1.SupportedType(1));
        Assert.Equal(1000, r1.BufferSize);
        Assert.Equal(64, r1.Alignment);
        Assert.True(r1.Strides.IsEmpty);
        Assert.Throws<LiteRtException>(() => r1.SupportedType(2));
        Assert.Throws<LiteRtException>(() => TensorBufferRequirements.CreateWithAlignment([TensorBufferType.HostMemory], 8, 3));
        Assert.Throws<LiteRtException>(() => TensorBufferRequirements.Create([], 8));
        var r2 = TensorBufferRequirements.CreateWithAlignment([TensorBufferType.Ahwb, TensorBufferType.DmaBuf], 1500, 128);
        var j = TensorBufferRequirements.Join(r1, r2);
        Assert.Equal([TensorBufferType.Ahwb], j.SupportedTypes);
        Assert.Equal(1500, j.BufferSize);
        Assert.Equal(128, j.Alignment);
        var r3 = TensorBufferRequirements.Create([TensorBufferType.DmaBuf], 10);
        Assert.Throws<LiteRtException>(() => TensorBufferRequirements.Join(r1, r3));
        var r4 = TensorBufferRequirements.Create([TensorBufferType.HostMemory], 10, [4u, 1u]);
        Assert.Throws<LiteRtException>(() => TensorBufferRequirements.Join(r1, r4));
    }

    [Fact]
    public void CpuBufferRequirementsAreHostMemoryOfTensorSize()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Golden("add.tflite"));
        using var compiled = CompiledModel.Create(env, model);
        var inType = compiled.GetInputTensorType(0, 0);
        var req = compiled.GetInputBufferRequirements(0);
        Assert.Equal([TensorBufferType.HostMemory], req.SupportedTypes);
        Assert.Equal(inType.Bytes, req.BufferSize);
        Assert.Equal(64, req.Alignment);
        Assert.Equal(compiled.GetOutputTensorType(0, 0).Bytes, compiled.GetOutputBufferRequirements(0).BufferSize);
    }

    [Fact]
    public async Task RunWaitsOnEventsAndRunAsyncReportsOutputEvents()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Golden("add.tflite"));
        using var compiled = CompiledModel.Create(env, model);
        var inputs = compiled.CreateInputBuffers();
        var outputs = compiled.CreateOutputBuffers();
        // A producer signals the input's event from another thread; Run must wait for it.
        var ev = Event.CreateManaged(env, Event.EventType.Custom);
        Assert.False(ev.IsSignaled);
        inputs[0].SetEvent(ev);
        var producer = Task.Run(() => { Thread.Sleep(50); inputs[0].AsSpan<float>().Fill(2f); ev.Signal(); });
        inputs[1].AsSpan<float>().Fill(3f);
        Assert.False(compiled.RunAsync(inputs, outputs));
        await producer;
        Assert.True(ev.IsSignaled);
        Assert.All(outputs[0].ToArray<float>(), v => Assert.Equal(5f, v));
        var outEv = Event.CreateManaged(env, Event.EventType.Custom);
        outEv.Signal();
        outputs[0].SetEvent(outEv);
        Assert.True(compiled.RunAsync(inputs, outputs));
        compiled.Run(inputs, outputs); // waits on the (signalled) output event
        Assert.Throws<LiteRtException>(() => Event.CreateManaged(env, Event.EventType.OpenCl));
        var timeout = Event.CreateManaged(env, Event.EventType.Custom);
        Assert.Throws<LiteRtException>(() => timeout.Wait(10));
        timeout.Dispose();
        foreach (var b in inputs.Concat(outputs)) b.Dispose();
    }

    // Port of litert/cc/litert_custom_op_test.cc (MyCustomOpKernel: output = input0 + input1).
    private sealed class MyCustomOpKernel : CustomOpKernel
    {
        public int Runs, Destroyed;
        public override string OpName => "MyCustomOp";
        public override int OpVersion => 1;
        public override void Init(ReadOnlySpan<byte> initData) { }
        public override void GetOutputLayouts(IReadOnlyList<Layout> inputLayouts, Layout[] outputLayouts)
        {
            if (!(inputLayouts.Count == 2 && outputLayouts.Length == 1))
                throw new LiteRtException(LiteRtStatus.ErrorInvalidArgument, "Invalid number of arguments");
            outputLayouts[0] = inputLayouts[0];
        }
        public override void Run(IReadOnlyList<TensorBuffer> inputs, IReadOnlyList<TensorBuffer> outputs)
        {
            long n = outputs[0].TensorType.Layout.NumElements;
            var a = inputs[0].AsSpan<float>(); var b = inputs[1].AsSpan<float>(); var o = outputs[0].AsSpan<float>();
            for (int i = 0; i < n; i++) o[i] = a[i] + b[i];
            Runs++;
        }
        public override void Destroy() => Destroyed++;
    }

    [Theory]
    [InlineData("simple_model_custom_op.tflite", 2)]
    [InlineData("simple_model_custom_op_const_input.tflite", 1)]
    public void CustomOpKernelRuns(string file, int numInputs)
    {
        using var env = Environment.Create();
        var options = Options.Create();
        var kernel = new MyCustomOpKernel();
        options.AddCustomOpKernel(kernel);
        using (var model = Model.CreateFromFile(Path.Combine(AppContext.BaseDirectory, "testdata", file)))
        using (var compiled = CompiledModel.Create(env, model, options))
        {
            var inputs = compiled.CreateInputBuffers();
            var outputs = compiled.CreateOutputBuffers();
            Assert.Equal(numInputs, inputs.Length);
            inputs[0].Write<float>([1, 2]);
            if (numInputs == 2) inputs[1].Write<float>([10, 20]);
            compiled.Run(inputs, outputs);
            Assert.Equal([11f, 22f], outputs[0].ToArray<float>());
            inputs[0].Write<float>([3, 4]);
            compiled.Run(inputs, outputs);
            Assert.Equal([13f, 24f], outputs[0].ToArray<float>());
            Assert.Equal(2, kernel.Runs);
            foreach (var b in inputs.Concat(outputs)) b.Dispose();
        }
        Assert.Equal(1, kernel.Destroyed);
    }

    [Fact]
    public void CustomOpWithoutKernelFails()
    {
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Path.Combine(AppContext.BaseDirectory, "testdata", "simple_model_custom_op.tflite"));
        Assert.Throws<LiteRtException>(() => CompiledModel.Create(env, model));
    }

    /// <summary>The two examples in dotnet/README.md, verbatim apart from the model path and data.</summary>
    [Fact]
    public void ReadmeExamplesRun()
    {
        var io = Npz.Load(Golden("e2e_mlp.npz"));
        float[] expected = io["output_0"].AsFloat();
        ReadOnlySpan<float> myInput = io["input_0"].AsFloat();
        int outputSize = expected.Length;

        using var env = LiteRT.Environment.Create();
        using var model = Model.CreateFromFile(Golden("e2e_mlp.tflite"));
        var options = Options.Create();
        options.Cpu.NumThreads = 4;
        using var compiled = CompiledModel.Create(env, model, options);

        TensorBuffer[] inputs = compiled.CreateInputBuffers();
        TensorBuffer[] outputs = compiled.CreateOutputBuffers();
        inputs[0].Write<float>(myInput);
        compiled.Run(inputs, outputs);
        var result = new float[outputSize];
        outputs[0].Read<float>(result);
        foreach (var b in inputs) b.Dispose();
        foreach (var b in outputs) b.Dispose();
        for (int i = 0; i < outputSize; i++) Assert.True(MathF.Abs(result[i] - expected[i]) <= 1e-4f * MathF.Max(1, MathF.Abs(expected[i])));

        using var fb = LiteRT.Runtime.FlatBufferModel.BuildFromFile(Golden("e2e_mlp.tflite"));
        using var interpreter = new LiteRT.Runtime.InterpreterBuilder(fb, new LiteRT.Runtime.Kernels.BuiltinOpResolver()).SetNumThreads(4).Build();
        interpreter.AllocateTensors();
        myInput.CopyTo(interpreter.InputTensor(0).AsSpan<float>());
        interpreter.Invoke();
        var output = interpreter.OutputTensor(0).AsSpan<float>();
        for (int i = 0; i < outputSize; i++) Assert.True(MathF.Abs(output[i] - expected[i]) <= 1e-4f * MathF.Max(1, MathF.Abs(expected[i])));
    }

    private static string TestData(string rel) => Path.Combine(AppContext.BaseDirectory, "testdata", rel);

    /// <summary>
    /// e2e_cnn with every constant moved to an external weight file (tools/golden/externalize_weights.py): the
    /// weights are mapped and bound before allocation, so the outputs equal upstream's for the original model.
    /// </summary>
    [Fact]
    public void ExternalWeightsAreBound()
    {
        var io = Npz.Load(Golden("e2e_cnn.npz"));
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(TestData("external_weights/e2e_cnn_ext.tflite"));
        using var compiled = CompiledModel.Create(env, model);
        Assert.NotEmpty(compiled.Interpreter.PrimarySubgraph.ExternalTensorBufferIds);
        var inputs = compiled.CreateInputBuffers();
        var outputs = compiled.CreateOutputBuffers();
        inputs[0].Write<byte>(io["input_0"].Data);
        compiled.Run(inputs, outputs);
        var expected = io["output_0"].AsFloat();
        var actual = outputs[0].ToArray<float>();
        for (int k = 0; k < expected.Length; k++) Assert.True(Math.Abs(expected[k] - actual[k]) < 1e-4, $"[{k}]: {expected[k]} vs {actual[k]}");
        foreach (var b in inputs.Concat(outputs)) b.Dispose();
    }

    [Fact]
    public void MissingExternalWeightFileIsReported()
    {
        string dir = Directory.CreateTempSubdirectory("litert_ext").FullName;
        try
        {
            string path = Path.Combine(dir, "e2e_cnn_ext.tflite");
            File.Copy(TestData("external_weights/e2e_cnn_ext.tflite"), path);
            using var env = Environment.Create();
            using var model = Model.CreateFromFile(path);
            var e = Assert.Throws<LiteRtException>(() => CompiledModel.Create(env, model));
            Assert.Equal(LiteRtStatus.ErrorFileIO, e.Status);
        }
        finally { Directory.Delete(dir, true); }
    }
}
