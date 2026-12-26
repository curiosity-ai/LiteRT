// Port of weight_loader/external_weight_loader_litert_test.cc (CPU host access: LoadsWeightsFromFilesystemPath,
// LoadsWeightsFromScopedFile, LoadsWeightsFromMemory, NoExternalWeightsIsNoOp, the scoped / in-memory range checks)
// and litert/cc/litert_options_test.cc (SetExternalWeightScopedFileStoresMetadata), run through CompiledModel on
// e2e_cnn with its constants in an external weight group (tools/golden/externalize_weights.py).
// Port notes: the port's weight loader is internal to CompiledModel, so the cases check the bound tensors and the
// model's outputs instead of WeightAccess host buffers; the GPU / Metal / Windows-view / mmap-mode cases have no
// counterpart (CPU host mappings only).
using Xunit;

namespace LiteRT.Tests;

public sealed class ExternalWeightLoaderTests : IDisposable
{
    private const string GroupName = "e2e_cnn_ext.tflite.weights";
    private readonly string _dir = Directory.CreateTempSubdirectory("litert_ext_weights").FullName;

    public void Dispose() => Directory.Delete(_dir, true);

    private static string TestData(string rel) => Path.Combine(AppContext.BaseDirectory, "testdata", rel);

    private static byte[] Weights => File.ReadAllBytes(TestData("external_weights/e2e_cnn_ext.tflite.weights"));

    /// <summary>The model alone in a temporary directory, so its group's file path does not resolve.</summary>
    private string ModelWithoutWeightsFile()
    {
        string path = Path.Combine(_dir, "e2e_cnn_ext.tflite");
        File.Copy(TestData("external_weights/e2e_cnn_ext.tflite"), path, overwrite: true);
        return path;
    }

    /// <summary>Runs the model and checks it against e2e_cnn's upstream outputs.</summary>
    private static void RunAndCheck(Model model, Options options, bool external = true)
    {
        var io = Npz.Load(Path.Combine(GoldenTests.GoldenDir, "e2e_cnn.npz"));
        using var env = Environment.Create();
        using var compiled = CompiledModel.Create(env, model, options);
        Assert.Equal(external, compiled.Interpreter.PrimarySubgraph.ExternalTensorBufferIds.Count > 0);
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
    public void LoadsWeightsFromFilesystemPath()
    {
        using var model = Model.CreateFromFile(TestData("external_weights/e2e_cnn_ext.tflite"));
        RunAndCheck(model, Options.Create());
    }

    [Fact]
    public void LoadsWeightsFromScopedFile()
    {
        // The group's bytes inside a larger file, at an unaligned offset.
        var weights = Weights;
        string scoped = Path.Combine(_dir, "scoped.bin");
        var bytes = new byte[100 + weights.Length + 37];
        Random.Shared.NextBytes(bytes);
        weights.CopyTo(bytes, 100);
        File.WriteAllBytes(scoped, bytes);
        using var model = Model.CreateFromFile(ModelWithoutWeightsFile());
        var options = Options.Create();
        using (var handle = File.OpenHandle(scoped))
        {
            options.SetExternalWeightScopedFile(handle, new Dictionary<string, ScopedWeightSection>
            {
                [GroupName] = new(100, (ulong)weights.Length),
                ["unused.group"] = new(0, 4),
            });
            RunAndCheck(model, options);
        }
    }

    [Fact]
    public void ScopedFileMappingsOutliveTheHandle()
    {
        var weights = Weights;
        string scoped = Path.Combine(_dir, "scoped.bin");
        File.WriteAllBytes(scoped, weights);
        using var model = Model.CreateFromFile(ModelWithoutWeightsFile());
        var options = Options.Create();
        var io = Npz.Load(Path.Combine(GoldenTests.GoldenDir, "e2e_cnn.npz"));
        using var env = Environment.Create();
        CompiledModel compiled;
        using (var handle = File.OpenHandle(scoped))
        {
            options.SetExternalWeightScopedFile(handle, new Dictionary<string, ScopedWeightSection> { [GroupName] = new(0, (ulong)weights.Length) });
            compiled = CompiledModel.Create(env, model, options);
        }
        using (compiled)
        {
            var inputs = compiled.CreateInputBuffers();
            var outputs = compiled.CreateOutputBuffers();
            inputs[0].Write<byte>(io["input_0"].Data);
            compiled.Run(inputs, outputs);
            var expected = io["output_0"].AsFloat();
            var actual = outputs[0].ToArray<float>();
            for (int k = 0; k < expected.Length; k++) Assert.True(Math.Abs(expected[k] - actual[k]) < 1e-4);
            foreach (var b in inputs.Concat(outputs)) b.Dispose();
        }
    }

    [Fact]
    public void LoadsWeightsFromMemory()
    {
        using var model = Model.CreateFromFile(ModelWithoutWeightsFile());
        var options = Options.Create();
        options.SetWeightInMemoryMap(new Dictionary<string, ReadOnlyMemory<byte>> { [GroupName] = Weights });
        RunAndCheck(model, options);
    }

    /// <summary>ResolveWeightSource looks at the in-memory map before the scoped file and the file path.</summary>
    [Fact]
    public void InMemoryWeightsTakePrecedence()
    {
        var weights = Weights;
        string scoped = Path.Combine(_dir, "scoped.bin");
        File.WriteAllBytes(scoped, new byte[weights.Length]);
        // The model next to its (zeroed) weights file: neither it nor the zeroed scoped file is used.
        using var model = Model.CreateFromFile(ModelWithoutWeightsFile());
        File.WriteAllBytes(Path.Combine(_dir, GroupName), new byte[weights.Length]);
        var options = Options.Create();
        using var handle = File.OpenHandle(scoped);
        options.SetExternalWeightScopedFile(handle, new Dictionary<string, ScopedWeightSection> { [GroupName] = new(0, (ulong)weights.Length) });
        options.SetWeightInMemoryMap(new Dictionary<string, ReadOnlyMemory<byte>> { [GroupName] = weights });
        RunAndCheck(model, options);
    }

    /// <summary>The scoped file's section comes before the group's file path.</summary>
    [Fact]
    public void ScopedFileTakesPrecedenceOverFilePath()
    {
        var weights = Weights;
        string scoped = Path.Combine(_dir, "scoped.bin");
        File.WriteAllBytes(scoped, weights);
        using var model = Model.CreateFromFile(ModelWithoutWeightsFile());
        File.WriteAllBytes(Path.Combine(_dir, GroupName), new byte[weights.Length]);
        var options = Options.Create();
        using var handle = File.OpenHandle(scoped);
        options.SetExternalWeightScopedFile(handle, new Dictionary<string, ScopedWeightSection> { [GroupName] = new(0, (ulong)weights.Length) });
        RunAndCheck(model, options);
    }

    [Fact]
    public void RejectsScopedSectionPastFileEnd()
    {
        var weights = Weights;
        string scoped = Path.Combine(_dir, "scoped.bin");
        File.WriteAllBytes(scoped, weights);
        using var model = Model.CreateFromFile(ModelWithoutWeightsFile());
        var options = Options.Create();
        using var handle = File.OpenHandle(scoped);
        options.SetExternalWeightScopedFile(handle, new Dictionary<string, ScopedWeightSection> { [GroupName] = new(8, (ulong)weights.Length) });
        using var env = Environment.Create();
        var e = Assert.Throws<LiteRtException>(() => CompiledModel.Create(env, model, options));
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, e.Status);
        Assert.Equal("Scoped weight section exceeds file size", e.Message);
    }

    [Fact]
    public void RejectsSliceOutsideScopedSection()
    {
        var weights = Weights;
        string scoped = Path.Combine(_dir, "scoped.bin");
        File.WriteAllBytes(scoped, weights);
        using var model = Model.CreateFromFile(ModelWithoutWeightsFile());
        var options = Options.Create();
        using var handle = File.OpenHandle(scoped);
        options.SetExternalWeightScopedFile(handle, new Dictionary<string, ScopedWeightSection> { [GroupName] = new(0, (ulong)weights.Length / 2) });
        using var env = Environment.Create();
        var e = Assert.Throws<LiteRtException>(() => CompiledModel.Create(env, model, options));
        Assert.Equal(LiteRtStatus.ErrorInvalidArgument, e.Status);
        Assert.StartsWith("External weight", e.Message);
    }

    [Fact]
    public void RejectsSliceOutsideHostMemoryGroup()
    {
        using var model = Model.CreateFromFile(ModelWithoutWeightsFile());
        var options = Options.Create();
        options.SetWeightInMemoryMap(new Dictionary<string, ReadOnlyMemory<byte>> { [GroupName] = Weights.AsMemory(0, Weights.Length / 2) });
        using var env = Environment.Create();
        var e = Assert.Throws<LiteRtException>(() => CompiledModel.Create(env, model, options));
        Assert.Equal(LiteRtStatus.ErrorIndexOOB, e.Status);
        Assert.Equal("Weight slice out of range for host memory group", e.Message);
    }

    [Fact]
    public void MissingGroupFileIsReported()
    {
        using var model = Model.CreateFromFile(ModelWithoutWeightsFile());
        var options = Options.Create();
        options.SetWeightInMemoryMap(new Dictionary<string, ReadOnlyMemory<byte>> { ["other.group"] = Weights });
        using var env = Environment.Create();
        var e = Assert.Throws<LiteRtException>(() => CompiledModel.Create(env, model, options));
        Assert.Equal(LiteRtStatus.ErrorFileIO, e.Status);
    }

    [Fact]
    public void NoExternalWeightsIsNoOp()
    {
        using var model = Model.CreateFromFile(Path.Combine(GoldenTests.GoldenDir, "e2e_cnn.tflite"));
        Assert.Null(ExternalWeightLoader.Create(model, Options.Create()));
        var options = Options.Create();
        options.SetWeightInMemoryMap(new Dictionary<string, ReadOnlyMemory<byte>> { [GroupName] = Weights });
        RunAndCheck(model, options, external: false);
    }

    [Fact]
    public void SetExternalWeightScopedFileStoresMetadata()
    {
        string path = Path.Combine(_dir, "scoped_weights.bin");
        File.WriteAllBytes(path, Enumerable.Repeat((byte)1, 16).ToArray());
        using var handle = File.OpenHandle(path);
        var options = Options.Create();
        options.SetExternalWeightScopedFile(handle, new Dictionary<string, ScopedWeightSection> { ["weights.group"] = new(4, 8) });
        Assert.NotNull(options.ScopedWeightSource);
        Assert.False(options.ScopedWeightSource!.File.IsInvalid);
        Assert.Equal(new ScopedWeightSection(4, 8), options.ScopedWeightSource.Sections["weights.group"]);
    }

    [Fact]
    public void SetExternalWeightScopedFileValidatesArguments()
    {
        string path = Path.Combine(_dir, "scoped_weights.bin");
        File.WriteAllBytes(path, new byte[16]);
        var options = Options.Create();
        using (var handle = File.OpenHandle(path))
        {
            var e = Assert.Throws<LiteRtException>(() => options.SetExternalWeightScopedFile(handle, new Dictionary<string, ScopedWeightSection>()));
            Assert.Equal("At least one external buffer group must be provided", e.Message);
            e = Assert.Throws<LiteRtException>(() => options.SetExternalWeightScopedFile(handle, new Dictionary<string, ScopedWeightSection> { ["g"] = new(4, 0) }));
            Assert.Equal("Section length must be positive for group g", e.Message);
            Assert.Equal(LiteRtStatus.ErrorInvalidArgument, e.Status);
        }
        var closed = File.OpenHandle(path);
        closed.Dispose();
        var e2 = Assert.Throws<LiteRtException>(() => options.SetExternalWeightScopedFile(closed, new Dictionary<string, ScopedWeightSection> { ["g"] = new(0, 4) }));
        Assert.Equal("Scoped file handle must be valid", e2.Message);
        Assert.Null(options.ScopedWeightSource);
    }
}
