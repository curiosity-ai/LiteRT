using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using Xunit;

namespace LiteRT.Tests;

/// <summary>FlatBuffer verifier: every golden model verifies; corrupted models are rejected or fail cleanly.</summary>
public class VerifierTests
{
    private static readonly string GoldenDir = Path.Combine(AppContext.BaseDirectory, "golden");

    public static IEnumerable<object[]> Models() =>
        Directory.GetFiles(GoldenDir, "*.tflite").Select(p => new object[] { Path.GetFileNameWithoutExtension(p) }).OrderBy(o => (string)o[0]);

    [Theory]
    [MemberData(nameof(Models))]
    public void GoldenModelsVerify(string name)
    {
        using var m = FlatBufferModel.BuildFromFile(Path.Combine(GoldenDir, name + ".tflite"));
        Assert.True(m.Verify(out var error), error);
    }

    [Fact]
    public void RejectsTruncatedAndWrongIdentifier()
    {
        var bytes = File.ReadAllBytes(Path.Combine(GoldenDir, "add.tflite"));
        Assert.Throws<InvalidDataException>(() => FlatBufferModel.VerifyAndBuildFromBuffer(bytes.AsSpan(0, bytes.Length / 2)));
        var wrongId = (byte[])bytes.Clone();
        wrongId[4] = (byte)'X';
        Assert.Throws<InvalidDataException>(() => FlatBufferModel.VerifyAndBuildFromBuffer(wrongId));
        Assert.Throws<InvalidDataException>(() => FlatBufferModel.VerifyAndBuildFromBuffer(new byte[4]));
    }

    /// <summary>
    /// Random corruption of the flatbuffer structure: either the verifier rejects the model, or the
    /// builder / runtime reports an error; nothing may crash or throw anything else.
    /// </summary>
    [Theory]
    [InlineData("add")]
    [InlineData("conv2d_same")]
    [InlineData("if_static")]
    [InlineData("q_e2e_cnn")]
    public void CorruptedModelsFailCleanly(string name)
    {
        var path = Path.Combine(GoldenDir, name + ".tflite");
        if (!File.Exists(path)) return;
        var original = File.ReadAllBytes(path);
        var rng = new Random(1234);
        int rejected = 0;
        for (int iter = 0; iter < 150; iter++)
        {
            var bytes = (byte[])original.Clone();
            int flips = 1 + rng.Next(4);
            for (int f = 0; f < flips; f++)
            {
                int pos = rng.Next(bytes.Length);
                bytes[pos] = (byte)rng.Next(256);
            }
            FlatBufferModel model;
            try
            {
                model = FlatBufferModel.VerifyAndBuildFromBuffer(bytes);
            }
            catch (InvalidDataException)
            {
                rejected++;
                continue;
            }
            using (model)
            {
                try
                {
                    using var interp = new InterpreterBuilder(model, new BuiltinOpResolver()).Build();
                    if (interp.AllocateTensors() == TfLiteStatus.Ok)
                    {
                        // Deterministic inputs (arena memory is uninitialized).
                        foreach (int i in interp.Inputs) ClearTensor(interp.Tensor(i));
                        interp.Invoke();
                    }
                }
                catch (TfLiteException) { }
                catch (InvalidDataException) { }
            }
        }
        Assert.True(rejected > 0);
    }

    private static unsafe void ClearTensor(TfLiteTensor t)
    {
        if (t.Data != null && t.Bytes > 0) System.Runtime.InteropServices.NativeMemory.Clear(t.Data, (nuint)t.Bytes);
    }
}
