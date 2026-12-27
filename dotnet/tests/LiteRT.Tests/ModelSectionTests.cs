// FlatBufferModel / Model built from a byte range of a larger file (the sections of a LiteRT-LM .litertlm file).
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using Xunit;

namespace LiteRT.Tests;

public class ModelSectionTests
{
    [Fact]
    public void ModelAtAnOffsetRunsLikeTheFile()
    {
        string src = Path.Combine(GoldenTests.GoldenDir, "add.tflite");
        var bytes = File.ReadAllBytes(src);
        string path = Path.Combine(Path.GetTempPath(), $"litert_section_{Guid.NewGuid():N}.bin");
        // 16 KiB of other data before the model and some after it, like a .litertlm section.
        var file = new byte[16384 + bytes.Length + 100];
        new Random(1).NextBytes(file);
        bytes.CopyTo(file, 16384);
        File.WriteAllBytes(path, file);
        try
        {
            using var whole = FlatBufferModel.BuildFromFile(src);
            using var section = FlatBufferModel.VerifyAndBuildFromFile(path, 16384, bytes.Length);
            using var a = new InterpreterBuilder(whole, new BuiltinOpResolver()).Build();
            using var b = new InterpreterBuilder(section, new BuiltinOpResolver()).Build();
            Assert.Equal(TfLiteStatus.Ok, a.AllocateTensors());
            Assert.Equal(TfLiteStatus.Ok, b.AllocateTensors());
            for (int i = 0; i < a.Inputs.Count; i++)
            {
                var x = a.InputTensor(i).AsSpan<float>();
                for (int k = 0; k < x.Length; k++) x[k] = k * 0.25f - i;
                x.CopyTo(b.InputTensor(i).AsSpan<float>());
            }
            Assert.Equal(TfLiteStatus.Ok, a.Invoke());
            Assert.Equal(TfLiteStatus.Ok, b.Invoke());
            Assert.Equal(a.OutputTensor(0).AsSpan<float>().ToArray(), b.OutputTensor(0).AsSpan<float>().ToArray());
            using var m = Model.CreateFromFile(path, 16384, bytes.Length);
            Assert.Equal(Path.GetDirectoryName(path), m.Directory);
            Assert.Throws<ArgumentOutOfRangeException>(() => FlatBufferModel.BuildFromFile(path, file.Length - 10, 100));
        }
        finally { File.Delete(path); }
    }
}
