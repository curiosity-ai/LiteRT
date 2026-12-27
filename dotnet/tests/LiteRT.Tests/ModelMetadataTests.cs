// Tests for the model metadata API: litert/cc/litert_model.h Model::Metadata, litert/c/litert_model_test.cc
// (GetMetadata, AddMetadataSuccess, AddMetadataGetMetadataOutsideOfScopeSuccess, AddMetadataExistingFails),
// litert/core/model/model_test.cc (GetMetadata, MetadataDNE), and model_load.cc's metadata unpacking against the
// golden tests/golden/metadata (tools/golden/make_metadata_golden.py: what the wheel's litert_model reports).
using System.Text;
using System.Text.Json;
using Xunit;

namespace LiteRT.Tests;

public sealed class ModelMetadataTests
{
    private static string Dir => Path.Combine(GoldenTests.GoldenDir, "metadata");

    public static IEnumerable<object[]> Cases()
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "metadata.json")));
        foreach (var p in doc.RootElement.EnumerateObject()) yield return [p.Name];
    }

    private static string Hex(ReadOnlySpan<byte> b) => Convert.ToHexStringLower(b);

    /// <summary>Keys (sorted like the Python API's metadata_keys) and values as upstream's LiteRtModelT holds them,
    /// or upstream's load error.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void MetadataMatchesUpstream(string name)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "metadata.json")));
        var want = doc.RootElement.GetProperty(name);
        string path = Path.Combine(Dir, name + ".tflite");
        foreach (bool fromBuffer in new[] { false, true })
        {
            if (want.TryGetProperty("status", out var status))
            {
                var e = Assert.Throws<LiteRtException>(() =>
                {
                    using var _ = fromBuffer ? Model.CreateFromBuffer(File.ReadAllBytes(path)) : Model.CreateFromFile(path);
                });
                Assert.Equal(status.GetString(), "kLiteRtStatus" + e.Status);
                continue;
            }
            using var model = fromBuffer ? Model.CreateFromBuffer(File.ReadAllBytes(path)) : Model.CreateFromFile(path);
            var keys = want.GetProperty("keys").EnumerateArray().Select(k => k.GetString()!).ToArray();
            Assert.Equal(keys, model.MetadataKeys);
            foreach (var key in keys)
            {
                string expected = want.GetProperty("values").GetProperty(key).GetString()!;
                Assert.Equal(expected, Hex(model.Metadata(key)));
                Assert.True(model.TryGetMetadata(key, out var v));
                Assert.Equal(expected, Hex(v));
            }
        }
    }

    [Fact]
    public void MissingKeyIsNotFound()
    {
        using var model = Model.CreateFromFile(Path.Combine(Dir, "metadata_entries.tflite"));
        var e = Assert.Throws<LiteRtException>(() => model.Metadata("FOO"));
        Assert.Equal(LiteRtStatus.ErrorNotFound, e.Status);
        Assert.Equal("Metadata key not found", e.Message);
        Assert.False(model.TryGetMetadata("FOO", out _));
        Assert.Throws<ArgumentNullException>(() => model.Metadata(null!));
    }

    /// <summary>The key goes to upstream as a C string, so it ends at its first NUL.</summary>
    [Fact]
    public void KeyEndsAtNul()
    {
        using var model = Model.CreateFromFile(Path.Combine(Dir, "metadata_entries.tflite"));
        Assert.Equal("6669727374", Hex(model.Metadata("dup\0ignored")));
        Assert.Equal("6e616d656c657373", Hex(model.Metadata("\0"))); // the nameless entry
    }

    /// <summary>LiteRtModelTest.AddMetadataSuccess / AddMetadataGetMetadataOutsideOfScopeSuccess / GetMetadata.</summary>
    [Fact]
    public void AddMetadataStoresACopy()
    {
        using var model = Model.CreateFromFile(Path.Combine(GoldenTests.GoldenDir, "q_batch_matmul_int8.tflite"));
        Assert.Empty(model.MetadataKeys);
        {
            byte[] data = Encoding.ASCII.GetBytes("DATA");
            model.AddMetadata("KEY", data);
            data[0] = (byte)'X';
        }
        Assert.Equal("DATA", Encoding.ASCII.GetString(model.Metadata("KEY")));
        Assert.Equal(["KEY"], model.MetadataKeys);
        model.AddMetadata("EMPTY", []);
        Assert.True(model.Metadata("EMPTY").IsEmpty);
        Assert.Equal(["EMPTY", "KEY"], model.MetadataKeys);
    }

    /// <summary>LiteRtModelTest.AddMetadataExistingFails, also for a key loaded from the flatbuffer.</summary>
    [Fact]
    public void AddMetadataExistingFails()
    {
        using var model = Model.CreateFromFile(Path.Combine(Dir, "metadata_entries.tflite"));
        model.AddMetadata("KEY", "DATA"u8);
        Assert.Equal(LiteRtStatus.ErrorAlreadyExists, Assert.Throws<LiteRtException>(() => model.AddMetadata("KEY", "DATA"u8)).Status);
        Assert.Equal(LiteRtStatus.ErrorAlreadyExists, Assert.Throws<LiteRtException>(() => model.AddMetadata("binary", "x"u8)).Status);
        Assert.Equal(256, model.Metadata("binary").Length);
    }
}
