// Ports of tflite/experimental/genai/kvcache_test.cc (SimpleCacheOpModel: odml.update_kv_cache) and
// external_kvcache_test.cc (ExternalKVSingleOpModel: odml.update_external_kv_cache, shared and ping-pong custom
// allocations), on the single-op models tools/golden/make_genai_kv_cache_golden.py writes to tests/golden/genai, and
// goldens of both ops recorded step by step with the ai-edge-litert wheel's builtin kernels and GenAIOpsRegisterer.
using System.Runtime.InteropServices;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using LiteRT.Runtime.Kernels.Ops;
using Xunit;

namespace LiteRT.Tests;

public sealed unsafe class GenAiKvCacheTests
{
    private static string Dir => Path.Combine(GoldenTests.GoldenDir, "genai");
    private const int kDefaultMaxNumCacheEntries = 2048;

    private static MutableOpResolver GenAIResolver()
    {
        var resolver = new BuiltinOpResolver();
        GenAIOps.Register(resolver);
        return resolver;
    }

    private sealed class Model : IDisposable
    {
        public readonly FlatBufferModel FlatBuffer;
        public readonly Interpreter Interpreter;

        public Model(string name, bool exact = false)
        {
            FlatBuffer = FlatBufferModel.BuildFromFile(Path.Combine(Dir, name + ".tflite"));
            Interpreter = new InterpreterBuilder(FlatBuffer, GenAIResolver()).Build();
            Interpreter.ApplyOptions(new InterpreterOptions { ExactRequantization = exact });
        }

        public void Dispose()
        {
            Interpreter.Dispose();
            FlatBuffer.Dispose();
        }
    }

    // ------------------------------------------------------------------ kvcache_test.cc

    /// <summary>SimpleCacheOpModel: position (int64 [2]), key / value [1, 2, 2, 3] -> full key / value caches.</summary>
    private sealed class SimpleCacheOpModel : IDisposable
    {
        private readonly Model _m = new("kv_cache_test");
        public Interpreter It => _m.Interpreter;

        public SimpleCacheOpModel() => Assert.Equal(TfLiteStatus.Ok, It.AllocateTensors());

        public void SetPosition(params long[] data) => data.CopyTo(It.InputTensor(0).AsSpan<long>());
        public void SetKey(float[] data) => data.CopyTo(It.InputTensor(1).AsSpan<float>());
        public void SetValue(float[] data) => data.CopyTo(It.InputTensor(2).AsSpan<float>());
        public void ResizePosition(params int[] dims) => Assert.Equal(TfLiteStatus.Ok, It.ResizeInputTensor(It.Inputs[0], dims));
        public void ResizeKey(params int[] dims) => Assert.Equal(TfLiteStatus.Ok, It.ResizeInputTensor(It.Inputs[1], dims));
        public void ResizeValue(params int[] dims) => Assert.Equal(TfLiteStatus.Ok, It.ResizeInputTensor(It.Inputs[2], dims));
        public float[] GetFullK() => It.OutputTensor(0).AsSpan<float>().ToArray();
        public float[] GetFullV() => It.OutputTensor(1).AsSpan<float>().ToArray();
        public TfLiteStatus ReAllocate() => It.AllocateTensors();
        public TfLiteStatus Invoke() => It.Invoke();
        public void Dispose() => _m.Dispose();
    }

    [Fact]
    public void SimpleCacheOp1BasicTest()
    {
        using var m = new SimpleCacheOpModel();
        m.SetPosition(0, 1);
        m.SetKey([1, 0, -6, 2, 4, 3, 1, 0, -6, 2, 4, 3]);
        m.SetValue([4, 2, -4, 2, 4, 2, 4, 2, -4, 2, 4, 2]);
        Assert.Equal(TfLiteStatus.Ok, m.Invoke());
        Assert.Equal(2 * 3 * kDefaultMaxNumCacheEntries, m.GetFullK().Length);
        Assert.Equal(2 * 3 * kDefaultMaxNumCacheEntries, m.GetFullV().Length);
        // The outputs are the first layer's block of the shared cache buffers (kTfLiteCustom).
        Assert.Equal(TfLiteAllocationType.Custom, m.It.OutputTensor(0).AllocationType);
        Assert.Equal([1, kDefaultMaxNumCacheEntries, 2, 3], m.It.OutputTensor(0).Dims);
    }

    [Fact]
    public void SimpleCacheOp2AddToCache()
    {
        using var m = new SimpleCacheOpModel();
        m.SetPosition(0, 1);
        float[] key = [1, 5, -6, 2, 4, 3, 8, 9, -8, 7, 2, 11];
        m.SetKey(key);
        float[] value = [2, 3, -4, 5, 6, 7, 1, 8, -12, 11, 14, 21];
        m.SetValue(value);
        const int keySize = 2 * 3;
        Assert.Equal(TfLiteStatus.Ok, m.Invoke());
        var fullk = m.GetFullK();
        var fullv = m.GetFullV();
        for (int i = 0; i < key.Length; ++i)
        {
            Assert.Equal(key[i], fullk[i]);
            Assert.Equal(value[i], fullv[i]);
        }
        for (int i = key.Length; i < fullk.Length; ++i)
        {
            Assert.Equal(0f, fullk[i]);
            Assert.Equal(0f, fullv[i]);
        }
        Assert.Equal(2 * 3 * kDefaultMaxNumCacheEntries, fullk.Length);
        Assert.Equal(2 * 3 * kDefaultMaxNumCacheEntries, fullv.Length);

        for (int i = 0; i < 510; i++)
        {
            int offset = 2 * i + 2;
            m.SetPosition(offset, offset + 1);
            Assert.Equal(TfLiteStatus.Ok, m.Invoke());
        }
        fullk = m.GetFullK();
        fullv = m.GetFullV();
        for (int i = 0; i < 1022 * keySize; ++i) Assert.NotEqual(0f, fullv[i]);
        for (int i = 1022 * keySize; i < fullk.Length; ++i) Assert.Equal(0f, fullv[i]);
    }

    [Fact]
    public void SimpleCacheOp2ShiftSlotsInCache()
    {
        using var m = new SimpleCacheOpModel();
        m.SetPosition(0, 1);
        float[] key = [1, 5, -6, 2, 4, 3, 2, 6, -7, 3, 5, 4];
        m.SetKey(key);
        float[] value = [4, 2, -4, 2, 4, 2, 9, 8, -9, 8, 9, 1];
        m.SetValue(value);
        Assert.Equal(TfLiteStatus.Ok, m.Invoke());
        var fullk = m.GetFullK();
        var fullv = m.GetFullV();
        for (int i = 0; i < key.Length; ++i)
        {
            Assert.Equal(key[i], fullk[i]);
            Assert.Equal(value[i], fullv[i]);
        }
        for (int i = key.Length; i < fullk.Length; ++i)
        {
            Assert.Equal(0f, fullk[i]);
            Assert.Equal(0f, fullv[i]);
        }

        // Now fill up the cache.
        for (int i = 0; i < 1023; i++)
        {
            Assert.Equal(TfLiteStatus.Ok, m.Invoke());
            int offset = 2 * i + 2;
            m.SetPosition(offset, offset + 1);
            Assert.Equal(TfLiteStatus.Ok, m.Invoke());
        }
        fullk = m.GetFullK();
        fullv = m.GetFullV();
        for (int i = 0; i < fullk.Length; ++i)
        {
            Assert.NotEqual(0f, fullk[i]);
            Assert.NotEqual(0f, fullv[i]);
        }
        for (int j = 0; j < 6; ++j)
        {
            int idxfull = fullk.Length - 6 + j;
            Assert.Equal(key[6 + j], fullk[idxfull]);
            Assert.Equal(value[6 + j], fullv[idxfull]);
        }

        float[] key2 = [1, 1, 1, 1, 1, 1, 7, 7, 7, 7, 7, 7];
        m.SetKey(key2);
        float[] value2 = [8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9];
        m.SetValue(value2);
        m.SetPosition(2048, 2049);
        Assert.Equal(TfLiteStatus.Ok, m.Invoke());
        fullk = m.GetFullK();
        fullv = m.GetFullV();
        for (int j = 0; j < 12; ++j)
        {
            int idxfull = fullk.Length - 12 + j;
            Assert.Equal(key2[j], fullk[idxfull]);
            Assert.Equal(value2[j], fullv[idxfull]);
        }

        // Resize to a single entry. Add to a full cache and verify the cached contents.
        m.ResizeKey(1, 1, 2, 3);
        m.ResizeValue(1, 1, 2, 3);
        m.ResizePosition(1);
        Assert.Equal(TfLiteStatus.Ok, m.ReAllocate());
        float[] key3 = [4, 4, 4, 4, 4, 4];
        m.SetKey(key3);
        float[] value3 = [2, 2, 2, 2, 2, 2];
        m.SetValue(value3);
        m.SetPosition(2050);
        Assert.Equal(TfLiteStatus.Ok, m.Invoke());
        fullk = m.GetFullK();
        fullv = m.GetFullV();
        for (int j = 0; j < 6; ++j)
        {
            int idxfull = fullk.Length - 6 + j;
            Assert.Equal(key3[j], fullk[idxfull]);
            Assert.Equal(value3[j], fullv[idxfull]);
        }
        // Verify that other cache entries got shifted up 1.
        for (int j = 0; j < 6; ++j)
        {
            int idxfull = fullk.Length - 12 + j;
            Assert.Equal(key2[6 + j], fullk[idxfull]);
            Assert.Equal(value2[6 + j], fullv[idxfull]);
        }

        m.SetKey(key3);
        m.SetValue(value3);
        m.SetPosition(0);
        Assert.Equal(TfLiteStatus.Error, m.Invoke());
    }

    /// <summary>Port note: where upstream would write past the layer's block (a jump of more than kv_cache_max slots
    /// past the cache's span), the port fails.</summary>
    [Fact]
    public void JumpPastTheCacheFails()
    {
        using var m = new SimpleCacheOpModel();
        m.SetPosition(0, 1);
        Assert.Equal(TfLiteStatus.Ok, m.Invoke());
        // Span [0, 2047]: a write at 4096 shifts the span by 2048 without moving data and lands at slot 2048.
        m.SetPosition(4096, 4097);
        Assert.Equal(TfLiteStatus.Error, m.Invoke());
    }

    /// <summary>Upstream's builtin resolver has no kernel for the KV-cache ops (GenAIOpsRegisterer adds them).</summary>
    [Fact]
    public void BuiltinResolverDoesNotRegisterTheKvCacheOps()
    {
        var builtin = new BuiltinOpResolver();
        Assert.Null(builtin.FindOp(KvCacheKernel.CustomName, 1));
        Assert.Null(builtin.FindOp(ExternalKvCacheKernel.CustomName, 1));
        var genai = GenAIResolver();
        Assert.NotNull(genai.FindOp(KvCacheKernel.CustomName, 1));
        Assert.NotNull(genai.FindOp(ExternalKvCacheKernel.CustomName, 1));
        Assert.NotNull(genai.FindOp(OdmlSdpaCustomKernel.CustomName, 1));
        using var fb = FlatBufferModel.BuildFromFile(Path.Combine(Dir, "kv_cache_test.tflite"));
        using var it = new InterpreterBuilder(fb, builtin).Build();
        Assert.NotEqual(TfLiteStatus.Ok, it.AllocateTensors());
    }

    // ------------------------------------------------------------------ external_kvcache_test.cc

    public enum TestType { SharedKV, PingPongKV }

    /// <summary>ExternalKVSingleOpModel: the caches are custom allocations, one buffer per cache for input and output
    /// (kSharedKV) or two alternating ones (kPingPongKV).</summary>
    private sealed class ExternalKVSingleOpModel : IDisposable
    {
        private readonly Model _m;
        private readonly TestType _testType;
        private readonly float*[] _caches = new float*[4]; // k1, v1, k2, v2
        private readonly long _cacheBytes;
        private bool _kvFlop = true;
        private Interpreter It => _m.Interpreter;

        public ExternalKVSingleOpModel(string name, TestType testType)
        {
            _m = new Model(name);
            _testType = testType;
            _cacheBytes = It.InputTensor(0).Bytes;
            for (int i = 0; i < _caches.Length; i++)
            {
                _caches[i] = (float*)NativeMemory.AlignedAlloc((nuint)_cacheBytes, TfLiteConstants.DefaultTensorAlignment);
                NativeMemory.Clear(_caches[i], (nuint)_cacheBytes);
            }
        }

        public TfLiteStatus Run(int[] position, float[] kSlice, float[] vSlice)
        {
            var s = _testType == TestType.SharedKV ? SharedBufferPrepare() : PingPongBufferPrepare();
            if (s != TfLiteStatus.Ok) return s;
            position.CopyTo(It.InputTensor(2).AsSpan<int>());
            kSlice.CopyTo(It.InputTensor(3).AsSpan<float>());
            vSlice.CopyTo(It.InputTensor(4).AsSpan<float>());
            return It.Invoke();
        }

        public float[] GetKCache() => It.OutputTensor(0).AsSpan<float>().ToArray();
        public float[] GetVCache() => It.OutputTensor(1).AsSpan<float>().ToArray();

        private TfLiteStatus SharedBufferPrepare()
        {
            Set(_caches[0], It.Inputs[0]);
            Set(_caches[1], It.Inputs[1]);
            Set(_caches[0], It.Outputs[0]);
            Set(_caches[1], It.Outputs[1]);
            return It.AllocateTensors();
        }

        private TfLiteStatus PingPongBufferPrepare()
        {
            // The ping-pong buffer is useful where source and destination buffers cannot be the same (e.g. GPU).
            int input = _kvFlop ? 0 : 2, output = _kvFlop ? 2 : 0;
            _kvFlop = !_kvFlop;
            Set(_caches[input], It.Inputs[0]);
            Set(_caches[input + 1], It.Inputs[1]);
            Set(_caches[output], It.Outputs[0]);
            Set(_caches[output + 1], It.Outputs[1]);
            return It.AllocateTensors();
        }

        private void Set(float* cache, int tensorIndex) =>
            Assert.Equal(TfLiteStatus.Ok, It.PrimarySubgraph.SetCustomAllocationForTensor(tensorIndex, (byte*)cache, _cacheBytes));

        public void Dispose()
        {
            _m.Dispose();
            foreach (var c in _caches) NativeMemory.AlignedFree(c);
        }
    }

    [Theory]
    [InlineData(TestType.SharedKV)]
    [InlineData(TestType.PingPongKV)]
    public void EKVCacheSingleSliceUpdateTest(TestType type)
    {
        using var m = new ExternalKVSingleOpModel("external_kv_cache_test_1", type);
        Assert.Equal(TfLiteStatus.Ok, m.Run([0], [10, 11, 12, 13], [20, 21, 22, 23]));
        Assert.Equal([10, 11, 12, 13, 0, 0, 0, 0, 0, 0, 0, 0], m.GetKCache());
        Assert.Equal([20, 21, 22, 23, 0, 0, 0, 0, 0, 0, 0, 0], m.GetVCache());

        Assert.Equal(TfLiteStatus.Ok, m.Run([2], [50, 51, 52, 53], [60, 61, 62, 63]));
        Assert.Equal([10, 11, 12, 13, 0, 0, 0, 0, 50, 51, 52, 53], m.GetKCache());
        Assert.Equal([20, 21, 22, 23, 0, 0, 0, 0, 60, 61, 62, 63], m.GetVCache());

        Assert.Equal(TfLiteStatus.Ok, m.Run([1], [70, 71, 72, 73], [80, 81, 82, 83]));
        Assert.Equal([10, 11, 12, 13, 70, 71, 72, 73, 50, 51, 52, 53], m.GetKCache());
        Assert.Equal([20, 21, 22, 23, 80, 81, 82, 83, 60, 61, 62, 63], m.GetVCache());

        Assert.Equal(TfLiteStatus.Ok, m.Run([1], [1, 2, 3, 4], [1, 2, 3, 4]));
        Assert.Equal([10, 11, 12, 13, 1, 2, 3, 4, 50, 51, 52, 53], m.GetKCache());
        Assert.Equal([20, 21, 22, 23, 1, 2, 3, 4, 60, 61, 62, 63], m.GetVCache());
    }

    [Theory]
    [InlineData(TestType.SharedKV)]
    [InlineData(TestType.PingPongKV)]
    public void EKVCacheMultipleSliceUpdateTest(TestType type)
    {
        using var m = new ExternalKVSingleOpModel("external_kv_cache_test_2", type);
        Assert.Equal(TfLiteStatus.Ok, m.Run([0, 1], [1, 1, 1, 1, 2, 2, 2, 2], [5, 5, 5, 5, 6, 6, 6, 6]));
        Assert.Equal([1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0], m.GetKCache());
        Assert.Equal([5, 5, 5, 5, 6, 6, 6, 6, 0, 0, 0, 0], m.GetVCache());

        Assert.Equal(TfLiteStatus.Ok, m.Run([1, 2], [10, 10, 10, 10, 11, 11, 11, 11], [20, 20, 20, 20, 21, 21, 21, 21]));
        Assert.Equal([1, 1, 1, 1, 10, 10, 10, 10, 11, 11, 11, 11], m.GetKCache());
        Assert.Equal([5, 5, 5, 5, 20, 20, 20, 20, 21, 21, 21, 21], m.GetVCache());
    }

    [Theory]
    [InlineData(TestType.SharedKV)]
    [InlineData(TestType.PingPongKV)]
    public void EKVCacheFailsOnOutOfBoundPosition(TestType type)
    {
        using var m = new ExternalKVSingleOpModel("external_kv_cache_test_1", type);
        Assert.Equal(TfLiteStatus.Error, m.Run([3], [1, 2, 3, 4], [1, 2, 3, 4]));
    }

    // ------------------------------------------------------------------ goldens (the wheel's GenAIOpsRegisterer)

    /// <summary>Runs a golden's steps like make_genai_kv_cache_golden.py (resizes, inputs, invoke) and compares every
    /// output bit for bit, and the failing steps' status, in the default and the exact mode.</summary>
    [Theory]
    [InlineData("kv_cache_two_layers")]
    [InlineData("kv_cache_defaults")]
    [InlineData("kv_cache_layer2")]
    [InlineData("external_kv_cache")]
    public void MatchesUpstreamStepByStep(string name)
    {
        var io = Npz.Load(Path.Combine(Dir, name + ".npz"));
        foreach (bool exact in new[] { false, true })
        {
            using var m = new Model(name, exact);
            var it = m.Interpreter;
            Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
            for (int s = 0; io.ContainsKey($"step{s}_ok"); s++)
            {
                bool resized = false;
                for (int i = 0; i < it.Inputs.Count; i++)
                    if (io.TryGetValue($"step{s}_shape_{i}", out var shape))
                    {
                        Assert.Equal(TfLiteStatus.Ok, it.ResizeInputTensor(it.Inputs[i], shape.Cast<int>()));
                        resized = true;
                    }
                if (resized) Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
                for (int i = 0; i < it.Inputs.Count; i++) io[$"step{s}_input_{i}"].Data.CopyTo(it.InputTensor(i).AsBytes());
                bool ok = io[$"step{s}_ok"].Cast<int>()[0] == 1;
                Assert.Equal(ok ? TfLiteStatus.Ok : TfLiteStatus.Error, it.Invoke());
                if (!ok) continue;
                for (int o = 0; o < it.Outputs.Count; o++)
                {
                    var expected = io[$"step{s}_output_{o}"];
                    Assert.Equal(expected.Shape, it.OutputTensor(o).Dims);
                    Assert.True(expected.Data.AsSpan().SequenceEqual(it.OutputTensor(o).AsBytes()), $"{name} step {s} output {o}");
                }
            }
        }
    }
}
