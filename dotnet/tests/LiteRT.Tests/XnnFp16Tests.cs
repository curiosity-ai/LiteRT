// XNNPACK's FORCE_FP16 flag (TFLITE_XNNPACK_DELEGATE_FLAG_FORCE_FP16) in the default mode (XnnFp16Plan, XnnF16Ops,
// XnnF16Native). Goldens golden/xnn_fp16/* (tools/golden/make_xnn_fp16_golden.py): the wheel's CompiledModel with
// QS8 | QU8 | FORCE_FP16, recorded per f16 tier (output_xnnpack_fp16_<tier>_<i>; the lower tiers through
// tools/golden/xnn_arch_mask.gdb, which restricts the wheel's XNNPACK to a subset of this CPU's features).
using System.Runtime.Intrinsics.X86;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;
using LiteRT.Runtime.Kernels.Internal.Optimized;
using Xunit;

namespace LiteRT.Tests;

public sealed class XnnFp16Tests
{
    private const XnnPackFlags Fp16Flags = XnnPackFlags.Default | XnnPackFlags.ForceFp16;
    private static string Dir => Path.Combine(GoldenTests.GoldenDir, "xnn_fp16");

    /// <summary>Cases the wheel's CompiledModel refuses with FORCE_FP16 (*_refused, batch_matmul_const_rhs) or the port
    /// does (*_port_refused) have no FORCE_FP16 recordings.</summary>
    private static bool Refused(string n) => n == "batch_matmul_const_rhs" || n.EndsWith("_refused", StringComparison.Ordinal) ||
                                             n == "reduced_precision";

    public static IEnumerable<object[]> Cases() =>
        Directory.GetFiles(Path.Combine(GoldenTests.GoldenDir, "xnn_fp16"), "*.tflite").Select(f => Path.GetFileNameWithoutExtension(f))
            .Where(n => !Refused(n)).Order().Select(n => new object[] { n });

    public static IEnumerable<object[]> RefusedCases() =>
        Directory.GetFiles(Path.Combine(GoldenTests.GoldenDir, "xnn_fp16"), "*.tflite").Select(f => Path.GetFileNameWithoutExtension(f))
            .Where(n => Refused(n) && n != "reduced_precision").Order().Select(n => new object[] { n });

    /// <summary>The flags a case was recorded with besides QS8 | QU8 (| FORCE_FP16).</summary>
    private static XnnPackFlags ExtraFlags(Dictionary<string, NpyArray> io) =>
        io.TryGetValue("xnn_flags_extra", out var e) ? (XnnPackFlags)BitConverter.ToInt32(e.Data, 0) : XnnPackFlags.None;

    /// <summary>The golden array suffix of an f16 tier on this SIMD tier.</summary>
    private static string? TierKey(XnnF16Tier tier) => tier switch
    {
        XnnF16Tier.AmxFp16 => "amx",
        XnnF16Tier.Avx512Fp16 => "avx512fp16",
        XnnF16Tier.Avx512Skx => "avx512skx",
        XnnF16Tier.Avx2 => "avx2",
        XnnF16Tier.NoF16C => Avx.IsSupported ? "avx" : "sse",
        XnnF16Tier.Arm64Fp16 => "arm64",
        _ => null,
    };

    /// <summary>This machine's tier and the lower ones its CPU also runs within the same SIMD tier.</summary>
    public static IEnumerable<object[]> Tiers()
    {
        var t = XnnF16Native.DefaultTier;
        if (t == XnnF16Tier.None) yield break;
        yield return [t];
        if (t == XnnF16Tier.Arm64Fp16) yield break;
        if (t >= XnnF16Tier.AmxFp16) yield return [XnnF16Tier.Avx512Fp16];
        if (t >= XnnF16Tier.Avx512Fp16) yield return [XnnF16Tier.Avx512Skx];
    }

    /// <summary>(case, tier, threads); one placeholder row where FORCE_FP16 is refused (Arm64: xUnit needs a row).</summary>
    public static IEnumerable<object[]> CaseTiers()
    {
        var rows = (from c in Cases() from t in Tiers() from threads in new[] { 1, 4 } select new object[] { c[0], t[0], threads }).ToList();
        return rows.Count > 0 ? rows : [["-", XnnF16Tier.None, 1]];
    }

    internal static byte[][] Run(string name, XnnPackFlags? flags, int threads, out Interpreter? interp, bool keep = false)
    {
        var io = Npz.Load(Path.Combine(Dir, name + ".npz"));
        var model = FlatBufferModel.BuildFromFile(Path.Combine(Dir, name + ".tflite"));
        var it = new InterpreterBuilder(model, new BuiltinOpResolver(), new DefaultErrorReporter(),
            new InterpreterOptions { ExactRequantization = false, XnnPackFlags = flags }).SetNumThreads(threads).Build();
        Assert.Equal(TfLiteStatus.Ok, it.AllocateTensors());
        for (int i = 0; i < it.Inputs.Count; i++) io[$"input_{i}"].Data.CopyTo(it.InputTensor(i).AsBytes());
        Assert.Equal(TfLiteStatus.Ok, it.Invoke());
        var outs = Enumerable.Range(0, it.Outputs.Count).Select(o => it.OutputTensor(o).AsBytes().ToArray()).ToArray();
        interp = keep ? it : null;
        if (!keep) { it.Dispose(); model.Dispose(); }
        return outs;
    }

    private static int Differences(byte[] a, byte[] b)
    {
        var x = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(a);
        var y = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(b);
        int d = 0;
        for (int i = 0; i < x.Length; i++) if (x[i] != y[i]) d++;
        return d;
    }

    /// <summary>Every output bit for bit equal to the wheel's FORCE_FP16 output on the tier.</summary>
    [Theory]
    [MemberData(nameof(CaseTiers))]
    public void MatchesTheWheel(string name, XnnF16Tier tier, int threads)
    {
        if (tier == XnnF16Tier.None) return;
        var io = Npz.Load(Path.Combine(Dir, name + ".npz"));
        string key = TierKey(tier)!;
        Assert.True(io.ContainsKey($"output_xnnpack_fp16_{key}_0"), $"no {key} recording");
        XnnF16Native.TierOverride = tier;
        byte[][] got;
        try { got = Run(name, Fp16Flags | ExtraFlags(io), threads, out _); }
        finally { XnnF16Native.TierOverride = null; }
        var bad = new List<string>();
        for (int o = 0; o < got.Length; o++)
        {
            var want = io[$"output_xnnpack_fp16_{key}_{o}"].Data;
            int d = want.Length == got[o].Length ? Differences(want, got[o]) : -1;
            if (d != 0) bad.Add($"output {o}: {d} of {got[o].Length} bytes' words differ");
        }
        Assert.True(bad.Count == 0, $"{name} ({key}): " + string.Join("; ", bad));
    }

    /// <summary>Without FORCE_FP16 the default mode is unchanged (the recorded default-flag outputs).</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void DefaultFlagsUnchanged(string name)
    {
        if (!Avx512F.IsSupported) return; // recorded with the wheel's avx512 f32 kernels
        var io = Npz.Load(Path.Combine(Dir, name + ".npz"));
        var got = Run(name, XnnPackFlags.Default | ExtraFlags(io), 1, out _);
        for (int o = 0; o < got.Length; o++)
            Assert.True(Differences(io[$"output_xnnpack_{o}"].Data, got[o]) == 0, $"{name} output {o}");
    }

    /// <summary>Upstream's delegate fails under FORCE_FP16 on a BATCH_MATMUL with a constant right-hand side, the lowered
    /// odml.scaled_dot_product_attention (composite and custom op), MediaPipe's argmax pooling and a dynamically
    /// quantized TRANSPOSE_CONV / BATCH_MATMUL (no qd8 operator with an f16 output); the port refuses the flag for those
    /// models (not the metadata case, see <see cref="ReducedPrecisionMetadata"/>). The refusal comes
    /// from the model check or, where it needs the interpreter's tensors, from AllocateTensors.</summary>
    [Theory]
    [MemberData(nameof(RefusedCases))]
    public void RefusedLikeUpstream(string name)
    {
        if (XnnF16Native.DefaultTier == XnnF16Tier.None) return;
        var io = Npz.Load(Path.Combine(Dir, name + ".npz"));
        Assert.True(io.ContainsKey(name.EndsWith("_port_refused", StringComparison.Ordinal) ? "fp16_port_refused" : "fp16_refused"));
        Assert.DoesNotContain(io.Keys, k => k.StartsWith("output_xnnpack_fp16_", StringComparison.Ordinal));
        using var model = FlatBufferModel.BuildFromFile(Path.Combine(Dir, name + ".tflite"));
        Assert.Null(XnnPackFlagsSupport.Check(model, XnnPackFlags.Default));
        string expect = name switch
        {
            "batch_matmul_const_rhs" => "BATCH_MATMUL",
            "mp_argmax_refused" => "MaxPoolingWithArgmax2D",
            "dynamic_quant_tconv_refused" => "dynamically quantized TRANSPOSE_CONV",
            "dynamic_quant_bmm_refused" => "dynamically quantized BATCH_MATMUL",
            _ => "scaled_dot_product_attention",
        };
        string? why = XnnPackFlagsSupport.Check(model, Fp16Flags);
        if (why == null)
        {
            var errors = new DefaultErrorReporter();
            using var it = new InterpreterBuilder(model, new BuiltinOpResolver(), errors,
                new InterpreterOptions { ExactRequantization = false, XnnPackFlags = Fp16Flags }).Build();
            Assert.NotEqual(TfLiteStatus.Ok, it.AllocateTensors());
            why = string.Join("\n", errors.Messages);
        }
        Assert.Contains(expect, why);
    }

    /// <summary>The "reduced_precision_support" metadata ("fp16accfp16") without FORCE_FP16: on Arm64 with FEAT_FP16
    /// (native f16 arithmetic) XNNPACK's delegate runs the same f16 subgraph (the aarch64 wheel's default-flag output,
    /// equal to its FORCE_FP16 one); x86 ignores it.</summary>
    [Fact]
    public void ReducedPrecisionMetadata()
    {
        const string name = "reduced_precision";
        var io = Npz.Load(Path.Combine(Dir, name + ".npz"));
        var got = Run(name, XnnPackFlags.Default, 1, out var it, keep: true);
        using (it)
        {
            bool arm = XnnF16Native.DefaultTier == XnnF16Tier.Arm64Fp16;
            Assert.Equal(arm, it!.Subgraph(0).Fp16Plan != null);
            if (!arm && !Avx512F.IsSupported) return; // the x86 recording ran the wheel's avx512 f32 kernels
            for (int o = 0; o < got.Length; o++)
                Assert.True(Differences(io[arm ? $"output_xnnpack_fp16_arm64_{o}" : $"output_xnnpack_{o}"].Data, got[o]) == 0, $"output {o}");
        }
    }

    /// <summary>Invoke allocates nothing on the FORCE_FP16 path (T=1 and T=4; best of a few rounds, tiered JIT).</summary>
    [Theory]
    [InlineData("inverted_residual_cnn", 1)]
    [InlineData("inverted_residual_cnn", 4)]
    [InlineData("binary", 1)]
    [InlineData("unary", 1)]
    [InlineData("pooling", 1)]
    [InlineData("reduce", 1)]
    [InlineData("softmax", 1)]
    [InlineData("batch_matmul", 1)]
    [InlineData("shape_ops", 4)]
    [InlineData("transpose_conv", 1)]
    [InlineData("transpose_conv", 4)]
    [InlineData("mp_deconv_same_k3", 1)]
    [InlineData("dynamic_fc", 1)]
    [InlineData("quantize", 1)]
    [InlineData("cast", 1)]
    [InlineData("fallback_consumers", 1)]
    [InlineData("dynamic_quant_fc", 1)]
    [InlineData("dynamic_quant_fc", 4)]
    [InlineData("dynamic_quant_conv", 1)]
    [InlineData("dynamic_quant_conv", 4)]
    [InlineData("rms_norm_weight_1x64", 1)]
    [InlineData("swiglu_silu", 1)]
    [InlineData("swiglu_gelu_tanh", 4)]
    public void InvokeDoesNotAllocate(string name, int threads)
    {
        if (XnnF16Native.DefaultTier == XnnF16Tier.None) return;
        Run(name, Fp16Flags | ExtraFlags(Npz.Load(Path.Combine(Dir, name + ".npz"))), threads, out var it, keep: true);
        using (it)
        {
            for (int i = 0; i < 50; i++) it!.Invoke();
            long best = long.MaxValue;
            for (int round = 0; round < 4 && best > 0; round++)
            {
                long a0 = GC.GetAllocatedBytesForCurrentThread();
                for (int i = 0; i < 10; i++) it!.Invoke();
                best = Math.Min(best, GC.GetAllocatedBytesForCurrentThread() - a0);
            }
            Assert.Equal(0, best);
        }
    }

    /// <summary>The CompiledModel API with QS8 | QU8 | FORCE_FP16 (how the goldens were recorded) runs the f16 plan.</summary>
    [Fact]
    public void CompiledModelTakesForceFp16()
    {
        var tier = XnnF16Native.DefaultTier;
        if (tier == XnnF16Tier.None) return;
        const string name = "inverted_residual_cnn";
        var io = Npz.Load(Path.Combine(Dir, name + ".npz"));
        using var env = Environment.Create();
        using var model = Model.CreateFromFile(Path.Combine(Dir, name + ".tflite"));
        var options = Options.Create();
        options.Cpu.ExactRequantization = false;
        options.Cpu.SetXNNPackFlags((uint)Fp16Flags);
        using var compiled = CompiledModel.Create(env, model, options);
        var inputs = compiled.CreateInputBuffers();
        var outputs = compiled.CreateOutputBuffers();
        for (int i = 0; i < inputs.Length; i++) inputs[i].Write<byte>(io[$"input_{i}"].Data);
        compiled.Run(inputs, outputs);
        for (int o = 0; o < outputs.Length; o++)
        {
            var want = io[$"output_xnnpack_fp16_{TierKey(tier)}_{o}"].Data;
            var got = new byte[want.Length];
            outputs[o].Read<byte>(got);
            Assert.Equal(want, got);
        }
        foreach (var b in inputs) b.Dispose();
        foreach (var b in outputs) b.Dispose();
    }

    /// <summary>Which nodes run in f16: on x86 without F16C XNNPACK's fp32 fallback takes nearly every node; with F16C
    /// every covered node but RESIZE_BILINEAR (no f16 ibilinear_chw on x86) and the data-movement nodes; on Arm64
    /// (FEAT_FP16) every covered node.</summary>
    [Fact]
    public void PlanFollowsTheTier()
    {
        var tier = XnnF16Native.DefaultTier;
        if (tier == XnnF16Tier.None) return;
        Run("resize_bilinear", Fp16Flags, 1, out var r, keep: true);
        using (r)
        {
            // Arm64 has XNNPACK's f16 ibilinear (and ibilinear_chw), x86 not.
            var p = r!.Subgraph(0).Fp16Plan!;
            Assert.Equal(tier == XnnF16Tier.Arm64Fp16 ? 3 : 0, p.F16Nodes);
            Assert.Equal(tier == XnnF16Tier.Arm64Fp16 ? 0 : 3, p.F32Nodes);
        }
        Run("conv", Fp16Flags, 1, out var c, keep: true);
        using (c)
        {
            var p = c!.Subgraph(0).Fp16Plan!;
            if (tier == XnnF16Tier.NoF16C) Assert.Equal(0, p.F16Nodes);
            else Assert.Equal(7, p.F16Nodes);
        }
    }
}
