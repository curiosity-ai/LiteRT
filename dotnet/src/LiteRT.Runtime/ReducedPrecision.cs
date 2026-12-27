// Port of tflite/tools/optimize/reduced_precision_support.h (SetMaskFromReducedPrecisionMetadata) and
// tflite/converter/tools/optimize/reduced_precision_metadata.h (kTfLiteReducedPrecisionKey, the mask), as the XNNPACK
// delegate reads them (xnnpack_delegate.cc Subgraph::Create: without FORCE_FP16, on CPUs with native f16 arithmetic,
// FP16 inference and FP16 accumulation in the metadata enable the same f16 subgraph).
namespace LiteRT.Runtime;

internal static class ReducedPrecision
{
    public const string Key = "reduced_precision_support";

    [Flags]
    public enum Support : byte { None = 0, Float16Inference = 0x1, Bfloat16Inference = 0x2, Float16Accumulation = 0x4, Float32Accumulation = 0x8 }

    /// <summary>SetMaskFromReducedPrecisionMetadata: one or more of "fp16" / "bf16", then "acc", then "fp16" or "fp32",
    /// and nothing else; null when the string is not such a description.</summary>
    public static Support? Parse(ReadOnlySpan<byte> metadata)
    {
        string m = System.Text.Encoding.Latin1.GetString(metadata);
        int idx = 0;
        var mask = Support.None;
        while (true)
        {
            if (Sub(m, idx, 4) == "fp16") { idx += 4; mask |= Support.Float16Inference; }
            else if (Sub(m, idx, 4) == "bf16") { idx += 4; mask |= Support.Bfloat16Inference; }
            else break;
        }
        if (idx == 0) return null;
        if (Sub(m, idx, 3) != "acc") return null;
        idx += 3;
        if (Sub(m, idx, 4) == "fp16") { idx += 4; mask |= Support.Float16Accumulation; }
        else if (Sub(m, idx, 4) == "fp32") { idx += 4; mask |= Support.Float32Accumulation; }
        else return null;
        return idx == m.Length ? mask : null;
    }

    private static string Sub(string s, int start, int length) =>
        start >= s.Length ? "" : s.Substring(start, Math.Min(length, s.Length - start));

    /// <summary>SupportsFP16Inference and SupportsFP16Accumulation of the parsed metadata (absent: false).</summary>
    public static bool AllowsFp16(ReadOnlySpan<byte> metadata) =>
        !metadata.IsEmpty && Parse(metadata) is Support s && (s & Support.Float16Inference) != 0 && (s & Support.Float16Accumulation) != 0;
}
