// Port of tflite/tools/optimize/reduced_precision_support_test.cc (SetMasks): the metadata parser the XNNPACK delegate
// reads "reduced_precision_support" with (ReducedPrecision).
using LiteRT.Runtime;
using Xunit;
using S = LiteRT.Runtime.ReducedPrecision.Support;

namespace LiteRT.Tests;

public sealed class ReducedPrecisionTests
{
    [Theory]
    [InlineData("bf16accfp32", (int)(S.Bfloat16Inference | S.Float32Accumulation))]
    [InlineData("fp16accfp16", (int)(S.Float16Inference | S.Float16Accumulation))]
    [InlineData("fp16bf16accfp32", (int)(S.Float16Inference | S.Bfloat16Inference | S.Float32Accumulation))]
    [InlineData("accfp32", -1)]
    [InlineData("qwerwer", -1)]
    [InlineData("fp16accfp32fp16", -1)]
    [InlineData("fp16accbf16", -1)]
    public void SetMasks(string metadata, int mask)
    {
        S? expected = mask < 0 ? null : (S)mask;
        Assert.Equal(expected, ReducedPrecision.Parse(System.Text.Encoding.ASCII.GetBytes(metadata)));
        Assert.Equal(expected is S s && (s & S.Float16Inference) != 0 && (s & S.Float16Accumulation) != 0,
            ReducedPrecision.AllowsFp16(System.Text.Encoding.ASCII.GetBytes(metadata)));
    }
}
