// Test attributes for checks that only hold on one CPU architecture (xunit v2 has no dynamic skip): the test is
// reported as skipped, with the reason, on the other architectures.
using System.Runtime.InteropServices;
using Xunit;

namespace LiteRT.Tests;

/// <summary>A theory whose expected values are what XNNPACK computes on x86 (its kernel differs on Arm64).</summary>
public sealed class NotOnArm64TheoryAttribute : TheoryAttribute
{
    public NotOnArm64TheoryAttribute(string reason)
    {
        if (RuntimeInformation.ProcessArchitecture == Architecture.Arm64) Skip = "Arm64: " + reason;
    }
}

/// <summary>A theory that only applies on Arm64 (its expected values were recorded there).</summary>
public sealed class Arm64OnlyTheoryAttribute : TheoryAttribute
{
    public Arm64OnlyTheoryAttribute(string reason)
    {
        if (RuntimeInformation.ProcessArchitecture != Architecture.Arm64) Skip = "Arm64 only: " + reason;
    }
}
