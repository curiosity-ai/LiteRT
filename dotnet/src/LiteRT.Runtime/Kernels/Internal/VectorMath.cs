// Vectorized transcendental helpers used by optimized kernels.
using System.Numerics;
using System.Runtime.CompilerServices;

namespace LiteRT.Runtime.Kernels.Internal;

public static class VectorMath
{
    /// <summary>
    /// erf(x) for float vectors: odd/even rational minimax approximation on [-4, 4] (the form used by
    /// Eigen's generic_fast_erf_float, which TFLite's optimized GELU relies on). Max abs error vs.
    /// double-precision erf is below 1e-6 (checked in unit tests).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> Erf(Vector<float> x)
    {
        var four = new Vector<float>(4f);
        x = Vector.Min(Vector.Max(x, -four), four);
        var z = x * x;
        var p = new Vector<float>(-2.72614225801306e-10f);
        p = Vector.MultiplyAddEstimate(p, z, new Vector<float>(2.77068142495902e-08f));
        p = Vector.MultiplyAddEstimate(p, z, new Vector<float>(-2.10102402082508e-06f));
        p = Vector.MultiplyAddEstimate(p, z, new Vector<float>(-5.69250639462346e-05f));
        p = Vector.MultiplyAddEstimate(p, z, new Vector<float>(-7.34990630326855e-04f));
        p = Vector.MultiplyAddEstimate(p, z, new Vector<float>(-2.95459980854025e-03f));
        p = Vector.MultiplyAddEstimate(p, z, new Vector<float>(-1.60960333262415e-02f));
        p *= x;
        var q = new Vector<float>(-1.45660718464996e-05f);
        q = Vector.MultiplyAddEstimate(q, z, new Vector<float>(-2.13374055278905e-04f));
        q = Vector.MultiplyAddEstimate(q, z, new Vector<float>(-1.68282697438203e-03f));
        q = Vector.MultiplyAddEstimate(q, z, new Vector<float>(-7.37332916720468e-03f));
        q = Vector.MultiplyAddEstimate(q, z, new Vector<float>(-1.42647390514189e-02f));
        return p / q;
    }

    /// <summary>tanh(x) for float vectors via exp: tanh(x) = 1 - 2 / (exp(2x) + 1), saturating for |x| > 9.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<float> Tanh(Vector<float> x)
    {
        var nine = new Vector<float>(9f);
        var xc = Vector.Min(Vector.Max(x, -nine), nine);
        var e = Vector.Exp(xc + xc);
        return Vector<float>.One - new Vector<float>(2f) / (e + Vector<float>.One);
    }
}
