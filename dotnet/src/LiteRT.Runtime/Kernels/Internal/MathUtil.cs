// Scalar math helpers not provided by .NET: erf/erfc (port of fdlibm s_erf.c, double precision)
// and expm1 (port of the TfLiteExpm1 behaviour in tflite/kernels/internal/cppmath.h).
namespace LiteRT.Runtime.Kernels.Internal;

public static class MathUtil
{
    private const double
        erx = 8.45062911510467529297e-01,
        efx = 1.28379167095512586316e-01,
        efx8 = 1.02703333676410069053e+00,
        pp0 = 1.28379167095512558561e-01, pp1 = -3.25042107247001499370e-01, pp2 = -2.84817495755985104766e-02,
        pp3 = -5.77027029648944159157e-03, pp4 = -2.37630166566501626084e-05,
        qq1 = 3.97917223959155352819e-01, qq2 = 6.50222499887672944485e-02, qq3 = 5.08130628187576562776e-03,
        qq4 = 1.32494738004321644526e-04, qq5 = -3.96022827877536812320e-06,
        pa0 = -2.36211856075265944077e-03, pa1 = 4.14856118683748331666e-01, pa2 = -3.72207876035701323847e-01,
        pa3 = 3.18346619901161753674e-01, pa4 = -1.10894694282396677476e-01, pa5 = 3.54783043256182359371e-02,
        pa6 = -2.16637559486879084300e-03,
        qa1 = 1.06420880400844228286e-01, qa2 = 5.40397917702171048937e-01, qa3 = 7.18286544141962662868e-02,
        qa4 = 1.26171219808761642112e-01, qa5 = 1.36370839120290507362e-02, qa6 = 1.19844998467991074170e-02,
        ra0 = -9.86494403484714822705e-03, ra1 = -6.93858572707181764372e-01, ra2 = -1.05586262253232909814e+01,
        ra3 = -6.23753324503260060396e+01, ra4 = -1.62396669462573470355e+02, ra5 = -1.84605092906711035994e+02,
        ra6 = -8.12874355063065934246e+01, ra7 = -9.81432934416914548592e+00,
        sa1 = 1.96512716674392571292e+01, sa2 = 1.37657754143519042600e+02, sa3 = 4.34565877475229228821e+02,
        sa4 = 6.45387271733267880336e+02, sa5 = 4.29008140027567833386e+02, sa6 = 1.08635005541779435134e+02,
        sa7 = 6.57024977031928170135e+00, sa8 = -6.04244152148580987438e-02,
        rb0 = -9.86494292470009928597e-03, rb1 = -7.99283237680523006574e-01, rb2 = -1.77579549177547519889e+01,
        rb3 = -1.60636384855821916062e+02, rb4 = -6.37566443368389627722e+02, rb5 = -1.02509513161107724954e+03,
        rb6 = -4.83519191608651397019e+02,
        sb1 = 3.03380607434824582924e+01, sb2 = 3.25792512996573918826e+02, sb3 = 1.53672958608443695994e+03,
        sb4 = 3.19985821950859553908e+03, sb5 = 2.55305040643316442583e+03, sb6 = 4.74528541206955367215e+02,
        sb7 = -2.24409524465858183362e+01;

    public static double Erf(double x)
    {
        if (double.IsNaN(x)) return x;
        if (double.IsInfinity(x)) return x > 0 ? 1 : -1;
        double ax = Math.Abs(x);
        double r, s, y, z, p, q;
        if (ax < 0.84375)
        {
            if (ax < 3.7252902984e-09) return ax < double.Epsilon * 16 ? 0.125 * (8.0 * x + efx8 * x) : x + efx * x;
            z = x * x;
            r = pp0 + z * (pp1 + z * (pp2 + z * (pp3 + z * pp4)));
            s = 1.0 + z * (qq1 + z * (qq2 + z * (qq3 + z * (qq4 + z * qq5))));
            y = r / s;
            return x + x * y;
        }
        if (ax < 1.25)
        {
            s = ax - 1.0;
            p = pa0 + s * (pa1 + s * (pa2 + s * (pa3 + s * (pa4 + s * (pa5 + s * pa6)))));
            q = 1.0 + s * (qa1 + s * (qa2 + s * (qa3 + s * (qa4 + s * (qa5 + s * qa6)))));
            return x >= 0 ? erx + p / q : -erx - p / q;
        }
        if (ax >= 6) return x >= 0 ? 1.0 - 1e-300 : 1e-300 - 1.0;
        return x >= 0 ? 1.0 - ErfcTail(ax) : ErfcTail(ax) - 1.0;
    }

    /// <summary>erfc(|x|) for |x| in [1.25, 28).</summary>
    private static double ErfcTail(double ax)
    {
        double s = 1.0 / (ax * ax), r, ss;
        if (ax < 1 / 0.35)
        {
            r = ra0 + s * (ra1 + s * (ra2 + s * (ra3 + s * (ra4 + s * (ra5 + s * (ra6 + s * ra7))))));
            ss = 1.0 + s * (sa1 + s * (sa2 + s * (sa3 + s * (sa4 + s * (sa5 + s * (sa6 + s * (sa7 + s * sa8)))))));
        }
        else
        {
            r = rb0 + s * (rb1 + s * (rb2 + s * (rb3 + s * (rb4 + s * (rb5 + s * rb6)))));
            ss = 1.0 + s * (sb1 + s * (sb2 + s * (sb3 + s * (sb4 + s * (sb5 + s * (sb6 + s * sb7))))));
        }
        double z = BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(ax) & unchecked((long)0xFFFFFFFF00000000UL));
        return Math.Exp(-z * z - 0.5625) * Math.Exp((z - ax) * (z + ax) + r / ss) / ax;
    }

    public static double Erfc(double x)
    {
        if (double.IsNaN(x)) return x;
        if (double.IsPositiveInfinity(x)) return 0;
        if (double.IsNegativeInfinity(x)) return 2;
        double ax = Math.Abs(x);
        if (ax < 0.84375)
        {
            if (ax < 1.38777878078144567553e-17) return 1.0 - x;
            double z = x * x;
            double r = pp0 + z * (pp1 + z * (pp2 + z * (pp3 + z * pp4)));
            double s = 1.0 + z * (qq1 + z * (qq2 + z * (qq3 + z * (qq4 + z * qq5))));
            double y = r / s;
            if (x < 0.25) return 1.0 - (x + x * y);
            return 0.5 - (x - 0.5 + x * y);
        }
        if (ax < 1.25)
        {
            double s = ax - 1.0;
            double p = pa0 + s * (pa1 + s * (pa2 + s * (pa3 + s * (pa4 + s * (pa5 + s * pa6)))));
            double q = 1.0 + s * (qa1 + s * (qa2 + s * (qa3 + s * (qa4 + s * (qa5 + s * qa6)))));
            return x >= 0 ? 1.0 - erx - p / q : 1.0 + (erx + p / q);
        }
        if (ax < 28)
        {
            if (x < -6) return 2.0;
            double t = ErfcTail(ax);
            return x > 0 ? t : 2.0 - t;
        }
        return x > 0 ? 0.0 : 2.0;
    }

    public static float Erfc(float x) => (float)Erfc((double)x);
    public static float Erf(float x) => (float)Erf((double)x);

    private static readonly unsafe delegate* unmanaged<float, float> CrtExpm1fPtr = LoadCrtExpm1f();

    private static unsafe delegate* unmanaged<float, float> LoadCrtExpm1f()
    {
        string[] names = OperatingSystem.IsWindows() ? ["ucrtbase.dll"]
            : OperatingSystem.IsMacOS() ? ["/usr/lib/libSystem.B.dylib"] : ["libm.so.6", "libm.so"];
        foreach (var name in names)
            if (System.Runtime.InteropServices.NativeLibrary.TryLoad(name, out var lib)
                && System.Runtime.InteropServices.NativeLibrary.TryGetExport(lib, "expm1f", out var fn))
                return (delegate* unmanaged<float, float>)fn;
        return null;
    }

    /// <summary>
    /// The C runtime's <c>expm1f</c> (what XNNPACK's reference ELU calls through std::expm1(float)), or a double-precision
    /// fallback (Kahan's expm1, rounded to float) where no C runtime export is found. .NET has no expm1; MathF.Tanh /
    /// Math.Exp already call the C runtime's tanhf / exp.
    /// </summary>
    public static unsafe float CrtExpm1(float x)
    {
        if (CrtExpm1fPtr != null) return CrtExpm1fPtr(x);
        double d = x, u = Math.Exp(d);
        if (u == 1.0) return x;
        double um1 = u - 1.0;
        if (um1 == -1.0) return -1f;
        return (float)(um1 * d / Math.Log(u));
    }

    /// <summary>expm1 for float (std::expm1 semantics).</summary>
    public static float Expm1(float x)
    {
        double d = x;
        if (Math.Abs(d) < 1e-5) return (float)(d + 0.5 * d * d + d * d * d / 6.0);
        return (float)(Math.Exp(d) - 1.0);
    }
}
