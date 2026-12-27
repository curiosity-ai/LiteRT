// XNNPACK's f16 micro-kernels for FORCE_FP16 (TFLITE_XNNPACK_DELEGATE_FLAG_FORCE_FP16), as its x86 configs pick them
// (src/configs/{gemm,dwconv,vmulcaddc,binary-elementwise,unary-elementwise,reduce,raddstoreexpminusmax}-config.c):
// XNNPACK's own sources compiled into one blob by tools/f16/gen_f16.py (XnnF16Native.g.cs) and mapped executable here.
// Port note: .NET 11 has neither AVX512-FP16, AMX-FP16 nor F16C intrinsics, so the kernels ship as machine code, like
// the AMX / VNNI int8 kernels; without the mapping (not Linux x64) FORCE_FP16 is refused (XnnPackFlagsSupport).
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using Offsets = LiteRT.Runtime.Kernels.Internal.Optimized.XnnF16Native.Offsets;

namespace LiteRT.Runtime.Kernels.Internal.Optimized;

/// <summary>Which f16 micro-kernels XNNPACK's configs pick (the x86 feature tiers of src/configs).</summary>
public enum XnnF16Tier
{
    /// <summary>Not reproduced (no x86, or no machine-code mapping).</summary>
    None,
    /// <summary>x86 without F16C (the port's AVX / SSE tiers): XNNPACK has almost no f16 kernels, and its subgraph
    /// rewrite (src/subgraph/rewrites/cvt_to_fp32.cc) runs the f16 nodes in fp32.</summary>
    NoF16C,
    /// <summary>AVX2 + FMA3 + F16C: f32-accumulating avx2 GEMMs, fma3 dwconv, f16c elementwise kernels.</summary>
    Avx2,
    /// <summary>AVX-512 without AVX512-FP16 (Skylake-X .. Ice Lake): avx512skx f32-accumulating GEMMs, avx512f
    /// f32-accumulating transcendental kernels, otherwise the AVX2 tier's kernels.</summary>
    Avx512Skx,
    /// <summary>AVX512-FP16 (e.g. Sapphire Rapids): native f16 arithmetic in the GEMMs, dwconv, binary and most unary
    /// kernels.</summary>
    Avx512Fp16,
    /// <summary>AVX512-FP16 and AMX-FP16 (CPUID.(7,1):EAX[21]): AMX-FP16 GEMMs (TDPFP16PS, pairs of k into f32 tiles,
    /// bias added at the end), otherwise <see cref="Avx512Fp16"/>'s kernels.</summary>
    AmxFp16,
}

/// <summary>The micro-kernels of one <see cref="XnnF16Tier"/>.</summary>
internal sealed unsafe class XnnF16Kernels
{
    public readonly XnnF16Tier Tier;

    /// <summary>GEMM / IGEMM tile: rows of the multi-row kernel, panel width, k unroll (log2_kr).</summary>
    public readonly int Mr, Nr, Kr;
    private readonly nint _gemm1, _gemmN, _igemm1, _igemmN;
    private readonly nint[] _dw = new nint[4];
    private readonly int[] _dwChannelTile = new int[4];
    private readonly nint[] _binary = new nint[8 * 3];
    private readonly nint[] _unary = new nint[(int)XnnF16Native.UnaryOp.Count];
    private readonly nint _vmulcaddc, _radd, _rsum, _rdsum, _avgpool;
    public readonly int RdsumWidth;

    internal XnnF16Kernels(XnnF16Tier tier)
    {
        Tier = tier;
        static nint E(int offset) => XnnF16Native.Entry(offset);
        if (tier == XnnF16Tier.NoF16C)
        {
            _unary[(int)XnnF16Native.UnaryOp.Cos] = E(Offsets.xnn_f16_f32acc_vcos_ukernel__scalar_poly_3_u4);
            _unary[(int)XnnF16Native.UnaryOp.Sin] = E(Offsets.xnn_f16_f32acc_vsin_ukernel__scalar_poly_3_u4);
            return;
        }
        bool fp16 = tier >= XnnF16Tier.Avx512Fp16, skx = tier == XnnF16Tier.Avx512Skx;
        switch (tier)
        {
            case XnnF16Tier.AmxFp16:
                (Mr, Nr, Kr) = (16, 64, 2);
                _gemm1 = E(Offsets.xnn_f16_gemm_minmax_ukernel_1x64c2__avx512amxfp16);
                _gemmN = E(Offsets.xnn_f16_gemm_minmax_ukernel_16x64c2__avx512amxfp16);
                _igemm1 = E(Offsets.xnn_f16_igemm_minmax_ukernel_1x64c2__avx512amxfp16);
                _igemmN = E(Offsets.xnn_f16_igemm_minmax_ukernel_16x64c2__avx512amxfp16);
                break;
            case XnnF16Tier.Avx512Fp16:
                (Mr, Nr, Kr) = (8, 32, 1);
                _gemm1 = E(Offsets.xnn_f16_gemm_minmax_ukernel_1x32__avx512fp16_broadcast);
                _gemmN = E(Offsets.xnn_f16_gemm_minmax_ukernel_8x32__avx512fp16_broadcast);
                _igemm1 = E(Offsets.xnn_f16_igemm_minmax_ukernel_1x32__avx512fp16_broadcast);
                _igemmN = E(Offsets.xnn_f16_igemm_minmax_ukernel_8x32__avx512fp16_broadcast);
                break;
            case XnnF16Tier.Avx512Skx:
                (Mr, Nr, Kr) = (5, 64, 1);
                _gemm1 = E(Offsets.xnn_f16_f32acc_gemm_minmax_ukernel_1x64__avx512skx_broadcast);
                _gemmN = E(Offsets.xnn_f16_f32acc_gemm_minmax_ukernel_5x64__avx512skx_broadcast);
                _igemm1 = E(Offsets.xnn_f16_f32acc_igemm_minmax_ukernel_1x64__avx512skx_broadcast);
                _igemmN = E(Offsets.xnn_f16_f32acc_igemm_minmax_ukernel_5x64__avx512skx_broadcast);
                break;
            default:
                (Mr, Nr, Kr) = (4, 16, 1);
                _gemm1 = E(Offsets.xnn_f16_f32acc_gemm_minmax_ukernel_1x16__avx2_broadcast);
                _gemmN = E(Offsets.xnn_f16_f32acc_gemm_minmax_ukernel_4x16__avx2_broadcast);
                _igemm1 = E(Offsets.xnn_f16_f32acc_igemm_minmax_ukernel_1x16__avx2_broadcast);
                _igemmN = E(Offsets.xnn_f16_f32acc_igemm_minmax_ukernel_4x16__avx2_broadcast);
                break;
        }
        if (fp16)
        {
            _dw[0] = E(Offsets.xnn_f16_dwconv_minmax_ukernel_3p32c__avx512fp16);
            _dw[1] = E(Offsets.xnn_f16_dwconv_minmax_ukernel_4p32c__avx512fp16);
            _dw[2] = E(Offsets.xnn_f16_dwconv_minmax_ukernel_9p32c__avx512fp16);
            _dw[3] = E(Offsets.xnn_f16_dwconv_minmax_ukernel_25p32c__avx512fp16_acc2);
            _dwChannelTile.AsSpan().Fill(32);
        }
        else
        {
            _dw[0] = E(Offsets.xnn_f16_dwconv_minmax_ukernel_3p16c__fma3);
            _dw[1] = E(Offsets.xnn_f16_dwconv_minmax_ukernel_4p16c__fma3);
            _dw[2] = E(Offsets.xnn_f16_dwconv_minmax_ukernel_9p16c__fma3);
            _dw[3] = E(Offsets.xnn_f16_dwconv_minmax_ukernel_25p8c__fma3_acc2);
            _dwChannelTile[0] = _dwChannelTile[1] = _dwChannelTile[2] = 16;
            _dwChannelTile[3] = 8;
        }
        _vmulcaddc = E(Offsets.xnn_f16_vmulcaddc_minmax_ukernel_c8__fma3_2x);
        void B(XnnF16Native.BinaryOp op, int o, int oc, int roc)
        {
            _binary[(int)op * 3] = E(o);
            _binary[(int)op * 3 + 1] = E(oc);
            _binary[(int)op * 3 + 2] = E(roc);
        }
        if (fp16)
        {
            B(XnnF16Native.BinaryOp.Add, Offsets.xnn_f16_vadd_ukernel__avx512fp16_u64, Offsets.xnn_f16_vaddc_ukernel__avx512fp16_u64, Offsets.xnn_f16_vaddc_ukernel__avx512fp16_u64);
            B(XnnF16Native.BinaryOp.Sub, Offsets.xnn_f16_vsub_ukernel__avx512fp16_u64, Offsets.xnn_f16_vsubc_ukernel__avx512fp16_u64, Offsets.xnn_f16_vrsubc_ukernel__avx512fp16_u64);
            B(XnnF16Native.BinaryOp.Mul, Offsets.xnn_f16_vmul_ukernel__avx512fp16_u64, Offsets.xnn_f16_vmulc_ukernel__avx512fp16_u64, Offsets.xnn_f16_vmulc_ukernel__avx512fp16_u64);
            B(XnnF16Native.BinaryOp.Div, Offsets.xnn_f16_vdiv_ukernel__avx512fp16_u64, Offsets.xnn_f16_vdivc_ukernel__avx512fp16_u64, Offsets.xnn_f16_vrdivc_ukernel__avx512fp16_u64);
            B(XnnF16Native.BinaryOp.Max, Offsets.xnn_f16_vmax_ukernel__avx512fp16_u64, Offsets.xnn_f16_vmaxc_ukernel__avx512fp16_u64, Offsets.xnn_f16_vmaxc_ukernel__avx512fp16_u64);
            B(XnnF16Native.BinaryOp.Min, Offsets.xnn_f16_vmin_ukernel__avx512fp16_u64, Offsets.xnn_f16_vminc_ukernel__avx512fp16_u64, Offsets.xnn_f16_vminc_ukernel__avx512fp16_u64);
            B(XnnF16Native.BinaryOp.Prelu, Offsets.xnn_f16_vprelu_ukernel__avx512fp16_u64, Offsets.xnn_f16_vpreluc_ukernel__avx512fp16_u64, Offsets.xnn_f16_vrpreluc_ukernel__avx512fp16_u64);
            B(XnnF16Native.BinaryOp.SquaredDifference, Offsets.xnn_f16_vsqrdiff_ukernel__avx512fp16_u64, Offsets.xnn_f16_vsqrdiffc_ukernel__avx512fp16_u64, Offsets.xnn_f16_vsqrdiffc_ukernel__avx512fp16_u64);
        }
        else
        {
            B(XnnF16Native.BinaryOp.Add, Offsets.xnn_f16_vadd_ukernel__f16c_u16, Offsets.xnn_f16_vaddc_ukernel__f16c_u16, Offsets.xnn_f16_vaddc_ukernel__f16c_u16);
            B(XnnF16Native.BinaryOp.Sub, Offsets.xnn_f16_vsub_ukernel__f16c_u16, Offsets.xnn_f16_vsubc_ukernel__f16c_u16, Offsets.xnn_f16_vrsubc_ukernel__f16c_u16);
            B(XnnF16Native.BinaryOp.Mul, Offsets.xnn_f16_vmul_ukernel__f16c_u16, Offsets.xnn_f16_vmulc_ukernel__f16c_u16, Offsets.xnn_f16_vmulc_ukernel__f16c_u16);
            B(XnnF16Native.BinaryOp.Div, Offsets.xnn_f16_vdiv_ukernel__f16c_u8, Offsets.xnn_f16_vdivc_ukernel__f16c_u8, Offsets.xnn_f16_vrdivc_ukernel__f16c_u8);
            B(XnnF16Native.BinaryOp.Max, Offsets.xnn_f16_vmax_ukernel__f16c_u16, Offsets.xnn_f16_vmaxc_ukernel__f16c_u16, Offsets.xnn_f16_vmaxc_ukernel__f16c_u16);
            B(XnnF16Native.BinaryOp.Min, Offsets.xnn_f16_vmin_ukernel__f16c_u16, Offsets.xnn_f16_vminc_ukernel__f16c_u16, Offsets.xnn_f16_vminc_ukernel__f16c_u16);
            B(XnnF16Native.BinaryOp.Prelu, Offsets.xnn_f16_vprelu_ukernel__f16c_u16, Offsets.xnn_f16_vpreluc_ukernel__f16c_u16, Offsets.xnn_f16_vrpreluc_ukernel__f16c_u16);
            B(XnnF16Native.BinaryOp.SquaredDifference, Offsets.xnn_f16_vsqrdiff_ukernel__f16c_u16, Offsets.xnn_f16_vsqrdiffc_ukernel__f16c_u16, Offsets.xnn_f16_vsqrdiffc_ukernel__f16c_u16);
        }
        void U(XnnF16Native.UnaryOp op, int off) => _unary[(int)op] = E(off);
        U(XnnF16Native.UnaryOp.Abs, tier >= XnnF16Tier.Avx512Skx ? Offsets.xnn_f16_vabs_ukernel__avx512skx_u64 : Offsets.xnn_f16_vabs_ukernel__avx2_u32);
        U(XnnF16Native.UnaryOp.ApproxGelu, fp16 ? Offsets.xnn_f16_vapproxgelu_ukernel__avx512fp16_rational_6_4_div_u32
            : skx ? Offsets.xnn_f16_f32acc_vapproxgelu_ukernel__avx512f_rational_6_4_div_u32
            : Offsets.xnn_f16_f32acc_vapproxgelu_ukernel__f16c_rational_6_4_div_u16);
        U(XnnF16Native.UnaryOp.Clamp, Offsets.xnn_f16_vclamp_ukernel__f16c_u16);
        U(XnnF16Native.UnaryOp.Cos, fp16 ? Offsets.xnn_f16_vcos_ukernel__avx512fp16_poly_3_u64
            : skx ? Offsets.xnn_f16_f32acc_vcos_ukernel__avx512f_poly_3_u32 : Offsets.xnn_f16_f32acc_vcos_ukernel__f16c_poly_3_u16);
        U(XnnF16Native.UnaryOp.Elu, Offsets.xnn_f16_velu_ukernel__avx2_rr1_p3_u16);
        U(XnnF16Native.UnaryOp.Exp, fp16 ? Offsets.xnn_f16_vexp_ukernel__avx512fp16_poly_3_u128
            : skx ? Offsets.xnn_f16_f32acc_vexp_ukernel__avx512f_poly_3_u64 : Offsets.xnn_f16_f32acc_vexp_ukernel__f16c_poly_3_u32);
        U(XnnF16Native.UnaryOp.Gelu, Offsets.xnn_f16_vgelu_ukernel__scalar_rational_6_4_div_u4);
        U(XnnF16Native.UnaryOp.HardSwish, Offsets.xnn_f16_vhswish_ukernel__f16c_u16);
        U(XnnF16Native.UnaryOp.Log, fp16 ? Offsets.xnn_f16_vlog_ukernel__avx512fp16_rational_1_3_div_u32
            : skx ? Offsets.xnn_f16_f32acc_vlog_ukernel__avx512f_rational_1_3_div_u32 : Offsets.xnn_f16_f32acc_vlog_ukernel__f16c_rational_1_3_div_u16);
        U(XnnF16Native.UnaryOp.LeakyRelu, Offsets.xnn_f16_vlrelu_ukernel__f16c_u16);
        U(XnnF16Native.UnaryOp.Neg, Offsets.xnn_f16_vneg_ukernel__sse2_u16);
        U(XnnF16Native.UnaryOp.Floor, Offsets.xnn_f16_vrndd_ukernel__f16c_u16);
        U(XnnF16Native.UnaryOp.Round, Offsets.xnn_f16_vrndne_ukernel__f16c_u16);
        U(XnnF16Native.UnaryOp.Ceil, Offsets.xnn_f16_vrndu_ukernel__f16c_u16);
        U(XnnF16Native.UnaryOp.Rsqrt, Offsets.xnn_f16_vrsqrt_ukernel__f16c_rsqrt_u32);
        U(XnnF16Native.UnaryOp.Sigmoid, Offsets.xnn_f16_vsigmoid_ukernel__avx2_rr1_p2_rcp_u32);
        U(XnnF16Native.UnaryOp.Sin, fp16 ? Offsets.xnn_f16_vsin_ukernel__avx512fp16_poly_3_u64
            : skx ? Offsets.xnn_f16_f32acc_vsin_ukernel__avx512f_poly_3_u32 : Offsets.xnn_f16_f32acc_vsin_ukernel__f16c_poly_3_u16);
        U(XnnF16Native.UnaryOp.Square, Offsets.xnn_f16_vsqr_ukernel__f16c_u16);
        U(XnnF16Native.UnaryOp.Sqrt, Offsets.xnn_f16_vsqrt_ukernel__f16c_rsqrt_u32);
        U(XnnF16Native.UnaryOp.Tanh, fp16 ? Offsets.xnn_f16_vtanh_ukernel__avx512fp16_rational_5_4_div_u128
            : skx ? Offsets.xnn_f16_f32acc_vtanh_ukernel__avx512f_rational_5_4_div_u64
            : Offsets.xnn_f16_f32acc_vtanh_ukernel__f16c_rational_5_4_div_u32);
        _radd = E(fp16 ? Offsets.xnn_f16_raddstoreexpminusmax_ukernel__avx512fp16_rr2_p2_u32
            : skx ? Offsets.xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx512f_rr1_p2_u16
            : Offsets.xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u32);
        bool skxReduce = tier >= XnnF16Tier.Avx512Skx;
        _rsum = E(skxReduce ? Offsets.xnn_f16_f32acc_rsum_ukernel__avx512skx_u32_acc2 : Offsets.xnn_f16_f32acc_rsum_ukernel__f16c_u32_acc4);
        _rdsum = E(skxReduce ? Offsets.xnn_f16_f32acc_rdsum_ukernel_7p7x__avx512skx_u64 : Offsets.xnn_f16_f32acc_rdsum_ukernel_7p7x__f16c_u32);
        RdsumWidth = skxReduce ? 64 : 32;
        _avgpool = E(Offsets.xnn_f16_avgpool_minmax_ukernel_9p__f16c_u8);
    }

    // ---- GEMM / IGEMM ----

    /// <summary>One GEMM tile: rows [0, mr) of a (aStride elements apart) times nc (≤ <see cref="Nr"/> per call
    /// panel, any count: the kernel loops over panels) columns of the packed weights into c (cmStride elements
    /// apart); <paramref name="oneRow"/> selects the 1-row kernel (XNNPACK's choice for a 1-row GEMM).</summary>
    public void Gemm(bool oneRow, int mr, int nc, int kc, ushort* a, long aStride, ushort* w, ushort* c, long cmStride, XnnF16Native.MinMax* p)
    {
        var k = (delegate* unmanaged[SuppressGCTransition]<nuint, nuint, nuint, ushort*, nuint, ushort*, ushort*, nuint, nuint, XnnF16Native.MinMax*, void>)
            (oneRow ? _gemm1 : _gemmN);
        k((nuint)mr, (nuint)nc, (nuint)(kc * 2), a, (nuint)(aStride * 2), w, c, (nuint)(cmStride * 2), (nuint)(Nr * 2), p);
    }

    /// <summary>One IGEMM tile: ks taps of mr indirection pointers each (a), kc channels per tap.</summary>
    public void Igemm(bool oneRow, int mr, int nc, int kc, int ks, ushort** a, ushort* w, ushort* c, long cmStride, nuint aOffset, ushort* zero,
        XnnF16Native.MinMax* p)
    {
        var k = (delegate* unmanaged[SuppressGCTransition]<nuint, nuint, nuint, nuint, ushort**, ushort*, ushort*, nuint, nuint, nuint, ushort*, XnnF16Native.MinMax*, void>)
            (oneRow ? _igemm1 : _igemmN);
        int rows = oneRow ? 1 : Mr;
        k((nuint)mr, (nuint)nc, (nuint)(kc * 2), (nuint)(ks * rows * sizeof(void*)), a, w, c, (nuint)(cmStride * 2), (nuint)(Nr * 2), aOffset, zero, p);
    }

    /// <summary>k padded to <see cref="Kr"/>.</summary>
    public int PaddedK(int k) => (k + Kr - 1) / Kr * Kr;

    /// <summary>
    /// XNNPACK's GOI weight packing (xnn_pack_f16_gemm_goi_w / xnn_x16_packw_gemm_goi, sr = 1): per panel of
    /// <see cref="Nr"/> output channels the panel's biases (0 without bias), then per group of <see cref="Kr"/> k
    /// values for each output channel its Kr weights; k is padded to Kr and the last panel to Nr with zeros.
    /// <paramref name="w"/>[n * nStride + k * kStride] is the f16 weight of output n, input k (GOI: kStride 1; GIO,
    /// a [K][N] matrix: nStride 1).
    /// </summary>
    public void PackGemm(int n, int k, ushort* w, long nStride, long kStride, ushort* bias, ushort* packed)
    {
        int nr = Nr, kr = Kr, kp = PaddedK(k);
        for (int n0 = 0; n0 < n; n0 += nr)
        {
            int nb = Math.Min(nr, n - n0);
            ushort* dst = packed + (long)(n0 / nr) * nr * (kp + 1);
            for (int j = 0; j < nr; j++) dst[j] = j < nb && bias != null ? bias[n0 + j] : (ushort)0;
            dst += nr;
            for (int k0 = 0; k0 < kp; k0 += kr)
                for (int j = 0; j < nr; j++)
                    for (int kk = 0; kk < kr; kk++, dst++)
                        *dst = j < nb && k0 + kk < k ? w[(n0 + j) * nStride + (k0 + kk) * kStride] : (ushort)0;
        }
    }

    /// <summary>Elements of <see cref="PackGemm"/>'s output.</summary>
    public long PackedGemmSize(int n, int k) => (long)((n + Nr - 1) / Nr) * Nr * (PaddedK(k) + 1);

    /// <summary>
    /// XNNPACK's GOKI convolution weight packing (xnn_pack_f16_conv_goki_w, sr = 1): per panel the biases, then per tap
    /// (row-major ky, kx) the tap's <paramref name="kc"/> channels in groups of <see cref="Kr"/> (kc padded per tap).
    /// <paramref name="w"/> is [n][taps][kc] f16.
    /// </summary>
    public void PackConv(int n, int taps, int kc, ushort* w, ushort* bias, ushort* packed)
    {
        int nr = Nr, kr = Kr, kp = PaddedK(kc);
        ushort* dst = packed;
        for (int n0 = 0; n0 < n; n0 += nr)
        {
            int nb = Math.Min(nr, n - n0);
            for (int j = 0; j < nr; j++) dst[j] = j < nb && bias != null ? bias[n0 + j] : (ushort)0;
            dst += nr;
            for (int t = 0; t < taps; t++)
                for (int k0 = 0; k0 < kp; k0 += kr)
                    for (int j = 0; j < nr; j++)
                        for (int kk = 0; kk < kr; kk++, dst++)
                            *dst = j < nb && k0 + kk < kc ? w[((long)(n0 + j) * taps + t) * kc + k0 + kk] : (ushort)0;
        }
    }

    public long PackedConvSize(int n, int taps, int kc) => (long)((n + Nr - 1) / Nr) * Nr * ((long)taps * PaddedK(kc) + 1);

    // ---- Depthwise convolution (unipass) ----

    public static ReadOnlySpan<int> DwPrimaryTiles => [3, 4, 9, 25];

    public int DwChannelTile(int index) => _dwChannelTile[index];

    /// <summary>xnn_f16_dwconv_minmax_ukernel_* (channels, output_width, input, weights, output, input_stride bytes,
    /// output_increment bytes, input_offset bytes, input_pixel_stride = 0, zero, params).</summary>
    public void DwConv(int index, int channels, int outputWidth, ushort** input, ushort* weights, ushort* output,
        long inputStrideBytes, long outputIncrementBytes, nuint inputOffset, ushort* zero, XnnF16Native.MinMax* p)
    {
        var k = (delegate* unmanaged[SuppressGCTransition]<nuint, nuint, ushort**, ushort*, ushort*, nint, nuint, nuint, nuint, ushort*, XnnF16Native.MinMax*, void>)_dw[index];
        k((nuint)channels, (nuint)outputWidth, input, weights, output, (nint)inputStrideBytes, (nuint)outputIncrementBytes, inputOffset, 0, zero, p);
    }

    /// <summary>XNNPACK's dwconv weight packing (xnn_pack_f16_dwconv_ghw_w): per block of channelTile channels the
    /// biases, then for each of the primary tile's taps (column-major: kernel_x outer, kernel_y inner; taps past the
    /// kernel are zero) the block's weights; blocks are padded to channelTile. <paramref name="w"/> is TFLite's
    /// [1, kh, kw, c].</summary>
    public void PackDwConv(int index, int c, int kh, int kw, ushort* w, ushort* bias, ushort* packed)
    {
        int ct = _dwChannelTile[index], pt = DwPrimaryTiles[index];
        ushort* dst = packed;
        for (int c0 = 0; c0 < c; c0 += ct)
        {
            int cb = Math.Min(ct, c - c0);
            for (int j = 0; j < ct; j++) dst[j] = j < cb && bias != null ? bias[c0 + j] : (ushort)0;
            dst += ct;
            for (int t = 0; t < pt; t++, dst += ct)
            {
                int kx = t / kh, ky = t % kh;
                for (int j = 0; j < ct; j++)
                    dst[j] = j < cb && t < kh * kw ? w[((long)ky * kw + kx) * c + c0 + j] : (ushort)0;
            }
        }
    }

    public long PackedDwConvSize(int index, int c) =>
        (long)((c + _dwChannelTile[index] - 1) / _dwChannelTile[index]) * _dwChannelTile[index] * (DwPrimaryTiles[index] + 1);

    // ---- Average pooling ----

    /// <summary>xnn_f16_avgpool_minmax_ukernel_9p (output_pixels, kernel_elements, channels, input pointers (input_increment
    /// bytes per pixel; pointers other than <paramref name="zero"/> offset by <paramref name="inputOffset"/>), zero,
    /// per-pixel f16 multipliers, output (output_increment bytes per pixel), params {scale, min, max}): passes of 9 taps,
    /// each pass's sum stored in the output as f16, the last one scaled and clamped.</summary>
    public void AvgPool(int outputPixels, int kernelElements, int channels, ushort** input, nuint inputOffset, ushort* zero, ushort* multiplier,
        ushort* output, nuint inputIncrement, nuint outputIncrement, ushort* scaleMinMax)
    {
        var k = (delegate* unmanaged[SuppressGCTransition]<nuint, nuint, nuint, ushort**, nuint, nuint, ushort*, ushort*, ushort*, nuint, nuint, ushort*, void>)_avgpool;
        k((nuint)outputPixels, (nuint)kernelElements, (nuint)channels, input, inputOffset, 0, zero, multiplier, output, inputIncrement, outputIncrement,
            scaleMinMax);
    }

    // ---- vmulcaddc (1x1 depthwise) ----

    public const int VmulcaddcChannelTile = 8;

    public void Vmulcaddc(int rows, int channels, ushort* input, long inputStride, ushort* weights, ushort* output, long outputStride, XnnF16Native.MinMax* p)
    {
        var k = (delegate* unmanaged[SuppressGCTransition]<nuint, nuint, ushort*, nuint, ushort*, ushort*, nuint, XnnF16Native.MinMax*, void>)_vmulcaddc;
        k((nuint)rows, (nuint)(channels * 2), input, (nuint)(inputStride * 2), weights, output, (nuint)(outputStride * 2), p);
    }

    // ---- Elementwise ----

    /// <summary>y[i] = op(a[i], b[i]) (<paramref name="variant"/> 0), op(a[i], b[0]) (1) or op(b[0], a[i]) (2).</summary>
    public void Binary(XnnF16Native.BinaryOp op, int variant, long n, ushort* a, ushort* b, ushort* y)
    {
        var k = (delegate* unmanaged[SuppressGCTransition]<nuint, ushort*, ushort*, ushort*, void*, void>)_binary[(int)op * 3 + variant];
        byte dummy = 0;
        k((nuint)(n * 2), a, b, y, &dummy);
    }

    public bool HasUnary(XnnF16Native.UnaryOp op) => _unary[(int)op] != 0;

    /// <summary>y = op(x); <paramref name="p"/> is the kernel's params (CLAMP: min, max; LEAKY_RELU: slope; ELU:
    /// prescale, alpha, beta; f16 values).</summary>
    public void Unary(XnnF16Native.UnaryOp op, long n, ushort* x, ushort* y, ushort* p)
    {
        var k = (delegate* unmanaged[SuppressGCTransition]<nuint, ushort*, ushort*, ushort*, void>)_unary[(int)op];
        k((nuint)(n * 2), x, y, p);
    }

    /// <summary>y = exp(x - max) and Σ y (the raddstoreexpminusmax kernel; the sum is f32).</summary>
    public float RaddStoreExpMinusMax(long n, ushort* x, ushort max, ushort* y)
    {
        var k = (delegate* unmanaged[SuppressGCTransition]<nuint, ushort*, ushort*, ushort*, float*, void*, void>)_radd;
        float sum;
        k((nuint)(n * 2), x, &max, y, &sum, null);
        return sum;
    }

    /// <summary>*output += scale · Σ x[0..n) (f32-accumulating rsum).</summary>
    public void Rsum(long n, ushort* x, float* output, float scale)
    {
        var k = (delegate* unmanaged[SuppressGCTransition]<nuint, ushort*, float*, float*, void>)_rsum;
        k((nuint)(n * 2), x, output, &scale);
    }

    /// <summary>f32-accumulating rdsum 7p7x: output[c] += scale · Σ over (k3, k2, k1) of input rows (strides in bytes).</summary>
    public void Rdsum(long channels, long k1, long k2, long k3, ushort* input, long stride1, long stride2, long stride3, ushort* zero,
        float* output, float scale)
    {
        var k = (delegate* unmanaged[SuppressGCTransition]<nuint, nuint, nuint, nuint, ushort*, nuint, nuint, nuint, ushort*, float*, float*, void>)_rdsum;
        k((nuint)channels, (nuint)k1, (nuint)k2, (nuint)k3, input, (nuint)stride1, (nuint)stride2, (nuint)stride3, zero, output, &scale);
    }
}

internal static unsafe partial class XnnF16Native
{
    private static readonly byte* Base = Map();

    private static byte* Map()
    {
        if (!X86Base.IsSupported || Environment.GetEnvironmentVariable("LITERT_DISABLE_XNN_F16") == "1") return null;
        return NativeCode.MapExecutable(Code);
    }

    internal static nint Entry(int offset) => Base == null ? 0 : (nint)(Base + offset);

    [LibraryImport("libc.so.6", EntryPoint = "syscall")]
    private static partial long Syscall(long number, long a1, long a2);

    /// <summary>XNNPACK's use_x86_avx512amxfp16 (src/configs/hardware-config.c): AMX-FP16 and AVX512-FP16, AVX512-VNNI and
    /// GFNI, and the kernel's permission for the AMX tile data (arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)).</summary>
    private static bool AmxFp16Usable()
    {
        try
        {
            if (!OperatingSystem.IsLinux() || Environment.GetEnvironmentVariable("LITERT_DISABLE_AMX") == "1") return false;
            var (eax71, _, _, _) = X86Base.CpuId(7, 1);
            var (_, _, ecx70, edx70) = X86Base.CpuId(7, 0);
            const int AmxFp16 = 1 << 21, AmxTile = 1 << 24, Gfni = 1 << 8, Vnni = 1 << 11;
            if ((eax71 & AmxFp16) == 0 || (edx70 & AmxTile) == 0 || (ecx70 & Gfni) == 0 || (ecx70 & Vnni) == 0) return false;
            const long SysArchPrctl = 158, ArchReqXcompPerm = 0x1023, XfeatureXtiledata = 18;
            return Syscall(SysArchPrctl, ArchReqXcompPerm, XfeatureXtiledata) == 0;
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return false;
        }
    }

    /// <summary>The f16 tier XNNPACK's configs select on this machine and SIMD tier (see <see cref="XnnF16Tier"/>).</summary>
    public static readonly XnnF16Tier DefaultTier = ComputeTier();

    private static XnnF16Tier ComputeTier()
    {
        if (Base == null || !X86Base.IsSupported) return XnnF16Tier.None;
        if (Simd512.IsSupported)
        {
            if (!XnnHalfUnary.Avx512Fp16) return XnnF16Tier.Avx512Skx;
            return AmxFp16Usable() ? XnnF16Tier.AmxFp16 : XnnF16Tier.Avx512Fp16;
        }
        // .NET exposes F16C only with AVX2 (every AVX2 CPU has it); XnnHalfUnary.Fp32Fallback is the same split.
        if (Avx2.IsSupported && Fma.IsSupported) return XnnF16Tier.Avx2;
        return XnnF16Tier.NoF16C;
    }

    /// <summary>Tests: a lower f16 tier than <see cref="DefaultTier"/> for plans built on this thread (within the same
    /// SIMD tier: AMX-FP16 → AVX512-FP16 → AVX-512 without FP16, whose kernels this CPU runs).</summary>
    [ThreadStatic] internal static XnnF16Tier? TierOverride;

    public static XnnF16Tier CurrentTier
    {
        get
        {
            var t = TierOverride ?? DefaultTier;
            if (t > DefaultTier || (DefaultTier >= XnnF16Tier.Avx512Skx) != (t >= XnnF16Tier.Avx512Skx) && t != XnnF16Tier.None)
                throw new InvalidOperationException($"f16 tier {t} is not available here ({DefaultTier}).");
            return t;
        }
    }

    private static readonly XnnF16Kernels?[] s_kernels = new XnnF16Kernels?[6];

    /// <summary>The kernels of <paramref name="tier"/> (null for <see cref="XnnF16Tier.None"/>).</summary>
    public static XnnF16Kernels? Kernels(XnnF16Tier tier)
    {
        if (tier == XnnF16Tier.None) return null;
        return s_kernels[(int)tier] ??= new XnnF16Kernels(tier);
    }

    // Conversions (tools/f16/f16_glue.c, F16C).
    private static readonly delegate* unmanaged[SuppressGCTransition]<float*, ushort*, nuint, void> s_fromF32 =
        (delegate* unmanaged[SuppressGCTransition]<float*, ushort*, nuint, void>)Entry(Offsets.litert_f16_from_f32);
    private static readonly delegate* unmanaged[SuppressGCTransition]<ushort*, float*, nuint, void> s_toF32 =
        (delegate* unmanaged[SuppressGCTransition]<ushort*, float*, nuint, void>)Entry(Offsets.litert_f16_to_f32);
    private static readonly delegate* unmanaged[SuppressGCTransition]<float*, float*, nuint, void> s_round =
        (delegate* unmanaged[SuppressGCTransition]<float*, float*, nuint, void>)Entry(Offsets.litert_f16_round_f32);

    private static bool HasF16C(XnnF16Tier tier) => tier >= XnnF16Tier.Avx2;

    /// <summary>y = f16(x), round to nearest even: vcvtps2ph (XNNPACK's xnn_f32_f16_vcvt with F16C), otherwise its
    /// software convert (<see cref="XnnHalfUnary.NarrowNoF16C(float)"/>: every NaN 0x7E00 with its sign).</summary>
    public static void FromF32(XnnF16Tier tier, float* x, ushort* y, long n)
    {
        if (n <= 0) return;
        if (HasF16C(tier)) { s_fromF32(x, y, (nuint)n); return; }
        for (long i = 0; i < n; i++) y[i] = XnnHalfUnary.NarrowNoF16C(x[i]);
    }

    /// <summary>y = f32(x) (exact).</summary>
    public static void ToF32(XnnF16Tier tier, ushort* x, float* y, long n)
    {
        if (n <= 0) return;
        if (HasF16C(tier)) { s_toF32(x, y, (nuint)n); return; }
        for (long i = 0; i < n; i++) y[i] = (float)BitConverter.UInt16BitsToHalf(x[i]);
    }

    /// <summary>y = f32(f16(x)) (y may be x).</summary>
    public static void Round(XnnF16Tier tier, float* x, float* y, long n)
    {
        if (n <= 0) return;
        if (HasF16C(tier)) { s_round(x, y, (nuint)n); return; }
        for (long i = 0; i < n; i++) y[i] = (float)BitConverter.UInt16BitsToHalf(XnnHalfUnary.NarrowNoF16C(x[i]));
    }

    /// <summary>f16 bits of <paramref name="v"/> (xnn_float16_from_float: round to nearest even).</summary>
    public static ushort Half(float v) => BitConverter.HalfToUInt16Bits((Half)v);

    public struct MinMax
    {
        public ushort Min, Max;
    }

    public enum BinaryOp { Add, Sub, Mul, Div, Max, Min, Prelu, SquaredDifference }

    public enum UnaryOp
    {
        Abs, ApproxGelu, Clamp, Cos, Elu, Exp, Gelu, HardSwish, Log, LeakyRelu, Neg, Floor, Round, Ceil, Rsqrt, Sigmoid,
        Sin, Square, Sqrt, Tanh, Count,
    }
}
