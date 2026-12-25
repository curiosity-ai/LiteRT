// Records tests/golden/xnnpack_f32_tiers.json: the XNNPACK micro-kernels each x86 tier selects (src/configs/*.c at the
// commit LiteRT-LM pins, 3d9b1d60) for f32 rsum / rsum2 (avx512f / avx / sse2), LOGISTIC (avx512f_rr2_lut32_p2_perm2_
// scalef_div, avx2_rr1_p5_div, avx_rr2_p5_div, sse41_rr2_lut64_p2_div) and SOFTMAX (rmax, raddstoreexpminusmax
// avx512f / avx2 / sse2 rr2_p5, y *= 1 / sum), on LCG inputs that XnnpackTierKernelsTests reproduces. Run with
// MXCSR FTZ + DAZ like XNNPACK's operators. Build against an XNNPACK checkout X with a stub pthreadpool.h
// (typedef struct pthreadpool* pthreadpool_t;), compiling each kernel file below with its ISA flags and
// -ffp-contract=off (-mavx512f -mavx2 -mfma for avx512f, -mavx2 -mfma for avx2, -mavx for avx, -msse4.1 for sse41,
// -msse2 for sse2):
//   src/f32-rsum/gen/f32-rsum-{avx512f-u32-acc2,avx-u32-acc4,sse2-u16-acc4}.c
//   src/f32-rsum2/gen/f32-rsum2-{avx512f-u16,avx-u8,sse2-u4}.c (they hold the *_u64_acc4 / u32_acc4 / u16_acc4 kernels)
//   src/f32-rminmax/gen/f32-rmax-{avx512f-u64-acc4,avx-u32-acc4,sse-u16-acc4}.c
//   src/f32-vsigmoid/gen/f32-vsigmoid-{avx512f-rr2-lut32-p2-perm2-scalef-div-u64,avx2-rr1-p5-div-u16,avx-rr2-p5-div-u16,
//     sse41-rr2-lut64-p2-div-u8}.c and src/tables/exp2minus-k-over-64.c
//   src/f32-raddstoreexpminusmax/gen/f32-raddstoreexpminusmax-{avx512f-rr2-p5-u64-acc2,avx2-rr2-p5-u32-acc2,
//     sse2-rr2-p5-u16-acc2}.c
//   gcc -O2 -ffp-contract=off -I$X -I$X/include -I$X/src -Istub xnnpack_f32_tier_golden.c *.o -o tiers && ./tiers > xnnpack_f32_tiers.json
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <xmmintrin.h>
#include "src/xnnpack/microparams.h"
typedef void (*rd_fn)(size_t, const float*, float*, const void*);
typedef void (*un_fn)(size_t, const float*, float*, const void*);
typedef void (*ra_fn)(size_t, const float*, const float*, float*, float*, const void*);
#define RD(n) void n(size_t, const float*, float*, const void*);
RD(xnn_f32_rsum_ukernel__avx512f_u32_acc2) RD(xnn_f32_rsum_ukernel__avx_u32_acc4) RD(xnn_f32_rsum_ukernel__sse2_u16_acc4)
RD(xnn_f32_rsum2_ukernel__avx512f_u64_acc4) RD(xnn_f32_rsum2_ukernel__avx_u32_acc4) RD(xnn_f32_rsum2_ukernel__sse2_u16_acc4)
RD(xnn_f32_rmax_ukernel__avx512f_u64_acc4) RD(xnn_f32_rmax_ukernel__avx_u32_acc4) RD(xnn_f32_rmax_ukernel__sse_u16_acc4)
RD(xnn_f32_vsigmoid_ukernel__avx512f_rr2_lut32_p2_perm2_scalef_div_u64) RD(xnn_f32_vsigmoid_ukernel__avx2_rr1_p5_div_u16)
RD(xnn_f32_vsigmoid_ukernel__avx_rr2_p5_div_u16) RD(xnn_f32_vsigmoid_ukernel__sse41_rr2_lut64_p2_div_u8)
void xnn_f32_raddstoreexpminusmax_ukernel__avx512f_rr2_p5_u64_acc2(size_t, const float*, const float*, float*, float*, const void*);
void xnn_f32_raddstoreexpminusmax_ukernel__avx2_rr2_p5_u32_acc2(size_t, const float*, const float*, float*, float*, const void*);
void xnn_f32_raddstoreexpminusmax_ukernel__sse2_rr2_p5_u16_acc2(size_t, const float*, const float*, float*, float*, const void*);

static uint32_t s;
static uint32_t next(void) { s = s * 1664525u + 1013904223u; return s; }
static float uniform(float lo, float hi) { return lo + (float)(next() >> 8) / (float)(1 << 24) * (hi - lo); }
static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float* padded(int n) { return calloc((size_t)n + 64, sizeof(float)); }
static void emit(const char* key, const float* y, int n, int last) {
  printf("\"%s\":[", key); for (int i = 0; i < n; i++) printf("%s%u", i ? "," : "", bits(y[i])); printf("]%s", last ? "" : ",");
}

int main(void) {
  _mm_setcsr(_mm_getcsr() | 0x8040);
  struct xnn_f32_scale_params p; p.scalar.scale = 1.0f;
  // rsum / rsum2: rows 1..260 of the XnnpackRsumTests LCG.
  s = 12345; float x[300];
  printf("{\"rsum\":[");
  for (int n = 1; n <= 260; n++) {
    for (int i = 0; i < n; i++) { next(); x[i] = ((int)(s >> 8) - (1 << 23)) / (float)(1 << 23) * (1 + (s & 7)); }
    float r[6] = {0};
    xnn_f32_rsum_ukernel__avx512f_u32_acc2(n * 4, x, &r[0], &p); xnn_f32_rsum_ukernel__avx_u32_acc4(n * 4, x, &r[1], &p);
    xnn_f32_rsum_ukernel__sse2_u16_acc4(n * 4, x, &r[2], &p);
    xnn_f32_rsum2_ukernel__avx512f_u64_acc4(n * 4, x, &r[3], &p); xnn_f32_rsum2_ukernel__avx_u32_acc4(n * 4, x, &r[4], &p);
    xnn_f32_rsum2_ukernel__sse2_u16_acc4(n * 4, x, &r[5], &p);
    printf("%s{\"n\":%d,\"avx512\":%u,\"avx\":%u,\"sse2\":%u,\"sq_avx512\":%u,\"sq_avx\":%u,\"sq_sse2\":%u}", n > 1 ? "," : "", n,
           bits(r[0]), bits(r[1]), bits(r[2]), bits(r[3]), bits(r[4]), bits(r[5]));
  }
  // LOGISTIC: 2003 values (a tail for every vector width): [-100, 100], the denormal cutoff region, tiny values with
  // subnormals, +-inf and +-0.
  printf("],\"sigmoid\":{");
  const int sn = 2003; float* sx = padded(sn); float* sy = padded(sn);
  s = 777;
  for (int i = 0; i < sn; i++) {
    uint32_t k = next() % 4;
    if (k == 0) sx[i] = uniform(-100, 100);
    else if (k == 1) { float v = uniform(-87.6f, -87.0f); sx[i] = (next() & 1) ? v : -v; }
    else if (k == 2) sx[i] = uniform(-1e-37f, 1e-37f);
    else sx[i] = uniform(-12, 12);
  }
  sx[0] = INFINITY; sx[1] = -INFINITY; sx[2] = 0.0f; sx[3] = -0.0f;
  printf("\"n\":%d,", sn);
  un_fn sig[4] = {(un_fn)xnn_f32_vsigmoid_ukernel__avx512f_rr2_lut32_p2_perm2_scalef_div_u64, (un_fn)xnn_f32_vsigmoid_ukernel__avx2_rr1_p5_div_u16,
                  (un_fn)xnn_f32_vsigmoid_ukernel__avx_rr2_p5_div_u16, (un_fn)xnn_f32_vsigmoid_ukernel__sse41_rr2_lut64_p2_div_u8};
  const char* sk[4] = {"avx512", "avx2", "avx", "sse"};
  for (int v = 0; v < 4; v++) { sig[v](sn * 4, sx, sy, NULL); emit(sk[v], sy, sn, v == 3); }
  // SOFTMAX rows: uniform [-12, 12], and masked rows (every third entry -0.7 * FLT_MAX) of [-30, 30].
  printf("},\"softmax\":[");
  static const int lens[] = {1, 2, 3, 4, 5, 7, 15, 16, 17, 31, 33, 63, 64, 65, 100, 257};
  rd_fn rmax[3] = {(rd_fn)xnn_f32_rmax_ukernel__avx512f_u64_acc4, (rd_fn)xnn_f32_rmax_ukernel__avx_u32_acc4, (rd_fn)xnn_f32_rmax_ukernel__sse_u16_acc4};
  ra_fn ra[3] = {xnn_f32_raddstoreexpminusmax_ukernel__avx512f_rr2_p5_u64_acc2, xnn_f32_raddstoreexpminusmax_ukernel__avx2_rr2_p5_u32_acc2,
                 xnn_f32_raddstoreexpminusmax_ukernel__sse2_rr2_p5_u16_acc2};
  const char* rk[3] = {"avx512", "avx2", "sse2"};
  s = 4242; int first = 1;
  for (int li = 0; li < (int)(sizeof(lens) / sizeof(lens[0])); li++)
    for (int masked = 0; masked < 2; masked++) {
      int n = lens[li]; float* rx = padded(n); float* ry = padded(n);
      for (int i = 0; i < n; i++) rx[i] = masked && i % 3 == 1 ? (float)(-0.7 * 3.4028234663852886e38) : uniform(masked ? -30 : -12, masked ? 30 : 12);
      printf("%s{\"n\":%d,\"masked\":%d,", first ? "" : ",", n, masked); first = 0;
      for (int v = 0; v < 3; v++) {
        float mx = -INFINITY, sum; rmax[v](n * 4, rx, &mx, NULL); ra[v](n * 4, rx, &mx, ry, &sum, NULL);
        float sc = 1.0f / sum; for (int i = 0; i < n; i++) ry[i] *= sc;
        emit(rk[v], ry, n, v == 2);
      }
      printf("}"); free(rx); free(ry);
    }
  printf("]}\n");
  return 0;
}
