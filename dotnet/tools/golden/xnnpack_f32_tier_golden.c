// Records tests/golden/xnnpack_f32_tiers.json: what XNNPACK computes on each x86 tier (src/configs/*.c at the commit
// LiteRT-LM pins, 3d9b1d60), on LCG inputs that XnnpackTierKernelsTests reproduces, with MXCSR FTZ + DAZ like XNNPACK's
// operators:
//   - micro-kernels called by name: f32 rsum / rsum2 (avx512f / avx / sse2), LOGISTIC (avx512f_rr2_lut32_p2_perm2_
//     scalef_div, avx2_rr1_p5_div, avx_rr2_p5_div, sse41_rr2_lut64_p2_div) and SOFTMAX (rmax, raddstoreexpminusmax
//     avx512f / avx2 / sse2 rr2_p5, y *= 1 / sum);
//   - operators built through the subgraph API like the TFLite delegate builds them, once per tier: the recording
//     host's hardware config (AVX-512 with VNNI, GFNI and AMX for the committed file: Sapphire Rapids) with its x86
//     arch flags masked to AVX2 + FMA3 + F16C ("avx2"), AVX ("avx") or SSE4.1 ("sse") through xnn_set_hardware_config
//     in a fresh (forked) process per tier:
//     float unary ops (LOGISTIC incl. |x| up to FLT_MAX, GELU, approximate GELU, HARD_SWISH, TANH, EXP, LOG, SIN, COS,
//     RSQRT, SQRT, ELU, LEAKY_RELU) and dynamically quantized FULLY_CONNECTED with per-channel int4 (qcint4) and
//     blockwise int4 (qbint4, fp16 scales) filters (convert to qdint8 -> fully connected; XNNPACK switches to
//     qduint8 where that config is better).
// Build XNNPACK X (static, -ffp-contract=off; KleidiAI is ARM-only) and link against it:
//   cmake -G Ninja -S $X -B $B -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS=-ffp-contract=off -DCMAKE_CXX_FLAGS=-ffp-contract=off
//     -DXNNPACK_BUILD_TESTS=OFF -DXNNPACK_BUILD_BENCHMARKS=OFF -DXNNPACK_ENABLE_KLEIDIAI=OFF -DXNNPACK_LIBRARY_TYPE=static
//   ninja -C $B XNNPACK
//   gcc -O2 -ffp-contract=off -I$X -I$X/include -I$X/src -I$B/pthreadpool-source/include xnnpack_f32_tier_golden.c
//     $B/libXNNPACK.a $B/libxnnpack-microkernels-prod.a $B/cpuinfo/libcpuinfo.a $B/pthreadpool/libpthreadpool.a
//     -lstdc++ -lm -lpthread -o tiers && ./tiers > xnnpack_f32_tiers.json
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <float.h>
#include <xmmintrin.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <xnnpack.h>
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/hardware-config.h"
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

// ---- operators through the subgraph API, per tier ----
static const char* tier_key[4] = {"avx512", "avx2", "avx", "sse"};
static void run_subgraph(xnn_subgraph_t sg, int nio, void* const* ptrs) {
  xnn_runtime_t rt = NULL;
  if (xnn_create_runtime_v4(sg, NULL, NULL, NULL, XNN_FLAG_DONT_SPIN_WORKERS, &rt) != xnn_status_success) abort();
  if (xnn_reshape_runtime(rt) != xnn_status_success) abort();
  struct xnn_external_value ev[4];
  for (int i = 0; i < nio; i++) { ev[i].id = (uint32_t)i; ev[i].data = ptrs[i]; }
  if (xnn_setup_runtime_v2(rt, (size_t)nio, ev) != xnn_status_success) abort();
  unsigned csr = _mm_getcsr(); _mm_setcsr(csr | 0x8040);
  if (xnn_invoke_runtime(rt) != xnn_status_success) abort();
  _mm_setcsr(csr);
  xnn_delete_runtime(rt); xnn_delete_subgraph(sg);
}

static void unary(enum xnn_unary_operator op, float alpha, const float* x, size_t n, float* y) {
  xnn_subgraph_t sg; if (xnn_create_subgraph(2, 0, &sg)) abort();
  size_t d[1] = {n}; uint32_t in, out;
  xnn_define_tensor_value(sg, xnn_datatype_fp32, 1, d, NULL, 0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &in);
  xnn_define_tensor_value(sg, xnn_datatype_fp32, 1, d, NULL, 1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &out);
  union xnn_unary_params p; memset(&p, 0, sizeof p);
  if (op == xnn_unary_elu) p.elu.alpha = alpha;
  if (op == xnn_unary_leaky_relu) p.leaky_relu.negative_slope = alpha;
  if (xnn_define_unary(sg, op, &p, in, out, 0)) abort();
  void* ptrs[2] = {(void*)x, y}; run_subgraph(sg, 2, ptrs);
}

// fp32 [m, k] -> qdint8 (per row) -> fully connected with a static int4 filter [n, k] (nibbles k-major, low first):
// block 0: qcint4 with scale[n] (float); otherwise qbint4 with fp16 scales [n, k / block].
static void fc_int4(const float* x, int m, int k, const uint8_t* w, const void* scale, int block, const float* bias,
                    int n, float lo, float hi, float* y) {
  xnn_subgraph_t sg; if (xnn_create_subgraph(2, 0, &sg)) abort();
  size_t xd[2] = {(size_t)m, (size_t)k}, wd[2] = {(size_t)n, (size_t)k}, bd[1] = {(size_t)n}, od[2] = {(size_t)m, (size_t)n};
  uint32_t in, dq, wid, bid = XNN_INVALID_VALUE_ID, out;
  if (xnn_define_tensor_value(sg, xnn_datatype_fp32, 2, xd, NULL, 0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &in)) abort();
  if (xnn_define_dynamically_quantized_tensor_value(sg, xnn_datatype_qdint8, 2, 1, xd, XNN_INVALID_VALUE_ID, 0, &dq)) abort();
  if (xnn_define_unary(sg, xnn_unary_convert, NULL, in, dq, 0)) abort();
  enum xnn_status st = block == 0
    ? xnn_define_channelwise_quantized_tensor_value_v2(sg, xnn_datatype_qcint4, 0, (const float*)scale, 2, 0, wd, w, XNN_INVALID_VALUE_ID, 0, &wid)
    : xnn_define_blockwise_quantized_tensor_value_v2(sg, xnn_datatype_qbint4, 0, scale, 2, 0, (size_t)block, wd, w, XNN_INVALID_VALUE_ID, 0, xnn_datatype_fp16, &wid);
  if (st) abort();
  if (bias && xnn_define_tensor_value(sg, xnn_datatype_fp32, 1, bd, bias, XNN_INVALID_VALUE_ID, 0, &bid)) abort();
  if (xnn_define_tensor_value(sg, xnn_datatype_fp32, 2, od, NULL, 1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &out)) abort();
  if (xnn_define_fully_connected(sg, lo, hi, dq, wid, bid, out, 0)) abort();
  void* ptrs[2] = {(void*)x, y}; run_subgraph(sg, 2, ptrs);
}

static float from_bits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

// Unary inputs (n = 515): the op's interesting range, values just around 2^-125 (x / 2 is tiny before rounding at
// 0x00FFFFFF), subnormals, huge values (|x| up to FLT_MAX) and +-0 / +-inf. Mirrored by UnaryInputs in the test.
static void unary_inputs(int op_index, float range, float* x, int n) {
  s = 9001u + 31u * (uint32_t)op_index;
  for (int i = 0; i < n; i++) {
    uint32_t k = next() >> 29;  // high bits: the low bits of the LCG have short periods
    if (k < 4) { x[i] = uniform(-range, range); continue; }
    if (k == 7) { const float a = uniform(-1.0f, 1.0f); const float b = uniform(0.0f, 1.0f); x[i] = a * b; continue; }
    const uint32_t sign = next() & 0x80000000u;
    const uint32_t r = next() >> 1;
    if (k == 4) x[i] = from_bits(sign | (0x00FFFFF0u + (r >> 26)));
    else if (k == 5) x[i] = from_bits(sign | (r % 0x00800000u));
    else x[i] = from_bits(sign | (0x6A000000u + r % 0x157FFFFFu));
  }
  x[0] = INFINITY; x[1] = -INFINITY; x[2] = 0.0f; x[3] = -0.0f;
  x[4] = from_bits(0x00FFFFFFu); x[5] = from_bits(0x80FFFFFFu); x[6] = FLT_MAX; x[7] = -FLT_MAX;
}

struct fc_case { int m, k, n, block, bias, act, per_tensor; };
// Per-channel int4 (block 0) and blockwise int4 cases: rows across every tier's mr (AMX 16, VNNI 8, 4 / 3 below),
// channels across nr (64 / 16 / 8 / 4), even k (the delegate rejects odd k), activations none / relu / relu6 /
// relu_n1_to_1, an all-zero row (row 1 when m > 2), per-tensor scales, zero block scales. Mirrored by FcCases.
static const struct fc_case fc_cases[] = {
  {1, 2, 5, 0, 0, 0, 0},     {1, 64, 16, 0, 1, 0, 0},   {3, 30, 33, 0, 1, 1, 0},    {4, 144, 40, 0, 0, 0, 0},
  {5, 256, 17, 0, 1, 2, 0},  {8, 100, 64, 0, 0, 0, 1},  {9, 512, 24, 0, 1, 3, 0},   {16, 64, 70, 0, 1, 0, 0},
  {17, 34, 65, 0, 0, 1, 0},  {20, 128, 8, 0, 1, 0, 0},
  {1, 64, 16, 32, 0, 0, 0},  {3, 128, 33, 32, 1, 1, 0}, {5, 512, 24, 128, 0, 0, 0}, {8, 256, 17, 256, 1, 2, 0},
  {13, 96, 64, 32, 1, 3, 0}, {2, 2048, 40, 128, 1, 0, 0}, {17, 256, 9, 64, 0, 0, 0}, {1, 1024, 70, 64, 1, 0, 0},
};

static void fc_data(int ci, const struct fc_case* c, float* x, uint8_t* w, float* scale, uint16_t* scale16, float* bias) {
  s = 5150u + 977u * (uint32_t)ci;
  for (int i = 0; i < c->m * c->k; i++) x[i] = uniform(-3.0f, 3.0f);
  if (c->m > 2) for (int i = 0; i < c->k; i++) x[c->k + i] = 0.0f;
  if (c->m > 3) for (int i = 0; i < c->k; i++) x[3 * c->k + i] *= 1e-3f;
  memset(w, 0, (size_t)(c->n * c->k + 1) / 2);
  for (int i = 0; i < c->n * c->k; i++) { uint32_t v = next() >> 28; w[i / 2] |= (uint8_t)(v << (4 * (i % 2))); }
  if (c->block == 0) {
    float s0 = uniform(0.002f, 0.05f);
    for (int j = 0; j < c->n; j++) scale[j] = c->per_tensor ? s0 : uniform(0.002f, 0.05f);
  } else {
    int blocks = c->k / c->block;
    for (int i = 0; i < c->n * blocks; i++) { uint32_t r = next(); scale16[i] = r % 23 == 0 ? 0 : (uint16_t)(0x1C00u + (r >> 8) % 0x0C00u); }
  }
  for (int j = 0; j < c->n; j++) bias[j] = uniform(-0.5f, 0.5f);
}

static const struct { const char* key; enum xnn_unary_operator op; float range, alpha; } unary_ops[] = {
  {"logistic", xnn_unary_sigmoid, 30.0f, 0}, {"gelu", xnn_unary_gelu, 7.0f, 0}, {"gelu_approx", xnn_unary_approxgelu, 7.0f, 0},
  {"hard_swish", xnn_unary_hardswish, 5.0f, 0}, {"tanh", xnn_unary_tanh, 10.0f, 0}, {"exp", xnn_unary_exp, 100.0f, 0},
  {"log", xnn_unary_log, 100.0f, 0}, {"sin", xnn_unary_sine, 50.0f, 0}, {"cos", xnn_unary_cosine, 50.0f, 0},
  {"rsqrt", xnn_unary_reciprocal_square_root, 100.0f, 0}, {"sqrt", xnn_unary_square_root, 100.0f, 0},
  {"elu", xnn_unary_elu, 20.0f, 1.0f}, {"leaky_relu", xnn_unary_leaky_relu, 5.0f, 0.2f},
};
enum { UN = 515, NOPS = sizeof(unary_ops) / sizeof(unary_ops[0]), NFC = sizeof(fc_cases) / sizeof(fc_cases[0]) };

// Runs every case on tier t into out (UN * NOPS unary outputs, then the fully connected outputs in case order).
static void run_tier(int t, float* out) {
  // A fresh process per tier: XNNPACK's configs are initialized once and an init that takes no branch on a lower
  // tier would keep the previous tier's kernels.
  struct xnn_hardware_config c = *xnn_init_hardware_config();
  if (t == 1) c.arch_flags &= (1u << 8) - 1;  // sse .. avx2 (f16c, fma3)
  if (t == 2) c.arch_flags &= (1u << 5) - 1;  // sse .. avx
  if (t == 3) c.arch_flags &= (1u << 4) - 1;  // sse .. sse4.1
  xnn_set_hardware_config(&c);
  if (xnn_initialize(NULL) != xnn_status_success) abort();
  float* ux = padded(UN);
  for (int o = 0; o < NOPS; o++) {
    unary_inputs(o, unary_ops[o].range, ux, UN);
    unary(unary_ops[o].op, unary_ops[o].alpha, ux, UN, out);
    out += UN;
  }
  free(ux);
  static const float lo[4] = {-INFINITY, 0.0f, 0.0f, -1.0f}, hi[4] = {INFINITY, INFINITY, 6.0f, 1.0f};
  for (int ci = 0; ci < NFC; ci++) {
    const struct fc_case* fc = &fc_cases[ci];
    float* x = padded(fc->m * fc->k); uint8_t* w = calloc((size_t)(fc->n * fc->k + 1) / 2 + 64, 1);
    float* scale = padded(fc->n); uint16_t* scale16 = calloc((size_t)fc->n * (fc->k / (fc->block ? fc->block : 1)) + 64, 2);
    float* bias = padded(fc->n);
    fc_data(ci, fc, x, w, scale, scale16, bias);
    fc_int4(x, fc->m, fc->k, w, fc->block ? (const void*)scale16 : (const void*)scale, fc->block, fc->bias ? bias : NULL,
            fc->n, lo[fc->act], hi[fc->act], out);
    out += fc->m * fc->n;
    free(x); free(w); free(scale); free(scale16); free(bias);
  }
}

static void subgraph_sections(void) {
  size_t per_tier = (size_t)UN * NOPS;
  for (int ci = 0; ci < NFC; ci++) per_tier += (size_t)fc_cases[ci].m * fc_cases[ci].n;
  float* all = mmap(NULL, 4 * per_tier * sizeof(float), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (all == MAP_FAILED) abort();
  fflush(stdout);
  for (int t = 0; t < 4; t++) {
    pid_t pid = fork();
    if (pid == 0) { run_tier(t, all + t * per_tier); _exit(0); }
    int st; if (pid < 0 || waitpid(pid, &st, 0) != pid || !WIFEXITED(st) || WEXITSTATUS(st) != 0) abort();
  }
  printf(",\"unary\":{\"n\":%d", UN);
  for (int o = 0; o < NOPS; o++) {
    printf(",\"%s\":{", unary_ops[o].key);
    for (int t = 0; t < 4; t++) emit(tier_key[t], all + t * per_tier + (size_t)o * UN, UN, t == 3);
    printf("}");
  }
  printf("},\"fc_int4\":[");
  size_t off = (size_t)UN * NOPS;
  for (int ci = 0; ci < NFC; ci++) {
    const struct fc_case* fc = &fc_cases[ci];
    printf("%s{\"m\":%d,\"k\":%d,\"n\":%d,\"block\":%d,\"bias\":%d,\"act\":%d,\"per_tensor\":%d,", ci ? "," : "", fc->m, fc->k,
           fc->n, fc->block, fc->bias, fc->act, fc->per_tensor);
    for (int t = 0; t < 4; t++) emit(tier_key[t], all + t * per_tier + off, fc->m * fc->n, t == 3);
    printf("}");
    off += (size_t)fc->m * fc->n;
  }
  printf("]");
  munmap(all, 4 * per_tier * sizeof(float));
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
  printf("]");
  subgraph_sections();
  printf("}\n");
  return 0;
}
