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
//     qduint8 where that config is better);
//     and subnormal-rich cases ("denormals", inputs from den_value) for the default mode's XNNPACK-order float ops:
//     FULLY_CONNECTED (incl. the sse nr2 4x2c4 shapes), CONV_2D (1x1, im2col, IGEMM with C % 4 != 0, the small-C
//     first layer), DEPTHWISE_CONV_2D (dwconv and the depth-multiplier IGEMM), AVERAGE_POOL_2D, ADD / SUB / MUL / DIV /
//     MAXIMUM / MINIMUM (incl. the flipped "ropc" broadcast) / SQUARED_DIFFERENCE, PRELU, NEG / SQUARE / FLOOR / CEIL
//     / ROUND / RELU / RELU6 / RELU_N1_TO_1, MEAN / SUM, dynamically quantized FULLY_CONNECTED (qcint8), BATCH_MATMUL
//     and SOFTMAX; since 2026-12-26 also MAX_POOL_2D (incl. NaNs, multi-pass windows, the separable decomposition, 1x1),
//     AVERAGE_POOL_2D with NaNs / relu / 1x1, FULLY_CONNECTED with a dynamic filter, TRANSPOSE_CONV (subconvolution and
//     stride-1 / stride-above-kernel deconvolution) and SUM / MEAN / REDUCE_MAX / REDUCE_MIN over any axes; later
//     RESIZE_BILINEAR (legacy / align_corners / half_pixel_centers), MAXIMUM / MINIMUM with a static scalar (a clamp
//     in XNNPACK's subgraph) and ops followed by a clamp-like tail node that the subgraph merges into their bounds
//     ("tail": pools, CONV_2D, FULLY_CONNECTED, TRANSPOSE_CONV, DEPTHWISE_CONV_2D), and QUANTIZE f32 -> int8 / uint8
//     (recorded as the integer values). Cases with more than 400 outputs
//     (or marked, multithreaded in the port) record an FNV-1a hash of
//     the output bits instead of the outputs.
// Build XNNPACK X (static, -ffp-contract=off; KleidiAI is ARM-only) and link against it:
//   cmake -G Ninja -S $X -B $B -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS=-ffp-contract=off -DCMAKE_CXX_FLAGS=-ffp-contract=off
//     -DXNNPACK_BUILD_TESTS=OFF -DXNNPACK_BUILD_BENCHMARKS=OFF -DXNNPACK_ENABLE_KLEIDIAI=OFF -DXNNPACK_LIBRARY_TYPE=static
//   ninja -C $B XNNPACK
//   gcc -O2 -ffp-contract=off -I$X -I$X/include -I$X/src -I$B/pthreadpool-source/include -c xnnpack_f32_tier_golden.c
//   (xnnpack_odml_lowering.o and util.o: see xnnpack_odml_lowering.cc)
//   g++ xnnpack_f32_tier_golden.o xnnpack_odml_lowering.o util.o $B/libXNNPACK.a $B/libxnnpack-microkernels-prod.a
//     $B/cpuinfo/libcpuinfo.a $B/pthreadpool/libpthreadpool.a -lm -lpthread -o tiers && ./tiers > xnnpack_f32_tiers.json
//   Since 2026-12-26 c the "denormals" cases also cover CAST f32 <-> f16, QUANTIZE f16 -> int8 / uint8, the f16
//   swiglu kernels (approximate GELU, sigmoid, multiply over every f16 value), the MediaPipe argmax pooling and
//   deconvolution, dynamically quantized FULLY_CONNECTED with NaN / inf rows and int4 filters, and "odml": golden
//   composite models lowered by the delegate's code (run from tests/golden/odml_composites, xnn_f32_odml_*).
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
static void add_tail(xnn_subgraph_t sg);
static void run_subgraph(xnn_subgraph_t sg, int nio, void* const* ptrs) {
  add_tail(sg);
  xnn_runtime_t rt = NULL;
  if (xnn_create_runtime_v4(sg, NULL, NULL, NULL, XNN_FLAG_DONT_SPIN_WORKERS, &rt) != xnn_status_success) abort();
  if (xnn_reshape_runtime(rt) != xnn_status_success) abort();
  struct xnn_external_value ev[8];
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

// ---- subnormal-rich single-op cases (denormals) ----
static uint32_t ext_value(xnn_subgraph_t sg, size_t rank, const size_t* d, uint32_t id, uint32_t flags) {
  uint32_t v; if (xnn_define_tensor_value(sg, xnn_datatype_fp32, rank, d, NULL, id, flags, &v)) abort(); return v;
}
static uint32_t const_value(xnn_subgraph_t sg, size_t rank, const size_t* d, const void* data) {
  uint32_t v; if (xnn_define_tensor_value(sg, xnn_datatype_fp32, rank, d, data, XNN_INVALID_VALUE_ID, 0, &v)) abort(); return v;
}
#define IN0(rank, d) ext_value(sg, rank, d, 0, XNN_VALUE_FLAG_EXTERNAL_INPUT)
#define OUT(rank, d, id) out_value(sg, rank, d, id)
static const float act_lo[4] = {-INFINITY, 0.0f, 0.0f, -1.0f}, act_hi[4] = {INFINITY, INFINITY, 6.0f, 1.0f};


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

// Subnormal-rich values (mirrored by XnnpackTierKernelsTests.DenValue). prof 1: subnormals, values just above FLT_MIN,
// +-0, +-FLT_MIN and moderate values (products and sums land in the subnormal range); prof 2: values around 2^-63
// (products near FLT_MIN), some subnormals and normals, role 2 (biases) scaled by 1e-30.
static float den_value(int prof, int role) {
  const uint32_t r = next(), sign = r & 0x80000000u, k = (r >> 8) % 100;
  const uint32_t a = next() >> 9, b = next() >> 9;  // two draws per value (sequenced), used as needed
  if (prof == 1) {
    if (k < 35) return from_bits(sign | (a % 0x7FFFFFu + 1));
    if (k < 65) return from_bits(sign | ((1 + a % 20) << 23) | b);
    if (k < 75) return sign ? -0.0f : 0.0f;
    if (k < 80) return from_bits(sign | 0x00800000u);
    return from_bits(sign | ((100 + a % 60) << 23) | b);
  }
  if (k < 15) return from_bits(sign | (a % 0x7FFFFFu + 1));
  if (k < 55) return from_bits(sign | ((62 + a % 5) << 23) | b);
  if (k < 65) return 0.0f;
  if (k < 70) return from_bits(sign | ((1 + a % 3) << 23) | b);
  return uniform(-2.0f, 2.0f) * (role == 2 ? 1e-30f : 1.0f);
}
static float* den_fill(int n, int prof, int role) {
  float* x = padded(n); for (int i = 0; i < n; i++) x[i] = den_value(prof, role); return x;
}

// Quiet NaNs of either sign and a random payload at every 37th element (mirrored by NanFill in the test).
static void nan_fill(float* x, int n) {
  for (int i = 0; i < n; i += 37) { const uint32_t a = next(), b = next(); x[i] = from_bits(((a & 1u) << 31) | 0x7FC00000u | (b & 0xFFFFu)); }
}

// op, profile, params (see den_run), hash (record a hash instead of the outputs).
// tail (2026-12-26): a clamp-like node after the op, which XNNPACK's subgraph merges into the op's bounds or turns into
// a clamp (see add_tail); {kind, constant index}.
struct den_case { const char* op; int prof; int p[9]; int hash; int tail[2]; };
static const struct den_case den_cases[] = {
  // fc: m, k, n, bias, act
  {"fc", 1, {5, 33, 40, 1, 1}}, {"fc", 2, {3, 16, 6, 0, 0}}, {"fc", 1, {2, 24, 70, 1, 0}}, {"fc", 2, {17, 64, 16, 1, 2}},
  {"fc", 1, {32, 128, 40, 1, 0}, 1},
  // conv: h, w, c, oc, k, stride, same, act
  {"conv", 1, {7, 7, 5, 6, 3, 1, 1, 0}}, {"conv", 2, {6, 6, 8, 16, 1, 1, 1, 1}}, {"conv", 1, {9, 8, 3, 8, 3, 2, 0, 0}},
  {"conv", 2, {8, 8, 12, 33, 3, 2, 1, 2}},
  // dw: h, w, c, mult, k, stride, same, act
  {"dw", 1, {8, 9, 16, 1, 3, 1, 1, 0}}, {"dw", 2, {9, 9, 20, 1, 3, 2, 1, 2}}, {"dw", 1, {6, 7, 5, 2, 3, 1, 0, 0}},
  {"dw", 1, {7, 8, 8, 1, 5, 1, 1, 0}}, {"dw", 2, {20, 20, 32, 1, 3, 1, 1, 0}, 1},
  // avgpool: h, w, c, k, stride, same, act, nan (NaN every 37th input)
  {"avgpool", 1, {7, 9, 20, 3, 1, 1}}, {"avgpool", 2, {8, 8, 16, 2, 2, 0}},
  // binary: op (0 add, 1 sub, 2 mul, 3 div, 4 sqdiff, 5 max, 6 min), act, rank a, a dims [3], rank b, b dims [3]
  {"bin", 1, {0, 1, 2, 4, 37, 0, 2, 4, 37}}, {"bin", 2, {1, 0, 2, 4, 37, 0, 1, 1, 0}}, {"bin", 1, {2, 0, 1, 1, 0, 0, 2, 4, 37}},
  {"bin", 1, {3, 1, 2, 4, 37, 0, 2, 4, 37}}, {"bin", 2, {3, 0, 2, 4, 37, 0, 1, 37, 0}}, {"bin", 1, {4, 0, 2, 4, 37, 0, 2, 4, 37}},
  {"bin", 1, {5, 0, 1, 1, 0, 0, 2, 4, 37}}, {"bin", 1, {5, 0, 2, 4, 37, 0, 2, 4, 37}}, {"bin", 2, {6, 0, 2, 4, 1, 0, 2, 4, 37}},
  {"bin", 1, {6, 0, 2, 4, 37, 0, 2, 4, 37}}, {"bin", 1, {2, 0, 2, 3, 6000, 0, 2, 3, 6000}, 1},
  // unary: which (0 neg, 1 square, 2 floor, 3 ceil, 4 round, 5 relu, 6 relu6, 7 relu_n1_to_1), n
  {"unary", 1, {0, 299}}, {"unary", 2, {1, 299}}, {"unary", 1, {2, 299}}, {"unary", 1, {3, 299}}, {"unary", 1, {4, 299}},
  {"unary", 1, {5, 299}}, {"unary", 2, {6, 299}}, {"unary", 1, {7, 299}},
  // prelu: rows, channels (alpha [channels])
  {"prelu", 1, {4, 37}}, {"prelu", 2, {3, 20}},
  // reduce over the last axis: mean, rows, columns
  {"reduce", 1, {1, 5, 64}}, {"reduce", 1, {0, 3, 7}}, {"reduce", 2, {1, 4, 1000}},
  // qd8 fully connected (qcint8 filter): m, k, n, bias
  {"qd8", 2, {16, 128, 24, 1}}, {"qd8", 1, {5, 33, 40, 1}},
  // bmm: batches, m, k, n, adj_y (m <= 4 with adj_y: the port's small-M kernel)
  {"bmm", 1, {2, 3, 64, 37, 1}}, {"bmm", 2, {2, 5, 33, 17, 0}}, {"bmm", 1, {1, 16, 32, 64, 0}},
  // softmax: rows, n
  {"softmax", 1, {3, 64}}, {"softmax", 2, {2, 300}},
  // (2026-12-26) avgpool with relu and NaNs (the decomposed 5x5), a 1x1 pool (the delegate's clamp: a copy)
  {"avgpool", 1, {6, 6, 21, 5, 1, 1, 1, 1}}, {"avgpool", 1, {5, 6, 7, 1, 1, 1, 0, 0}},
  // maxpool: h, w, c, kh, kw, stride, same, act, nan (1x1: the delegate's clamp, a copy without an activation)
  {"maxpool", 1, {7, 9, 20, 3, 3, 1, 1, 0, 0}}, {"maxpool", 2, {8, 8, 16, 2, 2, 2, 0, 0, 0}}, {"maxpool", 1, {9, 9, 24, 4, 4, 1, 1, 1, 0}, 1},
  {"maxpool", 1, {6, 6, 21, 5, 5, 1, 1, 1, 1}, 1}, {"maxpool", 1, {11, 10, 13, 5, 4, 2, 1, 0, 0}}, {"maxpool", 1, {5, 6, 7, 1, 1, 1, 1, 0, 0}},
  {"maxpool", 1, {5, 6, 7, 1, 1, 1, 1, 1, 0}}, {"maxpool", 2, {8, 8, 16, 3, 3, 2, 1, 0, 1}},
  // fcdyn (dynamic filter): m, k, n, bias (0 none, 1 static, 2 dynamic), act
  {"fcdyn", 1, {1, 64, 16, 1, 0}}, {"fcdyn", 2, {3, 33, 40, 2, 1}}, {"fcdyn", 1, {4, 128, 130, 0, 0}, 1}, {"fcdyn", 1, {2, 7, 5, 1, 0}},
  {"fcdyn", 2, {9, 40, 17, 1, 0}},
  // tconv: h, w, c, oc, k, stride, same, act, bias
  {"tconv", 1, {5, 6, 8, 16, 3, 2, 1, 0, 1}}, {"tconv", 2, {4, 4, 3, 5, 3, 2, 1, 1, 1}}, {"tconv", 1, {4, 6, 5, 9, 2, 2, 0, 0, 0}},
  {"tconv", 2, {5, 5, 8, 12, 3, 1, 1, 0, 1}}, {"tconv", 1, {4, 4, 6, 4, 2, 3, 0, 0, 1}}, {"tconv", 1, {7, 7, 4, 3, 5, 2, 1, 1, 0}},
  {"tconv", 2, {24, 24, 16, 8, 3, 1, 1, 0, 1}, 1}, {"tconv", 1, {20, 20, 32, 16, 4, 2, 1, 1, 1}, 1}, {"tconv", 1, {17, 13, 12, 7, 3, 2, 1, 2, 0}, 1},
  // rednd: op (0 sum, 1 mean, 2 max, 3 min), dims [4], axis mask, nan
  {"rednd", 1, {0, 2, 5, 6, 7, 6, 0}}, {"rednd", 2, {1, 2, 5, 6, 7, 5, 0}}, {"rednd", 1, {1, 1, 9, 9, 40, 6, 0}},
  {"rednd", 1, {0, 4, 1, 33, 1, 2, 0}}, {"rednd", 1, {2, 2, 5, 6, 7, 10, 1}}, {"rednd", 2, {3, 2, 5, 6, 7, 1, 0}},
  {"rednd", 1, {2, 1, 1, 3, 200, 8, 1}}, {"rednd", 1, {3, 1, 2, 3, 130, 10, 0}}, {"rednd", 1, {1, 2, 3, 4, 5, 15, 0}},
  {"rednd", 2, {0, 1, 3, 20, 70, 2, 0}},
  // (2026-12-26 b) resize: h, w, c, out h, out w, mode (0 legacy, 1 align_corners, 2 half_pixel_centers), nan; 2 images
  {"resize", 1, {4, 5, 3, 8, 10, 0, 0}}, {"resize", 2, {5, 4, 8, 7, 9, 1, 0}}, {"resize", 0, {6, 6, 16, 3, 4, 2, 0}},
  {"resize", 1, {10, 8, 33, 23, 17, 2, 1}}, {"resize", 0, {9, 7, 12, 4, 2, 0, 1}}, {"resize", 2, {1, 1, 6, 4, 5, 1, 0}},
  {"resize", 0, {16, 16, 32, 32, 32, 2, 0}, 1}, {"resize", 1, {3, 3, 5, 3, 3, 1, 1}},
  // binc: MAXIMUM / MINIMUM with a static scalar (XNNPACK: a clamp): op (5 max, 6 min), constant index, scalar first, n, nan
  {"binc", 1, {5, 1, 0, 299, 0}}, {"binc", 0, {5, 0, 1, 299, 1}}, {"binc", 2, {6, 2, 0, 299, 1}}, {"binc", 1, {6, 3, 1, 299, 0}},
  // ops followed by a tail that XNNPACK merges into their bounds (pools: maxps(acc, min); the sse GEMMs likewise)
  {"avgpool", 1, {8, 8, 16, 2, 2, 0, 0, 0}, 0, {1, 0}}, {"avgpool", 1, {7, 9, 20, 3, 1, 1, 0, 1}, 0, {8, 0}},
  {"maxpool", 1, {8, 8, 16, 2, 2, 2, 0, 0, 0}, 0, {2, 0}}, {"maxpool", 2, {7, 9, 20, 3, 3, 1, 1, 0, 1}, 0, {4, 1}},
  {"maxpool", 1, {6, 6, 21, 5, 5, 1, 1, 0, 0}, 1, {5, 0}}, {"avgpool", 1, {8, 7, 12, 1, 1, 1, 1, 0}, 0, {3, 0}},
  {"conv", 1, {6, 6, 2, 8, 1, 1, 1, 0}, 0, {1, 0}}, {"fc", 1, {6, 2, 24, 1, 0}, 0, {5, 0}},
  {"tconv", 1, {5, 4, 2, 12, 3, 2, 1, 0, 1}, 0, {5, 0}}, {"dw", 1, {6, 6, 16, 1, 3, 1, 1, 0}, 0, {1, 0}},
  // quant: QUANTIZE f32 -> int8 / uint8 (xnn_unary_convert; recorded as the integers): scale index, zero point, uint8,
  // n, nan (ties at every 7th, out-of-range values at every 11th input)
  {"quant", 0, {0, 3, 0, 1031, 1}}, {"quant", 1, {1, -128, 0, 299, 0}}, {"quant", 2, {2, 0, 0, 299, 1}},
  {"quant", 0, {3, 128, 1, 517, 1}}, {"quant", 0, {4, 7, 1, 299, 0}},
  // (2026-12-26 c) cast16: CAST f32 -> f16 of a dynamic input (xnn_unary_convert; recorded as the half's bits): n, nan
  // (the cast16_specials at every 13th input: infinities, values around 65504 / 65520, halfway cases, signed zeros)
  {"cast16", 1, {299, 1}}, {"cast16", 2, {1031, 1}}, {"cast16", 1, {517, 0}},
  // q16: QUANTIZE f16 -> int8 / uint8 of every f16 (input i holds the bits i): scale index, zero point, uint8
  {"q16", 0, {0, 0, 0}, 1}, {"q16", 0, {1, -3, 0}, 1}, {"q16", 0, {2, 131, 1}, 1}, {"q16", 0, {3, 0, 0}, 1},
  {"q16", 0, {4, 50, 1}, 1}, {"q16", 0, {5, -100, 0}, 1},
  // f16un: f16 operators of the odml.swiglu lowering over every f16: 0 sigmoid, 1 approximate GELU, 2 multiply (by a
  // random half, NaN for odd bits); recorded as the half's bits
  {"f16un", 0, {1}, 1}, {"f16un", 0, {0}, 1}, {"f16un", 0, {2}, 1},
  // mpargmax: MediaPipe MaxPoolingWithArgmax2D (xnn_define_argmax_pooling_2d): h, w, c, ph, pw, same (ties at every
  // 5th input); the values, then the indices
  {"mpargmax", 1, {8, 8, 5, 2, 2, 0}}, {"mpargmax", 1, {7, 9, 3, 2, 2, 1}}, {"mpargmax", 1, {4, 4, 3, 1, 1, 0}},
  {"mpargmax", 2, {9, 9, 16, 3, 3, 1}, 1},
  // mpdeconv: MediaPipe Convolution2DTransposeBias (xnn_define_deconvolution_2d, CalculateTransposeConvPaddings):
  // h, w, c, oc, kh, kw, stride, same
  {"mpdeconv", 2, {5, 5, 8, 16, 3, 3, 2, 1}, 1}, {"mpdeconv", 1, {4, 6, 3, 5, 2, 2, 2, 0}}, {"mpdeconv", 2, {6, 5, 4, 3, 3, 3, 3, 0}, 1},
  {"mpdeconv", 1, {9, 7, 2, 7, 3, 2, 2, 0}, 1},
  // qd8 with NaN / inf in the rows: m, k, n, bias, nan (1 one NaN per row, 2 NaN / +-inf at every 13th, 3 NaN at the
  // row start and on odd rows -NaN at the end), int4 filter (qcint4)
  {"qd8", 2, {3, 64, 20, 1, 1, 0}}, {"qd8", 2, {5, 33, 40, 1, 2, 0}}, {"qd8", 2, {16, 128, 24, 1, 3, 0}, 1}, {"qd8", 2, {2, 1000, 8, 1, 1, 0}},
  {"qd8", 2, {3, 64, 20, 1, 1, 1}}, {"qd8", 2, {5, 34, 40, 1, 2, 1}}, {"qd8", 2, {2, 1000, 8, 1, 3, 1}},
  // odml: an odml composite of a golden model (odml_models), lowered by the delegate's own code: model, nan (a NaN
  // at v[0] of an attention)
  {"odml", 0, {0, 0}}, {"odml", 0, {1, 0}}, {"odml", 0, {2, 0}}, {"odml", 0, {3, 0}}, {"odml", 0, {4, 0}},
  {"odml", 0, {5, 1}}, {"odml", 0, {6, 0}}, {"odml", 0, {7, 0}},
};
enum { NDEN = sizeof(den_cases) / sizeof(den_cases[0]) };

// The case's tail: OUT of the op becomes an internal value and the tail node (defined in run_subgraph) writes the
// external output. Kinds: 1 relu, 2 relu6, 3 relu_n1_to_1 (clamps), 4 maximum(x, c), 5 maximum(c, x), 6 minimum(x, c),
// 7 minimum(c, x) (static scalar c, rank 1), 8 relu then relu6. Constants: 0, -0, 6, -1.
static int g_tail, g_tailc; static uint32_t g_tail_out = XNN_INVALID_VALUE_ID, g_tail_in; static size_t g_tail_rank, g_tail_dims[6];
static float g_tail_scalar[16];
static uint32_t out_value(xnn_subgraph_t sg, size_t rank, const size_t* d, uint32_t id) {
  if (!g_tail) return ext_value(sg, rank, d, id, XNN_VALUE_FLAG_EXTERNAL_OUTPUT);
  uint32_t v; if (xnn_define_tensor_value(sg, xnn_datatype_fp32, rank, d, NULL, XNN_INVALID_VALUE_ID, 0, &v)) abort();
  g_tail_out = id; g_tail_in = v; g_tail_rank = rank; memcpy(g_tail_dims, d, rank * sizeof(size_t)); return v;
}
static void add_tail(xnn_subgraph_t sg) {
  if (!g_tail || g_tail_out == XNN_INVALID_VALUE_ID) return;
  uint32_t o = ext_value(sg, g_tail_rank, g_tail_dims, g_tail_out, XNN_VALUE_FLAG_EXTERNAL_OUTPUT);
  g_tail_out = XNN_INVALID_VALUE_ID;
  static const float cs[4] = {0.0f, -0.0f, 6.0f, -1.0f};
  union xnn_unary_params up; memset(&up, 0, sizeof up);
  if (g_tail <= 3 || g_tail == 8) {
    uint32_t mid = o;
    if (g_tail == 8 && xnn_define_tensor_value(sg, xnn_datatype_fp32, g_tail_rank, g_tail_dims, NULL, XNN_INVALID_VALUE_ID, 0, &mid)) abort();
    up.clamp.min = g_tail == 3 ? -1.0f : 0.0f; up.clamp.max = g_tail == 2 ? 6.0f : g_tail == 3 ? 1.0f : INFINITY;
    if (xnn_define_unary(sg, xnn_unary_clamp, &up, g_tail_in, mid, 0)) abort();
    if (g_tail == 8) { up.clamp.min = 0.0f; up.clamp.max = 6.0f; if (xnn_define_unary(sg, xnn_unary_clamp, &up, mid, o, 0)) abort(); }
    return;
  }
  size_t sd[1] = {1}; g_tail_scalar[0] = cs[g_tailc];
  uint32_t c = const_value(sg, 1, sd, g_tail_scalar);
  enum xnn_binary_operator op = g_tail <= 5 ? xnn_binary_maximum : xnn_binary_minimum;
  int first = g_tail == 5 || g_tail == 7;
  if (xnn_define_binary(sg, op, NULL, first ? c : g_tail_in, first ? g_tail_in : c, o, 0)) abort();
}

static int same_out(int in, int k, int st, int same) { return same ? (in + st - 1) / st : (in - k) / st + 1; }

// (2026-12-26 c) the odml composites of golden models (tests/golden/<name>.tflite): kind (0 rms_norm, 1 swiglu, 2
// scaled_dot_product_attention), inputs, TfLiteType per tensor (1 float32, 10 float16; inputs then the output), ranks,
// dimensions, and the node's attributes (the composite's flexbuffer or the custom op's options) as hex.
struct odml_model { const char* name; int kind, ni, types[5], ranks[5], dims[20]; const char* attrs; };
static const struct odml_model odml_models[] = {
  {"odml_composites/swiglu_fp16_silu_2x4x96", 1, 1, {10, 10}, {3, 3}, {2, 4, 96, 2, 4, 48},
   "61637469766174696F6E000473696C7500676174655F73697A6500021C0C02010215301404042401"},
  {"odml_composites/swiglu_fp16_gelu_tanh_4x80", 1, 1, {10, 10}, {2, 2}, {4, 80, 4, 40},
   "61637469766174696F6E000967656C755F74616E680001170101010F14022401"},
  {"odml_composites/swiglu_fp16_silu_two_3x37", 1, 2, {10, 10, 10}, {2, 2, 2}, {3, 37, 3, 37, 3, 37},
   "61637469766174696F6E000473696C750001120101010A14022401"},
  {"odml_composites/rms_norm_NativeFP16WithWeight", 0, 2, {10, 10, 10}, {2, 1, 2}, {3, 40, 40, 3, 40},
   "657073696C6F6E0001090000000000000700000000000000010000000000000001000000000000008DEDB5A0F7C6B03E0F092701"},
  {"odml_composites/sdpa_CustomOpMQA", 2, 4, {1, 1, 1, 1, 1}, {4, 4, 4, 4, 4},
   {1, 1, 32, 4, 1, 64, 1, 4, 1, 64, 1, 4, 1, 1, 1, 64, 1, 1, 32, 4}, "7363616C650001070100000001000000010000000000003F0E052601"},
  {"xnn_f32_odml_sdpa_mha_1x1x8x16_s32", 2, 4, {1, 1, 1, 1, 1}, {4, 4, 4, 4, 4},
   {1, 1, 8, 16, 1, 32, 8, 16, 1, 32, 8, 16, 1, 1, 1, 32, 1, 1, 8, 16}, "7363616C650001070100000001000000010000000000803E0E052601"},
  {"xnn_f32_odml_sdpa_default_scale_1x2x4x128_g1_s17", 2, 4, {1, 1, 1, 1, 1}, {4, 4, 4, 4, 4},
   {1, 2, 4, 128, 1, 17, 1, 128, 1, 17, 1, 128, 1, 1, 2, 17, 1, 2, 4, 128}, "00000100002401"},
  {"odml_composites/swiglu_fp16_gelu_3x70", 1, 1, {10, 10}, {2, 2}, {3, 70, 3, 35},
   "61637469766174696F6E000467656C750001120101010A14022401"},
};
int odml_lower(xnn_subgraph_t sg, int kind, int ni, const int* types, const int* ranks, const int* dims, const uint8_t* attrs,
               size_t attrs_size);
static int odml_elements(const struct odml_model* m, int t) {
  int off = 0; for (int i = 0; i < t; i++) off += m->ranks[i];
  int n = 1; for (int r = 0; r < m->ranks[t]; r++) n *= m->dims[off + r]; return n;
}

// Output element count of a case.
static int den_count(const struct den_case* c) {
  const int* p = c->p;
  if (!strcmp(c->op, "fc") || !strcmp(c->op, "qd8")) return p[0] * p[2];
  if (!strcmp(c->op, "cast16")) return p[0];
  if (!strcmp(c->op, "q16") || !strcmp(c->op, "f16un")) return 65536;
  if (!strcmp(c->op, "mpargmax")) return 2 * same_out(p[0], p[3], p[3], p[5]) * same_out(p[1], p[4], p[4], p[5]) * p[2];
  if (!strcmp(c->op, "mpdeconv")) return (p[7] ? p[0] * p[6] : (p[0] - 1) * p[6] + p[4]) * (p[7] ? p[1] * p[6] : (p[1] - 1) * p[6] + p[5]) * p[3];
  if (!strcmp(c->op, "odml")) return odml_elements(&odml_models[p[0]], odml_models[p[0]].ni);
  if (!strcmp(c->op, "conv")) return same_out(p[0], p[4], p[5], p[6]) * same_out(p[1], p[4], p[5], p[6]) * p[3];
  if (!strcmp(c->op, "dw")) return same_out(p[0], p[4], p[5], p[6]) * same_out(p[1], p[4], p[5], p[6]) * p[2] * p[3];
  if (!strcmp(c->op, "avgpool")) return same_out(p[0], p[3], p[4], p[5]) * same_out(p[1], p[3], p[4], p[5]) * p[2];
  if (!strcmp(c->op, "maxpool")) return same_out(p[0], p[3], p[5], p[6]) * same_out(p[1], p[4], p[5], p[6]) * p[2];
  if (!strcmp(c->op, "fcdyn")) return p[0] * p[2];
  if (!strcmp(c->op, "tconv")) return (p[6] ? p[0] * p[5] : (p[0] - 1) * p[5] + p[4]) * (p[6] ? p[1] * p[5] : (p[1] - 1) * p[5] + p[4]) * p[3];
  if (!strcmp(c->op, "rednd")) { int n = 1; for (int i = 0; i < 4; i++) n *= (p[5] >> i & 1) ? 1 : p[1 + i]; return n; }
  if (!strcmp(c->op, "bin")) {
    int ra = p[2], rb = p[6], ro = ra > rb ? ra : rb, n = 1;
    for (int i = 0; i < ro; i++) {
      int ia = i - (ro - ra), ib = i - (ro - rb), da = ia >= 0 ? p[3 + ia] : 1, db = ib >= 0 ? p[7 + ib] : 1;
      n *= da > db ? da : db;
    }
    return n;
  }
  if (!strcmp(c->op, "unary")) return p[1];
  if (!strcmp(c->op, "resize")) return 2 * p[3] * p[4] * p[2];
  if (!strcmp(c->op, "binc") || !strcmp(c->op, "quant")) return p[3];
  if (!strcmp(c->op, "prelu")) return p[0] * p[1];
  if (!strcmp(c->op, "reduce")) return p[1];
  if (!strcmp(c->op, "bmm")) return p[0] * p[1] * p[3];
  return p[0] * p[1]; // softmax
}

static const float cast16_specials[12] = {INFINITY, -INFINITY, 65504.0f, -65504.0f, 65519.996f, 65520.0f, -65536.0f,
                                           0.0f, -0.0f, 2.98023224e-8f, 5.96046448e-8f, 8.94069672e-8f};
static uint8_t hexv(char ch) { return (uint8_t)(ch <= '9' ? ch - '0' : (ch | 32) - 'a' + 10); }

// The (2026-12-26 c) cases; 1 when c is one of them (y written).
static int den_run_c(const struct den_case* c, xnn_subgraph_t sg, float* y) {
  const int* p = c->p; const int prof = c->prof;
  if (!strcmp(c->op, "cast16")) {
    int n = p[0]; float* x = den_fill(n, prof, 0);
    for (int i = 5; i < n; i += 13) { const float v = cast16_specials[next() % 12]; x[i] = v * ((next() & 1) ? 1.0f : 1.0f + 1.0f / 2048); }
    if (p[1]) nan_fill(x, n);
    size_t d[1] = {n}; uint32_t in = IN0(1, d), out; uint16_t* h = calloc((size_t)n + 64, 2);
    if (xnn_define_tensor_value(sg, xnn_datatype_fp16, 1, d, NULL, 1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &out)) abort();
    if (xnn_define_unary(sg, xnn_unary_convert, NULL, in, out, 0)) abort();
    void* ptrs[2] = {x, h}; run_subgraph(sg, 2, ptrs);
    for (int i = 0; i < n; i++) y[i] = (float)h[i];
    free(x); free(h); return 1;
  }
  if (!strcmp(c->op, "q16")) {
    static const float scales[6] = {0.0123f, 0.5f, 1.0f / 128, 1e-5f, 100.0f, 3e-5f};
    const int n = 65536; uint16_t* h = calloc((size_t)n + 64, 2); for (int i = 0; i < n; i++) h[i] = (uint16_t)i;
    size_t d[1] = {n}; uint32_t in, out;
    if (xnn_define_tensor_value(sg, xnn_datatype_fp16, 1, d, NULL, 0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &in)) abort();
    if (xnn_define_quantized_tensor_value(sg, p[2] ? xnn_datatype_quint8 : xnn_datatype_qint8, p[1], scales[p[0]], 1, d, NULL, 1,
                                          XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &out)) abort();
    if (xnn_define_unary(sg, xnn_unary_convert, NULL, in, out, 0)) abort();
    uint8_t* q = calloc((size_t)n + 64, 1);
    void* ptrs[2] = {h, q}; run_subgraph(sg, 2, ptrs);
    for (int i = 0; i < n; i++) y[i] = p[2] ? (float)q[i] : (float)(int8_t)q[i];
    free(h); free(q); return 1;
  }
  if (!strcmp(c->op, "f16un")) {
    const int n = 65536; uint16_t* a = calloc((size_t)n + 64, 2); uint16_t* b = calloc((size_t)n + 64, 2); uint16_t* o = calloc((size_t)n + 64, 2);
    for (int i = 0; i < n; i++) { a[i] = (uint16_t)i; b[i] = (uint16_t)(next() >> 16); if (b[i] & 1) b[i] |= 0x7E00; }  // half NaNs
    size_t d[1] = {n}; uint32_t ia, ib, out;
    if (xnn_define_tensor_value(sg, xnn_datatype_fp16, 1, d, NULL, 0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &ia)) abort();
    if (p[0] == 2) {
      if (xnn_define_tensor_value(sg, xnn_datatype_fp16, 1, d, NULL, 1, XNN_VALUE_FLAG_EXTERNAL_INPUT, &ib)) abort();
      if (xnn_define_tensor_value(sg, xnn_datatype_fp16, 1, d, NULL, 2, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &out)) abort();
      if (xnn_define_binary(sg, xnn_binary_multiply, NULL, ia, ib, out, 0)) abort();
      void* ptrs[3] = {a, b, o}; run_subgraph(sg, 3, ptrs);
    } else {
      if (xnn_define_tensor_value(sg, xnn_datatype_fp16, 1, d, NULL, 1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &out)) abort();
      if (xnn_define_unary(sg, p[0] ? xnn_unary_approxgelu : xnn_unary_sigmoid, NULL, ia, out, 0)) abort();
      void* ptrs[2] = {a, o}; run_subgraph(sg, 2, ptrs);
    }
    for (int i = 0; i < n; i++) y[i] = (float)o[i];
    free(a); free(b); free(o); return 1;
  }
  if (!strcmp(c->op, "mpargmax")) {
    int h = p[0], w = p[1], ch = p[2], ph = p[3], pw = p[4], same = p[5];
    int oh = same_out(h, ph, ph, same), ow = same_out(w, pw, pw, same), n = oh * ow * ch;
    float* x = den_fill(h * w * ch, prof, 0);
    for (int i = 4; i < h * w * ch; i += 5) x[i] = rintf(uniform(-2.0f, 2.0f));
    size_t xd[4] = {1, h, w, ch}, od[4] = {1, oh, ow, ch}; uint32_t in = IN0(4, xd), ov, oi;
    ov = ext_value(sg, 4, od, 1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT); oi = ext_value(sg, 4, od, 2, XNN_VALUE_FLAG_EXTERNAL_OUTPUT);
    if (xnn_define_argmax_pooling_2d(sg, 0, 0, 0, 0, ph, pw, in, ov, oi, same ? XNN_FLAG_TENSORFLOW_SAME_PADDING : 0)) abort();
    uint32_t* idx = calloc((size_t)n + 64, 4);
    void* ptrs[3] = {x, y, idx}; run_subgraph(sg, 3, ptrs);
    for (int i = 0; i < n; i++) y[n + i] = (float)idx[i];
    free(x); free(idx); return 1;
  }
  if (!strcmp(c->op, "mpdeconv")) {
    int h = p[0], w = p[1], ch = p[2], oc = p[3], kh = p[4], kw = p[5], st = p[6], same = p[7];
    int oh = same ? h * st : (h - 1) * st + kh, ow = same ? w * st : (w - 1) * st + kw;
    float* x = den_fill(h * w * ch, prof, 0); float* f = den_fill(oc * kh * kw * ch, prof, 1); float* b = den_fill(oc, prof, 2);
    int pt = 0, pb = 0, pl = 0, pr = 0;
    if (same) {
      int th = (h - 1) * st + kh - oh, tw = (w - 1) * st + kw - ow; th = th > 0 ? th : 0; tw = tw > 0 ? tw : 0;
      pt = th / 2; pb = th - pt; pl = tw / 2; pr = tw - pl;
    }
    int ah = same ? 0 : (oh - kh) % st, aw = same ? 0 : (ow - kw) % st;
    size_t xd[4] = {1, h, w, ch}, fd[4] = {oc, kh, kw, ch}, bd[1] = {oc}, od[4] = {1, oh, ow, oc};
    uint32_t in = IN0(4, xd), out = OUT(4, od, 1), fid = const_value(sg, 4, fd, f), bid = const_value(sg, 1, bd, b);
    if (xnn_define_deconvolution_2d(sg, pt, pr, pb, pl, ah, aw, kh, kw, st, st, 1, 1, 1, ch, oc, -INFINITY, INFINITY, in, fid, bid, out, 0)) abort();
    void* ptrs[2] = {x, y}; run_subgraph(sg, 2, ptrs); free(x); free(f); free(b); return 1;
  }
  if (!strcmp(c->op, "odml")) {
    const struct odml_model* m = &odml_models[p[0]];
    uint8_t attrs[256]; size_t na = strlen(m->attrs) / 2;
    for (size_t i = 0; i < na; i++) attrs[i] = (uint8_t)(hexv(m->attrs[2 * i]) << 4 | hexv(m->attrs[2 * i + 1]));
    if (odml_lower(sg, m->kind, m->ni, m->types, m->ranks, m->dims, attrs, na)) abort();
    void* ptrs[6]; int nout = odml_elements(m, m->ni);
    for (int i = 0; i < m->ni; i++) {
      int n = odml_elements(m, i);
      if (m->types[i] == 10) {
        uint16_t* h = calloc((size_t)n + 64, 2);
        for (int e = 0; e < n; e++) { const uint32_t r = next(); h[e] = (uint16_t)((r & 0x8000u) | ((10u + (r >> 16) % 7u) << 10) | (next() & 0x3FFu)); }
        ptrs[i] = h;
      } else {
        float* x = padded(n);
        for (int e = 0; e < n; e++) x[e] = m->kind == 2 && i == 3 ? (next() % 10 < 3 ? (float)(-0.7 * 3.4028234663852886e38) : 0.0f) : uniform(-2.0f, 2.0f);
        if (p[1] && i == 2) x[0] = from_bits(0x7FC01234u);  // one NaN in v: one NaN product in each chain it reaches
        ptrs[i] = x;
      }
    }
    void* o = calloc((size_t)nout + 64, 4); ptrs[m->ni] = o;
    run_subgraph(sg, m->ni + 1, ptrs);
    for (int e = 0; e < nout; e++) y[e] = m->types[m->ni] == 10 ? (float)((uint16_t*)o)[e] : ((float*)o)[e];
    for (int i = 0; i <= m->ni; i++) free(ptrs[i]);
    return 1;
  }
  return 0;
}

static void den_run(int ci, float* y) {
  const struct den_case* c = &den_cases[ci];
  const int* p = c->p; const int prof = c->prof;
  s = 31337u + 101u * (uint32_t)ci;
  g_tail = c->tail[0]; g_tailc = c->tail[1]; g_tail_out = XNN_INVALID_VALUE_ID;
  xnn_subgraph_t sg; if (xnn_create_subgraph(8, 0, &sg)) abort();
  if (den_run_c(c, sg, y)) return;
  if (!strcmp(c->op, "resize")) {
    // VisitResizeBilinearNode: align_corners -> ALIGN_CORNERS, else no half_pixel_centers -> TENSORFLOW_LEGACY_MODE.
    int h = p[0], w = p[1], ch = p[2], oh = p[3], ow = p[4], mode = p[5];
    float* x = den_fill(2 * h * w * ch, prof, 0);
    if (p[6]) nan_fill(x, 2 * h * w * ch);
    size_t xd[4] = {2, h, w, ch}, od[4] = {2, oh, ow, ch};
    uint32_t in = IN0(4, xd), out = OUT(4, od, 1);
    uint32_t fl = mode == 1 ? XNN_FLAG_ALIGN_CORNERS : mode == 0 ? XNN_FLAG_TENSORFLOW_LEGACY_MODE : 0;
    if (xnn_define_static_resize_bilinear_2d(sg, oh, ow, in, out, fl)) abort();
    void* ptrs[2] = {x, y}; run_subgraph(sg, 2, ptrs); free(x); return;
  }
  if (!strcmp(c->op, "quant")) {
    static const float scales[5] = {0.05f, 0.0078125f, 1.0f / 3.0f, 0.02f, 2.5f};
    int n = p[3]; const float sc = scales[p[0]]; float* x = den_fill(n, prof, 0);
    for (int i = 1; i < n; i += 7) x[i] = (rintf(uniform(-300.0f, 300.0f)) + 0.5f) * sc;
    for (int i = 3; i < n; i += 11) x[i] = uniform(-1e6f, 1e6f);
    if (p[4]) nan_fill(x, n);
    size_t d[1] = {n}; uint32_t in = IN0(1, d), out;
    if (xnn_define_quantized_tensor_value(sg, p[2] ? xnn_datatype_quint8 : xnn_datatype_qint8, p[1], sc, 1, d, NULL, 1,
                                          XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &out)) abort();
    if (xnn_define_unary(sg, xnn_unary_convert, NULL, in, out, 0)) abort();
    uint8_t* q = calloc((size_t)n + 64, 1);
    void* ptrs[2] = {x, q}; run_subgraph(sg, 2, ptrs);
    for (int i = 0; i < n; i++) y[i] = p[2] ? (float)q[i] : (float)(int8_t)q[i];
    free(x); free(q); return;
  }
  if (!strcmp(c->op, "binc")) {
    static const float cs[4] = {0.0f, -0.0f, 6.0f, -1.0f};
    static float sc[16];
    int n = p[3]; float* x = den_fill(n, prof, 0);
    if (p[4]) nan_fill(x, n);
    sc[0] = cs[p[1]];
    size_t d[1] = {n}, sd[1] = {1};
    uint32_t in = IN0(1, d), out = OUT(1, d, 1), cid = const_value(sg, 1, sd, sc);
    if (xnn_define_binary(sg, p[0] == 5 ? xnn_binary_maximum : xnn_binary_minimum, NULL, p[2] ? cid : in, p[2] ? in : cid, out, 0)) abort();
    void* ptrs[2] = {x, y}; run_subgraph(sg, 2, ptrs); free(x); return;
  }
  if (!strcmp(c->op, "fc")) {
    int m = p[0], k = p[1], n = p[2];
    float* x = den_fill(m * k, prof, 0); float* w = den_fill(n * k, prof, 1); float* b = p[3] ? den_fill(n, prof, 2) : NULL;
    size_t xd[2] = {m, k}, wd[2] = {n, k}, bd[1] = {n}, od[2] = {m, n};
    uint32_t in = IN0(2, xd), out = OUT(2, od, 1), wid = const_value(sg, 2, wd, w), bid = b ? const_value(sg, 1, bd, b) : XNN_INVALID_VALUE_ID;
    if (xnn_define_fully_connected(sg, act_lo[p[4]], act_hi[p[4]], in, wid, bid, out, 0)) abort();
    void* ptrs[2] = {x, y}; run_subgraph(sg, 2, ptrs); free(x); free(w); free(b); return;
  }
  if (!strcmp(c->op, "conv") || !strcmp(c->op, "dw")) {
    const int dw = !strcmp(c->op, "dw");
    int h = p[0], w = p[1], ch = p[2], kk = p[4], st = p[5], same = p[6], act = p[7];
    int oc = dw ? ch * p[3] : p[3], oh = same_out(h, kk, st, same), ow = same_out(w, kk, st, same);
    float* x = den_fill(h * w * ch, prof, 0); float* f = den_fill(oc * kk * kk * (dw ? 1 : ch), prof, 1); float* b = den_fill(oc, prof, 2);
    size_t xd[4] = {1, h, w, ch}, od[4] = {1, oh, ow, oc}, bd[1] = {oc};
    size_t fd[4] = {dw ? 1 : oc, kk, kk, dw ? oc : ch};
    uint32_t in = IN0(4, xd), out = OUT(4, od, 1), fid = const_value(sg, 4, fd, f), bid = const_value(sg, 1, bd, b);
    uint32_t fl = same ? XNN_FLAG_TENSORFLOW_SAME_PADDING : 0;
    enum xnn_status e = dw
      ? xnn_define_depthwise_convolution_2d(sg, 0, 0, 0, 0, kk, kk, st, st, 1, 1, p[3], ch, act_lo[act], act_hi[act], in, fid, bid, out, fl)
      : xnn_define_convolution_2d(sg, 0, 0, 0, 0, kk, kk, st, st, 1, 1, 1, ch, oc, act_lo[act], act_hi[act], in, fid, bid, out, fl);
    if (e) abort();
    void* ptrs[2] = {x, y}; run_subgraph(sg, 2, ptrs); free(x); free(f); free(b); return;
  }
  if (!strcmp(c->op, "avgpool") || !strcmp(c->op, "maxpool")) {
    const int mx = !strcmp(c->op, "maxpool");
    int h = p[0], w = p[1], ch = p[2], kh = p[3], kw = mx ? p[4] : p[3], st = mx ? p[5] : p[4], same = mx ? p[6] : p[5];
    int act = mx ? p[7] : p[6], nan = mx ? p[8] : p[7];
    float* x = den_fill(h * w * ch, prof, 0);
    if (nan) nan_fill(x, h * w * ch);
    size_t xd[4] = {1, h, w, ch}, od[4] = {1, same_out(h, kh, st, same), same_out(w, kw, st, same), ch};
    uint32_t in = IN0(4, xd), out = OUT(4, od, 1);
    uint32_t fl = same ? XNN_FLAG_TENSORFLOW_SAME_PADDING : 0;
    enum xnn_status e;
    if (kh == 1 && kw == 1) {  // VisitMaxPool2DNode / VisitAveragePool2DNode: a clamp
      union xnn_unary_params up; memset(&up, 0, sizeof up); up.clamp.min = act_lo[act]; up.clamp.max = act_hi[act];
      e = xnn_define_unary(sg, xnn_unary_clamp, &up, in, out, 0);
    } else if (mx) e = xnn_define_max_pooling_2d(sg, 0, 0, 0, 0, kh, kw, st, st, 1, 1, act_lo[act], act_hi[act], in, out, fl);
    else e = xnn_define_average_pooling_2d(sg, 0, 0, 0, 0, kh, kw, st, st, act_lo[act], act_hi[act], in, out, fl);
    if (e) abort();
    void* ptrs[2] = {x, y}; run_subgraph(sg, 2, ptrs); free(x); return;
  }
  if (!strcmp(c->op, "fcdyn")) {
    int m = p[0], k = p[1], n = p[2];
    float* x = den_fill(m * k, prof, 0); float* w = den_fill(n * k, prof, 1); float* b = p[3] ? den_fill(n, prof, 2) : NULL;
    size_t xd[2] = {m, k}, wd[2] = {n, k}, bd[1] = {n}, od[2] = {m, n};
    uint32_t in = IN0(2, xd), wid = ext_value(sg, 2, wd, 1, XNN_VALUE_FLAG_EXTERNAL_INPUT);
    uint32_t bid = p[3] == 1 ? const_value(sg, 1, bd, b) : p[3] == 2 ? ext_value(sg, 1, bd, 2, XNN_VALUE_FLAG_EXTERNAL_INPUT) : XNN_INVALID_VALUE_ID;
    uint32_t out = OUT(2, od, p[3] == 2 ? 3 : 2);
    if (xnn_define_fully_connected(sg, act_lo[p[4]], act_hi[p[4]], in, wid, bid, out, 0)) abort();
    if (p[3] == 2) { void* ptrs[4] = {x, w, b, y}; run_subgraph(sg, 4, ptrs); }
    else { void* ptrs[3] = {x, w, y}; run_subgraph(sg, 3, ptrs); }
    free(x); free(w); free(b); return;
  }
  if (!strcmp(c->op, "tconv")) {
    // VisitTransposeConvNode / CalculateTransposeConvPaddings (TF SAME: top = total / 2; VALID: adjustments).
    int h = p[0], w = p[1], ch = p[2], oc = p[3], kk = p[4], st = p[5], same = p[6], act = p[7];
    int oh = same ? h * st : (h - 1) * st + kk, ow = same ? w * st : (w - 1) * st + kk;
    float* x = den_fill(h * w * ch, prof, 0); float* f = den_fill(oc * kk * kk * ch, prof, 1); float* b = p[8] ? den_fill(oc, prof, 2) : NULL;
    int th = same ? (h - 1) * st + kk - oh : 0, tw = same ? (w - 1) * st + kk - ow : 0;
    if (th < 0) th = 0;
    if (tw < 0) tw = 0;
    int pt = th / 2, pb = th - pt, pl = tw / 2, pr = tw - pl, ah = same ? 0 : (oh - kk) % st, aw = same ? 0 : (ow - kk) % st;
    size_t xd[4] = {1, h, w, ch}, fd[4] = {oc, kk, kk, ch}, bd[1] = {oc}, od[4] = {1, oh, ow, oc};
    uint32_t in = IN0(4, xd), out = OUT(4, od, 1), fid = const_value(sg, 4, fd, f), bid = b ? const_value(sg, 1, bd, b) : XNN_INVALID_VALUE_ID;
    if (xnn_define_deconvolution_2d(sg, pt, pr, pb, pl, ah, aw, kk, kk, st, st, 1, 1, 1, ch, oc, act_lo[act], act_hi[act], in, fid, bid, out, 0)) abort();
    void* ptrs[2] = {x, y}; run_subgraph(sg, 2, ptrs); free(x); free(f); free(b); return;
  }
  if (!strcmp(c->op, "rednd")) {
    static const enum xnn_reduce_operator ops[] = {xnn_reduce_sum, xnn_reduce_mean, xnn_reduce_max, xnn_reduce_min};
    size_t xd[4], od[4]; int64_t ax[4]; int na = 0, n = 1;
    for (int i = 0; i < 4; i++) { xd[i] = p[1 + i]; n *= p[1 + i]; od[i] = (p[5] >> i & 1) ? 1 : p[1 + i]; if (p[5] >> i & 1) ax[na++] = i; }
    float* x = den_fill(n, prof, 0);
    if (p[6]) nan_fill(x, n);
    uint32_t in = IN0(4, xd), out = OUT(4, od, 1);
    if (xnn_define_static_reduce_v2(sg, ops[p[0]], na, ax, in, out, XNN_FLAG_KEEP_DIMS)) abort();
    void* ptrs[2] = {x, y}; run_subgraph(sg, 2, ptrs); free(x); return;
  }
  if (!strcmp(c->op, "bin")) {
    static const enum xnn_binary_operator ops[] = {xnn_binary_add, xnn_binary_subtract, xnn_binary_multiply, xnn_binary_divide,
      xnn_binary_squared_difference, xnn_binary_maximum, xnn_binary_minimum};
    size_t da[3], db[3], dout[3]; int ra = p[2], rb = p[6], ro = ra > rb ? ra : rb, na = 1, nb = 1;
    for (int i = 0; i < ra; i++) { da[i] = p[3 + i]; na *= p[3 + i]; }
    for (int i = 0; i < rb; i++) { db[i] = p[7 + i]; nb *= p[7 + i]; }
    for (int i = 0; i < ro; i++) {
      int ia = i - (ro - ra), ib = i - (ro - rb); size_t a1 = ia >= 0 ? da[ia] : 1, b1 = ib >= 0 ? db[ib] : 1; dout[i] = a1 > b1 ? a1 : b1;
    }
    float* a = den_fill(na, prof, 0); float* b = den_fill(nb, prof, 1);
    uint32_t ia = IN0(ra, da), ib = ext_value(sg, rb, db, 1, XNN_VALUE_FLAG_EXTERNAL_INPUT), out = OUT(ro, dout, 2);
    struct xnn_binary_params bp = {act_lo[p[1]], act_hi[p[1]]};
    if (xnn_define_binary(sg, ops[p[0]], &bp, ia, ib, out, 0)) abort();
    void* ptrs[3] = {a, b, y}; run_subgraph(sg, 3, ptrs); free(a); free(b); return;
  }
  if (!strcmp(c->op, "unary")) {
    int n = p[1]; float* x = den_fill(n, prof, 0);
    static const enum xnn_unary_operator ops[] = {xnn_unary_negate, xnn_unary_square, xnn_unary_floor, xnn_unary_ceiling,
      xnn_unary_bankers_rounding, xnn_unary_clamp, xnn_unary_clamp, xnn_unary_clamp};
    size_t d[1] = {n}; uint32_t in = IN0(1, d), out = OUT(1, d, 1);
    union xnn_unary_params up; memset(&up, 0, sizeof up);
    if (p[0] >= 5) { up.clamp.min = p[0] == 7 ? -1.0f : 0.0f; up.clamp.max = p[0] == 5 ? INFINITY : p[0] == 6 ? 6.0f : 1.0f; }
    if (xnn_define_unary(sg, ops[p[0]], &up, in, out, 0)) abort();
    void* ptrs[2] = {x, y}; run_subgraph(sg, 2, ptrs); free(x); return;
  }
  if (!strcmp(c->op, "prelu")) {
    int rows = p[0], ch = p[1]; float* x = den_fill(rows * ch, prof, 0); float* al = den_fill(ch, prof, 1);
    size_t xd[2] = {rows, ch}, ad[1] = {ch};
    uint32_t in = IN0(2, xd), aid = const_value(sg, 1, ad, al), out = OUT(2, xd, 1);
    struct xnn_binary_params bp = {-INFINITY, INFINITY};
    if (xnn_define_binary(sg, xnn_binary_prelu, &bp, in, aid, out, 0)) abort();
    void* ptrs[2] = {x, y}; run_subgraph(sg, 2, ptrs); free(x); free(al); return;
  }
  if (!strcmp(c->op, "reduce")) {
    int rows = p[1], cols = p[2]; float* x = den_fill(rows * cols, prof, 0);
    size_t xd[2] = {rows, cols}, od[2] = {rows, 1}; int64_t ax[1] = {1};
    uint32_t in = IN0(2, xd), out = OUT(2, od, 1);
    if (xnn_define_static_reduce_v2(sg, p[0] ? xnn_reduce_mean : xnn_reduce_sum, 1, ax, in, out, XNN_FLAG_KEEP_DIMS)) abort();
    void* ptrs[2] = {x, y}; run_subgraph(sg, 2, ptrs); free(x); return;
  }
  if (!strcmp(c->op, "qd8")) {
    int m = p[0], k = p[1], n = p[2], w4 = p[5];
    float* x = den_fill(m * k, prof, 0);
    for (int r = 0; r < m; r++) {
      float* xr = x + (size_t)r * k;
      if (p[4] == 1) { const uint32_t a = next(), b = next(); xr[a % (uint32_t)k] = from_bits(((b & 1u) << 31) | 0x7FC00000u | (b >> 16)); }
      if (p[4] == 2) for (int j = 0; j < k; j++) if (next() % 13 == 0) { const uint32_t t = next() % 3; xr[j] = t == 0 ? NAN : t == 1 ? INFINITY : -INFINITY; }
      if (p[4] == 3) { xr[0] = NAN; if (r % 2) xr[k - 1] = -NAN; }
    }
    const int wbytes = w4 ? n * k / 2 : n * k;
    int8_t* q = malloc((size_t)wbytes + 64); for (int i = 0; i < wbytes; i++) q[i] = (int8_t)(next() >> 24);
    float* sc = padded(n); for (int i = 0; i < n; i++) sc[i] = uniform(0.001f, 0.05f) * (prof == 2 ? 1e-30f : 1.0f);
    float* b = p[3] ? den_fill(n, prof, 2) : NULL;
    size_t xd[2] = {m, k}, wd[2] = {n, k}, bd[1] = {n}, od[2] = {m, n}; uint32_t dq, wid, bid = XNN_INVALID_VALUE_ID;
    uint32_t in = IN0(2, xd), out = OUT(2, od, 1);
    if (xnn_define_dynamically_quantized_tensor_value(sg, xnn_datatype_qdint8, 2, 1, xd, XNN_INVALID_VALUE_ID, 0, &dq)) abort();
    if (xnn_define_unary(sg, xnn_unary_convert, NULL, in, dq, 0)) abort();
    if (xnn_define_channelwise_quantized_tensor_value_v2(sg, w4 ? xnn_datatype_qcint4 : xnn_datatype_qcint8, 0, sc, 2, 0, wd, q, XNN_INVALID_VALUE_ID, 0, &wid)) abort();
    if (b) bid = const_value(sg, 1, bd, b);
    if (xnn_define_fully_connected(sg, -INFINITY, INFINITY, dq, wid, bid, out, 0)) abort();
    void* ptrs[2] = {x, y}; run_subgraph(sg, 2, ptrs); free(x); free(q); free(sc); free(b); return;
  }
  if (!strcmp(c->op, "bmm")) {
    int bt = p[0], m = p[1], k = p[2], n = p[3], adj = p[4];
    float* a = den_fill(bt * m * k, prof, 0); float* b = den_fill(bt * k * n, prof, 1);
    size_t ad[3] = {bt, m, k}, bd[3] = {bt, adj ? n : k, adj ? k : n}, od[3] = {bt, m, n};
    uint32_t ia = IN0(3, ad), ib = ext_value(sg, 3, bd, 1, XNN_VALUE_FLAG_EXTERNAL_INPUT), out = OUT(3, od, 2);
    if (xnn_define_batch_matrix_multiply(sg, ia, ib, out, adj ? XNN_FLAG_TRANSPOSE_B : 0)) abort();
    void* ptrs[3] = {a, b, y}; run_subgraph(sg, 3, ptrs); free(a); free(b); return;
  }
  { // softmax
    int rows = p[0], n = p[1]; float* x = den_fill(rows * n, prof, 0);
    if (prof == 1) for (int i = 0; i < rows * n; i += 5) x[i] = -uniform(80.0f, 100.0f);
    size_t d[2] = {rows, n}; uint32_t in = IN0(2, d), out = OUT(2, d, 1);
    if (xnn_define_softmax(sg, in, out, 0)) abort();
    void* ptrs[2] = {x, y}; run_subgraph(sg, 2, ptrs); free(x);
  }
}

static uint64_t fnv1a(const float* y, int n) {
  uint64_t h = 1469598103934665603ull;
  for (int i = 0; i < n; i++) { uint32_t b = bits(y[i]); for (int j = 0; j < 4; j++) { h ^= (b >> (8 * j)) & 0xFF; h *= 1099511628211ull; } }
  return h;
}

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
  for (int ci = 0; ci < NDEN; ci++) { den_run(ci, out); out += den_count(&den_cases[ci]); }
}

static void subgraph_sections(void) {
  size_t per_tier = (size_t)UN * NOPS;
  for (int ci = 0; ci < NFC; ci++) per_tier += (size_t)fc_cases[ci].m * fc_cases[ci].n;
  for (int ci = 0; ci < NDEN; ci++) per_tier += (size_t)den_count(&den_cases[ci]);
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
  printf("],\"denormals\":[");
  for (int ci = 0; ci < NDEN; ci++) {
    const struct den_case* c = &den_cases[ci]; int n = den_count(c), hash = c->hash || n > 400;
    printf("%s{\"op\":\"%s\",\"prof\":%d,\"p\":[", ci ? "," : "", c->op, c->prof);
    for (int i = 0; i < 9; i++) printf("%s%d", i ? "," : "", c->p[i]);
    printf("],\"n\":%d,\"hash\":%d,", n, hash);
    if (c->tail[0]) printf("\"tail\":[%d,%d],", c->tail[0], c->tail[1]);
    for (int t = 0; t < 4; t++) {
      const float* y = all + t * per_tier + off;
      if (hash) printf("\"%s\":\"%016llx\"%s", tier_key[t], (unsigned long long)fnv1a(y, n), t == 3 ? "" : ",");
      else emit(tier_key[t], y, n, t == 3);
    }
    printf("}");
    off += (size_t)n;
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
