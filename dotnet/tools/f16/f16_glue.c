// Conversion helpers linked into the XNNPACK f16 micro-kernel blob (gen_f16.py, XnnF16Native.g.cs), compiled with
// -mavx -mf16c (no AVX2: they run on every tier that has F16C).
// Port note: no upstream counterpart; XNNPACK keeps f16 tensors in f16 memory and converts only at the delegate
// partition boundary (xnn_f32_f16_vcvt / xnn_f16_f32_vcvt: vcvtps2ph with round-to-nearest-even / vcvtph2ps, the
// instructions used here, so the values are the same), while the port keeps every tensor in its float32 arena and
// converts at the f16 nodes.
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <immintrin.h>

// y[i] = f16(x[i]) (round to nearest even, F16C NaN handling).
void litert_f16_from_f32(const float* x, uint16_t* y, size_t n) {
  for (; n >= 8; n -= 8, x += 8, y += 8) {
    _mm_storeu_si128((__m128i*) y, _mm256_cvtps_ph(_mm256_loadu_ps(x), _MM_FROUND_TO_NEAREST_INT));
  }
  if (n != 0) {
    float t[8] = {0};
    uint16_t u[8];
    for (size_t i = 0; i < n; i++) t[i] = x[i];
    _mm_storeu_si128((__m128i*) u, _mm256_cvtps_ph(_mm256_loadu_ps(t), _MM_FROUND_TO_NEAREST_INT));
    for (size_t i = 0; i < n; i++) y[i] = u[i];
  }
}

// y[i] = f32(x[i]) (exact).
void litert_f16_to_f32(const uint16_t* x, float* y, size_t n) {
  for (; n >= 8; n -= 8, x += 8, y += 8) {
    _mm256_storeu_ps(y, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) x)));
  }
  if (n != 0) {
    uint16_t u[8] = {0};
    float t[8];
    for (size_t i = 0; i < n; i++) u[i] = x[i];
    _mm256_storeu_ps(t, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) u)));
    for (size_t i = 0; i < n; i++) y[i] = t[i];
  }
}

// y[i] = f32(f16(x[i])): x rounded to f16 precision (y may be x).
void litert_f16_round_f32(const float* x, float* y, size_t n) {
  for (; n >= 8; n -= 8, x += 8, y += 8) {
    _mm256_storeu_ps(y, _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_loadu_ps(x), _MM_FROUND_TO_NEAREST_INT)));
  }
  if (n != 0) {
    float t[8] = {0};
    for (size_t i = 0; i < n; i++) t[i] = x[i];
    _mm256_storeu_ps(t, _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_loadu_ps(t), _MM_FROUND_TO_NEAREST_INT)));
    for (size_t i = 0; i < n; i++) y[i] = t[i];
  }
}

// The compiler may emit calls to these for struct copies / zero initialisation; the blob has no libc.
void* memcpy(void* d, const void* s, size_t n) {
  unsigned char* dd = (unsigned char*) d;
  const unsigned char* ss = (const unsigned char*) s;
  while (n--) *dd++ = *ss++;
  return d;
}

void* memset(void* d, int c, size_t n) {
  unsigned char* dd = (unsigned char*) d;
  while (n--) *dd++ = (unsigned char) c;
  return d;
}
