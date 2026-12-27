// Conversion helpers linked into the AArch64 XNNPACK f16 micro-kernel blob (gen_f16_arm64.py, XnnF16Native.Arm64.g.cs).
// Port note: no upstream counterpart; XNNPACK converts at the delegate partition boundary with xnn_f32_f16_vcvt /
// xnn_f16_f32_vcvt (neonfp16: FCVTN / FCVTL, round to nearest even under the FPCR mode), the instructions used here.
#include <stddef.h>
#include <stdint.h>
#include <arm_neon.h>

// y[i] = f16(x[i]) (round to nearest even).
void litert_f16_from_f32(const float* x, uint16_t* y, size_t n) {
  for (; n >= 4; n -= 4, x += 4, y += 4) {
    vst1_u16(y, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(x))));
  }
  for (; n != 0; n--) {
    *y++ = vget_lane_u16(vreinterpret_u16_f16(vcvt_f16_f32(vdupq_n_f32(*x++))), 0);
  }
}

// y[i] = f32(x[i]) (exact).
void litert_f16_to_f32(const uint16_t* x, float* y, size_t n) {
  for (; n >= 4; n -= 4, x += 4, y += 4) {
    vst1q_f32(y, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x))));
  }
  for (; n != 0; n--) {
    *y++ = vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(*x++))), 0);
  }
}

// y[i] = f32(f16(x[i])): x rounded to f16 precision (y may be x).
void litert_f16_round_f32(const float* x, float* y, size_t n) {
  for (; n >= 4; n -= 4, x += 4, y += 4) {
    vst1q_f32(y, vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(x))));
  }
  for (; n != 0; n--) {
    *y++ = vgetq_lane_f32(vcvt_f32_f16(vcvt_f16_f32(vdupq_n_f32(*x++))), 0);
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
