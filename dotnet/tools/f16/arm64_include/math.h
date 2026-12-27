// Freestanding stand-in for the AArch64 f16 blob (gen_f16_arm64.py): the few math functions the kernels' headers use.
#pragma once
#define INFINITY __builtin_inff()
#define NAN __builtin_nanf("")
static inline float fabsf(float x) { return __builtin_fabsf(x); }
static inline float fminf(float a, float b) { return __builtin_fminf(a, b); }
static inline float fmaxf(float a, float b) { return __builtin_fmaxf(a, b); }
static inline float sqrtf(float x) { return __builtin_sqrtf(x); }
static inline float nearbyintf(float x) { return __builtin_nearbyintf(x); }
static inline float rintf(float x) { return __builtin_rintf(x); }
static inline long lrintf(float x) { return __builtin_lrintf(x); }
static inline float floorf(float x) { return __builtin_floorf(x); }
static inline float ceilf(float x) { return __builtin_ceilf(x); }
static inline float truncf(float x) { return __builtin_truncf(x); }
static inline float roundf(float x) { return __builtin_roundf(x); }
static inline double fabs(double x) { return __builtin_fabs(x); }
static inline float expf(float x) { return __builtin_expf(x); }
static inline float logf(float x) { return __builtin_logf(x); }
static inline int signbit_f(float x) { return __builtin_signbit(x); }
#define signbit(x) __builtin_signbit(x)
#define isnan(x) __builtin_isnan(x)
#define isinf(x) __builtin_isinf(x)
#define isfinite(x) __builtin_isfinite(x)
