// Freestanding stand-in for the AArch64 f16 blob (gen_f16_arm64.py): the kernels are built with NDEBUG.
#pragma once
#define assert(x) ((void) 0)
#define static_assert _Static_assert
