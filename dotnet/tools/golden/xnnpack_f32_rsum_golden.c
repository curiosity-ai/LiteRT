// Records tests/golden/xnnpack_f32_rsum.json: XNNPACK's f32 rsum micro-kernels (avx512f_u32_acc2, avx_u32_acc4) on
// pseudo-random rows of length 1..260 (an LCG, reproduced by XnnpackRsumTests). Build against an XNNPACK checkout X
// (the commit LiteRT-LM pins, 3d9b1d60) with a stub pthreadpool.h (typedef struct pthreadpool* pthreadpool_t;):
//   gcc -O2 -I$X -I$X/include -I$X/src -Istub -mavx512f -mavx512vl -c $X/src/f32-rsum/gen/f32-rsum-avx512f-u32-acc2.c -o a.o
//   gcc -O2 -I$X -I$X/include -I$X/src -Istub -mavx -c $X/src/f32-rsum/gen/f32-rsum-avx-u32-acc4.c -o b.o
//   gcc -O2 -I$X -I$X/include -I$X/src -Istub xnnpack_f32_rsum_golden.c a.o b.o -o rsum && ./rsum > xnnpack_f32_rsum.json
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "src/xnnpack/microparams.h"
void xnn_f32_rsum_ukernel__avx512f_u32_acc2(size_t, const float*, float*, const struct xnn_f32_scale_params*);
void xnn_f32_rsum_ukernel__avx_u32_acc4(size_t, const float*, float*, const struct xnn_f32_scale_params*);
int main(){ uint32_t s=12345; float x[300];
 struct xnn_f32_scale_params p; p.scalar.scale=1.0f;
 for(int n=1;n<=260;n++){ for(int i=0;i<n;i++){ s=s*1664525u+1013904223u; x[i]=((int)(s>>8)-(1<<23))/(float)(1<<23) * (1+(s&7)); }
   float a=0,b=0; xnn_f32_rsum_ukernel__avx512f_u32_acc2(n*4,x,&a,&p); xnn_f32_rsum_ukernel__avx_u32_acc4(n*4,x,&b,&p);
   printf("%s{\"n\":%d,\"avx512\":%u,\"avx\":%u}", n>1?",":"[", n, *(uint32_t*)&a, *(uint32_t*)&b); } printf("]\n"); }
