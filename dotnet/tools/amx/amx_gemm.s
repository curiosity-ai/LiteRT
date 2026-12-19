# AMX int8 GEMM micro-kernel for LiteRT.Runtime (GemmInt8 AMX path), System V x86-64 ABI.
# Regenerate the embedded bytes with: python3 dotnet/tools/amx/gen_amx.py
#
# void amx_gemm(const TileConfig* cfg,      rdi   loaded with LDTILECFG when not null; tiles stay configured
#                                                 after the call (amx_release ends the sequence)
#               const uint8_t* a,           rsi   rows of (x + 128), stride lda, K padded (see AmxInt8.Config)
#               long lda,                   rdx
#               const int8_t* b,            rcx   first panel of PackedInt8Matrix ([K/4][16 n][4 k])
#               long panelStride,           r8    bytes from one panel to the next
#               int32_t* c,                 r9    out: per panel pair 4096 bytes: panel 2j (32 rows x 16 int32),
#                                                 then panel 2j + 1 at +2048
#               long kBlocks,               [rsp+8]   number of K blocks (64 bytes, or the whole K when K <= 64)
#               long mTiles,                [rsp+16]  1: rows 0..15 only, 2: rows 0..31
#               long nPairs)                [rsp+24]  panel pairs to compute (B panels 0 .. 2 nPairs - 1)
# acc[r][j] = sum_k a[r][k] * b[k][j] (u8 x s8 -> s32), exactly the VNNI tiles' accumulators.
# Tiles: tmm0..3 C (row tile i, panel j -> tmm(2i + j)), tmm4 / tmm5 A rows 0-15 / 16-31, tmm6 / tmm7 B panels.
# tmm2 / tmm3 / tmm5 are configured only for 32-row blocks (touching an unconfigured tile is #UD).
#
# void amx_release(void): TILERELEASE (the caller runs it once after its last amx_gemm call; configuring
# and releasing around every block cost more than the block's TDPBUSDs on small K / N).
.intel_syntax noprefix
.text
.globl amx_gemm
.globl amx_release
amx_gemm:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r14, [rsp + 56]
    mov r11, [rsp + 64]
    mov r15, [rsp + 72]
    test rdi, rdi
    jz .Lcfgdone
    ldtilecfg [rdi]
.Lcfgdone:
    mov rbx, 64
    mov rbp, rdx
    shl rbp, 4
.Lpair:
    tilezero tmm0
    tilezero tmm1
    mov r10, r14
    mov rax, rsi
    lea r13, [rsi + rbp]
    mov rdi, rcx
    lea r12, [rcx + r8]
    cmp r11, 2
    jne .Lone
    tilezero tmm2
    tilezero tmm3
.Ltwo:
    tileloadd tmm4, [rax + rdx * 1]
    tileloadd tmm6, [rdi + rbx * 1]
    tileloadd tmm5, [r13 + rdx * 1]
    tileloadd tmm7, [r12 + rbx * 1]
    tdpbusd tmm0, tmm4, tmm6
    tdpbusd tmm1, tmm4, tmm7
    tdpbusd tmm2, tmm5, tmm6
    tdpbusd tmm3, tmm5, tmm7
    add rax, 64
    add r13, 64
    add rdi, 1024
    add r12, 1024
    dec r10
    jnz .Ltwo
    jmp .Lstore
.Lone:
    tileloadd tmm4, [rax + rdx * 1]
    tileloadd tmm6, [rdi + rbx * 1]
    tileloadd tmm7, [r12 + rbx * 1]
    tdpbusd tmm0, tmm4, tmm6
    tdpbusd tmm1, tmm4, tmm7
    add rax, 64
    add rdi, 1024
    add r12, 1024
    dec r10
    jnz .Lone
.Lstore:
    tilestored [r9 + rbx * 1], tmm0
    lea rax, [r9 + 2048]
    tilestored [rax + rbx * 1], tmm1
    cmp r11, 2
    jne .Lnext
    lea rax, [r9 + 1024]
    tilestored [rax + rbx * 1], tmm2
    lea rax, [r9 + 3072]
    tilestored [rax + rbx * 1], tmm3
.Lnext:
    add r9, 4096
    lea rcx, [rcx + r8 * 2]
    dec r15
    jnz .Lpair
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
amx_release:
    tilerelease
    ret
