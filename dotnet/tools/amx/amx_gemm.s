# AMX int8 GEMM micro-kernel for LiteRT.Runtime (GemmInt8 AMX path), System V x86-64 ABI.
# Regenerate the embedded bytes with: python3 dotnet/tools/amx/gen_amx.py
#
# void amx_gemm(const TileConfig* cfg,      rdi
#               const uint8_t* a,           rsi   rows of (x + 128), stride lda, K padded to 64
#               long lda,                   rdx
#               const int8_t* b,            rcx   panel p0 of PackedInt8Matrix ([K/4][16 n][4 k])
#               long panelStride,           r8    bytes from panel p0 to panel p0 + 1
#               int32_t* c,                 r9    out: two panels of 32 rows x 16 int32 (panel 1 at c + 2048)
#               long kBlocks,               [rsp+8]   K / 64
#               long mTiles)                [rsp+16]  1: rows 0..15 only, 2: rows 0..31
# acc[r][j] = sum_k a[r][k] * b[k][j] (u8 x s8 -> s32), exactly the VNNI tiles' accumulators.
# Tiles: tmm0..3 C (row tile i, panel j -> tmm(2i + j)), tmm4 / tmm5 A rows 0-15 / 16-31, tmm6 / tmm7 B panels.
.intel_syntax noprefix
.text
.globl amx_gemm
amx_gemm:
    push rbx
    push r12
    push r13
    mov r10, [rsp + 32]
    mov r11, [rsp + 40]
    ldtilecfg [rdi]
    tilezero tmm0
    tilezero tmm1
    mov rax, rdx
    shl rax, 4
    add rax, rsi
    lea r12, [rcx + r8]
    mov rbx, 64
    cmp r11, 2
    jne .Lone
    # tmm2 / tmm3 / tmm5 are configured only for 32-row blocks (touching an unconfigured tile is #UD).
    tilezero tmm2
    tilezero tmm3
.Ltwo:
    tileloadd tmm4, [rsi + rdx * 1]
    tileloadd tmm6, [rcx + rbx * 1]
    tileloadd tmm5, [rax + rdx * 1]
    tileloadd tmm7, [r12 + rbx * 1]
    tdpbusd tmm0, tmm4, tmm6
    tdpbusd tmm1, tmm4, tmm7
    tdpbusd tmm2, tmm5, tmm6
    tdpbusd tmm3, tmm5, tmm7
    add rsi, 64
    add rax, 64
    add rcx, 1024
    add r12, 1024
    dec r10
    jnz .Ltwo
    jmp .Lstore
.Lone:
    tileloadd tmm4, [rsi + rdx * 1]
    tileloadd tmm6, [rcx + rbx * 1]
    tileloadd tmm7, [r12 + rbx * 1]
    tdpbusd tmm0, tmm4, tmm6
    tdpbusd tmm1, tmm4, tmm7
    add rsi, 64
    add rcx, 1024
    add r12, 1024
    dec r10
    jnz .Lone
.Lstore:
    tilestored [r9 + rbx * 1], tmm0
    lea r13, [r9 + 2048]
    tilestored [r13 + rbx * 1], tmm1
    cmp r11, 2
    jne .Ldone
    lea r13, [r9 + 1024]
    tilestored [r13 + rbx * 1], tmm2
    lea r13, [r9 + 3072]
    tilestored [r13 + rbx * 1], tmm3
.Ldone:
    tilerelease
    pop r13
    pop r12
    pop rbx
    ret
