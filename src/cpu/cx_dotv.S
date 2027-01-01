/* cx_dotv.S -- dot product, eight floats at a time with AVX and FMA.
 *
 * float cx_dotv(const float *a, const float *b, size_t n);
 *
 * System V AMD64 ABI. a is in rdi, b in rsi, n in rdx, the answer in xmm0.
 *
 * An FMA takes several cycles to finish. With one running sum each FMA
 * would wait for the last, so there are eight sums, ymm0 to ymm7, and they
 * are added together at the end. That adds in a different order from
 * cx_dot, so the last few bits can differ. */

#if defined(__x86_64__) || defined(__amd64__)

#if defined(__APPLE__)
#define CX_DOTV _cx_dotv
#define CX_DOTE _cx_dote
#else
#define CX_DOTV cx_dotv
#define CX_DOTE cx_dote
#endif

    .text
    .globl CX_DOTV
#if defined(__ELF__)
    .type CX_DOTV, @function
#endif
    .p2align 5
CX_DOTV:
    vxorps  %xmm0, %xmm0, %xmm0     /* zero four sums. Writing an xmm clears all of its ymm */
    vxorps  %xmm1, %xmm1, %xmm1
    vxorps  %xmm2, %xmm2, %xmm2
    vxorps  %xmm3, %xmm3, %xmm3
    movq    %rdx, %rcx              /* rcx counts blocks of 64 floats */
    shrq    $6, %rcx
    jz      2f                      /* under 64 floats, skip the big loop */

    vxorps  %xmm4, %xmm4, %xmm4     /* zero the four only the big loop uses */
    vxorps  %xmm5, %xmm5, %xmm5
    vxorps  %xmm6, %xmm6, %xmm6
    vxorps  %xmm7, %xmm7, %xmm7

    .p2align 5
1:
    vmovups 0(%rdi), %ymm8          /* load 64 floats of a, unaligned is fine */
    vmovups 32(%rdi), %ymm9
    vmovups 64(%rdi), %ymm10
    vmovups 96(%rdi), %ymm11
    vmovups 128(%rdi), %ymm12
    vmovups 160(%rdi), %ymm13
    vmovups 192(%rdi), %ymm14
    vmovups 224(%rdi), %ymm15
    vfmadd231ps 0(%rsi), %ymm8, %ymm0       /* sum += a * b, one sum each */
    vfmadd231ps 32(%rsi), %ymm9, %ymm1
    vfmadd231ps 64(%rsi), %ymm10, %ymm2
    vfmadd231ps 96(%rsi), %ymm11, %ymm3
    vfmadd231ps 128(%rsi), %ymm12, %ymm4
    vfmadd231ps 160(%rsi), %ymm13, %ymm5
    vfmadd231ps 192(%rsi), %ymm14, %ymm6
    vfmadd231ps 224(%rsi), %ymm15, %ymm7
    addq    $256, %rdi              /* 64 floats is 256 bytes */
    addq    $256, %rsi
    decq    %rcx
    jnz     1b

    vaddps  %ymm4, %ymm0, %ymm0     /* eight sums into four, which is all the leftovers need */
    vaddps  %ymm5, %ymm1, %ymm1
    vaddps  %ymm6, %ymm2, %ymm2
    vaddps  %ymm7, %ymm3, %ymm3

2:
    testb   $32, %dl                /* the low six bits of n say what is left */
    jz      3f
    vmovups 0(%rdi), %ymm8          /* 32 more, one register to each of four sums */
    vmovups 32(%rdi), %ymm9
    vmovups 64(%rdi), %ymm10
    vmovups 96(%rdi), %ymm11
    vfmadd231ps 0(%rsi), %ymm8, %ymm0
    vfmadd231ps 32(%rsi), %ymm9, %ymm1
    vfmadd231ps 64(%rsi), %ymm10, %ymm2
    vfmadd231ps 96(%rsi), %ymm11, %ymm3
    subq    $-128, %rdi             /* adds 128, and -128 fits in one byte where 128 does not */
    subq    $-128, %rsi
3:
    testb   $16, %dl
    jz      4f
    vmovups 0(%rdi), %ymm8          /* 16 more, into the first two sums */
    vmovups 32(%rdi), %ymm9
    vfmadd231ps 0(%rsi), %ymm8, %ymm0
    vfmadd231ps 32(%rsi), %ymm9, %ymm1
    addq    $64, %rdi
    addq    $64, %rsi
4:
    testb   $8, %dl
    jz      5f
    vmovups (%rdi), %ymm8           /* 8 more, into the third */
    vfmadd231ps (%rsi), %ymm8, %ymm2
    addq    $32, %rdi
    addq    $32, %rsi
5:
    andl    $7, %edx                /* up to seven floats are left */
    jz      6f
    leaq    CXMASK(%rip), %rax      /* pick a mask with that many lanes switched on */
    negq    %rdx
    vmovdqu 32(%rax,%rdx,4), %ymm9
    vmaskmovps (%rdi), %ymm9, %ymm8 /* lanes that are off read as zero and never touch memory */
    vmaskmovps (%rsi), %ymm9, %ymm10
    vfmadd231ps %ymm10, %ymm8, %ymm3
6:
    vaddps  %ymm1, %ymm0, %ymm0     /* four sums into two */
    vaddps  %ymm3, %ymm2, %ymm2
    vaddps  %ymm2, %ymm0, %ymm0     /* two into one */
    vextractf128 $1, %ymm0, %xmm1   /* fold the top four lanes onto the bottom */
    vaddps  %xmm1, %xmm0, %xmm0
    vmovhlps %xmm0, %xmm0, %xmm1    /* four lanes into two */
    vaddps  %xmm1, %xmm0, %xmm0
    vmovshdup %xmm0, %xmm1          /* two into one */
    vaddss  %xmm1, %xmm0, %xmm0
    vzeroupper                      /* leave the top halves clean, or the caller's SSE slows down */
    retq

/* Eight lanes on, then eight off. Starting k lanes before the middle gives
 * k on. cpu_emit.c copies everything from CX_DOTV to CX_DOTE into the
 * objects it writes, so the table has to stay between them, and nothing in
 * here may refer to anything outside. */
    .p2align 5
CXMASK:
    .long   -1, -1, -1, -1, -1, -1, -1, -1
    .long   0, 0, 0, 0, 0, 0, 0, 0
    .globl CX_DOTE
CX_DOTE:
#if defined(__ELF__)
    .size CX_DOTV, .-CX_DOTV
#endif

#endif

#if defined(__ELF__)
    .section .note.GNU-stack,"",%progbits
#endif
