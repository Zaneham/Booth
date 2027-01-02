/* ce_x64.S -- call a kernel with any number of arguments.
 *
 * void ce_tramp(void *entry, const long long iv[6], const uint64_t fv[8],
 *               const long long *sv, long long ns);
 *
 * Per the System V AMD64 ABI, 3.2.3: six integers in registers, eight
 * floats or doubles in XMM, the rest on the stack with the first of them
 * lowest. */

#if defined(__x86_64__) || defined(__amd64__)

#if defined(__APPLE__)
#define CE_TRAMP _ce_tramp
#else
#define CE_TRAMP ce_tramp
#endif

    .text
    .globl CE_TRAMP
#if defined(__ELF__)
    .type CE_TRAMP, @function
#endif
CE_TRAMP:
    pushq   %rbp
    movq    %rsp, %rbp
    movq    %rdi, %r11
    movq    %rsi, %r10
    testq   $1, %r8
    jz      1f
    subq    $8, %rsp
1:
    testq   %r8, %r8
    jle     2f
    pushq   -8(%rcx,%r8,8)
    decq    %r8
    jmp     1b
2:
    movsd   0(%rdx), %xmm0
    movsd   8(%rdx), %xmm1
    movsd   16(%rdx), %xmm2
    movsd   24(%rdx), %xmm3
    movsd   32(%rdx), %xmm4
    movsd   40(%rdx), %xmm5
    movsd   48(%rdx), %xmm6
    movsd   56(%rdx), %xmm7
    movq    0(%r10), %rdi
    movq    8(%r10), %rsi
    movq    16(%r10), %rdx
    movq    24(%r10), %rcx
    movq    32(%r10), %r8
    movq    40(%r10), %r9
    callq   *%r11
    movq    %rbp, %rsp
    popq    %rbp
    retq
#if defined(__ELF__)
    .size CE_TRAMP, .-CE_TRAMP
#endif

#endif

#if defined(__ELF__)
    .section .note.GNU-stack,"",%progbits
#endif
