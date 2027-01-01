/* cx_id.S -- ask the CPU what it is, and the OS what it allows.
 *
 * void     cx_id(uint32_t leaf, uint32_t sub, uint32_t out[4]);
 * uint32_t cx_xcr(void);
 *
 * System V AMD64 ABI. leaf is in edi, sub in esi, out in rdx.
 * Only call cx_xcr once CPUID has reported OSXSAVE, or it faults. */

#if defined(__x86_64__) || defined(__amd64__)

#if defined(__APPLE__)
#define CX_ID  _cx_id
#define CX_XCR _cx_xcr
#else
#define CX_ID  cx_id
#define CX_XCR cx_xcr
#endif

    .text
    .globl CX_ID
#if defined(__ELF__)
    .type CX_ID, @function
#endif
CX_ID:
    pushq   %rbx                    /* cpuid overwrites rbx, which is the caller's */
    movq    %rdx, %r8               /* and rdx, so keep the out pointer in r8 */
    movl    %edi, %eax              /* cpuid takes the leaf in eax */
    movl    %esi, %ecx              /* and the subleaf in ecx */
    cpuid
    movl    %eax, 0(%r8)            /* hand the four answers back in order */
    movl    %ebx, 4(%r8)
    movl    %ecx, 8(%r8)
    movl    %edx, 12(%r8)
    popq    %rbx                    /* give the caller rbx back */
    retq
#if defined(__ELF__)
    .size CX_ID, .-CX_ID
#endif

    .globl CX_XCR
#if defined(__ELF__)
    .type CX_XCR, @function
#endif
CX_XCR:
    xorl    %ecx, %ecx              /* register 0 is XCR0 */
    xgetbv                          /* low half arrives in eax, the return register */
    retq
#if defined(__ELF__)
    .size CX_XCR, .-CX_XCR
#endif

#endif

#if defined(__ELF__)
    .section .note.GNU-stack,"",%progbits
#endif
