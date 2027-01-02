/* ce_rv64.S -- call a kernel with any number of arguments.
 *
 * void ce_tramp(void *entry, const long long iv[8], const uint64_t fv[8],
 *               const long long *sv, long long ns);
 *
 * Per the RISC-V ELF psABI, "Integer Calling Convention" and "Hardware
 * Floating-point Calling Convention": eight integers in a0 to a7, eight
 * floats or doubles in fa0 to fa7, the rest on the stack with the first of them at
 * 0(sp), and sp kept to 16 bytes. */

#if defined(__riscv) && __riscv_xlen == 64 && defined(__riscv_float_abi_double)

    .text
    .globl ce_tramp
    .type ce_tramp, @function
ce_tramp:
    addi    sp, sp, -16
    sd      ra, 8(sp)
    sd      s0, 0(sp)
    addi    s0, sp, 16
    mv      t0, a0
    mv      t1, a1
    slli    t2, a4, 3
    addi    t2, t2, 15
    andi    t2, t2, -16
    sub     sp, sp, t2
    mv      t3, sp
1:
    blez    a4, 2f
    ld      t4, 0(a3)
    sd      t4, 0(t3)
    addi    a3, a3, 8
    addi    t3, t3, 8
    addi    a4, a4, -1
    j       1b
2:
    fld     fa0, 0(a2)
    fld     fa1, 8(a2)
    fld     fa2, 16(a2)
    fld     fa3, 24(a2)
    fld     fa4, 32(a2)
    fld     fa5, 40(a2)
    fld     fa6, 48(a2)
    fld     fa7, 56(a2)
    ld      a0, 0(t1)
    ld      a1, 8(t1)
    ld      a2, 16(t1)
    ld      a3, 24(t1)
    ld      a4, 32(t1)
    ld      a5, 40(t1)
    ld      a6, 48(t1)
    ld      a7, 56(t1)
    jalr    t0
    addi    sp, s0, -16
    ld      ra, 8(sp)
    ld      s0, 0(sp)
    addi    sp, sp, 16
    ret
    .size ce_tramp, .-ce_tramp

#endif

#if defined(__ELF__)
    .section .note.GNU-stack,"",%progbits
#endif
