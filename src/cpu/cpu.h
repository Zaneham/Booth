/* cpu.h -- x86-64 CPU backend for Booth.
 *
 * Turns a kernel into a host-runnable x86-64 function, so you can hack
 * on Triton and CUDA kernels on a laptop with no GPU in it. Values live
 * in registers where cpu_ra.c finds room, and on the stack otherwise.
 * How one call ends up running a whole block of threads is cpu_emit.c's
 * story to tell. */

#ifndef BARRACUDA_CPU_H
#define BARRACUDA_CPU_H

#include "bir.h"

/* ---- GPR indices (ModRM) ---- */
#define X_RAX 0
#define X_RCX 1
#define X_RDX 2
#define X_RBX 3
#define X_RSP 4
#define X_RBP 5
#define X_RSI 6
#define X_RDI 7

/* ---- XMM ---- */
#define X_XMM0 0
#define X_XMM1 1
#define X_XMM2 2

/* ---- Condition codes (Jcc / SETcc low nibble) ---- */
#define XCC_E  0x04
#define XCC_NE 0x05
#define XCC_L  0x0C
#define XCC_GE 0x0D
#define XCC_LE 0x0E
#define XCC_G  0x0F
#define XCC_B  0x02
#define XCC_AE 0x03
#define XCC_BE 0x06
#define XCC_A  0x07
#define XCC_P  0x0A
#define XCC_NP 0x0B

#define CPU_CODE_MAX  (16 * 1024 * 1024)
#define CPU_FIX_MAX   8192
#define CPU_ALLOCA_MAX 4096
#define CPU_CFX_MAX    (1 << 18)
#define CPU_RELOC_MAX  16384
#define CPU_RO_MAX     BIR_MAX_STRINGS
#define CPU_RO_SYM     0xFFFFFFFFu
#define CPU_HLP        0xFFFFFF00u
#define CPU_NHLP       5u
#define CPU_EXTSYM_MAX 64
#define CPU_EXTSYM_LEN 24
#define CPU_HST_MAX    4096
#define CPU_PMV_MAX    512

/* ---- Register allocation ---- */

#define RA_INT   0
#define RA_FLT   1
#define RA_NFILE 2

#define RA_HREG  0x80u
#define RA_HOIST 0x40u
#define RA_HXMM  0x10u

/* One register file as a target describes it. reg[] is in the order they
 * should be handed out, and bit r of csav says the callee keeps register r. */
typedef struct {
    uint8_t  n;
    uint8_t  reg[16];
    uint32_t csav;
} ra_file_t;

typedef struct {
    ra_file_t      f[RA_NFILE];
    const uint8_t *call;
} ra_tgt_t;

typedef struct {
    uint8_t  tid, ntid;
    uint32_t used[RA_NFILE];
    uint32_t nhst, nreg, nspl;
} ra_res_t;

int cpu_ra(const bir_module_t *M, const bir_func_t *F, const ra_tgt_t *T,
           uint8_t *home, uint32_t *hst, uint32_t hcap, ra_res_t *res);

#define PK_SLOT 0
#define PK_GPR  1
#define PK_XMM  2
#define PK_CON  3

typedef struct {
    uint8_t  dk, sk, done;
    int32_t  d;
    uint32_t s;
} cpu_pmv_t;

typedef struct {
    const bir_module_t *M;

    uint8_t   code[CPU_CODE_MAX];
    uint32_t  codelen;

    int32_t   slots[BIR_MAX_INSTS];     /* inst -> RBP offset, 0 = none */
    uint32_t  blk_off[BIR_MAX_BLOCKS];  /* block -> code offset */

    /* An alloca needs somewhere to actually live, past the slot that
     * just holds its pointer. The frame-sizing pre-pass parks each
     * one's offset here and the body reads them back in the same walk
     * order, so the two never have to talk to each other directly. */
    int32_t   alloca_off[CPU_ALLOCA_MAX];

    struct { uint32_t off; uint32_t blk; } fix[CPU_FIX_MAX];
    int       n_fix;

    /* External calls (libm and friends). Each call to an outside symbol
     * leaves a rel32 hole in .text and a note here saying which symbol
     * fills it; the ELF writer turns the notes into .rela.text entries and
     * undefined symbols so the linker can wire them up. */
    struct { uint32_t off; uint32_t sym; int32_t add; } reloc[CPU_RELOC_MAX];
    int       n_reloc;
    char      extsym[CPU_EXTSYM_MAX][CPU_EXTSYM_LEN];
    int       n_extsym;

    /* Device function calls. Every function lands in the same .text, so a
     * call to one is a plain rel32 to where it starts -- no relocation, no
     * symbol. func_off remembers where each landed; a forward call does not
     * know its target's offset yet, so it leaves a hole noted here and a
     * final pass fills every hole once all the offsets are known. */
    uint32_t  func_off[BIR_MAX_FUNCS];
    struct { uint32_t off; uint32_t func; } callfix[CPU_CFX_MAX];
    int       n_callfix;
    uint8_t   live[BIR_MAX_FUNCS];
    uint32_t  work[BIR_MAX_FUNCS];
    uint32_t  hlp[CPU_NHLP];
    uint32_t  hlpu;

    uint32_t  ro_off[BIR_MAX_GLOBALS];
    uint32_t  rolen;

    uint8_t   home[BIR_MAX_INSTS];
    uint32_t  hst[CPU_HST_MAX];
    cpu_pmv_t pm[CPU_PMV_MAX];
    uint32_t  npm;
    int       ra, fast, peep;
    uint8_t   use[BIR_MAX_INSTS];   /* readers of a value, 2 is two or more */
    uint32_t  feat;

    int       n_errs;
    int       capr;
} cpu_mod_t;

typedef struct { uint32_t base, off; } cx_ref_t;

/* sum += a[i] * b[i] for i up to n */
typedef struct {
    cx_ref_t a, b;
    uint32_t iv, sum, n;
} cx_dl_t;

int  cx_loop(const bir_module_t *M, const bir_func_t *F, uint32_t head,
             cx_dl_t *out);

void cpu_init(cpu_mod_t *X, const bir_module_t *M);
int  cpu_emit(cpu_mod_t *X);
int  cpu_expo(const bir_module_t *M, uint32_t fi);
int  cpu_elf(const cpu_mod_t *X, const char *path);

#endif /* BARRACUDA_CPU_H */
