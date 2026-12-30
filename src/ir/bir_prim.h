#ifndef BARRACUDA_BIR_PRIM_H
#define BARRACUDA_BIR_PRIM_H

#include "bir.h"

#define BIR_PC_DIV      (1u << 0)
#define BIR_PC_TRANSC   (1u << 1)
#define BIR_PC_TANH     (1u << 2)
#define BIR_PC_POW      (1u << 3)
#define BIR_PC_EXPM1    (1u << 4)
#define BIR_PC_LOG1P    (1u << 5)
#define BIR_PC_MLD      (1u << 6)
#define BIR_PC_MST      (1u << 7)
#define BIR_PC_ALL      0xffu

enum {
    BIR_PN_TANH,
    BIR_PN_POW,
    BIR_PN_EXPM1,
    BIR_PN_LOG1P,
    BIR_PN_MLD,
    BIR_PN_MST,
    BIR_PN_COUNT
};

typedef struct {
    const char *name;
    uint16_t    op;
    uint8_t     num;
    uint8_t     narg;
    uint8_t     early;
    uint8_t     pure;
    uint16_t    wid;
    uint32_t    clm;
} bir_prow_t;

#define BIR_PT_NROW 10
extern const bir_prow_t bir_ptab[BIR_PT_NROW];

uint32_t    bir_pclm(const char *name);
const char *bir_pnam(unsigned num);
int         bir_pnum(const char *name);
int         bir_parg(unsigned num);
int         bir_ppur(const bir_inst_t *I);
int         bir_prim(bir_module_t *M, uint32_t claims, int early);

#endif
