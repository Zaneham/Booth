#ifndef BARRACUDA_AMDGPU_ENCODE_H
#define BARRACUDA_AMDGPU_ENCODE_H

#include "amdgpu.h"

/* Binary-encode a single machine function into A->code[].
   Called by emit.c during ELF generation. */
void encode_function(amd_module_t *A, uint32_t mf_idx);

/* Return the encoding table for the current target */
const amd_enc_entry_t *get_enc_table(const amd_module_t *A);

/* Resolve one opcode against the target table, honouring GFX12 overrides */
const amd_enc_entry_t *amd_enc_ent(const amd_module_t *A, uint16_t op);
amd_enc_entry_t amd_ient(const amd_module_t *A, const minst_t *mi);
enum { AMD_NGEN = 4, AMD_NAMEN = 250 };
uint32_t amd_gen(amd_target_t t);
const char *amd_onam(uint32_t gen, uint16_t op);
uint32_t enc_one(amd_module_t *A, const minst_t *mi);
extern const char *const amd_fmtn[AMD_FMT_COUNT];

typedef struct {
    const moperand_t *dst, *addr, *data, *base;
    int32_t           off;
} amd_flop_t;

void amd_fspl(const amd_module_t *A, const minst_t *mi, amd_flop_t *x);
void amd_flw(uint16_t op, uint8_t fmt, int based, uint8_t w[4]);
uint32_t amd_inl(uint16_t op, int32_t val);

typedef struct { uint8_t vm, ex, lg; } amd_wait_t;
amd_wait_t amd_wmax(amd_target_t t);
uint16_t   amd_wput(amd_target_t t, amd_wait_t w);

enum { KF_BIT, KF_ACC, KF_VGPR, KF_SGPR, KF_VCC, KF_FSCR, KF_XNAK };

typedef struct {
    const char *name;
    uint8_t     off, shft, wid, kind, gen, dflt;
} amd_kdf_t;

extern const amd_kdf_t amd_kdf[];
extern const uint32_t  amd_nkdf;
int      amd_kdhas(amd_target_t t, uint32_t i);
void     amd_kdset(amd_kernel_descriptor_t *kd, uint32_t i, uint32_t v);
uint32_t amd_kdget(const amd_kernel_descriptor_t *kd, uint32_t i);
void     amd_kdini(amd_target_t t, amd_kernel_descriptor_t *kd);
void     amd_kdreg(const mfunc_t *F, amd_kernel_descriptor_t *kd);

extern const uint32_t amd_flt[9], amd_dfl[8];
int     amd_o32(uint16_t op);
int     amd_d64(uint16_t op);
int     amd_cmp(uint16_t op);
int     amd_dscl(uint16_t op);
int     amd_dfms(uint16_t op);
int     amd_fmod(uint16_t op);
uint8_t amd_opw(const amd_module_t *A, const minst_t *mi, uint32_t k);

extern const char *const amd_kinds[];
extern const char *const amd_spcs[];
const char *amd_pick(const char *const *l, const char *s, uint32_t n);

uint32_t amd_sput(amd_module_t *A, const char *s, uint32_t n);
int amd_nmok(const char *s, uint32_t n);
int amd_tgt(amd_module_t *A, uint32_t elfm);
int amd_tnam(amd_module_t *A, const char *chip);
int amd_dump(amd_module_t *A, const char *path, const char *kern);
int amd_asm(amd_module_t *A, const char *src, const char *out);
amd_module_t *amd_mnew(void);
void amd_mdel(amd_module_t *A);

typedef struct { const char *name, *text; } amd_rtn_t;
extern const amd_rtn_t amd_rtns[];
extern const uint32_t  amd_nrtn;
int amd_rtn(amd_module_t *L, const amd_module_t *A, const char *name);

#endif /* BARRACUDA_AMDGPU_ENCODE_H */
