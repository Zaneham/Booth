/* cx.h -- what this CPU can do, and the routines written for it */

#ifndef BOOTH_CX_H
#define BOOTH_CX_H

#include <stddef.h>
#include <stdint.h>

#if defined(__x86_64__) || defined(__amd64__)
#define CX_X64 1
#define CX_ABI __attribute__((sysv_abi))
#else
#define CX_X64 0
#define CX_ABI
#endif

#define CX_FMA    0x1u
#define CX_AVX2   0x2u
#define CX_AVX512 0x4u
#define CX_VNNI   0x8u

uint32_t cx_feat(void);

float cx_dot(const float *a, const float *b, size_t n);

#if CX_X64
void     cx_id(uint32_t leaf, uint32_t sub, uint32_t out[4]) CX_ABI;
uint32_t cx_xcr(void) CX_ABI;

/* Needs CX_FMA. */
float cx_dotv(const float *a, const float *b, size_t n) CX_ABI;
extern const unsigned char cx_dote[];
#endif

#endif
