#ifndef TISS_H
#define TISS_H

#include <stddef.h>
#include <stdint.h>
#include "tharns.h"

#define TI_SBUF (1 << 20)

extern char obuf[TH_BUFSZ];
extern char sbuf[TI_SBUF];

int bcnt(const char *ir, const char *label, const char *needle);
int bcnt_from(const char *ir, const char *from, const char *label,
              const char *needle);
int is_run(const char *src, const char *args, int32_t out[8]);
int is_obj(const char *src, const char *krn, const char *flags,
           const char *args, int32_t out[8]);
int is_sass(const char *flags, const char *src, uint32_t *top,
            uint32_t *home, uint32_t *lmem);
int as_trip(const char *src, const char *tgt);
size_t is_file(const char *path);
uint64_t is_le(size_t at, unsigned n);

#endif
