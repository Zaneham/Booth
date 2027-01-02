/* booth_run.h -- the argument-staging and launch core kath's run verb drives. */

#ifndef BOOTH_RUN_H
#define BOOTH_RUN_H

#include "exec.h"

int  brun_dims(const char *s, uint32_t out[3]);
void brun_reset(void);
/* fw is the bytes the kernel takes for a float here, 0 when not known. */
int  brun_addarg(const char *spec, uint32_t fw);
int  brun_launch(const char *artefact, const char *kernel,
                 const char *target, const rt_dim_t *dim);

#define BRUN_ARMS 6

typedef struct {
    const char *name;
    const char *art;
    const char *kern;
} brun_arm_t;

int  brun_bench(const brun_arm_t *arms, uint32_t narm, const char *target,
                const rt_dim_t *dim, uint32_t rnds, uint32_t runs);

#endif /* BOOTH_RUN_H */
