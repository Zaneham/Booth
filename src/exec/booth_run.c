/* booth_run.c -- stage a kernel's arguments and run it on whatever is plugged in */

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

#include "exec.h"
#include "booth_run.h"

#define MAX_ARGS   32
#define MAX_PATH   260
#define MAX_BYTES  (256u * 1024u * 1024u)

enum { A_IN, A_OUT, A_IO, A_VAL };

typedef struct {
    int      kind;
    char     path[MAX_PATH];
    size_t   bytes;
    rt_ptr   dptr;
    void    *host;
    uint8_t  klass;
    union { uint32_t u; int32_t i; float f; double d; } val;
} slot_t;

static slot_t   slots[MAX_ARGS];
static rt_arg_t args[MAX_ARGS];
static uint32_t nslot;

/* "16" or "16,4" or "16,4,2". Missing dimensions are 1, as everywhere else. */
int brun_dims(const char *s, uint32_t out[3])
{
    out[0] = out[1] = out[2] = 1u;
    for (int i = 0; i < 3 && *s != '\0'; i++) {
        char *end = NULL;
        unsigned long v = strtoul(s, &end, 10);
        if (end == s || v == 0ul) return 0;
        out[i] = (uint32_t)v;
        s = (*end == ',') ? end + 1 : end;
    }
    return 1;
}

static void *slurp(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long n = ftell(f);
    rewind(f);
    if (n < 0 || (unsigned long)n > MAX_BYTES) { fclose(f); return NULL; }

    void *p = malloc((size_t)n ? (size_t)n : 1u);
    if (p == NULL) { fclose(f); return NULL; }
    if (fread(p, 1, (size_t)n, f) != (size_t)n) { free(p); fclose(f); return NULL; }
    fclose(f);
    *len = (size_t)n;
    return p;
}

static int spill(const char *path, const void *p, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (f == NULL) return 0;
    size_t w = fwrite(p, 1, n, f);
    int closed = (fclose(f) == 0);
    return w == n && closed;
}

void brun_reset(void)
{
    for (uint32_t i = 0; i < nslot; i++) {
        free(slots[i].host);
        slots[i].host = NULL;
    }
    memset(slots, 0, sizeof slots);
    nslot = 0;
}

/* One argument spec into the next slot. Buffers are sized here, not staged. */
int brun_addarg(const char *s, uint32_t fw)
{
    if (nslot >= MAX_ARGS) return 0;
    slot_t *sl = &slots[nslot];
    const char *c = strchr(s, ':');
    if (c == NULL) return 0;
    size_t klen = (size_t)(c - s);
    const char *rest = c + 1;

    if (klen == 3 && !strncmp(s, "u32", 3)) {
        sl->kind = A_VAL; sl->klass = RT_K_INT; sl->bytes = 4;
        sl->val.u = (uint32_t)strtoul(rest, NULL, 0);
        nslot++; return 1;
    }
    if (klen == 3 && !strncmp(s, "i32", 3)) {
        sl->kind = A_VAL; sl->klass = RT_K_INT; sl->bytes = 4;
        sl->val.i = (int32_t)strtol(rest, NULL, 0);
        nslot++; return 1;
    }
    if (klen == 3 && (!strncmp(s, "f32", 3) || !strncmp(s, "f64", 3))) {
        int f32 = s[1] == '3';
        if (fw == 0) fw = f32 ? 4u : 8u;
        sl->kind = A_VAL; sl->klass = RT_K_FLT; sl->bytes = fw;
        if (fw == 4)  sl->val.f = f32 ? strtof(rest, NULL) : (float)strtod(rest, NULL);
        else          sl->val.d = f32 ? (double)strtof(rest, NULL) : strtod(rest, NULL);
        nslot++; return 1;
    }

    if (klen == 2 && !strncmp(s, "in", 2)) sl->kind = A_IN;
    else if (klen == 2 && !strncmp(s, "io", 2)) sl->kind = A_IO;
    else if (klen == 3 && !strncmp(s, "out", 3)) sl->kind = A_OUT;
    else return 0;
    sl->klass = RT_K_INT;

    if (sl->kind == A_OUT) {
        /* out:PATH:BYTES, and the path may itself hold a colon on Windows. */
        const char *last = strrchr(rest, ':');
        if (last == NULL) return 0;
        size_t plen = (size_t)(last - rest);
        if (plen == 0 || plen >= MAX_PATH) return 0;
        memcpy(sl->path, rest, plen);
        sl->path[plen] = '\0';
        unsigned long b = strtoul(last + 1, NULL, 0);
        if (b == 0ul || b > MAX_BYTES) return 0;
        sl->bytes = (size_t)b;
        nslot++; return 1;
    }

    if (strlen(rest) >= MAX_PATH) return 0;
    strcpy(sl->path, rest);
    nslot++; return 1;
}

static void release(rt_dev_t *dev)
{
    for (uint32_t i = 0; i < nslot; i++) {
        if (slots[i].dptr != 0) rt_free(dev, slots[i].dptr);
        free(slots[i].host);
        slots[i].host = NULL;
        slots[i].dptr = 0;
    }
}

static int stage(rt_dev_t *dev)
{
    for (uint32_t i = 0; i < nslot; i++) {
        slot_t *sl = &slots[i];
        if (sl->kind == A_VAL) continue;

        if (sl->kind == A_IN || sl->kind == A_IO) {
            sl->host = slurp(sl->path, &sl->bytes);
            if (sl->host == NULL) {
                fprintf(stderr, "kath run: cannot read %s\n", sl->path);
                return RT_EIO;
            }
        } else {
            sl->host = calloc(1, sl->bytes);
            if (sl->host == NULL) return RT_EINPUT;
        }

        sl->dptr = rt_alloc(dev, sl->bytes);
        if (sl->dptr == 0) {
            fprintf(stderr, "kath run: out of device memory for %s\n", sl->path);
            return RT_EDRV;
        }

        if (sl->kind == A_IN || sl->kind == A_IO) {
            int rc = rt_h2d(dev, sl->dptr, sl->host, sl->bytes);
            if (rc != RT_OK) {
                fprintf(stderr, "kath run: upload %s: %s\n",
                        sl->path, rt_errs(dev, rc));
                return rc;
            }
        }
    }
    return RT_OK;
}

/* A buffer argument is its device address, so the address is what gets passed
 * and rt_arg_t.size is the width of that address. */
static void build_args(void)
{
    for (uint32_t i = 0; i < nslot; i++) {
        args[i].klass = slots[i].klass;
        if (slots[i].kind == A_VAL) {
            args[i].p = &slots[i].val;
            args[i].size = (uint32_t)slots[i].bytes;
        } else {
            args[i].p = &slots[i].dptr;
            args[i].size = (uint32_t)sizeof(rt_ptr);
        }
    }
}

static int fetch(rt_dev_t *dev)
{
    for (uint32_t i = 0; i < nslot; i++) {
        slot_t *sl = &slots[i];
        if (sl->kind != A_OUT && sl->kind != A_IO) continue;

        int rc = rt_d2h(dev, sl->host, sl->dptr, sl->bytes);
        if (rc != RT_OK) {
            fprintf(stderr, "kath run: download %s: %s\n",
                    sl->path, rt_errs(dev, rc));
            return rc;
        }
        if (!spill(sl->path, sl->host, sl->bytes)) {
            fprintf(stderr, "kath run: cannot write %s\n", sl->path);
            return RT_EIO;
        }
        printf("wrote %s (%lu bytes)\n", sl->path, (unsigned long)sl->bytes);
    }
    return RT_OK;
}

int brun_launch(const char *artefact, const char *kernel,
                const char *target, const rt_dim_t *dim)
{
    if (target != NULL && rt_find(target) == NULL) {
        fprintf(stderr, "kath run: no target named '%s'.", target);
        if (rt_list[0] == NULL) {
            fputs(" None are registered.\n", stderr);
        } else {
            fputs(" Known:", stderr);
            for (uint32_t i = 0; i < RT_MAX && rt_list[i] != NULL; i++)
                fprintf(stderr, " %s", rt_list[i]->name);
            fputc('\n', stderr);
        }
        return 2;
    }

    rt_dev_t dev;
    int rc = rt_open(&dev, target);
    if (rc != RT_OK) {
        fprintf(stderr, "kath run: %s\n", rt_errs(&dev, rc));
        return 1;
    }

    rt_kern_t kern;
    rc = rt_load(&dev, artefact, kernel, &kern);
    if (rc != RT_OK) {
        fprintf(stderr, "kath run: %s: %s\n", artefact, rt_errs(&dev, rc));
        rt_shut(&dev);
        return 1;
    }

    rc = stage(&dev);
    if (rc == RT_OK) {
        build_args();
        rc = rt_run(&dev, &kern, dim, args, nslot);
        if (rc != RT_OK)
            fprintf(stderr, "kath run: launch: %s\n", rt_errs(&dev, rc));
    }
    if (rc == RT_OK) {
        rc = rt_sync(&dev);
        if (rc != RT_OK)
            fprintf(stderr, "kath run: %s\n", rt_errs(&dev, rc));
    }
    if (rc == RT_OK) rc = fetch(&dev);

    release(&dev);
    rt_unload(&dev, &kern);
    rt_shut(&dev);
    return (rc == RT_OK) ? 0 : 1;
}

#define B_RNDS  32u
#define B_RUNS  64u

static uint64_t samp[BRUN_ARMS][B_RNDS * B_RUNS];
static uint64_t rmed[BRUN_ARMS][B_RNDS];
static uint32_t dsum[BRUN_ARMS];

static uint64_t now_ns(void)
{
#ifdef _WIN32
    LARGE_INTEGER f, t;
    if (!QueryPerformanceFrequency(&f) || !QueryPerformanceCounter(&t)) return 0;
    uint64_t fq = (uint64_t)f.QuadPart, tk = (uint64_t)t.QuadPart;
    return tk / fq * 1000000000ull + tk % fq * 1000000000ull / fq;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#endif
}

static uint64_t med(uint64_t *v, uint32_t n)
{
    for (uint32_t i = 1; i < n; i++) {
        uint64_t x = v[i];
        uint32_t j = i;
        while (j > 0 && v[j - 1] > x) { v[j] = v[j - 1]; j--; }
        v[j] = x;
    }
    return v[n / 2u];
}

static int refill(slot_t *sl)
{
    FILE *f = fopen(sl->path, "rb");
    if (f == NULL) return RT_EIO;
    size_t got = fread(sl->host, 1, sl->bytes, f);
    fclose(f);
    return got == sl->bytes ? RT_OK : RT_EIO;
}

static int reload(rt_dev_t *dev, int outs)
{
    for (uint32_t i = 0; i < nslot; i++) {
        slot_t *sl = &slots[i];
        if (sl->kind == A_VAL) continue;
        if (sl->kind == A_OUT) {
            if (!outs) continue;
            memset(sl->host, 0, sl->bytes);
        }
        int rc = rt_h2d(dev, sl->dptr, sl->host, sl->bytes);
        if (rc != RT_OK) return rc;
    }
    return RT_OK;
}

static int once(rt_dev_t *dev, const rt_kern_t *k, const rt_dim_t *dim,
                int outs, uint64_t *ns)
{
    int rc = reload(dev, outs);
    if (rc != RT_OK) return rc;
    uint64_t t0 = now_ns();
    rc = rt_run(dev, k, dim, args, nslot);
    if (rc == RT_OK) rc = rt_sync(dev);
    *ns = now_ns() - t0;
    return rc;
}

static int digest(rt_dev_t *dev, const rt_kern_t *k, const rt_dim_t *dim,
                  uint32_t *out)
{
    uint64_t ns;
    uint32_t h = 2166136261u;
    int rc = once(dev, k, dim, 1, &ns);
    for (uint32_t i = 0; rc == RT_OK && i < nslot; i++) {
        slot_t *sl = &slots[i];
        if (sl->kind != A_OUT && sl->kind != A_IO) continue;
        rc = rt_d2h(dev, sl->host, sl->dptr, sl->bytes);
        if (rc != RT_OK) break;
        const unsigned char *p = (const unsigned char *)sl->host;
        for (size_t b = 0; b < sl->bytes; b++) h = (h ^ p[b]) * 16777619u;
        if (sl->kind == A_IO) rc = refill(sl);
    }
    *out = h;
    return rc;
}

static int timeit(rt_dev_t *dev, const rt_kern_t *kern, uint32_t narm,
                  const rt_dim_t *dim, uint32_t rnds, uint32_t runs)
{
    uint64_t ns;
    int rc = RT_OK;
    for (uint32_t a = 0; rc == RT_OK && a < narm; a++)
        rc = once(dev, &kern[a], dim, 0, &ns);
    for (uint32_t r = 0; r < rnds; r++) {
        for (uint32_t a = 0; a < narm; a++) {
            uint64_t *v = &samp[a][r * runs];
            for (uint32_t i = 0; rc == RT_OK && i < runs; i++)
                rc = once(dev, &kern[a], dim, 0, &v[i]);
            if (rc != RT_OK) return rc;
            rmed[a][r] = med(v, runs);
        }
    }
    for (uint32_t a = 0; rc == RT_OK && a < narm; a++)
        rc = digest(dev, &kern[a], dim, &dsum[a]);
    return rc;
}

static void show(const brun_arm_t *arms, uint32_t narm, uint32_t rnds,
                 uint32_t runs)
{
    uint64_t base = 0;
    int same = 1;
    printf("%-8s %12s %12s %9s %15s  %s\n",
           "arm", "min us", "median us", "vs first", "round to round", "output");
    for (uint32_t a = 0; a < narm; a++) {
        uint64_t lo = rmed[a][0], hi = rmed[a][0];
        for (uint32_t r = 1; r < rnds; r++) {
            if (rmed[a][r] < lo) lo = rmed[a][r];
            if (rmed[a][r] > hi) hi = rmed[a][r];
        }
        uint64_t m = med(samp[a], rnds * runs), mn = samp[a][0];
        if (a == 0) base = m ? m : 1u;
        uint64_t pc = m * 100u / base;
        uint64_t sp = lo ? (hi - lo) * 1000u / lo : 0u;
        if (dsum[a] != dsum[0]) same = 0;
        printf("%-8s %10lu.%01lu %10lu.%01lu %5lu.%02lux %13lu.%01lu%%  %08lx\n",
               arms[a].name,
               (unsigned long)(mn / 1000u), (unsigned long)(mn % 1000u / 100u),
               (unsigned long)(m / 1000u), (unsigned long)(m % 1000u / 100u),
               (unsigned long)(pc / 100u), (unsigned long)(pc % 100u),
               (unsigned long)(sp / 10u), (unsigned long)(sp % 10u),
               (unsigned long)dsum[a]);
    }
    puts(same ? "every arm wrote the same output" : "the outputs DIFFER");
}

int brun_bench(const brun_arm_t *arms, uint32_t narm, const char *target,
               const rt_dim_t *dim, uint32_t rnds, uint32_t runs)
{
    static rt_kern_t kern[BRUN_ARMS];
    if (narm == 0 || narm > BRUN_ARMS || rnds == 0 || rnds > B_RNDS
        || runs == 0 || runs > B_RUNS) {
        fprintf(stderr, "kath bench: up to %u arms, %u rounds and %u runs\n",
                (unsigned)BRUN_ARMS, B_RNDS, B_RUNS);
        return 2;
    }

    rt_dev_t dev;
    int rc = rt_open(&dev, target);
    if (rc != RT_OK) {
        fprintf(stderr, "kath bench: %s\n", rt_errs(&dev, rc));
        return 1;
    }

    uint32_t nk = 0;
    for (; nk < narm; nk++) {
        rc = rt_load(&dev, arms[nk].art, arms[nk].kern, &kern[nk]);
        if (rc != RT_OK) {
            fprintf(stderr, "kath bench: %s: %s\n", arms[nk].art, rt_errs(&dev, rc));
            break;
        }
    }
    if (rc == RT_OK) rc = stage(&dev);
    if (rc == RT_OK) {
        build_args();
        rc = timeit(&dev, kern, narm, dim, rnds, runs);
        if (rc != RT_OK) fprintf(stderr, "kath bench: %s\n", rt_errs(&dev, rc));
    }
    if (rc == RT_OK) show(arms, narm, rnds, runs);

    release(&dev);
    for (uint32_t i = 0; i < nk; i++) rt_unload(&dev, &kern[i]);
    rt_shut(&dev);
    return (rc == RT_OK) ? 0 : 1;
}
