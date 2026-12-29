/* kfd_rt.c -- Booth's AMD KFD launcher: /dev/kfd and a render node, no ROCm.
 * Linux only; the ELF reader and packet builder are portable for tests. */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "booth/kfd_rt.h"
#include "exec.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define PT_LOAD 1u
#define MAX_IMAGE (64u * 1024u * 1024u)
typedef struct { uint8_t id[16]; uint16_t type, machine; uint32_t ver; uint64_t entry, phoff, shoff; uint32_t flags; uint16_t ehsz, phentsz, phnum, shentsz, shnum, shstr; } eh_t;
typedef struct { uint32_t type, flags; uint64_t off, vaddr, paddr, filesz, memsz, align; } ph_t;
typedef struct { uint32_t name, type; uint64_t flags, addr, off, size; uint32_t link, info; uint64_t align, entsz; } sh_t;
typedef struct { uint32_t name; uint8_t info, other; uint16_t shndx; uint64_t val, size; } sym_t;
typedef struct { uint16_t hdr, setup, wx, wy, wz, r0; uint32_t gx, gy, gz, priv, grp; uint64_t ko, ka, r2, sig; } pkt_t;
typedef char kfd_sz_e[sizeof(eh_t) == 64 ? 1 : -1];
typedef char kfd_sz_p[sizeof(ph_t) == 56 ? 1 : -1];
typedef char kfd_sz_s[sizeof(sh_t) == 64 ? 1 : -1];
typedef char kfd_sz_y[sizeof(sym_t) == 24 ? 1 : -1];
typedef char kfd_sz_k[sizeof(pkt_t) == 64 ? 1 : -1];
static int kfd_ok(uint64_t o, uint64_t n, size_t len) { return o <= (uint64_t)len && n <= (uint64_t)len - o; }
static int kfd_head(const uint8_t *b, size_t n, eh_t *e)
{
    if (b == NULL || n < 64u) return KFD_RT_ERR_IO;
    memcpy(e, b, sizeof(*e));
    if (e->id[0] != 0x7Fu || e->id[1] != 'E' || e->id[2] != 'L' || e->id[3] != 'F' || e->id[4] != 2u || e->id[5] != 1u ||
        e->machine != 224u || e->phentsz != sizeof(ph_t) || e->shentsz != sizeof(sh_t) || e->phnum == 0u ||
        e->phnum > 64u || e->shnum == 0u || e->shnum > 512u || !kfd_ok(e->phoff, (uint64_t)e->phnum * sizeof(ph_t), n) ||
        !kfd_ok(e->shoff, (uint64_t)e->shnum * sizeof(sh_t), n)) return KFD_RT_ERR_IO;
    return KFD_RT_OK;
}
int kfd_img_parse(const uint8_t *b, size_t len, const char *kern, kfd_img_t *out)
{
    eh_t e; char want[256]; size_t wl; int rc;
    if (b == NULL || kern == NULL || out == NULL) return KFD_RT_ERR_ARG;
    memset(out, 0, sizeof(*out)); wl = strlen(kern);
    if (wl > 200u) return KFD_RT_ERR_ARG;
    memcpy(want, kern, wl); memcpy(want + wl, ".kd", 4);
    if ((rc = kfd_head(b, len, &e)) != KFD_RT_OK) return rc;
    out->image_align = 4096u;
    for (uint32_t i = 0; i < e.phnum; i++) {
        ph_t ph; uint64_t o = e.phoff + (uint64_t)i * sizeof(ph);
        if (!kfd_ok(o, sizeof(ph), len)) return KFD_RT_ERR_IO;
        memcpy(&ph, b + (size_t)o, sizeof(ph));
        if (ph.type != PT_LOAD) continue;
        if (ph.memsz < ph.filesz || !kfd_ok(ph.off, ph.filesz, len) || ph.memsz > MAX_IMAGE ||
            ph.vaddr > MAX_IMAGE || ph.vaddr + ph.memsz > MAX_IMAGE) return KFD_RT_ERR_IO;
        if (ph.vaddr + ph.memsz > out->image_size) out->image_size = ph.vaddr + ph.memsz;
        if (ph.align > out->image_align && ph.align <= (1u << 24)) out->image_align = ph.align;
        out->nload++;
    }
    if (out->nload == 0u || out->image_size == 0u) return KFD_RT_ERR_IO;
    for (uint32_t si = 0; si < e.shnum; si++) {
        sh_t sh, st; uint32_t ns, j; uint64_t o = e.shoff + (uint64_t)si * sizeof(sh);
        if (!kfd_ok(o, sizeof(sh), len)) return KFD_RT_ERR_IO;
        memcpy(&sh, b + (size_t)o, sizeof(sh));
        if ((sh.type != 2u && sh.type != 11u) || sh.entsz != sizeof(sym_t) || sh.link >= e.shnum ||
            sh.size % sizeof(sym_t) != 0u || !kfd_ok(sh.off, sh.size, len)) continue;
        o = e.shoff + (uint64_t)sh.link * sizeof(st);
        if (!kfd_ok(o, sizeof(st), len)) return KFD_RT_ERR_IO;
        memcpy(&st, b + (size_t)o, sizeof(st));
        if (st.type != 3u || !kfd_ok(st.off, st.size, len)) continue;
        ns = (uint32_t)(sh.size / sizeof(sym_t)); if (ns > 4096u) ns = 4096u;
        for (j = 1u; j < ns; j++) {
            sym_t y; uint64_t so = sh.off + (uint64_t)j * sizeof(y);
            if (!kfd_ok(so, sizeof(y), len)) break;
            memcpy(&y, b + (size_t)so, sizeof(y));
            if ((uint64_t)y.name >= st.size || st.size - y.name < wl + 4u || memcmp(b + (size_t)(st.off + y.name), want, wl + 4u) != 0) continue;
            for (uint32_t i = 0; i < e.phnum; i++) {
                ph_t ph; uint64_t fo, po = e.phoff + (uint64_t)i * sizeof(ph); uint32_t v[3];
                if (!kfd_ok(po, sizeof(ph), len)) return KFD_RT_ERR_IO;
                memcpy(&ph, b + (size_t)po, sizeof(ph));
                if (ph.type != PT_LOAD || y.val < ph.vaddr || y.val - ph.vaddr >= ph.filesz) continue;
                fo = ph.off + (y.val - ph.vaddr);
                if (!kfd_ok(fo, 12u, len)) return KFD_RT_ERR_IO;
                memcpy(v, b + (size_t)fo, sizeof(v));
                out->kd_value = y.val; out->group_size = v[0]; out->private_size = v[1]; out->kernarg_size = v[2];
                return KFD_RT_OK;
            }
        }
    }
    return KFD_RT_ERR_KERN;
}
int kfd_img_copy(uint8_t *img, size_t isz, const uint8_t *b, size_t len)
{
    eh_t e; int rc;
    if (img == NULL || b == NULL) return KFD_RT_ERR_ARG;
    if ((rc = kfd_head(b, len, &e)) != KFD_RT_OK) return rc;
    for (uint32_t i = 0; i < e.phnum; i++) {
        ph_t ph; uint64_t o = e.phoff + (uint64_t)i * sizeof(ph);
        if (!kfd_ok(o, sizeof(ph), len)) return KFD_RT_ERR_IO;
        memcpy(&ph, b + (size_t)o, sizeof(ph));
        if (ph.type != PT_LOAD) continue;
        if (ph.memsz < ph.filesz || !kfd_ok(ph.off, ph.filesz, len) || !kfd_ok(ph.vaddr, ph.memsz, isz)) return KFD_RT_ERR_IO;
        if (ph.filesz > 0u) memcpy(img + (size_t)ph.vaddr, b + (size_t)ph.off, (size_t)ph.filesz);
        if (ph.memsz > ph.filesz) memset(img + (size_t)ph.vaddr + (size_t)ph.filesz, 0, (size_t)(ph.memsz - ph.filesz));
    }
    return KFD_RT_OK;
}
int kfd_pkt_build(uint8_t pkt[64], uint64_t ko, uint64_t ka, uint32_t ks, uint32_t gs, uint32_t ps, uint64_t sig, const uint32_t grid[3], const uint32_t block[3])
{
    pkt_t p; uint32_t gx, gy, gz, bx, by, bz, dims; uint64_t tx, ty, tz;
    if (pkt == NULL || grid == NULL || block == NULL) return KFD_RT_ERR_ARG;
    gx = grid[0] ? grid[0] : 1u; gy = grid[1] ? grid[1] : 1u; gz = grid[2] ? grid[2] : 1u;
    bx = block[0] ? block[0] : 1u; by = block[1] ? block[1] : 1u; bz = block[2] ? block[2] : 1u;
    if (bx > 65535u || by > 65535u || bz > 65535u) return KFD_RT_ERR_ARG;
    tx = (uint64_t)gx * bx; ty = (uint64_t)gy * by; tz = (uint64_t)gz * bz;
    if (tx > 0xFFFFFFFFu || ty > 0xFFFFFFFFu || tz > 0xFFFFFFFFu) return KFD_RT_ERR_ARG;
    dims = 1u; if (gy > 1u || by > 1u) dims = 2u; if (gz > 1u || bz > 1u) dims = 3u;
    memset(&p, 0, sizeof(p));
    p.hdr = (uint16_t)((2u << 0) | (1u << 8) | (2u << 9) | (2u << 11)); p.setup = (uint16_t)dims;
    p.wx = (uint16_t)bx; p.wy = (uint16_t)by; p.wz = (uint16_t)bz;
    p.gx = (uint32_t)tx; p.gy = (uint32_t)ty; p.gz = (uint32_t)tz;
    p.priv = ps; p.grp = gs; p.ko = ko; p.ka = ka; p.sig = sig; (void)ks;
    memcpy(pkt, &p, sizeof(p)); return KFD_RT_OK;
}
int kfd_chip_name(uint32_t gfxv, char *out, size_t n)
{
    uint32_t maj, min, step;
    if (out == NULL || n == 0u) return KFD_RT_ERR_ARG;
    if (gfxv == 90010u) { snprintf(out, n, "gfx90a"); return KFD_RT_OK; }
    maj = gfxv / 10000u; min = (gfxv / 100u) % 100u; step = gfxv % 100u;
    if (maj < 6u || maj > 99u || min > 9u || step > 9u) { out[0] = '\0'; return KFD_RT_ERR_ARG; }
    snprintf(out, n, "gfx%u%u%u", maj, min, step);
    return KFD_RT_OK;
}
static uint64_t kfd_up(uint64_t v, uint64_t a) { return (v + a - 1u) & ~(a - 1u); }
int kfd_scratch_plan(kfd_scratch_plan_t *out, uint32_t gfxv, uint32_t priv_bytes,
                     uint32_t wave_size, uint32_t xcc, uint32_t total_cu,
                     uint32_t slots_cu, uint32_t engines, uint64_t scratch_va)
{
    uint32_t major, align, lane_align, shift, srd3, max_ws;
    uint64_t per_item, wave_bytes, slots, total, per_xcc, waves, wavesize;
    if (out == NULL) return KFD_RT_ERR_ARG;
    memset(out, 0, sizeof(*out));
    major = gfxv / 10000u;
    if (major < 8u || major > 12u || wave_size == 0u || xcc == 0u ||
        total_cu == 0u || slots_cu == 0u) return KFD_RT_ERR_ARG;
    if (engines == 0u) engines = 1u;
    align = major >= 11u ? 256u : 1024u;
    lane_align = align / wave_size;
    if (lane_align == 0u) return KFD_RT_ERR_ARG;
    per_item = kfd_up(priv_bytes ? priv_bytes : 1u, lane_align);
    wave_bytes = per_item * wave_size;
    slots = kfd_up(total_cu, engines) * (uint64_t)slots_cu;
    total = wave_bytes * slots;
    if (per_item > 0xFFFFFFFFull || wave_bytes > 0xFFFFFFFFull || total == 0u) return KFD_RT_ERR_ARG;
    per_xcc = total / xcc;
    if (per_xcc == 0u || per_xcc > 0xFFFFFFFFull) return KFD_RT_ERR_ARG;
    shift = major >= 11u ? 8u : 10u;
    max_ws = major >= 12u ? 0x3FFFFu : (major == 11u ? 0x7FFFu : 0x1FFFu);
    wavesize = wave_bytes >> shift;
    if (wavesize == 0u || wavesize > max_ws) return KFD_RT_ERR_ARG;
    if (major >= 11u) waves = (total / wave_bytes) / engines;
    else waves = per_xcc / wave_bytes;
    if (waves == 0u) return KFD_RT_ERR_ARG;
    if (waves > 0xFFFu) waves = 0xFFFu;
    out->tmpring_size = (uint32_t)((waves & 0xFFFu) | (wavesize << 12));
    out->wave64_lane_bytes = (uint32_t)(wave_bytes / 64u);
    out->per_item = (uint32_t)per_item;
    out->wave_bytes = (uint32_t)wave_bytes;
    out->total_bytes = total;
    out->srd[0] = (uint32_t)scratch_va;
    out->srd[1] = ((uint32_t)(scratch_va >> 32) & 0xFFFFu) |
                  ((major >= 11u) ? (1u << 30) : (1u << 31));
    out->srd[2] = (uint32_t)per_xcc;
    if (major >= 11u)
        srd3 = 4u | (5u << 3) | (6u << 6) | (7u << 9) | (0x14u << 12) | (1u << 23) | (2u << 28);
    else if (major == 10u)
        srd3 = 4u | (5u << 3) | (6u << 6) | (7u << 9) | (0x14u << 12) | (1u << 23) | (1u << 24) | (2u << 28);
    else
        srd3 = 4u | (5u << 3) | (6u << 6) | (7u << 9) | (4u << 12) | (4u << 15) | (1u << 19) | (3u << 21) | (1u << 23) | (1u << 24);
    out->srd[3] = srd3;
    return KFD_RT_OK;
}
#ifdef __linux__
#include <dirent.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif
#define KIO(dir, nr, t) ((unsigned long)(((unsigned long)(dir) << 30) | ((unsigned long)sizeof(t) << 16) | ((unsigned long)'K' << 8) | (unsigned long)(nr)))
#define KIR(nr, t) KIO(2, nr, t)
#define KIW(nr, t) KIO(1, nr, t)
#define KIWR(nr, t) KIO(3, nr, t)
struct kfd_ver { uint32_t major, minor; };
struct kfd_avm { uint32_t fd, gpu; };
struct kfd_alloc { uint64_t va, size, handle, off; uint32_t gpu, flags; };
struct kfd_free { uint64_t handle; };
struct kfd_map { uint64_t handle, ids; uint32_t n, ok; };
struct kfd_queue { uint64_t ring, wptr, rptr, doorbell; uint32_t ring_size, gpu, type, pct, prio, id; uint64_t eop, eop_size, cwsr; uint32_t cwsr_size, ctl_stack, sdma, pad; };
struct kfd_dq { uint32_t id, pad; };
struct kfd_upd { uint64_t ring; uint32_t qid, ring_size, pct, prio; };
struct kfd_pa { uint64_t lds_base, lds_limit, scratch_base, scratch_limit, gpuvm_base, gpuvm_limit; uint32_t gpu_id, pad; };
struct kfd_pa_req { uint64_t ptr; uint32_t n, pad; };
#define KFD_GET_VERSION KIR(0x01, struct kfd_ver)
#define KFD_CREATE_QUEUE KIWR(0x02, struct kfd_queue)
#define KFD_DESTROY_QUEUE KIWR(0x03, struct kfd_dq)
#define KFD_UPDATE_QUEUE KIW(0x07, struct kfd_upd)
#define KFD_GET_APERTURES KIWR(0x14, struct kfd_pa_req)
#define KFD_ACQUIRE_VM KIW(0x15, struct kfd_avm)
#define KFD_ALLOC KIWR(0x16, struct kfd_alloc)
#define KFD_FREE KIW(0x17, struct kfd_free)
#define KFD_MAP KIWR(0x18, struct kfd_map)
#define KFD_UNMAP KIWR(0x19, struct kfd_map)
#define F_VRAM 1u
#define F_GTT 2u
#define F_WR (1u << 31)
#define F_EX (1u << 30)
#define F_PUB (1u << 29)
#define F_NOSUB (1u << 28)
#define F_COH (1u << 26)
#define F_UNC (1u << 25)
#define KFD_MAX_ALLOC 64u
#define KFD_RING 0x4000u
#define KFD_KARG 4096u
typedef struct { uint32_t gpu_id, render_minor, gfxv, simd, spc, arrays, sae, xcc, cwsr, ctl, eop, dbg, maxw, slots_cu, wave_size; } topo_t;
typedef struct { uint64_t va, size, handle; } alloc_t;
typedef struct { int64_t kind; volatile int64_t value; uint8_t pad[48]; } kfd_sig_t;
typedef struct { int fd, rfd; uint32_t gpu_id, qid; int have_queue; void *ring, *ctrl, *wptr, *rptr, *eop, *cwsr, *karg; uint64_t ring_bytes, next_index; void *db_map; size_t db_map_len; uint64_t db_off, db_base; volatile uint64_t *db; alloc_t allocs[KFD_MAX_ALLOC]; uint32_t nalloc;
    uint32_t gfxv, wave_size, xcc, total_cu, slots_cu, engines, max_cu_id, max_wave_id; uint64_t lds_base, scratch_aperture_base; char chip[16];
    void *scratch; uint32_t scratch_per_item; int scratch_dirty; } ctx_t;
typedef char kfd_sz_sig[sizeof(kfd_sig_t) == 64 ? 1 : -1];
static ctx_t *kctx(kfd_dev_t *d) { return d ? (ctx_t *)d->_ctx : NULL; }
static uint64_t aup(uint64_t v, uint64_t a) { return (v + a - 1u) & ~(a - 1u); }
static int prop_u32(const char *buf, const char *key, uint32_t *out)
{
    size_t kl = strlen(key);
    for (const char *p = buf; *p; ) {
        const char *eol = strchr(p, '\n');
        if (strncmp(p, key, kl) == 0 && (p[kl] == ' ' || p[kl] == '\t')) {
            char *end = NULL; unsigned long v = strtoul(p + kl + 1, &end, 0);
            if (end != p + kl + 1) { *out = (uint32_t)v; return 1; }
        }
        if (eol == NULL) break;
        p = eol + 1;
    }
    return 0;
}
static int read_file(const char *path, char *buf, size_t cap)
{
    FILE *f = fopen(path, "rb"); size_t n;
    if (f == NULL) return 0;
    n = fread(buf, 1, cap - 1u, f); fclose(f); buf[n] = '\0'; return 1;
}
static void topo_sizes(topo_t *T)
{
    uint32_t g = T->gfxv, vgpr = 0x40000u, cu = 0, wave = 0, eop = 0; uint64_t wg, ctl, dbg;
    if (g < 80001u) return;
    if (T->spc > 0u) cu = T->simd / T->spc / (T->xcc ? T->xcc : 1u);
    if (T->sae > 0u) { uint32_t lim = (T->arrays / T->sae) * 512u; wave = g < 100100u ? cu * 40u : cu * 32u; if (g < 100100u && wave > lim) wave = lim; }
    if ((g / 100u * 100u) == 90400u || g == 90010u || g == 90008u) vgpr = 0x80000u;
    else if (g == 110000u || g == 110001u || g == 120000u || g == 120001u) vgpr = 0x60000u;
    wg = aup((uint64_t)cu * (vgpr + 0x4000u + 0x10000u + 0x1000u), 4096u);
    ctl = aup(48u + (uint64_t)wave * (g >= 100100u ? 12u : 8u), 4096u);
    if ((g / 10000u) * 10000u == 100000u && ctl > 0x7000u) ctl = 0x7000u;
    dbg = aup((uint64_t)wave * 32u, 64u);
    if (g == 80002u) eop = 0x8000u; else if (g >= 80000u) eop = 4096u;
    if (T->ctl == 0u) T->ctl = (uint32_t)ctl;
    if (T->cwsr == 0u) T->cwsr = (uint32_t)(ctl + wg);
    if (T->dbg == 0u) T->dbg = (uint32_t)dbg;
    if (T->eop == 0u) T->eop = eop;
}
static int topo_read(topo_t *T)
{
    const char *root = "/sys/class/kfd/kfd/topology/nodes"; char path[512], props[8192]; DIR *d = opendir(root); struct dirent *de; int best = 0, have = 0;
    memset(T, 0, sizeof(*T));
    if (d == NULL) return -1;
    while ((de = readdir(d)) != NULL) {
        char *end = NULL, gbuf[64]; long num = strtol(de->d_name, &end, 10); topo_t c;
        if (end == de->d_name || *end != '\0' || num <= 0 || (have && num >= best)) continue;
        snprintf(path, sizeof path, "%s/%s/gpu_id", root, de->d_name); if (!read_file(path, gbuf, sizeof gbuf)) continue;
        memset(&c, 0, sizeof(c)); c.gpu_id = (uint32_t)strtoul(gbuf, NULL, 0); if (c.gpu_id == 0u) continue;
        snprintf(path, sizeof path, "%s/%s/properties", root, de->d_name); if (!read_file(path, props, sizeof props)) continue;
        (void)prop_u32(props, "drm_render_minor", &c.render_minor); (void)prop_u32(props, "gfx_target_version", &c.gfxv);
        (void)prop_u32(props, "simd_count", &c.simd); (void)prop_u32(props, "simd_per_cu", &c.spc);
        (void)prop_u32(props, "array_count", &c.arrays); (void)prop_u32(props, "simd_arrays_per_engine", &c.sae);
        (void)prop_u32(props, "num_xcc", &c.xcc); (void)prop_u32(props, "max_waves_per_simd", &c.maxw);
        (void)prop_u32(props, "max_slots_scratch_cu", &c.slots_cu); (void)prop_u32(props, "wave_front_size", &c.wave_size);
        if (c.render_minor == 0u) continue;
        if (c.xcc == 0u) c.xcc = (c.gfxv >= 90400u && c.gfxv < 90600u) ? 8u : 1u;
        if (c.slots_cu == 0u) c.slots_cu = (c.gfxv < 100100u) ? 40u : 32u;
        if (c.wave_size == 0u) c.wave_size = (c.gfxv < 100000u) ? 64u : 32u;
        if (c.maxw == 0u) c.maxw = c.spc ? c.slots_cu / c.spc : 8u;
        topo_sizes(&c); *T = c; best = (int)num; have = 1;
    }
    closedir(d); return have ? 0 : -1;
}
static alloc_t *find_alloc(ctx_t *C, const void *p)
{
    uint64_t va = (uint64_t)(uintptr_t)p;
    for (uint32_t i = 0; i < C->nalloc; i++) if (C->allocs[i].va == va) return &C->allocs[i];
    return NULL;
}
static int find_cont(ctx_t *C, const void *p, size_t n)
{
    uint64_t va = (uint64_t)(uintptr_t)p;
    for (uint32_t i = 0; i < C->nalloc; i++) { alloc_t *a = &C->allocs[i]; if (va >= a->va && va - a->va <= a->size && (uint64_t)n <= a->size - (va - a->va)) return 1; }
    return 0;
}
static void free_handle(ctx_t *C, uint64_t h)
{
    uint32_t g = C->gpu_id; struct kfd_free f = { h }; struct kfd_map u = { h, (uint64_t)(uintptr_t)&g, 1u, 0u };
    (void)ioctl(C->fd, KFD_UNMAP, &u); (void)ioctl(C->fd, KFD_FREE, &f);
}
static void release(ctx_t *C, alloc_t *a)
{
    if (a == NULL || a->va == 0u) return;
    free_handle(C, a->handle); (void)munmap((void *)(uintptr_t)a->va, (size_t)a->size);
    *a = C->allocs[C->nalloc - 1u]; C->nalloc--;
}
static void *alloc_try(ctx_t *C, size_t size, const uint32_t *tries, unsigned ntries, uint64_t *hout)
{
    uint64_t want = size ? (uint64_t)size : 1u, sz; struct kfd_alloc al; uint32_t g = C->gpu_id; void *res, *m;
    if (want > (1024ull * 1024u * 1024u)) return NULL;
    sz = aup(want, 4096u);
    if (sz == 0u) return NULL;
    res = mmap(NULL, (size_t)sz, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (res == MAP_FAILED) return NULL;
    memset(&al, 0, sizeof(al)); al.va = (uint64_t)(uintptr_t)res; al.size = sz; al.gpu = g;
    for (unsigned i = 0; i < ntries; i++) {
        struct kfd_map mp; al.handle = 0; al.off = 0; al.flags = tries[i];
        if (ioctl(C->fd, KFD_ALLOC, &al) != 0) continue;
        memset(&mp, 0, sizeof(mp)); mp.handle = al.handle; mp.ids = (uint64_t)(uintptr_t)&g; mp.n = 1u;
        if (ioctl(C->fd, KFD_MAP, &mp) != 0) { free_handle(C, al.handle); continue; }
        m = mmap(res, (size_t)sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, C->rfd, (off_t)al.off);
        if (m == MAP_FAILED) {
            free_handle(C, al.handle);
            if (mmap(res, (size_t)sz, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) == MAP_FAILED) break;
            continue;
        }
        if (C->nalloc >= KFD_MAX_ALLOC) { free_handle(C, al.handle); break; }
        C->allocs[C->nalloc].va = (uint64_t)(uintptr_t)res; C->allocs[C->nalloc].size = sz; C->allocs[C->nalloc].handle = al.handle; C->nalloc++;
        if (hout != NULL) { *hout = al.handle; } return res;
    }
    (void)munmap(res, (size_t)sz); return NULL;
}
static void *alloc_user(ctx_t *C, size_t n)
{
    static const uint32_t t[3] = { F_GTT | F_WR | F_EX | F_NOSUB | F_COH | F_UNC | F_PUB, F_GTT | F_WR | F_EX | F_PUB, F_GTT | F_WR | F_EX };
    return alloc_try(C, n, t, 3u, NULL);
}
static void *alloc_dev(ctx_t *C, size_t n, uint64_t *h)
{
    static const uint32_t t[5] = { F_VRAM | F_WR | F_EX | F_PUB | F_NOSUB, F_VRAM | F_WR | F_EX | F_PUB, F_GTT | F_WR | F_EX | F_COH | F_NOSUB, F_GTT | F_WR | F_EX | F_COH, F_GTT | F_WR | F_EX };
    return alloc_try(C, n, t, 5u, h);
}
static void wr32(void *p, size_t off, uint32_t v) { memcpy((uint8_t *)p + off, &v, 4u); }
static void wr64(void *p, size_t off, uint64_t v) { memcpy((uint8_t *)p + off, &v, 8u); }
static void get_apertures(ctx_t *C, uint64_t *lds, uint64_t *scratch)
{
    struct kfd_pa pa[8]; struct kfd_pa_req rq; uint32_t n, i;
    *lds = 0u; *scratch = 0u;
    memset(&rq, 0, sizeof(rq));
    if (ioctl(C->fd, KFD_GET_APERTURES, &rq) != 0 || rq.n == 0u) return;
    n = rq.n > 8u ? 8u : rq.n;
    memset(pa, 0, sizeof(pa)); rq.ptr = (uint64_t)(uintptr_t)pa; rq.n = n;
    if (ioctl(C->fd, KFD_GET_APERTURES, &rq) != 0) return;
    for (i = 0u; i < rq.n && i < 8u; i++) {
        if (pa[i].gpu_id != C->gpu_id) continue;
        *lds = pa[i].lds_base; *scratch = pa[i].scratch_base; return;
    }
}
static void queue_desc_init(ctx_t *C)
{
    /* amd_queue_t prefix the CP reads for queue geometry and scratch bounds. */
    wr32(C->ctrl, 0u, 0u);                      /* HSA_QUEUE_TYPE_MULTI */
    wr32(C->ctrl, 4u, 1u);                      /* FEATURE_KERNEL_DISPATCH */
    wr64(C->ctrl, 8u, (uint64_t)(uintptr_t)C->ring);
    wr64(C->ctrl, 16u, 0u);
    wr32(C->ctrl, 24u, (uint32_t)(C->ring_bytes / 64u));
    wr64(C->ctrl, 32u, ~0ull);                  /* hsa_queue.id */
    wr64(C->ctrl, 56u, 0u);                     /* write_dispatch_id */
    wr32(C->ctrl, 64u, (uint32_t)(C->lds_base >> 32));
    wr32(C->ctrl, 68u, (uint32_t)(C->scratch_aperture_base >> 32));
    wr32(C->ctrl, 72u, C->max_cu_id);
    wr32(C->ctrl, 76u, C->max_wave_id);
    wr32(C->ctrl, 136u, 128u);                  /* read_dispatch_id offset */
    wr32(C->ctrl, 180u, 2u);                    /* IS_PTR64 */
    wr64(C->ctrl, 184u, ~0ull);                 /* scratch_max_use_index */
    wr64(C->ctrl, 200u, ~0ull);                 /* alt_scratch_max_use_index */
}
static int queue_pct(ctx_t *C, uint32_t pct)
{
    struct kfd_upd u; memset(&u, 0, sizeof(u));
    u.ring = (uint64_t)(uintptr_t)C->ring; u.qid = C->qid;
    u.ring_size = (uint32_t)C->ring_bytes; u.pct = pct; u.prio = 0u;
    return ioctl(C->fd, KFD_UPDATE_QUEUE, &u) == 0 ? KFD_RT_OK : KFD_RT_ERR_DRV;
}
static int scratch_ensure(ctx_t *C, uint32_t priv)
{
    kfd_scratch_plan_t sp; void *va; int rc;
    if (priv == 0u) return KFD_RT_OK;
    rc = kfd_scratch_plan(&sp, C->gfxv, priv, C->wave_size, C->xcc,
                          C->total_cu, C->slots_cu, C->engines, 0u);
    if (rc != KFD_RT_OK) return rc;
    if (C->scratch != NULL && sp.per_item <= C->scratch_per_item) return KFD_RT_OK;
    if (sp.total_bytes > (uint64_t)(1024u * 1024u * 1024u)) return KFD_RT_ERR_MEM;
    va = alloc_user(C, (size_t)sp.total_bytes);
    if (va == NULL) return KFD_RT_ERR_MEM;
    memset(va, 0, (size_t)sp.total_bytes);
    rc = kfd_scratch_plan(&sp, C->gfxv, priv, C->wave_size, C->xcc,
                          C->total_cu, C->slots_cu, C->engines, (uint64_t)(uintptr_t)va);
    if (rc != KFD_RT_OK) { release(C, find_alloc(C, va)); return rc; }
    wr32(C->ctrl, 140u, sp.tmpring_size);
    wr32(C->ctrl, 144u, sp.srd[0]); wr32(C->ctrl, 148u, sp.srd[1]);
    wr32(C->ctrl, 152u, sp.srd[2]); wr32(C->ctrl, 156u, sp.srd[3]);
    wr64(C->ctrl, 160u, (uint64_t)(uintptr_t)va);
    wr32(C->ctrl, 176u, sp.wave64_lane_bytes);
    __sync_synchronize();
    if (C->scratch != NULL) release(C, find_alloc(C, C->scratch));
    C->scratch = va; C->scratch_per_item = sp.per_item; C->scratch_dirty = 1;
    return KFD_RT_OK;
}
static int scratch_reload(ctx_t *C)
{
    int rc;
    if (!C->scratch_dirty) return KFD_RT_OK;
    rc = queue_pct(C, 0u); if (rc != KFD_RT_OK) return rc;
    rc = queue_pct(C, 100u); if (rc != KFD_RT_OK) return rc;
    C->scratch_dirty = 0;
    return KFD_RT_OK;
}
static void ctx_close(ctx_t *C)
{
    if (C == NULL) return;
    if (C->have_queue) { struct kfd_dq d = { C->qid, 0u }; (void)ioctl(C->fd, KFD_DESTROY_QUEUE, &d); }
    if (C->db_map != NULL) (void)munmap(C->db_map, C->db_map_len);
    while (C->nalloc > 0u) release(C, &C->allocs[C->nalloc - 1u]);
    if (C->rfd >= 0) { close(C->rfd); } if (C->fd >= 0) { close(C->fd); } free(C);
}
static int wait_sig(volatile int64_t *s)
{
    struct timespec t0, t1, sl = { 0, 100000L }; uint64_t spins = 0;
    if (clock_gettime(CLOCK_MONOTONIC, &t0) != 0) return -1;
    for (;;) {
        if (__atomic_load_n(s, __ATOMIC_ACQUIRE) < 1) return 0;
        if ((++spins & 0x3FFu) == 0u) { if (clock_gettime(CLOCK_MONOTONIC, &t1) != 0 || t1.tv_sec - t0.tv_sec >= 10) return -1; (void)nanosleep(&sl, NULL); }
        if (spins > ((uint64_t)1u << 34)) return -1;
    }
}
static int kfd_rt_init(kfd_dev_t *dev)
{
    topo_t T; ctx_t *C; struct kfd_ver ver; struct kfd_avm av; struct kfd_queue q;
    char rpath[64]; void *m = MAP_FAILED; size_t ml = 0;
    if (dev == NULL) return KFD_RT_ERR_ARG;
    memset(dev, 0, sizeof(*dev)); if (topo_read(&T) != 0) return KFD_RT_ERR_NODRV;
    C = (ctx_t *)calloc(1, sizeof(*C)); if (C == NULL) return KFD_RT_ERR_MEM;
    C->fd = -1; C->rfd = -1; C->gpu_id = T.gpu_id; C->fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (C->fd < 0) { free(C); return KFD_RT_ERR_NODRV; }
    snprintf(rpath, sizeof rpath, "/dev/dri/renderD%u", T.render_minor); C->rfd = open(rpath, O_RDWR | O_CLOEXEC);
    if (C->rfd < 0) { close(C->fd); free(C); return KFD_RT_ERR_NODRV; }
    memset(&ver, 0, sizeof(ver)); if (ioctl(C->fd, KFD_GET_VERSION, &ver) != 0) { ctx_close(C); return KFD_RT_ERR_DRV; }
    memset(&av, 0, sizeof(av)); av.fd = (uint32_t)C->rfd; av.gpu = C->gpu_id;
    if (ioctl(C->fd, KFD_ACQUIRE_VM, &av) != 0) { ctx_close(C); return KFD_RT_ERR_DRV; }
    C->gfxv = T.gfxv; C->wave_size = T.wave_size; C->xcc = T.xcc ? T.xcc : 1u;
    C->total_cu = T.spc ? T.simd / T.spc : 0u; C->slots_cu = T.slots_cu;
    C->engines = (T.sae > 0u && T.arrays >= T.sae) ? T.arrays / T.sae : 1u;
    C->max_cu_id = C->total_cu ? C->total_cu - 1u : 0u;
    C->max_wave_id = (T.maxw && T.spc) ? T.maxw * T.spc - 1u : (C->slots_cu ? C->slots_cu - 1u : 0u);
    (void)kfd_chip_name(T.gfxv, C->chip, sizeof(C->chip));
    get_apertures(C, &C->lds_base, &C->scratch_aperture_base);
    C->ring_bytes = KFD_RING; C->ring = alloc_user(C, (size_t)C->ring_bytes); C->ctrl = alloc_user(C, 4096u);
    if (C->ring == NULL || C->ctrl == NULL) { ctx_close(C); return KFD_RT_ERR_MEM; }
    memset(C->ctrl, 0, 4096u);
    C->wptr = (uint8_t *)C->ctrl + 56u; C->rptr = (uint8_t *)C->ctrl + 128u;
    for (uint64_t o = 0; o < C->ring_bytes; o += 64u) { uint16_t inv = 1u; memcpy((uint8_t *)C->ring + (size_t)o, &inv, 2u); }
    if (T.eop != 0u) { C->eop = alloc_user(C, (size_t)T.eop); if (C->eop == NULL) { ctx_close(C); return KFD_RT_ERR_MEM; } }
    if (T.cwsr != 0u) {
        uint64_t per = (uint64_t)T.cwsr + T.dbg; C->cwsr = alloc_user(C, (size_t)aup(per * (T.xcc ? T.xcc : 1u), 4096u));
        if (C->cwsr == NULL) { ctx_close(C); return KFD_RT_ERR_MEM; }
    }
    queue_desc_init(C);
    memset(&q, 0, sizeof(q)); q.ring = (uint64_t)(uintptr_t)C->ring; q.ring_size = (uint32_t)C->ring_bytes; q.gpu = C->gpu_id;
    q.type = 2u; q.pct = 100u; q.prio = 0u; q.wptr = (uint64_t)(uintptr_t)C->wptr; q.rptr = (uint64_t)(uintptr_t)C->rptr;
    q.eop = (uint64_t)(uintptr_t)C->eop; q.eop_size = T.eop; q.cwsr = (uint64_t)(uintptr_t)C->cwsr; q.cwsr_size = T.cwsr; q.ctl_stack = T.ctl;
    if (ioctl(C->fd, KFD_CREATE_QUEUE, &q) != 0) { ctx_close(C); return KFD_RT_ERR_DRV; }
    C->qid = q.id; C->have_queue = 1; C->db_off = q.doorbell;
    { static const size_t lens[5] = { 0x2000u, 0x1000u, 0x4000u, 0x8000u, 0x10000u };
      for (unsigned i = 0; i < 5u && m == MAP_FAILED; i++) { ml = lens[i]; C->db_base = C->db_off & ~((uint64_t)ml - 1u); m = mmap(NULL, ml, PROT_READ | PROT_WRITE, MAP_SHARED, C->fd, (off_t)C->db_base); } }
    if (m == MAP_FAILED) { ctx_close(C); return KFD_RT_ERR_DRV; }
    C->db_map = m; C->db_map_len = ml; C->db = (volatile uint64_t *)((uint8_t *)m + (size_t)(C->db_off - C->db_base));
    dev->_ctx = C; return KFD_RT_OK;
}
static void kfd_rt_shut(kfd_dev_t *dev)
{
    if (dev == NULL || dev->_ctx == NULL) return;
    ctx_close(kctx(dev)); memset(dev, 0, sizeof(*dev));
}
static int kr_load(kfd_dev_t *dev, const char *path, const char *kern, kfd_kern_t *out)
{
    static uint8_t buf[1024u * 1024u]; ctx_t *C = kctx(dev); kfd_img_t img; FILE *f; long sz; size_t n; void *va; uint64_t h = 0; int rc;
    if (C == NULL || path == NULL || kern == NULL || out == NULL) return KFD_RT_ERR_ARG;
    memset(out, 0, sizeof(*out)); f = fopen(path, "rb"); if (f == NULL) return KFD_RT_ERR_IO;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return KFD_RT_ERR_IO; }
    sz = ftell(f); rewind(f); if (sz <= 0 || (size_t)sz > sizeof(buf)) { fclose(f); return KFD_RT_ERR_IO; }
    n = fread(buf, 1, (size_t)sz, f); fclose(f); if (n != (size_t)sz) return KFD_RT_ERR_IO;
    rc = kfd_img_parse(buf, n, kern, &img); if (rc != KFD_RT_OK) return rc;
    va = alloc_dev(C, (size_t)img.image_size, &h); if (va == NULL) return KFD_RT_ERR_MEM;
    memset(va, 0, (size_t)img.image_size); rc = kfd_img_copy((uint8_t *)va, (size_t)img.image_size, buf, n);
    if (rc != KFD_RT_OK) { release(C, find_alloc(C, va)); return rc; }
    (void)msync(va, (size_t)img.image_size, MS_SYNC); __sync_synchronize();
    out->kernel_object = (uint64_t)(uintptr_t)va + img.kd_value; out->image_va = (uint64_t)(uintptr_t)va; out->image_handle = h;
    out->image_size = (size_t)aup(img.image_size, 4096u); out->kernarg_size = img.kernarg_size; out->group_size = img.group_size; out->private_size = img.private_size;
    return KFD_RT_OK;
}
static void kr_unload(kfd_dev_t *dev, kfd_kern_t *kern)
{
    ctx_t *C = kctx(dev); if (C == NULL || kern == NULL) return;
    if (kern->image_va != 0u) { release(C, find_alloc(C, (void *)(uintptr_t)kern->image_va)); } memset(kern, 0, sizeof(*kern));
}
static void *kr_alloc(kfd_dev_t *dev, size_t n) { ctx_t *C = kctx(dev); return C ? alloc_user(C, n) : NULL; }
static void kr_free(kfd_dev_t *dev, void *p) { ctx_t *C = kctx(dev); if (C != NULL && p != NULL) release(C, find_alloc(C, p)); } static int kr_xfer(kfd_dev_t *dev, void *dst, const void *src, size_t n, int h2d)
{
    ctx_t *C = kctx(dev); if (C == NULL || (n > 0u && (dst == NULL || src == NULL))) return KFD_RT_ERR_ARG;
    if (n == 0u) { return KFD_RT_OK; } if (!find_cont(C, h2d ? dst : src, n)) return KFD_RT_ERR_ARG;
    memcpy(dst, src, n); return KFD_RT_OK;
}
static int kr_h2d(kfd_dev_t *dev, void *dst, const void *src, size_t n) { return kr_xfer(dev, dst, src, n, 1); }
static int kr_d2h(kfd_dev_t *dev, void *dst, const void *src, size_t n) { return kr_xfer(dev, dst, src, n, 0); }
static int kr_launch(kfd_dev_t *dev, const kfd_kern_t *kern, uint32_t grid_x, uint32_t grid_y, uint32_t grid_z, uint32_t block_x, uint32_t block_y, uint32_t block_z, const void *args, uint32_t args_size)
{
    ctx_t *C = kctx(dev); uint8_t pkt[64], *slotp; uint32_t grid[3] = { grid_x, grid_y, grid_z }, block[3] = { block_x, block_y, block_z };
    uint64_t idx, slot; kfd_sig_t *sig; int rc;
    if (C == NULL || kern == NULL || kern->kernel_object == 0u) return KFD_RT_ERR_ARG;
    if (kern->kernarg_size > KFD_KARG || args_size > KFD_KARG || (args_size > 0u && args == NULL)) return KFD_RT_ERR_ARG;
    rc = scratch_ensure(C, kern->private_size); if (rc != KFD_RT_OK) return rc;
    rc = scratch_reload(C); if (rc != KFD_RT_OK) return rc;
    if (C->karg == NULL) { C->karg = alloc_user(C, KFD_KARG * 2u); if (C->karg == NULL) return KFD_RT_ERR_MEM; }
    memset(C->karg, 0, KFD_KARG); if (args_size > 0u) memcpy(C->karg, args, args_size);
    sig = (kfd_sig_t *)((uint8_t *)C->karg + KFD_KARG); memset(sig, 0, sizeof(*sig)); sig->kind = 1; __atomic_store_n(&sig->value, 1, __ATOMIC_RELEASE);
    rc = kfd_pkt_build(pkt, kern->kernel_object, (uint64_t)(uintptr_t)C->karg, kern->kernarg_size, kern->group_size, kern->private_size, (uint64_t)(uintptr_t)sig, grid, block);
    if (rc != KFD_RT_OK) return rc;
    idx = C->next_index; slot = (idx % (C->ring_bytes / 64u)) * 64u; slotp = (uint8_t *)C->ring + (size_t)slot; memcpy(slotp, pkt, 64u);
    __atomic_store_n(&((uint64_t *)C->wptr)[0], idx + 1u, __ATOMIC_RELEASE); __sync_synchronize(); __atomic_store_n(C->db, idx, __ATOMIC_RELEASE);
    C->next_index = idx + 1u; return wait_sig(&sig->value) == 0 ? KFD_RT_OK : KFD_RT_ERR_TIMEOUT;
}
static int kr_sync(kfd_dev_t *dev) { return kctx(dev) != NULL ? KFD_RT_OK : KFD_RT_ERR_ARG; }
static const char *amx_arch(void *d) { ctx_t *C = kctx((kfd_dev_t *)d); return (C != NULL && C->chip[0] != '\0') ? C->chip : NULL; }
#else
static int kfd_rt_init(kfd_dev_t *d) { if (d) memset(d, 0, sizeof(*d)); return KFD_RT_ERR_NODRV; }
static void kfd_rt_shut(kfd_dev_t *d) { (void)d; }
static int kr_load(kfd_dev_t *d, const char *p, const char *k, kfd_kern_t *o) { (void)d; (void)p; (void)k; if (o) memset(o, 0, sizeof(*o)); return KFD_RT_ERR_NODRV; }
static void kr_unload(kfd_dev_t *d, kfd_kern_t *k) { (void)d; if (k) memset(k, 0, sizeof(*k)); }
static void *kr_alloc(kfd_dev_t *d, size_t n) { (void)d; (void)n; return NULL; }
static void kr_free(kfd_dev_t *d, void *p) { (void)d; (void)p; }
static int kr_h2d(kfd_dev_t *d, void *a, const void *b, size_t n) { (void)d; (void)a; (void)b; (void)n; return KFD_RT_ERR_NODRV; }
static int kr_d2h(kfd_dev_t *d, void *a, const void *b, size_t n) { (void)d; (void)a; (void)b; (void)n; return KFD_RT_ERR_NODRV; }
static int kr_launch(kfd_dev_t *d, const kfd_kern_t *k, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz, const void *a, uint32_t as) { (void)d; (void)k; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz; (void)a; (void)as; return KFD_RT_ERR_NODRV; }
static int kr_sync(kfd_dev_t *d) { (void)d; return KFD_RT_ERR_NODRV; }
static const char *amx_arch(void *d) { (void)d; return NULL; }
#endif
static int amx_map(int rc)
{
    return rc == KFD_RT_OK ? RT_OK : rc == KFD_RT_ERR_NODRV ? RT_ENODRV : rc == KFD_RT_ERR_IO ? RT_EIO : rc == KFD_RT_ERR_KERN ? RT_EKERN : rc == KFD_RT_ERR_ARG ? RT_EINPUT : RT_EDRV;
}
static int amx_open(void *d) { return amx_map(kfd_rt_init((kfd_dev_t *)d)); }
static void amx_shut(void *d) { kfd_rt_shut((kfd_dev_t *)d); }
static int amx_load(void *d, const char *p, const char *k, void *o) { return amx_map(kr_load((kfd_dev_t *)d, p, k, (kfd_kern_t *)o)); }
static void amx_unload(void *d, void *k) { kr_unload((kfd_dev_t *)d, (kfd_kern_t *)k); }
static rt_ptr amx_alloc(void *d, size_t n) { return (rt_ptr)(uintptr_t)kr_alloc((kfd_dev_t *)d, n); }
static void amx_dfre(void *d, rt_ptr p) { kr_free((kfd_dev_t *)d, (void *)(uintptr_t)p); }
static int amx_h2d(void *d, rt_ptr a, const void *b, size_t n) { return amx_map(kr_h2d((kfd_dev_t *)d, (void *)(uintptr_t)a, b, n)); }
static int amx_d2h(void *d, void *a, rt_ptr b, size_t n) { return amx_map(kr_d2h((kfd_dev_t *)d, a, (const void *)(uintptr_t)b, n)); }
static int amx_sync(void *d) { return amx_map(kr_sync((kfd_dev_t *)d)); }
static int amx_run(void *d, const void *k, const rt_dim_t *dim, const rt_arg_t *args, uint32_t nargs)
{
    uint8_t karg[32u * 8u + 18u]; uint32_t off = 0u, g[3], i; uint16_t b[3];
    if (dim->shmem != 0u) return RT_EUNSUP;
    if (nargs > 32u) return RT_EINPUT;
    memset(karg, 0, sizeof karg);
    for (i = 0; i < nargs; i++) { if (args[i].p == NULL || args[i].size > 8u) return RT_EINPUT; memcpy(karg + off, args[i].p, args[i].size); off += 8u; }
    for (i = 0; i < 3u; i++) { g[i] = dim->grid[i] ? dim->grid[i] : 1u; if (dim->block[i] > 65535u) return RT_EINPUT; b[i] = (uint16_t)(dim->block[i] ? dim->block[i] : 1u); }
    memcpy(karg + off, g, sizeof g); memcpy(karg + off + 12u, b, sizeof b); off += 18u;
    return amx_map(kr_launch((kfd_dev_t *)d, (const kfd_kern_t *)k, g[0], g[1], g[2], b[0], b[1], b[2], karg, off));
}
const rt_desc_t amd_rt_desc = {
    .name = "amdgpu", .artefact = "hsaco", .dev_size = (uint32_t)sizeof(kfd_dev_t), .kern_size = (uint32_t)sizeof(kfd_kern_t),
    .open = amx_open, .shut = amx_shut, .load = amx_load, .unload = amx_unload, .alloc = amx_alloc, .dfre = amx_dfre,
    .h2d = amx_h2d, .d2h = amx_d2h, .run = amx_run, .sync = amx_sync, .hmap = NULL, .hfre = NULL, .trak = NULL, .errs = NULL,
    .arch = amx_arch
};
