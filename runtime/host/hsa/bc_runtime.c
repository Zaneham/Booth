/* bc_runtime.c — Booth HSA Runtime Launcher
 * dlopen's libhsa-runtime64.so. No compile-time ROCm dependency. Linux only. */

#ifdef __linux__

#include "booth/bc_runtime.h"
#include "booth/bc_abend.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <dlfcn.h>
#include <elf.h>

/* ---- HSA Type Definitions ---- */

typedef uint32_t hsa_status_t;

#define HSA_STATUS_SUCCESS   0x0
#define HSA_STATUS_INFO_BREAK 0x1

typedef struct { uint64_t handle; } hsa_agent_t;
typedef struct { uint64_t handle; } hsa_signal_t;
typedef struct { uint64_t handle; } hsa_region_t;
typedef struct { uint64_t handle; } hsa_executable_t;
typedef struct { uint64_t handle; } hsa_executable_symbol_t;
typedef struct { uint64_t handle; } hsa_code_object_reader_t;
typedef struct { uint64_t handle; } hsa_loaded_code_object_t;
typedef struct { uint64_t handle; } hsa_amd_memory_pool_t;
typedef int64_t hsa_signal_value_t;

/* AMD memory pool constants */
#define HSA_AMD_SEGMENT_GLOBAL                    0
#define HSA_AMD_MEMORY_POOL_INFO_SEGMENT          0
#define HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS     1
#define HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG   8
#define HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE      2

/* HSA queue — layout must match ABI exactly */
typedef struct {
    uint32_t    type;
    uint32_t    features;
    void       *base_address;
    hsa_signal_t doorbell_signal;
    uint32_t    size;
    uint32_t    reserved1;
    uint64_t    id;
} hsa_queue_t;

/* AQL dispatch packet — 64 bytes */
typedef struct {
    uint16_t    header;
    uint16_t    setup;
    uint16_t    workgroup_size_x;
    uint16_t    workgroup_size_y;
    uint16_t    workgroup_size_z;
    uint16_t    reserved0;
    uint32_t    grid_size_x;
    uint32_t    grid_size_y;
    uint32_t    grid_size_z;
    uint32_t    private_segment_size;
    uint32_t    group_segment_size;
    uint64_t    kernel_object;
    void       *kernarg_address;
    uint64_t    reserved2;
    hsa_signal_t completion_signal;
} hsa_kernel_dispatch_packet_t;

/* ---- HSA Constants ---- */

#define HSA_DEVICE_TYPE_GPU             1
#define HSA_AGENT_INFO_DEVICE           17
#define HSA_AGENT_INFO_QUEUE_MAX_SIZE   14
#define HSA_QUEUE_TYPE_SINGLE           1
#define HSA_PROFILE_FULL                1
#define HSA_FLOAT_ROUNDING_DEFAULT      0

/* Packet header fields */
#define HSA_PKT_TYPE_DISPATCH           2
#define HSA_PKT_HEADER_TYPE             0
#define HSA_PKT_HEADER_BARRIER          8
#define HSA_PKT_HEADER_SCACQUIRE        9
#define HSA_PKT_HEADER_SCRELEASE       11
#define HSA_FENCE_SCOPE_SYSTEM          2
#define HSA_DISPATCH_SETUP_DIMS         0

/* Region info */
#define HSA_REGION_INFO_SEGMENT         0
#define HSA_REGION_INFO_GLOBAL_FLAGS    1
#define HSA_REGION_SEGMENT_GLOBAL       0
#define HSA_REGION_FLAG_KERNARG         1
#define HSA_REGION_FLAG_COARSE          4

/* Signal wait */
#define HSA_SIGNAL_CONDITION_LT         2
#define HSA_WAIT_STATE_BLOCKED          0

/* Executable symbol info */
#define HSA_SYM_INFO_KERNEL_OBJECT      22
#define HSA_SYM_INFO_KERNARG_SIZE       11
#define HSA_SYM_INFO_GROUP_SIZE         13
#define HSA_SYM_INFO_PRIVATE_SIZE       14

/* ---- Function Pointer Types ---- */

typedef hsa_status_t (*pfn_init_t)(void);
typedef hsa_status_t (*pfn_shut_down_t)(void);
typedef hsa_status_t (*pfn_iterate_agents_t)(
    hsa_status_t(*)(hsa_agent_t, void*), void*);
typedef hsa_status_t (*pfn_agent_get_info_t)(
    hsa_agent_t, uint32_t, void*);
typedef hsa_status_t (*pfn_queue_create_t)(
    hsa_agent_t, uint32_t, uint32_t,
    void(*)(hsa_status_t, hsa_queue_t*, void*), void*,
    uint32_t, uint32_t, hsa_queue_t**);
typedef hsa_status_t (*pfn_queue_destroy_t)(hsa_queue_t*);
typedef hsa_status_t (*pfn_signal_create_t)(
    hsa_signal_value_t, uint32_t, const hsa_agent_t*, hsa_signal_t*);
typedef hsa_status_t (*pfn_signal_destroy_t)(hsa_signal_t);
typedef void (*pfn_signal_store_relaxed_t)(
    hsa_signal_t, hsa_signal_value_t);
typedef hsa_signal_value_t (*pfn_signal_wait_scacquire_t)(
    hsa_signal_t, uint32_t, hsa_signal_value_t, uint64_t, uint32_t);
typedef hsa_status_t (*pfn_mem_alloc_t)(hsa_region_t, size_t, void**);
typedef hsa_status_t (*pfn_mem_free_t)(void*);
typedef hsa_status_t (*pfn_mem_copy_t)(void*, const void*, size_t);
typedef hsa_status_t (*pfn_iterate_regions_t)(
    hsa_agent_t, hsa_status_t(*)(hsa_region_t, void*), void*);
typedef hsa_status_t (*pfn_region_get_info_t)(
    hsa_region_t, uint32_t, void*);
typedef hsa_status_t (*pfn_reader_create_t)(
    const void*, size_t, hsa_code_object_reader_t*);
typedef hsa_status_t (*pfn_reader_destroy_t)(
    hsa_code_object_reader_t);
typedef hsa_status_t (*pfn_exec_create_alt_t)(
    uint32_t, uint32_t, const char*, hsa_executable_t*);
typedef hsa_status_t (*pfn_exec_load_agent_t)(
    hsa_executable_t, hsa_agent_t, hsa_code_object_reader_t,
    const char*, hsa_loaded_code_object_t*);
typedef hsa_status_t (*pfn_exec_freeze_t)(
    hsa_executable_t, const char*);
typedef hsa_status_t (*pfn_exec_get_symbol_t)(
    hsa_executable_t, const char*, const hsa_agent_t*,
    hsa_executable_symbol_t*);
typedef hsa_status_t (*pfn_symbol_get_info_t)(
    hsa_executable_symbol_t, uint32_t, void*);
typedef hsa_status_t (*pfn_exec_destroy_t)(hsa_executable_t);
typedef uint64_t (*pfn_queue_load_write_idx_t)(const hsa_queue_t*);
typedef void (*pfn_queue_store_write_idx_t)(
    const hsa_queue_t*, uint64_t);

/* AMD memory pool extensions */
typedef hsa_status_t (*pfn_amd_pool_alloc_t)(
    hsa_amd_memory_pool_t, size_t, uint32_t, void**);
typedef hsa_status_t (*pfn_amd_pool_free_t)(void*);
typedef hsa_status_t (*pfn_amd_iterate_pools_t)(
    hsa_agent_t, hsa_status_t(*)(hsa_amd_memory_pool_t, void*), void*);
typedef hsa_status_t (*pfn_amd_pool_get_info_t)(
    hsa_amd_memory_pool_t, uint32_t, void*);
typedef hsa_status_t (*pfn_amd_allow_access_t)(
    uint32_t, const hsa_agent_t*, const uint32_t*, const void*);

/* ---- Internal Device Structure ---- */

typedef struct {
    void *hsa_lib;

    /* HSA function pointers */
    pfn_init_t                  hsa_init;
    pfn_shut_down_t             hsa_shut_down;
    pfn_iterate_agents_t        iterate_agents;
    pfn_agent_get_info_t        agent_get_info;
    pfn_queue_create_t          queue_create;
    pfn_queue_destroy_t         queue_destroy;
    pfn_signal_create_t         signal_create;
    pfn_signal_destroy_t        signal_destroy;
    pfn_signal_store_relaxed_t  signal_store_relaxed;
    pfn_signal_wait_scacquire_t signal_wait;
    pfn_mem_alloc_t             mem_alloc;
    pfn_mem_free_t              mem_free;
    pfn_mem_copy_t              mem_copy;
    pfn_iterate_regions_t       iterate_regions;
    pfn_region_get_info_t       region_get_info;
    pfn_reader_create_t         reader_create;
    pfn_reader_destroy_t        reader_destroy;
    pfn_exec_create_alt_t       exec_create;
    pfn_exec_load_agent_t       exec_load;
    pfn_exec_freeze_t           exec_freeze;
    pfn_exec_get_symbol_t       exec_get_symbol;
    pfn_symbol_get_info_t       symbol_get_info;
    pfn_exec_destroy_t          exec_destroy;
    pfn_queue_load_write_idx_t  queue_load_write_idx;
    pfn_queue_store_write_idx_t queue_store_write_idx;

    /* AMD memory pool extensions — because hsa_memory_allocate
     * gives memory the scalar unit can't read on MI300X. Cheers AMD. */
    pfn_amd_pool_alloc_t    amd_palloc;
    pfn_amd_pool_free_t     amd_pfree;
    pfn_amd_iterate_pools_t amd_ipools;
    pfn_amd_pool_get_info_t amd_pinfo;
    pfn_amd_allow_access_t  amd_allow;

    /* Device state */
    hsa_agent_t  gpu_agent;
    hsa_queue_t *queue;
    hsa_region_t kernarg_region;
    hsa_region_t device_region;
    hsa_amd_memory_pool_t kernarg_pool;  /* AMD pool: the one that works */
    int          initialized;

    /* ABEND fault diagnostics — heap-allocated (~37KB) */
    ab_ctx_t    *abend;
} bc_device_impl_t;

_Static_assert(sizeof(bc_device_impl_t) <= BC_DEVICE_OPAQUE_SIZE,
               "BC_DEVICE_OPAQUE_SIZE too small — increase it");

static bc_device_impl_t *D_of(bc_device_t *dev)
{
    return (bc_device_impl_t *)dev->_data;
}

/* ---- dlsym Helper ---- */

#define LOAD(field, name) do { \
    *(void **)(&D->field) = dlsym(D->hsa_lib, name); \
    if (!D->field) { \
        fprintf(stderr, "bc_runtime: missing %s\n", name); \
        dlclose(D->hsa_lib); D->hsa_lib = NULL; \
        return BC_RT_ERR_DLSYM; \
    } \
} while(0)

/* ---- HSA Iteration Callbacks ---- */

static hsa_status_t find_gpu_cb(hsa_agent_t agent, void *data)
{
    bc_device_impl_t *D = (bc_device_impl_t *)data;
    uint32_t dev_type = 0;
    D->agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &dev_type);
    if (dev_type == HSA_DEVICE_TYPE_GPU) {
        D->gpu_agent = agent;
        return HSA_STATUS_INFO_BREAK;
    }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_kernarg_cb(hsa_region_t region, void *data)
{
    bc_device_impl_t *D = (bc_device_impl_t *)data;
    uint32_t segment = 0;
    D->region_get_info(region, HSA_REGION_INFO_SEGMENT, &segment);
    if (segment != HSA_REGION_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    uint32_t flags = 0;
    D->region_get_info(region, HSA_REGION_INFO_GLOBAL_FLAGS, &flags);
    if (flags & HSA_REGION_FLAG_KERNARG) {
        D->kernarg_region = region;
        return HSA_STATUS_INFO_BREAK;
    }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_device_cb(hsa_region_t region, void *data)
{
    bc_device_impl_t *D = (bc_device_impl_t *)data;
    uint32_t segment = 0;
    D->region_get_info(region, HSA_REGION_INFO_SEGMENT, &segment);
    if (segment != HSA_REGION_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    uint32_t flags = 0;
    D->region_get_info(region, HSA_REGION_INFO_GLOBAL_FLAGS, &flags);
    if (flags & HSA_REGION_FLAG_COARSE) {
        D->device_region = region;
        return HSA_STATUS_INFO_BREAK;
    }
    return HSA_STATUS_SUCCESS;
}

/* ---- AMD Pool Discovery ---- */

/* Find the kernarg pool the way HIP does it, not the way the HSA
 * spec says to. The spec is a lovely work of fiction. */
static hsa_status_t find_kpool_cb(hsa_amd_memory_pool_t pool, void *data)
{
    bc_device_impl_t *D = (bc_device_impl_t *)data;
    uint32_t segment = 0;
    D->amd_pinfo(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment);
    if (segment != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    uint32_t flags = 0;
    D->amd_pinfo(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    if (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE) {
        D->kernarg_pool = pool;
        return HSA_STATUS_INFO_BREAK;
    }
    return HSA_STATUS_SUCCESS;
}

/* ---- Queue Error Callback ---- */

/* Called by HSA when the queue faults — aperture violations, invalid
 * packets, the usual GPU misdemeanours. Maps HSA status to an ABEND
 * code and fires the dump. This is where the magic happens. */
static void bc_qerr(hsa_status_t status, hsa_queue_t *source, void *data)
{
    (void)source;
    ab_ctx_t *A = (ab_ctx_t *)data;
    if (!A) return;

    /* Map HSA queue error to ABEND code.
     * HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION = 41 (0x29)
     * HSA_STATUS_ERROR_MEMORY_FAULT = 43 (0x2B) */
    uint16_t code = AB_G0FF;
    if (status == 41)       /* MEMORY_APERTURE_VIOLATION */
        code = AB_G0C5;
    else if (status == 43)  /* MEMORY_FAULT */
        code = AB_G0C4;
    else if (status == 42)  /* ILLEGAL_INSTRUCTION */
        code = AB_G0C1;

    A->code = code;
    A->reason = (uint32_t)status;
    A->faulted = 1;

    ab_dump(A, stderr);
}

/* ---- Init / Shutdown ---- */

int bc_device_init(bc_device_t *dev)
{
    memset(dev, 0, sizeof(*dev));
    bc_device_impl_t *D = D_of(dev);

    D->hsa_lib = dlopen("libhsa-runtime64.so", RTLD_NOW);
    if (!D->hsa_lib)
        D->hsa_lib = dlopen("/opt/rocm/lib/libhsa-runtime64.so", RTLD_NOW);
    if (!D->hsa_lib) {
        fprintf(stderr, "bc_runtime: cannot load libhsa-runtime64.so: %s\n",
                dlerror());
        return BC_RT_ERR_DLOPEN;
    }

    LOAD(hsa_init,           "hsa_init");
    LOAD(hsa_shut_down,      "hsa_shut_down");
    LOAD(iterate_agents,     "hsa_iterate_agents");
    LOAD(agent_get_info,     "hsa_agent_get_info");
    LOAD(queue_create,       "hsa_queue_create");
    LOAD(queue_destroy,      "hsa_queue_destroy");
    LOAD(signal_create,      "hsa_signal_create");
    LOAD(signal_destroy,     "hsa_signal_destroy");
    LOAD(signal_store_relaxed, "hsa_signal_store_relaxed");
    LOAD(signal_wait,        "hsa_signal_wait_scacquire");
    LOAD(mem_alloc,          "hsa_memory_allocate");
    LOAD(mem_free,           "hsa_memory_free");
    LOAD(mem_copy,           "hsa_memory_copy");
    LOAD(iterate_regions,    "hsa_agent_iterate_regions");
    LOAD(region_get_info,    "hsa_region_get_info");
    LOAD(reader_create,      "hsa_code_object_reader_create_from_memory");
    LOAD(reader_destroy,     "hsa_code_object_reader_destroy");
    LOAD(exec_create,        "hsa_executable_create_alt");
    LOAD(exec_load,          "hsa_executable_load_agent_code_object");
    LOAD(exec_freeze,        "hsa_executable_freeze");
    LOAD(exec_get_symbol,    "hsa_executable_get_symbol_by_name");
    LOAD(symbol_get_info,    "hsa_executable_symbol_get_info");
    LOAD(exec_destroy,       "hsa_executable_destroy");
    LOAD(queue_load_write_idx,  "hsa_queue_load_write_index_relaxed");
    LOAD(queue_store_write_idx, "hsa_queue_store_write_index_relaxed");
    LOAD(amd_palloc,  "hsa_amd_memory_pool_allocate");
    LOAD(amd_pfree,   "hsa_amd_memory_pool_free");
    LOAD(amd_ipools,  "hsa_amd_agent_iterate_memory_pools");
    LOAD(amd_pinfo,   "hsa_amd_memory_pool_get_info");
    LOAD(amd_allow,   "hsa_amd_agents_allow_access");

    hsa_status_t st = D->hsa_init();
    if (st != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "bc_runtime: hsa_init failed (0x%x)\n", st);
        dlclose(D->hsa_lib);
        return BC_RT_ERR_HSA;
    }

    D->gpu_agent.handle = 0;
    D->iterate_agents(find_gpu_cb, D);
    if (D->gpu_agent.handle == 0) {
        fprintf(stderr, "bc_runtime: no AMD GPU found\n");
        D->hsa_shut_down();
        dlclose(D->hsa_lib);
        return BC_RT_ERR_NO_GPU;
    }

    D->kernarg_region.handle = 0;
    D->iterate_regions(D->gpu_agent, find_kernarg_cb, D);
    if (D->kernarg_region.handle == 0) {
        fprintf(stderr, "bc_runtime: kernarg memory region not found\n");
        D->hsa_shut_down();
        dlclose(D->hsa_lib);
        return BC_RT_ERR_NO_MEM;
    }

    D->device_region.handle = 0;
    D->iterate_regions(D->gpu_agent, find_device_cb, D);
    if (D->device_region.handle == 0) {
        fprintf(stderr, "bc_runtime: device memory region not found\n");
        D->hsa_shut_down();
        dlclose(D->hsa_lib);
        return BC_RT_ERR_NO_MEM;
    }

    /* AMD pool discovery — find kernarg pool the way HIP does it */
    D->kernarg_pool.handle = 0;
    D->amd_ipools(D->gpu_agent, find_kpool_cb, D);
    if (D->kernarg_pool.handle == 0) {
        fprintf(stderr, "bc_runtime: AMD kernarg pool not found\n");
        D->hsa_shut_down();
        dlclose(D->hsa_lib);
        return BC_RT_ERR_NO_MEM;
    }
    fprintf(stderr, "bc_runtime: AMD kernarg pool found (handle=0x%lx)\n",
            (unsigned long)D->kernarg_pool.handle);

    /* ABEND diagnostics — init before queue so we can hook the
     * queue error callback. Aperture violations are queue errors,
     * not VM faults, so the system event handler alone won't catch them. */
    D->abend = (ab_ctx_t *)calloc(1, sizeof(ab_ctx_t));
    if (D->abend)
        ab_init(D->abend, D->hsa_lib);

    uint32_t queue_size = 0;
    D->agent_get_info(D->gpu_agent, HSA_AGENT_INFO_QUEUE_MAX_SIZE,
                      &queue_size);
    if (queue_size == 0) queue_size = 128;

    st = D->queue_create(D->gpu_agent, queue_size, HSA_QUEUE_TYPE_SINGLE,
                         bc_qerr, D->abend, UINT32_MAX, UINT32_MAX,
                         &D->queue);
    if (st != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "bc_runtime: queue_create failed (0x%x)\n", st);
        D->hsa_shut_down();
        dlclose(D->hsa_lib);
        return BC_RT_ERR_HSA;
    }

    D->initialized = 1;

    fprintf(stderr, "bc_runtime: GPU ready, queue size %u\n", queue_size);
    return BC_RT_OK;
}

void bc_device_shutdown(bc_device_t *dev)
{
    bc_device_impl_t *D = D_of(dev);
    if (!D->initialized) return;

    if (D->abend) { ab_shut(D->abend); free(D->abend); }
    if (D->queue)    D->queue_destroy(D->queue);
    D->hsa_shut_down();
    if (D->hsa_lib)  dlclose(D->hsa_lib);

    memset(dev, 0, sizeof(*dev));
}

/* ---- Device printf ---- */

#define PRT_SIZE (1024u * 1024)
#define PRT_HEAD 8u
#define PRT_ARGS 32u
#define PRT_WMAX 65535u
#define PRT_NONE 0xFFFFFFFFu

typedef struct {
    uint64_t base;
    uint32_t off;
    uint32_t size;
    uint8_t *obj;
    uint8_t *host;
} prt_t;

typedef struct {
    const uint8_t *p, *end;
    uint64_t       val;
    const char    *str;
    char           kind;
} mpk_t;

static int rgok(uint64_t off, uint64_t len, uint64_t size)
{
    return off <= size && len <= size - off;
}

static uint64_t mpbe(const uint8_t *p, uint32_t n)
{
    uint64_t v = 0;
    for (uint32_t i = 0; i < n; i++) v = (v << 8) | p[i];
    return v;
}

static int mptok(mpk_t *m)
{
    uint8_t b;
    uint32_t n = 0;
    uint64_t skip = 0;

    if (m->p >= m->end) return 0;
    b = *m->p++;
    m->val = 0;
    m->str = NULL;
    m->kind = 'x';
    if (b < 0x80)      { m->kind = 'u'; m->val = b; return 1; }
    if (b < 0x90)      { m->kind = 'm'; m->val = b & 15u; return 1; }
    if (b < 0xA0)      { m->kind = 'a'; m->val = b & 15u; return 1; }
    if (b < 0xC0)      { m->kind = 's'; m->val = b & 31u; }
    else if (b >= 0xE0 || b == 0xC0 || b == 0xC2 || b == 0xC3) return 1;
    else if (b >= 0xC4 && b <= 0xC6) { n = 1u << (b - 0xC4); m->kind = 'b'; }
    else if (b >= 0xC7 && b <= 0xC9) { n = 1u << (b - 0xC7); m->kind = 'e'; }
    else if (b == 0xCA) skip = 4;
    else if (b == 0xCB) skip = 8;
    else if (b >= 0xCC && b <= 0xCF) { n = 1u << (b - 0xCC); m->kind = 'u'; }
    else if (b >= 0xD0 && b <= 0xD3) skip = 1ull << (b - 0xD0);
    else if (b >= 0xD4 && b <= 0xD8) skip = 1ull + (1ull << (b - 0xD4));
    else if (b >= 0xD9 && b <= 0xDB) { n = 1u << (b - 0xD9); m->kind = 's'; }
    else if (b == 0xDC || b == 0xDD) { n = b == 0xDC ? 2 : 4; m->kind = 'a'; }
    else if (b == 0xDE || b == 0xDF) { n = b == 0xDE ? 2 : 4; m->kind = 'm'; }
    else return 0;

    if (n > (size_t)(m->end - m->p)) return 0;
    if (n) { m->val = mpbe(m->p, n); m->p += n; }
    if (m->kind == 's' || m->kind == 'b') skip = m->val;
    if (m->kind == 'e') skip = m->val + 1;
    if (skip > (size_t)(m->end - m->p)) return 0;
    if (m->kind == 's') m->str = (const char *)m->p;
    m->p += skip;
    return 1;
}

static int mpis(const mpk_t *m, const char *s)
{
    return m->kind == 's' && m->val == strlen(s) && memcmp(m->str, s, (size_t)m->val) == 0;
}

static int mpskp(mpk_t *m)
{
    uint64_t need = 1;

    while (need > 0) {
        if (!mptok(m)) return 0;
        need--;
        if (m->kind == 'a') need += m->val;
        if (m->kind == 'm') need += 2 * m->val;
    }
    return 1;
}

static int prtag(mpk_t *m, uint32_t *off)
{
    uint64_t na, nk, at;
    int hit;

    if (!mptok(m) || m->kind != 'a') return 0;
    for (na = m->val; na > 0; na--) {
        if (!mptok(m) || m->kind != 'm') return 0;
        hit = 0;
        at = PRT_NONE;
        for (nk = m->val; nk > 0; nk--) {
            int isk, iso;
            if (!mptok(m)) return 0;
            isk = mpis(m, ".value_kind");
            iso = mpis(m, ".offset");
            if (!isk && !iso) { if (!mpskp(m)) return 0; continue; }
            if (!mptok(m)) return 0;
            if (isk) hit = mpis(m, "hidden_printf_buffer");
            else if (m->kind == 'u') at = m->val;
        }
        if (hit && at < PRT_NONE) *off = (uint32_t)at;
    }
    return 1;
}

static uint32_t prtkn(const uint8_t *d, size_t n, const char *sym)
{
    mpk_t m;
    uint64_t nr, nk, nf;

    memset(&m, 0, sizeof m);
    m.p = d;
    m.end = d + n;
    if (!mptok(&m) || m.kind != 'm') return PRT_NONE;
    for (nr = m.val; nr > 0; nr--) {
        if (!mptok(&m)) return PRT_NONE;
        if (!mpis(&m, "amdhsa.kernels")) { if (!mpskp(&m)) return PRT_NONE; continue; }
        if (!mptok(&m) || m.kind != 'a') return PRT_NONE;
        for (nk = m.val; nk > 0; nk--) {
            uint32_t off = PRT_NONE;
            int mine = 0;
            if (!mptok(&m) || m.kind != 'm') return PRT_NONE;
            for (nf = m.val; nf > 0; nf--) {
                int isa, iss;
                if (!mptok(&m)) return PRT_NONE;
                isa = mpis(&m, ".args");
                iss = mpis(&m, ".symbol");
                if (isa) { if (!prtag(&m, &off)) return PRT_NONE; }
                else if (iss) { if (!mptok(&m)) return PRT_NONE; mine = mpis(&m, sym); }
                else if (!mpskp(&m)) return PRT_NONE;
            }
            if (mine) return off;
        }
    }
    return PRT_NONE;
}

static int prthd(const uint8_t *b, size_t n, Elf64_Ehdr *eh)
{
    if (n < sizeof *eh) return 0;
    memcpy(eh, b, sizeof *eh);
    return memcmp(eh->e_ident, ELFMAG, SELFMAG) == 0 && eh->e_ident[EI_CLASS] == ELFCLASS64
        && eh->e_phentsize == sizeof(Elf64_Phdr)
        && rgok(eh->e_phoff, (uint64_t)eh->e_phnum * sizeof(Elf64_Phdr), n);
}

static uint32_t prtnt(const uint8_t *b, size_t n, const char *sym)
{
    Elf64_Ehdr eh;

    if (!prthd(b, n, &eh)) return PRT_NONE;
    for (uint32_t i = 0; i < eh.e_phnum; i++) {
        Elf64_Phdr ph;
        uint64_t at = 0;
        memcpy(&ph, b + eh.e_phoff + i * sizeof ph, sizeof ph);
        if (ph.p_type != PT_NOTE || !rgok(ph.p_offset, ph.p_filesz, n)) continue;
        while (rgok(at, sizeof(Elf64_Nhdr), ph.p_filesz)) {
            const uint8_t *q = b + ph.p_offset + at;
            Elf64_Nhdr nh;
            uint64_t ds;
            memcpy(&nh, q, sizeof nh);
            ds = sizeof nh + (((uint64_t)nh.n_namesz + 3u) & ~3ull);
            if (!rgok(at, ds + nh.n_descsz, ph.p_filesz)) break;
            if (nh.n_type == 32 && nh.n_namesz == 7 && memcmp(q + sizeof nh, "AMDGPU", 7) == 0)
                return prtkn(q + ds, nh.n_descsz, sym);
            at += ds + (((uint64_t)nh.n_descsz + 3u) & ~3ull);
        }
    }
    return PRT_NONE;
}

static int prtkd(const uint8_t *b, size_t n, const char *sym, uint64_t *va)
{
    Elf64_Ehdr eh;
    size_t sl = strlen(sym) + 1;

    if (!prthd(b, n, &eh) || eh.e_shentsize != sizeof(Elf64_Shdr)
        || !rgok(eh.e_shoff, (uint64_t)eh.e_shnum * sizeof(Elf64_Shdr), n)) return 0;
    for (uint32_t i = 0; i < eh.e_shnum; i++) {
        Elf64_Shdr sh, st;
        memcpy(&sh, b + eh.e_shoff + i * sizeof sh, sizeof sh);
        if (sh.sh_type != SHT_DYNSYM || sh.sh_link >= eh.e_shnum || !rgok(sh.sh_offset, sh.sh_size, n)) continue;
        memcpy(&st, b + eh.e_shoff + sh.sh_link * sizeof st, sizeof st);
        if (!rgok(st.sh_offset, st.sh_size, n)) continue;
        for (uint64_t k = 0; k < sh.sh_size / sizeof(Elf64_Sym); k++) {
            Elf64_Sym s;
            memcpy(&s, b + sh.sh_offset + k * sizeof s, sizeof s);
            if (!rgok(s.st_name, sl, st.sh_size)) continue;
            if (memcmp(b + st.sh_offset + s.st_name, sym, sl) != 0) continue;
            *va = s.st_value;
            return 1;
        }
    }
    return 0;
}

static void prtfr(prt_t *P)
{
    if (!P) return;
    free(P->obj);
    free(P->host);
    free(P);
}

static int prtld(bc_kernel_t *k, const uint8_t *b, size_t n, const char *sym)
{
    uint32_t off = prtnt(b, n, sym);
    uint64_t va = 0;
    prt_t *P;

    if (off == PRT_NONE) return BC_RT_OK;
    if (!rgok(off, 8, k->kernarg_size) || !prtkd(b, n, sym, &va)) {
        fprintf(stderr, "bc_runtime: '%s' prints, but its printf argument is malformed\n", sym);
        return BC_RT_ERR_IO;
    }
    P = (prt_t *)calloc(1, sizeof *P);
    if (P) {
        P->obj = (uint8_t *)malloc(n);
        P->host = (uint8_t *)malloc(PRT_SIZE);
    }
    if (!P || !P->obj || !P->host) {
        prtfr(P);
        fprintf(stderr, "bc_runtime: no memory for the printf buffer\n");
        return BC_RT_ERR_NO_MEM;
    }
    memcpy(P->obj, b, n);
    P->size = (uint32_t)n;
    P->off = off;
    P->base = k->kernel_object - va;
    k->_prt = P;
    return BC_RT_OK;
}

static const char *prtva(const prt_t *P, uint64_t a, uint64_t *left)
{
    Elf64_Ehdr eh;
    uint64_t va = a - P->base;

    if (a < P->base || !prthd(P->obj, P->size, &eh)) return NULL;
    for (uint32_t i = 0; i < eh.e_phnum; i++) {
        Elf64_Phdr ph;
        memcpy(&ph, P->obj + eh.e_phoff + i * sizeof ph, sizeof ph);
        if (ph.p_type != PT_LOAD || va < ph.p_vaddr || va - ph.p_vaddr >= ph.p_filesz) continue;
        if (!rgok(ph.p_offset, ph.p_filesz, P->size)) return NULL;
        *left = ph.p_filesz - (va - ph.p_vaddr);
        return (const char *)P->obj + ph.p_offset + (va - ph.p_vaddr);
    }
    return NULL;
}

static int prtgt(const uint8_t *a, uint32_t n, uint32_t *at, uint32_t w, uint64_t *v)
{
    uint32_t o = (*at + w - 1u) & ~(w - 1u);

    *v = 0;
    if (!rgok(o, w, n)) return 0;
    memcpy(v, a + o, w);
    *at = o + w;
    return 1;
}

static void prtst(const prt_t *P, uint64_t a, const char *fl, uint32_t w, uint32_t pr)
{
    char sp[48];
    uint64_t left = 0;
    const char *s, *e;

    if (a == 0) { s = "(null)"; left = 7; }
    else s = prtva(P, a, &left);
    if (!s) { printf("<string at 0x%llx is not in the module>", (unsigned long long)a); return; }
    if (left > INT32_MAX) left = INT32_MAX;
    e = (const char *)memchr(s, 0, (size_t)left);
    if (e) left = (uint64_t)(e - s);
    else if (pr == PRT_NONE || pr > left) { printf("<string with no end>"); return; }
    if (pr < left) left = pr;
    snprintf(sp, sizeof sp, "%%%s*.*s", fl);
    printf(sp, (int)w, (int)left, s);
}

#define PRT1(x) do { if (lim[1] == PRT_NONE) printf(sp, (int)lim[0], x); \
                     else printf(sp, (int)lim[0], (int)lim[1], x); } while (0)

static void prtvl(const char *fl, char c, int wide, const uint32_t *lim, uint64_t v)
{
    char sp[48];
    double d;

    if (wide == -1) v = c == 'd' || c == 'i' ? (uint64_t)(int64_t)(int16_t)(uint16_t)v : (uint16_t)v;
    if (wide == -2) v = c == 'd' || c == 'i' ? (uint64_t)(int64_t)(int8_t)(uint8_t)v : (uint8_t)v;
    snprintf(sp, sizeof sp, lim[1] == PRT_NONE ? "%%%s*%s%c" : "%%%s*.*%s%c", fl,
             strchr("diuxXo", c) ? "ll" : "", c);
    if (c == 'p') PRT1((void *)(uintptr_t)v);
    else if (c == 'c') PRT1((int)(uint32_t)v);
    else if (c == 'd' || c == 'i') PRT1(wide > 0 ? (long long)v : (long long)(int32_t)(uint32_t)v);
    else if (strchr("uxXo", c)) PRT1((unsigned long long)v);
    else { memcpy(&d, &v, 8); PRT1(d); }
}

#undef PRT1

static void prtrc(const prt_t *P, uint64_t fa, const uint8_t *a, uint32_t n)
{
    static const char fset[] = "-+ #0";
    uint64_t left = 0, v;
    uint32_t at = 0;
    const char *f = prtva(P, fa, &left);

    if (!f || !memchr(f, 0, (size_t)left)) {
        printf("<printf format at 0x%llx is not in the module>\n", (unsigned long long)fa);
        return;
    }
    while (*f) {
        char fl[8], c;
        uint32_t nf = 0, seen = 0, lim[2] = { 0, PRT_NONE };
        int wide = 0;
        const char *q;

        if (*f != '%') { putchar(*f++); continue; }
        if (f[1] == '%') { putchar('%'); f += 2; continue; }
        for (f++; *f && (q = strchr(fset, *f)) != NULL; f++) seen |= 1u << (q - fset);
        for (uint32_t k = 0; k < 2; k++) {
            if (k) {
                if (*f != '.') break;
                f++;
                lim[1] = 0;
            }
            if (*f == '*') {
                f++;
                if (!prtgt(a, n, &at, 4, &v)) { printf("<no argument>"); return; }
                if ((int32_t)(uint32_t)v >= 0) lim[k] = (uint32_t)v;
                else if (k) lim[k] = PRT_NONE;
                else { seen |= 1u; lim[k] = 0u - (uint32_t)v; }
            } else while (*f >= '0' && *f <= '9') {
                if (lim[k] <= PRT_WMAX) lim[k] = lim[k] * 10 + (uint32_t)(*f - '0');
                f++;
            }
        }
        if (lim[0] > PRT_WMAX || (lim[1] > PRT_WMAX && lim[1] != PRT_NONE)) {
            printf("<printf width too large>\n");
            return;
        }
        for (uint32_t k = 0; k < 5; k++) if (seen >> k & 1) fl[nf++] = fset[k];
        fl[nf] = 0;
        if (*f == 'h') { wide = f[1] == 'h' ? -2 : -1; f -= wide; }
        else if (*f == 'l') { f += f[1] == 'l' ? 2 : 1; wide = 1; }
        else if (*f == 'j' || *f == 'z' || *f == 't') { f++; wide = 1; }
        c = *f;
        if (!c || !strchr("diuxXocfFeEgGaAsp", c)) {
            printf("<printf conversion not supported>\n");
            return;
        }
        f++;
        if (!prtgt(a, n, &at, wide > 0 || strchr("fFeEgGaAsp", c) ? 8 : 4, &v)) {
            printf("<no argument>\n");
            return;
        }
        if (c == 's') { prtst(P, v, fl, lim[0], lim[1]); continue; }
        prtvl(fl, c, wide, lim, v);
    }
}

static void prtrd(bc_device_t *dev, const prt_t *P, const void *buf)
{
    uint32_t cur, drop, used, n, at = 0;

    if (bc_copy_d2h(dev, P->host, buf, PRT_HEAD) != BC_RT_OK) return;
    memcpy(&cur, P->host, 4);
    memcpy(&drop, P->host + 4, 4);
    used = cur < PRT_SIZE - PRT_HEAD ? cur : PRT_SIZE - PRT_HEAD;
    if (used && bc_copy_d2h(dev, P->host, buf, PRT_HEAD + used) != BC_RT_OK) return;

    while (rgok(at, 16, used)) {
        const uint8_t *r = P->host + PRT_HEAD + at;
        uint64_t fa;
        memcpy(&fa, r, 8);
        memcpy(&n, r + 8, 4);
        if (fa == 0 || n > PRT_ARGS || !rgok(at + 16u, 8u * n, used)) break;
        prtrc(P, fa, r + 16, 8u * n);
        at += 16u + 8u * n;
    }
    fflush(stdout);
    if (drop)
        fprintf(stderr, "bc_runtime: the printf buffer filled up, %u records were lost\n", drop);
}

/* ---- Code Object Loading ---- */

#define BC_MAX_HSACO (1u * 1024 * 1024)
static uint8_t hsaco_buf[BC_MAX_HSACO];

int bc_load_kernel(bc_device_t *dev, const char *hsaco_path,
                   const char *kernel_name, bc_kernel_t *out)
{
    bc_device_impl_t *D = D_of(dev);
    memset(out, 0, sizeof(*out));

    FILE *fp = fopen(hsaco_path, "rb");
    if (!fp) {
        fprintf(stderr, "bc_runtime: cannot open '%s'\n", hsaco_path);
        return BC_RT_ERR_IO;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || (size_t)sz > BC_MAX_HSACO) {
        fprintf(stderr, "bc_runtime: '%s' too large (%ld bytes, max %u)\n",
                hsaco_path, sz, BC_MAX_HSACO);
        fclose(fp);
        return BC_RT_ERR_IO;
    }
    size_t n = fread(hsaco_buf, 1, (size_t)sz, fp);
    fclose(fp);

    hsa_code_object_reader_t reader;
    hsa_status_t st = D->reader_create(hsaco_buf, n, &reader);
    if (st != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "bc_runtime: reader_create failed (0x%x)\n", st);
        return BC_RT_ERR_HSA;
    }

    hsa_executable_t exec;
    st = D->exec_create(HSA_PROFILE_FULL, HSA_FLOAT_ROUNDING_DEFAULT,
                        NULL, &exec);
    if (st != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "bc_runtime: executable_create failed (0x%x)\n", st);
        D->reader_destroy(reader);
        return BC_RT_ERR_HSA;
    }

    st = D->exec_load(exec, D->gpu_agent, reader, NULL, NULL);
    if (st != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "bc_runtime: executable_load failed (0x%x)\n", st);
        D->exec_destroy(exec);
        D->reader_destroy(reader);
        return BC_RT_ERR_HSA;
    }

    st = D->exec_freeze(exec, NULL);
    if (st != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "bc_runtime: executable_freeze failed (0x%x)\n", st);
        D->exec_destroy(exec);
        D->reader_destroy(reader);
        return BC_RT_ERR_HSA;
    }

    /* V3 code objects use "name.kd" suffix */
    char sym_name[256];
    snprintf(sym_name, sizeof(sym_name), "%s.kd", kernel_name);

    hsa_executable_symbol_t symbol;
    st = D->exec_get_symbol(exec, sym_name, &D->gpu_agent, &symbol);
    if (st != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "bc_runtime: kernel '%s' not found (tried '%s', "
                "status 0x%x)\n", kernel_name, sym_name, st);
        D->exec_destroy(exec);
        D->reader_destroy(reader);
        return BC_RT_ERR_SYMBOL;
    }

    D->symbol_get_info(symbol, HSA_SYM_INFO_KERNEL_OBJECT,
                       &out->kernel_object);
    D->symbol_get_info(symbol, HSA_SYM_INFO_KERNARG_SIZE,
                       &out->kernarg_size);
    D->symbol_get_info(symbol, HSA_SYM_INFO_GROUP_SIZE,
                       &out->group_size);
    D->symbol_get_info(symbol, HSA_SYM_INFO_PRIVATE_SIZE,
                       &out->private_size);

    out->_exec = exec.handle;
    out->_reader = reader.handle;

    int prc = prtld(out, hsaco_buf, n, sym_name);
    if (prc != BC_RT_OK) {
        bc_unload_kernel(dev, out);
        return prc;
    }

    /* Load source map and stash kernel name for ABEND dumps */
    if (D->abend) {
        ab_slod(D->abend, hsaco_buf, (uint32_t)n);
        /* Pre-fill dispatch context with kernel info so the dump
         * has something useful even if ab_snag hasn't been called */
        ab_snag(D->abend, out, kernel_name, "gfx942",
                0, 0, 0, 0, 0, 0, NULL, 0);
    }

    fprintf(stderr, "bc_runtime: loaded '%s' (kernarg=%u, lds=%u, "
            "scratch=%u)\n", kernel_name, out->kernarg_size,
            out->group_size, out->private_size);
    return BC_RT_OK;
}

void bc_unload_kernel(bc_device_t *dev, bc_kernel_t *kern)
{
    bc_device_impl_t *D = D_of(dev);
    if (kern->_exec) {
        hsa_executable_t exec = { kern->_exec };
        D->exec_destroy(exec);
    }
    if (kern->_reader) {
        hsa_code_object_reader_t reader = { kern->_reader };
        D->reader_destroy(reader);
    }
    prtfr((prt_t *)kern->_prt);
    memset(kern, 0, sizeof(*kern));
}

/* ---- Memory Management ---- */

void *bc_alloc(bc_device_t *dev, size_t size)
{
    bc_device_impl_t *D = D_of(dev);
    void *ptr = NULL;
    hsa_status_t st = D->mem_alloc(D->device_region, size, &ptr);
    if (st != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "bc_runtime: alloc %zu bytes failed (0x%x)\n",
                size, st);
        return NULL;
    }
    return ptr;
}

void bc_free(bc_device_t *dev, void *ptr)
{
    if (!ptr) return;
    bc_device_impl_t *D = D_of(dev);
    D->mem_free(ptr);
}

void bc_trak(bc_device_t *dev, void *ptr, size_t size,
             const char *label, int flags)
{
    bc_device_impl_t *D = D_of(dev);
    if (D->abend)
        ab_trak(D->abend, (uint64_t)(uintptr_t)ptr,
                (uint64_t)size, label, (uint8_t)flags);
}

int bc_copy_h2d(bc_device_t *dev, void *dst, const void *src, size_t size)
{
    bc_device_impl_t *D = D_of(dev);
    hsa_status_t st = D->mem_copy(dst, src, size);
    if (st != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "bc_runtime: h2d copy failed (0x%x)\n", st);
        return BC_RT_ERR_HSA;
    }
    return BC_RT_OK;
}

int bc_copy_d2h(bc_device_t *dev, void *dst, const void *src, size_t size)
{
    bc_device_impl_t *D = D_of(dev);
    hsa_status_t st = D->mem_copy(dst, src, size);
    if (st != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "bc_runtime: d2h copy failed (0x%x)\n", st);
        return BC_RT_ERR_HSA;
    }
    return BC_RT_OK;
}

/* ---- Kernel Dispatch ---- */

#define BC_LDS_MAX 65536u

int bc_dispatch(bc_device_t *dev, const bc_kernel_t *kern,
                uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                uint32_t block_x, uint32_t block_y, uint32_t block_z,
                uint32_t shmem,
                const void *args, uint32_t args_size)
{
    bc_device_impl_t *D = D_of(dev);
    hsa_status_t st;

    if (grid_x == 0)  grid_x = 1;
    if (grid_y == 0)  grid_y = 1;
    if (grid_z == 0)  grid_z = 1;
    if (block_x == 0) block_x = 1;
    if (block_y == 0) block_y = 1;
    if (block_z == 0) block_z = 1;

    if (shmem > BC_LDS_MAX || kern->group_size > BC_LDS_MAX - shmem) {
        fprintf(stderr, "bc_runtime: %u + %u bytes of shared memory, "
                "a workgroup has %u\n", kern->group_size, shmem, BC_LDS_MAX);
        return BC_RT_ERR_NO_MEM;
    }

    void *kernarg_buf = NULL;
    uint32_t alloc_sz = kern->kernarg_size;
    if (args_size > alloc_sz) alloc_sz = args_size;
    st = D->amd_palloc(D->kernarg_pool, alloc_sz, 0, &kernarg_buf);
    if (st != HSA_STATUS_SUCCESS || !kernarg_buf) {
        fprintf(stderr, "bc_runtime: kernarg pool alloc failed (0x%x)\n", st);
        return BC_RT_ERR_HSA;
    }

    /* Grant GPU access to the kernarg buffer. Without this the IOMMU
     * doesn't map the pages and s_load_dword returns zeros silently.
     * Undocumented, of course. Thanks AMD. */
    D->amd_allow(1, &D->gpu_agent, NULL, kernarg_buf);

    memset(kernarg_buf, 0, alloc_sz);
    memcpy(kernarg_buf, args, args_size);

    prt_t *prt = (prt_t *)kern->_prt;
    void *prb = NULL;
    if (prt) {
        prb = bc_alloc(dev, PRT_SIZE);
        memset(prt->host, 0, PRT_SIZE);
        if (!prb || bc_copy_h2d(dev, prb, prt->host, PRT_SIZE) != BC_RT_OK) {
            bc_free(dev, prb);
            D->amd_pfree(kernarg_buf);
            return BC_RT_ERR_NO_MEM;
        }
        memcpy((uint8_t *)kernarg_buf + prt->off, &prb, 8);
    }

    /* Update dispatch dims + kernarg snapshot for ABEND dump */
    if (D->abend) {
        D->abend->dctx.grid[0] = grid_x;
        D->abend->dctx.grid[1] = grid_y;
        D->abend->dctx.grid[2] = grid_z;
        D->abend->dctx.block[0] = block_x;
        D->abend->dctx.block[1] = block_y;
        D->abend->dctx.block[2] = block_z;
        if (args && args_size > 0) {
            uint32_t snap = args_size;
            if (snap > sizeof(D->abend->args_snap))
                snap = (uint32_t)sizeof(D->abend->args_snap);
            memcpy(D->abend->args_snap, args, snap);
            D->abend->dctx.args_sz = snap;
        }
    }

    hsa_signal_t signal;
    st = D->signal_create(1, 0, NULL, &signal);
    if (st != HSA_STATUS_SUCCESS) {
        fprintf(stderr, "bc_runtime: signal_create failed (0x%x)\n", st);
        bc_free(dev, prb);
        D->amd_pfree(kernarg_buf);
        return BC_RT_ERR_HSA;
    }

    uint64_t idx = D->queue_load_write_idx(D->queue);
    uint32_t mask = D->queue->size - 1;
    hsa_kernel_dispatch_packet_t *pkt =
        &((hsa_kernel_dispatch_packet_t *)D->queue->base_address)[idx & mask];

    uint32_t dims = 1;
    if (grid_y > 1 || block_y > 1) dims = 2;
    if (grid_z > 1 || block_z > 1) dims = 3;

    /* Fill fields before header — packet processor may execute on sight */
    pkt->setup             = (uint16_t)(dims << HSA_DISPATCH_SETUP_DIMS);
    pkt->workgroup_size_x  = (uint16_t)block_x;
    pkt->workgroup_size_y  = (uint16_t)block_y;
    pkt->workgroup_size_z  = (uint16_t)block_z;
    pkt->reserved0         = 0;
    pkt->grid_size_x       = grid_x * block_x;
    pkt->grid_size_y       = grid_y * block_y;
    pkt->grid_size_z       = grid_z * block_z;
    pkt->private_segment_size = kern->private_size;
    pkt->group_segment_size   = kern->group_size + shmem;
    pkt->kernel_object     = kern->kernel_object;
    pkt->kernarg_address   = kernarg_buf;
    pkt->reserved2         = 0;
    pkt->completion_signal = signal;

    uint16_t header = (uint16_t)(
        (HSA_PKT_TYPE_DISPATCH  << HSA_PKT_HEADER_TYPE)     |
        (1                      << HSA_PKT_HEADER_BARRIER)   |
        (HSA_FENCE_SCOPE_SYSTEM << HSA_PKT_HEADER_SCACQUIRE) |
        (HSA_FENCE_SCOPE_SYSTEM << HSA_PKT_HEADER_SCRELEASE)
    );

    __atomic_store_n(&pkt->header, header, __ATOMIC_RELEASE);

    D->queue_store_write_idx(D->queue, idx + 1);
    D->signal_store_relaxed(D->queue->doorbell_signal,
                            (hsa_signal_value_t)idx);

    D->signal_wait(signal, HSA_SIGNAL_CONDITION_LT, 1,
                   UINT64_MAX, HSA_WAIT_STATE_BLOCKED);

    /* If a GPU fault occurred, the ABEND callback (ab_fcb in bc_abend.c)
     * has already fired and printed the dump to stderr. The signal_wait
     * returns normally even after a fault -- the CP still signals
     * completion, it's just that the results are garbage. Callers who
     * set up an ab_ctx_t via ab_init/ab_snag can check A->faulted. */

    D->signal_destroy(signal);
    D->amd_pfree(kernarg_buf);
    if (prt) {
        prtrd(dev, prt, prb);
        bc_free(dev, prb);
    }

    return BC_RT_OK;
}

#else /* !__linux__ */

/* Non-Linux stubs */

#include "booth/bc_runtime.h"
#include <stdio.h>
#include <string.h>

int bc_device_init(bc_device_t *dev)
{
    (void)dev;
    fprintf(stderr, "bc_runtime: HSA runtime requires Linux with ROCm\n");
    return BC_RT_ERR_DLOPEN;
}

void bc_device_shutdown(bc_device_t *dev) { (void)dev; }

int bc_load_kernel(bc_device_t *dev, const char *hsaco_path,
                   const char *kernel_name, bc_kernel_t *out)
{
    (void)dev; (void)hsaco_path; (void)kernel_name; (void)out;
    return BC_RT_ERR_DLOPEN;
}

void bc_unload_kernel(bc_device_t *dev, bc_kernel_t *kern)
{ (void)dev; (void)kern; }

void *bc_alloc(bc_device_t *dev, size_t size)
{ (void)dev; (void)size; return NULL; }

void bc_free(bc_device_t *dev, void *ptr)
{ (void)dev; (void)ptr; }

void bc_trak(bc_device_t *dev, void *ptr, size_t size,
             const char *label, int flags)
{ (void)dev; (void)ptr; (void)size; (void)label; (void)flags; }

int bc_copy_h2d(bc_device_t *dev, void *dst, const void *src, size_t size)
{ (void)dev; (void)dst; (void)src; (void)size; return BC_RT_ERR_DLOPEN; }

int bc_copy_d2h(bc_device_t *dev, void *dst, const void *src, size_t size)
{ (void)dev; (void)dst; (void)src; (void)size; return BC_RT_ERR_DLOPEN; }

int bc_dispatch(bc_device_t *dev, const bc_kernel_t *kern,
                uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                uint32_t block_x, uint32_t block_y, uint32_t block_z,
                uint32_t shmem,
                const void *args, uint32_t args_size)
{
    (void)dev; (void)kern; (void)grid_x; (void)grid_y; (void)grid_z;
    (void)block_x; (void)block_y; (void)block_z; (void)shmem;
    (void)args; (void)args_size;
    return BC_RT_ERR_DLOPEN;
}

#endif /* __linux__ */
