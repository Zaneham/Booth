#include "preproc.h"
#include "lexer.h"
#include "parser.h"
#include "sema.h"
#include "bc_render.h"
#include "bir_lower.h"
#include "bir_sroa.h"
#include "bir_inline.h"
#include "bir_mem2reg.h"
#include "bir_cfold.h"
#include "bir_dce.h"
#include "bir_wide.h"
#include "bir_prim.h"
#include "bir_cse.h"
#include "bir_licm.h"
#include "amdgpu.h"
#include "sched.h"
#include "verify.h"
#include "tensix.h"
#include "nvidia.h"
#include "metal.h"
#include "intel.h"
#include "triton.h"
#include "bir_parse.h"
#include "tdf.h"
#include "rv_buf.h"
#include "rv_elf.h"
#include "rv_isel.h"
#include "cpu.h"
#include "rv64.h"
#include "backend.h"
#include "backend_cfg.h"
#include "exec/front.h"
#include "hgen.h"
#include <stdlib.h>

static char       source_buf[BC_MAX_SOURCE];
static char       pp_out_buf[BC_MAX_SOURCE];  /* preprocessor output */
static token_t    token_buf[BC_MAX_TOKENS];
static ast_node_t node_buf[BC_MAX_NODES];
static bir_module_t *bir_module; /* heap-allocated (~11 MB) */
static uint32_t   g_ntok;
static uint32_t   g_slen;

/* kath run wants a kernel name and its float widths, and only the built
 * module knows them */
static kath_out_t *g_kout;

static void kfws(const bir_module_t *M, const bir_func_t *F)
{
    if (F->type >= M->num_types) return;
    const bir_type_t *t = &M->types[F->type];
    if (t->kind != BIR_TYPE_FUNC) return;
    for (uint32_t p = 0; p < t->num_fields && p < KATH_ARG_MAX; p++) {
        if (t->count + p >= M->num_type_fields) return;
        uint32_t pt = M->type_fields[t->count + p];
        if (pt >= M->num_types || M->types[pt].kind != BIR_TYPE_FLOAT) continue;
        if (M->types[pt].width == 32 || M->types[pt].width == 64)
            g_kout->fw[p] = (unsigned char)(M->types[pt].width / 8u);
    }
}

static void krec(const bir_module_t *M)
{
    if (g_kout == NULL || g_kout->have || M == NULL) return;
    for (uint32_t i = 0; i < M->num_funcs; i++) {
        if ((M->funcs[i].cuda_flags & CUDA_GLOBAL) == 0) continue;
        if (M->funcs[i].name >= M->string_len) continue;
        const char *n = &M->strings[M->funcs[i].name];
        if (g_kout->want != NULL && strcmp(n, g_kout->want) != 0) continue;
        size_t k = strlen(n);
        if (k >= KATH_KERN_MAX) k = KATH_KERN_MAX - 1;
        memcpy(g_kout->kernel, n, k);
        g_kout->kernel[k] = '\0';
        g_kout->have = 1;
        kfws(M, &M->funcs[i]);
        return;
    }
}

/* ---- Shared Backend Dispatcher ----
 * After a frontend has filled bir_module, the optimisation passes
 * and the per-backend code are identical regardless of which
 * frontend was used. Packaged here so the C99 path and the Triton
 * path can both call it without duplicating two hundred lines of
 * backend wiring. */

/* be_cfg_t definition lives in src/backend/backend_cfg.h so every
 * backend descriptor sees the same field layout. Alias kept for the
 * few local uses below that predate the move; new code should use
 * be_cfg_t directly. */
typedef be_cfg_t backend_cfg_t;

/* TDF module and lowering scratch live in BSS, not on the stack.
 * The struct is ~20 KB and trips -Wstack-usage hard if you put it
 * in run_bir_backends, plus the rest of that function is already
 * doing four large allocations in shared scope. */
static td_mod_t  g_tdf_mod;
static td_lout_t g_tdf_out;

static int target_for_cfg(const backend_cfg_t *cfg)
{
    /* The first mode that wins picks the TDF target. Lowering is a
     * passthrough on all targets today, so the choice only matters
     * for the dump label and for when Tensix fission starts doing
     * something interesting on its own branch. */
    if (cfg->mode_tdf_fission) return TD_TGT_TENSIX;
    const be_desc_t *b = be_active();
    if (b != NULL && strcmp(b->name, "tensix") == 0) return TD_TGT_TENSIX;
    if (b != NULL && strcmp(b->name, "nvptx")  == 0) return TD_TGT_NVIDIA;
    return TD_TGT_AMD;
}

static int run_bir_backends(bir_module_t *bir, const backend_cfg_t *cfg)
{
    int rc = BC_OK;

    /* Arena overflow during lowering. Checked before the passes get a
     * chance to fold the wrong values into something that looks right. */
    rc = bir_pchk(bir, "lowering");
    if (rc != BC_OK) return rc;

    rc = bir_vchk(bir);
    if (rc != BC_OK) return rc;

    /* No BE_F_BYTES, nowhere to put a string literal */
    {
        const be_desc_t *sbe = be_active();
        if (sbe != NULL && (sbe->feats & BE_F_BYTES) == 0) {
        for (uint32_t gi = 0; gi < bir->num_globals; gi++) {
            if (!bir_global_is_bytes(bir, gi)) continue;
            const char *gname = (bir->globals[gi].name < bir->string_len)
                                ? &bir->strings[bir->globals[gi].name]
                                : "<anon>";
            fprintf(stderr,
                "E110: string literal global '%s' requires backend "
                "codegen support that is not yet wired for %s (see "
                "issue #95 Tensix). String literals in device "
                "code will not compile until that lands.\n",
                gname, sbe->name);
            return BC_ERR_VERIFY;
        }
        }
    }

    /* Device-call inlining. The GPU and vector backends have no calling
     * convention for __device__ functions, their isel aborts on a BIR_CALL,
     * so splice the callee bodies in before anything else runs. mem2reg then
     * cleans up the inlined parameter stores as if they were always local.
     * CPU, RV64 and Metal emit real calls and are left untouched. */
    {
        const be_desc_t *b = be_active();
        if (b != NULL && (b->feats & BE_F_NOCALL)) {
            int irc = bir_inline_device(bir, (b->feats & BE_F_REACH) != 0);
            if (irc != BC_OK) { (void)bir_pchk(bir, "device inlining"); return irc; }
        }
    }

    const int sign = be_active() != NULL
                  && (be_active()->feats & BE_F_SIGN) != 0;
    {
        const be_desc_t *pb = be_active();
        if (bir_prim(bir, (pb != NULL ? pb->prims : BIR_PC_ALL)
                          & ~(uint32_t)cfg->plain, 1) < 0) {
            rc = bir_pchk(bir, "plain bodies");
            return rc != BC_OK ? rc : BC_ERR_VERIFY;
        }
    }

    /* Optimisation passes: same shape regardless of frontend. */
    if (!cfg->no_sroa) bir_sroa(bir);
    for (int k = 0; k < 8 && !cfg->no_mem2reg && bir_mem2reg(bir) > 0; k++)
        if (!cfg->no_sroa) bir_sroa(bir);
    (void)bir_asfix(bir, be_active() != NULL
                         && (be_active()->feats & BE_F_GENAS) != 0);
    if (!cfg->no_cfold)   bir_cfold(bir, sign);
    if (!cfg->no_dce)     bir_dce(bir);
    if (cfg->wide >= 0 ? cfg->wide
        : (be_active() != NULL && (be_active()->feats & BE_F_WIDE) != 0)) {
        rc = bir_wide(bir, be_active() != NULL
                           && (be_active()->feats & BE_F_WIDE) != 0);
        if (rc != BC_OK) { (void)bir_pchk(bir, "i64 splitting"); return rc; }
        if (!cfg->no_cfold) bir_cfold(bir, sign);
        if (!cfg->no_dce)   bir_dce(bir);
    }
    {
        const be_desc_t *pb = be_active();
        int pn = bir_prim(bir, (pb != NULL ? pb->prims : BIR_PC_ALL)
                               & ~(uint32_t)cfg->plain, 0);
        if (pn < 0) {
            rc = bir_pchk(bir, "plain bodies");
            return rc != BC_OK ? rc : BC_ERR_VERIFY;
        }
        if (pn > 0) {
            if (!cfg->no_cfold) bir_cfold(bir, sign);
            if (!cfg->no_dce)   bir_dce(bir);
        }
    }
    if (!cfg->no_licm) {
        bir_licm(bir);
        if (!cfg->no_dce) bir_dce(bir);
    }
    if (!cfg->no_cse) {
        if (be_active() != NULL && (be_active()->feats & BE_F_ANYCFG) != 0)
            bir_jthr(bir);
        bir_cse(bir);
        if (!cfg->no_dce) bir_dce(bir);
    }

    /* Inlining and mem2reg both grow the arenas, so ask again. */
    rc = bir_pchk(bir, "optimisation");
    if (rc != BC_OK) return rc;

    /* Wrap the BIR in a TDF module and lower it. For AMD and NVIDIA
     * this is a degenerate passthrough, the lowering hands the same
     * BIR pointer straight back, and the cost is one memset plus
     * three field assignments. The reason we go through the dance
     * at all is so the layer stays exercised and the day Tensix
     * fission lands here is the day it works rather than the day
     * we go looking for which backend forgot to call it. */
    int tdrc = td_build_solo_from_bir(&g_tdf_mod, target_for_cfg(cfg), bir);
    if (tdrc != BC_OK) return tdrc;

    /* Fission preview: run the analysis pass, dump the resulting
     * three-region graph, and stop. The lowering can't materialise
     * three baby-core BIR bodies yet, so going past dump would just
     * trip td_lower into refusing. This is the flag that lets us
     * stare at what fission produces while the BIR-splitting half
     * of the pass is still being written. */
    if (cfg->mode_tdf_fission) {
        int frc = td_fission_tensix(&g_tdf_mod);
        if (frc != BC_OK) return frc;
        /* Place channels into L1 so the dump shows real offsets
         * rather than zeros. Placement after fission and before
         * dump is the order multi-region lowering will want too:
         * the eventual RV32IM emitter reads l1_off from each
         * channel when materialising the CB descriptor pointers. */
        int prc = td_place_l1(&g_tdf_mod);
        if (prc != BC_OK) return prc;
        /* NoC orchestration fills in noc_id and length on every
         * RD and WR arc. Runs after placement because the length
         * computation reads from the channel tag the placer also
         * uses, and ordering the passes the same way means the
         * eventual RV32IM emitter sees them in the order it will
         * consume them. */
        int nrc = td_noc_orchestrate(&g_tdf_mod);
        if (nrc != BC_OK) return nrc;
        td_dump(&g_tdf_mod, stdout);
        return BC_OK;
    }

    if (cfg->mode_tdf) {
        td_dump(&g_tdf_mod, stdout);
    }
    tdrc = td_lower(&g_tdf_mod, &g_tdf_out);
    if (tdrc != BC_OK) return tdrc;
    bir = g_tdf_out.mods[0];   /* same pointer today, future-proof tomorrow */

    if (cfg->mode_ir) {
        bir_print_module(bir, stdout);
        printf("\n; %u functions, %u globals, %u instructions\n",
               bir->num_funcs, bir->num_globals, bir->num_insts);
    }

    int brc = be_run((struct bir_module *)bir, (struct be_cfg *)cfg);
    if (brc != BE_OK && rc == BC_OK) rc = BC_ERR_VERIFY;

    return rc;
}

static int read_file(const char *path, char *buf, uint32_t max, uint32_t *out_len)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "error: cannot open '%s'\n", path);
        return BC_ERR_IO;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz < 0 || (uint32_t)sz >= max) {
        fprintf(stderr, "error: file too large (%ld bytes, max %u)\n",
                sz, max);
        fclose(fp);
        return BC_ERR_IO;
    }
    *out_len = (uint32_t)fread(buf, 1, (size_t)sz, fp);
    buf[*out_len] = '\0';
    fclose(fp);
    return BC_OK;
}

static void dump_tokens(const lexer_t *L)
{
    char text[256];
    for (uint32_t i = 0; i < L->num_tokens; i++) {
        const token_t *t = &L->tokens[i];
        lexer_token_text(L, t, text, sizeof(text));

        printf("%4u:%-3u  %-20s  %s\n",
               t->line, t->col,
               token_type_name(t->type),
               text);
    }
}


typedef struct {
    int mode_pp, mode_lex, mode_parse, mode_sema, mode_hip, no_pp;
    int hostp;
    int want_ast, want_sema, want_bir;
    const char *const *incs; int nincs;
    const char *const *defs; int ndefs;
    bir_module_t *M;
    uint16_t tu;
} tuc_t;

static int comp_tu(const char *file, const tuc_t *c)
{
    static bc_error_t lower_errs[BC_MAX_ERRORS];
    uint32_t src_len = 0;

    if (read_file(file, source_buf, BC_MAX_SOURCE, &src_len) != BC_OK)
        return BC_ERR_IO;

    const char *lex_src = source_buf;
    uint32_t    lex_len = src_len;

    if (!c->no_pp) {
        preproc_t *pp = (preproc_t *)malloc(sizeof(preproc_t));
        if (!pp) {
            fprintf(stderr, "error: failed to allocate preprocessor\n");
            return BC_ERR_IO;
        }
        pp_init(pp, source_buf, src_len, pp_out_buf, BC_MAX_SOURCE, file);

        if (c->hostp) {
            pp_host(pp);
        } else {
            pp_define(pp, "__CUDA_ARCH__", "1100");
            pp_define(pp, "__CUDACC__", "1");
        }
        pp_define(pp, "CUDART_VERSION", "11020");

        if (c->mode_hip) {
            pp_define(pp, "__HIPCC__", "1");
            pp_define(pp, "__HIP_DEVICE_COMPILE__", "1");
            /* Which platform HIP thinks it is compiling for follows the
             * selected target, so ask the registry rather than keep a
             * copy of the mode flag here. */
            const be_desc_t *hb = be_active();
            if (hb != NULL && strcmp(hb->name, "nvptx") == 0)
                pp_define(pp, "__HIP_PLATFORM_NVIDIA__", "1");
            else
                pp_define(pp, "__HIP_PLATFORM_AMD__", "1");
        }

        for (int i = 0; i < c->nincs; i++)
            pp_add_include_path(pp, c->incs[i]);
        for (int i = 0; i < c->ndefs; i++) {
            char dname[BC_MAX_IDENT];
            const char *eq = strchr(c->defs[i], '=');
            if (eq) {
                uint32_t nlen = (uint32_t)(eq - c->defs[i]);
                if (nlen >= BC_MAX_IDENT) nlen = BC_MAX_IDENT - 1;
                memcpy(dname, c->defs[i], nlen);
                dname[nlen] = '\0';
                pp_define(pp, dname, eq + 1);
            } else {
                pp_define(pp, c->defs[i], "1");
            }
        }

        int prc = pp_process(pp);

        bc_diag(file, source_buf, pp->errors, pp->num_errors);

        if (c->mode_pp) {
            fwrite(pp_out_buf, 1, pp->out_len, stdout);
            free(pp);
            return prc;
        }

        /* A truncated expansion is not shorter source, it is different
         * source, and every phase after this would be reading a lie. */
        if (pp->ovflw || prc != BC_OK) {
            int frc = pp->ovflw ? 1 : prc;
            free(pp);
            return frc;
        }

        lex_src = pp_out_buf;
        lex_len = pp->out_len;
        free(pp);
    }

    lexer_t L;
    lexer_init(&L, lex_src, lex_len, token_buf, BC_MAX_TOKENS);
    int rc = lexer_tokenize(&L);

    bc_diag(file, lex_src, L.errors, L.num_errors);

    g_ntok = L.num_tokens;
    g_slen = lex_len;

    if (c->mode_lex) {
        dump_tokens(&L);
        printf("\n%u tokens, %d error(s)\n", L.num_tokens, L.num_errors);
    }

    if (!c->want_ast) return rc;

    parser_t P;
    parser_init(&P, token_buf, L.num_tokens, lex_src,
                node_buf, BC_MAX_NODES);
    uint32_t root = parser_parse(&P);

    bc_diag(file, lex_src, P.errors, P.num_errors);

    if (c->mode_parse) {
        ast_dump(&P, root, 0);
        printf("\n%u nodes, %d parse error(s)\n",
               P.num_nodes, P.num_errors);
    }

    /* Semantic analysis */
    sema_ctx_t *sema_ctx = NULL;
    if (c->want_sema && P.num_errors == 0)
    {
        sema_ctx = (sema_ctx_t *)malloc(sizeof(sema_ctx_t));
        if (!sema_ctx) {
            fprintf(stderr, "error: failed to allocate sema context\n");
            return BC_ERR_IO;
        }
        sema_init(sema_ctx, &P, root, (int)be_warp_size());
        sema_check(sema_ctx, root);

        bc_diag(file, lex_src, sema_ctx->errors, sema_ctx->num_errors);

        if (c->mode_sema) {
            sema_dump(sema_ctx, root);
            int sema_rc = sema_ctx->num_errors > 0 ? BC_ERR_SEMA : BC_OK;
            free(sema_ctx);
            return sema_rc;
        }

        if (sema_ctx->num_errors > 0) {
            free(sema_ctx);
            return BC_ERR_SEMA;
        }
    }

    if (c->want_bir && P.num_errors == 0) {
        int num_lower_errs = 0;
        int lrc = bir_ltu(&P, root, c->M, sema_ctx, c->tu,
                          lower_errs, &num_lower_errs);
        for (int i = 0; i < num_lower_errs; i++) {
            fprintf(stderr, "%s:%u:%u: E%03u: %s\n",
                    file, lower_errs[i].loc.line,
                    lower_errs[i].loc.col,
                    lower_errs[i].eid, lower_errs[i].msg);
        }
        if (lrc != BC_OK) rc = lrc;
    }

    if (sema_ctx) free(sema_ctx);
    if (P.num_errors > 0) rc = BC_ERR_PARSE;

    return rc;
}

#define NPASS 11

static const char *const PASSN[NPASS] = {
    "sroa", "mem2reg", "cfold", "dce", "sched", "regalloc", "wide", "cse",
    "licm", "fast-math", "peephole"
};
static const int8_t PASSLV[NPASS] = { 1, 1, 1, 1, 2, 1, 127, 1, 2, 127, 2 };

static int popt(const char *a, int8_t *want)
{
    const char *n;
    int8_t on = 1;
    if (strncmp(a, "--no-", 5) == 0)      { n = a + 5; on = 0; }
    else if (strncmp(a, "-fno-", 5) == 0) { n = a + 5; on = 0; }
    else if (strncmp(a, "-f", 2) == 0)    { n = a + 2; }
    else return 0;
    for (int i = 0; i < NPASS; i++)
        if (strcmp(n, PASSN[i]) == 0) { want[i] = on; return 1; }
    return 0;
}

static int olev(const char *a, int *lvl)
{
    if (a[0] != '-' || a[1] != 'O') return 0;
    if (a[2] == '\0') { *lvl = 1; return 1; }
    if (a[2] < '0' || a[2] > '2' || a[3] != '\0') return -1;
    *lvl = a[2] - '0';
    return 1;
}

static void usage(const char *prog)
{
    fprintf(stderr,
        "Booth - CUDA Compiler\n"
        "Usage: %s [options] <file.cu>\n"
        "\n"
        "Options:\n"
        "  --lex         Tokenize and dump token stream\n"
        "  --parse       Parse and dump AST\n"
        "  --ir          Lower to BIR and print IR\n"
        "  --tdf         Dump the Tile DataFlow graph just before lowering\n"
        "  --tdf-fission Run the Tensix fission analysis on the BIR and dump\n"
        "                the three-region (RDR/CMP/WRT) graph it produces.\n"
        "                Preview mode: does not invoke any backend.\n"
        "  --rv-elf      Native RV32IM emission for the Tensix baby cores.\n"
        "                Writes an ELF that tt-metal can load. Integer kernels\n"
        "                only for now; soft-float runtime not yet linked.\n"
        "  -O0           No optimisation passes\n"
        "  -O1           sroa, mem2reg, cfold, cse, dce, regalloc\n"
        "  -O2           -O1 and scheduling, licm and peephole (default)\n"
        "  -f<pass>      Turn one pass on whatever the level: sroa,\n"
        "  -fno-<pass>   mem2reg, cfold, cse, licm, dce, sched, regalloc,\n"
        "                peephole. Or off.\n"
        "                --no-<pass> still works.\n"
        "  -ffast-math   Let floating point be done in a different order, which\n"
        "                changes the last digits. Only --cpu uses it so far\n"
        "  --plain <p>   Use the plain body for a primitive the target has\n"
        "                its own answer for: div, tanh, pow, expm1, log1p,\n"
        "                mld, mst.\n"
        "  --sema        Run semantic analysis and dump types\n"
        "  --pp          Preprocess only and print result\n"
        "  --no-pp       Skip preprocessor\n"
        "  --cuda-host   Write the host half of the program back out: device\n"
        "                definitions removed, each <<< >>> through the CUDA\n"
        "                registration ABI. Pair with --fatbin.\n"
        "  --fatbin <f>  The fatbin --cuda-host registers from a constructor\n"
        "  -I <dir>      Add include search path\n"
        "  -D <name[=val]> Define a preprocessor macro\n", prog);
    /* Split: a single literal is capped at 4095 characters by C99. */
    fprintf(stderr,
        "  --amdgpu      Compile to AMDGCN assembly (default: gfx1100)\n"
        "  --amdgpu-bin  Compile to AMDGPU ELF code object (.hsaco)\n"
        "  --tt-chip C   Tenstorrent part: wormhole or blackhole "
        "(default blackhole)\n"
        "  AMD targets (default --gfx1100):\n"
        "    CDNA 2   --gfx90a (MI250)\n"
        "    CDNA 3   --gfx942 (MI300X)\n"
        "    RDNA 1   --gfx1010 --gfx1011 --gfx1012\n"
        "    RDNA 2   --gfx1030 --gfx1031 --gfx1032 --gfx1033 --gfx1034\n"
        "             --gfx1035 --gfx1036\n"
        "    RDNA 3   --gfx1100 --gfx1101 --gfx1102 --gfx1103\n"
        "    RDNA 3.5 --gfx1150 --gfx1151 --gfx1152 --gfx1153\n"
        "    RDNA 4   --gfx1200 --gfx1201\n"
        "  --no-graphcolor  Force linear scan register allocation\n"
        "  --ssa-ra         Divergence-aware SSA register allocation\n"
        "  --max-vgprs N    Cap VGPR count for regalloc (forces spills)\n"
        "  --tensix      Compile to TT-Metalium C++ (Tensix SFPU)\n"
        "  --nvidia-ptx  Compile to NVIDIA PTX, for the driver to JIT\n"
        "  --nvidia-sass Compile to a SASS listing, no NVIDIA tool involved\n"
        "  --nvidia-cubin Compile to a loadable cubin, no NVIDIA tool involved\n"
        "  NVIDIA targets (default --sm89):\n"
        "    Turing   --sm75 (RTX 20, GTX 16)\n"
        "    Ampere   --sm80 (A100) --sm86 (RTX 30)\n"
        "    Ada      --sm89 (RTX 40)\n"
        "  --ptx-fallback  kath cuda: when the cubin backend refuses a unit, let\n"
        "                its fatbin carry PTX alone and say so. On by default\n"
        "  --no-ptx-fallback  kath cuda: turn that off, so a refused unit is a\n"
        "                hard failure again and a build lists every gap\n"
        "  --hip         HIP frontend mode (predefines __HIPCC__ and platform macros;\n"
        "                auto-on for .hip files; combine with --amdgpu-bin or --nvidia-ptx)\n"
        "  --triton      Triton frontend mode (parses Python source). Pair with a target\n"
        "                backend (--cpu, --amdgpu-bin, --nvidia-ptx). tl.dot matmul runs.\n"
        "  --cpu         x86-64 host backend; emits a normal object you can link and run\n"
        "  --cpu-base    The same, for any x86-64 since about 2009. No AVX or FMA\n"
        "  --rv64        RV64IMFD backend; emits a Linux ELF object (run under qemu-riscv64)\n"
        "  --metal       Compile to Apple Metal Shading Language\n"
        "  --intel-spirv Compile to SPIR-V for Intel Arc Xe (stub)\n"
        "  --xe-lpg      Target Xe-LPG (Arc / integrated)\n"
        "  --xe-hpg      Target Xe-HPG (Alchemist, Battlemage) [default]\n"
        "  --xe-hpc      Target Xe-HPC (Ponte Vecchio)\n"
        "  --xe2         Target Xe2 (Lunar Lake, next-gen Arc)\n"
        "  -o <file>     Output file (for --amdgpu, --amdgpu-bin, --tensix, --nvidia-ptx,\n"
        "                --metal, --intel-spirv). --amdgpu writes to stdout without it.\n"
        "  --snap        AMD: write each kernel parameter's register value into a\n"
        "                host-visible buffer on entry, for the ABEND dump to read back\n"
        "  --bkhit       NVIDIA: add a __bkhit counter parameter each block atomically\n"
        "                increments, so you can see which blocks actually ran\n"
        "  --lang <file> Load translated error messages\n"
        "  --version     Print version and exit\n"
        "  --help        Show this message\n"
        "\n");
}

int kath_compile(int argc, char *argv[], kath_out_t *out)
{
    g_kout = out;
    be_reset();
    const char *files[BC_MAX_TUS];
    int nfile = 0;
    const char *output_file = NULL;
    const char *lang_file = NULL;
    int mode_pp = 0;
    int mode_lex = 0;
    int mode_parse = 0;
    int mode_sema = 0;
    int mode_ir = 0;
    int mode_tdf = 0;
    int mode_tdf_fission = 0;
    int mode_hip = 0;
    int mode_triton = 0;        /* Triton frontend: see TRITON NOTES below */
    const char *tn_run = NULL;
    int mode_bir_in = 0;        /* BIR text in: see BIR NOTES below */
    int mode_chost = 0;
    const char *fat_file = NULL;
    int no_mem2reg = 0;
    int no_cfold = 0;
    int no_dce = 0;
    int no_sroa = 0;
    int no_sched = 0;
    int no_ra = 0;
    int wide = -1;
    int no_cse = 0;
    int no_licm = 0;
    int fast = 0;
    int no_peep = 0;
    uint32_t plain = 0;
    int olvl = 2;
    int orc = 0;
    int8_t want[NPASS];
    memset(want, -1, sizeof want);
    int no_pp = 0;
    const char *be_arg = NULL;  /* first flag a backend claimed */
    td_chip_t tt_chip = TD_CHIP_BH;

    /* Collect -I and -D options for preprocessor */
    const char *include_paths[PP_MAX_INCLUDE_PATHS];
    int num_include_paths = 0;
    const char *defines[128];
    int num_defines = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--version") == 0) {
            printf("Booth %s\n", BC_VERSION_STRING);
            printf("From-scratch CUDA/HIP/Triton compiler.\n");
            return 0;
        }
        else if (strcmp(argv[i], "--lex") == 0)
            mode_lex = 1;
        else if (strcmp(argv[i], "--parse") == 0)
            mode_parse = 1;
        else if (strcmp(argv[i], "--sema") == 0)
            mode_sema = 1;
        else if (strcmp(argv[i], "--ir") == 0)
            mode_ir = 1;
        else if (strcmp(argv[i], "--bir-in") == 0)
            mode_bir_in = 1;
        else if (strcmp(argv[i], "--tdf") == 0)
            mode_tdf = 1;
        else if (strcmp(argv[i], "--tdf-fission") == 0)
            mode_tdf_fission = 1;
        else if (strcmp(argv[i], "--pp") == 0)
            mode_pp = 1;
        else if (strcmp(argv[i], "--no-pp") == 0)
            no_pp = 1;
        else if (strcmp(argv[i], "--plain") == 0 && i + 1 < argc) {
            uint32_t pc = bir_pclm(argv[++i]);
            if (pc == 0u) {
                fprintf(stderr, "--plain takes div, tanh, pow, expm1, log1p, mld or mst, not %s\n", argv[i]);
                return 1;
            }
            plain |= pc;
        }
        else if (strcmp(argv[i], "--cuda-host") == 0)
            mode_chost = 1;
        else if (strcmp(argv[i], "--fatbin") == 0 && i + 1 < argc)
            fat_file = argv[++i];
        /* CDNA 2 (GFX9) */
        /* CDNA 3 (GFX9.4.2) */
        /* RDNA 2 (GFX10.3) */
        /* RDNA 3 (GFX11) */
        /* RDNA 3.5 (GFX11.5) */
        /* RDNA 4 (GFX12) */
        else if (strcmp(argv[i], "--hip") == 0)
            mode_hip = 1;
        else if (strcmp(argv[i], "--triton") == 0)
            mode_triton = 1;
        else if (strcmp(argv[i], "--tn-run") == 0 && i + 1 < argc)
            tn_run = argv[++i];
        else if (strcmp(argv[i], "--tt-chip") == 0 && i + 1 < argc) {
            if (td_pchip(argv[++i], &tt_chip) != BC_OK) {
                fprintf(stderr, "unknown Tenstorrent chip: %s "
                                "(want wormhole or blackhole)\n", argv[i]);
                return 1;
            }
        }
        else if (strcmp(argv[i], "--lang") == 0 && i + 1 < argc)
            lang_file = argv[++i];
        else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc)
            output_file = argv[++i];
        else if (strcmp(argv[i], "-I") == 0 && i + 1 < argc) {
            if (num_include_paths < PP_MAX_INCLUDE_PATHS)
                include_paths[num_include_paths++] = argv[++i];
        } else if (strncmp(argv[i], "-I", 2) == 0 && argv[i][2]) {
            if (num_include_paths < PP_MAX_INCLUDE_PATHS)
                include_paths[num_include_paths++] = argv[i] + 2;
        } else if (strcmp(argv[i], "-D") == 0 && i + 1 < argc) {
            if (num_defines < 128)
                defines[num_defines++] = argv[++i];
        } else if (strncmp(argv[i], "-D", 2) == 0 && argv[i][2]) {
            if (num_defines < 128)
                defines[num_defines++] = argv[i] + 2;
        } else if (popt(argv[i], want)) {
            continue;
        } else if ((orc = olev(argv[i], &olvl)) != 0) {
            if (orc < 0) {
                fprintf(stderr, "unknown level: %s (-O0, -O1 or -O2)\n", argv[i]);
                return 1;
            }
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else if (argv[i][0] != '-') {
            if (nfile >= BC_MAX_TUS) {
                fprintf(stderr, "too many input files (max %d)\n", BC_MAX_TUS);
                return 1;
            }
            files[nfile++] = argv[i];
        }
        else {
            /* Not one of the driver's, so offer it round the backend
             * registry before calling it unknown. Target selection and
             * every target-specific knob lives in the backend that owns
             * it, which is why main no longer has a --gfx list. */
            int used_next = 0;
            int taken = be_parse_flag(argv[i],
                                      (i + 1 < argc) ? argv[i + 1] : NULL,
                                      &used_next);
            if (taken < 0) return 1;
            if (taken > 0) {
                if (be_arg == NULL) be_arg = argv[i];
                i += used_next;
                continue;
            }

            fprintf(stderr, "unknown option: %s\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }

    {
        int8_t on[NPASS];
        for (int p = 0; p < NPASS; p++)
            on[p] = (int8_t)(want[p] >= 0 ? want[p] : olvl >= PASSLV[p]);
        no_sroa = !on[0]; no_mem2reg = !on[1]; no_cfold = !on[2];
        no_dce = !on[3]; no_sched = !on[4]; no_ra = !on[5];
        wide = want[6];
        no_cse = !on[7];
        no_licm = !on[8];
        fast = on[9];
        no_peep = !on[10];
    }

    if (nfile == 0) {
        usage(argv[0]);
        return 1;
    }

    /* A variant flag like --gfx942 with no target would otherwise fall through
     * to the AST dump below and exit 0 having compiled nothing. */
    if (be_arg != NULL && be_num_on() == 0u) {
        fprintf(stderr, "%s does not select a target on its own\n", be_arg);
        return 1;
    }

    td_setchip(tt_chip);

    /* One cascade for the C99 pipeline, each level meaning "this stage, or
     * anything downstream of it". Four independent lists is how --cpu and then
     * --tdf reached some gates and not others. Triton keeps its own list below;
     * it gates a different frontend and does not accept --rv-elf. */
    int want_bir  = mode_ir || mode_tdf || mode_tdf_fission ||
                    mode_chost || be_num_on() > 0u;
    int want_sema = mode_sema || want_bir;

    if (!mode_pp && !mode_lex && !mode_parse && !want_sema)
        mode_parse = 1;

    int want_ast = mode_parse || want_sema;

    for (int i = 0; i < nfile; i++) {
        size_t flen = strlen(files[i]);
        if (flen >= 4 && strcmp(files[i] + flen - 4, ".hip") == 0)
            mode_hip = 1;
    }

    /* Load translation file before any diagnostics fire */
    if (lang_file) bc_eload(lang_file);

    if (nfile > 1 && (mode_bir_in || mode_triton)) {
        fprintf(stderr, "only one input file for --bir-in "
                        "and --triton (%d given)\n", nfile);
        return 1;
    }

    const char *file = files[0];
    uint32_t src_len = 0;
    if (nfile == 1 &&
        read_file(file, source_buf, BC_MAX_SOURCE, &src_len) != BC_OK)
        return 1;

    /* ---- BIR NOTES ----------------------------------------------------
     * BIR text in, object out. src/build/bir_parse.c reads what
     * bir_print.c wrote, so a compiler outside this tree can target Booth
     * without linking against it. --ir reprints the parsed module, which
     * round-trips against the input. */
    if (mode_bir_in) {
        bb_t *B = bir_parse((const char *)source_buf, file);
        if (B == NULL) return 1;

        if (bb_full(B)) {
            fprintf(stderr, "%s: too large for the module pools\n", file);
            bb_free(B);
            return 1;
        }

        backend_cfg_t cfg = {0};
        cfg.no_mem2reg = no_mem2reg;
        cfg.no_cfold   = no_cfold;
        cfg.no_dce     = no_dce;
        cfg.no_cse     = no_cse;
        cfg.no_licm    = no_licm;
        cfg.no_peep    = no_peep;
        cfg.fast       = fast;
        cfg.no_sched   = no_sched;
        cfg.no_sroa    = no_sroa;
        cfg.no_ra      = no_ra;
        cfg.wide       = wide;
        cfg.plain      = plain;
        cfg.mode_ir    = mode_ir;
        cfg.mode_tdf   = mode_tdf;
        cfg.mode_tdf_fission = mode_tdf_fission;
        cfg.output_file      = output_file;

        krec((bir_module_t *)bb_module(B));
        int brc = (run_bir_backends((bir_module_t *)bb_module(B), &cfg) == BC_OK)
                  ? 0 : 1;
        bb_free(B);
        return brc;
    }

    /* ---- TRITON NOTES -------------------------------------------------
     * The Triton frontend is a parallel input path that does not share
     * the C99 preprocessor or lexer. When --triton is on, we route the
     * source through src/triton/ instead of through src/fe/. --lex dumps
     * the token stream and stops there; otherwise it runs the whole way
     * through parse, sema and lowering. The downstream backends do not
     * need to know any of this is happening: tn_lower hands them the same
     * BIR the CUDA and HIP consumers already accept, without
     * comment. */
    if (mode_triton) {
        static tn_lex_t   tn_lex_state;
        static tn_tok_t   tn_tok_buf[TN_MAX_TOKENS];
        tn_lex_init(&tn_lex_state, source_buf, src_len,
                    tn_tok_buf, TN_MAX_TOKENS);
        int trc = tn_tokenize(&tn_lex_state);
        bc_diag(file, source_buf, tn_lex_state.errors, tn_lex_state.num_errors);
        if (mode_lex) {
            char text[256];
            for (uint32_t i = 0; i < tn_lex_state.num_tokens; i++) {
                const tn_tok_t *t = &tn_tok_buf[i];
                tn_tok_text(&tn_lex_state, t, text, sizeof(text));
                printf("%4u:%-3u  %-12s  %s\n",
                       t->line, (unsigned)t->col,
                       tn_tok_name(t->kind),
                       text);
            }
            printf("\n%u tokens, %d error(s)\n",
                   tn_lex_state.num_tokens, tn_lex_state.num_errors);
            return trc != BC_OK ? 1 : 0;
        }
        /* One list, used by both the gate and the sema/lower decision below.
         * It was two, they disagreed, and --cpu fell down the gap. */
        int want_backend = be_num_on() > 0u;
        if (mode_parse || mode_sema || mode_ir || want_backend) {
            tn_parse_t *tnp = (tn_parse_t *)malloc(sizeof(tn_parse_t));
            if (!tnp) {
                fprintf(stderr, "error: failed to allocate Triton parser\n");
                return 1;
            }
            tn_parse_init(tnp, &tn_lex_state);
            int prc = tn_parse(tnp);
            bc_diag(file, source_buf, tnp->errors, tnp->num_errors);
            if (mode_sema || mode_ir || want_backend) {
                tn_sema_t *tns = (tn_sema_t *)malloc(sizeof(tn_sema_t));
                if (!tns) {
                    fprintf(stderr, "error: failed to allocate Triton sema\n");
                    free(tnp);
                    return 1;
                }
                tn_sema_init(tns, tnp);
                if (tn_run) {
                    const char *q = strchr(tn_run, ':');
                    tns->rk = tn_run;
                    tns->rkl = q ? (uint32_t)(q - tn_run) : 0;
                    q = q ? q + 1 : tn_run;
                    for (int g = 0; g < 32 && *q; g++) {
                        char *e;
                        unsigned long at = strtoul(q, &e, 10);
                        long v;
                        if (*e != '=') break;
                        v = strtol(e + 1, &e, 10);
                        if (at < 32 && v >= 0 && v <= 0x7FFFFFFF) {
                            tns->rv[at] = (int32_t)v;
                            tns->rvs[at] = 1;
                        }
                        q = *e == ',' ? e + 1 : e;
                    }
                }
                int src_code = tn_sema(tns);
                bc_diag(file, source_buf, tns->errors, tns->num_errors);
                if (mode_ir || want_backend) {
                    tn_lower_t *tnl = (tn_lower_t *)malloc(sizeof(tn_lower_t));
                    if (!tnl) {
                        fprintf(stderr, "error: failed to allocate Triton lower\n");
                        free(tns); free(tnp);
                        return 1;
                    }
                    bir_module = (bir_module_t *)malloc(sizeof(bir_module_t));
                    if (!bir_module) {
                        fprintf(stderr, "error: failed to allocate BIR module\n");
                        free(tnl); free(tns); free(tnp);
                        return 1;
                    }
                    tn_lower_init(tnl, tnp, tns, bir_module);
                    int lrc = tn_lower(tnl);
                    bc_diag(file, source_buf, tnl->errors, tnl->num_errors);
                    if (lrc == BC_OK) krec(bir_module);

                    int brc = BC_OK;
                    if (lrc == BC_OK && (mode_ir || want_backend)) {
                        backend_cfg_t cfg = {0};
                        cfg.no_mem2reg = no_mem2reg;
                        cfg.no_cfold   = no_cfold;
                        cfg.no_dce     = no_dce;
                        cfg.no_cse     = no_cse;
                        cfg.no_licm    = no_licm;
                        cfg.no_peep    = no_peep;
                        cfg.fast       = fast;
                        cfg.no_sched   = no_sched;
                        cfg.no_sroa    = no_sroa;
                        cfg.no_ra      = no_ra;
                        cfg.wide       = wide;
                        cfg.plain      = plain;
                        cfg.mode_ir    = mode_ir;
                        cfg.mode_tdf   = mode_tdf;
                        cfg.mode_tdf_fission = mode_tdf_fission;
                        cfg.output_file     = output_file;
                        brc = run_bir_backends(bir_module, &cfg);
                    }

                    free(tnl); free(tns); free(tnp); free(bir_module);
                    return (prc != BC_OK || src_code != BC_OK ||
                            lrc != BC_OK || brc != BC_OK) ? 1 : 0;
                }
                tn_sema_dump(tns, stdout);
                free(tns);
                free(tnp);
                return (prc != BC_OK || src_code != BC_OK) ? 1 : 0;
            }
            tn_ast_dump(tnp, stdout);
            free(tnp);
            return prc != BC_OK ? 1 : 0;
        }
        /* Anything beyond the supported modes falls through here. Reaching
         * this point means we did not do what was asked, so never report 0
         * however well the lexer did. */
        fprintf(stderr,
            "triton: use --lex / --parse / --sema / --ir, or pair\n"
            "        --triton with a backend (--amdgpu-bin / --nvidia-ptx /\n"
            "        --tensix / --metal / --intel-spirv / --cpu / --rv64).\n");
        return 1;
    }

    tuc_t tc;
    tc.mode_pp    = mode_pp;
    tc.mode_lex   = mode_lex;
    tc.mode_parse = mode_parse;
    tc.mode_sema  = mode_sema;
    tc.mode_hip   = mode_hip;
    tc.no_pp      = no_pp;
    tc.hostp      = 0;
    tc.want_ast   = want_ast;
    tc.want_sema  = want_sema;
    tc.want_bir   = want_bir;
    tc.incs       = include_paths;
    tc.nincs      = num_include_paths;
    tc.defs       = defines;
    tc.ndefs      = num_defines;
    tc.M          = NULL;
    tc.tu         = BIR_TU_EXT;

    if (want_bir) {
        bir_module = (bir_module_t *)malloc(sizeof(bir_module_t));
        if (!bir_module) {
            fprintf(stderr, "error: failed to allocate BIR module\n");
            return 1;
        }
        bir_module_init(bir_module);
        tc.M = bir_module;
    }

    int rc = BC_OK;
    for (int t = 0; t < nfile; t++) {
        tc.tu = (nfile > 1) ? (uint16_t)t : BIR_TU_EXT;
        rc = comp_tu(files[t], &tc);
        if (rc != BC_OK) break;
    }

    if (rc == BC_OK && want_bir) {
        krec(bir_module);
        backend_cfg_t cfg = {0};
        cfg.no_mem2reg = no_mem2reg;
        cfg.no_cfold   = no_cfold;
        cfg.no_dce     = no_dce;
        cfg.no_cse     = no_cse;
        cfg.no_licm    = no_licm;
        cfg.no_peep    = no_peep;
        cfg.fast       = fast;
        cfg.no_sched   = no_sched;
        cfg.no_sroa    = no_sroa;
        cfg.no_ra      = no_ra;
        cfg.wide       = wide;
        cfg.plain      = plain;
        cfg.mode_ir    = mode_ir;
        cfg.mode_tdf   = mode_tdf;
        cfg.mode_tdf_fission = mode_tdf_fission;
        cfg.output_file     = output_file;
        rc = run_bir_backends(bir_module, &cfg);
    }

    if (bir_module) free(bir_module);

    if (rc == BC_OK && mode_chost) {
        hg_in_t hin;

        tc.hostp     = 1;
        tc.want_ast  = 0;
        tc.want_sema = 0;
        tc.want_bir  = 0;
        tc.M         = NULL;
        rc = comp_tu(file, &tc);
        if (rc != BC_OK) return 1;

        memset(&hin, 0, sizeof hin);
        hin.file = file;
        hin.src  = pp_out_buf;
        hin.slen = g_slen;
        hin.toks = token_buf;
        hin.ntok = g_ntok;
        hin.fat  = fat_file;
        return hg_emit(&hin, output_file ? output_file : "a_host.cpp");
    }

    return rc != BC_OK ? 1 : 0;
}

int main(int argc, char *argv[])
{
    if (argc >= 2 && booth_is_verb(argv[1]))
        return booth_verb(argc, argv);
    return kath_compile(argc, argv, NULL);
}
