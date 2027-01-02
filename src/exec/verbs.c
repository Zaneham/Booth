/* verbs.c -- kath run, build and doctor */

#include "front.h"
#include "exec.h"
#include "booth_run.h"
#include "backend.h"
#include "cx.h"
#include "bc_err.h"
#include "hgen.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <process.h>
#define DEVNULL "nul"
#define GETPID  _getpid
#else
#include <unistd.h>
#include <sys/wait.h>
#define DEVNULL "/dev/null"
#define GETPID  getpid
#endif

#define MAXPASS 24
#define PATHN   512
#define MAXINC  16
#define MAXDEF  64
#define MAXFWD  16

typedef struct {
    const char *file, *out;
    const char *inc[MAXINC];
    const char *def[MAXDEF];
    const char *fwd[MAXFWD];
    int ninc, ndef, nfwd;
    int obj, pic, fb;
    const char *smf;
    uint32_t sm;
} cuo_t;

static const char VADD_SRC[] =
    "__global__ void vadd(int *out, int *a, int *b)\n"
    "{\n"
    "    int i = threadIdx.x;\n"
    "    out[i] = a[i] + b[i];\n"
    "}\n";

/* ---- small helpers ---- */

static int streq(const char *a, const char *b) { return a && b && strcmp(a, b) == 0; }

static int fits(int w, size_t n) { return w >= 0 && (size_t)w < n; }

static const char *ext_of(const char *path)
{
    const char *dot = strrchr(path, '.');
    const char *slash = strrchr(path, '/');
    const char *bslash = strrchr(path, '\\');
    const char *sep = slash > bslash ? slash : bslash;
    if (dot == NULL || (sep != NULL && dot < sep)) return "";
    return dot + 1;
}

static int ok_status(int rc)
{
#ifdef _WIN32
    return rc == 0;
#else
    return rc != -1 && WIFEXITED(rc) && WEXITSTATUS(rc) == 0;
#endif
}

static int have_cmd(const char *tool)
{
    char cmd[PATHN];
    snprintf(cmd, sizeof cmd, "%s --version >%s 2>&1", tool, DEVNULL);
    return ok_status(system(cmd));
}

static const char *tmpdir(void)
{
    const char *t = getenv("TEMP");
    if (t == NULL) t = getenv("TMP");
    if (t == NULL) t = getenv("TMPDIR");
#ifndef _WIN32
    if (t == NULL) t = "/tmp";
#endif
    if (t == NULL) t = ".";
    return t;
}

static unsigned g_seq;

/* The counter only numbers runs inside one process. The pid keeps two
 * kath processes on the same machine from picking the same temp name. */
static void tmppath(char *buf, size_t n, const char *base, const char *ext)
{
    snprintf(buf, n, "%s/kath_%s_%lu_%u.%s", tmpdir(),
             base, (unsigned long)GETPID(), ++g_seq, ext);
}

/* target name -> the backend flag that selects it and the artefact extension. */
static const char *t_flag(const char *target)
{
#if defined(__riscv) && __riscv_xlen == 64
    if (streq(target, "cpu"))   return "--rv64";
#else
    if (streq(target, "cpu"))   return "--cpu";
#endif
    if (streq(target, "nvptx")) return "--nvidia-ptx";
    return NULL;
}
static const char *t_ext(const char *target)
{
    if (streq(target, "cpu"))   return "o";
    if (streq(target, "nvptx")) return "ptx";
    return "out";
}
static const char *infer_target(const char *file)
{
    const char *e = ext_of(file);
    if (streq(e, "ptx")) return "nvptx";
    if (streq(e, "o"))   return "cpu";
    return NULL;
}

static int is_source(const char *file)
{
    const char *e = ext_of(file);
    return streq(e, "cu") || streq(e, "hip") || streq(e, "py")
        || streq(e, "bir") || streq(e, "ml")
        || streq(e, "f90");
}

static int is_spec(const char *a)
{
    return strncmp(a, "in:", 3) == 0 || strncmp(a, "out:", 4) == 0
        || strncmp(a, "io:", 3) == 0 || strncmp(a, "u32:", 4) == 0
        || strncmp(a, "i32:", 4) == 0 || strncmp(a, "f32:", 4) == 0
        || strncmp(a, "f64:", 4) == 0;
}

static const char *pick_target(void)
{
    for (uint32_t i = 0; i < RT_MAX && rt_list[i] != NULL; i++) {
        if (streq(rt_list[i]->name, "cpu")) continue;
        rt_dev_t d;
        if (rt_open(&d, rt_list[i]->name) == RT_OK) {
            rt_shut(&d);
            return rt_list[i]->name;
        }
    }
    return "cpu";
}

/* ---- frontend chains ---- */

static int cvt_f90(const char *file, char *out, size_t n)
{
    if (!have_cmd("lfortran")) {
        fprintf(stderr, "kath: Fortran needs LFortran, which is not on PATH\n");
        return 1;
    }
    char obj[PATHN], side[PATHN], cmd[PATHN * 2];
    tmppath(obj, sizeof obj, "lf", "o");
    snprintf(cmd, sizeof cmd, "lfortran --gpu=cuda -c \"%s\" -o \"%s\"", file, obj);
    if (!ok_status(system(cmd))) {
        fprintf(stderr, "kath: LFortran failed on %s\n", file);
        return 1;
    }
    if (!fits(snprintf(side, sizeof side, "%s.cuda.cu", obj), sizeof side)) {
        fprintf(stderr, "kath: temp path too long for %s\n", file);
        return 1;
    }
    FILE *f = fopen(side, "rb");
    if (f == NULL) { fprintf(stderr, "kath: LFortran wrote no CUDA for %s\n", file); return 1; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 1; }
    long sz = ftell(f); rewind(f);
    if (sz <= 0) { fclose(f); return 1; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (buf == NULL) { fclose(f); return 1; }
    size_t rd = fread(buf, 1, (size_t)sz, f); buf[rd] = '\0'; fclose(f);
    char *cut = strstr(buf, "Auto-generated kernel registration");
    size_t keep = cut ? (size_t)(cut - buf) : rd;
    while (keep > 0 && buf[keep - 1] != '\n') keep--;

    tmppath(out, n, "lf", "cu");
    FILE *o = fopen(out, "wb");
    if (o == NULL) { free(buf); return 1; }
    fwrite(buf, 1, keep, o);
    int good = fclose(o) == 0;
    free(buf);
    remove(obj); remove(side);
    return good ? 0 : 1;
}

static int cvt_ml(const char *file, char *out, size_t n)
{
    if (!have_cmd("dune") && !ok_status(system("opam exec -- dune --version >" DEVNULL " 2>&1"))) {
        fprintf(stderr, "kath: OCaml needs dune, which is not available\n");
        return 1;
    }
    const char *e = ext_of(file);
    const char *b = strrchr(file, '/'); const char *b2 = strrchr(file, '\\');
    const char *base = b > b2 ? b : b2; base = base ? base + 1 : file;
    char stem[PATHN]; size_t bl = strlen(base) - (streq(e, "ml") ? 3u : 0u);
    if (bl >= sizeof stem) bl = sizeof stem - 1;
    memcpy(stem, base, bl); stem[bl] = '\0';

    char cmd[PATHN * 2];
    snprintf(cmd, sizeof cmd, "opam exec -- dune build --root src/ocaml >" DEVNULL " 2>&1");
    if (!ok_status(system(cmd))) { fprintf(stderr, "kath: dune build failed\n"); return 1; }

    tmppath(out, n, "ml", "bir");
    char kc[PATHN], cmt[PATHN];
    snprintf(kc, sizeof kc, "src/ocaml/_build/default/kcomp.exe");
    if (!fits(snprintf(cmt, sizeof cmt,
                       "src/ocaml/_build/default/.kernels.objs/byte/%s.cmt", stem),
              sizeof cmt)) {
        fprintf(stderr, "kath: path too long for %s\n", file);
        return 1;
    }
#ifdef _WIN32
    for (char *p = kc; *p; p++) if (*p == '/') *p = '\\';
    for (char *p = cmt; *p; p++) if (*p == '/') *p = '\\';
#endif
    if (!fits(snprintf(cmd, sizeof cmd, "%s %s -o \"%s\" >" DEVNULL, kc, cmt, out), sizeof cmd)) {
        fprintf(stderr, "kath: command too long for %s\n", file);
        return 1;
    }
    if (!ok_status(system(cmd))) { fprintf(stderr, "kath: kcomp failed on %s\n", file); return 1; }
    return 0;
}

/* ---- compile through kath_compile ---- */

static const char *g_opt;
static int g_base, g_fast;
static const char *g_rarg;

static const char *nv_smf(void)
{
    static uint32_t sm;
    static int      done;

    if (!done) {
        rt_dev_t d;

        done = 1;
        if (rt_open(&d, "nvptx") == RT_OK) {
            sm = rt_arch(&d);
            rt_shut(&d);
        }
    }
    if (sm >= 75u && sm < 80u) return "--sm75";
    if (sm >= 80u && sm < 86u) return "--sm80";
    if (sm >= 86u && sm < 89u) return "--sm86";
    return NULL;
}

static int compile3(const char *ffe, const char *bflag, const char *file,
                    const char *out, kath_out_t *ko)
{
    char *av[14]; int n = 0;
    const char *smf = NULL;

    if (bflag && streq(bflag, "--nvidia-ptx")) smf = nv_smf();
    if (bflag && g_base && streq(bflag, "--cpu")) bflag = "--cpu-base";
    av[n++] = (char *)"kath";
    if (ffe)   av[n++] = (char *)ffe;
    if (ffe && g_rarg && streq(ffe, "--triton")) {
        av[n++] = (char *)"--tn-run";
        av[n++] = (char *)g_rarg;
    }
    if (bflag) av[n++] = (char *)bflag;
    if (smf)   av[n++] = (char *)smf;
    if (g_opt) av[n++] = (char *)g_opt;
    if (g_fast) av[n++] = (char *)"-ffast-math";
    av[n++] = (char *)file;
    av[n++] = (char *)"-o";
    av[n++] = (char *)out;
    av[n] = NULL;
    return kath_compile(n, av, ko);
}

static int build_source(const char *file, const char *bflag,
                        const char *out, kath_out_t *ko)
{
    const char *e = ext_of(file);
    if (streq(e, "f90")) {
        char cu[PATHN]; if (cvt_f90(file, cu, sizeof cu) != 0) return 1;
        int rc = compile3(NULL, bflag, cu, out, ko); remove(cu); return rc;
    }
    if (streq(e, "ml")) {
        char bir[PATHN]; if (cvt_ml(file, bir, sizeof bir) != 0) return 1;
        int rc = compile3("--bir-in", bflag, bir, out, ko); remove(bir); return rc;
    }
    const char *ffe = NULL;
    if (streq(e, "py"))   ffe = "--triton";
    else if (streq(e, "bir"))  ffe = "--bir-in";
    else if (streq(e, "hip"))  ffe = "--hip";
    return compile3(ffe, bflag, file, out, ko);
}

/* ---- run ---- */

static int verb_run(int argc, char **argv)
{
    const char *file = NULL, *kernel = NULL, *target = NULL;
    const char *specs[32]; int nspec = 0;
    rt_dim_t dim; memset(&dim, 0, sizeof dim);
    dim.grid[0] = dim.grid[1] = dim.grid[2] = 1u;
    dim.block[0] = dim.block[1] = dim.block[2] = 1u;

    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        if (streq(a, "--cpu"))              target = "cpu";
        else if (streq(a, "--cpu-base"))    { target = "cpu"; g_base = 1; }
        else if (streq(a, "-ffast-math"))   g_fast = 1;
        else if (streq(a, "--nvidia-ptx"))  target = "nvptx";
        else if (streq(a, "--target") && i + 1 < argc) target = argv[++i];
        else if (streq(a, "--grid") && i + 1 < argc) {
            if (!brun_dims(argv[++i], dim.grid)) { fprintf(stderr, "kath run: bad --grid\n"); return 2; }
        } else if (streq(a, "--block") && i + 1 < argc) {
            if (!brun_dims(argv[++i], dim.block)) { fprintf(stderr, "kath run: bad --block\n"); return 2; }
        } else if (streq(a, "--shmem") && i + 1 < argc) {
            dim.shmem = (uint32_t)strtoul(argv[++i], NULL, 0);
        } else if (is_spec(a)) {
            if (nspec < 32) specs[nspec++] = a;
        } else if (a[0] != '-') {
            if (file == NULL) file = a; else if (kernel == NULL) kernel = a;
        } else {
            fprintf(stderr, "kath run: unknown option %s\n", a); return 2;
        }
    }
    if (file == NULL) {
        fprintf(stderr, "usage: kath run <file> [--cpu|--nvidia-ptx] "
                        "[--grid G] [--block B] in:.. out:..:N ...\n");
        return 2;
    }

    char art[PATHN]; char tmp[PATHN]; tmp[0] = '\0';
    kath_out_t ko; memset(&ko, 0, sizeof ko);
    const char *use_target;

    if (is_source(file)) {
        if (target == NULL) target = pick_target();
        const char *bflag = t_flag(target);
        if (bflag == NULL) { fprintf(stderr, "kath run: no run target '%s'\n", target); return 2; }
        tmppath(tmp, sizeof tmp, "run", t_ext(target));
        ko.want = kernel;
        char rarg[512]; size_t rl = 0; int rfit;
        rfit = snprintf(rarg, sizeof rarg, "%s:", kernel ? kernel : "");
        rl = (rfit > 0 && (size_t)rfit < sizeof rarg) ? (size_t)rfit : 0;
        for (int q = 0; q < nspec && rl > 0; q++) {
            if (strncmp(specs[q], "i32:", 4) != 0) continue;
            rfit = snprintf(rarg + rl, sizeof rarg - rl, "%d=%ld,", q,
                            strtol(specs[q] + 4, NULL, 0));
            if (rfit <= 0 || (size_t)rfit >= sizeof rarg - rl) { rl = 0; break; }
            rl += (size_t)rfit;
        }
        g_rarg = rl > 0 ? rarg : NULL;
        int brc = build_source(file, bflag, tmp, &ko);
        g_rarg = NULL;
        if (brc != 0) {
            fprintf(stderr, "kath run: build failed\n"); remove(tmp); return 1;
        }
        if (kernel == NULL) {
            if (!ko.have) { fprintf(stderr, "kath run: no __global__ kernel in %s\n", file); remove(tmp); return 1; }
            kernel = ko.kernel;
        }
        snprintf(art, sizeof art, "%s", tmp);
        use_target = target;
    } else {
        if (target == NULL) target = infer_target(file);
        if (target == NULL) { fprintf(stderr, "kath run: cannot tell target for %s; pass --target\n", file); return 2; }
        if (kernel == NULL) { fprintf(stderr, "kath run: name the kernel: kath run %s <kernel> ...\n", file); return 2; }
        snprintf(art, sizeof art, "%s", file);
        use_target = target;
    }

    brun_reset();
    for (int i = 0; i < nspec; i++) {
        if (!brun_addarg(specs[i], i < KATH_ARG_MAX ? ko.fw[i] : 0u)) {
            fprintf(stderr, "kath run: bad argument '%s'\n", specs[i]);
            if (tmp[0]) remove(tmp);
            return 2;
        }
    }
    int rc = brun_launch(art, kernel, use_target, &dim);
    if (tmp[0]) remove(tmp);
    return rc;
}

static const char *const LEVELS[] = { "-O0", "-O1", "-O2" };
#define NLEVEL 3

typedef struct {
    const char *file, *kernel, *target, *ref, *refk;
    const char *specs[32];
    int nspec;
    uint32_t rnds, runs;
    rt_dim_t dim;
} bopt_t;

static int bench_args(int argc, char **argv, bopt_t *o)
{
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (streq(a, "--cpu"))              o->target = "cpu";
        else if (streq(a, "--cpu-base"))    { o->target = "cpu"; g_base = 1; }
        else if (streq(a, "-ffast-math"))   g_fast = 1;
        else if (streq(a, "--nvidia-ptx"))  o->target = "nvptx";
        else if (is_spec(a))                { if (o->nspec < 32) o->specs[o->nspec++] = a; }
        else if (a[0] != '-') {
            if (o->file == NULL) o->file = a; else if (o->kernel == NULL) o->kernel = a;
        }
        else if (v == NULL)                 return 0;
        else if (streq(a, "--target"))      { o->target = v; i++; }
        else if (streq(a, "--ref"))         { o->ref = v; i++; }
        else if (streq(a, "--ref-kernel"))  { o->refk = v; i++; }
        else if (streq(a, "--rounds"))      { o->rnds = (uint32_t)strtoul(v, NULL, 0); i++; }
        else if (streq(a, "--runs"))        { o->runs = (uint32_t)strtoul(v, NULL, 0); i++; }
        else if (streq(a, "--shmem"))       { o->dim.shmem = (uint32_t)strtoul(v, NULL, 0); i++; }
        else if (streq(a, "--grid"))        { if (!brun_dims(v, o->dim.grid)) return 0; i++; }
        else if (streq(a, "--block"))       { if (!brun_dims(v, o->dim.block)) return 0; i++; }
        else return 0;
    }
    return o->file != NULL && is_source(o->file);
}

static int bench_build(bopt_t *o, char art[][PATHN], brun_arm_t *arms,
                       kath_out_t *ko)
{
    const char *bflag = t_flag(o->target);
    if (bflag == NULL) {
        fprintf(stderr, "kath bench: no run target '%s'\n", o->target);
        return -1;
    }
    int n = 0;
    for (; n < NLEVEL; n++) {
        tmppath(art[n], PATHN, "bench", t_ext(o->target));
        g_opt = LEVELS[n];
        int rc = build_source(o->file, bflag, art[n], ko);
        g_opt = NULL;
        if (rc != 0) {
            fprintf(stderr, "kath bench: build failed at %s\n", LEVELS[n]);
            return -1 - n;
        }
        if (o->kernel == NULL && ko->have) o->kernel = ko->kernel;
        arms[n].name = LEVELS[n];
        arms[n].art = art[n];
    }
    return n;
}

static int verb_bench(int argc, char **argv)
{
    static char art[NLEVEL][PATHN];
    brun_arm_t arms[BRUN_ARMS];
    kath_out_t ko; memset(&ko, 0, sizeof ko);
    bopt_t o; memset(&o, 0, sizeof o);
    o.rnds = 5u; o.runs = 20u;
    o.dim.grid[0] = o.dim.grid[1] = o.dim.grid[2] = 1u;
    o.dim.block[0] = o.dim.block[1] = o.dim.block[2] = 1u;

    if (!bench_args(argc, argv, &o)) {
        fprintf(stderr, "usage: kath bench <source> [kernel] [--cpu|--nvidia-ptx] "
                        "[--grid G] [--block B]\n"
                        "       [--rounds R] [--runs N] [--ref artefact] "
                        "[--ref-kernel name] in:.. out:..:N ...\n");
        return 2;
    }
    if (o.target == NULL) o.target = pick_target();

    ko.want = o.kernel;
    int n = bench_build(&o, art, arms, &ko);
    int made = n < 0 ? -1 - n : n;
    int rc = 1;
    if (n > 0 && o.kernel == NULL)
        fprintf(stderr, "kath bench: no __global__ kernel in %s\n", o.file);
    if (n > 0 && o.kernel != NULL) {
        for (int i = 0; i < n; i++) arms[i].kern = o.kernel;
        if (o.ref != NULL) {
            arms[n].name = "ref";
            arms[n].art = o.ref;
            arms[n].kern = o.refk ? o.refk : o.kernel;
            n++;
        }
        brun_reset();
        rc = 0;
        for (int i = 0; rc == 0 && i < o.nspec; i++)
            if (!brun_addarg(o.specs[i], i < KATH_ARG_MAX ? ko.fw[i] : 0u)) {
                fprintf(stderr, "kath bench: bad argument '%s'\n", o.specs[i]);
                rc = 2;
            }
        if (rc == 0) {
            printf("kath bench: %s on %s, %u rounds of %u\n",
                   o.kernel, o.target, (unsigned)o.rnds, (unsigned)o.runs);
            rc = brun_bench(arms, (uint32_t)n, o.target, &o.dim, o.rnds, o.runs);
        }
    }
    for (int i = 0; i < made && i < NLEVEL; i++) remove(art[i]);
    return rc;
}

/* ---- build ---- */

static int is_backend_flag(const char *a, const char **ext)
{
    struct { const char *f, *e; } t[] = {
        { "--cpu", "o" }, { "--cpu-base", "o" }, { "--rv64", "o" },
        { "--nvidia-ptx", "ptx" }, { "--nvidia-sass", "sass" },
        { "--nvidia-cubin", "cubin" },
        { "--amdgpu", "s" }, { "--amdgpu-bin", "hsaco" },
        { "--tensix", "cpp" }, { "--rv-elf", "elf" },
        { "--metal", "metal" }, { "--intel-spirv", "spv" }
    };
    for (unsigned i = 0; i < sizeof t / sizeof t[0]; i++)
        if (streq(a, t[i].f)) { if (ext) *ext = t[i].e; return 1; }
    return 0;
}

static void repl_ext(char *buf, size_t n, const char *file, const char *ext)
{
    const char *dot = strrchr(file, '.');
    const char *slash = strrchr(file, '/'); const char *bslash = strrchr(file, '\\');
    const char *sep = slash > bslash ? slash : bslash;
    size_t keep = (dot && (sep == NULL || dot > sep)) ? (size_t)(dot - file) : strlen(file);
    if (keep >= n) keep = n - 1;
    memcpy(buf, file, keep); buf[keep] = '\0';
    size_t l = strlen(buf);
    snprintf(buf + l, n - l, ".%s", ext);
}

static int verb_build(int argc, char **argv)
{
    const char *file = NULL, *out = NULL, *bflag = NULL, *ext = "out";
    const char *pass[MAXPASS]; int npass = 0;

    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        if (streq(a, "-o") && i + 1 < argc) { out = argv[++i]; continue; }
        if (a[0] != '-') { if (file == NULL) file = a; continue; }
        const char *e = NULL;
        if (is_backend_flag(a, &e)) { bflag = a; ext = e; }
        if (npass < MAXPASS) pass[npass++] = a;
    }
    if (file == NULL) {
        fprintf(stderr, "usage: kath build <file> [-o out] [--cpu|--nvidia-ptx|...]\n");
        return 2;
    }

    if (bflag == NULL) {
        const char *target = pick_target();
        bflag = t_flag(target);
        ext = t_ext(target);
        if (npass < MAXPASS) pass[npass++] = bflag;
        if (streq(target, "nvptx") && nv_smf() != NULL && npass < MAXPASS)
            pass[npass++] = nv_smf();
    }

    char outbuf[PATHN];
    if (out == NULL) { repl_ext(outbuf, sizeof outbuf, file, ext); out = outbuf; }

    const char *e = ext_of(file);
    char conv[PATHN]; const char *src = file; const char *ffe = NULL;
    if (streq(e, "f90")) { if (cvt_f90(file, conv, sizeof conv) != 0) return 1; src = conv; }
    else if (streq(e, "ml")) { if (cvt_ml(file, conv, sizeof conv) != 0) return 1; src = conv; ffe = "--bir-in"; }
    else if (streq(e, "py"))   ffe = "--triton";
    else if (streq(e, "bir"))  ffe = "--bir-in";

    char *av[MAXPASS + 8]; int n = 0;
    av[n++] = (char *)"kath";
    if (ffe) av[n++] = (char *)ffe;
    for (int i = 0; i < npass; i++) av[n++] = (char *)pass[i];
    av[n++] = (char *)src;
    av[n++] = (char *)"-o";
    av[n++] = (char *)out;
    av[n] = NULL;

    int rc = kath_compile(n, av, NULL);
    if (src == conv) remove(conv);
    if (rc == 0) printf("kath build: wrote %s\n", out);
    return rc;
}

/* ---- doctor ---- */

static void report_cmd(const char *label, const char *tool)
{
    printf("  %-22s %s\n", label, have_cmd(tool) ? "found" : "absent");
}

static int wr_i32(const char *path, const int32_t *v, int count)
{
    FILE *f = fopen(path, "wb");
    if (f == NULL) return 0;
    size_t w = fwrite(v, sizeof(int32_t), (size_t)count, f);
    return fclose(f) == 0 && w == (size_t)count;
}

static int rd_i32(const char *path, int32_t *v, int count)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) return 0;
    size_t r = fread(v, sizeof(int32_t), (size_t)count, f);
    fclose(f);
    return r == (size_t)count;
}

static int selftest(const char *target, const char *bflag, const char *ext)
{
    enum { N = 8 };
    char csrc[PATHN], art[PATHN], ap[PATHN], bp[PATHN], cp[PATHN];
    tmppath(csrc, sizeof csrc, "vadd", "cu");
    tmppath(art, sizeof art, "vadd", ext);
    tmppath(ap, sizeof ap, "va", "bin");
    tmppath(bp, sizeof bp, "vb", "bin");
    tmppath(cp, sizeof cp, "vc", "bin");

    int32_t a[N], b[N], c[N], want[N];
    for (int i = 0; i < N; i++) { a[i] = i + 1; b[i] = 10 * (i + 1); want[i] = a[i] + b[i]; }

    FILE *sf = fopen(csrc, "wb");
    if (sf == NULL) { printf("  %-8s FAIL (temp)\n", target); return 1; }
    fwrite(VADD_SRC, 1, sizeof VADD_SRC - 1, sf); fclose(sf);

    int rc = 1;
    kath_out_t ko; memset(&ko, 0, sizeof ko);
    if (wr_i32(ap, a, N) && wr_i32(bp, b, N)
        && build_source(csrc, bflag, art, &ko) == 0 && ko.have) {
        rt_dim_t dim; memset(&dim, 0, sizeof dim);
        dim.grid[0] = dim.grid[1] = dim.grid[2] = 1u;
        dim.block[0] = (uint32_t)N; dim.block[1] = dim.block[2] = 1u;
        char outspec[PATHN], inA[PATHN], inB[PATHN];
        int pfit = fits(snprintf(outspec, sizeof outspec, "out:%s:%u", cp,
                                 (unsigned)(N * sizeof(int32_t))), sizeof outspec)
                && fits(snprintf(inA, sizeof inA, "in:%s", ap), sizeof inA)
                && fits(snprintf(inB, sizeof inB, "in:%s", bp), sizeof inB);
        brun_reset();
        if (pfit && brun_addarg(outspec, 0) && brun_addarg(inA, 0) && brun_addarg(inB, 0)
            && brun_launch(art, ko.kernel, target, &dim) == 0
            && rd_i32(cp, c, N)) {
            int good = 1;
            for (int i = 0; i < N; i++) if (c[i] != want[i]) good = 0;
            rc = good ? 0 : 1;
        }
    }
    printf("  %-8s %s\n", target, rc == 0 ? "PASS" : "FAIL");
    remove(csrc); remove(art); remove(ap); remove(bp); remove(cp);
    return rc;
}

static int verb_doctor(void)
{
    printf("kath doctor\n\ntoolchain\n");
    report_cmd("C compiler (gcc)", "gcc");
    report_cmd("C compiler (cc)", "cc");
    report_cmd("clang", "clang");
    report_cmd("opam", "opam");
    report_cmd("dune", "dune");
    report_cmd("ocaml", "ocaml");
    report_cmd("lfortran", "lfortran");

    printf("\ndevices\n");
    for (uint32_t i = 0; i < RT_MAX && rt_list[i] != NULL; i++) {
        rt_dev_t d;
        int rc = rt_open(&d, rt_list[i]->name);
        if (rc == RT_OK) { printf("  %-8s ready\n", rt_list[i]->name); rt_shut(&d); }
        else printf("  %-8s unavailable (%s)\n", rt_list[i]->name, rt_errs(&d, rc));
    }

    uint32_t f = cx_feat();
    printf("  cpu has %s%s%s%s%s\n", f ? "" : "no extensions Booth knows",
           f & CX_FMA ? "fma " : "", f & CX_AVX2 ? "avx2 " : "",
           f & CX_AVX512 ? "avx512 " : "", f & CX_VNNI ? "vnni" : "");

    printf("\nself-test (vadd)\n");
    selftest("cpu", "--cpu", "o");
    for (uint32_t i = 0; i < RT_MAX && rt_list[i] != NULL; i++) {
        if (streq(rt_list[i]->name, "cpu")) continue;
        rt_dev_t d;
        if (rt_open(&d, rt_list[i]->name) != RT_OK) continue;
        rt_shut(&d);
        selftest(rt_list[i]->name, t_flag(rt_list[i]->name), t_ext(rt_list[i]->name));
    }
    return 0;
}

/* ---- dispatch ---- */

static int cuda1(const char *flag, const char *file, const char *out,
                 const char *fat, const cuo_t *F)
{
    char *av[12 + 2 * MAXINC + 2 * MAXDEF + MAXFWD];
    int   n = 0;

    av[n++] = (char *)"kath";
    av[n++] = (char *)flag;
    if (fat != NULL) { av[n++] = (char *)"--fatbin"; av[n++] = (char *)fat; }
    else if (F->smf != NULL) av[n++] = (char *)F->smf;
    for (int i = 0; i < F->ninc; i++) {
        av[n++] = (char *)"-I";
        av[n++] = (char *)F->inc[i];
    }
    for (int i = 0; i < F->ndef; i++) {
        av[n++] = (char *)"-D";
        av[n++] = (char *)F->def[i];
    }
    for (int i = 0; i < F->nfwd; i++)
        av[n++] = (char *)F->fwd[i];
    av[n++] = (char *)file;
    av[n++] = (char *)"-o";
    av[n++] = (char *)out;
    av[n] = NULL;
    return kath_compile(n, av, NULL);
}

static int oapp(char *b, size_t n, size_t *u, const char *s)
{
    size_t l = strlen(s);

    if (*u + l >= n) return 0;
    memcpy(b + *u, s, l);
    *u += l;
    b[*u] = '\0';
    return 1;
}

static int oinc(char *b, size_t n, size_t *u, const char *d)
{
    return oapp(b, n, u, " -I\"") && oapp(b, n, u, d) && oapp(b, n, u, "\"");
}

static int odef(char *b, size_t n, size_t *u, const char *d)
{
    return oapp(b, n, u, " -D\"") && oapp(b, n, u, d) && oapp(b, n, u, "\"");
}

static int cc_obj(const char *src, const char *out, const cuo_t *F, int pic)
{
    char        cmd[4096], own[512];
    const char *cc = getenv("BOOTH_CXX");
    size_t      u = 0u;
    int         ok;

    if (cc == NULL || cc[0] == '\0') cc = "g++";
    cmd[0] = '\0';
    ok = oapp(cmd, sizeof cmd, &u, cc)
      && oapp(cmd, sizeof cmd, &u, " -std=c++17 -O2");
    if (ok && pic) ok = oapp(cmd, sizeof cmd, &u, " -fPIC");
    for (int i = 0; ok && i < F->ndef; i++)
        ok = odef(cmd, sizeof cmd, &u, F->def[i]);
    for (int i = 0; ok && i < F->ninc; i++)
        ok = oinc(cmd, sizeof cmd, &u, F->inc[i]);
    if (ok && hg_binc(own, sizeof own))
        ok = oinc(cmd, sizeof cmd, &u, own);
    ok = ok && oapp(cmd, sizeof cmd, &u, " -c \"")
            && oapp(cmd, sizeof cmd, &u, src)
            && oapp(cmd, sizeof cmd, &u, "\" -o \"")
            && oapp(cmd, sizeof cmd, &u, out)
            && oapp(cmd, sizeof cmd, &u, "\"");
    if (!ok) return 1;
    return ok_status(system(cmd)) ? 0 : 1;
}

static int cutoo(const char *what, int max)
{
    fprintf(stderr, "kath cuda: too many %s (max %d)\n", what, max);
    return 2;
}

static int cufull(const char *s)
{
    return streq(s, "--no-cfold") || streq(s, "--no-dce")
        || streq(s, "--no-mem2reg") || streq(s, "--no-sroa")
        || streq(s, "--no-sched");
}

static uint32_t cusm(const char *s)
{
    if (streq(s, "--sm75")) return 75u;
    if (streq(s, "--sm80")) return 80u;
    if (streq(s, "--sm86")) return 86u;
    if (streq(s, "--sm89")) return 89u;
    return 0u;
}

static int cuparse(int argc, char **argv, cuo_t *O)
{
    for (int i = 2; i < argc; i++) {
        if (streq(argv[i], "-c")) { O->obj = 1; continue; }
        if (streq(argv[i], "-fPIC")) { O->pic = 1; continue; }
        if (streq(argv[i], "--ptx-fallback")) { O->fb = 1; continue; }
        if (streq(argv[i], "--no-ptx-fallback")) { O->fb = 0; continue; }
        if (streq(argv[i], "-o") && i + 1 < argc) { O->out = argv[++i]; continue; }
        if (streq(argv[i], "-I") && i + 1 < argc) {
            if (O->ninc >= MAXINC) return cutoo("-I", MAXINC);
            O->inc[O->ninc++] = argv[++i];
            continue;
        }
        if (strncmp(argv[i], "-I", 2) == 0 && argv[i][2] != '\0') {
            if (O->ninc >= MAXINC) return cutoo("-I", MAXINC);
            O->inc[O->ninc++] = argv[i] + 2;
            continue;
        }
        if (streq(argv[i], "-D") && i + 1 < argc) {
            if (O->ndef >= MAXDEF) return cutoo("-D", MAXDEF);
            O->def[O->ndef++] = argv[++i];
            continue;
        }
        if (strncmp(argv[i], "-D", 2) == 0 && argv[i][2] != '\0') {
            if (O->ndef >= MAXDEF) return cutoo("-D", MAXDEF);
            O->def[O->ndef++] = argv[i] + 2;
            continue;
        }
        if (streq(argv[i], "--lang") && i + 1 < argc) {
            if (O->nfwd + 1 >= MAXFWD) return cutoo("--lang", MAXFWD);
            O->fwd[O->nfwd++] = argv[i];
            O->fwd[O->nfwd++] = argv[++i];
            continue;
        }
        if (cusm(argv[i]) != 0u) {
            O->smf = argv[i];
            O->sm  = cusm(argv[i]);
            continue;
        }
        if (cufull(argv[i])) {
            if (O->nfwd >= MAXFWD) return cutoo(argv[i], MAXFWD);
            O->fwd[O->nfwd++] = argv[i];
            continue;
        }
        if (argv[i][0] == '-') {
            fprintf(stderr, "kath cuda: unknown option %s\n", argv[i]);
            return 2;
        }
        if (O->file == NULL) O->file = argv[i];
    }
    return 0;
}

static int verb_cuda(int argc, char **argv)
{
    char cub[PATHN], ptx[PATHN], fat[PATHN], cpp[PATHN], obuf[PATHN];
    const char *file, *out;
    int  rc, nocub = 0;
    cuo_t O;

    memset(&O, 0, sizeof O);
    O.fb = 1;
    O.sm = 89u;
    rc = cuparse(argc, argv, &O);
    if (rc != 0) return rc;
    if (O.file == NULL) {
        fprintf(stderr, "usage: kath cuda <file.cu> [-c] [-fPIC] [-o out]"
                " [-I dir] [-D name[=val]] [--lang file]"
                " [--sm75|--sm80|--sm86|--sm89]"
                " [--ptx-fallback|--no-ptx-fallback]\n");
        return 2;
    }
    file = O.file;
    if (O.out == NULL) {
        repl_ext(obuf, sizeof obuf, file, O.obj ? "o" : "exe");
        O.out = obuf;
    }
    out = O.out;

    tmppath(cub, sizeof cub, "cuda", "cubin");
    tmppath(ptx, sizeof ptx, "cuda", "ptx");
    tmppath(fat, sizeof fat, "cuda", "fatbin");
    tmppath(cpp, sizeof cpp, "cuda", "cpp");

    rc = cuda1("--nvidia-cubin", file, cub, NULL, &O);
    if (rc != 0 && O.fb) { nocub = 1; rc = 0; }
    else if (rc != 0)
        fprintf(stderr, "kath cuda: %s: SASS refused this unit and "
                "--no-ptx-fallback is set, so this is a hard failure\n", file);
    if (rc == 0) rc = cuda1("--nvidia-ptx", file, ptx, NULL, &O);
    if (rc == 0 && nocub)
        fprintf(stderr, "kath cuda: ==== PTX FALLBACK ==== %s\n"
                "kath cuda: SASS refused a kernel here, see the refusals above; "
                "PTX carries this unit and no SASS is in its fatbin\n", file);
    if (rc == 0) rc = hg_fat(nocub ? NULL : cub, ptx, O.sm, fat);
    if (rc == 0) rc = cuda1("--cuda-host", file, cpp, fat, &O);
    if (rc == 0) {
        rc = O.obj ? cc_obj(cpp, out, &O, O.pic)
                   : hg_cc(cpp, out, O.inc, O.ninc, O.def, O.ndef);
        if (rc != 0) (void)be_fail(BC_E623, file, rc);
    }
    remove(cub); remove(ptx); remove(fat);
    if (rc == 0) { remove(cpp); printf("kath cuda: wrote %s\n", out); }
    return rc == 0 ? 0 : 1;
}

/* ---- dump and asm ---- */

enum { HEADN = 4096, BEMAX = 64 };

static const be_desc_t *whose(const char *verb, const char *path,
                              char *what, size_t cap)
{
    static unsigned char head[HEADN];
    FILE *f = fopen(path, "rb");
    size_t n;

    if (f == NULL) {
        fprintf(stderr, "kath %s: cannot open %s\n", verb, path);
        return NULL;
    }
    n = fread(head, 1, sizeof head, f);
    fclose(f);
    for (int i = 0; i < BEMAX && be_list[i] != NULL; i++) {
        const be_desc_t *b = be_list[i];
        if (b->sniff != NULL && b->sniff(head, n, what, cap)) return b;
    }
    fprintf(stderr, "kath %s: %s is not a file any backend here "
            "knows how to read\n", verb, path);
    return NULL;
}

static int verb_dump(int argc, char *argv[])
{
    char what[96];
    const be_desc_t *be;

    if (argc < 3 || argc > 4) {
        fprintf(stderr, "usage: kath dump <file> [kernel]\n");
        return 2;
    }
    be = whose("dump", argv[2], what, sizeof what);
    if (be == NULL) return 1;
    if (be->dump == NULL) {
        fprintf(stderr, "kath dump: %s is %s, and Booth cannot read those "
                "back yet\n", argv[2], what);
        return 1;
    }
    printf("// %s: %s\n", argv[2], what);
    return be->dump(argv[2], argc == 4 ? argv[3] : NULL) == 0 ? 0 : 1;
}

static int verb_asm(int argc, char *argv[])
{
    char what[96];
    const be_desc_t *be;

    if (argc != 5 || !streq(argv[3], "-o")) {
        fprintf(stderr, "usage: kath asm <file.s> -o <file>\n");
        return 2;
    }
    be = whose("asm", argv[2], what, sizeof what);
    if (be == NULL) return 1;
    if (be->asmb == NULL) {
        fprintf(stderr, "kath asm: %s is %s, and Booth cannot assemble "
                "those yet\n", argv[2], what);
        return 1;
    }
    return be->asmb(argv[2], argv[4]) == 0 ? 0 : 1;
}

int booth_is_verb(const char *s)
{
    return streq(s, "run") || streq(s, "build") || streq(s, "doctor")
        || streq(s, "cuda") || streq(s, "bench")
        || streq(s, "dump") || streq(s, "asm");
}

int booth_verb(int argc, char *argv[])
{
    if (streq(argv[1], "run"))    return verb_run(argc, argv);
    if (streq(argv[1], "build"))  return verb_build(argc, argv);
    if (streq(argv[1], "doctor")) return verb_doctor();
    if (streq(argv[1], "cuda"))   return verb_cuda(argc, argv);
    if (streq(argv[1], "bench"))  return verb_bench(argc, argv);
    if (streq(argv[1], "dump"))   return verb_dump(argc, argv);
    if (streq(argv[1], "asm"))    return verb_asm(argc, argv);
    return 2;
}
