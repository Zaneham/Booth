#include "encode.h"
#include "barracuda.h"
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

/* ---- Object Image ---- */

enum {
    DFILE = 8 << 20,
    DWRDS = DFILE / 4,
    DKERN = 1024
};

enum { S_NOTE = 7, S_NOBIT = 8, S_SYMS = 2, S_DYNS = 11 };
enum { Y_OBJ = 1, Y_FUNC = 2 };

typedef struct {
    uint32_t type, link;
    uint64_t addr, off, size;
} dsec_t;

typedef struct {
    const char *name;
    uint32_t    type, shndx;
    uint64_t    val, size;
} dsym_t;

typedef struct {
    const char *name;
    uint32_t    nlen;
    uint32_t    kd;
    uint32_t    code, size;
    uint64_t    va;
    uint8_t     al;
} dkrn_t;

typedef struct {
    minst_t  mi;
    uint32_t len;
    uint32_t tgt;
    uint16_t gbas;
    uint8_t  ok, bra, gad;
    char     lb[128];
} dins_t;

static struct {
    amd_module_t *A;
    uint8_t      f[DFILE];
    uint32_t     n;
    const char  *path;
    uint64_t     shoff;
    uint32_t     shnum;
    dsec_t       sym, str;
    uint32_t     nsym;
    dkrn_t       k[DKERN];
    uint32_t     nk;
    uint32_t     lab[DWRDS + 1];
    uint32_t     nlab;
    uint32_t     nraw, nhid;
    uint32_t     hw, tx;
} D;

static int derr(const char *what)
{
    fprintf(stderr, "kath dump: %s: %s\n", D.path, what);
    return 1;
}

static int inf(uint64_t off, uint64_t len)
{
    return off <= D.n && len <= D.n - off;
}

static uint64_t rdn(uint64_t off, uint32_t nb)
{
    uint64_t v = 0;
    if (nb > 8 || !inf(off, nb)) return 0;
    for (uint32_t i = 0; i < nb; i++) v |= (uint64_t)D.f[off + i] << (8 * i);
    return v;
}

static uint32_t rd32(uint64_t off) { return (uint32_t)rdn(off, 4); }

static int secat(uint32_t i, dsec_t *s)
{
    uint64_t o = D.shoff + (uint64_t)i * 64;
    memset(s, 0, sizeof *s);
    if (i >= D.shnum) return 0;
    s->type = rd32(o + 4);
    s->addr = rdn(o + 16, 8);
    s->off  = rdn(o + 24, 8);
    s->size = rdn(o + 32, 8);
    s->link = rd32(o + 40);
    return s->type != 0;
}

static int symat(uint32_t i, dsym_t *y)
{
    uint64_t o = D.sym.off + (uint64_t)i * 24;
    uint32_t nm;
    const char *s;

    memset(y, 0, sizeof *y);
    y->name = "";
    if (i >= D.nsym) return 0;
    nm = rd32(o);
    y->type  = (uint32_t)rdn(o + 4, 1) & 15u;
    y->shndx = (uint32_t)rdn(o + 6, 2);
    y->val   = rdn(o + 8, 8);
    y->size  = rdn(o + 16, 8);
    if (nm >= D.str.size) return 1;
    s = (const char *)&D.f[D.str.off + nm];
    if (memchr(s, 0, (size_t)(D.str.size - nm)) != NULL) y->name = s;
    return 1;
}

static int vaoff(uint32_t shndx, uint64_t va, uint64_t len, uint32_t *off)
{
    dsec_t s;
    if (!secat(shndx, &s) || s.type == S_NOBIT || va < s.addr) return 0;
    if (va - s.addr > s.size || len > s.size - (va - s.addr)) return 0;
    *off = (uint32_t)(s.off + (va - s.addr));
    return 1;
}

static uint32_t kdlen(const dsym_t *y)
{
    size_t n = strlen(y->name);
    if (n < 4 || n > 4096 || strcmp(y->name + n - 3, ".kd") != 0) return 0;
    return (uint32_t)n - 3;
}

static int fload(void)
{
    FILE *f = fopen(D.path, "rb");
    size_t n;
    int over;

    if (f == NULL) return derr("cannot open it");
    n = fread(D.f, 1, DFILE, f);
    over = n == DFILE && fgetc(f) != EOF;
    if (ferror(f)) { fclose(f); return derr("cannot read it"); }
    fclose(f);
    if (over) return derr("it is larger than the 8 MB this can hold");
    D.n = (uint32_t)n;
    return 0;
}

static int eload(void)
{
    dsec_t s;

    if (D.n < 64 || memcmp(D.f, "\177ELF\2\1", 6) != 0 || rdn(18, 2) != EM_AMDGPU)
        return derr("not a whole AMD code object");
    if (!amd_tgt(D.A, rd32(48)))
        return derr("it is for a chip Booth has no encodings for");
    D.shoff = rdn(40, 8);
    D.shnum = (uint32_t)rdn(60, 2);
    if (D.shnum == 0 || rdn(58, 2) != 64) return derr("it has no section table");
    if (!inf(D.shoff, (uint64_t)D.shnum * 64))
        return derr("cut short, the section table is past the end of the file");
    for (uint32_t i = 0; i < D.shnum; i++) {
        if (!secat(i, &s) || s.type == S_NOBIT) continue;
        if (!inf(s.off, s.size))
            return derr("damaged, a section runs past the end of the file");
        if (s.type == S_SYMS || (s.type == S_DYNS && D.sym.type == 0)) D.sym = s;
    }
    if (D.sym.type == 0) return derr("it has no symbol table");
    if (!secat(D.sym.link, &D.str) || D.str.type != 3)
        return derr("damaged, the symbol table has no names");
    D.nsym = (uint32_t)(D.sym.size / 24);
    return 0;
}

static int kfind(dkrn_t *k, const dsym_t *kd)
{
    int64_t  ent = (int64_t)rdn(k->kd + 16u, 8);
    uint64_t va  = kd->val + (uint64_t)ent;
    dsym_t y;

    for (uint32_t i = 0; i < D.nsym; i++) {
        if (!symat(i, &y) || y.type != Y_FUNC || y.val != va) continue;
        if (strlen(y.name) != k->nlen || memcmp(y.name, k->name, k->nlen) != 0)
            continue;
        if (y.size == 0 || y.size % 4 != 0) return 0;
        k->va   = va;
        k->size = (uint32_t)y.size;
        D.tx    = y.shndx;
        return vaoff(y.shndx, va, y.size, &k->code);
    }
    return 0;
}

static int kload(void)
{
    dsym_t y;

    for (uint32_t i = 0; i < D.nsym; i++) {
        dkrn_t *k = &D.k[D.nk];
        if (!symat(i, &y) || y.type != Y_OBJ || kdlen(&y) == 0) continue;
        if (D.nk >= DKERN - 1) return derr("it has more kernels than this can hold");
        memset(k, 0, sizeof *k);
        k->name = y.name;
        k->nlen = kdlen(&y);
        if (!vaoff(y.shndx, y.val, 64, &k->kd))
            return derr("damaged, a kernel descriptor is outside its section");
        if (!kfind(k, &y))
            return derr("damaged, a kernel descriptor does not lead to its code");
        D.nk++;
    }
    return 0;
}

/* ---- Operands ---- */

static int isg9(void) { return D.A->target <= AMD_TARGET_GFX942; }
static int isg10(void) { return !isg9() && D.A->target <= AMD_TARGET_GFX1030; }

static int32_t sext(uint32_t v, uint32_t nb)
{
    uint32_t top = 1u << (nb - 1);
    v &= (top << 1) - 1u;
    return (int32_t)(v ^ top) - (int32_t)top;
}

static int push(minst_t *mi, uint8_t kind, uint32_t reg, int32_t imm, uint8_t nreg)
{
    uint32_t at = (uint32_t)mi->num_defs + mi->num_uses;
    if (KA_CHK(at, MINST_MAX_OPS)) return 0;
    if (kind == MOP_SGPR && reg + (nreg > 1 ? nreg - 1u : 0u) >= AMD_MAX_SGPRS) return 0;
    if (kind == MOP_VGPR && reg + (nreg > 1 ? nreg - 1u : 0u) >= AMD_MAX_VGPRS) return 0;
    mi->operands[at].kind    = kind;
    mi->operands[at].nreg    = nreg;
    mi->operands[at].reg_num = (uint16_t)reg;
    mi->operands[at].imm     = imm;
    mi->num_uses++;
    return 1;
}

static int pshv(minst_t *mi, uint32_t reg) { return push(mi, MOP_VGPR, reg, 0, 0); }
static int pshs(minst_t *mi, uint32_t reg) { return push(mi, MOP_SGPR, reg, 0, 0); }
static int pshi(minst_t *mi, int32_t imm)  { return push(mi, MOP_IMM, 0, imm, 0); }
static int pshx(minst_t *mi, int32_t id)   { return push(mi, MOP_SPECIAL, 0, id, 0); }

static int pdef(minst_t *mi, int ok)
{
    mi->num_defs = mi->num_uses;
    mi->num_uses = 0;
    return ok;
}

static int psrc(minst_t *mi, uint32_t s, const uint32_t *lit, int vec)
{
    if (s >= 256) return vec && pshv(mi, s - 256);
    if (s < AMD_MAX_SGPRS) return pshs(mi, s);
    if (s >= 128 && s <= 192) return pshi(mi, (int32_t)s - 128);
    if (s >= 193 && s <= 208) return pshi(mi, 192 - (int32_t)s);
    if (s >= 240 && s <= 248)
        return amd_d64(mi->op) ? s < 248 && pshi(mi, (int32_t)amd_dfl[s - 240])
                               : amd_o32(mi->op) && pshi(mi, (int32_t)amd_flt[s - 240]);
    if (s == 106) return pshx(mi, AMD_SPEC_VCC);
    if (s == 126) return pshx(mi, AMD_SPEC_EXEC);
    if (s == 253) return pshx(mi, AMD_SPEC_SCC);
    if (s == (D.A->target >= AMD_TARGET_GFX1100 ? 125u : 124u)) return pshx(mi, AMD_SPEC_M0);
    if (s == 0xED) return pshx(mi, AMD_SPEC_PRIV_BASE);
    if (s == 255 && lit != NULL)
        return amd_inl(mi->op, (int32_t)*lit) == 255 && pshi(mi, (int32_t)*lit);
    return 0;
}

static int pdst(minst_t *mi, uint32_t s)
{
    if (s == 253 || s == 255 || (s >= 128 && s < 256) || s == 0xED) return 0;
    return psrc(mi, s, NULL, 0);
}

/* ---- Formats ---- */

static int gfmt(uint32_t w)
{
    static const uint8_t seg[4] = { AMD_FMT_FLAT, AMD_FMT_FLAT_SCR,
                                    AMD_FMT_FLAT_GBL, AMD_FMT_COUNT };
    uint32_t t = w >> 26;

    if (w >> 31 == 0) {
        if (w >> 25 == 0x3F) return AMD_FMT_VOP1;
        return w >> 25 == 0x3E ? AMD_FMT_VOPC : AMD_FMT_VOP2;
    }
    if (w >> 30 == 2) {
        if (w >> 23 == 0x17D) return AMD_FMT_SOP1;
        if (w >> 23 == 0x17E) return AMD_FMT_SOPC;
        if (w >> 23 == 0x17F) return AMD_FMT_SOPP;
        return w >> 28 == 0xB ? AMD_FMT_SOPK : AMD_FMT_SOP2;
    }
    if (isg9() && w >> 23 == 0x1A7) return AMD_FMT_VOP3P_MAI;
    if (t == (isg9() ? 0x34u : 0x35u)) return AMD_FMT_VOP3;
    if (t == (isg9() ? 0x30u : 0x3Du)) return AMD_FMT_SMEM;
    if (t == 0x36) return AMD_FMT_DS;
    if (D.A->target >= AMD_TARGET_GFX1200)
        return w >> 24 >= 0xEC && w >> 24 <= 0xEE ? seg[(w >> 24) - 0xEC]
                                                  : AMD_FMT_COUNT;
    if (t != 0x37) return AMD_FMT_COUNT;
    return seg[(w >> (D.A->target == AMD_TARGET_GFX1100 ? 16 : 14)) & 3u];
}

static uint32_t extra(uint32_t s, int vec)
{
    if (s == 255) return 1;
    if (!vec) return 0;
    return s == 249 || s == 250 || (!isg9() && (s == 233 || s == 234)) ? 1 : 0;
}

static uint32_t glen(int fmt, uint32_t w, uint32_t w1)
{
    if (fmt == AMD_FMT_VOP3 && !isg9())
        return (w1 & 0x1FF) == 255 || ((w1 >> 9) & 0x1FF) == 255
            || ((w1 >> 18) & 0x1FF) == 255 ? 3 : 2;
    if (w >> 30 == 3)
        return D.A->target >= AMD_TARGET_GFX1200 && w >> 26 == 0x3B ? 3 : 2;
    if (fmt == AMD_FMT_SOPP || fmt == AMD_FMT_SOPK) return 1;
    if (w >> 31 == 0) return 1 + extra(w & 0x1FF, 1);
    if (extra(w & 0xFF, 0)) return 2;
    return fmt == AMD_FMT_SOP1 ? 1 : 1 + extra((w >> 8) & 0xFF, 0);
}

static uint16_t gop(int fmt, uint32_t hw)
{
    D.hw = hw;
    for (uint16_t i = 0; i < AMD_OP_COUNT; i++) {
        const amd_enc_entry_t *e = amd_enc_ent(D.A, i);
        if (e->fmt != fmt || e->mnemonic == NULL) continue;
        if (fmt == AMD_FMT_VOP3P_MAI) {
            if (amd_mfop(amd_mfsh(i), (int)D.A->target) == hw) return i;
        } else if (e->hw_opcode == hw) {
            return i;
        }
    }
    return AMD_OP_COUNT;
}

static int dsop(int fmt, const uint32_t *w, minst_t *mi)
{
    int ok = 1;

    if (fmt == AMD_FMT_SOP2) {
        mi->op = gop(fmt, (w[0] >> 23) & 0x7F);
        ok = pdef(mi, pdst(mi, (w[0] >> 16) & 0x7F));
    } else if (fmt == AMD_FMT_SOPC) {
        mi->op = gop(fmt, (w[0] >> 16) & 0x7F);
    } else {
        mi->op = gop(fmt, (w[0] >> 8) & 0xFF);
        if (mi->op == AMD_S_GETPC_B64)
            return (w[0] & 0xFF) == 0
                && pdef(mi, push(mi, MOP_SGPR, (w[0] >> 16) & 0x7F, 0, 2));
        if (mi->op != AMD_S_SETPC_B64 && mi->op != AMD_S_BARRIER_SIGNAL)
            ok = pdef(mi, pdst(mi, (w[0] >> 16) & 0x7F));
        else ok = ((w[0] >> 16) & 0x7F) == 0;
        return ok && psrc(mi, w[0] & 0xFF, &w[1], 0);
    }
    return ok && psrc(mi, w[0] & 0xFF, &w[1], 0)
              && psrc(mi, (w[0] >> 8) & 0xFF, &w[1], 0);
}

static int dwait(uint32_t s, minst_t *mi)
{
    uint32_t vm, lg, ex, top = 63, res;

    if (D.A->target >= AMD_TARGET_GFX1100) {
        vm = s >> 10; lg = (s >> 4) & 63; ex = s & 7; res = s & 8;
    } else {
        vm = (s & 15) | ((s >> 14) << 4);
        ex = (s >> 4) & 7;
        lg = (s >> 8) & 63;
        res = s & 0x80;
        if (isg9()) top = 15;
    }
    if (res != 0 || ex != 7 || (vm != 0 && vm != 63) || (lg != 0 && lg != top)) return 0;
    if (vm != 0 && lg != 0) return 0;
    if (vm == 0) mi->flags |= AMD_WAIT_VMCNT0;
    if (lg == 0) mi->flags |= AMD_WAIT_LGKMCNT0;
    return 1;
}

static int dsopp(const uint32_t *w, minst_t *mi, dins_t *d)
{
    uint32_t s = w[0] & 0xFFFF;

    mi->op = gop(AMD_FMT_SOPP, (w[0] >> 16) & 0x7F);
    if (mi->op >= AMD_OP_COUNT) return pshi(mi, (int32_t)s);
    if (mi->op >= AMD_S_BRANCH && mi->op <= AMD_S_CBRANCH_EXECNZ) {
        d->bra = 1;
        d->tgt = (uint32_t)(4 + sext(s, 16) * 4);
        return push(mi, MOP_LABEL, 0, 0, 0);
    }
    if (mi->op == AMD_S_WAITCNT) return dwait(s, mi) || pshi(mi, (int32_t)s);
    if (mi->op >= AMD_S_WAIT_LOADCNT && mi->op <= AMD_S_WAIT_KMCNT) {
        mi->flags = (uint16_t)s;
        return 1;
    }
    if (s == 0 && mi->op != AMD_S_TRAP && mi->op != AMD_S_NOP) return 1;
    return pshi(mi, (int32_t)s);
}

static int dsmem(const uint32_t *w, minst_t *mi)
{
    uint32_t dst = (w[0] >> 6) & 0x7F, cnt, hw, bad;
    int32_t  off;

    if (isg9()) {
        hw  = (w[0] >> 18) & 0xFF;
        bad = (w[0] & 0x3E000u) ^ 0x20000u;
        bad |= w[1] & ~0x1FFFFFu;
        off = sext(w[1], 21);
    } else if (D.A->target >= AMD_TARGET_GFX1200) {
        hw  = (w[0] >> 13) & 0x3F;
        bad = (w[0] & 0x03F80000u) | ((w[1] >> 24) ^ 0xF8u);
        off = sext(w[1], 24);
    } else {
        hw  = (w[0] >> 18) & 0xFF;
        bad = w[0] & 0x3E000u;
        bad |= (w[1] >> 21) ^ (isg10() ? 0x7D0u : 0x7C0u);
        off = sext(w[1], 21);
    }
    mi->op = gop(AMD_FMT_SMEM, hw);
    cnt = mi->op == AMD_S_LOAD_DWORDX4 ? 4 : mi->op == AMD_S_LOAD_DWORDX2 ? 2 : 1;
    return bad == 0 && dst + cnt <= AMD_MAX_SGPRS && pdef(mi, pshs(mi, dst))
        && pshs(mi, (w[0] & 0x3F) * 2) && pshi(mi, off);
}

static int dvop(int fmt, const uint32_t *w, minst_t *mi)
{
    uint32_t dst = (w[0] >> 17) & 0xFF, s0 = w[0] & 0x1FF, s1 = (w[0] >> 9) & 0xFF;

    if (fmt == AMD_FMT_VOPC) {
        mi->op = gop(fmt, dst);
        return psrc(mi, s0, &w[1], 1) && pshv(mi, s1);
    }
    if (fmt == AMD_FMT_VOP1) {
        mi->op = gop(fmt, s1);
        return pdef(mi, mi->op == AMD_V_READFIRSTLANE_B32 ? pshs(mi, dst)
                                                          : pshv(mi, dst))
            && psrc(mi, s0, &w[1], 1);
    }
    mi->op = gop(fmt, (w[0] >> 25) & 0x3F);
    return pdef(mi, pshv(mi, dst)) && psrc(mi, s0, &w[1], 1) && pshv(mi, s1)
        && (mi->op != AMD_V_CNDMASK_B32 || pshx(mi, AMD_SPEC_VCC));
}

static int dvop3(const uint32_t *w, minst_t *mi)
{
    uint32_t s2 = (w[1] >> 18) & 0x1FF;
    const uint32_t *lit = isg9() ? NULL : &w[2];
    uint32_t hw = (w[0] >> 16) & 0x3FF;
    int two;

    mi->op = gop(AMD_FMT_VOP3, hw);
    if (mi->op == AMD_OP_COUNT && hw >= 0x100 && hw < 0x140) {
        mi->op = gop(AMD_FMT_VOP2, hw - 0x100);
        D.hw = hw;
        if (!amd_fmod(mi->op) || ((w[0] & 0x700u) == 0 && w[1] >> 29 == 0 && (w[1] & 0x20000u) != 0))
            mi->op = AMD_OP_COUNT;
    }
    two = mi->op == AMD_V_MUL_LO_U32 || mi->op == AMD_V_MUL_HI_U32
       || mi->op == AMD_V_BCNT_U32_B32 || mi->op == AMD_V_MBCNT_LO_U32_B32
       || mi->op == AMD_V_MBCNT_HI_U32_B32
       || (mi->op >= AMD_V_ADD_F64 && mi->op <= AMD_V_LDEXP_F64);
    if (amd_dscl(mi->op)) {
        if ((w[0] & 0x8000u) != 0 || ((w[1] >> 27) & 3u) != 0) return 0;
        mi->flags = (uint16_t)((w[1] >> 29) * AMD_FLAG_NEG0);
        return pshv(mi, w[0] & 0xFF) && pdef(mi, pdst(mi, (w[0] >> 8) & 0x7F))
            && psrc(mi, w[1] & 0x1FF, lit, 1) && psrc(mi, (w[1] >> 9) & 0x1FF, lit, 1)
            && psrc(mi, s2, lit, 1);
    }
    if (amd_fmod(mi->op)) {
        if ((w[0] & 0xF800u) != 0 || ((w[1] >> 27) & 3u) != 0) return 0;
        mi->flags = (uint16_t)((w[1] >> 29) * AMD_FLAG_NEG0 + ((w[0] >> 8) & 7u) * AMD_FLAG_ABS0);
        if (two && (mi->flags & (AMD_FLAG_NEG0 * 4u | AMD_FLAG_ABS0 * 4u)) != 0) return 0;
        if (mi->op == AMD_V_LDEXP_F64 && (mi->flags & (AMD_FLAG_NEG0 * 2u | AMD_FLAG_ABS0 * 2u)) != 0) return 0;
        if (amd_enc_ent(D.A, mi->op)->fmt == AMD_FMT_VOP2) mi->flags |= AMD_FLAG_E64;
    } else if ((w[0] & 0xFF00u) != 0 || w[1] >> 27 != 0) {
        return 0;
    }
    return pdef(mi, pshv(mi, w[0] & 0xFF)) && psrc(mi, w[1] & 0x1FF, lit, 1)
        && psrc(mi, (w[1] >> 9) & 0x1FF, lit, 1)
        && (two ? s2 == 0 : psrc(mi, s2, lit, 1));
}

static int dmai(const uint32_t *w, minst_t *mi)
{
    const amd_mfma_t *sh;

    mi->op = gop(AMD_FMT_VOP3P_MAI, (w[0] >> 16) & 0x7F);
    sh = amd_mfsh(mi->op);
    if ((w[0] & 0xFF00u) != 0 || w[1] >> 27 != 0) return 0;
    if (sh == NULL)
        return pdef(mi, pshv(mi, w[0] & 0xFF)) && psrc(mi, w[1] & 0x1FF, NULL, 1)
            && psrc(mi, (w[1] >> 9) & 0x1FF, NULL, 1)
            && psrc(mi, (w[1] >> 18) & 0x1FF, NULL, 1);
    if (!pdef(mi, push(mi, MOP_VGPR, w[0] & 0xFF, 0, sh->wd))) return 0;
    for (uint32_t i = 0; i < 3; i++) {
        uint32_t s = (w[1] >> (9 * i)) & 0x1FF;
        uint8_t  n = i == 0 ? sh->wa : i == 1 ? sh->wb : sh->wd;
        if (s >= 256 ? !push(mi, MOP_VGPR, s - 256, 0, n) : !psrc(mi, s, NULL, 1))
            return 0;
    }
    return 1;
}

static int dds(const uint32_t *w, minst_t *mi)
{
    uint32_t hw   = (w[0] >> (isg9() ? 17 : 18)) & 0xFF;
    uint32_t bad  = w[0] & (isg9() ? 0x02010000u : 0x00030000u);
    uint32_t dst  = w[1] >> 24, data = (w[1] >> 8) & 0xFF;
    int32_t  off  = (int32_t)(w[0] & 0xFFFF);
    int one, wr;

    mi->op = gop(AMD_FMT_DS, hw);
    one = mi->op == AMD_DS_READ_B32 || mi->op == AMD_DS_SWIZZLE_B32
       || (mi->op >= AMD_DS_READ_U8 && mi->op <= AMD_DS_READ_I16);
    wr = mi->op == AMD_DS_WRITE_B32 || mi->op == AMD_DS_WRITE_B8 || mi->op == AMD_DS_WRITE_B16;
    if (bad != 0 || (w[1] & 0xFF0000u) != 0) return 0;
    if (wr ? dst != 0 : !pdef(mi, pshv(mi, dst))) return 0;
    if (!pshv(mi, w[1] & 0xFF)) return 0;
    if (one ? data != 0 : !pshv(mi, data)) return 0;
    return (!one && off == 0) || pshi(mi, off);
}

typedef struct {
    uint32_t hw, dst, sadr, data, addr, bad;
    int32_t  off;
    int      glc, sve, none;
} dflt_t;

static void fbits(int fmt, const uint32_t *w, dflt_t *x)
{
    int scr = fmt == AMD_FMT_FLAT_SCR;

    memset(x, 0, sizeof *x);
    if (D.A->target >= AMD_TARGET_GFX1200) {
        x->hw   = (w[0] >> 14) & 0xFF;
        x->bad  = (w[0] & 0x00C03F80u) | (w[1] & 0x806DFF00u);
        x->sadr = w[0] & 0x7F;
        x->dst  = w[1] & 0xFF;
        x->data = (w[1] >> 23) & 0xFF;
        x->addr = w[2] & 0xFF;
        x->off  = sext(w[2] >> 8, 24);
        x->glc  = (w[1] >> 20) & 1;
        x->sve  = (w[1] >> 17) & 1;
        x->none = x->sadr == 0x7C;
        return;
    }
    x->hw   = (w[0] >> 18) & 0x7F;
    x->off  = sext(w[0], 13);
    x->glc  = (w[0] >> 16) & 1;
    x->bad  = w[0] & 0x02022000u;
    x->dst  = w[1] >> 24;
    x->sadr = (w[1] >> 16) & 0xFF;
    x->data = (w[1] >> 8) & 0xFF;
    x->addr = w[1] & 0xFF;
    if (D.A->target == AMD_TARGET_GFX1100) {
        x->hw   = (w[0] >> 18) & 0xFF;
        x->glc  = (w[0] >> 14) & 1;
        x->bad  = w[0] & 0xA000u;
        x->sve  = scr && x->sadr >= 0x80;
        if (scr) x->sadr &= 0x7F;
        x->none = x->sadr == 0x7C;
    } else if (isg10()) {
        x->bad |= w[0] & 0x1000u;
        x->off  = sext(w[0], 12);
        x->none = x->sadr == 0x7D;
    } else {
        x->none = fmt == AMD_FMT_FLAT ? x->sadr == 0 : x->sadr == 0x7F;
        if (D.A->target == AMD_TARGET_GFX942 && scr && (w[0] & 0x2000u) != 0) {
            x->sve = 1;
            x->bad &= ~0x2000u;
        }
    }
}

static int scrva(const dflt_t *x, int *va)
{
    *va = x->sve;
    if (D.A->target == AMD_TARGET_GFX90A || isg10())
        *va = x->none;
    return *va || x->addr == 0;
}

static int dflat(int fmt, const uint32_t *w, minst_t *mi)
{
    dflt_t x;
    int va = 1, atom, stor;

    fbits(fmt, w, &x);
    mi->op = gop(fmt, x.hw);
    atom = mi->op >= AMD_GLOBAL_ATOMIC_ADD && mi->op <= AMD_GLOBAL_ATOMIC_CMPSWAP;
    stor = mi->op == AMD_GLOBAL_STORE_DWORD || mi->op == AMD_GLOBAL_STORE_DWORDX2
        || mi->op == AMD_SCRATCH_STORE_DWORD || mi->op == AMD_FLAT_STORE_DWORD
            || mi->op == AMD_GLOBAL_STORE_BYTE || mi->op == AMD_GLOBAL_STORE_SHORT
            || mi->op == AMD_SCRATCH_STORE_BYTE || mi->op == AMD_SCRATCH_STORE_SHORT;
    if (x.bad != 0 || (fmt != AMD_FMT_FLAT_SCR && x.sve)) return 0;
    if (fmt == AMD_FMT_FLAT_SCR && !scrva(&x, &va)) return 0;
    if (x.glc) mi->flags |= AMD_FLAG_GLC;
    if (mi->op >= AMD_OP_COUNT)
        return pdef(mi, pshv(mi, x.dst))
            && push(mi, va ? MOP_VGPR : MOP_NONE, x.addr, 0, 0) && pshv(mi, x.data)
            && push(mi, x.none ? MOP_NONE : MOP_SGPR, x.sadr, 0, 0) && pshi(mi, x.off);
    if (stor || (atom && !x.glc)) {
        if (x.dst != 0) return 0;
    } else if (!pdef(mi, pshv(mi, x.dst))) {
        return 0;
    }
    if (va && !pshv(mi, x.addr)) return 0;
    if (stor || atom ? !pshv(mi, x.data) : x.data != 0) return 0;
    if (!x.none && !pshs(mi, x.sadr)) return 0;
    return pshi(mi, x.off);
}

/* ---- Decoder ---- */

static int gsym(uint64_t va, dins_t *d)
{
    uint32_t slot = 0;
    dsym_t y;

    for (uint32_t i = 0; i < D.nsym; i++) {
        if (!symat(i, &y) || y.type != Y_OBJ || kdlen(&y) != 0) continue;
        if (y.val == va) return glname(slot, y.name, d->lb, (int)sizeof d->lb) == 0;
        slot++;
    }
    for (uint32_t i = 0; i < D.nsym; i++) {
        if (!symat(i, &y) || y.type != Y_FUNC || y.val != va || y.name[0] == '\0') continue;
        int w = snprintf(d->lb, sizeof d->lb, "%s", y.name);
        return w > 0 && (size_t)w < sizeof d->lb;
    }
    return 0;
}

static void dgadr(const dkrn_t *k, uint32_t off, dins_t *d)
{
    uint32_t b = d->mi.operands[0].reg_num, at = k->code + off + 4;
    uint32_t add = (uint32_t)amd_enc_ent(D.A, AMD_S_ADD_U32)->hw_opcode;
    uint32_t adc = (uint32_t)amd_enc_ent(D.A, AMD_S_ADDC_U32)->hw_opcode;
    uint64_t rel;

    if (k->size - off < 20) return;
    if (rd32(at) != ((2u << 30) | (add << 23) | (b << 16) | (255u << 8) | b)) return;
    if (rd32(at + 8) != ((2u << 30) | (adc << 23) | ((b + 1) << 16) | (255u << 8)
                         | (b + 1))) return;
    rel = rd32(at + 4) | ((uint64_t)rd32(at + 12) << 32);
    if (!gsym(k->va + off + 4 + rel, d)) return;
    d->gad  = 1;
    d->gbas = (uint16_t)b;
    d->len  = 20;
}

static int dsame(const uint32_t *w, dins_t *d)
{
    amd_module_t *A = D.A;
    uint32_t n;

    A->code_len = 0;
    A->enc_err = 0;
    n = enc_one(A, &d->mi);
    return A->enc_err == 0 && n == d->len && memcmp(A->code, w, n) == 0;
}

static int dgood(const minst_t *mi, uint32_t fmt)
{
    uint32_t n = (uint32_t)mi->num_defs + mi->num_uses;
    int flat = fmt == AMD_FMT_FLAT || fmt == AMD_FMT_FLAT_GBL || fmt == AMD_FMT_FLAT_SCR;
    const amd_mfma_t *sh = mi->op < AMD_OP_COUNT ? amd_mfsh(mi->op) : NULL;

    if (mi->op == AMD_S_BARRIER && n > 0) return 0;
    for (uint32_t i = 0; i < n && i < MINST_MAX_OPS; i++) {
        const moperand_t *o = &mi->operands[i];
        uint32_t w = amd_opw(D.A, mi, i);
        if (fmt == AMD_FMT_FLAT && o->kind == MOP_IMM && o->imm < 0) return 0;
        if (o->kind == MOP_IMM && w == 1 && amd_d64(mi->op) && amd_inl(mi->op, o->imm) - 240u < 8u) return 0;
        if (o->kind == MOP_VGPR && w == 2 && amd_d64(mi->op) && isg9() && o->reg_num % 2 != 0) return 0;
        if (mi->op == AMD_INSN || (o->kind != MOP_SGPR && o->kind != MOP_VGPR)) continue;
        if (fmt == AMD_FMT_FLAT && o->kind == MOP_SGPR) return 0;
        if (sh == NULL && flat && o->kind == MOP_VGPR) w = o->nreg ? o->nreg : 1u;
        else if (flat) w = fmt == AMD_FMT_FLAT_GBL ? 2 : 1;
        if (sh != NULL) w = i == 1 ? sh->wa : i == 2 ? sh->wb : sh->wd;
        if (sh != NULL && w != (o->nreg ? o->nreg : 1u)) return 0;
        if (o->reg_num + w > (o->kind == MOP_SGPR ? AMD_MAX_SGPRS : AMD_MAX_VGPRS)) return 0;
        if (o->kind == MOP_SGPR && w > 1 && o->reg_num % (w > 2 ? 4 : 2) != 0) return 0;
    }
    return 1;
}

static void ddec(const dkrn_t *k, uint32_t off, dins_t *d)
{
    uint32_t w[3], left = k->size - off, fmt, nw;

    memset(d, 0, sizeof *d);
    for (uint32_t i = 0; i < 3; i++)
        w[i] = left >= 4 * (i + 1) ? rd32(k->code + off + 4 * i) : 0;
    fmt = (uint32_t)gfmt(w[0]);
    nw  = glen((int)fmt, w[0], w[1]);
    d->len = left < nw * 4 ? left : nw * 4;
    if (left < nw * 4) return;

    if (fmt == AMD_FMT_SOP1 || fmt == AMD_FMT_SOP2 || fmt == AMD_FMT_SOPC)
        d->ok = (uint8_t)dsop((int)fmt, w, &d->mi);
    else if (fmt == AMD_FMT_SOPP)
        d->ok = (uint8_t)dsopp(w, &d->mi, d);
    else if (fmt == AMD_FMT_SMEM)
        d->ok = (uint8_t)dsmem(w, &d->mi);
    else if (fmt == AMD_FMT_VOP1 || fmt == AMD_FMT_VOP2 || fmt == AMD_FMT_VOPC)
        d->ok = (uint8_t)dvop((int)fmt, w, &d->mi);
    else if (fmt == AMD_FMT_VOP3)
        d->ok = (uint8_t)dvop3(w, &d->mi);
    else if (fmt == AMD_FMT_VOP3P_MAI)
        d->ok = (uint8_t)dmai(w, &d->mi);
    else if (fmt == AMD_FMT_DS)
        d->ok = (uint8_t)dds(w, &d->mi);
    else if (fmt == AMD_FMT_FLAT || fmt == AMD_FMT_FLAT_SCR || fmt == AMD_FMT_FLAT_GBL)
        d->ok = (uint8_t)dflat((int)fmt, w, &d->mi);
    else if (fmt == AMD_FMT_SOPK) {
        d->mi.op = gop((int)fmt, (w[0] >> 23) & 0x1F);
        d->ok = (uint8_t)(pdef(&d->mi, pdst(&d->mi, (w[0] >> 16) & 0x7F))
                          && pshi(&d->mi, sext(w[0], 16)));
    }

    if (d->ok && d->mi.op >= AMD_OP_COUNT) {
        d->mi.op = AMD_INSN;
        d->mi.operands[MINST_MAX_OPS - 1].nreg    = (uint8_t)fmt;
        d->mi.operands[MINST_MAX_OPS - 1].reg_num = (uint16_t)D.hw;
    }
    if (d->ok && !d->bra && (!dgood(&d->mi, fmt) || !dsame(w, d))) d->ok = 0;
    if (d->ok && d->mi.op == AMD_S_GETPC_B64) dgadr(k, off, d);
    if (d->bra) d->tgt += off;
}

/* ---- Code ---- */

enum { L_WANT = 1, L_HEAD = 2, L_BOTH = 3 };

static void marks(const dkrn_t *k)
{
    dins_t d;

    memset(D.lab, 0, (k->size / 4 + 1) * sizeof D.lab[0]);
    for (uint32_t o = 0; o < k->size; o += d.len) {
        ddec(k, o, &d);
        D.lab[o / 4] |= L_HEAD;
        if (d.ok && d.bra && d.tgt <= k->size) D.lab[d.tgt / 4] |= L_WANT;
    }
    D.lab[k->size / 4] |= L_HEAD;
    for (uint32_t i = 0; i <= k->size / 4; i++)
        if (D.lab[i] == L_BOTH) D.lab[i] |= D.nlab++ << 2;
}

static void plab(uint32_t o)
{
    if ((D.lab[o / 4] & L_BOTH) == L_BOTH)
        printf(".LBB%u:\n", (unsigned)(D.lab[o / 4] >> 2));
}

static void pins(const dkrn_t *k, uint32_t o, dins_t *d)
{
    if (d->ok && d->bra) {
        if (d->tgt > k->size || (D.lab[d->tgt / 4] & L_BOTH) != L_BOTH) d->ok = 0;
        else d->mi.operands[0].imm = (int32_t)(D.lab[d->tgt / 4] >> 2);
    }
    if (!d->ok) {
        for (uint32_t i = 0; i < d->len; i += 4)
            printf("    .long 0x%08x\n", (unsigned)rd32(k->code + o + i));
        D.nraw++;
        return;
    }
    D.A->asm_len = 0;
    if (d->gad) gadput(D.A, d->gbas, d->lb);
    else print_minst(D.A, &d->mi);
    fwrite(D.A->asm_buf, 1, D.A->asm_len, stdout);
}

static void pcode(const dkrn_t *k)
{
    dins_t d;

    marks(k);
    printf("\n    .globl %.*s\n", (int)k->nlen, k->name);
    printf("    .p2align %u\n", (unsigned)k->al);
    printf("    .type %.*s,@function\n%.*s:\n", (int)k->nlen, k->name,
           (int)k->nlen, k->name);
    for (uint32_t o = 0; o < k->size; o += d.len) {
        ddec(k, o, &d);
        plab(o);
        pins(k, o, &d);
    }
    plab(k->size);
}

/* ---- Notes ---- */

enum { M_BAD, M_UINT, M_INT, M_BOOL, M_NIL, M_STR, M_RAW, M_ARR, M_MAP };

typedef struct {
    uint64_t v;
    uint32_t s;
    uint8_t  k;
} mval_t;

static uint64_t mbe(uint32_t *p, uint32_t e, uint32_t nb, int *ok)
{
    uint64_t v = 0;
    if (nb > e - *p) { *ok = 0; return 0; }
    for (uint32_t i = 0; i < nb; i++) v = (v << 8) | D.f[*p + i];
    *p += nb;
    return v;
}

static int mget(uint32_t *p, uint32_t e, mval_t *m)
{
    int ok = 1;
    uint32_t c;

    memset(m, 0, sizeof *m);
    if (*p >= e) return 0;
    c = D.f[(*p)++];
    if (c < 0x80)       { m->k = M_UINT; m->v = c; }
    else if (c < 0x90)  { m->k = M_MAP;  m->v = c & 15; }
    else if (c < 0xA0)  { m->k = M_ARR;  m->v = c & 15; }
    else if (c < 0xC0)  { m->k = M_STR;  m->v = c & 31; }
    else if (c >= 0xE0) { m->k = M_INT;  m->v = (uint64_t)(int64_t)((int)c - 256); }
    else if (c == 0xC0) { m->k = M_NIL; }
    else if (c == 0xC2 || c == 0xC3) { m->k = M_BOOL; m->v = c & 1; }
    else if (c >= 0xC4 && c <= 0xC6) { m->k = M_RAW; m->v = mbe(p, e, 1u << (c - 0xC4), &ok); }
    else if (c >= 0xCC && c <= 0xCF) { m->k = M_UINT; m->v = mbe(p, e, 1u << (c - 0xCC), &ok); }
    else if (c >= 0xD0 && c <= 0xD3) {
        uint32_t nb = 1u << (c - 0xD0);
        m->k = M_INT;
        m->v = mbe(p, e, nb, &ok);
        if (nb < 8 && (m->v >> (8 * nb - 1)) & 1) m->v |= ~(uint64_t)0 << (8 * nb);
    }
    else if (c >= 0xD9 && c <= 0xDB) { m->k = M_STR; m->v = mbe(p, e, 1u << (c - 0xD9), &ok); }
    else if (c == 0xDC || c == 0xDD) { m->k = M_ARR; m->v = mbe(p, e, 2u << (c - 0xDC), &ok); }
    else if (c == 0xDE || c == 0xDF) { m->k = M_MAP; m->v = mbe(p, e, 2u << (c - 0xDE), &ok); }
    if (!ok || m->k == M_BAD) return 0;
    if (m->k == M_STR || m->k == M_RAW) {
        if (m->v > e - *p) return 0;
        m->s = *p;
        *p += (uint32_t)m->v;
    }
    return m->k < M_ARR || m->v <= e - *p;
}

static int mskip(uint32_t *p, uint32_t e)
{
    uint64_t need = 1;
    mval_t m;

    KA_GUARD(g, DFILE);
    while (need > 0 && g--) {
        if (!mget(p, e, &m)) return 0;
        need--;
        if (m.k >= M_ARR) need += m.k == M_MAP ? 2 * m.v : m.v;
    }
    return need == 0;
}

static int mstr(const mval_t *m, const char *s, uint32_t n)
{
    return m->k == M_STR && m->v == n && memcmp(&D.f[m->s], s, n) == 0;
}

static int mfind(uint32_t p, uint32_t e, const char *key, uint32_t *at)
{
    mval_t top, m;

    if (!mget(&p, e, &top) || top.k != M_MAP) return 0;
    for (uint64_t i = 0; i < top.v; i++) {
        if (!mget(&p, e, &m) || m.k >= M_ARR) return 0;
        *at = p;
        if (mstr(&m, key, (uint32_t)strlen(key))) return 1;
        if (!mskip(&p, e)) return 0;
    }
    return 0;
}

static void nhide(const mval_t *m)
{
    int n = m->k == M_STR && m->v < 64 ? (int)m->v : 0;

    if (n > 0 && amd_nmok((const char *)&D.f[m->s], (uint32_t)n))
        printf("    ; the note's %.*s has no directive\n", n, (const char *)&D.f[m->s]);
    else
        printf("    ; the note has an entry with no directive\n");
    D.nhid++;
}

static int nkey(const mval_t *m, const char *const *l)
{
    for (int i = 0; l[i] != NULL; i++)
        if (mstr(m, l[i], (uint32_t)strlen(l[i]))) return i;
    return -1;
}

static int narg(uint32_t *p, uint32_t e, mfunc_t *F)
{
    static const char *const keys[] = {
        ".offset", ".size", ".value_kind", ".address_space", NULL
    };
    amd_module_t *A = D.A;
    amd_karg_t *a = &A->kargs[A->nkarg];
    mval_t map, m, v;

    if (A->nkarg >= AMD_MAX_KARG || !mget(p, e, &map) || map.k != M_MAP) return 0;
    memset(a, 0, sizeof *a);
    for (uint64_t i = 0; i < map.v; i++) {
        uint32_t at;
        int k;
        if (!mget(p, e, &m)) return 0;
        k = nkey(&m, keys);
        at = *p;
        if (!mskip(p, e)) return 0;
        if (k < 0) { nhide(&m); continue; }
        if (!mget(&at, e, &v) || (k < 2 ? v.k != M_UINT || v.v > 0xFFFFFFFFu : v.k != M_STR)) return 0;
        if (k == 0) a->off = (uint32_t)v.v;
        else if (k == 1) a->size = (uint32_t)v.v;
        else if (k == 2) a->kind = amd_pick(amd_kinds, (const char *)&D.f[v.s], (uint32_t)v.v);
        else if ((a->space = amd_pick(amd_spcs, (const char *)&D.f[v.s], (uint32_t)v.v)) == NULL)
            return 0;
    }
    if (a->kind == NULL) return 0;
    A->nkarg++;
    F->nkarg++;
    return 1;
}

static int nval(uint32_t p, uint32_t e, const mval_t *key, int k, mfunc_t *F)
{
    const amd_kernel_descriptor_t *kd = &D.A->kds[0];
    uint32_t want[] = {
        0, 0, kd->kernarg_size, 8, kd->group_segment_fixed_size,
        kd->private_segment_fixed_size, F->wavefront_size, 0, 0, 0,
        (kd->kernel_code_properties >> 11) & 1u
    };
    mval_t v;

    if (!mget(&p, e, &v)) return 0;
    if (k < 2) return v.k == M_STR;
    if (k == 14) {
        if (v.k != M_ARR) return 0;
        for (uint64_t i = 0; i < v.v; i++)
            if (!narg(&p, e, F)) return 0;
        return 1;
    }
    if (v.k != M_UINT && v.k != M_BOOL) return 0;
    if (k == 11) F->num_sgprs = v.v > 0xFFFF ? 0 : (uint16_t)v.v;
    else if (k == 12) F->num_vgprs = v.v > 0xFFFF ? 0 : (uint16_t)v.v;
    else if (k == 13) F->launch_bounds_max = (uint32_t)v.v;
    else if (v.v != want[k]) nhide(key);
    return 1;
}

static int nkern(uint32_t at, uint32_t e, mfunc_t *F)
{
    static const char *const keys[] = {
        ".name", ".symbol", ".kernarg_segment_size", ".kernarg_segment_align",
        ".group_segment_fixed_size", ".private_segment_fixed_size", ".wavefront_size",
        ".agpr_count", ".sgpr_spill_count", ".vgpr_spill_count", ".uses_dynamic_stack",
        ".sgpr_count", ".vgpr_count", ".max_flat_workgroup_size", ".args", NULL
    };
    mval_t map, m;

    if (!mget(&at, e, &map) || map.k != M_MAP) return 0;
    for (uint64_t i = 0; i < map.v; i++) {
        uint32_t v;
        int k;
        if (!mget(&at, e, &m)) return 0;
        k = nkey(&m, keys);
        v = at;
        if (!mskip(&at, e)) return 0;
        if (k < 0) nhide(&m);
        else if (!nval(v, e, &m, k, F)) return 0;
    }
    return 1;
}

static int mkern(uint32_t p, uint32_t e, const dkrn_t *k, mfunc_t *F)
{
    mval_t arr, m;
    uint32_t at = 0, q;

    if (!mfind(p, e, "amdhsa.kernels", &at)) return 0;
    if (!mget(&at, e, &arr) || arr.k != M_ARR) return 0;
    for (uint64_t i = 0; i < arr.v; i++) {
        uint32_t nx = at;
        if (!mskip(&nx, e)) return 0;
        if (mfind(at, nx, ".name", &q) && mget(&q, nx, &m) && mstr(&m, k->name, k->nlen))
            return nkern(at, nx, F);
        at = nx;
    }
    printf("    ; the note says nothing about this kernel\n");
    D.nhid++;
    return 1;
}

static int mtop(uint32_t p, uint32_t e)
{
    static const char *const keys[] = {
        "amdhsa.version", "amdhsa.target", "amdhsa.kernels", NULL
    };
    mval_t top, m;

    if (!mget(&p, e, &top) || top.k != M_MAP) return 0;
    for (uint64_t i = 0; i < top.v; i++) {
        uint32_t at;
        int k;
        if (!mget(&p, e, &m)) return 0;
        k = nkey(&m, keys);
        at = p;
        if (!mskip(&p, e)) return 0;
        if (k < 0 || (k == 0 && (p - at != 3 || memcmp(&D.f[at], "\x92\1\2", 3) != 0)))
            nhide(&m);
    }
    return 1;
}

static int nmeta(const dsec_t *s, uint32_t *p, uint32_t *e, int say)
{
    uint64_t o = s->off, end = s->off + s->size;

    KA_GUARD(g, DWRDS);
    while (end - o >= 12 && g--) {
        uint64_t nsz = rd32(o), dsz = rd32(o + 4), ds = o + 12 + ((nsz + 3) & ~3ull);
        uint32_t ty = rd32(o + 8);
        if (ds > end || dsz > end - ds) return -1;
        if (ty == 32 && nsz == 7 && memcmp(&D.f[o + 12], "AMDGPU", 7) == 0) {
            *p = (uint32_t)ds;
            *e = (uint32_t)(ds + dsz);
            return 1;
        }
        if (say) printf("    ; a note of type %u, %u bytes\n", (unsigned)ty, (unsigned)dsz);
        o = ds + ((dsz + 3) & ~3ull);
        if (o > end) break;
    }
    return 0;
}

static int nfind(uint32_t *p, uint32_t *e, int say)
{
    dsec_t s;
    int r = 0;

    for (uint32_t i = 0; i < D.shnum && r == 0; i++)
        if (secat(i, &s) && s.type == S_NOTE) r = nmeta(&s, p, e, say);
    return r;
}

static void oflsh(void)
{
    fwrite(D.A->asm_buf, 1, D.A->asm_len, stdout);
    D.A->asm_len = 0;
}

static int pdesc(const dkrn_t *k, int note, uint32_t p, uint32_t e)
{
    amd_module_t *A = D.A;
    mfunc_t *F = &A->mfuncs[0];
    amd_kernel_descriptor_t *kd = &A->kds[0], t;
    uint32_t r1, ok = 1;

    A->asm_len = 0;
    memset(F, 0, sizeof *F);
    memcpy(kd, D.f + k->kd, sizeof *kd);
    A->str_len = 0;
    A->nkarg = 0;
    F->name    = amd_sput(A, k->name, k->nlen);
    F->kdix    = 1;
    F->exec_w  = (uint8_t)isg9();
    F->imp_sgp = isg9() ? 6 : 0;
    F->sgp_min = isg9() ? 2 : 0;
    F->wavefront_size = (uint16_t)amd_get_wave_size(A->target);
    if (note) ok = (uint32_t)mkern(p, e, k, F);

    r1 = kd->compute_pgm_rsrc1;
    t = *kd;
    amd_kdreg(F, &t);
    if (((t.compute_pgm_rsrc1 ^ r1) & 63u) != 0)
        F->num_vgprs = (uint16_t)(((r1 & 63u) + 1) * 8);
    if (((t.compute_pgm_rsrc1 ^ r1) & 0x3C0u) != 0) {
        uint32_t n = (((r1 >> 6) & 15u) + 1) * 8;
        F->num_sgprs = (uint16_t)(n > F->imp_sgp ? n - F->imp_sgp : 0);
    }
    kdput(A, F);
    oflsh();
    return ok != 0;
}

static int pbyte(uint32_t slot, const dsym_t *y)
{
    char lb[128];
    uint32_t at, al = 0;

    if (y->size > DFILE || !vaoff(y->shndx, y->val, y->size, &at)
        || glname(slot, y->name, lb, (int)sizeof lb)) {
        printf("    ; a data symbol whose bytes are not in the file\n");
        D.nhid++;
        return 0;
    }
    while (al < 3 && ((y->val >> al) & 1) == 0) al++;
    printf("    .p2align %u\n%s:\n", (unsigned)al, lb);
    for (uint32_t i = 0; i < y->size; i++) {
        printf("%s%u", i % 16 == 0 ? "    .byte " : ", ", (unsigned)D.f[at + i]);
        if (i % 16 == 15 || i + 1 == y->size) printf("\n");
    }
    return 1;
}

static void pdata(void)
{
    uint32_t slot = 0;
    dsym_t y;

    for (uint32_t i = 0; i < D.nsym; i++) {
        if (!symat(i, &y) || y.type != Y_OBJ || kdlen(&y) != 0) continue;
        if (slot == 0) printf("\n    .section .rodata,\"a\",@progbits\n");
        (void)pbyte(slot++, &y);
    }
    if (slot > 0) printf("    .text\n");
}

static void stray(void)
{
    uint32_t n = 0;
    dsec_t s;

    if (D.nk == 0 || !secat(D.tx, &s) || s.size > DFILE) return;
    memset(D.lab, 0, sizeof D.lab);
    for (uint32_t i = 0; i < D.nk; i++)
        for (uint32_t o = 0; o < D.k[i].size; o += 4)
            D.lab[(D.k[i].code + o) / 4] = 1;
    for (uint64_t o = s.off; o + 4 <= s.off + s.size; o += 4) {
        uint32_t w = rd32(o);
        if (D.lab[o / 4] == 0 && w != 0 && w != 0xBF800000u && w != 0xBF9F0000u) n++;
    }
    if (n == 0) return;
    printf("    ; %u words of code belong to no symbol and are not here\n", (unsigned)n);
    D.nhid++;
}

/* ---- Entry ---- */

static int rload(void)
{
    dsym_t y;

    for (uint32_t i = 0; i < D.nsym; i++) {
        dkrn_t *k = &D.k[D.nk];
        uint32_t j = 0;
        if (!symat(i, &y) || y.type != Y_FUNC || y.shndx == 0) continue;
        while (j < D.nk && D.k[j].va != y.val) j++;
        if (j < D.nk) continue;
        if (D.nk >= DKERN - 1) return derr("it has more routines than this can hold");
        memset(k, 0, sizeof *k);
        k->name = y.name;
        k->nlen = (uint32_t)strlen(y.name);
        k->va   = y.val;
        k->size = (uint32_t)y.size;
        if (y.size == 0 || y.size % 4 != 0 || !vaoff(y.shndx, y.val, y.size, &k->code))
            return derr("damaged, a routine is outside its section");
        D.tx = y.shndx;
        D.nk++;
    }
    for (uint32_t i = 0; i < D.nk; i++) {
        dkrn_t *k = &D.k[i];
        while (k->al < 8 && ((k->va >> k->al) & 1) == 0) k->al++;
        if (k->al < 2 || k->code % 4 != 0) return derr("damaged, a routine starts part way into a word");
        if (!amd_nmok(k->name, k->nlen)) return derr("it has a symbol name Booth cannot write");
    }
    return 0;
}

static int knone(const char *kern)
{
    fprintf(stderr, "kath dump: %s has no kernel called %s, it has", D.path, kern);
    for (uint32_t i = 0; i < D.nk; i++)
        fprintf(stderr, "%s %.*s", i > 0 ? "," : "", (int)D.k[i].nlen, D.k[i].name);
    fprintf(stderr, "%s\n", D.nk == 0 ? " none" : "");
    return 1;
}

static int isker(const dkrn_t *k, const char *kern)
{
    return kern == NULL || (strlen(kern) == k->nlen && memcmp(kern, k->name, k->nlen) == 0);
}

static int dend(int bad)
{
    fflush(stdout);
    if (bad) (void)derr("damaged, the notes do not read back");
    if (D.nraw > 0)
        fprintf(stderr, "kath dump: %s: %u instructions Booth has no encoding for, "
                "printed as .long\n", D.path, (unsigned)D.nraw);
    if (D.nhid > 0 || D.A->asm_lost)
        fprintf(stderr, "kath dump: %s: it holds things no directive can say, "
                "the comments in the dump name them\n", D.path);
    return bad || D.nraw > 0 || ferror(stdout);
}

int amd_dump(amd_module_t *A, const char *path, const char *kern)
{
    uint32_t p = 0, e = 0, hit = 0;
    int note, bad;

    D.A = A;
    memset(&D.sym, 0, sizeof D.sym);
    D.path = path;
    D.nk = D.nlab = D.nraw = D.nhid = 0;
    if (fload() || eload() || kload() || rload()) return 1;
    for (uint32_t i = 0; i < D.nk; i++) hit += (uint32_t)isker(&D.k[i], kern);
    if (kern != NULL && hit == 0) return knone(kern);

    printf("    .amdgcn_target \"amdgcn-amd-amdhsa--%s\"\n    .text\n", A->chip_name);
    note = nfind(&p, &e, 1);
    bad = note < 0 || (note > 0 && !mtop(p, e));
    for (uint32_t i = 0; i < D.nk; i++) {
        if (!isker(&D.k[i], kern)) continue;
        pcode(&D.k[i]);
        if (D.k[i].kd != 0 && !pdesc(&D.k[i], note > 0, p, e)) bad = 1;
    }
    pdata();
    if (kern == NULL) stray();
    return dend(bad);
}
