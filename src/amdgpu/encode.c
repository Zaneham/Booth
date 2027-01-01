#include "encode.h"
#include "backend.h"
#include "bc_err.h"
#include <string.h>

/*
 * AMDGCN binary instruction encoding.
 * Turns machine instructions into the dwords the hardware actually chews on.
 * Each format has its own encoder, because AMD's ISA designers apparently
 * considered "consistency" a four-letter word.
 */

/* ---- Helpers ---- */

/* Inline constant range: 0-64, -1..-16, and special float values */
uint32_t amd_inl(uint16_t op, int32_t val)
{
    if (val >= 0 && val <= 64) return 128u + (uint32_t)val;
    if (val >= -16 && val <= -1) return (uint32_t)(192 - val);
    for (uint32_t i = 0; i < 9 && amd_o32(op); i++)
        if (amd_flt[i] == (uint32_t)val) return 240u + i;
    for (uint32_t i = 0; i < 8 && amd_d64(op); i++)
        if (amd_dfl[i] == (uint32_t)val) return 240u + i;
    return 255;
}

static uint32_t putimm(amd_module_t *A, uint16_t op, int32_t val,
                       uint32_t *literal, int *need_lit)
{
    uint32_t c = amd_inl(op, val);
    if (c != 255) return c;
    if (*need_lit && *literal != (uint32_t)val) A->enc_err = 1;
    *literal = (uint32_t)val;
    *need_lit = 1;
    return c;
}

static uint8_t spnum(amd_module_t *A, const moperand_t *op)
{
    switch (op->imm) {
    case AMD_SPEC_VCC:       return 106;  /* VCC_LO */
    case AMD_SPEC_EXEC:      return 126;  /* EXEC_LO */
    case AMD_SPEC_SCC:       return 253;
    case AMD_SPEC_M0:        return A->target >= AMD_TARGET_GFX1100 ? 125 : 124;
    case AMD_SPEC_PRIV_BASE: return 0xED; /* src_private_base */
    default: A->enc_err = 1; return 0;
    }
}

/* Encode an SGPR/inline-constant/literal source for scalar formats */
static uint8_t encode_ssrc(amd_module_t *A, uint16_t mop, const moperand_t *op,
                           uint32_t *literal, int *need_lit)
{
    switch (op->kind) {
    case MOP_SGPR:   return (uint8_t)op->reg_num;
    case MOP_SPECIAL: return spnum(A, op);
    case MOP_IMM:
        return (uint8_t)putimm(A, mop, op->imm, literal, need_lit);
    default:
        return 0;
    }
}

/* Encode source for VOP formats (can be SGPR, VGPR, inline, literal) */
static uint16_t encode_vsrc(amd_module_t *A, uint16_t mop, const moperand_t *op,
                            uint32_t *literal, int *need_lit)
{
    switch (op->kind) {
    case MOP_VGPR:   return (uint16_t)(256 + op->reg_num);
    case MOP_SGPR:   return (uint16_t)op->reg_num;
    case MOP_SPECIAL: return spnum(A, op);
    case MOP_IMM:
        return (uint16_t)putimm(A, mop, op->imm, literal, need_lit);
    default:
        return 0;
    }
}

static void emit_dword(amd_module_t *A, uint32_t dw)
{
    if (A->code_len + 4 > AMD_CODE_SIZE) return;
    memcpy(A->code + A->code_len, &dw, 4);
    A->code_len += 4;
}

const amd_enc_entry_t *get_enc_table(const amd_module_t *A)
{
    if (A->target <= AMD_TARGET_GFX942)
        return amd_enc_table_gfx9;
    if (A->target <= AMD_TARGET_GFX1030)
        return amd_enc_table_gfx10;
    return amd_enc_table;
}

static const amd_enc_entry_t amd_enc_null;

const amd_enc_entry_t *amd_enc_ent(const amd_module_t *A, uint16_t op)
{
    if (op >= AMD_OP_COUNT) return &amd_enc_null;
    if (A->target >= AMD_TARGET_GFX1200 && amd_enc_ovr_gfx12[op].mnemonic)
        return &amd_enc_ovr_gfx12[op];
    /* per RDNA4 5.6: S_BARRIER is gone, signal and wait took its place */
    if (A->target >= AMD_TARGET_GFX1200 && op == AMD_S_BARRIER) return &amd_enc_null;
    return &get_enc_table(A)[op];
}

/* Encode SDST field: handles both physical SGPRs and special registers */
static uint8_t encode_sdst(amd_module_t *A, const moperand_t *op)
{
    if (op->kind == MOP_SGPR) return (uint8_t)op->reg_num;
    return op->kind == MOP_SPECIAL ? spnum(A, op) : 0;
}

amd_enc_entry_t amd_ient(const amd_module_t *A, const minst_t *mi)
{
    amd_enc_entry_t e = { AMD_FMT_RAW, 0, NULL };
    const moperand_t *x = &mi->operands[MINST_MAX_OPS - 1];

    if (mi->op == AMD_RAW) return e;
    if (mi->op == AMD_INSN) {
        e.fmt = x->nreg;
        e.hw_opcode = (uint16_t)x->reg_num;
        return e;
    }
    e = *amd_enc_ent(A, mi->op);
    if ((mi->flags & AMD_FLAG_E64) == 0) return e;
    if (e.fmt == AMD_FMT_VOP2) e.hw_opcode = (uint16_t)(e.hw_opcode + 0x100);
    else if (e.fmt == AMD_FMT_VOP1)
        e.hw_opcode = (uint16_t)(e.hw_opcode + (A->target <= AMD_TARGET_GFX942 ? 0x140 : 0x180));
    else if (e.fmt != AMD_FMT_VOPC) return e;
    e.fmt = AMD_FMT_VOP3;
    return e;
}

/* ---- Format Encoders ---- */

amd_wait_t amd_wmax(amd_target_t t)
{
    amd_wait_t w = { 63, 7, 63 };
    if (t <= AMD_TARGET_GFX942) w.lg = 15;
    return w;
}

uint16_t amd_wput(amd_target_t t, amd_wait_t w)
{
    /* GFX11 waitcnt SIMM16: [15:10]=vmcnt [9:4]=lgkmcnt [3:0]=expcnt */
    if (t >= AMD_TARGET_GFX1100) return (uint16_t)((w.vm << 10) | (w.lg << 4) | w.ex);
    /* per CDNA3 12.5 S_WAITCNT: SIMM16[11:8] = LGKMcnt */
    /* GFX10 waitcnt SIMM16 (verified against llvm-mc):
       [15:14]=vmcnt[5:4] [13:8]=lgkmcnt[5:0] [6:4]=expcnt[2:0] [3:0]=vmcnt[3:0] */
    return (uint16_t)(((w.vm >> 4) << 14) | (w.lg << 8) | (w.ex << 4) | (w.vm & 15));
}

static void encode_sop2(amd_module_t *A, const minst_t *mi, uint16_t hw_op)
{
    /* [31:30]=10 [29:23]=OP [22:16]=SDST [15:8]=SSRC1 [7:0]=SSRC0 */
    uint32_t literal = 0;
    int need_lit = 0;
    uint8_t sdst = (mi->num_defs > 0) ? encode_sdst(A, &mi->operands[0]) : 0;
    uint8_t ssrc0 = encode_ssrc(A, mi->op, &mi->operands[mi->num_defs], &literal, &need_lit);
    uint8_t ssrc1 = (mi->num_uses > 1) ?
                    encode_ssrc(A, mi->op, &mi->operands[mi->num_defs + 1], &literal, &need_lit) : 0;

    uint32_t dw = (2u << 30) | ((uint32_t)(hw_op & 0x7F) << 23) |
                  ((uint32_t)sdst << 16) | ((uint32_t)ssrc1 << 8) | ssrc0;
    emit_dword(A, dw);
    if (need_lit) emit_dword(A, literal);
}

static void encode_sop1(amd_module_t *A, const minst_t *mi, uint16_t hw_op)
{
    /* [31:23]=101111101 [22:16]=SDST [15:8]=OP [7:0]=SSRC0 */
    uint32_t literal = 0;
    int need_lit = 0;
    uint8_t sdst = (mi->num_defs > 0) ? encode_sdst(A, &mi->operands[0]) : 0;
    uint8_t ssrc0 = (mi->num_uses > 0) ?
                    encode_ssrc(A, mi->op, &mi->operands[mi->num_defs], &literal, &need_lit) : 0;

    uint32_t dw = 0xBE800000u | ((uint32_t)sdst << 16) |
                  ((uint32_t)(hw_op & 0xFF) << 8) | ssrc0;
    emit_dword(A, dw);
    if (need_lit) emit_dword(A, literal);
}

static void encode_sopc(amd_module_t *A, const minst_t *mi, uint16_t hw_op)
{
    /* [31:23]=101111110 [22:16]=OP [15:8]=SSRC1 [7:0]=SSRC0 */
    uint32_t literal = 0;
    int need_lit = 0;
    uint8_t ssrc0 = encode_ssrc(A, mi->op, &mi->operands[0], &literal, &need_lit);
    uint8_t ssrc1 = (mi->num_uses > 1) ?
                    encode_ssrc(A, mi->op, &mi->operands[1], &literal, &need_lit) : 0;

    uint32_t dw = 0xBF000000u | ((uint32_t)(hw_op & 0x7F) << 16) |
                  ((uint32_t)ssrc1 << 8) | ssrc0;
    emit_dword(A, dw);
    if (need_lit) emit_dword(A, literal);
}

static void encode_sopp(amd_module_t *A, const minst_t *mi, uint16_t hw_op)
{
    /* [31:23]=101111111 [22:16]=OP [15:0]=SIMM16 */
    uint16_t simm16 = 0;
    if (mi->op == AMD_S_WAITCNT && mi->num_uses == 0) {
        amd_wait_t w = amd_wmax(A->target);   /* max: don't wait */
        if (mi->flags & AMD_WAIT_VMCNT0)   w.vm = 0;
        if (mi->flags & AMD_WAIT_LGKMCNT0) w.lg = 0;
        simm16 = amd_wput(A->target, w);
    } else if (mi->num_uses > 0 && mi->operands[0].kind == MOP_LABEL) {
        /* Branch target: offset will be patched in fixup pass */
        simm16 = (uint16_t)mi->operands[0].imm;
    } else if (mi->num_uses > 0 && mi->operands[0].kind == MOP_IMM) {
        simm16 = (uint16_t)mi->operands[0].imm;
    }

    uint32_t dw = 0xBF800000u | ((uint32_t)(hw_op & 0x7F) << 16) | simm16;
    emit_dword(A, dw);
}

static void encode_sopk(amd_module_t *A, const minst_t *mi, uint16_t hw_op)
{
    emit_dword(A, 0xB0000000u | ((uint32_t)(hw_op & 0x1F) << 23) |
                  ((uint32_t)encode_sdst(A, &mi->operands[0]) << 16) |
                  ((uint32_t)mi->operands[1].imm & 0xFFFFu));
}

static void encode_smem(amd_module_t *A, const minst_t *mi, uint16_t hw_op)
{
    uint8_t sdata = (mi->num_defs > 0 && mi->operands[0].kind == MOP_SGPR) ?
                    (uint8_t)mi->operands[0].reg_num : 0;
    uint8_t sbase = 0;
    if (mi->num_uses > 0 && mi->operands[mi->num_defs].kind == MOP_SGPR)
        sbase = (uint8_t)(mi->operands[mi->num_defs].reg_num / 2);
    int32_t offset = 0;
    if (mi->num_uses > 1)
        offset = mi->operands[mi->num_defs + 1].imm;

    if (A->target <= AMD_TARGET_GFX942) {
        /* GFX9 SMEM: 2 dwords
           DW0: [31:26]=110000 [25:18]=OP [17]=IMM [16]=GLC [12:6]=SDATA [5:0]=SBASE
           DW1: [20:0]=OFFSET (when IMM=1) */
        uint32_t dw0 = (0x30u << 26) | ((uint32_t)(hw_op & 0xFF) << 18) |
                       (1u << 17) | /* IMM=1: use immediate offset */
                       ((uint32_t)(sdata & 0x7F) << 6) | (uint32_t)(sbase & 0x3F);
        uint32_t dw1 = (uint32_t)offset & 0x1FFFFF;
        emit_dword(A, dw0);
        emit_dword(A, dw1);
    } else if (A->target >= AMD_TARGET_GFX1200) {
        /* GFX12 SMEM: 2 dwords
           DW0: [31:26]=111101 [24:23]=TH [22:21]=SCOPE [18:13]=OP(6) [12:6]=SDATA [5:0]=SBASE
           DW1: [31:25]=SOFFSET(0x7C=null) [23:0]=IOFFSET(24-bit) */
        uint32_t dw0 = (0x3Du << 26) | ((uint32_t)(hw_op & 0x3F) << 13) |
                       ((uint32_t)(sdata & 0x7F) << 6) | (uint32_t)(sbase & 0x3F);
        uint32_t dw1 = (0x7Cu << 25) | ((uint32_t)offset & 0xFFFFFF);
        emit_dword(A, dw0);
        emit_dword(A, dw1);
    } else {
        /* GFX10/GFX11 SMEM: 2 dwords
           DW0: [31:26]=111101 [25:18]=OP(8) [12:6]=SDATA [5:0]=SBASE
           DW1: [31:25]=SOFFSET [20:0]=OFFSET(21-bit) */
        uint32_t soff_null = (A->target <= AMD_TARGET_GFX1030) ? 0x7Du : 0x7Cu;
        uint32_t dw0 = (0x3Du << 26) | ((uint32_t)(hw_op & 0xFF) << 18) |
                       ((uint32_t)(sdata & 0x7F) << 6) | (uint32_t)(sbase & 0x3F);
        uint32_t dw1 = (soff_null << 25) | ((uint32_t)offset & 0x1FFFFF);
        emit_dword(A, dw0);
        emit_dword(A, dw1);
    }
}

static void encode_vop1(amd_module_t *A, const minst_t *mi, uint16_t hw_op)
{
    /* [31:25]=0111111 [24:17]=VDST [16:9]=OP [8:0]=SRC0 */
    uint32_t literal = 0;
    int need_lit = 0;
    /* v_readfirstlane_b32 has an SGPR destination — accept both files */
    uint8_t vdst = (mi->num_defs > 0 &&
                    (mi->operands[0].kind == MOP_VGPR ||
                     mi->operands[0].kind == MOP_SGPR)) ?
                   (uint8_t)mi->operands[0].reg_num : 0;
    uint16_t src0 = (mi->num_uses > 0) ?
                    encode_vsrc(A, mi->op, &mi->operands[mi->num_defs], &literal, &need_lit) : 0;

    uint32_t dw = (0x3Fu << 25) | ((uint32_t)vdst << 17) |
                  ((uint32_t)(hw_op & 0xFF) << 9) | (src0 & 0x1FF);
    emit_dword(A, dw);
    if (need_lit) emit_dword(A, literal);
}

static void encode_vop2(amd_module_t *A, const minst_t *mi, uint16_t hw_op)
{
    /* [31]=0 [30:25]=OP [24:17]=VDST [16:9]=VSRC1 [8:0]=SRC0 */
    uint32_t literal = 0;
    int need_lit = 0;
    uint8_t vdst = (mi->num_defs > 0 && mi->operands[0].kind == MOP_VGPR) ?
                   (uint8_t)mi->operands[0].reg_num : 0;
    uint16_t src0 = encode_vsrc(A, mi->op, &mi->operands[mi->num_defs], &literal, &need_lit);
    uint8_t vsrc1 = 0;
    if (mi->num_uses > 1 && mi->operands[mi->num_defs + 1].kind == MOP_VGPR)
        vsrc1 = (uint8_t)mi->operands[mi->num_defs + 1].reg_num;

    uint32_t dw = ((uint32_t)(hw_op & 0x3F) << 25) | ((uint32_t)vdst << 17) |
                  ((uint32_t)vsrc1 << 9) | (src0 & 0x1FF);
    emit_dword(A, dw);
    if (need_lit) emit_dword(A, literal);
}

static void encode_vop3(amd_module_t *A, const minst_t *mi, uint16_t hw_op)
{
    /* VOP3: 2 dwords */
    uint32_t literal = 0;
    int need_lit = 0;
    uint8_t vdst = (mi->num_defs > 0) ?
                   (uint8_t)mi->operands[0].reg_num : 0;
    if (mi->num_defs > 0 && mi->operands[0].kind == MOP_SPECIAL)
        vdst = spnum(A, &mi->operands[0]);
    uint16_t src0 = (mi->num_uses > 0) ?
                    encode_vsrc(A, mi->op, &mi->operands[mi->num_defs], &literal, &need_lit) : 0;
    uint16_t src1 = (mi->num_uses > 1) ?
                    encode_vsrc(A, mi->op, &mi->operands[mi->num_defs + 1], &literal, &need_lit) : 0;
    uint16_t src2 = (mi->num_uses > 2) ?
                    encode_vsrc(A, mi->op, &mi->operands[mi->num_defs + 2], &literal, &need_lit) : 0;
    uint32_t neg = amd_fmod(mi->op) ? (mi->flags / AMD_FLAG_NEG0) & 7u : 0;
    uint32_t mid = amd_fmod(mi->op) ? (mi->flags / AMD_FLAG_ABS0) & 7u : 0;

    /* VOP3B keeps a scalar destination in [14:8], where VOP3A keeps ABS and CLAMP */
    if (amd_dscl(mi->op)) {
        if (mi->num_defs != 2 || mid != 0) A->enc_err = 1;
        mid = encode_sdst(A, &mi->operands[1]);
    }

    uint32_t dw0, dw1;
    if (A->target <= AMD_TARGET_GFX942) {
        /* GFX9: DW0: [31:26]=110100 [25:16]=OP [7:0]=VDST */
        dw0 = (0x34u << 26) | ((uint32_t)(hw_op & 0x3FF) << 16) |
              (uint32_t)vdst;
    } else {
        /* GFX10+: DW0: [31:26]=110101 [25:16]=OP [7:0]=VDST */
        dw0 = (0x35u << 26) | ((uint32_t)(hw_op & 0x3FF) << 16) |
              (uint32_t)vdst;
    }
    dw0 |= mid << 8;
    dw1 = (neg << 29) | ((uint32_t)(src2 & 0x1FF) << 18) | ((uint32_t)(src1 & 0x1FF) << 9) | (src0 & 0x1FF);
    if (need_lit && A->target <= AMD_TARGET_GFX942) A->enc_err = 1;
    emit_dword(A, dw0);
    emit_dword(A, dw1);
    if (need_lit) emit_dword(A, literal);
}

static void encode_vopc(amd_module_t *A, const minst_t *mi, uint16_t hw_op)
{
    /* [31:25]=0111110 [24:17]=OP [16:9]=VSRC1 [8:0]=SRC0 */
    uint32_t literal = 0;
    int need_lit = 0;
    uint16_t src0 = (mi->num_uses > 0) ?
                    encode_vsrc(A, mi->op, &mi->operands[0], &literal, &need_lit) : 0;
    uint8_t vsrc1 = 0;
    if (mi->num_uses > 1 && mi->operands[1].kind == MOP_VGPR)
        vsrc1 = (uint8_t)mi->operands[1].reg_num;

    uint32_t dw = (0x3Eu << 25) | ((uint32_t)(hw_op & 0xFF) << 17) |
                  ((uint32_t)vsrc1 << 9) | (src0 & 0x1FF);
    emit_dword(A, dw);
    if (need_lit) emit_dword(A, literal);
}

static void encode_ds(amd_module_t *A, const minst_t *mi, uint16_t hw_op)
{
    /* DS: 2 dwords
       DW0: [31:26]=110110 [25:18]=OP [17:16]=GDS [15:0]=OFFSET
       DW1: [31:24]=VDST [23:16]=DATA1 [15:8]=DATA0 [7:0]=ADDR */
    uint8_t vdst = 0, addr = 0, data0 = 0;
    if (mi->num_defs > 0 && mi->operands[0].kind == MOP_VGPR)
        vdst = (uint8_t)mi->operands[0].reg_num;
    /* First use operand is addr */
    uint8_t use_base = mi->num_defs;
    if (mi->num_uses > 0 && mi->operands[use_base].kind == MOP_VGPR)
        addr = (uint8_t)mi->operands[use_base].reg_num;
    if (mi->num_uses > 1 && mi->operands[use_base + 1].kind == MOP_VGPR)
        data0 = (uint8_t)mi->operands[use_base + 1].reg_num;

    uint16_t offset = 0;
    /* Check for immediate offset in last use operand */
    uint8_t last_use = (uint8_t)(use_base + mi->num_uses - 1);
    if (mi->num_uses > 0 && last_use < MINST_MAX_OPS &&
        mi->operands[last_use].kind == MOP_IMM)
        offset = (uint16_t)mi->operands[last_use].imm;

    /* per CDNA3 t.93: DS OP is [24:17] */
    uint32_t opsh = (A->target <= AMD_TARGET_GFX942) ? 17u : 18u;
    uint32_t dw0 = (0x36u << 26) | ((uint32_t)(hw_op & 0xFF) << opsh) | offset;
    uint32_t dw1 = ((uint32_t)vdst << 24) | ((uint32_t)data0 << 8) | addr;
    emit_dword(A, dw0);
    emit_dword(A, dw1);
}

void amd_flw(uint16_t op, uint8_t fmt, int based, uint8_t w[4])
{
    int x2 = op == AMD_GLOBAL_LOAD_DWORDX2;

    w[0] = x2 ? 2 : 1;
    w[1] = fmt != AMD_FMT_FLAT_SCR && !based ? 2 : 1;
    w[2] = x2 || op == AMD_GLOBAL_STORE_DWORDX2 || op == AMD_GLOBAL_ATOMIC_CMPSWAP ? 2 : 1;
    w[3] = fmt == AMD_FMT_FLAT_GBL ? 2 : 1;
}

void amd_fspl(const amd_module_t *A, const minst_t *mi, amd_flop_t *x)
{
    int scr = amd_enc_ent(A, mi->op)->fmt == AMD_FMT_FLAT_SCR;
    int nv = 0;

    memset(x, 0, sizeof *x);
    if (mi->op == AMD_INSN) {
        x->dst  = &mi->operands[0];
        x->addr = mi->operands[1].kind == MOP_VGPR ? &mi->operands[1] : NULL;
        x->data = &mi->operands[2];
        x->base = mi->operands[3].kind == MOP_SGPR ? &mi->operands[3] : NULL;
        x->off  = mi->operands[4].imm;
        return;
    }
    if (mi->num_defs > 0 && mi->operands[0].kind == MOP_VGPR) x->dst = &mi->operands[0];
    for (uint32_t k = mi->num_defs; k < (uint32_t)mi->num_defs + mi->num_uses
                                    && k < MINST_MAX_OPS; k++) {
        const moperand_t *op = &mi->operands[k];
        if (op->kind == MOP_IMM) x->off = op->imm;
        else if (op->kind == MOP_SGPR) x->base = op;
        else if (op->kind != MOP_VGPR) continue;
        else if (nv++ == 0) x->addr = op;
        else x->data = op;
    }
    if (scr && mi->num_defs == 0 && nv == 1) {
        x->data = x->addr;
        x->addr = NULL;
    }
}

static int flatok(const amd_module_t *A, const amd_flop_t *x, int scr)
{
    if (!scr) return x->addr != NULL;
    if (A->target <= AMD_TARGET_GFX1030 && A->target != AMD_TARGET_GFX942)
        return (x->addr == NULL) != (x->base == NULL);
    return 1;
}

static void encode_flat_global(amd_module_t *A, const minst_t *mi, uint16_t hw_op)
{
    uint8_t fmt = amd_ient(A, mi).fmt;
    int is_scratch = (fmt == AMD_FMT_FLAT_SCR);
    int is_flat = (fmt == AMD_FMT_FLAT);
    amd_flop_t x;

    amd_fspl(A, mi, &x);
    if (!flatok(A, &x, is_scratch)) { A->enc_err = 1; return; }

    uint8_t vdst = x.dst ? (uint8_t)x.dst->reg_num : 0;
    uint8_t addr = x.addr ? (uint8_t)x.addr->reg_num : 0;
    uint8_t data = x.data ? (uint8_t)x.data->reg_num : 0;
    int32_t offset = x.off;
    int got_addr = x.addr != NULL;

    /* Default null SADDR (GFX11 default, adjusted per-target below) */
    uint32_t saddr = x.base ? x.base->reg_num : 0x7C;

    if (A->target >= AMD_TARGET_GFX1200) {
        /* GFX12 FLAT/GLOBAL/SCRATCH: 3 dwords (96-bit)
           DW0: [31:24]=ENCODING [21:14]=OP [7]=NV [6:0]=SADDR
           DW1: [30:23]=VSRC [22:20]=TH [19:18]=SCOPE [17]=SVE [7:0]=VDST
           DW2: [31:8]=IOFFSET(24-bit) [7:0]=VADDR
           Encoding: global=0xEE, scratch=0xED
           (PDF says OP[20:13] but AMD ISA XML has OP[21:14]) */
        uint8_t enc = is_scratch ? 0xED : 0xEE;
        uint8_t sve = (is_scratch && got_addr) ? 1 : 0;

        uint32_t dw0 = ((uint32_t)enc << 24) |
                       ((uint32_t)(hw_op & 0xFF) << 14) |
                       (saddr & 0x7F);
        uint32_t dw1 = ((uint32_t)data << 23) |
                       ((uint32_t)sve << 17) |
                       (uint32_t)vdst;
        uint32_t dw2 = (((uint32_t)offset & 0xFFFFFF) << 8) |
                       (uint32_t)addr;

        if (mi->flags & AMD_FLAG_GLC) dw1 |= (1u << 20); /* TH[0] */

        emit_dword(A, dw0);
        emit_dword(A, dw1);
        emit_dword(A, dw2);
    } else if (A->target <= AMD_TARGET_GFX942) {
        /* GFX9 FLAT/GLOBAL/SCRATCH: 2 dwords (64-bit)
           DW0: [31:26]=0x37 [24:18]=OP(7b) [16]=GLC
                [15:14]=SEG [12:0]=OFFSET(13b signed)
           DW1: [31:24]=VDST [23:16]=SADDR [15:8]=DATA [7:0]=ADDR
           Null SADDR=0x7F. SEG: 0=flat 1=scratch 2=global */
        uint8_t seg = is_flat ? 0 : (is_scratch ? 1 : 2);
        /* per CDNA3 t.99: SADDR is unused for FLAT_* */
        if (saddr == 0x7C) saddr = is_flat ? 0x00u : 0x7Fu;

        uint32_t off_lo = (uint32_t)offset & 0x1FFF;
        uint32_t dw0 = (0x37u << 26) | ((uint32_t)(hw_op & 0x7F) << 18) |
                       ((uint32_t)seg << 14) | off_lo;
        uint32_t dw1 = ((uint32_t)vdst << 24) | ((saddr & 0xFF) << 16) |
                       ((uint32_t)data << 8) | addr;
        /* per CDNA3 t.54: scratch SVE=1 takes the VGPR offset */
        if (A->target >= AMD_TARGET_GFX942 && is_scratch && got_addr)
            dw0 |= (1u << 13);
        if (mi->flags & AMD_FLAG_GLC) dw0 |= (1u << 16);
        emit_dword(A, dw0);
        emit_dword(A, dw1);
    } else if (A->target <= AMD_TARGET_GFX1030) {
        /* GFX10 FLAT/GLOBAL/SCRATCH: 2 dwords (64-bit)
           DW0: [31:26]=0x37 [24:18]=OP(7b) [17]=SLC [16]=GLC
                [15:14]=SEG [12]=DLC [11:0]=OFFSET(12b signed)
           DW1: [31:24]=VDST [23:16]=SADDR [15:8]=DATA [7:0]=ADDR
           Null SADDR=0x7D for both global and scratch */
        uint8_t seg = is_scratch ? 1 : 2;
        if (saddr == 0x7C) saddr = 0x7D;

        uint32_t off_lo = (uint32_t)offset & 0xFFF;
        uint32_t dw0 = (0x37u << 26) | ((uint32_t)(hw_op & 0x7F) << 18) |
                       ((uint32_t)seg << 14) | off_lo;
        uint32_t dw1 = ((uint32_t)vdst << 24) | ((saddr & 0xFF) << 16) |
                       ((uint32_t)data << 8) | addr;
        if (mi->flags & AMD_FLAG_GLC) dw0 |= (1u << 16);
        emit_dword(A, dw0);
        emit_dword(A, dw1);
    } else {
        /* GFX11 FLAT/GLOBAL/SCRATCH: 2 dwords (64-bit)
           DW0: [31:26]=0x37 [25:18]=OP(8b) [17:16]=SEG [14]=GLC
                [12:0]=OFFSET(13b signed)
           DW1: [31:24]=VDST [23:16]=SADDR [15:8]=DATA [7:0]=ADDR */
        uint8_t seg = is_scratch ? 1 : 2;
        if (is_scratch && got_addr) saddr |= 0x80;

        uint32_t off_lo = (uint32_t)offset & 0x1FFF;
        uint32_t dw0 = (0x37u << 26) | ((uint32_t)(hw_op & 0xFF) << 18) |
                       ((uint32_t)seg << 16) | off_lo;
        uint32_t dw1 = ((uint32_t)vdst << 24) | ((saddr & 0xFF) << 16) |
                       ((uint32_t)data << 8) | addr;
        if (mi->flags & AMD_FLAG_GLC) dw0 |= (1u << 14);
        emit_dword(A, dw0);
        emit_dword(A, dw1);
    }
}

static void encode_vop3p_mai(amd_module_t *A, const minst_t *mi, uint16_t hw_op)
{
    const amd_mfma_t *sh = amd_mfsh(mi->op);
    if (sh) {
        uint8_t t = amd_mfop(sh, (int)A->target);
        if (t == MFMA_NONE) { A->enc_err = 1; return; }
        hw_op = t;
    }
    /* VOP3P-MAI: 64-bit encoding for MFMA matrix instructions.
       DW0: [31:23]=0x1A7(prefix) [22:16]=OP(7b) [15]=ACC_CD [14:11]=ABID
            [10:8]=CBSZ [7:0]=VDST
       DW1: [63:61]=BLGP [60]=SRC1_ACC [59]=SRC0_ACC [58:50]=SRC2
            [49:41]=SRC1 [40:32]=SRC0
       On gfx942, unified VGPR file means ACC flags are 0. Lovely. */
    uint8_t vdst = (mi->num_defs > 0 && mi->operands[0].kind == MOP_VGPR) ?
                   (uint8_t)mi->operands[0].reg_num : 0;
    uint32_t literal = 0;
    int need_lit = 0;
    uint16_t src0 = (mi->num_uses > 0) ?
        encode_vsrc(A, mi->op, &mi->operands[mi->num_defs], &literal, &need_lit) : 0;
    uint16_t src1 = (mi->num_uses > 1) ?
        encode_vsrc(A, mi->op, &mi->operands[mi->num_defs + 1], &literal, &need_lit) : 0;
    uint16_t src2 = (mi->num_uses > 2) ?
        encode_vsrc(A, mi->op, &mi->operands[mi->num_defs + 2], &literal, &need_lit) : 0;

    /* gfx942: ACC_CD=0 (VGPR dest), CBSZ=0, ABID=0, BLGP=0,
       SRC0_ACC=0, SRC1_ACC=0 — unified register file, no AGPR faff */
    uint32_t dw0 = (0x1A7u << 23) | ((uint32_t)(hw_op & 0x7F) << 16) |
                   (uint32_t)vdst;
    uint32_t dw1 = ((uint32_t)(src2 & 0x1FF) << 18) | ((uint32_t)(src1 & 0x1FF) << 9) |
                   (src0 & 0x1FF);
    if (need_lit) A->enc_err = 1;
    emit_dword(A, dw0);
    emit_dword(A, dw1);
}

/* ---- Function Encoder ---- */

/* per CDNA3 12.3 S_GETPC_B64: this instruction must be 4 bytes */
/* per CDNA3 12.1 SOP2: a 32-bit literal constant follows the instruction */
static void encode_gaddr(amd_module_t *A, const minst_t *mi)
{
    uint16_t base;
    uint32_t anch;

    if (mi->num_defs < 1 || mi->num_uses < 1 ||
        mi->operands[0].kind != MOP_SGPR ||
        mi->operands[1].kind != MOP_GSYM) {
        A->enc_err = 1;
        return;
    }
    base = (uint16_t)mi->operands[0].reg_num;
    if (base + 1 >= AMD_MAX_SGPRS) { A->enc_err = 1; return; }

    emit_dword(A, 0xBE800000u | ((uint32_t)base << 16) |
                  ((uint32_t)(amd_enc_ent(A, AMD_S_GETPC_B64)->hw_opcode & 0xFF) << 8));

    anch = A->code_len;
    if (A->ngfix >= AMD_MAX_GFIX) {
        (void)be_fail(BC_E545, "amdgpu", "read-only data references",
                      (unsigned)AMD_MAX_GFIX);
        A->enc_err = 1;
        return;
    }
    A->gfix[A->ngfix].anch = anch;
    A->gfix[A->ngfix].slot = mi->operands[1].reg_num;
    A->ngfix++;

    emit_dword(A, (2u << 30) |
                  ((uint32_t)(amd_enc_ent(A, AMD_S_ADD_U32)->hw_opcode & 0x7F) << 23) |
                  ((uint32_t)base << 16) | (255u << 8) | base);
    emit_dword(A, 0);
    emit_dword(A, (2u << 30) |
                  ((uint32_t)(amd_enc_ent(A, AMD_S_ADDC_U32)->hw_opcode & 0x7F) << 23) |
                  ((uint32_t)(base + 1) << 16) | (255u << 8) | (base + 1));
    emit_dword(A, 0);
}

static uint32_t litlen(const minst_t *mi)
{
    for (uint32_t k = 0; k < (uint32_t)mi->num_defs + mi->num_uses && k < MINST_MAX_OPS; k++)
        if (mi->operands[k].kind == MOP_IMM && amd_inl(mi->op, mi->operands[k].imm) == 255)
            return 4;
    return 0;
}

static uint32_t ilen(const amd_module_t *A, const minst_t *mi)
{
    if (mi->op >= AMD_OP_COUNT) return 4;
    switch (amd_ient(A, mi).fmt) {
    case AMD_FMT_SOP2: case AMD_FMT_SOP1: case AMD_FMT_SOPC:
    case AMD_FMT_VOP1: case AMD_FMT_VOP2: case AMD_FMT_VOPC:
        return 4 + litlen(mi);
    case AMD_FMT_VOP3:
        return 8 + litlen(mi);
    case AMD_FMT_SMEM: case AMD_FMT_DS:
    case AMD_FMT_VOP3P_MAI:
        return 8;
    case AMD_FMT_FLAT_GBL: case AMD_FMT_FLAT_SCR: case AMD_FMT_FLAT:
        return (A->target >= AMD_TARGET_GFX1200) ? 12 : 8;
    case AMD_FMT_GADDR:
        return 20;
    case AMD_FMT_PSEUDO:
        return 0; /* no bytes */
    default:
        return 4;
    }
}

uint32_t enc_one(amd_module_t *A, const minst_t *mi)
{
    amd_enc_entry_t e = amd_ient(A, mi);
    uint32_t at = A->code_len;

    switch (e.fmt) {
    case AMD_FMT_SOP2: encode_sop2(A, mi, e.hw_opcode); break;
    case AMD_FMT_SOP1: encode_sop1(A, mi, e.hw_opcode); break;
    case AMD_FMT_SOPC: encode_sopc(A, mi, e.hw_opcode); break;
    case AMD_FMT_SOPP: encode_sopp(A, mi, e.hw_opcode); break;
    case AMD_FMT_SOPK: encode_sopk(A, mi, e.hw_opcode); break;
    case AMD_FMT_SMEM: encode_smem(A, mi, e.hw_opcode); break;
    case AMD_FMT_VOP1: encode_vop1(A, mi, e.hw_opcode); break;
    case AMD_FMT_VOP2: encode_vop2(A, mi, e.hw_opcode); break;
    case AMD_FMT_VOP3: encode_vop3(A, mi, e.hw_opcode); break;
    case AMD_FMT_VOPC: encode_vopc(A, mi, e.hw_opcode); break;
    case AMD_FMT_DS:   encode_ds(A, mi, e.hw_opcode);   break;
    case AMD_FMT_VOP3P_MAI:
        encode_vop3p_mai(A, mi, e.hw_opcode); break;
    case AMD_FMT_FLAT_GBL:
    case AMD_FMT_FLAT_SCR:
    case AMD_FMT_FLAT:
        encode_flat_global(A, mi, e.hw_opcode);
        break;
    case AMD_FMT_GADDR:
        encode_gaddr(A, mi);
        break;
    case AMD_FMT_PSEUDO:
        break;
    case AMD_FMT_RAW:
        emit_dword(A, (uint32_t)mi->operands[0].imm);
        break;
    default:
        emit_dword(A, 0); /* placeholder */
        break;
    }
    return A->code_len - at;
}

/* Instruction offsets for branch fixup */
static uint32_t inst_offsets[AMD_MAX_MINSTS];
static uint32_t block_offsets[AMD_MAX_MBLOCKS];

void encode_function(amd_module_t *A, uint32_t mf_idx)
{
    const mfunc_t *F = &A->mfuncs[mf_idx];

    /* Pass 1: compute instruction byte offsets */
    uint32_t offset = A->code_len;
    for (uint32_t bi = 0; bi < F->num_blocks; bi++) {
        uint32_t mb_idx = F->first_block + bi;
        if (mb_idx >= AMD_MAX_MBLOCKS) break;
        const mblock_t *MB = &A->mblocks[mb_idx];
        block_offsets[mb_idx] = offset;

        for (uint32_t ii = 0; ii < MB->num_insts; ii++) {
            uint32_t mi_idx = MB->first_inst + ii;
            if (mi_idx >= AMD_MAX_MINSTS) break;
            const minst_t *mi = &A->minsts[mi_idx];
            inst_offsets[mi_idx] = offset;

            offset += ilen(A, mi);
        }
    }

    /* Copy offsets into module for .debug_bc emission */
    for (uint32_t bi = 0; bi < F->num_blocks; bi++) {
        uint32_t mb_idx = F->first_block + bi;
        if (mb_idx >= AMD_MAX_MBLOCKS) break;
        const mblock_t *MB = &A->mblocks[mb_idx];
        for (uint32_t ii = 0; ii < MB->num_insts; ii++) {
            uint32_t mi_idx = MB->first_inst + ii;
            if (mi_idx < AMD_MAX_MINSTS)
                A->inst_off[mi_idx] = inst_offsets[mi_idx];
        }
    }

    /* Pass 2: encode with branch fixup */
    for (uint32_t bi = 0; bi < F->num_blocks; bi++) {
        uint32_t mb_idx = F->first_block + bi;
        if (mb_idx >= AMD_MAX_MBLOCKS) break;
        const mblock_t *MB = &A->mblocks[mb_idx];

        for (uint32_t ii = 0; ii < MB->num_insts; ii++) {
            uint32_t mi_idx = MB->first_inst + ii;
            if (mi_idx >= AMD_MAX_MINSTS) break;
            minst_t *mi = &A->minsts[mi_idx]; /* non-const for branch fixup */

            if (mi->op >= AMD_OP_COUNT) continue;
            const amd_enc_entry_t *enc = amd_enc_ent(A, mi->op);

            /* Fix up branch targets: convert block index to PC-relative offset */
            if (enc->fmt == AMD_FMT_SOPP && mi->num_uses > 0 &&
                mi->operands[0].kind == MOP_LABEL) {
                uint32_t target_mb = (uint32_t)mi->operands[0].imm;
                if (target_mb < AMD_MAX_MBLOCKS) {
                    int32_t pc_offset = (int32_t)(block_offsets[target_mb] -
                                                  (inst_offsets[mi_idx] + 4));
                    pc_offset /= 4; /* SOPP offset is in dwords */
                    mi->operands[0].imm = pc_offset;
                }
            }

            (void)enc_one(A, mi);
        }
    }
}
