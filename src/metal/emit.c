#include "metal.h"
#include "barracuda.h"
#include "bc_err.h"

#include <stdio.h>
#include <string.h>
#include <stdarg.h>
#include <float.h>

/* Apple Metal backend: BIR to Metal Shading Language text.
 *
 * This file is the staking of a flag, in the Eddie Izzard sense, on the
 * particular patch of the source tree where Apple GPU support is going
 * to live. The point of the flag is not that we have done the work, the
 * point is that the work belongs here now and that any subsequent claim
 * to this territory needs to come and have a word with whoever was here
 * first, namely the people writing comments like the one you are
 * currently reading.
 *
 * The plan, when fully populated, is to lower BIR into MSL text and to
 * hand that text to Apple's own Metal compiler at load time, much as we
 * hand PTX text to the NVIDIA driver while trying to look casual about
 * how little of the work belongs to us. The first sitting, of which this
 * file is the product, gets the kernel signature and the surrounding
 * scaffolding correct, so that an MSL compiler asked politely will at
 * least agree that the document it is reading is in fact MSL, even if
 * the function body inside is at present a comment confessing that the
 * body lowering has not been written yet.
 *
 * The CUDA to MSL mappings the emitter cares about, expressed as a
 * vocabulary list rather than as code we have actually written:
 *   threadIdx        -> thread_position_in_threadgroup (uint3 attribute)
 *   blockIdx         -> threadgroup_position_in_grid   (uint3 attribute)
 *   blockDim         -> threads_per_threadgroup        (uint3 attribute)
 *   gridDim          -> threadgroups_per_grid          (uint3 attribute)
 *   __syncthreads    -> threadgroup_barrier(mem_flags::mem_threadgroup
 *                                         | mem_flags::mem_device)
 *   __shared__       -> threadgroup storage qualifier
 *   device global    -> device storage qualifier
 *   __constant__     -> constant storage qualifier
 * The rest of the translation table arrives in subsequent sittings as
 * we extend the emitter from signature only to full function body. */

/* ---- Output Buffer Helpers ----
 * mt_wput appends a single byte, mt_wstr appends a C string, mt_wfmt
 * appends a formatted string. All three respect the buffer bound and
 * return zero on overflow rather than risk an off-by-one into the next
 * struct member, which would be a less than dignified way for an open
 * source compiler to end its day. */

static int mt_wput(metal_module_t *mm, char c)
{
    if (mm->out_len + 1 >= MTL_MAX_OUT) return 0;
    mm->out_buf[mm->out_len++] = c;
    return 1;
}

static int mt_wstr(metal_module_t *mm, const char *s)
{
    while (*s) {
        if (!mt_wput(mm, *s++)) return 0;
    }
    return 1;
}

static int mt_wfmt(metal_module_t *mm, const char *fmt, ...)
{
    char tmp[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n < 0) return 0;
    if ((size_t)n >= sizeof(tmp)) n = (int)sizeof(tmp) - 1;
    tmp[n] = '\0';
    return mt_wstr(mm, tmp);
}

/* Resolve a string-table offset to a null-terminated string, or return
 * a stable fallback when the offset is out of range or points at the
 * empty string. Offset zero is a legal name in BIR's string table,
 * because bir_add_string hands out offsets starting from string_len
 * and the first string added gets offset zero, so the test that
 * actually matters is whether the byte at the offset is non-null. */

static const char *mt_name(const bir_module_t *M, uint32_t off, const char *fb)
{
    if (off >= M->string_len) return fb;
    if (M->strings[off] == '\0') return fb;
    return &M->strings[off];
}

/* Emit the MSL address-space qualifier that goes in front of a pointer
 * parameter type. MSL refuses to accept pointers with no address space
 * declared, on the entirely reasonable grounds that it cannot tell
 * where in the GPU's many addressable regions the pointee is meant to
 * live without being told. */

static const char *mt_addr(uint8_t as)
{
    switch (as) {
    case BIR_AS_GLOBAL:    return "device";
    case BIR_AS_SHARED:    return "threadgroup";
    case BIR_AS_CONSTANT:  return "constant";
    case BIR_AS_PRIVATE:   return "thread";
    case BIR_AS_GENERIC:   /* MSL has no generic, fall through to device */
    default:               return "device";
    }
}

static int mtqui;

static int mtno(int eid, ...)
{
    va_list ap;
    if (mtqui) return 0;
    fprintf(stderr, "kath: E%03d: ", eid);
    va_start(ap, eid);
    vfprintf(stderr, bc_efmt((bc_eid_t)eid), ap);
    va_end(ap);
    fputc('\n', stderr);
    return 0;
}

static void mtset(metal_module_t *mm, uint32_t ti)
{
    if (ti < BIR_MAX_TYPES) mm->tdcl[ti >> 3] |= (uint8_t)(1u << (ti & 7u));
}

static void mtclr(metal_module_t *mm, uint32_t ti)
{
    if (ti < BIR_MAX_TYPES) mm->tdcl[ti >> 3] &= (uint8_t)~(1u << (ti & 7u));
}

static int mtget(const metal_module_t *mm, uint32_t ti)
{
    if (ti >= BIR_MAX_TYPES) return 0;
    return (mm->tdcl[ti >> 3] >> (ti & 7u)) & 1u;
}

static uint32_t mtbase(const bir_module_t *M, uint32_t ti)
{
    uint32_t k;
    for (k = 0; k < 16; k++) {
        if (ti >= M->num_types || M->types[ti].kind != BIR_TYPE_ARRAY) break;
        ti = M->types[ti].inner;
    }
    return ti;
}

/* ---- Type Emission ----
 * Translate a BIR type into the closest MSL type name. The MSL primitive
 * set is small enough that this is mostly a switch statement, plus the
 * trick that bool maps to bool not int1 because the MSL specification
 * happens to spell it the same way C does. */

static int mt_etype(metal_module_t *mm, uint32_t ti);

static int mtdims(metal_module_t *mm, uint32_t ti)
{
    const bir_module_t *M = mm->bir;
    uint32_t k;
    for (k = 0; k < 16; k++) {
        if (ti >= M->num_types || M->types[ti].kind != BIR_TYPE_ARRAY) break;
        if (!mt_wfmt(mm, "[%u]", (unsigned)M->types[ti].count)) return 0;
        ti = M->types[ti].inner;
    }
    return 1;
}

static int mtdecl(metal_module_t *mm, uint32_t ti, const char *pfx, uint32_t id)
{
    const bir_module_t *M = mm->bir;
    if (!mt_etype(mm, mtbase(M, ti))) return 0;
    if (!mt_wfmt(mm, " %s%u", pfx, (unsigned)id)) return 0;
    return mtdims(mm, ti);
}

static int mttyps(metal_module_t *mm)
{
    const bir_module_t *M = mm->bir;
    uint32_t ti, f, mark;
    int any = 0;

    mtqui = 1;
    for (ti = 0; ti < M->num_types && ti < BIR_MAX_TYPES; ti++) {
        if (M->types[ti].kind != BIR_TYPE_STRUCT) continue;
        if (!mt_wfmt(mm, "%s s%u;\n",
                     M->types[ti].uni ? "union" : "struct",
                     (unsigned)ti)) { mtqui = 0; return 0; }
        any = 1;
    }

    for (ti = 0; ti < M->num_types && ti < BIR_MAX_TYPES; ti++) {
        const bir_type_t *T = &M->types[ti];
        mark = mm->out_len;

        if (T->kind == BIR_TYPE_ARRAY) {
            if (T->count == 0) continue;
            if (!mt_wstr(mm, "typedef ")) { mtqui = 0; return 0; }
            if (mtdecl(mm, ti, "a", ti) && mt_wstr(mm, ";\n")) {
                mtset(mm, ti);
                any = 1;
            } else {
                mm->out_len = mark;
            }
            continue;
        }
        if (T->kind != BIR_TYPE_STRUCT) continue;

        mtset(mm, ti);
        if (!mt_wfmt(mm, "%s s%u {\n", T->uni ? "union" : "struct",
                     (unsigned)ti)) { mtqui = 0; return 0; }
        for (f = 0; f < T->num_fields; f++) {
            uint32_t ft;
            if (T->count + f >= M->num_type_fields) break;
            ft = M->type_fields[T->count + f];
            if (!mt_wstr(mm, "    ")) { mtqui = 0; return 0; }
            if (!mtdecl(mm, ft, "f", f)) break;
            if (!mt_wstr(mm, ";\n")) { mtqui = 0; return 0; }
        }
        if (f == T->num_fields && mt_wstr(mm, "};\n")) {
            any = 1;
        } else {
            mtclr(mm, ti);
            mm->out_len = mark;
        }
    }
    mtqui = 0;

    if (any && !mt_wstr(mm, "\n")) return 0;
    return 1;
}

static int mt_etype(metal_module_t *mm, uint32_t ti)
{
    const bir_type_t *T;
    if (ti >= mm->bir->num_types)
        return mtno(BC_E501, "a type Booth did not record");
    T = &mm->bir->types[ti];
    switch (T->kind) {
    case BIR_TYPE_VOID:
        return mt_wstr(mm, "void");
    case BIR_TYPE_INT:
        switch (T->width) {
        case 1:  return mt_wstr(mm, "bool");
        case 8:  return mt_wstr(mm, "char");
        case 16: return mt_wstr(mm, "short");
        case 32: return mt_wstr(mm, "int");
        case 64: return mt_wstr(mm, "long");
        default: return mt_wfmt(mm, "int%u", (unsigned)T->width);
        }
    case BIR_TYPE_FLOAT:
        switch (T->width) {
        case 16: return mt_wstr(mm, "half");
        case 32: return mt_wstr(mm, "float");
        case 64:
                 /* Apple GPUs have no fp64 and MSL has no double, so there is
                  * nothing honest to emit here. Silently narrowing to float
                  * would compile a kernel that quietly computes to half the
                  * precision the source asked for. */
                 fprintf(stderr, "metal: fp64 is not available on Apple GPUs; "
                                 "kernel uses double and cannot be lowered\n");
                 return 0;
        default: return mt_wstr(mm, "float");
        }
    case BIR_TYPE_BFLOAT:
        /* bf16 is Metal 3.1+ only, which is M3 and later. For earlier
         * targets the caller will eventually need to widen to float. */
        return mt_wstr(mm, "bfloat");
    case BIR_TYPE_PTR:
        if (!mt_wstr(mm, mt_addr(T->addrspace))) return 0;
        if (!mt_wput(mm, ' ')) return 0;
        if (!mt_etype(mm, T->inner)) return 0;
        return mt_wstr(mm, " *");
    case BIR_TYPE_VECTOR: {
        /* MSL spells vectors as type-name followed by lane count: float2,
         * float3, float4, int2 and so on. Anything other than those four
         * sizes is not legal MSL and will need a different lowering. */
        const bir_type_t *EL = &mm->bir->types[T->inner];
        const char *base = "int";
        if (EL->kind == BIR_TYPE_FLOAT) base = (EL->width == 16) ? "half" : "float";
        else if (EL->kind == BIR_TYPE_INT && EL->width == 8) base = "char";
        else if (EL->kind == BIR_TYPE_INT && EL->width == 16) base = "short";
        else if (EL->kind == BIR_TYPE_INT && EL->width == 64) base = "long";
        return mt_wfmt(mm, "%s%u", base, (unsigned)T->width);
    }
    case BIR_TYPE_STRUCT:
        if (!mtget(mm, ti)) return mtno(BC_E501, "this struct");
        return mt_wfmt(mm, "s%u", (unsigned)ti);
    case BIR_TYPE_ARRAY:
        if (T->count == 0) return mtno(BC_E501, "an array with no size");
        if (!mtget(mm, ti)) return mtno(BC_E501, "this array");
        return mt_wfmt(mm, "a%u", (unsigned)ti);
    case BIR_TYPE_FUNC:
        return mtno(BC_E501, "a function type");
    case BIR_TYPE_KIND_COUNT:
    default:
        return mtno(BC_E501, "a type Booth left unnamed");
    }
}

/* ---- Kernel Signature ----
 * Write the kernel header, including each parameter with its address
 * space and binding index, followed by the synthesised builtin
 * parameters carrying their MSL attributes. The order is significant:
 * MSL allows ordinary parameters and attributed builtins to be mixed,
 * but a single uniform convention of "real parameters first, builtins
 * after" keeps the output readable. */

static int mt_ksig(metal_module_t *mm, const mtl_kern_t *K)
{
    const bir_module_t *M = mm->bir;
    const char *kw = K->is_kern ? "kernel " : "";
    const bir_func_t *F = &M->funcs[K->bir_func];
    const bir_type_t *FT = &M->types[F->type];

    if (!mt_wstr(mm, kw)) return 0;
    if (!mt_etype(mm, FT->inner)) return 0;
    if (!mt_wfmt(mm, " %s(", mt_name(M, K->name, "unnamed"))) return 0;

    if (K->num_params == 0 && K->builtins == 0) {
        return mt_wstr(mm, "void)");
    }

    /* Real parameters first. For kernels, MSL is particular about how
     * arguments arrive. Pointer parameters get their address-space
     * qualifier followed by the pointee type. Scalar parameters get
     * passed by const reference out of the constant address space,
     * because MSL kernel arguments are not registers and a bare scalar
     * with a [[buffer(N)]] binding is rejected as nonsense by the
     * Metal compiler. For __device__ functions none of this applies
     * and we emit plain C++-style parameters. */
    int first = 1;
    for (uint16_t pi = 0; pi < K->num_params; pi++) {
        const mtl_param_t *P = &K->params[pi];
        const bir_type_t  *PT = &M->types[P->type];
        if (!first && !mt_wstr(mm, ",\n    ")) return 0;
        if (first && !mt_wstr(mm, "\n    ")) return 0;
        first = 0;

        if (K->is_kern && PT->kind != BIR_TYPE_PTR) {
            /* Scalar kernel argument, must arrive as constant T &p. */
            if (!mt_wstr(mm, "constant ")) return 0;
            if (!mt_etype(mm, P->type)) return 0;
            if (!mt_wfmt(mm, " &p%u [[buffer(%u)]]",
                         (unsigned)pi, (unsigned)pi)) return 0;
        } else if (K->is_kern) {
            /* Pointer kernel argument, mt_etype already emits the
             * address-space qualifier as part of the pointer type. */
            if (!mt_etype(mm, P->type)) return 0;
            if (!mt_wfmt(mm, " p%u [[buffer(%u)]]",
                         (unsigned)pi, (unsigned)pi)) return 0;
        } else {
            /* __device__ function, plain parameter, no binding index. */
            if (!mt_etype(mm, P->type)) return 0;
            if (!mt_wfmt(mm, " p%u", (unsigned)pi)) return 0;
        }
    }

    /* Synthetic builtin parameters, attached to the slots that come
     * after the buffer bindings. The MSL compiler does not number these
     * the way it numbers buffers, it identifies them entirely by
     * attribute, which means we are at liberty to add as many of them
     * as the kernel will actually reference. */
    if (K->is_kern) {
        if (K->builtins & MTL_BI_DSH) {
            if (!first && !mt_wstr(mm, ",\n    ")) return 0;
            if (first && !mt_wstr(mm, "\n    ")) return 0;
            first = 0;
            if (!mt_wstr(mm, "threadgroup uchar * dsh [[threadgroup(0)]]"))
                return 0;
        }
        if (K->builtins & MTL_BI_TID) {
            if (!first && !mt_wstr(mm, ",\n    ")) return 0;
            first = 0;
            if (!mt_wstr(mm, "uint3 tid [[thread_position_in_threadgroup]]")) return 0;
        }
        if (K->builtins & MTL_BI_BID) {
            if (!first && !mt_wstr(mm, ",\n    ")) return 0;
            first = 0;
            if (!mt_wstr(mm, "uint3 bid [[threadgroup_position_in_grid]]")) return 0;
        }
        if (K->builtins & MTL_BI_BDIM) {
            if (!first && !mt_wstr(mm, ",\n    ")) return 0;
            first = 0;
            if (!mt_wstr(mm, "uint3 bdim [[threads_per_threadgroup]]")) return 0;
        }
        if (K->builtins & MTL_BI_GDIM) {
            if (!first && !mt_wstr(mm, ",\n    ")) return 0;
            first = 0;
            if (!mt_wstr(mm, "uint3 gdim [[threadgroups_per_grid]]")) return 0;
        }
    }

    return mt_wstr(mm, ")");
}

/* The dimension suffix for a thread-model builtin. subop carries the
 * axis: 0 is x, 1 is y, 2 is z, and anything else falls back to x because
 * a fourth spatial dimension is somebody else's problem. */

static char mt_dim(uint8_t s)
{
    return (s == 1) ? 'y' : (s == 2) ? 'z' : 'x';
}

/* Translate a BIR comparison predicate into the C++ operator MSL will
 * accept without sulking. Two distinctions get flattened on the way past.
 * Signedness gets waved straight through, the operand types being the
 * ones already carrying it about. The ordered-versus-unordered NaN
 * business gets settled by cheerfully assuming NaN will simply not turn
 * up, a policy that holds beautifully right up until the afternoon it
 * doesn't, at which point a later sitting is warmly invited to install
 * the isnan bouncer on the door. */

static const char *mt_cmpop(uint8_t p)
{
    switch (p) {
    case BIR_ICMP_EQ:  case BIR_FCMP_OEQ: case BIR_FCMP_UEQ: return "==";
    case BIR_ICMP_NE:  case BIR_FCMP_ONE: case BIR_FCMP_UNE: return "!=";
    case BIR_ICMP_SLT: case BIR_ICMP_ULT:
    case BIR_FCMP_OLT: case BIR_FCMP_ULT: return "<";
    case BIR_ICMP_SLE: case BIR_ICMP_ULE:
    case BIR_FCMP_OLE: case BIR_FCMP_ULE: return "<=";
    case BIR_ICMP_SGT: case BIR_ICMP_UGT:
    case BIR_FCMP_OGT: case BIR_FCMP_UGT: return ">";
    case BIR_ICMP_SGE: case BIR_ICMP_UGE:
    case BIR_FCMP_OGE: case BIR_FCMP_UGE: return ">=";
    default: return "==";
    }
}

/* Print a value reference, which is to say point firmly at something and
 * announce "that one". A value id wearing the constant bit is a literal
 * travelling incognito, and the low bits index the constants table.
 * Otherwise the id is the global instruction index that brought the value
 * into the world, and out comes either the parameter it arrived as or the
 * local variable holding its result, depending entirely on whether the
 * defining instruction was a humble PARAM or rolled its sleeves up and
 * did some honest work. */

static int mt_val(metal_module_t *mm, uint32_t v)
{
    const bir_module_t *M = mm->bir;

    if (v == BIR_VAL_NONE) return mt_wstr(mm, "0");

    if (BIR_VAL_IS_CONST(v)) {
        uint32_t ci = BIR_VAL_INDEX(v);
        if (ci >= M->num_consts)
            return mtno(BC_E502, "a constant Booth did not record");
        const bir_const_t *C = &M->consts[ci];
        switch (C->kind) {
        case BIR_CONST_INT:
            return mt_wfmt(mm, "%lld", (long long)C->d.ival);
        case BIR_CONST_FLOAT: {
            double fv = C->d.fval;
            if (fv != fv || fv > DBL_MAX || fv < -DBL_MAX) {
                float val = (float)C->d.fval;
                uint32_t bits;
                memcpy(&bits, &val, sizeof bits);
                return mt_wfmt(mm, "as_type<float>(0x%08xu)", (unsigned)bits);
            }
            char tmp[64];
            int n = snprintf(tmp, sizeof(tmp), "%.9g", C->d.fval);
            if (n < 0) return mt_wstr(mm, "0.0f");
            if (!mt_wstr(mm, tmp)) return 0;
            if (!strpbrk(tmp, ".eE")) { if (!mt_wstr(mm, ".0")) return 0; }
            return mt_wstr(mm, "f");
        }
        case BIR_CONST_NULL:  return mt_wstr(mm, "nullptr");
        case BIR_CONST_ZERO:  return mt_wstr(mm, "0");
        case BIR_CONST_UNDEF: return mt_wstr(mm, "0");
        case BIR_CONST_BYTES:
            return mtno(BC_E502, "a string or byte literal");
        default:
            return mtno(BC_E502, "a constant of a kind it has no word for");
        }
    }

    uint32_t idx = BIR_VAL_INDEX(v);
    if (idx < M->num_insts && M->insts[idx].op == BIR_PARAM) {
        return mt_wfmt(mm, "p%u", (unsigned)M->insts[idx].subop);
    }
    return mt_wfmt(mm, "v%u", (unsigned)idx);
}

/* The ops that want a negative constant as plain bits. The unsigned ones
 * read no sign, and signed overflow is undefined in Metal. */

static int mt_bits(const bir_inst_t *I)
{
    switch (I->op) {
    case BIR_ADD: case BIR_SUB: case BIR_MUL: case BIR_SHL:
    case BIR_UDIV: case BIR_UREM: case BIR_LSHR: case BIR_UMULHI:
    case BIR_ZEXT: case BIR_UITOFP:
        return 1;
    case BIR_ICMP:
        return I->subop >= BIR_ICMP_ULT;
    default:
        return 0;
    }
}

/* A constant as its op reads it. The rest go out as recorded, except where
 * the size matters: 4294967294 is a long in Metal, and so is -2147483648. */

static int mt_opnd(metal_module_t *mm, const bir_inst_t *I, uint32_t k)
{
    const bir_module_t *M = mm->bir;
    uint32_t v = I->operands[k], ci = BIR_VAL_INDEX(v);
    const bir_const_t *C;
    int64_t x;

    if (v == BIR_VAL_NONE || !BIR_VAL_IS_CONST(v) || ci >= M->num_consts)
        return mt_val(mm, v);
    C = &M->consts[ci];
    if (C->kind != BIR_CONST_INT || C->type >= M->num_types
        || M->types[C->type].width != 32)
        return mt_val(mm, v);
    x = C->d.ival;
    if (x < INT32_MIN || x > UINT32_MAX) return mt_val(mm, v);

    if (I->op == BIR_BITCAST || I->op == BIR_CLZ || I->op == BIR_BREV
        || I->op == BIR_POPCOUNT) {
        if (x > INT32_MAX) x -= 4294967296LL;
        if (x == INT32_MIN) return mt_wstr(mm, "(-2147483647 - 1)");
    } else if (mt_bits(I) && x < 0) {
        x += 4294967296LL;
    }
    return mt_wfmt(mm, "%lld", (long long)x);
}

/* Lay down the current indent, four spaces a rung. Structured output earns
 * its keep by looking structured, and nothing says "a machine gave up here"
 * quite like a wall of statements all jammed against the left margin. */

static int mtarr(const bir_module_t *M, uint32_t v)
{
    uint32_t idx, pt, po;

    if (v == BIR_VAL_NONE || BIR_VAL_IS_CONST(v)) return 0;
    idx = BIR_VAL_INDEX(v);
    if (idx >= M->num_insts) return 0;
    pt = M->insts[idx].type;
    if (pt >= M->num_types || M->types[pt].kind != BIR_TYPE_PTR) return 0;
    po = M->types[pt].inner;
    if (po >= M->num_types || M->types[po].kind != BIR_TYPE_ARRAY) return 0;
    return M->types[po].count != 0;
}

static int mt_ind(metal_module_t *mm)
{
    for (uint32_t i = 0; i < mm->indent; i++)
        if (!mt_wstr(mm, "    ")) return 0;
    return 1;
}

/* The left-hand side of an assignment to a result variable. The variable
 * was already declared, sans initialiser, up at the top of the function
 * body in the first pass, so down here it is strictly assignment and
 * never introduction. */

static int mt_lhs(metal_module_t *mm, uint32_t gi)
{
    if (!mt_ind(mm)) return 0;
    return mt_wfmt(mm, "v%u = ", (unsigned)gi);
}

static int mtufn(metal_module_t *mm, uint32_t gi, const char *fn)
{
    if (!mt_lhs(mm, gi)) return 0;
    if (!mt_wfmt(mm, "%s(", fn)) return 0;
    if (!mt_opnd(mm, &mm->bir->insts[gi], 0)) return 0;
    return mt_wstr(mm, ");\n");
}

static int mtbfn(metal_module_t *mm, uint32_t gi, const char *fn)
{
    const bir_inst_t *I = &mm->bir->insts[gi];

    if (!mt_lhs(mm, gi)) return 0;
    if (!mt_wfmt(mm, "%s(", fn)) return 0;
    if (!mt_opnd(mm, I, 0)) return 0;
    if (!mt_wstr(mm, ", ")) return 0;
    if (!mt_opnd(mm, I, 1)) return 0;
    return mt_wstr(mm, ");\n");
}

/* ---- One Statement ----
 * Lower a single straight-line BIR instruction into one line of Metal C++,
 * already wearing the right indent. Anything that is really a control
 * decision (the branches, the return, the unreachable) is not a statement
 * the structure walk wants from here, it is a shape the walk draws itself,
 * so those are waved through with nothing emitted. Params and phis emit
 * nothing either: a param is just a name a use will reach for, and a phi
 * has been paid off in copies on the edges that feed it. */

static int mt_stmt(metal_module_t *mm, uint32_t gi)
{
    const bir_module_t *M = mm->bir;
    const bir_inst_t *I = &M->insts[gi];
    const char *bop = 0, *mfn = 0, *m2fn = 0;

    switch (I->op) {
    /* drawn by the structure walk, not emitted as a statement here */
    case BIR_BR: case BIR_BR_COND: case BIR_RET: case BIR_UNREACHABLE:
    /* nothing to say: a name to be used, or a phi already settled */
    case BIR_PARAM: case BIR_PHI:
        return 1;

    /* integer and floating-point binary operators */
    case BIR_ADD: case BIR_FADD: bop = "+";  goto bin;
    case BIR_SUB: case BIR_FSUB: bop = "-";  goto bin;
    case BIR_MUL: case BIR_FMUL: bop = "*";  goto bin;
    case BIR_SDIV: case BIR_UDIV: case BIR_FDIV: bop = "/"; goto bin;
    case BIR_SREM: case BIR_UREM: bop = "%";  goto bin;
    case BIR_AND: bop = "&";  goto bin;
    case BIR_OR:  bop = "|";  goto bin;
    case BIR_XOR: bop = "^";  goto bin;
    case BIR_SHL: bop = "<<"; goto bin;
    case BIR_LSHR: case BIR_ASHR: bop = ">>"; goto bin;
    bin:
        if (!mt_lhs(mm, gi)) return 0;
        if (!mt_opnd(mm, I, 0)) return 0;
        if (!mt_wfmt(mm, " %s ", bop)) return 0;
        if (!mt_opnd(mm, I, 1)) return 0;
        return mt_wstr(mm, ";\n");

    case BIR_ICMP: case BIR_FCMP:
        if (!mt_lhs(mm, gi)) return 0;
        if (!mt_opnd(mm, I, 0)) return 0;
        if (!mt_wfmt(mm, " %s ", mt_cmpop(I->subop))) return 0;
        if (!mt_opnd(mm, I, 1)) return 0;
        return mt_wstr(mm, ";\n");

    case BIR_POPCOUNT: return mtufn(mm, gi, "popcount");
    case BIR_CTZ:      return mtufn(mm, gi, "ctz");
    case BIR_CLZ:      return mtufn(mm, gi, "clz");
    case BIR_BREV:     return mtufn(mm, gi, "reverse_bits");
    case BIR_UMULHI:   return mtbfn(mm, gi, "mulhi");

    /* unary math intrinsics */
    case BIR_SQRT:   mfn = "sqrt";  goto unfn;
    case BIR_RSQ:    mfn = "rsqrt"; goto unfn;
    case BIR_EXP2:   mfn = "exp2";  goto unfn;
    case BIR_LOG2:   mfn = "log2";  goto unfn;
    case BIR_SIN:    mfn = "sin";   goto unfn;
    case BIR_COS:    mfn = "cos";   goto unfn;
    case BIR_FABS:   mfn = "fabs";  goto unfn;
    case BIR_FLOOR:  mfn = "floor"; goto unfn;
    case BIR_CEIL:   mfn = "ceil";  goto unfn;
    case BIR_FTRUNC: mfn = "trunc"; goto unfn;
    case BIR_RNDNE:  mfn = "rint";  goto unfn;
    unfn:
        if (!mt_lhs(mm, gi)) return 0;
        if (!mt_wfmt(mm, "%s(", mfn)) return 0;
        if (!mt_val(mm, I->operands[0])) return 0;
        return mt_wstr(mm, ");\n");

    case BIR_RCP:
        if (!mt_lhs(mm, gi)) return 0;
        if (!mt_wstr(mm, "1.0f / ")) return 0;
        if (!mt_val(mm, I->operands[0])) return 0;
        return mt_wstr(mm, ";\n");

    /* binary math intrinsics */
    case BIR_FMAX: m2fn = "fmax"; goto binfn;
    case BIR_FMIN: m2fn = "fmin"; goto binfn;
    case BIR_FREM: m2fn = "fmod"; goto binfn;
    binfn:
        if (!mt_lhs(mm, gi)) return 0;
        if (!mt_wfmt(mm, "%s(", m2fn)) return 0;
        if (!mt_val(mm, I->operands[0])) return 0;
        if (!mt_wstr(mm, ", ")) return 0;
        if (!mt_val(mm, I->operands[1])) return 0;
        return mt_wstr(mm, ");\n");

    /* numeric conversions */
    case BIR_TRUNC: case BIR_ZEXT: case BIR_SEXT:
    case BIR_FPTRUNC: case BIR_FPEXT:
    case BIR_FPTOSI: case BIR_FPTOUI:
    case BIR_SITOFP: case BIR_UITOFP:
    case BIR_PTRTOINT: case BIR_INTTOPTR:
        if (!mt_lhs(mm, gi)) return 0;
        if (!mt_wstr(mm, "(")) return 0;
        if (!mt_etype(mm, I->type)) return 0;
        if (!mt_wstr(mm, ")(")) return 0;
        if (!mt_opnd(mm, I, 0)) return 0;
        return mt_wstr(mm, ");\n");
    case BIR_BITCAST:
        if (!mt_lhs(mm, gi)) return 0;
        if (!mt_wstr(mm, "as_type<")) return 0;
        if (!mt_etype(mm, I->type)) return 0;
        if (!mt_wstr(mm, ">(")) return 0;
        if (!mt_opnd(mm, I, 0)) return 0;
        return mt_wstr(mm, ");\n");

    /* memory */
    case BIR_GEP: {
        uint32_t fo = 0;
        if (!mt_lhs(mm, gi)) return 0;
        if (bir_fgep(M, I, 8, &fo)) {
            if (!mt_wput(mm, '(')) return 0;
            if (!mt_etype(mm, I->type)) return 0;
            if (!mt_wfmt(mm, ")((%s char *)",
                         mt_addr(M->types[I->type].addrspace))) return 0;
            if (!mt_val(mm, I->operands[0])) return 0;
            return mt_wfmt(mm, " + %u);\n", (unsigned)fo);
        }
        if (mtarr(M, I->operands[0])) {
            if (!mt_wstr(mm, "*(")) return 0;
            if (!mt_val(mm, I->operands[0])) return 0;
            if (!mt_wstr(mm, ")")) return 0;
        } else if (!mt_val(mm, I->operands[0])) {
            return 0;
        }
        if (I->num_operands >= 2) {
            if (!mt_wstr(mm, " + (")) return 0;
            if (!mt_opnd(mm, I, 1)) return 0;
            if (!mt_wstr(mm, ")")) return 0;
        }
        return mt_wstr(mm, ";\n");
    }
    case BIR_LOAD:
        if (!mt_lhs(mm, gi)) return 0;
        if (!mt_wstr(mm, "*(")) return 0;
        if (!mt_val(mm, I->operands[0])) return 0;
        return mt_wstr(mm, ");\n");
    case BIR_STORE:
        /* ops[0] = value, ops[1] = address */
        if (!mt_ind(mm)) return 0;
        if (!mt_wstr(mm, "*(")) return 0;
        if (!mt_val(mm, I->operands[1])) return 0;
        if (!mt_wstr(mm, ") = ")) return 0;
        if (!mt_val(mm, I->operands[0])) return 0;
        return mt_wstr(mm, ";\n");

    /* thread model */
    case BIR_THREAD_ID:
        if (!mt_lhs(mm, gi)) return 0;
        return mt_wfmt(mm, "tid.%c;\n", mt_dim(I->subop));
    case BIR_BLOCK_ID:
        if (!mt_lhs(mm, gi)) return 0;
        return mt_wfmt(mm, "bid.%c;\n", mt_dim(I->subop));
    case BIR_BLOCK_DIM:
        if (!mt_lhs(mm, gi)) return 0;
        return mt_wfmt(mm, "bdim.%c;\n", mt_dim(I->subop));
    case BIR_GRID_DIM:
        if (!mt_lhs(mm, gi)) return 0;
        return mt_wfmt(mm, "gdim.%c;\n", mt_dim(I->subop));

    case BIR_TRAP:
        fprintf(stderr, "kath: __trap has no Metal Shading Language "
                        "equivalent\n");
        return 0;

    case BIR_INLINE_ASM:
        fprintf(stderr, "kath: inline asm is bound for PTX only and has no "
                        "Metal Shading Language equivalent\n");
        return 0;

    case BIR_FNREF:
        fprintf(stderr, "kath: the address of a device function is not "
                        "supported on the Metal backend\n");
        return 0;

    case BIR_PRINTF:
        fprintf(stderr, "kath: device printf has no Metal Shading Language "
                        "equivalent\n");
        return 0;

    case BIR_MMA: case BIR_MFRG:
        fprintf(stderr, "kath: warp-collective mma not supported on the "
                        "Metal backend\n");
        return 0;

    case BIR_SELECT:
        if (!mt_lhs(mm, gi)) return 0;
        if (!mt_val(mm, I->operands[0])) return 0;
        if (!mt_wstr(mm, " ? ")) return 0;
        if (!mt_val(mm, I->operands[1])) return 0;
        if (!mt_wstr(mm, " : ")) return 0;
        if (!mt_val(mm, I->operands[2])) return 0;
        return mt_wstr(mm, ";\n");

    case BIR_BARRIER:
    case BIR_BARRIER_GROUP:
        if (!mt_ind(mm)) return 0;
        return mt_wstr(mm, I->subop
            ? "simdgroup_barrier(mem_flags::mem_threadgroup);\n"
            : "threadgroup_barrier(mem_flags::mem_threadgroup "
              "| mem_flags::mem_device);\n");

    case BIR_SHARED_ALLOC:
    case BIR_ALLOCA: {
        uint32_t po;
        if (I->type >= M->num_types
            || M->types[I->type].kind != BIR_TYPE_PTR)
            return mtno(BC_E500, bir_op_name(I->op));
        po = M->types[I->type].inner;
        if (po >= M->num_types) return mtno(BC_E500, bir_op_name(I->op));
        if (!mt_lhs(mm, gi)) return 0;
        if (I->op == BIR_SHARED_ALLOC
            && M->types[po].kind == BIR_TYPE_ARRAY
            && M->types[po].count == 0) {
            if (!mt_wstr(mm, "(threadgroup ")) return 0;
            if (!mt_etype(mm, M->types[po].inner)) return 0;
            if (!mt_wstr(mm, " *)dsh")) return 0;
        } else if (!mt_wfmt(mm, "&g%u", (unsigned)gi)) {
            return 0;
        }
        return mt_wstr(mm, ";\n");
    }

    case BIR_CALL: {
        uint32_t n = (I->num_operands == BIR_OPERANDS_OVERFLOW)
                   ? I->operands[1] : I->num_operands;
        uint32_t ce = bir_oper(M, I, 0), a;
        if (n < 1 || ce >= M->num_funcs)
            return mtno(BC_E500, "a call whose callee went missing");
        if (!(M->funcs[ce].cuda_flags & (CUDA_GLOBAL | CUDA_DEVICE)))
            return mtno(BC_E500, "a call to a function that is not device code");
        if (I->type < M->num_types
            && M->types[I->type].kind == BIR_TYPE_VOID) {
            if (!mt_ind(mm)) return 0;
        } else {
            if (!mt_lhs(mm, gi)) return 0;
        }
        if (!mt_wfmt(mm, "%s(", mt_name(M, M->funcs[ce].name, "unnamed")))
            return 0;
        for (a = 1; a < n; a++) {
            if (a > 1 && !mt_wstr(mm, ", ")) return 0;
            if (!mt_val(mm, bir_oper(M, I, a))) return 0;
        }
        return mt_wstr(mm, ");\n");
    }

    default:
        return mtno(BC_E500, bir_op_name(I->op));
    }
}

/* ---- The Structure Walk ----
 * Walk the tree bir_structurize handed over and turn its shape into nested
 * Metal C++. This is the half of the job that is unashamedly Apple's
 * problem made readable: ifs become ifs, loops become while(true) with the
 * exits drawn as break and the laps as continue, and the phi copies fall
 * where the structuriser pinned them. Not a single goto in sight, which was
 * the entire point of the exercise. */

static int mt_node_empty(const bst_tree_t *T, uint32_t id)
{
    if (id == BST_NONE) return 1;
    const bst_node_t *n = &T->nodes[id];
    return n->kind == BST_SEQ && n->nkids == 0;
}

static int mt_walk(metal_module_t *mm, uint32_t node_id)
{
    if (node_id == BST_NONE) return 1;
    const bst_tree_t   *T = &mm->tree;
    const bir_module_t *M = mm->bir;
    const bst_node_t   *n = &T->nodes[node_id];

    switch (n->kind) {
    case BST_SEQ:
        for (uint16_t i = 0; i < n->nkids; i++)
            if (!mt_walk(mm, T->kids[n->kid_start + i])) return 0;
        return 1;

    case BST_BLOCK: {
        const bir_block_t *B = &M->blocks[n->block];
        for (uint32_t ii = 0; ii < B->num_insts; ii++) {
            uint32_t gi = B->first_inst + ii;
            if (gi >= M->num_insts) break;
            if (!mt_stmt(mm, gi)) return 0;
        }
        return 1;
    }

    case BST_COPY:
        for (uint32_t i = 0; i < n->copy_count; i++) {
            const bst_copy_t *c = &T->copies[n->copy_start + i];
            if (!mt_ind(mm)) return 0;
            if (!mt_wfmt(mm, "v%u = ", (unsigned)c->dest)) return 0;
            if (!mt_val(mm, c->src)) return 0;
            if (!mt_wstr(mm, ";\n")) return 0;
        }
        return 1;

    case BST_IF:
        if (!mt_ind(mm)) return 0;
        if (!mt_wstr(mm, "if (")) return 0;
        if (!mt_val(mm, n->cond)) return 0;
        if (!mt_wstr(mm, ") {\n")) return 0;
        mm->indent++;
        if (!mt_walk(mm, n->then_kid)) return 0;
        mm->indent--;
        if (!mt_ind(mm)) return 0;
        if (!mt_wstr(mm, "}")) return 0;
        if (!mt_node_empty(T, n->else_kid)) {
            if (!mt_wstr(mm, " else {\n")) return 0;
            mm->indent++;
            if (!mt_walk(mm, n->else_kid)) return 0;
            mm->indent--;
            if (!mt_ind(mm)) return 0;
            if (!mt_wstr(mm, "}")) return 0;
        }
        return mt_wstr(mm, "\n");

    case BST_LOOP:
        if (!mt_ind(mm)) return 0;
        if (!mt_wstr(mm, "while (true) {\n")) return 0;
        mm->indent++;
        if (!mt_walk(mm, n->then_kid)) return 0;
        mm->indent--;
        if (!mt_ind(mm)) return 0;
        return mt_wstr(mm, "}\n");

    case BST_BREAK:
        if (!mt_ind(mm)) return 0;
        return mt_wstr(mm, "break;\n");

    case BST_CONTINUE:
        if (!mt_ind(mm)) return 0;
        return mt_wstr(mm, "continue;\n");

    case BST_RET: {
        const bir_block_t *B = &M->blocks[n->block];
        const bir_inst_t  *I = &M->insts[B->first_inst + B->num_insts - 1];
        if (!mt_ind(mm)) return 0;
        if (I->num_operands == 0) return mt_wstr(mm, "return;\n");
        if (!mt_wstr(mm, "return ")) return 0;
        if (!mt_val(mm, I->operands[0])) return 0;
        return mt_wstr(mm, ";\n");
    }

    case BST_UNREACHABLE:
        if (!mt_ind(mm)) return 0;
        return mt_wstr(mm, "/* unreachable */\n");

    default:
        return 1;
    }
}

/* ---- Function Body ----
 * First declare every result variable up at function scope with no
 * initialiser. This survived the switch from gotos to structure for a
 * reason that merely changed clothes: a value can be born in one block and
 * read in another, and a declaration trapped inside an if or a loop would
 * not live to see the use. Hoisting the lot, phi results and all, dodges
 * every last C scoping technicality in one move.
 *
 * Then work out the shape of the function with the structuriser and walk
 * it. Where this backend once leaned on Apple's compiler to forgive a pile
 * of gotos, it now hands over honest structured C++ and has nothing left to
 * apologise for. If the CFG will not structure (an irreducible tangle, or a
 * switch the recovery does not yet handle) the kernel is refused out loud
 * rather than smuggled out wrong: the roadmap's switch dispatcher is the
 * answer, the day a real one turns up to demand it. */

static int mtstor(metal_module_t *mm, const mtl_kern_t *K, uint32_t gi,
                  const bir_inst_t *I)
{
    const bir_module_t *M = mm->bir;
    int shr = (I->op == BIR_SHARED_ALLOC);
    const char *as = shr ? "threadgroup" : "thread";
    unsigned al = (I->subop > 0 && I->subop < 16) ? (1u << I->subop) : 0u;
    uint32_t po;

    if (I->type >= M->num_types || M->types[I->type].kind != BIR_TYPE_PTR)
        return mtno(BC_E500, bir_op_name(I->op));
    po = M->types[I->type].inner;
    if (po >= M->num_types) return mtno(BC_E500, bir_op_name(I->op));

    if (shr && !K->is_kern)
        return mtno(BC_E503, mt_name(M, K->name, "unnamed"));

    if (shr && M->types[po].kind == BIR_TYPE_ARRAY
            && M->types[po].count == 0) {
        if (!mt_wstr(mm, "    threadgroup ")) return 0;
        if (!mt_etype(mm, M->types[po].inner)) return 0;
        return mt_wfmt(mm, " * v%u;\n", (unsigned)gi);
    }

    if (!mt_wstr(mm, "    ")) return 0;
    if (al > 1 && !mt_wfmt(mm, "alignas(%u) ", al)) return 0;
    if (!mt_wfmt(mm, "%s ", as)) return 0;
    if (!mtdecl(mm, po, "g", gi)) return 0;
    if (!mt_wstr(mm, ";\n")) return 0;

    if (!mt_wstr(mm, "    ")) return 0;
    if (!mtdecl(mm, I->type, "v", gi)) return 0;
    return mt_wstr(mm, ";\n");
}

static int mt_kbody(metal_module_t *mm, const mtl_kern_t *K)
{
    const bir_module_t *M = mm->bir;
    const bir_func_t   *F = &M->funcs[K->bir_func];

    if (!mt_wstr(mm, "\n{\n")) return 0;

    /* Pass 1: predeclare result variables at function scope. */
    for (uint16_t bi = 0; bi < F->num_blocks; bi++) {
        uint32_t bidx = (uint32_t)F->first_block + bi;
        if (bidx >= M->num_blocks) break;
        const bir_block_t *B = &M->blocks[bidx];
        for (uint32_t ii = 0; ii < B->num_insts; ii++) {
            uint32_t gi = B->first_inst + ii;
            if (gi >= M->num_insts) break;
            const bir_inst_t *I = &M->insts[gi];
            if (I->op == BIR_PARAM) continue;
            if (I->op == BIR_SHARED_ALLOC || I->op == BIR_ALLOCA) {
                if (!mtstor(mm, K, gi, I)) return 0;
                continue;
            }
            if (M->types[I->type].kind == BIR_TYPE_VOID) continue;
            if (!mt_wstr(mm, "    ")) return 0;
            if (!mtdecl(mm, I->type, "v", gi)) return 0;
            if (!mt_wstr(mm, ";\n")) return 0;
        }
    }

    /* Pass 2: recover the structure, then write it down. */
    int src = bir_structurize(M, K->bir_func, &mm->tree);
    if (src != BC_OK) {
        fprintf(stderr, "metal: structuriser fault on kernel '%s'\n",
                mt_name(M, K->name, "unnamed"));
        return 0;
    }
    if (!mm->tree.ok) {
        fprintf(stderr,
                "metal: cannot structure kernel '%s': %s\n",
                mt_name(M, K->name, "unnamed"),
                mm->tree.bail_reason ? mm->tree.bail_reason : "unknown");
        return 0;
    }

    mm->indent = 1;
    if (!mt_walk(mm, mm->tree.root)) return 0;

    return mt_wstr(mm, "}\n\n");
}

/* ---- Builtin Scan ----
 * Walk every instruction in every block of a function and set the bit
 * in K->builtins for each thread-model opcode we see. This tells the
 * signature emitter which attributed parameters to synthesise. */

static void mt_scan(metal_module_t *mm, mtl_kern_t *K)
{
    const bir_module_t *M = mm->bir;
    const bir_func_t *F = &M->funcs[K->bir_func];
    uint32_t bg = 0;
    for (uint16_t bi = 0; bi < F->num_blocks && bg < 65536; bi++, bg++) {
        uint32_t bidx = F->first_block + bi;
        if (bidx >= M->num_blocks) break;
        const bir_block_t *B = &M->blocks[bidx];
        for (uint32_t ii = 0; ii < B->num_insts; ii++) {
            const bir_inst_t *I = &M->insts[B->first_inst + ii];
            switch (I->op) {
            case BIR_THREAD_ID:  K->builtins |= MTL_BI_TID;  break;
            case BIR_BLOCK_ID:   K->builtins |= MTL_BI_BID;  break;
            case BIR_BLOCK_DIM:  K->builtins |= MTL_BI_BDIM; break;
            case BIR_GRID_DIM:   K->builtins |= MTL_BI_GDIM; break;
            case BIR_SHARED_ALLOC: {
                uint32_t po;
                if (I->type >= M->num_types) break;
                if (M->types[I->type].kind != BIR_TYPE_PTR) break;
                po = M->types[I->type].inner;
                if (po >= M->num_types) break;
                if (M->types[po].kind == BIR_TYPE_ARRAY
                    && M->types[po].count == 0)
                    K->builtins |= MTL_BI_DSH;
                break;
            }
            default: break;
            }
        }
    }
}

/* ---- Parameter Extraction ----
 * Walk the entry block looking for BIR_PARAM instructions, in the same
 * pattern the NVIDIA backend uses, and copy each one's type into the
 * kernel descriptor. For pointer types we additionally lift the BIR
 * address space onto the parameter so the emitter can place the
 * correct MSL qualifier in front of it. */

static void mt_params(metal_module_t *mm, mtl_kern_t *K)
{
    const bir_module_t *M = mm->bir;
    const bir_func_t *F = &M->funcs[K->bir_func];
    if (F->first_block >= M->num_blocks) {
        K->num_params = 0;
        return;
    }
    const bir_block_t *entry = &M->blocks[F->first_block];
    uint16_t pi = 0;
    uint32_t pg = 64;
    for (uint32_t ii = 0; ii < entry->num_insts && pg > 0; ii++, pg--) {
        const bir_inst_t *I = &M->insts[entry->first_inst + ii];
        if (I->op != BIR_PARAM) continue;
        if (pi >= MTL_MAX_PARAMS) break;
        K->params[pi].name = 0;
        K->params[pi].type = I->type;
        const bir_type_t *PT = &M->types[I->type];
        if (PT->kind == BIR_TYPE_PTR) {
            K->params[pi].addrspace = PT->addrspace;
        } else {
            K->params[pi].addrspace = BIR_AS_PRIVATE;
        }
        K->params[pi].is_const = 0;
        pi++;
    }
    K->num_params = pi;
}

/* ---- metal_compile ----
 * Walk every function in the module, pick out the ones the user has
 * marked __global__ or __device__, and populate a mtl_kern_t for each.
 * Everything else, including host functions, is none of our business
 * and is skipped without comment. */

int metal_compile(const bir_module_t *bir, metal_module_t *mm)
{
    memset(mm, 0, sizeof(*mm));
    mm->bir = bir;

    for (uint32_t fi = 0; fi < bir->num_funcs; fi++) {
        const bir_func_t *F = &bir->funcs[fi];
        if (!(F->cuda_flags & (CUDA_GLOBAL | CUDA_DEVICE))) continue;
        if (mm->num_kerns >= MTL_MAX_KERNS) {
            mtno(BC_E545, "metal", "the total number of kernels and device functions",
                 (unsigned)MTL_MAX_KERNS);
            return BC_ERR_METAL;
        }

        mtl_kern_t *K = &mm->kerns[mm->num_kerns++];
        K->name              = F->name;
        K->bir_func          = fi;
        K->is_kern           = (F->cuda_flags & CUDA_GLOBAL) ? 1 : 0;
        K->num_params        = 0;
        K->builtins          = 0;
        K->launch_bounds_max = F->launch_bounds_max;
        K->launch_bounds_min = F->launch_bounds_min;
        memset(K->params, 0, sizeof(K->params));

        mt_params(mm, K);
        mt_scan(mm, K);
    }

    return BC_OK;
}

/* ---- metal_emit_msl ----
 * Lay down the MSL header, then for each kernel write its signature and
 * a placeholder body. The body content is intentionally minimal in this
 * first sitting, the point being to produce something the Metal
 * compiler will accept as syntactically valid while we go off and
 * write the actual instruction lowering. */

int metal_emit_msl(metal_module_t *mm, const char *path)
{
    mm->out_len = 0;

    if (!mt_wstr(mm,
        "/* Generated by Booth: Apple Metal backend.\n"
        " * Hand this MSL to Apple's Metal compiler via xcrun metal,\n"
        " * load the resulting .metallib at runtime, and dispatch.\n"
        " */\n\n"
        "#include <metal_stdlib>\n"
        "using namespace metal;\n\n")) return BC_ERR_METAL;

    if (!mttyps(mm)) return BC_ERR_METAL;

    {
        int proto = 0;
        for (uint32_t ki = 0; ki < mm->num_kerns; ki++) {
            const mtl_kern_t *K = &mm->kerns[ki];
            if (K->is_kern) continue;
            if (!mt_ksig(mm, K)) return BC_ERR_METAL;
            if (!mt_wstr(mm, ";\n")) return BC_ERR_METAL;
            proto = 1;
        }
        if (proto && !mt_wstr(mm, "\n")) return BC_ERR_METAL;
    }

    for (uint32_t ki = 0; ki < mm->num_kerns; ki++) {
        const mtl_kern_t *K = &mm->kerns[ki];
        if (!mt_ksig(mm, K)) return BC_ERR_METAL;
        if (!mt_kbody(mm, K)) return BC_ERR_METAL;
    }

    FILE *fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "metal: cannot open '%s' for writing\n", path);
        return BC_ERR_IO;
    }
    size_t w = fwrite(mm->out_buf, 1, mm->out_len, fp);
    fclose(fp);
    if (w != mm->out_len) {
        fprintf(stderr, "metal: short write to '%s'\n", path);
        return BC_ERR_IO;
    }

    fprintf(stderr, "wrote %s (%u bytes, %u kernels)\n",
            path, mm->out_len, mm->num_kerns);
    return BC_OK;
}
