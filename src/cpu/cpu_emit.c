/* cpu_emit.c -- BIR to x86-64.
 *
 * Every op loads its operands into RAX/RCX, does the work and writes the
 * answer back to the value's home. cpu_ra.c picks the homes, a register
 * where it can and a slot on the stack where it can't. With the
 * allocator off every value gets a slot.
 *
 * Calling convention is plain SysV: the kernel's params ride in
 * RDI/RSI/RDX/RCX/R8/R9, and the seventh onward spill to the caller's
 * stack at [rbp+16+...].
 *
 * The cheeky part is doing SIMT on a chip with no warps. A __global__
 * kernel has no hardware threads to fan out across, so we wrap its body
 * in a loop and run the threads one after the other. How many is
 * nthreads, a hidden arg the host tacks on after the real params, so
 * one call covers a whole block (block_id=0, grid_dim=1,
 * block_dim=nthreads). For a 1-D launch, set nthreads to the element
 * count and you're sorted. A `return` only finishes its own thread, so
 * it hops to the loop tail rather than leaving the function. Ordinary
 * non-__global__ functions skip the whole circus and return normally.
 *
 * Still on the list: more than one block per call, and obeying tl.load
 * masks. Until then, nthreads == element count and there's no ragged
 * tail to worry about. */

#include "cpu.h"
#include "backend.h"
#include "barracuda.h"
#include <string.h>

static void cpu_cap(cpu_mod_t *X,const char *what,unsigned lim){
    X->n_errs++;
    if(X->capr) return;
    X->capr=1;
    (void)be_fail(BC_E545,"cpu-x86-64",what,lim);
}
static void eb(cpu_mod_t *X, uint8_t b){
    if(X->codelen<CPU_CODE_MAX) X->code[X->codelen++]=b;
    else cpu_cap(X,"the code buffer",(unsigned)CPU_CODE_MAX);
}
static void ei32(cpu_mod_t *X, int32_t v){ eb(X,(uint8_t)v);eb(X,(uint8_t)(v>>8));eb(X,(uint8_t)(v>>16));eb(X,(uint8_t)(v>>24)); }
static void rexw(cpu_mod_t *X,int r,int rm){ uint8_t x=0x48; if(r>=8)x|=4; if(rm>=8)x|=1; eb(X,x); }
static void modrm(cpu_mod_t *X,int mod,int reg,int rm){ eb(X,(uint8_t)((mod<<6)|((reg&7)<<3)|(rm&7))); }
static void ld_slot(cpu_mod_t *X,int r,int32_t o){ rexw(X,r,X_RBP);eb(X,0x8B);modrm(X,2,r,X_RBP);ei32(X,o); }
static void st_slot(cpu_mod_t *X,int r,int32_t o){ rexw(X,r,X_RBP);eb(X,0x89);modrm(X,2,r,X_RBP);ei32(X,o); }
static void mov_imm(cpu_mod_t *X,int r,int64_t v){
    if (v==(int64_t)(int32_t)v){ rexw(X,0,r);eb(X,0xC7);modrm(X,3,0,r);ei32(X,(int32_t)v); return; }
    rexw(X,0,r);eb(X,(uint8_t)(0xB8|(r&7)));ei32(X,(int32_t)v);ei32(X,(int32_t)(v>>32));
}
static int32_t slot(cpu_mod_t *X,uint32_t i){ return X->slots[i]; }

/* ---- Moves between homes ---- */

/* Encodings from the Intel SDM volume 2 instruction pages: MOV r/m64,r64 is
 * REX.W + 89 /r, MOVAPS xmm1,xmm2 is NP 0F 28 /r, MOVD/MOVQ xmm,r/m is
 * 66 [REX.W] 0F 6E /r and the way back is 0F 7E /r with the xmm still in
 * ModRM:reg, MOVSS and MOVSD are F3 and F2 over 0F 10 /r to load and
 * 0F 11 /r to store. A REX goes after the mandatory prefix, section 2.2.1:
 * "the mandatory prefix must come before the REX so the REX prefix can
 * immediately precede the opcode or the escape byte". */
static void rexo(cpu_mod_t *X,int r,int rm){ uint8_t x=0x40; if(r>=8)x|=4; if(rm>=8)x|=1; if(x!=0x40) eb(X,x); }
static void mv_rr(cpu_mod_t *X,int d,int s){ if(d==s) return; rexw(X,s,d);eb(X,0x89);modrm(X,3,s,d); }
static void mv_r32(cpu_mod_t *X,int d,int s){ rexo(X,s,d);eb(X,0x89);modrm(X,3,s,d); }
static void mv_xx(cpu_mod_t *X,int d,int s){ if(d==s) return; rexo(X,d,s);eb(X,0x0F);eb(X,0x28);modrm(X,3,d,s); }
static void mv_xr(cpu_mod_t *X,int x,int r,int w){ eb(X,0x66); if(w) rexw(X,x,r); else rexo(X,x,r); eb(X,0x0F);eb(X,0x6E);modrm(X,3,x,r); }
static void mv_rx(cpu_mod_t *X,int r,int x,int w){ eb(X,0x66); if(w) rexw(X,x,r); else rexo(X,x,r); eb(X,0x0F);eb(X,0x7E);modrm(X,3,x,r); }
static void ld_xs(cpu_mod_t *X,int n,int32_t o,int is64){
    eb(X,is64?0xF2:0xF3);rexo(X,n,X_RBP);eb(X,0x0F);eb(X,0x10);modrm(X,2,n,X_RBP);ei32(X,o);
}

/* ---- 32-bit operand forms ---- */

/* No REX, so every write clears the upper half for free. RAX/RCX only. */
static void e32_movrr(cpu_mod_t *X,int d,int s){ eb(X,0x89);modrm(X,3,s,d); }
static void e32_movi(cpu_mod_t *X,int r,uint32_t v){ eb(X,(uint8_t)(0xB8+r));ei32(X,(int32_t)v); }
static void e32_shr(cpu_mod_t *X,int r,int n){ eb(X,0xC1);modrm(X,3,5,r);eb(X,(uint8_t)n); }
static void e32_shl(cpu_mod_t *X,int r,int n){ eb(X,0xC1);modrm(X,3,4,r);eb(X,(uint8_t)n); }
static void e32_andi(cpu_mod_t *X,int r,uint32_t v){ eb(X,0x81);modrm(X,3,4,r);ei32(X,(int32_t)v); }
static void e32_add(cpu_mod_t *X,int d,int s){ eb(X,0x01);modrm(X,3,s,d); }
static void e32_sub(cpu_mod_t *X,int d,int s){ eb(X,0x29);modrm(X,3,s,d); }
static void e32_or(cpu_mod_t *X,int d,int s){ eb(X,0x09);modrm(X,3,s,d); }
static void e32_imuli(cpu_mod_t *X,int d,int s,uint32_t v){ eb(X,0x69);modrm(X,3,d,s);ei32(X,(int32_t)v); }
static void e32_bsf(cpu_mod_t *X,int d,int s){ eb(X,0x0F);eb(X,0xBC);modrm(X,3,d,s); }
static void e32_bsr(cpu_mod_t *X,int d,int s){ eb(X,0x0F);eb(X,0xBD);modrm(X,3,d,s); }
static void e32_cmovz(cpu_mod_t *X,int d,int s){ eb(X,0x0F);eb(X,0x44);modrm(X,3,d,s); }
static void e32_bswap(cpu_mod_t *X,int r){ eb(X,0x0F);eb(X,(uint8_t)(0xC8+r)); }

/* SWAR rather than popcnt, which is SSE4.2 and would SIGILL on old kit.
 * Operand arrives in EAX, answer leaves in EAX. */
static void x86_popcount(cpu_mod_t *X)
{
    e32_movrr(X,X_RCX,X_RAX); e32_shr(X,X_RCX,1);
    e32_andi(X,X_RCX,0x55555555u); e32_sub(X,X_RAX,X_RCX);
    e32_movrr(X,X_RCX,X_RAX); e32_andi(X,X_RAX,0x33333333u);
    e32_shr(X,X_RCX,2); e32_andi(X,X_RCX,0x33333333u);
    e32_add(X,X_RAX,X_RCX);
    e32_movrr(X,X_RCX,X_RAX); e32_shr(X,X_RCX,4); e32_add(X,X_RAX,X_RCX);
    e32_andi(X,X_RAX,0x0F0F0F0Fu);
    e32_imuli(X,X_RAX,X_RAX,0x01010101u); e32_shr(X,X_RAX,24);
}

static void x86_brev(cpu_mod_t *X)
{
    static const uint32_t m[3] = { 0x55555555u, 0x33333333u, 0x0F0F0F0Fu };
    for (int i = 0; i < 3; i++) {
        int n = 1 << i;
        e32_movrr(X,X_RCX,X_RAX); e32_shr(X,X_RCX,n); e32_andi(X,X_RCX,m[i]);
        e32_andi(X,X_RAX,m[i]); e32_shl(X,X_RAX,n); e32_or(X,X_RAX,X_RCX);
    }
    e32_bswap(X,X_RAX);
}

/* Width of an integer result, in the only two sizes that matter to the
 * shifters and the divider: 64 for an i64, 32 for everything narrower.
 * Pointers and the rest fall through to 64, which is what they are. The
 * shift and divide ops are the ones that actually care, because a 64-bit
 * `>>` on a sign-extended i32 drags the sign bits down into the answer and
 * the xorwow RNG starts handing out the same number forever. */
static int int_w(const cpu_mod_t *X, uint32_t ty){
    if (ty<X->M->num_types && X->M->types[ty].kind==BIR_TYPE_INT)
        return X->M->types[ty].width>=64 ? 64 : 32;
    return 64;
}

static void load_val(cpu_mod_t *X,int reg,uint32_t v){
    if (BIR_VAL_IS_CONST(v)){
        uint32_t c=BIR_VAL_INDEX(v);
        if (c<X->M->num_consts && X->M->consts[c].kind==BIR_CONST_FLOAT){
            /* a float const's union holds a DOUBLE; grabbing its low 32 bits
             * as an int hands you garbage. Narrow to f32 and take those bits,
             * which is what a store or a bit-pattern shuffle actually wants. */
            uint32_t bits=0; float fv=(float)X->M->consts[c].d.fval; memcpy(&bits,&fv,4);
            mov_imm(X,reg,(int32_t)bits);
        } else {
            int64_t cv=c<X->M->num_consts?X->M->consts[c].d.ival:0;
            if (c<X->M->num_consts && int_w(X,X->M->consts[c].type)==32) cv=(int64_t)(int32_t)cv;
            mov_imm(X,reg,cv);
        }
    }
    else {
        uint32_t i=BIR_VAL_INDEX(v); uint8_t h=X->home[i];
        if (!(h&RA_HREG)) ld_slot(X,reg,slot(X,i));
        else if (h&RA_HXMM) mv_rx(X,reg,h&15,1);
        else mv_rr(X,reg,h&15);
    }
}

static void wrap32(cpu_mod_t *X,uint32_t ty){
    if (int_w(X,ty)==32){ rexw(X,X_RAX,X_RAX);eb(X,0x63);modrm(X,3,X_RAX,X_RAX); }
}

static int type_size(const cpu_mod_t *X,uint32_t ty){
    return (int)bir_bsz(X->M,ty,8);
}

static const char *tystr(const cpu_mod_t *X,uint32_t ty){
    static char buf[128];
    if (bir_type_str(X->M,ty,buf,(int)sizeof buf)<=0) buf[0]=0;
    return buf;
}

static int pointee_sz(cpu_mod_t *X,uint32_t ty){
    return (int)bir_gstr(X->M,ty,8);
}

/* type index of a value (const or inst result); 0 if unknown. */
static uint32_t val_type(const cpu_mod_t *X,uint32_t v){
    uint32_t i=BIR_VAL_INDEX(v);
    if (BIR_VAL_IS_CONST(v)) return i<X->M->num_consts?X->M->consts[i].type:0;
    return i<X->M->num_insts?X->M->insts[i].type:0;
}

/* pointee bit width of a pointer-typed value, default 32. A pointer to a
 * pointer stores 8 bytes, not 4: the inner PTR carries no width field, so
 * spot it by kind or the high half of the address quietly falls off and the
 * next dereference reads litter. */
static int pointee_bits(const cpu_mod_t *X,uint32_t v){
    uint32_t ty=val_type(X,v);
    if (ty<X->M->num_types && X->M->types[ty].kind==BIR_TYPE_PTR){
        uint32_t in=X->M->types[ty].inner;
        if (in<X->M->num_types && X->M->types[in].kind==BIR_TYPE_PTR) return 64;
        if (in<X->M->num_types && X->M->types[in].width) return (int)X->M->types[in].width;
    }
    return 32;
}

/* SysV hands float/double scalars in XMM0..7 and everything else (ints,
 * pointers) in RDI.. , each class counted on its own. So we have to know
 * which class a param is, or a float scalar like saxpy's alpha reads out
 * of the wrong register and the kernel quietly does nothing. */
static int param_is_float(const cpu_mod_t *X,const bir_func_t *F,uint16_t p){
    if (F->type>=X->M->num_types) return 0;
    const bir_type_t *t=&X->M->types[F->type];
    if (t->kind!=BIR_TYPE_FUNC || p>=t->num_fields) return 0;
    uint32_t pt=X->M->type_fields[t->count+p];
    if (pt>=X->M->num_types) return 0;
    int k=X->M->types[pt].kind;
    return k==BIR_TYPE_FLOAT || k==BIR_TYPE_BFLOAT;
}
static int param_is_f64(const cpu_mod_t *X,const bir_func_t *F,uint16_t p){
    if (F->type>=X->M->num_types) return 0;
    const bir_type_t *t=&X->M->types[F->type];
    if (t->kind!=BIR_TYPE_FUNC || p>=t->num_fields) return 0;
    uint32_t pt=X->M->type_fields[t->count+p];
    return pt<X->M->num_types && X->M->types[pt].width==64;
}
/* Width of an integer parameter, 0 if the param is not an integer. SysV
 * leaves the high half of a narrow int arg undefined, so the prologue uses
 * this to know which params need sign-extending into their slots. */
static int param_int_w(const cpu_mod_t *X,const bir_func_t *F,uint16_t p){
    if (F->type>=X->M->num_types) return 0;
    const bir_type_t *t=&X->M->types[F->type];
    if (t->kind!=BIR_TYPE_FUNC || p>=t->num_fields) return 0;
    uint32_t pt=X->M->type_fields[t->count+p];
    if (pt<X->M->num_types && X->M->types[pt].kind==BIR_TYPE_INT) return (int)X->M->types[pt].width;
    return 0;
}
/* store an incoming XMM arg straight into its frame slot (movss/movsd). */
static void st_xmm_slot(cpu_mod_t *X,int n,int32_t o,int is64){
    eb(X,is64?0xF2:0xF3);rexo(X,n,X_RBP);eb(X,0x0F);eb(X,0x11);modrm(X,2,n,X_RBP);ei32(X,o);
}

/* Write a result to wherever the allocator put it. Three flavours for the
 * three ways the ops leave an answer lying about: a whole GPR, an xmm, or
 * a float's bits sitting in the low half of a GPR. */
static void st_val(cpu_mod_t *X,int r,uint32_t i){
    uint8_t h=X->home[i];
    if (!(h&RA_HREG)) st_slot(X,r,slot(X,i));
    else if (h&RA_HXMM) mv_xr(X,h&15,r,1);
    else mv_rr(X,h&15,r);
}
static void st_fval(cpu_mod_t *X,int n,uint32_t i,int is64){
    uint8_t h=X->home[i];
    if (!(h&RA_HREG)) st_xmm_slot(X,n,slot(X,i),is64);
    else if (h&RA_HXMM) mv_xx(X,h&15,n);
    else mv_rx(X,h&15,n,1);
}
static void st_fbit(cpu_mod_t *X,int r,uint32_t i){
    uint8_t h=X->home[i];
    if (!(h&RA_HREG)){ eb(X,0x89);modrm(X,2,r,X_RBP);ei32(X,slot(X,i)); }
    else if (h&RA_HXMM) mv_xr(X,h&15,r,0);
    else mv_r32(X,h&15,r);
}

/* Load a float operand into xmm `xn`. A constant gets its bits parked in eax
 * and shuffled across with movd; a real value is a plain movss from its slot.
 * The old float ops read a constant operand straight out of slot 0, which is
 * to say out of whatever happened to be living there, so this is also the
 * quiet end of a bug. */
static void ld_fval(cpu_mod_t *X,int xn,uint32_t v){
    if (BIR_VAL_IS_CONST(v)){
        uint32_t c=BIR_VAL_INDEX(v); uint32_t bits=0;
        if (c<X->M->num_consts){ float fv=(float)X->M->consts[c].d.fval; memcpy(&bits,&fv,4); }
        mov_imm(X,X_RAX,(int32_t)bits);
        mv_xr(X,xn,X_RAX,0);                                           /* movd xn, eax */
    } else {
        uint32_t i=BIR_VAL_INDEX(v); uint8_t h=X->home[i];
        if (!(h&RA_HREG)) ld_xs(X,xn,slot(X,i),0);
        else if (h&RA_HXMM) mv_xx(X,xn,h&15);
        else mv_xr(X,xn,h&15,1);
    }
}

/* The raw 32 bits of a float operand in a GPR, zero-extended. Used by SELECT,
 * which blends two floats by their bit patterns and never has to know it was
 * floats it was choosing between. */
static void ld_fbits(cpu_mod_t *X,int r,uint32_t v){
    if (BIR_VAL_IS_CONST(v)){
        uint32_t c=BIR_VAL_INDEX(v); uint32_t bits=0;
        if (c<X->M->num_consts){ float fv=(float)X->M->consts[c].d.fval; memcpy(&bits,&fv,4); }
        eb(X,0xC7);modrm(X,3,0,r);ei32(X,(int32_t)bits);              /* mov r32, imm32 */
    } else {
        uint32_t i=BIR_VAL_INDEX(v); uint8_t h=X->home[i];
        if (!(h&RA_HREG)){ eb(X,0x8B);modrm(X,2,r,X_RBP);ei32(X,slot(X,i)); } /* mov r32, [rbp+slot] */
        else if (h&RA_HXMM) mv_rx(X,r,h&15,0);
        else mv_r32(X,r,h&15);
    }
}

/* Is this type a float kind? SELECT and a few others branch on it. */
static int is_float_ty(const cpu_mod_t *X,uint32_t ty){
    if (ty>=X->M->num_types) return 0;
    uint8_t k=X->M->types[ty].kind;
    return k==BIR_TYPE_FLOAT || k==BIR_TYPE_BFLOAT;
}

/* A float compare predicate, turned into the unsigned setcc condition that
 * matches ucomiss. NaN is assumed not to show up, except in UNE, where the
 * BIR_FCMP case reads the parity flag as well. */
static int fcmp_cc(uint8_t p){
    switch(p){
    case BIR_FCMP_OEQ: case BIR_FCMP_UEQ: return XCC_E;
    case BIR_FCMP_ONE: case BIR_FCMP_UNE: return XCC_NE;
    case BIR_FCMP_OLT: case BIR_FCMP_ULT: return XCC_B;
    case BIR_FCMP_OLE: case BIR_FCMP_ULE: return XCC_BE;
    case BIR_FCMP_OGT: case BIR_FCMP_UGT: return XCC_A;
    case BIR_FCMP_OGE: case BIR_FCMP_UGE: return XCC_AE;
    default: return XCC_NE;
    }
}

/* The type a value carries, and that type's bit width. The conversions need
 * to know both the size they are coming from and the size they are going to. */
static uint32_t val_type_x(const cpu_mod_t *X,uint32_t v){
    uint32_t i=BIR_VAL_INDEX(v);
    if (BIR_VAL_IS_CONST(v)) return i<X->M->num_consts?X->M->consts[i].type:0;
    return i<X->M->num_insts?X->M->insts[i].type:0;
}
static int ty_w(const cpu_mod_t *X,uint32_t ty){
    if (ty<X->M->num_types){ uint16_t w=X->M->types[ty].width; if(w) return (int)w;
        if (X->M->types[ty].kind==BIR_TYPE_PTR) return 64; }
    return 32;
}

/* Canonicalise rax by sign-extending up from a `w`-bit value, and the
 * zero-extending twin. The slot convention is sign-extended, so a freshly
 * narrowed or widened integer goes through one of these to stop the high
 * bits telling stories. */
static void sext_to(cpu_mod_t *X,int w){
    if (w>=64) return;
    if (w==32){ rexw(X,X_RAX,X_RAX);eb(X,0x63);modrm(X,3,X_RAX,X_RAX); }              /* movsxd rax,eax */
    else if (w==16){ rexw(X,X_RAX,X_RAX);eb(X,0x0F);eb(X,0xBF);modrm(X,3,X_RAX,X_RAX); } /* movsx rax,ax */
    else if (w==8){ rexw(X,X_RAX,X_RAX);eb(X,0x0F);eb(X,0xBE);modrm(X,3,X_RAX,X_RAX); }  /* movsx rax,al */
    else { rexw(X,0,X_RAX);eb(X,0x83);modrm(X,3,4,X_RAX);eb(X,1); }                    /* and rax,1 */
}
static void zext_to(cpu_mod_t *X,int w){
    if (w>=64) return;
    if (w==32){ eb(X,0x89);modrm(X,3,X_RAX,X_RAX); }                                  /* mov eax,eax */
    else if (w==16){ rexw(X,X_RAX,X_RAX);eb(X,0x0F);eb(X,0xB7);modrm(X,3,X_RAX,X_RAX); } /* movzx rax,ax */
    else if (w==8){ rexw(X,X_RAX,X_RAX);eb(X,0x0F);eb(X,0xB6);modrm(X,3,X_RAX,X_RAX); }  /* movzx rax,al */
    else { rexw(X,0,X_RAX);eb(X,0x83);modrm(X,3,4,X_RAX);eb(X,1); }                    /* and rax,1 */
}

/* Intern an external symbol name (sinf and the like), de-duplicated, and
 * hand back its index. The ELF writer reads these out as undefined globals
 * for the linker to chase down in libm. */
static uint32_t cpu_extsym(cpu_mod_t *X,const char *name){
    for (int i=0;i<X->n_extsym;i++) if(!strcmp(X->extsym[i],name)) return (uint32_t)i;
    if (X->n_extsym>=CPU_EXTSYM_MAX){
        cpu_cap(X,"external symbols",(unsigned)CPU_EXTSYM_MAX);
        return 0;
    }
    int idx=X->n_extsym++;
    size_t n=strlen(name); if(n>=CPU_EXTSYM_LEN) n=CPU_EXTSYM_LEN-1;
    memcpy(X->extsym[idx],name,n); X->extsym[idx][n]='\0';
    return (uint32_t)idx;
}

/* Align the stack to 16 and call an external symbol, leaving the rel32 for
 * the linker and a note in the reloc table. SysV insists on the alignment,
 * and a misaligned call into a function that uses an aligned move is a
 * segfault biding its time. Whatever the call wants in xmm0 must already be
 * there; whatever it returns comes back the same way. */
static void emit_call_ext(cpu_mod_t *X,const char *name){
    rexw(X,0,X_RSP);eb(X,0x83);modrm(X,3,4,X_RSP);eb(X,0xF0); /* and rsp,-16 */
    uint32_t sym=cpu_extsym(X,name);
    eb(X,0xE8);
    if (X->n_reloc<CPU_RELOC_MAX){ X->reloc[X->n_reloc].off=X->codelen; X->reloc[X->n_reloc].sym=sym; X->n_reloc++; }
    else cpu_cap(X,"relocations",(unsigned)CPU_RELOC_MAX);
    ei32(X,0);
}

/* A plain one-argument libm call: float operand in, float result out. */
static void call_libm1(cpu_mod_t *X,const char *name,uint32_t op0,uint32_t ix){
    ld_fval(X,X_XMM0,op0);
    emit_call_ext(X,name);
    st_fval(X,X_XMM0,ix,0);
}

/* incoming value of a phi for a given predecessor block (abs index). */
static uint32_t phi_incoming(const cpu_mod_t *X,const bir_inst_t *P,uint32_t pred){
    if (P->num_operands==BIR_OPERANDS_OVERFLOW){
        uint32_t st=P->operands[0],cnt=P->operands[1];
        for(uint32_t j=0;j+1<cnt;j+=2) if(X->M->extra_operands[st+j]==pred) return X->M->extra_operands[st+j+1];
    } else {
        for(uint32_t j=0;j+1<P->num_operands;j+=2) if(P->operands[j]==pred) return P->operands[j+1];
    }
    return BIR_VAL_NONE;
}

/* ---- Parallel moves ---- */

/* The phis of a block all happen at once, and so do the arguments of a
 * call, and once homes are registers one move's target can be another's
 * source. So the moves are gathered first and put in an order that reads
 * every source before it is overwritten.
 *
 * Same scheme as Boissinot et al., Revisiting Out-of-SSA Translation for
 * Correctness, Code Quality, and Efficiency, CGO 2009, section III-C: a
 * move is ready when nothing still to do reads its target, and when none
 * is ready what is left are circuits, each broken "with copy" into one
 * spare location. This is the plain quadratic search, not their
 * algorithm 1 with its loc and pred tables. */

static void loc_of(cpu_mod_t *X,uint32_t ix,uint8_t *k,int32_t *d){
    uint8_t h=X->home[ix];
    if (h&RA_HREG){ *k=(h&RA_HXMM)?PK_XMM:PK_GPR; *d=h&15; }
    else { *k=PK_SLOT; *d=slot(X,ix); }
}

static void pm_add(cpu_mod_t *X,uint8_t dk,int32_t d,uint32_t v){
    if (X->npm>=CPU_PMV_MAX){ cpu_cap(X,"moves on one edge",(unsigned)CPU_PMV_MAX); return; }
    cpu_pmv_t *m=&X->pm[X->npm++];
    m->dk=dk; m->d=d; m->done=0;
    if (BIR_VAL_IS_CONST(v)){ m->sk=PK_CON; m->s=v; }
    else { int32_t o=0; loc_of(X,BIR_VAL_INDEX(v),&m->sk,&o); m->s=(uint32_t)o; m->done=(m->sk==dk && o==d); }
}

static void pm_mov(cpu_mod_t *X,int dk,int32_t d,int sk,uint32_t s){
    int32_t o=(int32_t)s;
    if (sk==PK_CON){
        if (dk==PK_GPR) load_val(X,d,s);
        else if (dk==PK_XMM) ld_fval(X,d,s);
        else { load_val(X,X_RAX,s); st_slot(X,X_RAX,d); }
    } else if (dk==PK_GPR){
        if (sk==PK_GPR) mv_rr(X,d,o); else if (sk==PK_XMM) mv_rx(X,d,o,1); else ld_slot(X,d,o);
    } else if (dk==PK_XMM){
        if (sk==PK_GPR) mv_xr(X,d,o,1); else if (sk==PK_XMM) mv_xx(X,d,o); else ld_xs(X,d,o,1);
    } else {
        if (sk==PK_GPR) st_slot(X,o,d); else if (sk==PK_XMM) st_xmm_slot(X,o,d,1);
        else { ld_slot(X,X_RAX,o); st_slot(X,X_RAX,d); }
    }
}

/* tmp is a GPR nothing in the set reads or writes. Constants go last:
 * they read no location so they cannot be in anybody's way, and loading
 * one borrows rax. */
static void pm_run(cpu_mod_t *X,int tmp){
    uint32_t n=X->npm, left=0, g=2u*n+8u;
    for (uint32_t i=0;i<n;i++) if(!X->pm[i].done && X->pm[i].sk!=PK_CON) left++;
    while (left && g--){
        int did=0;
        for (uint32_t i=0;i<n;i++){
            cpu_pmv_t *m=&X->pm[i]; int blk=0;
            if (m->done || m->sk==PK_CON) continue;
            for (uint32_t j=0;j<n && !blk;j++){
                const cpu_pmv_t *q=&X->pm[j];
                if (j==i || q->done || q->sk==PK_CON) continue;
                if (q->sk==m->dk && (int32_t)q->s==m->d) blk=1;
            }
            if (blk) continue;
            pm_mov(X,m->dk,m->d,m->sk,m->s); m->done=1; left--; did=1;
        }
        if (did || !left) continue;
        for (uint32_t i=0;i<n;i++){
            cpu_pmv_t *m=&X->pm[i];
            if (m->done || m->sk==PK_CON) continue;
            pm_mov(X,PK_GPR,tmp,m->dk,(uint32_t)m->d);
            for (uint32_t j=0;j<n;j++){
                cpu_pmv_t *q=&X->pm[j];
                if (q->done || q->sk!=m->dk || (int32_t)q->s!=m->d) continue;
                q->sk=PK_GPR; q->s=(uint32_t)tmp;
            }
            break;
        }
    }
    for (uint32_t i=0;i<n;i++){
        cpu_pmv_t *m=&X->pm[i];
        if (!m->done && m->sk==PK_CON) pm_mov(X,m->dk,m->d,m->sk,m->s);
    }
    X->npm=0;
}

/* Lower phis on the edge pred->succ: move each phi's incoming value into
 * its home before the branch. Phis sit at the head of a block (mem2reg
 * step7), so stop at the first non-phi. The moves go out as one parallel
 * set, so a phi whose source is another phi in the same block (the swap
 * idiom) reads the old value, as it should. */
static void emit_phi_copies(cpu_mod_t *X,uint32_t succ,uint32_t pred){
    if (succ>=X->M->num_blocks) return;
    const bir_block_t *B=&X->M->blocks[succ];
    X->npm=0;
    for(uint32_t i=0;i<B->num_insts;i++){
        uint32_t ix=B->first_inst+i; const bir_inst_t *P=&X->M->insts[ix];
        if(P->op!=BIR_PHI) break;
        uint32_t v=phi_incoming(X,P,pred);
        if(v==BIR_VAL_NONE) continue;
        uint8_t k=0; int32_t d=0; loc_of(X,ix,&k,&d);
        pm_add(X,k,d,v);
    }
    pm_run(X,X_RCX);
}

/* ---- What the allocator may hand out ---- */

/* rax, rcx, rdx and xmm0 to xmm2 stay out of it. They are what every op
 * below already computes in, so idiv, the shifts through cl, cmpxchg and
 * the rest never find somebody's value sitting where they need to work.
 *
 * Callee-saved are rbx and r12 to r15, from the System V AMD64 psABI
 * (version 1.0) section 3.2.1: "Registers %rbp, %rbx and %r12 through %r15
 * belong to the calling function and the called function is required to
 * preserve their values." Its figure 3.4 marks every xmm register as not
 * preserved, so a float that has to outlive a call lives in the frame. */
static const uint8_t x86_call[BIR_OP_COUNT] = {
    [BIR_CALL]=1, [BIR_SIN]=1, [BIR_COS]=1, [BIR_EXP2]=1, [BIR_LOG2]=1
};
static const ra_tgt_t x86_tgt = {
    .f = {
        { .n=11, .reg={X_RSI,X_RDI,8,9,10,11,X_RBX,12,13,14,15},
          .csav=(1u<<X_RBX)|(1u<<12)|(1u<<13)|(1u<<14)|(1u<<15) },
        { .n=13, .reg={3,4,5,6,7,8,9,10,11,12,13,14,15}, .csav=0 }
    },
    .call = x86_call
};

/* A home that is a register or the frame offset given, for the two values
 * the thread loop keeps for itself. */
static void ld_hs(cpu_mod_t *X,int r,uint8_t h,int32_t o){ if(h&RA_HREG) mv_rr(X,r,h&15); else ld_slot(X,r,o); }
static void st_hs(cpu_mod_t *X,int r,uint8_t h,int32_t o){ if(h&RA_HREG) mv_rr(X,h&15,r); else st_slot(X,r,o); }

/* Where param p lives as a BIR value. The params need not sit next to each
 * other, an alloca can land between two of them, so look each up by its
 * index the way rv64_emit.c does. */
static uint32_t par_ix(const cpu_mod_t *X,const bir_func_t *F,uint16_t p){
    if (F->num_blocks==0) return BIR_VAL_NONE;
    const bir_block_t *B=&X->M->blocks[F->first_block];
    for (uint32_t i=0;i<B->num_insts;i++){
        uint32_t ix=B->first_inst+i;
        if (X->M->insts[ix].op==BIR_PARAM && X->M->insts[ix].subop==p) return ix;
    }
    return BIR_VAL_NONE;
}

static void x86_epi(cpu_mod_t *X,uint32_t used,const int32_t *cso){
    for (int r=0;r<16;r++) if((used>>r)&1u) ld_slot(X,r,cso[r]);
    rexw(X,X_RSP,X_RBP);eb(X,0x89);modrm(X,3,X_RBP,X_RSP);eb(X,0x5D);eb(X,0xC3);
}

/* RET sites that must branch to the thread loop's continue point rather
 * than leave the function. A return inside a kernel ends one thread. */
#define CPU_RET_MAX 256

static void bfix(cpu_mod_t *X,uint32_t blk){
    if(X->n_fix<CPU_FIX_MAX){ X->fix[X->n_fix].off=X->codelen; X->fix[X->n_fix].blk=blk; X->n_fix++; }
    else cpu_cap(X,"branch fixups",(unsigned)CPU_FIX_MAX);
    ei32(X,0);
}

/* Point the rel32 at off to here. */
static void jhere(cpu_mod_t *X,uint32_t off){
    uint32_t r=X->codelen-(off+4);
    if(off+4>CPU_CODE_MAX) return;
    for(int k=0;k<4;k++) X->code[off+(uint32_t)k]=(uint8_t)(r>>(8*k));
}

static void cpu_func(cpu_mod_t *X,const bir_func_t *F){
    /* Where this function lands in .text. The frame pre-pass below emits no
     * code, so codelen here is already the address a caller will jump to. */
    X->func_off[(uint32_t)(F - X->M->funcs)] = X->codelen;
    /* One slot per BIR value index, spanning params and every block
     * inst. Params are signature insts 0..num_params-1; block insts
     * follow. Single pass so nothing aliases. */
    /* Frame allocator: decrement-then-assign, so every allocation claims
     * [new_off, old_off) and nothing overlaps. An 8-byte value slot per
     * inst; alloca/shared-alloc also reserve a backing region sized from
     * the pointee type. The body loop walks insts in this same order, so a
     * running counter pairs each alloca with its region offset. */
    int is_kernel=(F->cuda_flags&CUDA_GLOBAL)!=0;
    ra_res_t rr; memset(&rr,0,sizeof rr);
    if (X->ra) (void)cpu_ra(X->M,F,&x86_tgt,X->home,X->hst,CPU_HST_MAX,&rr);
    int32_t off=0;
    off-=8; int32_t junk_off=off;
    off-=8; int32_t tid_off=off;
    off-=8; int32_t ntid_off=off;
    int na=0;
    for (uint16_t b=0;b<F->num_blocks;b++){
        const bir_block_t*B=&X->M->blocks[F->first_block+b];
        for(uint32_t i=0;i<B->num_insts;i++){
            uint32_t ix=B->first_inst+i;
            const bir_inst_t*I=&X->M->insts[ix];
            /* A value with a register needs no slot. A param keeps one
             * anyway, the prologue parks it there on the way in, and a
             * kernel's thread_id and block_dim are the loop's own two. */
            if (is_kernel && I->op==BIR_THREAD_ID) X->slots[ix]=tid_off;
            else if (is_kernel && I->op==BIR_BLOCK_DIM) X->slots[ix]=ntid_off;
            else if (!(X->home[ix]&RA_HREG) || I->op==BIR_PARAM){ off-=8; X->slots[ix]=off; }
            if ((I->op==BIR_ALLOCA||I->op==BIR_SHARED_ALLOC) && na>=CPU_ALLOCA_MAX)
                cpu_cap(X,"stack allocations",(unsigned)CPU_ALLOCA_MAX);
            if ((I->op==BIR_ALLOCA||I->op==BIR_SHARED_ALLOC) && na<CPU_ALLOCA_MAX){
                uint32_t pte=(I->type<X->M->num_types)?X->M->types[I->type].inner:0;
                int sz=type_size(X,pte);
                if(!sz){ (void)be_fail(BC_E540,"cpu-x86-64","alloca",tystr(X,pte)); X->n_errs++; }
                int aln=1<<(I->subop&31); if(aln<8)aln=8;
                sz=(sz+7)&~7; if(sz<8)sz=8;
                off-=sz; off&=-aln; X->alloca_off[na++]=off;
            }
        }
    }
    int na_emit=0;
    /* The thread loop lives here. A kernel runs its body once per
     * thread_id, counting up to ntid (the hidden trailing arg). block_id
     * and grid_dim stay 0 and 1 because one call is one block for now.
     * tid and ntid get their own frame slots, tucked below the values. */
    uint32_t csu=rr.used[RA_INT]&x86_tgt.f[RA_INT].csav;
    int32_t cso[16]; memset(cso,0,sizeof cso);
    for (int r=0;r<16;r++) if((csu>>r)&1u){ off-=8; cso[r]=off; }
    /* kath run calls libm through the Windows CRT when that is the host,
     * and a Windows callee owns the four stack slots above its return
     * address. Microsoft's x64 stack usage page: "these 4 stack locations
     * are effectively owned by the called function ... Thus the caller may
     * not save information in this region of stack across a function
     * call." So the bottom four slots of the frame stay empty. */
    off-=32;
    uint32_t retfix[CPU_RET_MAX]; int n_ret=0;
    eb(X,0x55); rexw(X,X_RBP,X_RSP);eb(X,0x89);modrm(X,3,X_RSP,X_RBP);
    int32_t frame=((-off+15)&~15)+8;
    rexw(X,0,X_RSP);eb(X,0x81);modrm(X,3,5,X_RSP);ei32(X,frame);
    for (int r=0;r<16;r++) if((csu>>r)&1u) st_slot(X,r,cso[r]);
    /* Walk the args in order, splitting by SysV class: ints/pointers come
     * out of the GPRs, floats out of XMM, each on its own counter, and
     * anything past the registers spills to the caller's stack in arg
     * order. The hidden nthreads (kernels only) rides along as one more
     * integer arg on the end. */
    {
        static const int areg[6]={X_RDI,X_RSI,X_RDX,X_RCX,8,9};
        int gi=0, xi=0; int32_t stk=16;
        uint16_t total=(uint16_t)(F->num_params + (is_kernel?1:0));
        /* A param is a BIR_PARAM in the entry block, so the body
         * reads it by its GLOBAL value index. Once a device helper sits ahead
         * of this function that index is not the local p, so store the incoming
         * arg to the same slot the body will read, not to slots[p]. A param
         * the passes deleted has no slot, and its arg goes to a spare one. */
        for (uint16_t p=0;p<total;p++){
            int isf=(p<F->num_params) && param_is_float(X,F,p);
            uint32_t pix=(p<F->num_params)?par_ix(X,F,p):BIR_VAL_NONE;
            int32_t dest=(p>=F->num_params)?ntid_off:(pix!=BIR_VAL_NONE)?X->slots[pix]:junk_off;
            if (isf){
                if (xi<8) st_xmm_slot(X,xi++,dest,param_is_f64(X,F,p));
                else { rexw(X,X_RAX,X_RBP);eb(X,0x8B);modrm(X,2,X_RAX,X_RBP);ei32(X,stk); st_slot(X,X_RAX,dest); stk+=8; }
            } else {
                int pw=(p<F->num_params)?param_int_w(X,F,p):0;
                int narrow=(pw>0 && pw<64);
                if (gi<6){
                    if (narrow){
                        rexw(X,areg[gi],X_RAX);eb(X,0x89);modrm(X,3,areg[gi],X_RAX); /* mov rax, arg */
                        sext_to(X,pw); st_slot(X,X_RAX,dest); gi++;
                    } else st_slot(X,areg[gi++],dest);
                } else {
                    rexw(X,X_RAX,X_RBP);eb(X,0x8B);modrm(X,2,X_RAX,X_RBP);ei32(X,stk); /* mov rax, [rbp+stk] */
                    if (narrow) sext_to(X,pw);
                    st_slot(X,X_RAX,dest); stk+=8; gi++;
                }
            }
        }
    }
    /* Every arg is in its slot now and the arg registers are free, so the
     * params the allocator gave a register can be fetched in any order. */
    {
        for (uint16_t p=0;p<F->num_params;p++){
            uint32_t pix=par_ix(X,F,p);
            uint8_t h=(pix!=BIR_VAL_NONE)?X->home[pix]:0;
            if (!(h&RA_HREG)) continue;
            if (h&RA_HXMM) ld_xs(X,h&15,X->slots[pix],1);
            else ld_slot(X,h&15,X->slots[pix]);
        }
        if (rr.ntid&RA_HREG) ld_slot(X,rr.ntid&15,ntid_off);
    }
    /* Two passes over the same switch. The first runs what the allocator
     * hoisted, in the order it gave, ahead of the thread loop. The second
     * is the body, stepping over those. */
    uint32_t loop_head=0,jge_fix=0;
    for (int ph=0;ph<2;ph++){
    if (ph && is_kernel){
        mov_imm(X,X_RAX,0); st_hs(X,X_RAX,rr.tid,tid_off);            /* tid = 0 */
        loop_head=X->codelen;
        ld_hs(X,X_RAX,rr.tid,tid_off); ld_hs(X,X_RCX,rr.ntid,ntid_off);
        rexw(X,X_RCX,X_RAX);eb(X,0x39);modrm(X,3,X_RCX,X_RAX);       /* cmp tid,ntid */
        eb(X,0x0F);eb(X,0x8D); jge_fix=X->codelen; ei32(X,0);        /* jge loop_end (patched) */
    }
    for (uint16_t b=0;b<(ph?F->num_blocks:(uint16_t)(rr.nhst!=0u));b++){
        const bir_block_t*B=&X->M->blocks[F->first_block+b]; if(ph) X->blk_off[F->first_block+b]=X->codelen;
        for (uint32_t i=0;i<(ph?B->num_insts:rr.nhst);i++){ uint32_t ix=ph?B->first_inst+i:X->hst[i]; const bir_inst_t*I=&X->M->insts[ix];
        if (ph && (X->home[ix]&RA_HOIST)) continue;
        switch(I->op){
        case BIR_PARAM: break; /* materialized once in the prologue (ld_arg), outside the thread loop */
        case BIR_ALLOCA: case BIR_SHARED_ALLOC: /* value = pointer to the reserved frame region */
            if (na_emit<CPU_ALLOCA_MAX){ rexw(X,X_RAX,X_RBP);eb(X,0x8D);modrm(X,2,X_RAX,X_RBP);ei32(X,X->alloca_off[na_emit++]); st_val(X,X_RAX,ix); }
            else cpu_cap(X,"stack allocations",(unsigned)CPU_ALLOCA_MAX);
            break;
        case BIR_THREAD_ID: if(!is_kernel){ mov_imm(X,X_RAX,0); st_val(X,X_RAX,ix); } break; /* in a kernel it is the loop counter itself */
        case BIR_BLOCK_ID: mov_imm(X,X_RAX,0); st_val(X,X_RAX,ix); break;
        case BIR_BLOCK_DIM: if(!is_kernel){ mov_imm(X,X_RAX,1); st_val(X,X_RAX,ix); } break; /* and this the loop bound */
        case BIR_GRID_DIM: mov_imm(X,X_RAX,1); st_val(X,X_RAX,ix); break;
        case BIR_ADD: load_val(X,X_RAX,I->operands[0]);load_val(X,X_RCX,I->operands[1]);rexw(X,X_RCX,X_RAX);eb(X,0x01);modrm(X,3,X_RCX,X_RAX);wrap32(X,I->type);st_val(X,X_RAX,ix);break;
        case BIR_SUB: load_val(X,X_RAX,I->operands[0]);load_val(X,X_RCX,I->operands[1]);rexw(X,X_RCX,X_RAX);eb(X,0x29);modrm(X,3,X_RCX,X_RAX);wrap32(X,I->type);st_val(X,X_RAX,ix);break;
        case BIR_MUL: load_val(X,X_RAX,I->operands[0]);load_val(X,X_RCX,I->operands[1]);eb(X,0x48);eb(X,0x0F);eb(X,0xAF);modrm(X,3,X_RAX,X_RCX);wrap32(X,I->type);st_val(X,X_RAX,ix);break;
        /* mul-hi: one-operand widening mul (48 F7 /4) puts high 64 in RDX */
        case BIR_UMULHI:
            load_val(X,X_RAX,I->operands[0]);load_val(X,X_RCX,I->operands[1]);
            if (int_w(X,I->type)==64){ eb(X,0x48);eb(X,0xF7);modrm(X,3,4,X_RCX); }
            else { eb(X,0xF7);modrm(X,3,4,X_RCX); rexw(X,X_RDX,X_RDX);eb(X,0x63);modrm(X,3,X_RDX,X_RDX); }
            st_val(X,X_RDX,ix);break;

        /* ---- Bit counting ---- */
        case BIR_POPCOUNT: case BIR_CTZ: case BIR_CLZ: case BIR_BREV: {
            if (int_w(X,val_type_x(X,I->operands[0])) != 32) {
                (void)be_fail(BC_E541,"cpu-x86-64",
                              "bit counting at a width other than 32");
                X->n_errs++; break;
            }
            load_val(X,X_RAX,I->operands[0]);
            e32_movrr(X,X_RAX,X_RAX);   /* drop whatever the slot's top half held */
            if (I->op==BIR_POPCOUNT) x86_popcount(X);
            else if (I->op==BIR_BREV) x86_brev(X);
            else if (I->op==BIR_CTZ) {
                e32_movi(X,X_RCX,32); e32_bsf(X,X_RAX,X_RAX); e32_cmovz(X,X_RAX,X_RCX);
            } else {
                /* bsr gives the top set bit, so clz is 31 minus it, and the
                 * -1 for zero lands on 32. */
                e32_movi(X,X_RCX,0xFFFFFFFFu);
                e32_bsr(X,X_RAX,X_RAX); e32_cmovz(X,X_RAX,X_RCX);
                e32_movi(X,X_RCX,31); e32_sub(X,X_RCX,X_RAX);
                e32_movrr(X,X_RAX,X_RCX);
            }
            st_val(X,X_RAX,ix); break;
        }

        /* ---- integer bitwise (width-agnostic, plain 64-bit) ---- */
        case BIR_AND: load_val(X,X_RAX,I->operands[0]);load_val(X,X_RCX,I->operands[1]);rexw(X,X_RCX,X_RAX);eb(X,0x21);modrm(X,3,X_RCX,X_RAX);st_val(X,X_RAX,ix);break;
        case BIR_OR:  load_val(X,X_RAX,I->operands[0]);load_val(X,X_RCX,I->operands[1]);rexw(X,X_RCX,X_RAX);eb(X,0x09);modrm(X,3,X_RCX,X_RAX);st_val(X,X_RAX,ix);break;
        case BIR_XOR: load_val(X,X_RAX,I->operands[0]);load_val(X,X_RCX,I->operands[1]);rexw(X,X_RCX,X_RAX);eb(X,0x31);modrm(X,3,X_RCX,X_RAX);st_val(X,X_RAX,ix);break;

        /* ---- shifts (count in cl). Narrow shifts run 32-bit and
         * sign-extend the answer back to canonical 64, so the high bits stop
         * lying. ext picks shl(4)/shr(5)/sar(7). ---- */
        case BIR_SHL: case BIR_LSHR: case BIR_ASHR: {
            int ext=(I->op==BIR_SHL)?4:(I->op==BIR_LSHR)?5:7;
            load_val(X,X_RAX,I->operands[0]); load_val(X,X_RCX,I->operands[1]);
            if (int_w(X,I->type)==64){ rexw(X,0,X_RAX);eb(X,0xD3);modrm(X,3,ext,X_RAX); }
            else { eb(X,0xD3);modrm(X,3,ext,X_RAX); rexw(X,X_RAX,X_RAX);eb(X,0x63);modrm(X,3,X_RAX,X_RAX); }
            st_val(X,X_RAX,ix); break; }

        /* ---- signed divide/remainder. cqo/cdq sign-fills the high
         * half, idiv leaves quotient in rax and remainder in rdx. A narrow
         * result gets sign-extended back. (Divide by zero traps, same as the
         * hardware; the kernels are expected to guard their divisors.) ---- */
        case BIR_SDIV: case BIR_SREM: {
            int w64=(int_w(X,I->type)==64);
            load_val(X,X_RAX,I->operands[0]); load_val(X,X_RCX,I->operands[1]);
            if (w64){ eb(X,0x48);eb(X,0x99); rexw(X,0,X_RCX);eb(X,0xF7);modrm(X,3,7,X_RCX); }
            else { eb(X,0x99); eb(X,0xF7);modrm(X,3,7,X_RCX); }
            if (I->op==BIR_SREM){ rexw(X,X_RDX,X_RAX);eb(X,0x89);modrm(X,3,X_RDX,X_RAX); }
            if (!w64){ rexw(X,X_RAX,X_RAX);eb(X,0x63);modrm(X,3,X_RAX,X_RAX); }
            st_val(X,X_RAX,ix); break; }

        /* ---- unsigned divide/remainder. rdx cleared, div leaves
         * quotient in rax, remainder in rdx; the narrow result is naturally
         * zero-extended, which is exactly what an unsigned 32-bit wants. ---- */
        case BIR_UDIV: case BIR_UREM: {
            int w64=(int_w(X,I->type)==64);
            load_val(X,X_RAX,I->operands[0]); load_val(X,X_RCX,I->operands[1]);
            if (w64){ eb(X,0x48);eb(X,0x31);modrm(X,3,X_RDX,X_RDX); rexw(X,0,X_RCX);eb(X,0xF7);modrm(X,3,6,X_RCX); }
            else { eb(X,0x31);modrm(X,3,X_RDX,X_RDX); eb(X,0xF7);modrm(X,3,6,X_RCX); }
            if (I->op==BIR_UREM){ rexw(X,X_RDX,X_RAX);eb(X,0x89);modrm(X,3,X_RDX,X_RAX); }
            if (!w64){ rexw(X,X_RAX,X_RAX);eb(X,0x63);modrm(X,3,X_RAX,X_RAX); }
            st_val(X,X_RAX,ix); break; }
        case BIR_GEP: { int sz=pointee_sz(X,I->type); uint32_t fo=0;
            if (bir_fgep(X->M,I,8,&fo)) { mov_imm(X,X_RCX,(int64_t)fo); }
            else {
                if(!sz){ (void)be_fail(BC_E540,"cpu-x86-64","gep",tystr(X,I->type)); X->n_errs++; break; }
                load_val(X,X_RCX,I->operands[1]); mov_imm(X,X_RAX,sz); eb(X,0x48);eb(X,0x0F);eb(X,0xAF);modrm(X,3,X_RCX,X_RAX);
            }
            load_val(X,X_RAX,I->operands[0]); rexw(X,X_RCX,X_RAX);eb(X,0x01);modrm(X,3,X_RCX,X_RAX); st_val(X,X_RAX,ix); break; }
        case BIR_LOAD: { load_val(X,X_RAX,I->operands[0]); /* addr in rax */
            const bir_type_t *t=(I->type<X->M->num_types)?&X->M->types[I->type]:0;
            int isflt=t&&(t->kind==BIR_TYPE_FLOAT||t->kind==BIR_TYPE_BFLOAT);
            int w=t?(int)t->width:32;
            if (t && t->kind==BIR_TYPE_PTR) w=64;  /* a loaded pointer is 8 bytes, not a sign-extended 4 */
            /* C integers are signed, so sign-extend to 64 bits. Skip this
             * and a negative int reads back as a giant positive one, and
             * every 64-bit compare downstream quietly lies. Floats stay a
             * 32-bit zero-extend: the bits only flow on to movss, which
             * reads the low 32 and ignores the rest. */
            if (isflt)        { eb(X,0x8B);modrm(X,0,X_RAX,X_RAX); }                       /* mov eax,[rax] */
            else if (w==64)   { rexw(X,X_RAX,X_RAX);eb(X,0x8B);modrm(X,0,X_RAX,X_RAX); }   /* mov rax,[rax] */
            else if (w==16)   { rexw(X,X_RAX,X_RAX);eb(X,0x0F);eb(X,0xBF);modrm(X,0,X_RAX,X_RAX); } /* movsx rax,word[rax] */
            else if (w==8||w==1){ rexw(X,X_RAX,X_RAX);eb(X,0x0F);eb(X,0xBE);modrm(X,0,X_RAX,X_RAX); } /* movsx rax,byte[rax] */
            else              { rexw(X,X_RAX,X_RAX);eb(X,0x63);modrm(X,0,X_RAX,X_RAX); }   /* movsxd rax,dword[rax] */
            st_val(X,X_RAX,ix); break; }
        case BIR_STORE: { load_val(X,X_RAX,I->operands[0]); load_val(X,X_RCX,I->operands[1]); /* val in rax, addr in rcx */
            int w=pointee_bits(X,I->operands[1]); /* store width = pointee of the address */
            if (w==64)      { rexw(X,X_RAX,X_RCX);eb(X,0x89);modrm(X,0,X_RAX,X_RCX); }   /* mov [rcx],rax */
            else if (w==16) { eb(X,0x66);eb(X,0x89);modrm(X,0,X_RAX,X_RCX); }            /* mov [rcx],ax  */
            else if (w==8||w==1){ eb(X,0x88);modrm(X,0,X_RAX,X_RCX); }                   /* mov [rcx],al  */
            else            { eb(X,0x89);modrm(X,0,X_RAX,X_RCX); }                        /* mov [rcx],eax (32-bit, incl f32) */
            break; }
        /* ---- float arithmetic. ops[0] -> xmm0, ops[1] -> xmm1, and
         * the op leaves the answer in xmm0. addss/subss/mulss/divss. ---- */
        case BIR_FADD: case BIR_FSUB: case BIR_FMUL: case BIR_FDIV: {
            uint8_t op=(I->op==BIR_FADD)?0x58:(I->op==BIR_FSUB)?0x5C:(I->op==BIR_FMUL)?0x59:0x5E;
            ld_fval(X,X_XMM0,I->operands[0]); ld_fval(X,X_XMM1,I->operands[1]);
            eb(X,0xF3);eb(X,0x0F);eb(X,op);modrm(X,3,X_XMM0,X_XMM1);
            st_fval(X,X_XMM0,ix,0); break; }

        /* ---- float min/max. maxss/minss; NaN handling is the
         * hardware's (returns the second operand), good enough sans NaN. ---- */
        case BIR_FMAX: case BIR_FMIN: {
            uint8_t op=(I->op==BIR_FMAX)?0x5F:0x5D;
            ld_fval(X,X_XMM0,I->operands[0]); ld_fval(X,X_XMM1,I->operands[1]);
            eb(X,0xF3);eb(X,0x0F);eb(X,op);modrm(X,3,X_XMM0,X_XMM1);
            st_fval(X,X_XMM0,ix,0); break; }

        /* ---- float remainder the scenic route, a - trunc(a/b)*b, since
         * x86 never did grow a frem instruction and was not about to start
         * on our account. ---- */
        case BIR_FREM: {
            ld_fval(X,X_XMM0,I->operands[0]); ld_fval(X,X_XMM1,I->operands[1]);
            eb(X,0x0F);eb(X,0x28);modrm(X,3,X_XMM2,X_XMM0);                 /* movaps xmm2,xmm0 (a) */
            eb(X,0xF3);eb(X,0x0F);eb(X,0x5E);modrm(X,3,X_XMM0,X_XMM1);      /* divss xmm0,xmm1 (a/b) */
            eb(X,0xF3);eb(X,0x0F);eb(X,0x2C);modrm(X,3,X_RAX,X_XMM0);       /* cvttss2si eax,xmm0 (trunc) */
            eb(X,0xF3);eb(X,0x0F);eb(X,0x2A);modrm(X,3,X_XMM0,X_RAX);       /* cvtsi2ss xmm0,eax */
            eb(X,0xF3);eb(X,0x0F);eb(X,0x59);modrm(X,3,X_XMM0,X_XMM1);      /* mulss xmm0,xmm1 (*b) */
            eb(X,0x0F);eb(X,0x28);modrm(X,3,X_XMM1,X_XMM2);                 /* movaps xmm1,xmm2 (a) */
            eb(X,0xF3);eb(X,0x0F);eb(X,0x5C);modrm(X,3,X_XMM1,X_XMM0);      /* subss xmm1,xmm0 (a - ...) */
            st_fval(X,X_XMM1,ix,0); break; }

        /* ---- float compare -> i1. ucomiss sets the unsigned flags,
         * setcc reads them, movzx widens the bool. ---- */
        case BIR_FCMP: {
            ld_fval(X,X_XMM0,I->operands[0]); ld_fval(X,X_XMM1,I->operands[1]);
            eb(X,0x0F);eb(X,0x2E);modrm(X,3,X_XMM0,X_XMM1);                 /* ucomiss xmm0,xmm1 */
            int cc=fcmp_cc(I->subop);
            eb(X,0x0F);eb(X,(uint8_t)(0x90+cc));modrm(X,3,0,X_RAX);         /* setcc al */
            if (I->subop==BIR_FCMP_UNE){                    /* NaN sets ZF and PF */
                eb(X,0x0F);eb(X,0x9A);modrm(X,3,0,X_RCX);                   /* setp cl */
                eb(X,0x08);modrm(X,3,X_RCX,X_RAX); }                        /* or al,cl */
            rexw(X,0,X_RAX);eb(X,0x0F);eb(X,0xB6);modrm(X,3,X_RAX,X_RAX);   /* movzx rax,al */
            st_val(X,X_RAX,ix); break; }

        /* ---- select. cond ? a : b. Integers ride cmov; floats get
         * blended by their bits, so cmov works on those too without xmm ever
         * hearing about the choice. ---- */
        case BIR_SELECT: {
            if (is_float_ty(X,I->type)){
                ld_fbits(X,X_RAX,I->operands[2]); ld_fbits(X,X_RCX,I->operands[1]);
                load_val(X,X_RDX,I->operands[0]);
                rexw(X,X_RDX,X_RDX);eb(X,0x85);modrm(X,3,X_RDX,X_RDX);      /* test rdx,rdx */
                eb(X,0x0F);eb(X,0x45);modrm(X,3,X_RAX,X_RCX);              /* cmovnz eax,ecx */
                st_fbit(X,X_RAX,ix);              /* mov [rbp+s],eax */
            } else {
                load_val(X,X_RAX,I->operands[2]); load_val(X,X_RCX,I->operands[1]);
                load_val(X,X_RDX,I->operands[0]);
                rexw(X,X_RDX,X_RDX);eb(X,0x85);modrm(X,3,X_RDX,X_RDX);      /* test rdx,rdx */
                rexw(X,X_RAX,X_RCX);eb(X,0x0F);eb(X,0x45);modrm(X,3,X_RAX,X_RCX); /* cmovnz rax,rcx */
                st_val(X,X_RAX,ix);
            }
            break; }

        /* ---- integer width / sign changes. Truncate canonicalises
         * to the result width; sext/zext widen from the source width. ---- */
        case BIR_TRUNC: load_val(X,X_RAX,I->operands[0]); sext_to(X,ty_w(X,I->type)); st_val(X,X_RAX,ix); break;
        case BIR_SEXT:  load_val(X,X_RAX,I->operands[0]); sext_to(X,ty_w(X,val_type_x(X,I->operands[0]))); st_val(X,X_RAX,ix); break;
        case BIR_ZEXT:  load_val(X,X_RAX,I->operands[0]); zext_to(X,ty_w(X,val_type_x(X,I->operands[0]))); st_val(X,X_RAX,ix); break;

        /* ---- int <-> float. cvtsi2ss takes the sign-extended 64-bit
         * value (unsigned zero-extends first); cvttss2si truncates toward
         * zero, the way CUDA's (int)f does. ---- */
        case BIR_SITOFP: load_val(X,X_RAX,I->operands[0]);
            /* read the source at its own width: a 32-bit int arrives with its
             * high half undefined (SysV does not sign-extend args), so a
             * 64-bit cvtsi2ss would read it as a giant unsigned. cvtsi2ss off
             * eax takes the i32 honestly. */
            eb(X,0xF3); if(ty_w(X,val_type_x(X,I->operands[0]))>32) rexw(X,X_XMM0,X_RAX);
            eb(X,0x0F);eb(X,0x2A);modrm(X,3,X_XMM0,X_RAX);
            st_fval(X,X_XMM0,ix,0); break;
        case BIR_UITOFP: load_val(X,X_RAX,I->operands[0]); zext_to(X,ty_w(X,val_type_x(X,I->operands[0])));
            eb(X,0xF3);rexw(X,X_XMM0,X_RAX);eb(X,0x0F);eb(X,0x2A);modrm(X,3,X_XMM0,X_RAX);
            st_fval(X,X_XMM0,ix,0); break;
        case BIR_FPTOSI: ld_fval(X,X_XMM0,I->operands[0]);
            eb(X,0xF3);rexw(X,X_RAX,X_XMM0);eb(X,0x0F);eb(X,0x2C);modrm(X,3,X_RAX,X_XMM0);
            sext_to(X,ty_w(X,I->type)); st_val(X,X_RAX,ix); break;
        case BIR_FPTOUI: ld_fval(X,X_XMM0,I->operands[0]);
            eb(X,0xF3);rexw(X,X_RAX,X_XMM0);eb(X,0x0F);eb(X,0x2C);modrm(X,3,X_RAX,X_XMM0);
            zext_to(X,ty_w(X,I->type)); st_val(X,X_RAX,ix); break;

        /* ---- float width. BIR floats are f32, so f32<->f32 is a
         * copy; a real f64 or f16 is a later sitting. ---- */
        case BIR_FPEXT: case BIR_FPTRUNC: ld_fval(X,X_XMM0,I->operands[0]); st_fval(X,X_XMM0,ix,0); break;

        /* ---- reinterpret the bits (32-bit), and pointer<->int. ---- */
        case BIR_BITCAST: {
            uint32_t srct=val_type_x(X,I->operands[0]);
            if (is_float_ty(X,srct)) ld_fbits(X,X_RAX,I->operands[0]); else load_val(X,X_RAX,I->operands[0]);
            if (is_float_ty(X,I->type)){ st_fbit(X,X_RAX,ix); }
            else { sext_to(X,ty_w(X,I->type)); st_val(X,X_RAX,ix); }
            break; }
        case BIR_PTRTOINT: load_val(X,X_RAX,I->operands[0]); if(ty_w(X,I->type)<64) sext_to(X,ty_w(X,I->type)); st_val(X,X_RAX,ix); break;
        case BIR_INTTOPTR: load_val(X,X_RAX,I->operands[0]); st_val(X,X_RAX,ix); break;

        /* ---- Math the chip already knows. sqrt and round are single
         * instructions; abs just wipes the sign bit out of the bits; rcp and
         * rsqrt are an honest 1.0 / x rather than the fast-and-loose
         * approximations, because a reactor is a poor place to be roughly
         * right. ---- */
        case BIR_SQRT: ld_fval(X,X_XMM0,I->operands[0]);
            eb(X,0xF3);eb(X,0x0F);eb(X,0x51);modrm(X,3,X_XMM0,X_XMM0);      /* sqrtss xmm0,xmm0 */
            st_fval(X,X_XMM0,ix,0); break;
        case BIR_FABS: ld_fbits(X,X_RAX,I->operands[0]);
            eb(X,0x25);ei32(X,0x7FFFFFFF);                                 /* and eax,0x7FFFFFFF */
            st_fbit(X,X_RAX,ix); break;            /* mov [rbp+s],eax */
        case BIR_RCP:
            mov_imm(X,X_RAX,0x3F800000);eb(X,0x66);eb(X,0x0F);eb(X,0x6E);modrm(X,3,X_XMM0,X_RAX); /* xmm0=1.0f */
            ld_fval(X,X_XMM1,I->operands[0]);
            eb(X,0xF3);eb(X,0x0F);eb(X,0x5E);modrm(X,3,X_XMM0,X_XMM1);      /* divss xmm0,xmm1 */
            st_fval(X,X_XMM0,ix,0); break;
        case BIR_RSQ:
            ld_fval(X,X_XMM1,I->operands[0]);
            eb(X,0xF3);eb(X,0x0F);eb(X,0x51);modrm(X,3,X_XMM1,X_XMM1);      /* sqrtss xmm1,xmm1 */
            mov_imm(X,X_RAX,0x3F800000);eb(X,0x66);eb(X,0x0F);eb(X,0x6E);modrm(X,3,X_XMM0,X_RAX);
            eb(X,0xF3);eb(X,0x0F);eb(X,0x5E);modrm(X,3,X_XMM0,X_XMM1);      /* divss xmm0,xmm1 */
            st_fval(X,X_XMM0,ix,0); break;
        case BIR_FLOOR: case BIR_CEIL: case BIR_FTRUNC: case BIR_RNDNE: {
            uint8_t mode=(I->op==BIR_FLOOR)?1:(I->op==BIR_CEIL)?2:(I->op==BIR_FTRUNC)?3:0;
            ld_fval(X,X_XMM0,I->operands[0]);
            eb(X,0x66);eb(X,0x0F);eb(X,0x3A);eb(X,0x0A);modrm(X,3,X_XMM0,X_XMM0);eb(X,mode); /* roundss */
            st_fval(X,X_XMM0,ix,0); break; }

        /* ---- Transcendentals the chip does not do in one instruction, so
         * they go out to libm and the linker earns its keep. sin and cos
         * arrive in turns (the frontend pre-scales by 1/2pi for the GPU's
         * hardware sin), and libm wants radians, so wind the 2pi back in
         * first. exp2 and log2 are already in the units libm uses. ---- */
        case BIR_SIN: case BIR_COS: {
            const char *fn=(I->op==BIR_SIN)?"sinf":"cosf";
            ld_fval(X,X_XMM0,I->operands[0]);
            mov_imm(X,X_RAX,0x40C90FDB);                                /* 2pi as f32 */
            eb(X,0x66);eb(X,0x0F);eb(X,0x6E);modrm(X,3,X_XMM1,X_RAX);   /* movd xmm1,2pi */
            eb(X,0xF3);eb(X,0x0F);eb(X,0x59);modrm(X,3,X_XMM0,X_XMM1);  /* mulss xmm0,xmm1 */
            emit_call_ext(X,fn);
            st_fval(X,X_XMM0,ix,0); break; }
        case BIR_EXP2: call_libm1(X,"exp2f", I->operands[0], ix); break;
        case BIR_LOG2: call_libm1(X,"log2f", I->operands[0], ix); break;

        /* ---- Atomics. The SIMT loop runs one thread at a time, so an
         * atomic is a load, an op, and a store, handing back the old value
         * the way CUDA promises. No lock prefix: there is nobody else in the
         * building to race. ---- */
        case BIR_ATOMIC_ADD: case BIR_ATOMIC_SUB: case BIR_ATOMIC_AND:
        case BIR_ATOMIC_OR:  case BIR_ATOMIC_XOR: case BIR_ATOMIC_MIN:
        case BIR_ATOMIC_MAX: case BIR_ATOMIC_XCHG: {
            int w64=(int_w(X,I->type)==64);
            load_val(X,X_RCX,I->operands[0]);
            load_val(X,X_RDX,I->operands[1]);
            if (w64) rexw(X,X_RAX,X_RCX);
            eb(X,0x8B);modrm(X,0,X_RAX,X_RCX);                 /* old = *addr */
            if (!w64) sext_to(X,32);
            st_val(X,X_RAX,ix);                                /* result = old */
            uint8_t aop=(I->op==BIR_ATOMIC_ADD)?0x01:(I->op==BIR_ATOMIC_SUB)?0x29:
                        (I->op==BIR_ATOMIC_AND)?0x21:(I->op==BIR_ATOMIC_OR)?0x09:
                        (I->op==BIR_ATOMIC_XOR)?0x31:0x00;
            if (aop){ if(w64)rexw(X,X_RDX,X_RAX); eb(X,aop);modrm(X,3,X_RDX,X_RAX); }
            else if (I->op==BIR_ATOMIC_XCHG){ if(w64)rexw(X,X_RDX,X_RAX); eb(X,0x89);modrm(X,3,X_RDX,X_RAX); }
            else { uint8_t cc=(I->op==BIR_ATOMIC_MIN)?0x4F:0x4C;       /* cmovg / cmovl */
                   if(w64){rexw(X,X_RDX,X_RAX);} eb(X,0x39);modrm(X,3,X_RDX,X_RAX);
                   if(w64){rexw(X,X_RAX,X_RDX);} eb(X,0x0F);eb(X,cc);modrm(X,3,X_RAX,X_RDX); }
            if (w64) rexw(X,X_RAX,X_RCX);
            eb(X,0x89);modrm(X,0,X_RAX,X_RCX);                 /* *addr = new */
            break; }
        case BIR_ATOMIC_CAS: {
            int w64=(int_w(X,I->type)==64);
            load_val(X,X_RCX,I->operands[0]);
            load_val(X,X_RAX,I->operands[1]);                  /* expected */
            load_val(X,X_RDX,I->operands[2]);                  /* new */
            if (w64) rexw(X,X_RDX,X_RCX);
            eb(X,0x0F);eb(X,0xB1);modrm(X,0,X_RDX,X_RCX);      /* cmpxchg [rcx],edx -> eax=old */
            if (!w64) sext_to(X,32);
            st_val(X,X_RAX,ix); break; }
        case BIR_ATOMIC_LOAD: {
            int w64=(int_w(X,I->type)==64);
            load_val(X,X_RCX,I->operands[0]);
            if (w64) rexw(X,X_RAX,X_RCX);
            eb(X,0x8B);modrm(X,0,X_RAX,X_RCX);
            if (!w64) sext_to(X,32);
            st_val(X,X_RAX,ix); break; }
        case BIR_ATOMIC_STORE: {
            int w64=(int_w(X,val_type_x(X,I->operands[1]))==64);
            load_val(X,X_RCX,I->operands[0]);
            load_val(X,X_RAX,I->operands[1]);
            if (w64) rexw(X,X_RAX,X_RCX);
            eb(X,0x89);modrm(X,0,X_RAX,X_RCX); break; }

        /* ---- Barriers: one thread, nothing to wait for. ---- */
        case BIR_BARRIER: case BIR_BARRIER_GROUP: break;

        /* ---- Warp primitives, degenerate at a single lane: a shuffle hands
         * back the lane's own value, a ballot is just this lane's bit, a vote
         * is the predicate itself. ---- */
        case BIR_SHFL: case BIR_SHFL_UP: case BIR_SHFL_DOWN: case BIR_SHFL_XOR:
        case BIR_BALLOT: case BIR_VOTE_ANY: case BIR_VOTE_ALL:
            load_val(X,X_RAX,I->operands[1]); st_val(X,X_RAX,ix); break;
        case BIR_ICMP: { load_val(X,X_RAX,I->operands[0]);load_val(X,X_RCX,I->operands[1]); rexw(X,X_RCX,X_RAX);eb(X,0x39);modrm(X,3,X_RCX,X_RAX); int cc; switch(I->subop){ case BIR_ICMP_EQ:cc=XCC_E;break; case BIR_ICMP_NE:cc=XCC_NE;break; case BIR_ICMP_SLT:cc=XCC_L;break; case BIR_ICMP_SLE:cc=XCC_LE;break; case BIR_ICMP_SGT:cc=XCC_G;break; case BIR_ICMP_SGE:cc=XCC_GE;break; case BIR_ICMP_ULT:cc=XCC_B;break; case BIR_ICMP_ULE:cc=XCC_BE;break; case BIR_ICMP_UGT:cc=XCC_A;break; case BIR_ICMP_UGE:cc=XCC_AE;break; default:cc=XCC_NE;break; } eb(X,0x0F);eb(X,(uint8_t)(0x90+cc));modrm(X,3,0,X_RAX); rexw(X,0,X_RAX);eb(X,0x0F);eb(X,0xB6);modrm(X,3,X_RAX,X_RAX); st_val(X,X_RAX,ix); break; }
        case BIR_BR: { uint32_t cur=F->first_block+b; emit_phi_copies(X,I->operands[0],cur); eb(X,0xE9); bfix(X,I->operands[0]); break; }
        case BIR_BR_COND: { uint32_t cur=F->first_block+b;
            load_val(X,X_RAX,I->operands[0]); rexw(X,0,X_RAX);eb(X,0x85);modrm(X,3,X_RAX,X_RAX); /* test cond */
            eb(X,0x0F);eb(X,0x84); uint32_t jefix=X->codelen; ei32(X,0); /* je -> false_pad (patched below) */
            emit_phi_copies(X,I->operands[1],cur); /* true edge */
            eb(X,0xE9); bfix(X,I->operands[1]);
            jhere(X,jefix);
            emit_phi_copies(X,I->operands[2],cur); /* false edge */
            eb(X,0xE9); bfix(X,I->operands[2]); break; }
        /* ---- A compare per case. The phi copies may use rax, but they only
         * run once a case has matched, so the next compare still finds the
         * value there. ---- */
        case BIR_SWITCH: { uint32_t cur=F->first_block+b, cv=bir_oper(X->M,I,0), dt=bir_oper(X->M,I,1);
            uint32_t nops=(I->num_operands==BIR_OPERANDS_OVERFLOW)?I->operands[1]:I->num_operands;
            int w64=(int_w(X,val_type(X,cv))==64);
            load_val(X,X_RAX,cv);
            for (uint32_t j=2;j+1<nops;j+=2){
                uint32_t tg=bir_oper(X->M,I,j+1);
                load_val(X,X_RCX,bir_oper(X->M,I,j));
                if (w64) rexw(X,X_RCX,X_RAX);
                eb(X,0x39);modrm(X,3,X_RCX,X_RAX);                            /* cmp rax,rcx */
                eb(X,0x0F);eb(X,0x85); uint32_t nx=X->codelen; ei32(X,0);     /* jne -> next case */
                emit_phi_copies(X,tg,cur); eb(X,0xE9); bfix(X,tg);
                jhere(X,nx);
            }
            emit_phi_copies(X,dt,cur); eb(X,0xE9); bfix(X,dt); break; }
        case BIR_PHI: break; /* resolved by predecessor edge-copies */
        case BIR_RET:
            if (is_kernel){ /* return = this thread is done; jump to loop continue */
                eb(X,0xE9); if(n_ret<CPU_RET_MAX) retfix[n_ret++]=X->codelen;
                else cpu_cap(X,"kernel return sites",(unsigned)CPU_RET_MAX);
                ei32(X,0);
            } else { /* plain function: inline epilogue (a RET block need not be last) */
                if(I->num_operands){
                    /* a float goes back in xmm0, which is where the call site looks for it */
                    if (is_float_ty(X,val_type_x(X,I->operands[0]))) ld_fval(X,X_XMM0,I->operands[0]);
                    else load_val(X,X_RAX,I->operands[0]);
                }
                x86_epi(X,csu,cso);
            }
            break;
        case BIR_CALL: {
            /* Device function call. op[0] is the callee's function index, op[1..]
             * the arguments, dropped into the SysV registers the callee already
             * reads its params from. Each is classed by the callee's signature:
             * a float rides an xmm, an int or pointer a gpr. The allocator keeps
             * anything still wanted afterwards out of the caller-saved set, so
             * the call clobbering it costs nothing. The arguments go across as
             * one parallel set, since one may be sitting in the register
             * another is bound for. */
            uint32_t callee=bir_oper(X->M,I,0);
            const bir_func_t *cF=(callee<X->M->num_funcs)?&X->M->funcs[callee]:0;
            static const int iarg[6]={X_RDI,X_RSI,X_RDX,X_RCX,8,9};
            int gi=0,xi=0,over=0;
            uint32_t nops=(I->num_operands==BIR_OPERANDS_OVERFLOW)?I->operands[1]:I->num_operands;
            X->npm=0;
            for (uint32_t a=1;a<nops;a++){
                uint32_t av=bir_oper(X->M,I,a);
                if (cF && param_is_float(X,cF,(uint16_t)(a-1))){ if(xi<8) pm_add(X,PK_XMM,xi++,av); else over=1; }
                else { if(gi<6) pm_add(X,PK_GPR,iarg[gi++],av); else over=1; }
            }
            if (over){
                (void)be_fail(BC_E541,"cpu-x86-64",
                              "a device call with more arguments than the registers hold");
                X->n_errs++; X->npm=0; break;
            }
            pm_run(X,X_RAX);
            rexw(X,0,X_RSP);eb(X,0x83);modrm(X,3,4,X_RSP);eb(X,0xF0);   /* and rsp,-16 */
            eb(X,0xE8);                                                  /* call rel32 (patched once every func_off is known) */
            if (X->n_callfix<CPU_FIX_MAX){ X->callfix[X->n_callfix].off=X->codelen; X->callfix[X->n_callfix].func=callee; X->n_callfix++; }
            else cpu_cap(X,"call fixups",(unsigned)CPU_FIX_MAX);
            ei32(X,0);
            if (is_float_ty(X,I->type)){ int w64=(I->type<X->M->num_types&&X->M->types[I->type].width==64); st_fval(X,X_XMM0,ix,w64); }
            else st_val(X,X_RAX,ix);
            break; }
        case BIR_INLINE_ASM:
            (void)be_fail(BC_E541,"cpu-x86-64",
                          "inline asm, which Booth binds for PTX only");
            X->n_errs++; break;
        case BIR_TRAP: eb(X,0x0F);eb(X,0x0B); break;
        case BIR_UNREACHABLE: eb(X,0x0F);eb(X,0x0B); break;
        case BIR_FNREF:
            (void)be_fail(BC_E541,"cpu-x86-64",
                          "taking the address of a device function");
            X->n_errs++; break;
        case BIR_PRINTF:
            (void)be_fail(BC_E541,"cpu-x86-64",
                          "device printf, which needs a data section to hold "
                          "the format string");
            X->n_errs++; break;
        case BIR_MMA: case BIR_MFRG:
            (void)be_fail(BC_E541,"cpu-x86-64","warp-collective mma");
            X->n_errs++; break;
        default:
            (void)be_fail(BC_E542,"cpu-x86-64",bir_op_name(I->op));
            X->n_errs++; break;
        }}
    }
    }
    if (is_kernel){
        uint32_t loop_cont=X->codelen;
        ld_hs(X,X_RAX,rr.tid,tid_off); rexw(X,0,X_RAX);eb(X,0x83);modrm(X,3,0,X_RAX);eb(X,1); st_hs(X,X_RAX,rr.tid,tid_off); /* tid++ */
        eb(X,0xE9); { int32_t r=(int32_t)loop_head-(int32_t)(X->codelen+4); ei32(X,r); }                            /* jmp loop_head */
        uint32_t loop_end=X->codelen;
        { int32_t r=(int32_t)loop_end-(int32_t)(jge_fix+4); X->code[jge_fix]=(uint8_t)r;X->code[jge_fix+1]=(uint8_t)(r>>8);X->code[jge_fix+2]=(uint8_t)(r>>16);X->code[jge_fix+3]=(uint8_t)(r>>24); }
        for(int k=0;k<n_ret;k++){ int32_t r=(int32_t)loop_cont-(int32_t)(retfix[k]+4); uint32_t o=retfix[k]; X->code[o]=(uint8_t)r;X->code[o+1]=(uint8_t)(r>>8);X->code[o+2]=(uint8_t)(r>>16);X->code[o+3]=(uint8_t)(r>>24); }
    }
    x86_epi(X,csu,cso);
    /* patch branch rel32: target block offset - (fixup_end) */
    for(int k=0;k<X->n_fix;k++){ uint32_t bo=X->blk_off[X->fix[k].blk]; int32_t rel=(int32_t)bo-(int32_t)(X->fix[k].off+4); uint32_t o=X->fix[k].off; X->code[o]=(uint8_t)rel;X->code[o+1]=(uint8_t)(rel>>8);X->code[o+2]=(uint8_t)(rel>>16);X->code[o+3]=(uint8_t)(rel>>24); } X->n_fix=0;
}

void cpu_init(cpu_mod_t *X,const bir_module_t *M){ memset(X,0,sizeof(*X)); X->M=M; }
int cpu_emit(cpu_mod_t *X){
    for(uint32_t f=0;f<X->M->num_funcs;f++) cpu_func(X,&X->M->funcs[f]);
    /* Every function has landed, so every call hole can be filled now:
     * rel32 = where the callee starts - (the byte after the rel32). */
    for(int k=0;k<X->n_callfix;k++){
        uint32_t site=X->callfix[k].off;
        uint32_t tgt=(X->callfix[k].func<X->M->num_funcs)?X->func_off[X->callfix[k].func]:site;
        int32_t rel=(int32_t)tgt-(int32_t)(site+4);
        X->code[site]=(uint8_t)rel;X->code[site+1]=(uint8_t)(rel>>8);
        X->code[site+2]=(uint8_t)(rel>>16);X->code[site+3]=(uint8_t)(rel>>24);
    }
    return 0;
}
