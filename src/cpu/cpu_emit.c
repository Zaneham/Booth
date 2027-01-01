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
#include "cx.h"
#include "backend.h"
#include "barracuda.h"
#include <math.h>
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
static void pat32(cpu_mod_t *X,uint32_t o,int32_t v){
    if(o>CPU_CODE_MAX-4u) return;
    X->code[o]=(uint8_t)v; X->code[o+1]=(uint8_t)(v>>8); X->code[o+2]=(uint8_t)(v>>16); X->code[o+3]=(uint8_t)(v>>24);
}
static void ei32(cpu_mod_t *X, int32_t v){ eb(X,(uint8_t)v);eb(X,(uint8_t)(v>>8));eb(X,(uint8_t)(v>>16));eb(X,(uint8_t)(v>>24)); }
static void rexw(cpu_mod_t *X,int r,int rm){ uint8_t x=0x48; if(r>=8)x|=4; if(rm>=8)x|=1; eb(X,x); }
static void modrm(cpu_mod_t *X,int mod,int reg,int rm){ eb(X,(uint8_t)((mod<<6)|((reg&7)<<3)|(rm&7))); }
static void ld_slot(cpu_mod_t *X,int r,int32_t o){ rexw(X,r,X_RBP);eb(X,0x8B);modrm(X,2,r,X_RBP);ei32(X,o); }
static void st_slot(cpu_mod_t *X,int r,int32_t o){ rexw(X,r,X_RBP);eb(X,0x89);modrm(X,2,r,X_RBP);ei32(X,o); }
/* Windows maps a stack one page at a time: only a touch of the page just
 * below moves the guard, a store further down is a crash. So read a word of
 * every page the frame covers, from the top. */
static void touch(cpu_mod_t *X,int32_t frame){
    for (int32_t o=4096;o<=frame;o+=4096){
        eb(X,0x85);modrm(X,2,X_RAX,X_RBP);ei32(X,-o); /* test [rbp-o], eax */
    }
}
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

static void e32_addi(cpu_mod_t *X,int r,uint32_t v){ eb(X,0x81);modrm(X,3,0,r);ei32(X,(int32_t)v); }
static void e32_ori(cpu_mod_t *X,int r,uint32_t v){ eb(X,0x81);modrm(X,3,1,r);ei32(X,(int32_t)v); }
static void e32_cmpi(cpu_mod_t *X,int r,uint32_t v){ eb(X,0x81);modrm(X,3,7,r);ei32(X,(int32_t)v); }
static uint32_t j8(cpu_mod_t *X,uint8_t op){ eb(X,op);eb(X,0);return X->codelen; }
static void j8x(cpu_mod_t *X,uint32_t a){ if(a && a<=CPU_CODE_MAX && X->codelen-a<128u) X->code[a-1]=(uint8_t)(X->codelen-a); }


#define HF_RND 0u
#define HF_BRN 1u
#define HF_UNP 2u
#define HF_PCK 3u
#define HF_DOT 4u
#define HF_N   CPU_NHLP

#define J8_B  0x72
#define J8_AE 0x73
#define J8_A  0x77
#define J8_MP 0xEB

static void hf_in(cpu_mod_t *X){
    mv_rx(X,X_RAX,X_XMM0,0); e32_movrr(X,X_RCX,X_RAX);
    e32_andi(X,X_RCX,0x80000000u); e32_andi(X,X_RAX,0x7FFFFFFFu);
}
static void hf_op(cpu_mod_t *X,uint32_t k,uint8_t op){
    e32_movi(X,X_RDX,k); mv_xr(X,X_XMM1,X_RDX,0);
    eb(X,0xF3);eb(X,0x0F);eb(X,op);modrm(X,3,X_XMM0,X_XMM1);
}
static void hf_even(cpu_mod_t *X,int n){
    e32_movrr(X,X_RDX,X_RAX); e32_shr(X,X_RDX,n); e32_andi(X,X_RDX,1u);
    e32_add(X,X_RAX,X_RDX); e32_addi(X,X_RAX,(1u<<(n-1))-1u); e32_andi(X,X_RAX,~((1u<<n)-1u));
}
static void hf_rnd(cpu_mod_t *X,int bf){
    uint32_t nan, sub=0, ok[3]={0,0,0};
    hf_in(X);
    e32_cmpi(X,X_RAX,0x7F800000u); nan=j8(X,J8_A);
    if (bf) { hf_even(X,16); }
    else {
        e32_cmpi(X,X_RAX,0x38800000u); sub=j8(X,J8_B);
        hf_even(X,13);
        e32_cmpi(X,X_RAX,0x47800000u); ok[0]=j8(X,J8_B);
        e32_movi(X,X_RAX,0x7F800000u);
    }
    ok[1]=j8(X,J8_MP);
    j8x(X,nan); e32_ori(X,X_RAX,0x00400000u);
    if (!bf) {
        ok[2]=j8(X,J8_MP);
        j8x(X,sub); mv_xr(X,X_XMM0,X_RAX,0);
        hf_op(X,0x3F000000u,0x58); hf_op(X,0x3F000000u,0x5C);
        mv_rx(X,X_RAX,X_XMM0,0);
    }
    for (int i=0;i<3;i++) j8x(X,ok[i]);
    e32_or(X,X_RAX,X_RCX); mv_xr(X,X_XMM0,X_RAX,0); eb(X,0xC3);
}
static void hf_unp(cpu_mod_t *X){
    uint32_t inf, sub, ok[2];
    e32_movrr(X,X_RCX,X_RAX); e32_andi(X,X_RCX,0x8000u); e32_shl(X,X_RCX,16);
    e32_andi(X,X_RAX,0x7FFFu);
    e32_cmpi(X,X_RAX,0x7C00u); inf=j8(X,J8_AE);
    e32_cmpi(X,X_RAX,0x0400u); sub=j8(X,J8_B);
    e32_shl(X,X_RAX,13); e32_addi(X,X_RAX,0x38000000u); ok[0]=j8(X,J8_MP);
    j8x(X,inf); e32_shl(X,X_RAX,13); e32_addi(X,X_RAX,0x70000000u); ok[1]=j8(X,J8_MP);
    j8x(X,sub);
    eb(X,0xF3);eb(X,0x0F);eb(X,0x2A);modrm(X,3,X_XMM0,X_RAX);
    hf_op(X,0x33800000u,0x59); mv_rx(X,X_RAX,X_XMM0,0);
    j8x(X,ok[0]); j8x(X,ok[1]);
    e32_or(X,X_RAX,X_RCX); mv_xr(X,X_XMM0,X_RAX,0); eb(X,0xC3);
}
static void hf_pck(cpu_mod_t *X){
    uint32_t inf, sub, ok[2];
    hf_in(X); e32_shr(X,X_RCX,16);
    e32_cmpi(X,X_RAX,0x7F800000u); inf=j8(X,J8_AE);
    e32_cmpi(X,X_RAX,0x38800000u); sub=j8(X,J8_B);
    e32_addi(X,X_RAX,0xC8000000u); e32_shr(X,X_RAX,13); ok[0]=j8(X,J8_MP);
    j8x(X,inf); e32_shr(X,X_RAX,13); e32_andi(X,X_RAX,0x3FFu); e32_ori(X,X_RAX,0x7C00u); ok[1]=j8(X,J8_MP);
    j8x(X,sub); mv_xr(X,X_XMM0,X_RAX,0); hf_op(X,0x4B800000u,0x59);
    eb(X,0xF3);eb(X,0x0F);eb(X,0x2C);modrm(X,3,X_RAX,X_XMM0);
    j8x(X,ok[0]); j8x(X,ok[1]);
    e32_or(X,X_RAX,X_RCX); eb(X,0xC3);
}
static void cfix(cpu_mod_t *X,uint32_t fn){
    eb(X,0xE8);
    if (X->n_callfix<CPU_CFX_MAX){ X->callfix[X->n_callfix].off=X->codelen; X->callfix[X->n_callfix].func=fn; X->n_callfix++; }
    else cpu_cap(X,"call fixups",(unsigned)CPU_CFX_MAX);
    ei32(X,0);
}
static void hcall(cpu_mod_t *X,uint32_t h){ X->hlpu|=1u<<h; cfix(X,CPU_HLP+h); }
static void hf_dot(cpu_mod_t *X){
#if CX_X64
    const unsigned char *p=(const unsigned char *)(uintptr_t)cx_dotv;
    for (const unsigned char *q=p;q<cx_dote;q++) eb(X,*q);
#else
    cpu_cap(X,"routines for another CPU",0u);
#endif
}
static void x86_hlps(cpu_mod_t *X){
    for (uint32_t h=0;h<HF_N;h++){
        if (!((X->hlpu>>h)&1u)) continue;
        if (h==HF_DOT) while (X->codelen&31u) eb(X,0xCC);
        X->hlp[h]=X->codelen;
        if (h==HF_DOT) hf_dot(X); else if (h==HF_UNP) hf_unp(X); else if (h==HF_PCK) hf_pck(X); else hf_rnd(X,h==HF_BRN);
    }
}

static float hf_cst(double v,int bf){
    int e=0; double q;
    if (v==0.0 || v!=v || fabs(v)>1e300) return (float)v;
    (void)frexp(v,&e);
    if (bf) q=ldexp(1.0,(e<-125?-125:e)-8);
    else    q=ldexp(1.0,(e<-13?-13:e)-11);
    v=nearbyint(v/q)*q;
    if (!bf && fabs(v)>65504.0) return v<0.0?-HUGE_VALF:HUGE_VALF;
    return (float)v;
}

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

static int ty_f64(const cpu_mod_t *X,uint32_t ty){
    return ty<X->M->num_types && X->M->types[ty].kind==BIR_TYPE_FLOAT && X->M->types[ty].width==64;
}
static int ty_half(const cpu_mod_t *X,uint32_t ty){
    if (ty>=X->M->num_types) return 0;
    if (X->M->types[ty].kind==BIR_TYPE_BFLOAT) return 2;
    return X->M->types[ty].kind==BIR_TYPE_FLOAT && X->M->types[ty].width==16;
}
static int ty_agg(const cpu_mod_t *X,uint32_t ty){
    if (ty>=X->M->num_types) return 0;
    uint8_t k=X->M->types[ty].kind;
    return k==BIR_TYPE_STRUCT || k==BIR_TYPE_ARRAY || k==BIR_TYPE_VECTOR;
}

/* type index of a value (const or inst result); 0 if unknown. */
static uint32_t val_type(const cpu_mod_t *X,uint32_t v){
    uint32_t i=BIR_VAL_INDEX(v);
    if (BIR_VAL_IS_CONST(v)) return i<X->M->num_consts?X->M->consts[i].type:0;
    return i<X->M->num_insts?X->M->insts[i].type:0;
}

static int64_t cst_bits(const cpu_mod_t *X,uint32_t v,int w64){
    uint32_t c=BIR_VAL_INDEX(v), b32=0; int64_t b64=0; double d; float f;
    if (c>=X->M->num_consts) return 0;
    if (X->M->consts[c].kind==BIR_CONST_INT) d=(double)X->M->consts[c].d.ival;
    else if (X->M->consts[c].kind==BIR_CONST_FLOAT) d=X->M->consts[c].d.fval;
    else return 0;
    if (w64){ memcpy(&b64,&d,8); return b64; }
    int h=ty_half(X,X->M->consts[c].type);
    f=h?hf_cst(d,h==2):(float)d;
    memcpy(&b32,&f,4);
    return (int64_t)(int32_t)b32;
}

static void load_val(cpu_mod_t *X,int reg,uint32_t v){
    if (BIR_VAL_IS_CONST(v)){
        uint32_t c=BIR_VAL_INDEX(v);
        if (c<X->M->num_consts && X->M->consts[c].kind==BIR_CONST_FLOAT){
            mov_imm(X,reg,cst_bits(X,v,ty_f64(X,X->M->consts[c].type)));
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
static void st_fval(cpu_mod_t *X,int n,uint32_t i){
    uint8_t h=X->home[i]; int is64=ty_f64(X,X->M->insts[i].type);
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
static int int_fv(cpu_mod_t *X,int xn,int r,uint32_t v,int w64){
    uint32_t t=val_type(X,v);
    if (BIR_VAL_IS_CONST(v)) return 0;
    if (t<X->M->num_types && (X->M->types[t].kind==BIR_TYPE_FLOAT || X->M->types[t].kind==BIR_TYPE_BFLOAT)) return 0;
    if (t>=X->M->num_types || X->M->types[t].kind!=BIR_TYPE_INT){
        (void)be_fail(BC_E541,"cpu-x86-64","a float op handed something that is not a number");
        X->n_errs++; return 1;
    }
    load_val(X,r,v);
    eb(X,w64?0xF2:0xF3);rexw(X,xn,r);eb(X,0x0F);eb(X,0x2A);modrm(X,3,xn,r);
    return 1;
}
static void ld_fval(cpu_mod_t *X,int xn,uint32_t v,int w64){
    if (int_fv(X,xn,X_RAX,v,w64)) return;
    if (BIR_VAL_IS_CONST(v)){
        mov_imm(X,X_RAX,cst_bits(X,v,w64));
        mv_xr(X,xn,X_RAX,w64);                                         /* movd xn, eax */
    } else {
        uint32_t i=BIR_VAL_INDEX(v); uint8_t h=X->home[i];
        if (ty_f64(X,X->M->insts[i].type)!=w64){
            (void)be_fail(BC_E541,"cpu-x86-64","a float op over two widths");
            X->n_errs++; return;
        }
        if (!(h&RA_HREG)) ld_xs(X,xn,slot(X,i),w64);
        else if (h&RA_HXMM) mv_xx(X,xn,h&15);
        else mv_xr(X,xn,h&15,1);
    }
}
static void fpx(cpu_mod_t *X,int w64,uint8_t op,int d,int r){
    eb(X,w64?0xF2:0xF3);eb(X,0x0F);eb(X,op);modrm(X,3,d,r);
}
static void st_frnd(cpu_mod_t *X,uint32_t i){
    int h=ty_half(X,X->M->insts[i].type);
    if (h) hcall(X,h==2?HF_BRN:HF_RND);
    st_fval(X,X_XMM0,i);
}

/* The raw 32 bits of a float operand in a GPR, zero-extended. Used by SELECT,
 * which blends two floats by their bit patterns and never has to know it was
 * floats it was choosing between. */
static void ld_fbits(cpu_mod_t *X,int r,uint32_t v){
    if (int_fv(X,X_XMM0,r,v,0)){ mv_rx(X,r,X_XMM0,0); return; }
    if (BIR_VAL_IS_CONST(v)){
        eb(X,0xC7);modrm(X,3,0,r);ei32(X,(int32_t)cst_bits(X,v,0));              /* mov r32, imm32 */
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
 * matches ucomiss. A NaN sets ZF, PF and CF together, so above is false for
 * one and below is true. The predicates that want it the other way round
 * compare with the operands swapped. OEQ and UNE read the parity flag as
 * well, in the BIR_FCMP case. */
static int fcmp_cc(uint8_t p,int *swap){
    *swap=0;
    switch(p){
    case BIR_FCMP_OEQ: case BIR_FCMP_UEQ: return XCC_E;
    case BIR_FCMP_ONE: case BIR_FCMP_UNE: return XCC_NE;
    case BIR_FCMP_OLT: *swap=1; return XCC_A;
    case BIR_FCMP_OLE: *swap=1; return XCC_AE;
    case BIR_FCMP_OGT: return XCC_A;
    case BIR_FCMP_OGE: return XCC_AE;
    case BIR_FCMP_ULT: return XCC_B;
    case BIR_FCMP_ULE: return XCC_BE;
    case BIR_FCMP_UGT: *swap=1; return XCC_B;
    case BIR_FCMP_UGE: *swap=1; return XCC_BE;
    case BIR_FCMP_ORD: return XCC_NP;
    case BIR_FCMP_UNO: return XCC_P;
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
    if (X->n_reloc<CPU_RELOC_MAX){ X->reloc[X->n_reloc].off=X->codelen; X->reloc[X->n_reloc].sym=sym; X->reloc[X->n_reloc].add=-4; X->n_reloc++; }
    else cpu_cap(X,"relocations",(unsigned)CPU_RELOC_MAX);
    ei32(X,0);
}

/* A plain one-argument libm call: float operand in, float result out. */
static void call_libm1(cpu_mod_t *X,const char *name,const char *dnm,uint32_t op0,uint32_t ix){
    int w64=ty_f64(X,X->M->insts[ix].type);
    ld_fval(X,X_XMM0,op0,w64);
    emit_call_ext(X,w64?dnm:name);
    st_frnd(X,ix);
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
        else if (dk==PK_XMM) ld_fval(X,d,s,ty_f64(X,val_type(X,s)));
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
    [BIR_CALL]=1, [BIR_SIN]=1, [BIR_COS]=1, [BIR_EXP2]=1, [BIR_LOG2]=1,
    [BIR_PRINTF]=1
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

static uint32_t par_ty(const cpu_mod_t *X,const bir_func_t *F,uint16_t p){
    const bir_type_t *t=(F->type<X->M->num_types)?&X->M->types[F->type]:0;
    if (!t || t->kind!=BIR_TYPE_FUNC || p>=t->num_fields) return X->M->num_types;
    return X->M->type_fields[t->count+p];
}


#define AGG_MAX 4096
#define AGG_LVS 64

static int agg_sz(cpu_mod_t *X,uint32_t ty){
    int sz=type_size(X,ty);
    if (sz>0 && sz<=AGG_MAX && bir_balg(X->M,ty,8)<=16u) return sz;
    (void)be_fail(BC_E540,"cpu-x86-64","an aggregate value",tystr(X,ty));
    X->n_errs++;
    return 8;
}

static void lea_bp(cpu_mod_t *X,int r,int32_t o){ rexw(X,r,X_RBP);eb(X,0x8D);modrm(X,2,r,X_RBP);ei32(X,o); }

static void agg_cp(cpu_mod_t *X,int n){
    for (int o=0;o<n;){
        int w=(n-o>=8)?8:(n-o>=4)?4:(n-o>=2)?2:1;
        for (int st=0;st<2;st++){
            if (w==2) eb(X,0x66);
            if (w==8) rexw(X,X_RDX,X_RAX);
            eb(X,(uint8_t)((st?0x88:0x8A)|(w>1)));modrm(X,2,X_RDX,st?X_RCX:X_RAX);ei32(X,o);
        }
        o+=w;
    }
}

static int agg_cls(const cpu_mod_t *X,uint32_t ty,int sz){
    struct { uint32_t ty, off; } st[AGG_LVS];
    uint32_t sp=1; int m=0;
    if (sz>16) return -1;
    st[0].ty=ty; st[0].off=0;
    KA_GUARD(g,4096);
    while (sp && g--){
        uint32_t t=st[--sp].ty, o=st[sp].off;
        const bir_type_t *T=&X->M->types[t];
        int arr=T->kind==BIR_TYPE_ARRAY || T->kind==BIR_TYPE_VECTOR;
        if (!arr && T->kind!=BIR_TYPE_STRUCT){
            if (T->kind!=BIR_TYPE_FLOAT && T->kind!=BIR_TYPE_BFLOAT) m|=1<<(o>>3);
            continue;
        }
        uint32_t n=!arr?T->num_fields:T->kind==BIR_TYPE_ARRAY?T->count:T->width;
        for (uint32_t i=0,at=0;i<n;i++){
            uint32_t ft=arr?T->inner:X->M->type_fields[T->count+i];
            uint32_t a=bir_balg(X->M,ft,8), w=bir_bsz(X->M,ft,8);
            if (!a || !w || sp>=AGG_LVS) return -2;
            at=(at+a-1u)&~(a-1u);
            st[sp].ty=ft; st[sp].off=o+(T->uni?0u:at); sp++;
            at+=w;
        }
    }
    return sp?-2:m;
}

static void par_agg(cpu_mod_t *X,const bir_func_t *F,uint16_t p,int32_t dest,int live,
                    int *gi,int *xi,int32_t *stk){
    static const int areg[6]={X_RDI,X_RSI,X_RDX,X_RCX,8,9};
    uint32_t ty=par_ty(X,F,p); int sz=agg_sz(X,ty), nw=(sz+7)/8, m=agg_cls(X,ty,sz);
    int ng=(m&1)+((m>>1)&1);
    if (m==-2 || !(F->cuda_flags&CUDA_GLOBAL)){
        (void)be_fail(BC_E541,"cpu-x86-64","this struct passed by value"); X->n_errs++; return;
    }
    if (m>=0 && *gi+ng<=6 && *xi+nw-ng<=8){
        for (int i=0;i<nw;i++){
            if ((m>>i)&1){ if (live) st_slot(X,areg[*gi],dest+8*i); (*gi)++; }
            else { if (live) st_xmm_slot(X,*xi,dest+8*i,1); (*xi)++; }
        }
        return;
    }
    if (bir_balg(X->M,ty,8)>8u) *stk=(*stk+15)&~15;
    for (int i=0;i<nw && live;i++){ ld_slot(X,X_RAX,*stk+8*i); st_slot(X,X_RAX,dest+8*i); }
    *stk+=8*nw;
}

static void un_half(cpu_mod_t *X,int h){
    if (h==2){ e32_shl(X,X_RAX,16); mv_xr(X,X_XMM0,X_RAX,0); }
    else { e32_andi(X,X_RAX,0xFFFFu); hcall(X,HF_UNP); }
}
static void do_half(cpu_mod_t *X,int h){
    if (h==2){ mv_rx(X,X_RAX,X_XMM0,0); e32_shr(X,X_RAX,16); }
    else hcall(X,HF_PCK);
}


static int cpu_ro(cpu_mod_t *X){
    const bir_module_t *M=X->M;
    for (uint32_t gi=0;gi<M->num_globals && gi<BIR_MAX_GLOBALS;gi++){
        if (!bir_global_is_bytes(M,gi)) continue;
        const bir_const_t *C=&M->consts[BIR_VAL_INDEX(M->globals[gi].initializer)];
        uint32_t nb=bir_bsz(M,M->globals[gi].type,8), off=C->d.bytes.off, len=C->d.bytes.len;
        if (!nb || len>nb || off>=M->string_len || len>M->string_len-off
            || nb>CPU_RO_MAX-X->rolen) return be_fail(BC_E546,"cpu-x86-64");
        X->ro_off[gi]=X->rolen; X->rolen+=nb;
    }
    return 0;
}

static void x86_gref(cpu_mod_t *X,const bir_inst_t *I,uint32_t ix){
    uint32_t gi=I->operands[0];
    if (!bir_global_is_bytes(X->M,gi)){
        (void)be_fail(BC_E541,"cpu-x86-64","a module-scope variable that is not a string literal");
        X->n_errs++; return;
    }
    rexw(X,X_RAX,0);eb(X,0x8D);modrm(X,0,X_RAX,5);
    if (X->n_reloc<CPU_RELOC_MAX){
        X->reloc[X->n_reloc].off=X->codelen; X->reloc[X->n_reloc].sym=CPU_RO_SYM;
        X->reloc[X->n_reloc].add=(int32_t)X->ro_off[gi]-4; X->n_reloc++;
    } else cpu_cap(X,"relocations",(unsigned)CPU_RELOC_MAX);
    ei32(X,0);
    st_val(X,X_RAX,ix);
}

/* I tell libc the argument registers are all spent. It has told me worse. */
static void x86_prt(cpu_mod_t *X,const bir_inst_t *I,uint32_t ix,int32_t va){
    uint32_t n=(I->num_operands==BIR_OPERANDS_OVERFLOW)?I->operands[1]:I->num_operands;
    for (uint32_t a=1;a<n;a++){
        uint32_t v=bir_oper(X->M,I,a), ty=val_type(X,v); int32_t o=va+24+8*(int32_t)(a-1u);
        if (ty_agg(X,ty)){
            (void)be_fail(BC_E541,"cpu-x86-64","a struct handed to printf"); X->n_errs++; return;
        }
        if (is_float_ty(X,ty)){
            int w64=ty_f64(X,ty);
            ld_fval(X,X_XMM0,v,w64);
            if (!w64) fpx(X,0,0x5A,X_XMM0,X_XMM0);
            st_xmm_slot(X,X_XMM0,o,1);
        } else { load_val(X,X_RAX,v); st_slot(X,X_RAX,o); }
    }
    mov_imm(X,X_RAX,48ll|(176ll<<32)); st_slot(X,X_RAX,va);
    lea_bp(X,X_RAX,va+24); st_slot(X,X_RAX,va+8); st_slot(X,X_RAX,va+16);
    load_val(X,X_RDI,bir_oper(X->M,I,0)); lea_bp(X,X_RSI,va);
    emit_call_ext(X,"vprintf");
    sext_to(X,32); st_val(X,X_RAX,ix);
}

static int st_wid(const cpu_mod_t *X,uint32_t p,uint32_t vt){
    uint32_t pt=val_type(X,p), in=(pt<X->M->num_types)?X->M->types[pt].inner:X->M->num_types;
    if (is_float_ty(X,vt)) return ty_w(X,vt);
    if (in<X->M->num_types && (X->M->types[in].kind==BIR_TYPE_INT || X->M->types[in].kind==BIR_TYPE_PTR
                               || is_float_ty(X,in))) return pointee_bits(X,p);
    return ty_w(X,vt);
}

static void x86_stag(cpu_mod_t *X,const bir_inst_t *I,uint32_t vt){
    uint32_t v=I->operands[0], c=BIR_VAL_INDEX(v); int n=agg_sz(X,vt);
    if (!BIR_VAL_IS_CONST(v)){
        lea_bp(X,X_RAX,slot(X,c)); load_val(X,X_RCX,I->operands[1]); agg_cp(X,n);
        return;
    }
    uint8_t k=(c<X->M->num_consts)?X->M->consts[c].kind:BIR_CONST_KIND_COUNT;
    if (k==BIR_CONST_UNDEF) return;
    if (k!=BIR_CONST_ZERO && k!=BIR_CONST_NULL){
        (void)be_fail(BC_E541,"cpu-x86-64","this constant aggregate"); X->n_errs++; return;
    }
    load_val(X,X_RCX,I->operands[1]); mov_imm(X,X_RDX,0);
    for (int o=0;o<n;){
        int w=(n-o>=8)?8:1;
        if (w==8) rexw(X,X_RDX,X_RCX);
        eb(X,w==8?0x89:0x88);modrm(X,2,X_RDX,X_RCX);ei32(X,o); o+=w;
    }
}

static int x86_fatm(cpu_mod_t *X,const bir_inst_t *I,uint32_t ix){
    int st=I->op==BIR_ATOMIC_STORE, ld=I->op==BIR_ATOMIC_LOAD;
    uint32_t ty=st?val_type(X,I->operands[1]):I->type;
    if (!is_float_ty(X,ty)) return 0;
    int w64=ty_f64(X,ty);
    if (!ld) ld_fval(X,X_XMM1,I->operands[1],w64);
    load_val(X,X_RCX,I->operands[0]);
    if (!st){
        if (w64) rexw(X,X_RAX,X_RCX);
        eb(X,0x8B);modrm(X,0,X_RAX,X_RCX);
        mv_xr(X,X_XMM0,X_RAX,w64); st_val(X,X_RAX,ix);
    }
    if (ld) return 1;
    uint8_t op=(I->op==BIR_ATOMIC_ADD)?0x58:(I->op==BIR_ATOMIC_SUB)?0x5C:
               (I->op==BIR_ATOMIC_MIN)?0x5D:(I->op==BIR_ATOMIC_MAX)?0x5F:0x00;
    if (op) fpx(X,w64,op,X_XMM0,X_XMM1); else mv_xx(X,X_XMM0,X_XMM1);
    eb(X,w64?0xF2:0xF3);eb(X,0x0F);eb(X,0x11);modrm(X,0,X_XMM0,X_RCX);
    return 1;
}

static int ty_bad(cpu_mod_t *X,const bir_inst_t *I){
    const bir_type_t *t=(I->type<X->M->num_types)?&X->M->types[I->type]:0;
    const char *w=0;
    if (!t) return 0;
    if (ty_agg(X,I->type) && I->op!=BIR_LOAD && I->op!=BIR_PARAM && I->op!=BIR_STORE) w="an aggregate here";
    if (t->kind==BIR_TYPE_INT && t->width>64) w="an integer wider than 64 bits";
    if (t->kind==BIR_TYPE_FLOAT && t->width!=16 && t->width!=32 && t->width!=64) w="a float of this width";
    if (I->op>=BIR_ATOMIC_ADD && I->op<=BIR_ATOMIC_STORE){
        uint32_t at=(I->op==BIR_ATOMIC_STORE)?val_type(X,I->operands[1]):I->type;
        const bir_type_t *q=(at<X->M->num_types)?&X->M->types[at]:0;
        if (q && q->kind==BIR_TYPE_FLOAT && q->width>=32 && I->op!=BIR_ATOMIC_CAS && I->op!=BIR_ATOMIC_AND
            && I->op!=BIR_ATOMIC_OR && I->op!=BIR_ATOMIC_XOR) q=0;
        else if (!q || (q->kind!=BIR_TYPE_PTR && (q->kind!=BIR_TYPE_INT || q->width<32)))
            w="this atomic at this type";
    }
    if (((I->op>=BIR_FADD && I->op<=BIR_FREM) || (I->op>=BIR_SQRT && I->op<=BIR_FMIN)
         || I->op==BIR_FPTRUNC || I->op==BIR_FPEXT || I->op==BIR_SITOFP || I->op==BIR_UITOFP)
        && t->kind!=BIR_TYPE_FLOAT && t->kind!=BIR_TYPE_BFLOAT) w="a float op with a result that is not a float";
    if (I->op==BIR_RET && I->num_operands && ty_agg(X,val_type(X,I->operands[0]))) w="a struct returned by value";
    if (!w) return 0;
    (void)be_fail(BC_E541,"cpu-x86-64",w); X->n_errs++;
    return 1;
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

/* ---- Shorter code for the common ops ----
 * The plain cases below bring every operand to rax and rcx and carry the
 * answer home again. When the values already sit in registers these work on
 * them where they are. Anything not covered returns 0 and goes the plain
 * way. Encodings are from the Intel SDM volume 2 instruction pages. */

static int hgp(const cpu_mod_t *X,uint32_t v){
    uint8_t h;
    if (BIR_VAL_IS_CONST(v)) return -1;
    h=X->home[BIR_VAL_INDEX(v)];
    return (h&RA_HREG) && !(h&RA_HXMM) ? h&15 : -1;
}
static int hxm(const cpu_mod_t *X,uint32_t v){
    uint8_t h;
    if (BIR_VAL_IS_CONST(v)) return -1;
    h=X->home[BIR_VAL_INDEX(v)];
    return (h&RA_HREG) && (h&RA_HXMM) ? h&15 : -1;
}
static int gsrc(cpu_mod_t *X,int tmp,uint32_t v){
    int r=hgp(X,v);
    if (r>=0) return r;
    load_val(X,tmp,v); return tmp;
}
static int gdst(const cpu_mod_t *X,uint32_t ix){ int r=hgp(X,ix); return r>=0?r:X_RAX; }

/* A constant that fits an immediate, as load_val would have read it. */
static int gimm(const cpu_mod_t *X,uint32_t v,int32_t *out){
    uint32_t c=BIR_VAL_INDEX(v); int64_t k;
    if (!BIR_VAL_IS_CONST(v) || c>=X->M->num_consts || X->M->consts[c].kind!=BIR_CONST_INT) return 0;
    k=X->M->consts[c].d.ival;
    if (int_w(X,X->M->consts[c].type)==32) k=(int64_t)(int32_t)k;
    if (k!=(int64_t)(int32_t)k) return 0;
    *out=(int32_t)k; return 1;
}

/* [b]. r12 needs a SIB byte and r13 a displacement, table 2-2 there. */
static void m_at(cpu_mod_t *X,int r,int b){
    int d=(b&7)==5;
    modrm(X,d?1:0,r,b);
    if ((b&7)==4) eb(X,0x24);
    if (d) eb(X,0);
}
static void lea_d(cpu_mod_t *X,int w,int r,int b,int32_t o){
    if (w) rexw(X,r,b); else rexo(X,r,b);
    eb(X,0x8D);modrm(X,2,r,b); if ((b&7)==4) eb(X,0x24);
    ei32(X,o);
}
static void lea_x(cpu_mod_t *X,int w,int r,int b,int i,int sc){
    int d=(b&7)==5;
    uint8_t x=(uint8_t)(0x40|(w?8:0)|(r>=8?4:0)|(i>=8?2:0)|(b>=8?1:0));
    if (x!=0x40) eb(X,x);
    eb(X,0x8D);modrm(X,d?1:0,r,4);
    eb(X,(uint8_t)((sc<<6)|((i&7)<<3)|(b&7)));
    if (d) eb(X,0);
}
static void ss_m(cpu_mod_t *X,int w64,uint8_t op,int x,int b){
    eb(X,w64?0xF2:0xF3);rexo(X,x,b);eb(X,0x0F);eb(X,op);m_at(X,x,b);
}

static int pp_int(cpu_mod_t *X,const bir_inst_t *I,uint32_t ix){
    uint32_t a=I->operands[0], b=I->operands[1];
    int w=int_w(X,I->type)==64, d=gdst(X,ix), t=w?d:X_RAX, r;
    int32_t k;
    if (BIR_VAL_IS_CONST(a) && I->op!=BIR_SUB){ uint32_t s=a; a=b; b=s; }
    if (BIR_VAL_IS_CONST(a)) return 0;
    if (BIR_VAL_IS_CONST(b) && !gimm(X,b,&k)) return 0;
    r=gsrc(X,X_RAX,a);
    if (BIR_VAL_IS_CONST(b)){
        if (I->op==BIR_MUL){
            if (w) rexw(X,t,r); else rexo(X,t,r);
            eb(X,0x69);modrm(X,3,t,r);ei32(X,k);
        } else lea_d(X,w,t,r,I->op==BIR_SUB?(int32_t)(0u-(uint32_t)k):k);
    } else {
        int s=gsrc(X,X_RCX,b);
        if (I->op==BIR_ADD) lea_x(X,w,t,r,s,0);
        else {
            mv_rr(X,X_RAX,r); t=X_RAX;
            if (I->op==BIR_SUB){ if (w) rexw(X,s,t); else rexo(X,s,t); eb(X,0x29);modrm(X,3,s,t); }
            else { if (w) rexw(X,t,s); else rexo(X,t,s); eb(X,0x0F);eb(X,0xAF);modrm(X,3,t,s); }
        }
    }
    if (w) mv_rr(X,d,t);
    else { rexw(X,d,X_RAX);eb(X,0x63);modrm(X,3,d,X_RAX); }
    if (d==X_RAX) st_val(X,X_RAX,ix);
    return 1;
}

static int pp_gep(cpu_mod_t *X,const bir_inst_t *I,uint32_t ix){
    int sz=pointee_sz(X,I->type), sc=sz==1?0:sz==2?1:sz==4?2:sz==8?3:-1, d=gdst(X,ix), b;
    uint32_t fo=0; int32_t k;
    if (BIR_VAL_IS_CONST(I->operands[0])) return 0;
    if (bir_fgep(X->M,I,8,&fo)){
        if (fo>0x7FFFFFFFu) return 0;
        lea_d(X,1,d,gsrc(X,X_RAX,I->operands[0]),(int32_t)fo);
    } else if (sc<0) return 0;
    else if (BIR_VAL_IS_CONST(I->operands[1])){
        if (!gimm(X,I->operands[1],&k) || k>0x0FFFFFFF || k<-0x0FFFFFFF) return 0;
        lea_d(X,1,d,gsrc(X,X_RAX,I->operands[0]),k*sz);
    } else {
        b=gsrc(X,X_RAX,I->operands[0]);
        lea_x(X,1,d,b,gsrc(X,X_RCX,I->operands[1]),sc);
    }
    if (d==X_RAX) st_val(X,X_RAX,ix);
    return 1;
}

static int pp_ld(cpu_mod_t *X,const bir_inst_t *I,uint32_t ix){
    const bir_type_t *t; int b, d, w;
    if (I->type>=X->M->num_types || ty_agg(X,I->type) || ty_half(X,I->type)) return 0;
    if (BIR_VAL_IS_CONST(I->operands[0])) return 0;
    t=&X->M->types[I->type]; w=t->kind==BIR_TYPE_PTR?64:(int)t->width;
    b=gsrc(X,X_RAX,I->operands[0]);
    if (t->kind==BIR_TYPE_FLOAT){
        d=hxm(X,ix)>=0?hxm(X,ix):X_XMM0;
        ss_m(X,w==64,0x10,d,b);
        if (hxm(X,ix)<0) st_fval(X,X_XMM0,ix);
        return 1;
    }
    d=gdst(X,ix); rexw(X,d,b);
    if (w==64) eb(X,0x8B);
    else if (w==16){ eb(X,0x0F);eb(X,0xBF); }
    else if (w==8||w==1){ eb(X,0x0F);eb(X,0xBE); }
    else eb(X,0x63);
    m_at(X,d,b);
    if (d==X_RAX) st_val(X,X_RAX,ix);
    return 1;
}

static int pp_st(cpu_mod_t *X,const bir_inst_t *I){
    uint32_t v=I->operands[0], vt=val_type(X,v); int w, b, r;
    if (vt>=X->M->num_types || ty_agg(X,vt) || ty_half(X,vt)) return 0;
    if (BIR_VAL_IS_CONST(v) || BIR_VAL_IS_CONST(I->operands[1])) return 0;
    w=st_wid(X,I->operands[1],vt);
    r=hxm(X,v);
    if (r>=0){
        if (X->M->types[vt].kind!=BIR_TYPE_FLOAT || X->M->types[vt].width!=w) return 0;
        ss_m(X,w==64,0x11,r,gsrc(X,X_RCX,I->operands[1]));
        return 1;
    }
    r=gsrc(X,X_RAX,v); b=gsrc(X,X_RCX,I->operands[1]);
    if (w==16) eb(X,0x66);
    if (w==64) rexw(X,r,b);
    else if ((w==8||w==1) && r>=4 && r<8) eb(X,(uint8_t)(0x40|(b>=8)));   /* sil and dil want one */
    else rexo(X,r,b);
    eb(X,(w==8||w==1)?0x88:0x89); m_at(X,r,b);
    return 1;
}

static int pp_flt(cpu_mod_t *X,const bir_inst_t *I,uint32_t ix){
    uint8_t op=(I->op==BIR_FADD)?0x58:(I->op==BIR_FSUB)?0x5C:(I->op==BIR_FMUL)?0x59:0x5E;
    uint32_t a=I->operands[0], b=I->operands[1]; int w64=ty_f64(X,I->type), h=hxm(X,ix), d, s;
    if (ty_half(X,I->type) || val_type(X,a)!=I->type || val_type(X,b)!=I->type) return 0;
    s=hxm(X,b);
    if (s<0){ s=X_XMM1; ld_fval(X,s,b,w64); }
    d=(h<0 || (h==s && hxm(X,a)!=h))?X_XMM0:h;
    ld_fval(X,d,a,w64);
    eb(X,w64?0xF2:0xF3);rexo(X,d,s);eb(X,0x0F);eb(X,op);modrm(X,3,d,s);
    if (d!=h) st_fval(X,d,ix);
    return 1;
}

static int pp_op(cpu_mod_t *X,const bir_inst_t *I,uint32_t ix){
    if (!X->peep) return 0;
    if (I->op==BIR_ADD || I->op==BIR_SUB || I->op==BIR_MUL) return pp_int(X,I,ix);
    if (I->op==BIR_GEP) return pp_gep(X,I,ix);
    if (I->op==BIR_LOAD) return pp_ld(X,I,ix);
    if (I->op==BIR_STORE) return pp_st(X,I);
    if (I->op==BIR_FADD || I->op==BIR_FSUB || I->op==BIR_FMUL || I->op==BIR_FDIV) return pp_flt(X,I,ix);
    return 0;
}

static int icc(uint8_t p){
    static const uint8_t t[]={
        [BIR_ICMP_EQ]=XCC_E,[BIR_ICMP_NE]=XCC_NE,[BIR_ICMP_SLT]=XCC_L,[BIR_ICMP_SLE]=XCC_LE,
        [BIR_ICMP_SGT]=XCC_G,[BIR_ICMP_SGE]=XCC_GE,[BIR_ICMP_ULT]=XCC_B,[BIR_ICMP_ULE]=XCC_BE,
        [BIR_ICMP_UGT]=XCC_A,[BIR_ICMP_UGE]=XCC_AE };
    return p<sizeof t?t[p]:XCC_NE;
}

/* An integer compare whose only reader is the branch right after it. The
 * branch does the compare, so the 0 or 1 is never made. */
static int pp_fuse(const cpu_mod_t *X,uint32_t ix,uint32_t end){
    const bir_inst_t *I=&X->M->insts[ix];
    return X->peep && I->op==BIR_ICMP && !(X->home[ix]&RA_HOIST) && ix+1u<end
        && I[1].op==BIR_BR_COND && I[1].operands[0]==ix && X->use[ix]==1;
}

static void pp_uses(cpu_mod_t *X){
    for (uint32_t i=0;i<X->M->num_insts;i++){
        const bir_inst_t *I=&X->M->insts[i];
        uint32_t n=(I->num_operands==BIR_OPERANDS_OVERFLOW)?I->operands[1]:I->num_operands;
        for (uint32_t j=0;j<n;j++){
            uint32_t v=bir_oper(X->M,I,j);
            if (!BIR_VAL_IS_CONST(v) && v<X->M->num_insts && X->use[v]<2) X->use[v]++;
        }
    }
}

static int has_phi(const cpu_mod_t *X,uint32_t b){
    const bir_block_t *B=&X->M->blocks[b];
    return B->num_insts>0 && X->M->insts[B->first_inst].op==BIR_PHI;
}
static void jcc(cpu_mod_t *X,int cc,uint32_t to){ eb(X,0x0F);eb(X,(uint8_t)(0x80+cc)); bfix(X,to); }

/* nxt is the block emitted after this one, which needs no jump to reach. */
static void pp_br(cpu_mod_t *X,const bir_inst_t *I,uint32_t ix,uint32_t b0,uint32_t cur,uint32_t nxt){
    uint32_t T=I->operands[1], E=I->operands[2], pad; int cc=XCC_NE; int32_t k;
    if (ix>b0 && pp_fuse(X,ix-1u,ix+1u)){
        const bir_inst_t *C=I-1; int a=gsrc(X,X_RAX,C->operands[0]), c;
        cc=icc(C->subop);
        if (gimm(X,C->operands[1],&k)){ rexw(X,0,a);eb(X,0x81);modrm(X,3,7,a);ei32(X,k); }
        else { c=gsrc(X,X_RCX,C->operands[1]); rexw(X,c,a);eb(X,0x39);modrm(X,3,c,a); }
    } else { int a=gsrc(X,X_RAX,I->operands[0]); rexw(X,a,a);eb(X,0x85);modrm(X,3,a,a); }
    if (!has_phi(X,T) && (has_phi(X,E) || E==nxt)){
        jcc(X,cc,T);
        emit_phi_copies(X,E,cur); if (E!=nxt){ eb(X,0xE9); bfix(X,E); }
    } else if (!has_phi(X,E)){
        jcc(X,cc^1,E);
        emit_phi_copies(X,T,cur); if (T!=nxt){ eb(X,0xE9); bfix(X,T); }
    } else {
        eb(X,0x0F);eb(X,(uint8_t)(0x80+(cc^1))); pad=X->codelen; ei32(X,0);
        emit_phi_copies(X,T,cur); eb(X,0xE9); bfix(X,T);
        pat32(X,pad,(int32_t)X->codelen-(int32_t)(pad+4u));
        emit_phi_copies(X,E,cur); if (E!=nxt){ eb(X,0xE9); bfix(X,E); }
    }
}

/* ---- A whole dot-product loop in one call ----
 * The routine adds up in a different order from the loop, so this needs
 * -ffast-math. */

#define DOT_REGS ((1u<<X_RSI)|(1u<<X_RDI))
#define DOT_SLOT (3+2+16)

static void dot_ptr(cpu_mod_t *X,const cx_dl_t *L,const cx_ref_t *r,int32_t to){
    load_val(X,X_RAX,L->iv);
    if (r->off!=BIR_VAL_NONE){
        load_val(X,X_RCX,r->off);
        rexw(X,X_RCX,X_RAX);eb(X,0x01);modrm(X,3,X_RCX,X_RAX);
        wrap32(X,val_type_x(X,L->iv));
    }
    rexw(X,0,X_RAX);eb(X,0xC1);modrm(X,3,4,X_RAX);eb(X,2);
    load_val(X,X_RCX,r->base);
    rexw(X,X_RCX,X_RAX);eb(X,0x01);modrm(X,3,X_RCX,X_RAX);
    st_slot(X,X_RAX,to);
}

/* Runs at the top of the loop's head. It does the sum in one go and then
 * sets i to n, so the loop finds nothing left to do and leaves by its own
 * door. The routine only touches the registers saved here, and rax, rcx,
 * rdx and xmm0 to xmm2, which are scratch anyway. */
static void x86_dot(cpu_mod_t *X,const cx_dl_t *L,const ra_res_t *rr,int32_t fr){
    int32_t sv=fr+24;
    load_val(X,X_RCX,L->iv); load_val(X,X_RAX,L->n);
    rexw(X,X_RCX,X_RAX);eb(X,0x29);modrm(X,3,X_RCX,X_RAX);       /* rax = n - i */
    eb(X,0x0F);eb(X,0x8E); uint32_t no=X->codelen; ei32(X,0);    /* jle past */
    st_slot(X,X_RAX,fr);
    dot_ptr(X,L,&L->a,fr+8); dot_ptr(X,L,&L->b,fr+16);
    uint32_t gp=rr->used[RA_INT]|1u<<(rr->tid&15)|1u<<(rr->ntid&15);
    gp&=DOT_REGS;
    for (int r=0,o=sv;r<16;r++) if ((gp>>r)&1u){ st_slot(X,r,o); o+=8; }
    for (int r=3;r<16;r++) if ((rr->used[RA_FLT]>>r)&1u) st_xmm_slot(X,r,sv+16+8*r,1);
    ld_slot(X,X_RDX,fr); ld_slot(X,X_RDI,fr+8); ld_slot(X,X_RSI,fr+16);
    hcall(X,HF_DOT);
    for (int r=0,o=sv;r<16;r++) if ((gp>>r)&1u){ ld_slot(X,r,o); o+=8; }
    for (int r=3;r<16;r++) if ((rr->used[RA_FLT]>>r)&1u) ld_xs(X,r,sv+16+8*r,1);
    ld_fval(X,X_XMM1,L->sum,0); fpx(X,0,0x58,X_XMM0,X_XMM1);
    st_fval(X,X_XMM0,BIR_VAL_INDEX(L->sum));
    load_val(X,X_RAX,L->n); st_val(X,X_RAX,BIR_VAL_INDEX(L->iv));
    pat32(X,no,(int32_t)X->codelen-(int32_t)(no+4u));
}

static int x86_isdl(const cpu_mod_t *X,const bir_func_t *F,uint32_t b,cx_dl_t *L){
    return X->fast && (X->feat&CX_FMA) && cx_loop(X->M,F,b,L);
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
    int na=0; uint32_t nout=0,nprt=0;
    for (uint16_t b=0;b<F->num_blocks;b++){
        const bir_block_t*B=&X->M->blocks[F->first_block+b];
        for(uint32_t i=0;i<B->num_insts;i++){
            uint32_t ix=B->first_inst+i;
            const bir_inst_t*I=&X->M->insts[ix];
            /* A value with a register needs no slot. A param keeps one
             * anyway, the prologue parks it there on the way in, and a
             * kernel's thread_id and block_dim are the loop's own two. */
            if (is_kernel && I->op==BIR_THREAD_ID && !I->subop) X->slots[ix]=tid_off;
            else if (is_kernel && I->op==BIR_BLOCK_DIM && !I->subop) X->slots[ix]=ntid_off;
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
            if ((I->op==BIR_LOAD||I->op==BIR_PARAM) && ty_agg(X,I->type)){
                int sz=agg_sz(X,I->type);
                off-=(sz+7)&~7; off&=-16; X->slots[ix]=off;
            }
            uint32_t no=(I->num_operands==BIR_OPERANDS_OVERFLOW)?I->operands[1]:I->num_operands;
            if (I->op==BIR_CALL && no>nout) nout=no;
            if (I->op==BIR_PRINTF && no>nprt) nprt=no;
        }
    }
    int na_emit=0;
    /* The thread loop lives here. A kernel runs its body once per
     * thread_id, counting up to ntid (the hidden trailing arg). block_id
     * and grid_dim stay 0 and 1 because one call is one block for now.
     * tid and ntid get their own frame slots, tucked below the values. */
    uint32_t csu=rr.used[RA_INT]&x86_tgt.f[RA_INT].csav;
    int32_t cso[16]; memset(cso,0,sizeof cso);
    cx_dl_t dl; int32_t dlo=0;
    for (uint32_t b=0;b<F->num_blocks && !dlo;b++)
        if (x86_isdl(X,F,F->first_block+b,&dl)){ off-=8*DOT_SLOT; dlo=off; }
    for (int r=0;r<16;r++) if((csu>>r)&1u){ off-=8; cso[r]=off; }
    /* kath run calls libm through the Windows CRT when that is the host,
     * and a Windows callee owns the four stack slots above its return
     * address. Microsoft's x64 stack usage page: "these 4 stack locations
     * are effectively owned by the called function ... Thus the caller may
     * not save information in this region of stack across a function
     * call." So the bottom four slots of the frame stay empty. */
    if (nprt) off-=(int32_t)(8u*nprt+24u);
    int32_t prt=off;
    off-=32+(int32_t)(8u*nout);
    uint32_t retfix[CPU_RET_MAX]; int n_ret=0;
    eb(X,0x55); rexw(X,X_RBP,X_RSP);eb(X,0x89);modrm(X,3,X_RSP,X_RBP);
    int32_t frame=((-off+15)&~15)+8;
    rexw(X,0,X_RSP);eb(X,0x81);modrm(X,3,5,X_RSP);ei32(X,frame);
    touch(X,frame);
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
            if (p<F->num_params && ty_agg(X,par_ty(X,F,p))){
                par_agg(X,F,p,dest,pix!=BIR_VAL_NONE,&gi,&xi,&stk);
            } else if (isf){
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
    for (uint16_t p=0;is_kernel && p<F->num_params;p++){
        uint32_t pix=par_ix(X,F,p); int h=ty_half(X,par_ty(X,F,p));
        if (!h || pix==BIR_VAL_NONE) continue;
        ld_slot(X,X_RAX,X->slots[pix]); un_half(X,h); st_xmm_slot(X,X_XMM0,X->slots[pix],0);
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
        if (ph && dlo && x86_isdl(X,F,(uint32_t)F->first_block+b,&dl)) x86_dot(X,&dl,&rr,dlo);
        for (uint32_t i=0;i<(ph?B->num_insts:rr.nhst);i++){ uint32_t ix=ph?B->first_inst+i:X->hst[i]; const bir_inst_t*I=&X->M->insts[ix];
        if (ph && (X->home[ix]&RA_HOIST)) continue;
        if (ty_bad(X,I)) continue;
        if (pp_op(X,I,ix)) continue;
        if (ph && pp_fuse(X,ix,B->first_inst+B->num_insts)) continue;
        uint32_t nxt=(b+1<F->num_blocks)?(uint32_t)F->first_block+b+1u:BIR_VAL_NONE;
        switch(I->op){
        case BIR_GLOBAL_REF: x86_gref(X,I,ix); break;
        case BIR_PARAM: break; /* materialized once in the prologue (ld_arg), outside the thread loop */
        case BIR_ALLOCA: case BIR_SHARED_ALLOC: /* value = pointer to the reserved frame region */
            if (na_emit<CPU_ALLOCA_MAX){ rexw(X,X_RAX,X_RBP);eb(X,0x8D);modrm(X,2,X_RAX,X_RBP);ei32(X,X->alloca_off[na_emit++]); st_val(X,X_RAX,ix); }
            else cpu_cap(X,"stack allocations",(unsigned)CPU_ALLOCA_MAX);
            break;
        case BIR_THREAD_ID: if(!is_kernel || I->subop){ mov_imm(X,X_RAX,0); st_val(X,X_RAX,ix); } break; /* in a kernel it is the loop counter itself */
        case BIR_BLOCK_ID: mov_imm(X,X_RAX,0); st_val(X,X_RAX,ix); break;
        case BIR_BLOCK_DIM: if(!is_kernel || I->subop){ mov_imm(X,X_RAX,1); st_val(X,X_RAX,ix); } break; /* and this the loop bound */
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
            int hf=ty_half(X,I->type);
            if (ty_agg(X,I->type)){ lea_bp(X,X_RCX,slot(X,ix)); agg_cp(X,agg_sz(X,I->type)); break; }
            if (hf){ eb(X,0x0F);eb(X,0xB7);modrm(X,0,X_RAX,X_RAX); un_half(X,hf); st_fval(X,X_XMM0,ix); break; }
            const bir_type_t *t=(I->type<X->M->num_types)?&X->M->types[I->type]:0;
            int isflt=t&&t->kind==BIR_TYPE_FLOAT&&t->width==32;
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
        case BIR_STORE: { uint32_t vt=val_type(X,I->operands[0]); int hf=ty_half(X,vt);
            if (ty_agg(X,vt)){ x86_stag(X,I,vt); break; }
            if (hf){
                ld_fval(X,X_XMM0,I->operands[0],0); do_half(X,hf); load_val(X,X_RCX,I->operands[1]);
                eb(X,0x66);eb(X,0x89);modrm(X,0,X_RAX,X_RCX); break;
            }
            load_val(X,X_RAX,I->operands[0]); load_val(X,X_RCX,I->operands[1]); /* val in rax, addr in rcx */
            int w=st_wid(X,I->operands[1],vt); /* store width = pointee of the address */
            if (w==64)      { rexw(X,X_RAX,X_RCX);eb(X,0x89);modrm(X,0,X_RAX,X_RCX); }   /* mov [rcx],rax */
            else if (w==16) { eb(X,0x66);eb(X,0x89);modrm(X,0,X_RAX,X_RCX); }            /* mov [rcx],ax  */
            else if (w==8||w==1){ eb(X,0x88);modrm(X,0,X_RAX,X_RCX); }                   /* mov [rcx],al  */
            else            { eb(X,0x89);modrm(X,0,X_RAX,X_RCX); }                        /* mov [rcx],eax (32-bit, incl f32) */
            break; }
        /* ---- float arithmetic. ops[0] -> xmm0, ops[1] -> xmm1, and
         * the op leaves the answer in xmm0. addss/subss/mulss/divss. ---- */
        case BIR_FADD: case BIR_FSUB: case BIR_FMUL: case BIR_FDIV: {
            uint8_t op=(I->op==BIR_FADD)?0x58:(I->op==BIR_FSUB)?0x5C:(I->op==BIR_FMUL)?0x59:0x5E;
            int w64=ty_f64(X,I->type);
            ld_fval(X,X_XMM0,I->operands[0],w64); ld_fval(X,X_XMM1,I->operands[1],w64);
            fpx(X,w64,op,X_XMM0,X_XMM1);
            st_frnd(X,ix); break; }

        /* ---- float min/max. maxss/minss; NaN handling is the
         * hardware's (returns the second operand), good enough sans NaN. ---- */
        case BIR_FMAX: case BIR_FMIN: {
            uint8_t op=(I->op==BIR_FMAX)?0x5F:0x5D;
            int w64=ty_f64(X,I->type);
            ld_fval(X,X_XMM0,I->operands[0],w64); ld_fval(X,X_XMM1,I->operands[1],w64);
            fpx(X,w64,op,X_XMM0,X_XMM1);
            st_frnd(X,ix); break; }

        /* ---- float remainder the scenic route, a - trunc(a/b)*b, since
         * x86 never did grow a frem instruction and was not about to start
         * on our account. ---- */
        case BIR_FREM: {
            if (ty_f64(X,I->type)){
                (void)be_fail(BC_E541,"cpu-x86-64","a double remainder"); X->n_errs++; break;
            }
            ld_fval(X,X_XMM0,I->operands[0],0); ld_fval(X,X_XMM1,I->operands[1],0);
            eb(X,0x0F);eb(X,0x28);modrm(X,3,X_XMM2,X_XMM0);                 /* movaps xmm2,xmm0 (a) */
            eb(X,0xF3);eb(X,0x0F);eb(X,0x5E);modrm(X,3,X_XMM0,X_XMM1);      /* divss xmm0,xmm1 (a/b) */
            eb(X,0xF3);eb(X,0x0F);eb(X,0x2C);modrm(X,3,X_RAX,X_XMM0);       /* cvttss2si eax,xmm0 (trunc) */
            eb(X,0xF3);eb(X,0x0F);eb(X,0x2A);modrm(X,3,X_XMM0,X_RAX);       /* cvtsi2ss xmm0,eax */
            eb(X,0xF3);eb(X,0x0F);eb(X,0x59);modrm(X,3,X_XMM0,X_XMM1);      /* mulss xmm0,xmm1 (*b) */
            eb(X,0x0F);eb(X,0x28);modrm(X,3,X_XMM1,X_XMM2);                 /* movaps xmm1,xmm2 (a) */
            eb(X,0xF3);eb(X,0x0F);eb(X,0x5C);modrm(X,3,X_XMM1,X_XMM0);      /* subss xmm1,xmm0 (a - ...) */
            mv_xx(X,X_XMM0,X_XMM1); st_frnd(X,ix); break; }

        /* ---- float compare -> i1. ucomiss sets the unsigned flags,
         * setcc reads them, movzx widens the bool. ---- */
        case BIR_FCMP: {
            int w64=ty_f64(X,val_type(X,I->operands[0]))||ty_f64(X,val_type(X,I->operands[1]));
            ld_fval(X,X_XMM0,I->operands[0],w64); ld_fval(X,X_XMM1,I->operands[1],w64);
            int sw, cc=fcmp_cc(I->subop,&sw);
            if (w64) eb(X,0x66);
            eb(X,0x0F);eb(X,0x2E);                                          /* ucomiss a,b or b,a */
            modrm(X,3,sw?X_XMM1:X_XMM0,sw?X_XMM0:X_XMM1);
            eb(X,0x0F);eb(X,(uint8_t)(0x90+cc));modrm(X,3,0,X_RAX);         /* setcc al */
            if (I->subop==BIR_FCMP_UNE){                    /* NaN sets ZF and PF */
                eb(X,0x0F);eb(X,0x9A);modrm(X,3,0,X_RCX);                   /* setp cl */
                eb(X,0x08);modrm(X,3,X_RCX,X_RAX); }                        /* or al,cl */
            if (I->subop==BIR_FCMP_OEQ){
                eb(X,0x0F);eb(X,0x9B);modrm(X,3,0,X_RCX);                   /* setnp cl */
                eb(X,0x20);modrm(X,3,X_RCX,X_RAX); }                        /* and al,cl */
            rexw(X,0,X_RAX);eb(X,0x0F);eb(X,0xB6);modrm(X,3,X_RAX,X_RAX);   /* movzx rax,al */
            st_val(X,X_RAX,ix); break; }

        /* ---- select. cond ? a : b. Integers ride cmov; floats get
         * blended by their bits, so cmov works on those too without xmm ever
         * hearing about the choice. ---- */
        case BIR_SELECT: {
            if (is_float_ty(X,I->type) && !ty_f64(X,I->type)){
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
            eb(X,ty_f64(X,I->type)?0xF2:0xF3); if(ty_w(X,val_type_x(X,I->operands[0]))>32) rexw(X,X_XMM0,X_RAX);
            eb(X,0x0F);eb(X,0x2A);modrm(X,3,X_XMM0,X_RAX);
            st_frnd(X,ix); break;
        case BIR_UITOFP: load_val(X,X_RAX,I->operands[0]); zext_to(X,ty_w(X,val_type_x(X,I->operands[0])));
            eb(X,ty_f64(X,I->type)?0xF2:0xF3);rexw(X,X_XMM0,X_RAX);eb(X,0x0F);eb(X,0x2A);modrm(X,3,X_XMM0,X_RAX);
            st_frnd(X,ix); break;
        case BIR_FPTOSI: ld_fval(X,X_XMM0,I->operands[0],ty_f64(X,val_type(X,I->operands[0])));
            eb(X,ty_f64(X,val_type(X,I->operands[0]))?0xF2:0xF3);rexw(X,X_RAX,X_XMM0);eb(X,0x0F);eb(X,0x2C);modrm(X,3,X_RAX,X_XMM0);
            sext_to(X,ty_w(X,I->type)); st_val(X,X_RAX,ix); break;
        case BIR_FPTOUI: ld_fval(X,X_XMM0,I->operands[0],ty_f64(X,val_type(X,I->operands[0])));
            eb(X,ty_f64(X,val_type(X,I->operands[0]))?0xF2:0xF3);rexw(X,X_RAX,X_XMM0);eb(X,0x0F);eb(X,0x2C);modrm(X,3,X_RAX,X_XMM0);
            zext_to(X,ty_w(X,I->type)); st_val(X,X_RAX,ix); break;

        case BIR_FPEXT: case BIR_FPTRUNC: {
            int f=ty_f64(X,val_type(X,I->operands[0])), t=ty_f64(X,I->type);
            if (f && ty_half(X,I->type)){
                (void)be_fail(BC_E541,"cpu-x86-64","a double narrowed straight to a half"); X->n_errs++; break;
            }
            ld_fval(X,X_XMM0,I->operands[0],f);
            if (f!=t) fpx(X,f,0x5A,X_XMM0,X_XMM0);
            if (I->op==BIR_FPTRUNC) st_frnd(X,ix); else st_fval(X,X_XMM0,ix);
            break; }

        /* ---- reinterpret the bits (32-bit), and pointer<->int. ---- */
        case BIR_BITCAST: {
            uint32_t srct=val_type_x(X,I->operands[0]);
            int sh=ty_half(X,srct), dh=ty_half(X,I->type);
            if (sh) { ld_fval(X,X_XMM0,I->operands[0],0); do_half(X,sh); }
            else if (dh) load_val(X,X_RAX,I->operands[0]);
            if (dh) { un_half(X,dh); st_fval(X,X_XMM0,ix); break; }
            if (sh) { sext_to(X,ty_w(X,I->type)); st_val(X,X_RAX,ix); break; }
            if (ty_f64(X,srct)||ty_f64(X,I->type)){ load_val(X,X_RAX,I->operands[0]); st_val(X,X_RAX,ix); break; }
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
        case BIR_SQRT: ld_fval(X,X_XMM0,I->operands[0],ty_f64(X,I->type));
            fpx(X,ty_f64(X,I->type),0x51,X_XMM0,X_XMM0);      /* sqrtss xmm0,xmm0 */
            st_frnd(X,ix); break;
        case BIR_FABS:
            if (ty_f64(X,I->type)){
                load_val(X,X_RAX,I->operands[0]);
                rexw(X,0,X_RAX);eb(X,0x0F);eb(X,0xBA);modrm(X,3,6,X_RAX);eb(X,63);
                st_val(X,X_RAX,ix); break;
            }
            ld_fbits(X,X_RAX,I->operands[0]);
            eb(X,0x25);ei32(X,0x7FFFFFFF);                                 /* and eax,0x7FFFFFFF */
            st_fbit(X,X_RAX,ix); break;            /* mov [rbp+s],eax */
        case BIR_RCP: case BIR_RSQ: {
            int w64=ty_f64(X,I->type);
            ld_fval(X,X_XMM1,I->operands[0],w64);
            if (I->op==BIR_RSQ) fpx(X,w64,0x51,X_XMM1,X_XMM1);
            mov_imm(X,X_RAX,w64?0x3FF0000000000000ll:0x3F800000ll); mv_xr(X,X_XMM0,X_RAX,w64);
            fpx(X,w64,0x5E,X_XMM0,X_XMM1);
            st_frnd(X,ix); break; }
        case BIR_FLOOR: case BIR_CEIL: case BIR_FTRUNC: case BIR_RNDNE: {
            uint8_t mode=(I->op==BIR_FLOOR)?1:(I->op==BIR_CEIL)?2:(I->op==BIR_FTRUNC)?3:0;
            ld_fval(X,X_XMM0,I->operands[0],ty_f64(X,I->type));
            eb(X,0x66);eb(X,0x0F);eb(X,0x3A);eb(X,ty_f64(X,I->type)?0x0B:0x0A);modrm(X,3,X_XMM0,X_XMM0);eb(X,mode); /* roundss */
            st_fval(X,X_XMM0,ix); break; }

        /* ---- Transcendentals the chip does not do in one instruction, so
         * they go out to libm and the linker earns its keep. sin and cos
         * arrive in turns (the frontend pre-scales by 1/2pi for the GPU's
         * hardware sin), and libm wants radians, so wind the 2pi back in
         * first. exp2 and log2 are already in the units libm uses. ---- */
        case BIR_SIN: case BIR_COS: {
            const char *fn=(I->op==BIR_SIN)?"sinf":"cosf";
            if (ty_f64(X,I->type)){
                (void)be_fail(BC_E541,"cpu-x86-64","a double sine or cosine"); X->n_errs++; break;
            }
            ld_fval(X,X_XMM0,I->operands[0],0);
            mov_imm(X,X_RAX,0x40C90FDB);                                /* 2pi as f32 */
            eb(X,0x66);eb(X,0x0F);eb(X,0x6E);modrm(X,3,X_XMM1,X_RAX);   /* movd xmm1,2pi */
            eb(X,0xF3);eb(X,0x0F);eb(X,0x59);modrm(X,3,X_XMM0,X_XMM1);  /* mulss xmm0,xmm1 */
            emit_call_ext(X,fn);
            st_frnd(X,ix); break; }
        case BIR_EXP2: call_libm1(X,"exp2f","exp2", I->operands[0], ix); break;
        case BIR_LOG2: call_libm1(X,"log2f","log2", I->operands[0], ix); break;

        /* ---- Atomics. The SIMT loop runs one thread at a time, so an
         * atomic is a load, an op, and a store, handing back the old value
         * the way CUDA promises. No lock prefix: there is nobody else in the
         * building to race. ---- */
        case BIR_ATOMIC_ADD: case BIR_ATOMIC_SUB: case BIR_ATOMIC_AND:
        case BIR_ATOMIC_OR:  case BIR_ATOMIC_XOR: case BIR_ATOMIC_MIN:
        case BIR_ATOMIC_MAX: case BIR_ATOMIC_XCHG: {
            if (x86_fatm(X,I,ix)) break;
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
            if (x86_fatm(X,I,ix)) break;
            int w64=(int_w(X,I->type)==64);
            load_val(X,X_RCX,I->operands[0]);
            if (w64) rexw(X,X_RAX,X_RCX);
            eb(X,0x8B);modrm(X,0,X_RAX,X_RCX);
            if (!w64) sext_to(X,32);
            st_val(X,X_RAX,ix); break; }
        case BIR_ATOMIC_STORE: {
            if (x86_fatm(X,I,ix)) break;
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
        case BIR_LANE_ID: mov_imm(X,X_RAX,0); st_val(X,X_RAX,ix); break;
        case BIR_ICMP: { load_val(X,X_RAX,I->operands[0]);load_val(X,X_RCX,I->operands[1]); rexw(X,X_RCX,X_RAX);eb(X,0x39);modrm(X,3,X_RCX,X_RAX); int cc; switch(I->subop){ case BIR_ICMP_EQ:cc=XCC_E;break; case BIR_ICMP_NE:cc=XCC_NE;break; case BIR_ICMP_SLT:cc=XCC_L;break; case BIR_ICMP_SLE:cc=XCC_LE;break; case BIR_ICMP_SGT:cc=XCC_G;break; case BIR_ICMP_SGE:cc=XCC_GE;break; case BIR_ICMP_ULT:cc=XCC_B;break; case BIR_ICMP_ULE:cc=XCC_BE;break; case BIR_ICMP_UGT:cc=XCC_A;break; case BIR_ICMP_UGE:cc=XCC_AE;break; default:cc=XCC_NE;break; } eb(X,0x0F);eb(X,(uint8_t)(0x90+cc));modrm(X,3,0,X_RAX); rexw(X,0,X_RAX);eb(X,0x0F);eb(X,0xB6);modrm(X,3,X_RAX,X_RAX); st_val(X,X_RAX,ix); break; }
        case BIR_BR: { uint32_t cur=F->first_block+b; emit_phi_copies(X,I->operands[0],cur); if (X->peep && I->operands[0]==nxt) break; eb(X,0xE9); bfix(X,I->operands[0]); break; }
        case BIR_BR_COND: { uint32_t cur=F->first_block+b;
            if (X->peep){ pp_br(X,I,ix,B->first_inst,cur,nxt); break; }
            load_val(X,X_RAX,I->operands[0]); rexw(X,0,X_RAX);eb(X,0x85);modrm(X,3,X_RAX,X_RAX); /* test cond */
            eb(X,0x0F);eb(X,0x84); uint32_t jefix=X->codelen; ei32(X,0); /* je -> false_pad (patched below) */
            emit_phi_copies(X,I->operands[1],cur); /* true edge */
            eb(X,0xE9); bfix(X,I->operands[1]);
            pat32(X,jefix,(int32_t)X->codelen-(int32_t)(jefix+4));
            emit_phi_copies(X,I->operands[2],cur); /* false edge */
            eb(X,0xE9); bfix(X,I->operands[2]); break; }
        case BIR_SWITCH: {
            uint32_t cur=F->first_block+b, no=(I->num_operands==BIR_OPERANDS_OVERFLOW)?I->operands[1]:I->num_operands;
            for (uint32_t j=2;j+1<no;j+=2){
                uint32_t to=bir_oper(X->M,I,j+1);
                load_val(X,X_RAX,bir_oper(X->M,I,0));
                load_val(X,X_RCX,bir_oper(X->M,I,j));
                rexw(X,X_RCX,X_RAX);eb(X,0x39);modrm(X,3,X_RCX,X_RAX);
                eb(X,0x0F);eb(X,0x85); uint32_t nx=X->codelen; ei32(X,0);
                emit_phi_copies(X,to,cur); eb(X,0xE9); bfix(X,to);
                pat32(X,nx,(int32_t)X->codelen-(int32_t)(nx+4));
            }
            emit_phi_copies(X,bir_oper(X->M,I,1),cur); eb(X,0xE9); bfix(X,bir_oper(X->M,I,1));
            break; }
        case BIR_PHI: break; /* resolved by predecessor edge-copies */
        case BIR_RET:
            if (is_kernel){ /* return = this thread is done; jump to loop continue */
                eb(X,0xE9); if(n_ret<CPU_RET_MAX) retfix[n_ret++]=X->codelen;
                else cpu_cap(X,"kernel return sites",(unsigned)CPU_RET_MAX);
                ei32(X,0);
            } else { /* plain function: inline epilogue (a RET block need not be last) */
                if(I->num_operands){
                    /* a float goes back in xmm0, which is where the call site looks for it */
                    if (is_float_ty(X,val_type_x(X,I->operands[0]))) ld_fval(X,X_XMM0,I->operands[0],ty_f64(X,val_type(X,I->operands[0])));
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
            int gi=0,xi=0,ns=0,mix=0;
            uint32_t nops=(I->num_operands==BIR_OPERANDS_OVERFLOW)?I->operands[1]:I->num_operands;
            X->npm=0;
            rexw(X,0,X_RSP);eb(X,0x83);modrm(X,3,4,X_RSP);eb(X,0xF0);   /* and rsp,-16 */
            for (uint32_t a=1;a<nops;a++){
                uint32_t av=bir_oper(X->M,I,a);
                int isf=cF && param_is_float(X,cF,(uint16_t)(a-1));
                if (cF && (is_float_ty(X,val_type(X,av))!=isf
                           || (isf && ty_f64(X,val_type(X,av))!=ty_f64(X,par_ty(X,cF,(uint16_t)(a-1)))))) mix=1;
                if (!cF || ty_agg(X,val_type(X,av)) || ty_agg(X,par_ty(X,cF,(uint16_t)(a-1)))) mix=1;
                if (isf && xi<8) pm_add(X,PK_XMM,xi++,av);
                else if (!isf && gi<6) pm_add(X,PK_GPR,iarg[gi++],av);
                else {
                    load_val(X,X_RAX,av);
                    rexw(X,X_RAX,0);eb(X,0x89);modrm(X,2,X_RAX,X_RSP);eb(X,0x24);ei32(X,8*ns++);
                }
            }
            if (mix){
                (void)be_fail(BC_E541,"cpu-x86-64","a device call whose arguments do not match the callee");
                X->n_errs++; X->npm=0; break;
            }
            pm_run(X,X_RAX);
            cfix(X,callee);
            if (is_float_ty(X,I->type)) st_fval(X,X_XMM0,ix);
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
        case BIR_PRINTF: x86_prt(X,I,ix,prt); break;
        case BIR_FENCE: eb(X,0x0F);eb(X,0xAE);eb(X,0xF0); break;
        case BIR_NANOSLP: break;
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
        pat32(X,jge_fix,(int32_t)loop_end-(int32_t)(jge_fix+4));
        for(int k=0;k<n_ret;k++) pat32(X,retfix[k],(int32_t)loop_cont-(int32_t)(retfix[k]+4));
    }
    x86_epi(X,csu,cso);
    /* patch branch rel32: target block offset - (fixup_end) */
    for(int k=0;k<X->n_fix;k++){ uint32_t bo=X->blk_off[X->fix[k].blk]; pat32(X,X->fix[k].off,(int32_t)bo-(int32_t)(X->fix[k].off+4)); } X->n_fix=0;
}

int cpu_expo(const bir_module_t *M,uint32_t fi){
    if (fi>=M->num_funcs) return 0;
    if (M->funcs[fi].cuda_flags&CUDA_GLOBAL) return 1;
    for (uint32_t i=0;fi==0u && i<M->num_funcs;i++) if (M->funcs[i].cuda_flags&CUDA_GLOBAL) return 0;
    return fi==0u;
}

static void cpu_mark(cpu_mod_t *X){
    const bir_module_t *M=X->M; uint32_t n=0;
    for (uint32_t f=0;f<M->num_funcs && f<BIR_MAX_FUNCS;f++)
        if (cpu_expo(M,f)){ X->live[f]=1; X->work[n++]=f; }
    KA_GUARD(g,BIR_MAX_FUNCS+1);
    while (n && g--){
        const bir_func_t *F=&M->funcs[X->work[--n]];
        for (uint32_t b=0;b<F->num_blocks;b++){
            const bir_block_t *B=&M->blocks[F->first_block+b];
            for (uint32_t i=0;i<B->num_insts;i++){
                const bir_inst_t *I=&M->insts[B->first_inst+i]; uint32_t c;
                if (I->op!=BIR_CALL && I->op!=BIR_FNREF) continue;
                c=bir_oper(M,I,0);
                if (c>=M->num_funcs || X->live[c]) continue;
                X->live[c]=1; X->work[n++]=c;
            }
        }
    }
}

void cpu_init(cpu_mod_t *X,const bir_module_t *M){ memset(X,0,sizeof(*X)); X->M=M; }
int cpu_emit(cpu_mod_t *X){
    if (cpu_ro(X)!=0) return -1;
    cpu_mark(X);
    if (X->peep) pp_uses(X);
    for(uint32_t f=0;f<X->M->num_funcs;f++){
        if (X->live[f]) cpu_func(X,&X->M->funcs[f]);
        else X->func_off[f]=X->codelen;
    }
    x86_hlps(X);
    /* Every function has landed, so every call hole can be filled now:
     * rel32 = where the callee starts - (the byte after the rel32). */
    for(int k=0;k<X->n_callfix;k++){
        uint32_t site=X->callfix[k].off;
        uint32_t fn=X->callfix[k].func, h=fn-CPU_HLP;
        uint32_t tgt=(fn<X->M->num_funcs)?X->func_off[fn]:(h<HF_N)?X->hlp[h]:site;
        pat32(X,site,(int32_t)tgt-(int32_t)(site+4));
    }
    return 0;
}
