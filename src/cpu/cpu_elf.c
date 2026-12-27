/* cpu_elf.c -- ELF64 relocatable object. Each kernel is exported as a global
 * function symbol at its own offset. Device helpers share the .text and are
 * reached by internal rel32, so they get none. Calls out to libm turn up as
 * undefined globals with matching .rela.text entries, so the linker can chase
 * them down and fill in the call sites. Six sections (NULL, .text, .rela.text,
 * .shstrtab, .symtab, .strtab), byte-at-a-time, no library, no nonsense. */

#include "cpu.h"
#include <stdio.h>
#include <string.h>

static void p32(FILE*f,uint32_t v){fputc((int)(v&0xff),f);fputc((int)((v>>8)&0xff),f);fputc((int)((v>>16)&0xff),f);fputc((int)((v>>24)&0xff),f);}
static void p64(FILE*f,uint64_t v){p32(f,(uint32_t)v);p32(f,(uint32_t)(v>>32));}
static void p16(FILE*f,unsigned v){fputc((int)(v&0xff),f);fputc((int)((v>>8)&0xff),f);}

/* The name function i is exported under, or NULL if it gets no symbol. Every
 * kernel gets one. Overloaded kernels share a name, which only the first can
 * have. A module with no kernel exports its first function. */
const char *cpu_ksym(const bir_module_t *M, uint32_t i)
{
    const bir_func_t *F = &M->funcs[i];
    const char *n = F->name < M->string_len ? &M->strings[F->name] : "kernel";
    int kern = (F->cuda_flags & CUDA_GLOBAL) != 0;
    if (!kern && i > 0) return NULL;
    for (uint32_t k = 0; k < M->num_funcs; k++) {
        const bir_func_t *G = &M->funcs[k];
        if (k == i || !(G->cuda_flags & CUDA_GLOBAL)) continue;
        if (!kern) return NULL;
        if (k < i && G->name < M->string_len
            && strcmp(&M->strings[G->name], n) == 0) return NULL;
    }
    return n;
}

int cpu_elf(const cpu_mod_t *X, const char *path)
{
    FILE *f = fopen(path,"wb"); if(!f) return -1;
    const bir_module_t *M = X->M;

    /* ---- section-header string table ---- */
    char shstr[64]={0}; uint32_t sh=1;
    uint32_t o_text=sh; memcpy(shstr+sh,".text",6);      sh+=6;
    uint32_t o_rela=sh; memcpy(shstr+sh,".rela.text",11);sh+=11;
    uint32_t o_sst =sh; memcpy(shstr+sh,".shstrtab",10); sh+=10;
    uint32_t o_sym =sh; memcpy(shstr+sh,".symtab",8);    sh+=8;
    uint32_t o_str =sh; memcpy(shstr+sh,".strtab",8);    sh+=8;

    /* ---- symbol string table: each kernel name, then each external ---- */
    uint32_t nk=0, st=1;
    for (uint32_t i=0;i<M->num_funcs;i++){
        const char *kn=cpu_ksym(M,i);
        if (kn){ nk++; st+=(uint32_t)strlen(kn)+1; }
    }
    for (int i=0;i<X->n_extsym;i++) st+=(uint32_t)strlen(X->extsym[i])+1;

    uint32_t nsym  = 1 + nk + (uint32_t)X->n_extsym;       /* NULL + kernels + externals */
    uint64_t relasz= (uint64_t)X->n_reloc*24;
    uint64_t symsz = (uint64_t)nsym*24;

    uint64_t eh=64;
    uint64_t text = eh;
    uint64_t rela = text + X->codelen;
    uint64_t ss   = rela + relasz;
    uint64_t sy   = ss + sh;
    uint64_t str2 = sy + symsz;
    uint64_t shoff= str2 + st;

    /* ---- ELF header: REL, x86-64, 6 sections, shstrtab at index 3 ---- */
    p32(f,0x464c457f);fputc(2,f);fputc(1,f);fputc(1,f);fputc(0,f);for(int i=0;i<8;i++)fputc(0,f);
    p16(f,1);p16(f,62);p32(f,1);p64(f,0);p64(f,0);p64(f,shoff);p32(f,0);p16(f,64);p16(f,0);p16(f,0);p16(f,64);p16(f,6);p16(f,3);

    /* ---- .text ---- */
    fwrite(X->code,1,X->codelen,f);

    /* ---- .rela.text: every external call site, R_X86_64_PLT32, addend -4 ---- */
    for (int i=0;i<X->n_reloc;i++){
        p64(f,X->reloc[i].off);
        p64(f, ((uint64_t)(1+nk+X->reloc[i].sym)<<32) | 4u);
        p64(f,(uint64_t)(-4));
    }

    /* ---- .shstrtab ---- */
    fwrite(shstr,1,(size_t)sh,f);

    /* ---- .symtab: NULL, each kernel (global func, defined), then undef globals ---- */
    p32(f,0);p32(f,0);p64(f,0);p64(f,0);
    uint32_t s=1;
    for (uint32_t i=0;i<M->num_funcs;i++){
        const char *kn=cpu_ksym(M,i); if(!kn) continue;
        uint32_t end=(i+1<M->num_funcs)?X->func_off[i+1]:X->codelen;
        p32(f,s);fputc(0x12,f);fputc(0,f);p16(f,1);p64(f,X->func_off[i]);p64(f,end-X->func_off[i]);
        s+=(uint32_t)strlen(kn)+1;
    }
    for (int i=0;i<X->n_extsym;i++){
        p32(f,s);fputc(0x10,f);fputc(0,f);p16(f,0);p64(f,0);p64(f,0);
        s+=(uint32_t)strlen(X->extsym[i])+1;
    }

    /* ---- .strtab ---- */
    fputc(0,f);
    for (uint32_t i=0;i<M->num_funcs;i++){
        const char *kn=cpu_ksym(M,i);
        if (kn) fwrite(kn,1,strlen(kn)+1,f);
    }
    for (int i=0;i<X->n_extsym;i++) fwrite(X->extsym[i],1,strlen(X->extsym[i])+1,f);

    /* ---- section headers ---- */
    p32(f,0);p32(f,0);p64(f,0);p64(f,0);p64(f,0);p64(f,0);p32(f,0);p32(f,0);p64(f,0);p64(f,0);                         /* [0] NULL */
    p32(f,o_text);p32(f,1);p64(f,6);p64(f,0);p64(f,text);p64(f,X->codelen);p32(f,0);p32(f,0);p64(f,16);p64(f,0);       /* [1] .text */
    p32(f,o_rela);p32(f,4);p64(f,0);p64(f,0);p64(f,rela);p64(f,relasz);p32(f,4);p32(f,1);p64(f,8);p64(f,24);           /* [2] .rela.text -> symtab(4), applies to .text(1) */
    p32(f,o_sst );p32(f,3);p64(f,0);p64(f,0);p64(f,ss);p64(f,(uint64_t)sh);p32(f,0);p32(f,0);p64(f,1);p64(f,0);        /* [3] .shstrtab */
    p32(f,o_sym );p32(f,2);p64(f,0);p64(f,0);p64(f,sy);p64(f,symsz);p32(f,5);p32(f,1);p64(f,8);p64(f,24);             /* [4] .symtab -> strtab(5), first global = 1 */
    p32(f,o_str );p32(f,3);p64(f,0);p64(f,0);p64(f,str2);p64(f,(uint64_t)st);p32(f,0);p32(f,0);p64(f,1);p64(f,0);      /* [5] .strtab */

    fclose(f); return 0;
}
