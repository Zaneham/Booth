/* cpu_elf.c -- ELF64 relocatable object. The kernel is exported as a global
 * function symbol, and any calls it makes out to libm turn up as undefined
 * globals with matching .rela.text entries, so the linker can chase them
 * down and fill in the call sites. Seven sections (NULL, .text, .rela.text,
 * .shstrtab, .symtab, .strtab, .rodata), byte-at-a-time, no library, no nonsense. */

#include "cpu.h"
#include <stdio.h>
#include <string.h>

static void p32(FILE*f,uint32_t v){fputc((int)(v&0xff),f);fputc((int)((v>>8)&0xff),f);fputc((int)((v>>16)&0xff),f);fputc((int)((v>>24)&0xff),f);}
static void p64(FILE*f,uint64_t v){p32(f,(uint32_t)v);p32(f,(uint32_t)(v>>32));}
static void p16(FILE*f,unsigned v){fputc((int)(v&0xff),f);fputc((int)((v>>8)&0xff),f);}

static const char *elf_nm(const bir_module_t *M, uint32_t i)
{
    uint32_t o = M->funcs[i].name;
    return o < M->string_len ? &M->strings[o] : "kernel";
}

/* The name function i is exported under, or NULL if it gets no symbol.
 * Overloaded kernels share a name, which only the first can have. */
const char *cpu_ksym(const bir_module_t *M, uint32_t i)
{
    const char *n;
    if (!cpu_expo(M, i)) return NULL;
    n = elf_nm(M, i);
    for (uint32_t k = 0; k < i; k++)
        if (cpu_expo(M, k) && strcmp(elf_nm(M, k), n) == 0) return NULL;
    return n;
}

static void elf_ro(const cpu_mod_t *X, FILE *f)
{
    const bir_module_t *M = X->M;
    uint32_t at = 0;
    for (uint32_t gi = 0; gi < M->num_globals && at < X->rolen; gi++) {
        if (!bir_global_is_bytes(M, gi)) continue;
        const bir_const_t *C = &M->consts[BIR_VAL_INDEX(M->globals[gi].initializer)];
        uint32_t nb = bir_bsz(M, M->globals[gi].type, 8);
        fwrite(&M->strings[C->d.bytes.off], 1, C->d.bytes.len, f);
        for (uint32_t i = C->d.bytes.len; i < nb; i++) fputc(0, f);
        at += nb;
    }
}

int cpu_elf(const cpu_mod_t *X, const char *path)
{
    const uint32_t nf = X->M->num_funcs;
    FILE *f = fopen(path,"wb"); if(!f) return -1;

    uint32_t nk=0, st=1;
    for (uint32_t i=0;i<nf;i++){
        const char *kn=cpu_ksym(X->M,i);
        if (kn){ nk++; st+=(uint32_t)strlen(kn)+1u; }
    }
    for (int i=0;i<X->n_extsym;i++) st+=(uint32_t)strlen(X->extsym[i])+1u;

    /* ---- section-header string table ---- */
    char shstr[64]={0}; uint32_t sh=1;
    uint32_t o_text=sh; memcpy(shstr+sh,".text",6);      sh+=6;
    uint32_t o_rela=sh; memcpy(shstr+sh,".rela.text",11);sh+=11;
    uint32_t o_sst =sh; memcpy(shstr+sh,".shstrtab",10); sh+=10;
    uint32_t o_sym =sh; memcpy(shstr+sh,".symtab",8);    sh+=8;
    uint32_t o_str =sh; memcpy(shstr+sh,".strtab",8);    sh+=8;
    uint32_t o_ro  =sh; memcpy(shstr+sh,".rodata",8);    sh+=8;

    uint32_t nsym  = 2 + nk + (uint32_t)X->n_extsym;
    uint64_t relasz= (uint64_t)X->n_reloc*24;
    uint64_t symsz = (uint64_t)nsym*24;

    uint64_t eh=64;
    uint64_t text = eh;
    uint64_t rela = text + X->codelen;
    uint64_t ss   = rela + relasz;
    uint64_t sy   = ss + sh;
    uint64_t str2 = sy + symsz;
    uint64_t ro   = str2 + st;
    uint64_t shoff= ro + X->rolen;

    /* ---- ELF header: REL, x86-64, 7 sections, shstrtab at index 3 ---- */
    p32(f,0x464c457f);fputc(2,f);fputc(1,f);fputc(1,f);fputc(0,f);for(int i=0;i<8;i++)fputc(0,f);
    p16(f,1);p16(f,62);p32(f,1);p64(f,0);p64(f,0);p64(f,shoff);p32(f,0);p16(f,64);p16(f,0);p16(f,0);p16(f,64);p16(f,7);p16(f,3);

    /* ---- .text ---- */
    fwrite(X->code,1,X->codelen,f);

    /* ---- .rela.text: R_X86_64_PLT32 to an external, R_X86_64_PC32 into .rodata ---- */
    for (int i=0;i<X->n_reloc;i++){
        int lit = X->reloc[i].sym == CPU_RO_SYM;
        uint64_t sy_i = lit ? 1u : (uint64_t)2 + nk + X->reloc[i].sym;
        p64(f,X->reloc[i].off);
        p64(f,(sy_i<<32) | (lit ? 2u : 4u));
        p64(f,(uint64_t)(int64_t)X->reloc[i].add);
    }

    /* ---- .shstrtab ---- */
    fwrite(shstr,1,(size_t)sh,f);

    /* ---- .symtab: NULL, .rodata, kernels (global func, defined), then undef globals ---- */
    uint32_t sn=1;
    p32(f,0);p32(f,0);p64(f,0);p64(f,0);
    p32(f,0);fputc(0x03,f);fputc(0,f);p16(f,6);p64(f,0);p64(f,0);
    for (uint32_t i=0;i<nf;i++){
        const char *kn=cpu_ksym(X->M,i);
        if (!kn) continue;
        uint32_t end = (i+1<nf) ? X->func_off[i+1] : X->codelen;
        p32(f,sn);fputc(0x12,f);fputc(0,f);p16(f,1);p64(f,X->func_off[i]);p64(f,end-X->func_off[i]);
        sn+=(uint32_t)strlen(kn)+1u;
    }
    for (int i=0;i<X->n_extsym;i++){
        p32(f,sn);fputc(0x10,f);fputc(0,f);p16(f,0);p64(f,0);p64(f,0);
        sn+=(uint32_t)strlen(X->extsym[i])+1u;
    }

    /* ---- .strtab ---- */
    fputc(0,f);
    for (uint32_t i=0;i<nf;i++){
        const char *kn=cpu_ksym(X->M,i);
        if (kn) fwrite(kn,1,strlen(kn)+1u,f);
    }
    for (int i=0;i<X->n_extsym;i++) fwrite(X->extsym[i],1,strlen(X->extsym[i])+1u,f);

    /* ---- .rodata ---- */
    elf_ro(X,f);

    /* ---- section headers ---- */
    p32(f,0);p32(f,0);p64(f,0);p64(f,0);p64(f,0);p64(f,0);p32(f,0);p32(f,0);p64(f,0);p64(f,0);                         /* [0] NULL */
    p32(f,o_text);p32(f,1);p64(f,6);p64(f,0);p64(f,text);p64(f,X->codelen);p32(f,0);p32(f,0);p64(f,16);p64(f,0);       /* [1] .text */
    p32(f,o_rela);p32(f,4);p64(f,0);p64(f,0);p64(f,rela);p64(f,relasz);p32(f,4);p32(f,1);p64(f,8);p64(f,24);           /* [2] .rela.text -> symtab(4), applies to .text(1) */
    p32(f,o_sst );p32(f,3);p64(f,0);p64(f,0);p64(f,ss);p64(f,(uint64_t)sh);p32(f,0);p32(f,0);p64(f,1);p64(f,0);        /* [3] .shstrtab */
    p32(f,o_sym );p32(f,2);p64(f,0);p64(f,0);p64(f,sy);p64(f,symsz);p32(f,5);p32(f,2);p64(f,8);p64(f,24);             /* [4] .symtab -> strtab(5), first global = 2 */
    p32(f,o_str );p32(f,3);p64(f,0);p64(f,0);p64(f,str2);p64(f,(uint64_t)st);p32(f,0);p32(f,0);p64(f,1);p64(f,0);      /* [5] .strtab */
    p32(f,o_ro  );p32(f,1);p64(f,2);p64(f,0);p64(f,ro);p64(f,X->rolen);p32(f,0);p32(f,0);p64(f,1);p64(f,0);            /* [6] .rodata */

    int bad = ferror(f);
    if (fclose(f) != 0) bad = 1;
    return bad ? -1 : 0;
}
