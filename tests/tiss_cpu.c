/* The CPU. The GPU's step brother. */

#include "tiss.h"
#include <stdio.h>

/* The name of symbol i in the --cpu or --rv64 object is_file() read, or for
 * i = 0 the name the first relocation points at. Sections 2, 4 and 5 are
 * .rela.text, .symtab and .strtab. */
static const char *sym_nm(uint64_t i)
{
    size_t sh  = (size_t)is_le(0x28, 8);
    size_t rel = (size_t)is_le(sh + 2 * 64 + 0x18, 8);
    size_t sym = (size_t)is_le(sh + 4 * 64 + 0x18, 8);
    size_t str = (size_t)is_le(sh + 5 * 64 + 0x18, 8);

    if (i == 0) i = is_le(rel + 12, 4);
    str += (size_t)is_le(sym + 24 * i, 4);
    return str < TI_SBUF ? &sbuf[str] : "";
}

static void iss354(void)
{
    /* --cpu has a symbol for .rodata ahead of the kernels. */
    static const struct { const char *flag; int at; } be[] = { { "--cpu", 2 }, { "--rv64", 1 } };
    int32_t o[8];

    CHECK(is_run("tests/iss354.cu", "first", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], i + 10);
    CHECK(is_run("tests/iss354.cu", "second", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], i + 20);

    for (int i = 0; i < 2; i++) {
        char cmd[256];

        snprintf(cmd, sizeof cmd, "%s %s -DLIBM tests/iss354.cu -o build/iss354.o", BC_BIN, be[i].flag);
        CHEQ(th_run(cmd, obuf, TH_BUFSZ), 0);
        CHECK(is_file("build/iss354.o") > 64);
        CHSTR(sym_nm(be[i].at), "first");
        CHSTR(sym_nm(be[i].at + 1), "second");
        CHSTR(sym_nm(be[i].at + 2), "third");
        CHSTR(sym_nm(0), "cosf");
    }
    PASS();
}
TH_REG("iss", 354, "every kernel of a file gets a CPU symbol", iss354)
