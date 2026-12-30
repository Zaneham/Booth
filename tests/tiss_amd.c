/* AMD. Imagine actually writing a manual down. Weirdos. */

#include "tiss.h"
#include <stdio.h>
#include <string.h>

/* Two kernels in one file. Growing the first one has to move the second one's
 * blocks along, both for phi copies and for spills. */
static void iss353(void)
{
    static const char *cap[] = { "", "--max-vgprs 2 " };
    FILE *f = fopen("build/iss353.cu", "w");
    CHNE(f, NULL);
    fputs("__global__ void a(int *z, int n){\n"
          "for (int i = 0; i < n; i++) z[i] = 1;\n"
          "for (int i = 0; i < n; i++) z[i] = 1; }\n"
          "__global__ void b(int *z, int n){\n"
          "for (int i = 0; i < n; i++) z[i] = 1; }\n", f);
    CHEQ(fclose(f), 0);

    for (int t = 0; t < 2; t++) {
        char cmd[128];
        snprintf(cmd, sizeof cmd, BC_BIN " --amdgpu --ssa-ra %sbuild/iss353.cu", cap[t]);
        CHEQ(th_run(cmd, obuf, TH_BUFSZ), 0);
        CHEQ(strstr(obuf, "still present after RA"), NULL);
    }
    PASS();
}
TH_REG("iss", 353, "--ssa-ra compiles a second kernel", iss353)
