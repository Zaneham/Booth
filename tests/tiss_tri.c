/* Triton. It's Python, but wearing a very funny hat. */

#include "tiss.h"
#include <string.h>

/* The body of a loop whose name was already bound read the old value, so the
 * first two loops wrote z[100] and the last one z[n]. */
static void iss350(void)
{
    static const int32_t want[8] = { 0, 7, 20, 3, 40, 7, 60, 7 };
    int32_t o[8];
    int n = 0;

    CHECK(is_run("tests/iss350.py", "i32:3", o));
    for (int i = 0; i < 8; i++) CHEQ(o[i], want[i]);

    CHNE(th_run(BC_BIN " --triton --ir tests/iss350_bad.py", obuf, TH_BUFSZ), 0);
    for (const char *p = obuf; (p = strstr(p, "cannot be read after its loop")) != NULL; p++) n++;
    CHEQ(n, 2);
    CHECK(strstr(obuf, "loop-carried reassignment") != NULL);
    PASS();
}
TH_REG("iss", 350, "a Triton loop binds its own counter", iss350)
