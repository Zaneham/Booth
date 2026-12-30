/* Triton. It's Python, but wearing a very funny hat. */

#include "tiss.h"
#include <string.h>

/* n is clamped to 5, so 9 and 5 agree. A 4 makes j < n - 3 false one step
 * sooner and leaves by the return. */
static void iss193(void)
{
    static const int32_t big[8] = { 7, 0, 0, 7, 11, 99, 53, 1 };
    static const int32_t small[8] = { 7, 0, 0, 7, 99, 99, 41, 0 };
    static const float tile[8] = { 1.0f, 1.0f, 1.0f, 1.0f, 10.0f, 10.0f, 10.0f, 10.0f };
    static const char *const refused[] = {
        "iss193_bad.py:10:", "with different types or shapes",
        "an if needs a scalar", "return inside a loop", "loop-carried reassignment"
    };
    int32_t o[8];

    CHECK(is_run("tests/iss193.py", "i32:9 i32:1", o));
    CHEQ(memcmp(o, big, sizeof big), 0);
    CHECK(is_run("tests/iss193.py", "i32:4 i32:1", o));
    CHEQ(memcmp(o, small, sizeof small), 0);
    CHECK(is_run("tests/iss193_tile.py", "i32:2", o));
    CHEQ(memcmp(o, tile, sizeof tile), 0);
    CHECK(is_run("tests/iss193_tile.py", "i32:1", o));
    for (int i = 0; i < 4; i++) CHEQ(o[i], 0);     /* the rest is not written */

    CHNE(th_run(BC_BIN " --triton --ir tests/iss193_bad.py", obuf, TH_BUFSZ), 0);
    for (int i = 0; i < 5; i++) CHECK(strstr(obuf, refused[i]) != NULL);
    PASS();
}
TH_REG("iss", 193, "Triton if/elif/else and nested loops", iss193)
