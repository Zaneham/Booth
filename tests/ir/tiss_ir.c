/* The intermediate representation. Huzzah! Please, no C++ in this area,
 * please. Please mind the gap. */

#include "tiss.h"

static void iss317(void)
{
    CHEQ(th_run(BC_BIN " --ir tests/ir/kernels/iss317.cu", obuf, TH_BUFSZ), 0);
    CHECK(strstr(obuf, "alloca") == NULL);
    CHECK(strstr(obuf, "[switch.case.0: 1]") != NULL);
    CHECK(strstr(obuf, "[switch.case.23: 70]") != NULL);
    CHECK(strstr(obuf, "[switch.default: 99]") != NULL);
    CHEQ(th_run(BC_BIN " --nvidia-ptx tests/ir/kernels/iss317.cu -o build/iss.ptx", obuf, TH_BUFSZ), 0);
    CHEQ(th_run(BC_BIN " --amdgpu tests/ir/kernels/iss317.cu -o build/iss.s", obuf, TH_BUFSZ), 0);
    PASS();
}
TH_REG("iss", 317, "#317 a wide switch leaves no slot on the stack", iss317)
