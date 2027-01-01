#include "tiss.h"

static void iss478(void)
{
    static const char *const want[] = {
        "icmp slt i64", ", 2147483648", "sdiv i64", ", 4294967295",
        "icmp ugt i32 2147483648,", "icmp ugt i32 4294967295,",
        "icmp sgt i64 4294967296,", "icmp ugt i64 4294967296,",
        "icmp ugt i64 -9223372036854775808,", "zext i32 4294967295 to i64",
        "icmp sgt i32 2147483647,", "icmp sgt i32 2147483646,",
        "icmp ugt i32 2147483649,", "icmp sgt i64 2147483649,",
        "icmp sgt i64 2147483648,", "icmp ugt i64 1,"
    };

    CHEQ(th_run(BC_BIN " --ir -O0 tests/fe/kernels/iss478.cu", sbuf, TI_SBUF), 0);
    for (size_t i = 0; i < sizeof want / sizeof want[0]; i++)
        CHNE(strstr(sbuf, want[i]), NULL);
#if defined(__x86_64__) || defined(_M_X64)
    static const int32_t lit[8] = { 1, 0, 0, 1, 1, 0, 0, 1 };
    static const int32_t widths[8] = { 1, 1, 0, 0, 1, 1, 0, 84 };
    int32_t out[8];

    CHECK(is_obj("tests/fe/kernels/iss478.cu", "lit", "", "i32:5", out));
    for (int i = 0; i < 8; i++) CHEQ(out[i], lit[i]);
    CHECK(is_obj("tests/fe/kernels/iss478.cu", "widths", "", "i32:-5", out));
    for (int i = 0; i < 8; i++) CHEQ(out[i], widths[i]);
#endif
    PASS();
}
TH_REG("iss", 478, "integer literals keep their width and sign", iss478)
