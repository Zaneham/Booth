/* cx_feat.c -- which instruction sets we may use on this CPU
 *
 * The CPU having AVX is not enough. The OS also has to save the wide
 * registers when it switches threads, and XCR0 is where it says so.
 * Bits are from the Intel SDM, Vol. 1 sections 14.5.3 and 15.2, and the
 * CPUID page in Vol. 2A. */

#include "cx.h"

#define ID1_WANT  0x18000000u  /* leaf 1 ECX: OSXSAVE 27, AVX 28 */
#define ID1_FMA   0x00001000u  /* leaf 1 ECX: FMA 12 */
#define ID7_AVX2  0x00000020u  /* leaf 7 EBX: AVX2 5 */
#define ID7_A512  0xC0030000u  /* leaf 7 EBX: F 16, DQ 17, BW 30, VL 31 */
#define ID7_VNNI  0x00000800u  /* leaf 7 ECX: AVX512_VNNI 11 */
#define XCR_YMM   0x06u        /* XMM and YMM state */
#define XCR_ZMM   0xE6u        /* and the mask registers and both ZMM halves */

uint32_t cx_feat(void)
{
    uint32_t f = 0;
#if CX_X64
    uint32_t r[4], top, xcr;

    cx_id(0, 0, r);
    top = r[0];
    if (top < 1u) return 0;

    cx_id(1, 0, r);
    if ((r[2] & ID1_WANT) != ID1_WANT) return 0;
    xcr = cx_xcr();
    if ((xcr & XCR_YMM) != XCR_YMM) return 0;
    if (r[2] & ID1_FMA) f |= CX_FMA;

    if (top < 7u) return f;
    cx_id(7, 0, r);
    if (r[1] & ID7_AVX2) f |= CX_AVX2;
    if ((xcr & XCR_ZMM) == XCR_ZMM && (r[1] & ID7_A512) == ID7_A512) {
        f |= CX_AVX512;
        if (r[2] & ID7_VNNI) f |= CX_VNNI;
    }
#endif
    return f;
}
