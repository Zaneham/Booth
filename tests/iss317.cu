/* #317: the block after a wide switch has a predecessor per case, and
 * mem2reg has to keep up with it or every local stays in memory. */

__global__ void k(int *out, int sel)
{
    int r = 0;

    switch (sel) {
    case 0: r = 1; break;
    case 1: r = 4; break;
    case 2: r = 7; break;
    case 3: r = 10; break;
    case 4: r = 13; break;
    case 5: r = 16; break;
    case 6: r = 19; break;
    case 7: r = 22; break;
    case 8: r = 25; break;
    case 9: r = 28; break;
    case 10: r = 31; break;
    case 11: r = 34; break;
    case 12: r = 37; break;
    case 13: r = 40; break;
    case 14: r = 43; break;
    case 15: r = 46; break;
    case 16: r = 49; break;
    case 17: r = 52; break;
    case 18: r = 55; break;
    case 19: r = 58; break;
    case 20: r = 61; break;
    case 21: r = 64; break;
    case 22: r = 67; break;
    case 23: r = 70; break;
    default: r = 99; break;
    }
    out[threadIdx.x] = r;
}
