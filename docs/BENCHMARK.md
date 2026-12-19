# Benchmark

[← back to README](../README.md)

`kath bench` compiles a kernel at `-O0`, `-O1` and `-O2`, times each one and
checks they all wrote the same output.

    kath bench examples/mandel.cu --nvidia-ptx --grid 16384 --block 256 out:m.bin:16777216 i32:2048 i32:2048 i32:1000

Machine: AMD Ryzen 5 7600X (Zen 4), NVIDIA RTX 4060 Ti (sm_89), driver 616.64,
Windows 11.

## 2026-12-19

Baseline. `examples/mandel.cu`, 2048 by 2048, at most 1000 iterations a pixel.

### RTX 4060 Ti, `--nvidia-ptx`

5 rounds of 20 launches. Times are the median for one launch.

| level | median | against `-O0` | round to round |
|---|---|---|---|
| `-O0` | 28.48 ms | 1.00x | 10.2% |
| `-O1` | 1.632 ms | 17.5x faster | 0.4% |
| `-O2` | 1.635 ms | 17.4x faster | 0.0% |

All three wrote the same output, and it matches the CPU backend at `-O2`.
`-O1` and `-O2` write the same PTX for this kernel.

### CPU, one thread

Booth is the median of 9 launches, gcc 13.2 is the best of 3 on the same loop in C.

| compiler | time | against gcc `-O2` |
|---|---|---|
| gcc `-O2` | 2.08 s | 1.00x |
| gcc `-O0` | 5.67 s | 2.73x slower |
| Booth `--cpu -O1` | 12.98 s | 6.25x slower |
| Booth `--cpu -O2` | 12.93 s | 6.22x slower |

`--cpu -O0` writes the wrong output (#194), so it has no row.

Next are nvcc through `--ref`, and AMD.
