# Benchmark

[← back to README](../README.md)

`kath bench` compiles a kernel at `-O0`, `-O1` and `-O2`, times each one and
checks they all wrote the same output.

## Latest

| target | machine | date | Booth `-O2` | compared with |
|---|---|---|---|---|
| NVIDIA, `--nvidia-ptx` | zen4 | 2026-12-19 | 1.635 ms | 17.4x faster than `-O0` |
| CPU, one thread | zen4 | 2026-12-19 | 12.93 s | 6.22x slower than gcc `-O2` |

## How it is measured

The kernel is `examples/mandel.cu`, 2048 by 2048, at most 1000 iterations a
pixel.

    kath bench examples/mandel.cu --nvidia-ptx --grid 16384 --block 256 out:m.bin:16777216 i32:2048 i32:2048 i32:1000

- On a GPU it is 5 rounds of 20 launches, and the time is the median for one
  launch.
- On the CPU, Booth is the median of 9 launches and gcc is the best of 3 on
  the same loop in C.

## Machines

| name | CPU | GPU | system |
|---|---|---|---|
| zen4 | AMD Ryzen 5 7600X (Zen 4) | NVIDIA RTX 4060 Ti (sm_89), driver 616.64 | Windows 11 |

## NVIDIA, `--nvidia-ptx`

| machine | date | level | median | faster than `-O0` | round to round |
|---|---|---|---|---|---|
| zen4 | 2026-12-19 | `-O0` | 28.48 ms | 1.00x | 10.2% |
| zen4 | 2026-12-19 | `-O1` | 1.632 ms | 17.5x | 0.4% |
| zen4 | 2026-12-19 | `-O2` | 1.635 ms | 17.4x | 0.0% |

- All three wrote the same output, and it matches the CPU backend at `-O2`.
- `-O1` and `-O2` write the same PTX for this kernel.

## CPU, one thread

| machine | date | compiler | time | slower than gcc `-O2` |
|---|---|---|---|---|
| zen4 | 2026-12-19 | gcc 13.2 `-O2` | 2.08 s | 1.00x |
| zen4 | 2026-12-19 | gcc 13.2 `-O0` | 5.67 s | 2.73x |
| zen4 | 2026-12-19 | Booth `--cpu -O1` | 12.98 s | 6.25x |
| zen4 | 2026-12-19 | Booth `--cpu -O2` | 12.93 s | 6.22x |

- `--cpu -O0` writes the wrong output (#194), so it has no row.

## Next

nvcc through `--ref`, and AMD.
