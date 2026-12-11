# tinyinfer

A mini LLM inference engine with hand-written CPU and GPU kernels,
benchmarked against PyTorch.

## Status
See [ROADMAP.md](ROADMAP.md). Currently: Milestone 1 complete (CPU matmul).

## Milestone 1: CPU matmul

Three implementations: naive (i-j-k), reordered (i-k-j), and cache-tiled.
Tested against a double-precision reference, including non-tile-multiple shapes.

**Hardware:** AMD Ryzen 5 5500U, 16 GB DDR4-3200, WSL2 Ubuntu, g++ -O3 -march=native

| N    | naive (GFLOPS) | reordered | tiled64 |
|------|----------------|-----------|---------|
| 256  | 0.97           | 12.40     | 7.49    |
| 512  | 0.43           | 12.17     | 8.89    |
| 1024 | 0.16           | 9.89      | 7.39    |

**Findings**
- Naive collapses as N grows: it strides down columns of B, so nearly every access misses cache.
- Loop reordering alone gave about 60x speedup at N=1024.
- Tiling at block size 64 is slower than reordered: three 64x64 float tiles (48 KB) exceed the 32 KB L1 cache.
  Next: try other block sizes, then register blocking with AVX2 (Milestone 2).

## Build and run
```bash
cmake -S . -B build && cmake --build build
./build/test_matmul_cpu
./build/bench_matmul_cpu
```