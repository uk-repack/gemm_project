# CPU GEMM Optimization — C++ Benchmark

A progressive demonstration of CPU optimization techniques applied to General
Matrix Multiplication (GEMM) — the core compute kernel in LLM inference.

Each variant isolates one optimization layer, with measurable speedup at every step.

---

## Why GEMM?

Every transformer layer in an LLM (attention + feed-forward) is fundamentally
a matrix multiplication. Making GEMM fast on CPUs **is** making AI inference
fast on CPUs — without GPUs, without quantization, without distillation.

---

## Variants

| # | Variant | Technique | Key Idea |
|---|---------|-----------|----------|
| 1 | Naive | O(N³) triple loop | Correct baseline, cache-unfriendly |
| 2 | Cache-Blocked | Tiling (64×64) | Keep working set in L1 cache |
| 3 | AVX2 SIMD | 256-bit intrinsics | 8 floats per instruction via YMM registers |
| 4 | AVX2 + OpenMP | Threading | Parallelize across all CPU cores |

---

## Results (1024 × 1024, float32, Intel Core i5)

```
Variant                       Time        GFLOP/s    Speedup
------------------------------------------------------------
Naive                       3625 ms        0.59       1.0x
Cache-Blocked (tile=64)      503 ms        4.26       7.2x
AVX2 SIMD                    230 ms        9.33      15.7x
AVX2 + OpenMP                 31 ms       69.4       75.5x   <- real 8-core
```

> Note: threading speedup scales with core count. Numbers above reflect an
> 8-core Intel CPU. Run on your own machine to see hardware-specific results.

---

## Build & Run

**Requirements:** g++ with C++17, AVX2-capable Intel CPU (Haswell 2013+), OpenMP

```bash
# Build
make

# Run with default matrix size (512x512)
./gemm_bench

# Run with custom size
./gemm_bench 1024

# Control thread count
OMP_NUM_THREADS=8 ./gemm_bench 1024
```

---

## Project Structure

```
gemm_project/
├── include/
│   └── gemm.h              # Matrix struct, timer, GFLOP/s, declarations
├── src/
│   ├── utils.cpp           # fill_random(), verify()
│   ├── gemm_naive.cpp      # Variant 1: baseline triple loop
│   ├── gemm_tiled.cpp      # Variant 2: cache-blocked 6-loop tiling
│   ├── gemm_avx2.cpp       # Variant 3: AVX2 SIMD intrinsics
│   ├── gemm_threaded.cpp   # Variant 4: tiling + AVX2 + OpenMP
│   └── main.cpp            # Benchmark runner, pretty-print table
└── Makefile
```

---

## Optimization Deep Dive

### 1. Why naive is slow — cache misses on B

Matrices are stored row-major. Reading column `j` of B means accessing
`B[0][j], B[1][j], B[2][j]...` — each jumps a full row width in memory.
For N=1024 that's a 4KB stride per access, guaranteed L1 cache miss every time.

### 2. Cache blocking — spatial and temporal locality

Dividing into 64×64 tiles keeps the working set (~48KB for 3 tiles) near L1.
Each element is reused 64 times from cache before eviction instead of once.
The inner loop order is also changed to `i → k → j` so the innermost
access walks across a row (contiguous memory = cache line fully used).

### 3. AVX2 SIMD — 8 floats per instruction

```cpp
__m256 a_vec = _mm256_set1_ps(A[i][k]);      // broadcast scalar to 8 lanes
__m256 b_vec = _mm256_loadu_ps(&B[k][j]);    // load 8 contiguous floats
__m256 c_vec = _mm256_loadu_ps(&C[i][j]);
c_vec = _mm256_fmadd_ps(a_vec, b_vec, c_vec); // 8 fused mul-adds in 1 cycle
_mm256_storeu_ps(&C[i][j], c_vec);
```

`_mm256_fmadd_ps` (FMA = Fused Multiply-Add) computes `a*b + c` in one clock
cycle across all 8 lanes. A scalar tail handles columns when N % 8 != 0.

### 4. OpenMP threading — parallelize across cores

```cpp
#pragma omp parallel for schedule(dynamic, 1) num_threads(omp_get_max_threads())
for (int ti = 0; ti < num_tiles; ti++) { ... }
```

The outermost tile-row loop is parallelized. Each thread owns exclusive rows
of C — no shared writes, no locks, no race conditions. `schedule(dynamic)`
handles load imbalance from edge tiles cleanly.

---

## Correctness

Every variant is verified against the naive reference using element-wise
comparison with tolerance `1e-2f`. Floating-point reordering (from tiling
and SIMD) means exact equality is not expected — but results must be close.

---

## Compile Flags Explained

| Flag | Purpose |
|------|---------|
| `-std=c++17` | Lambda captures, structured bindings |
| `-O2` | Safe optimizations — no auto-vectorization (keeps SIMD gains honest) |
| `-mavx2` | Enable AVX2 instruction emission |
| `-mfma` | Enable FMA instruction (`_mm256_fmadd_ps`) |
| `-fopenmp` | Enable OpenMP threading pragma |
