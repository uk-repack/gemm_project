#include "gemm.h"
#include <omp.h>
#include <algorithm>

// ─────────────────────────────────────────────────────────────────────────────
//  VARIANT 4: Multi-Threaded GEMM  (Tiling + AVX2 + OpenMP)
//
//  We now combine ALL three optimizations:
//    - Cache blocking  → data locality
//    - AVX2 SIMD       → compute throughput (8 floats/cycle)
//    - OpenMP threads  → parallelism across CPU cores
//
//  WHERE to parallelize:
//  The outermost loop (over tile-rows ii) is the right place.
//  Each thread owns a set of rows of C and writes to them independently —
//  NO shared writes, NO race conditions, NO locks needed.
//
//  Why NOT parallelize the inner loops?
//    - Middle loop (jj): threads would write to overlapping C rows → races
//    - Inner loops (i,k,j): too fine-grained, thread overhead > benefit
//
//  OpenMP clause breakdown:
//    parallel for  → spawn thread pool, split loop iterations across threads
//    schedule(dynamic, 1) → assign tiles dynamically; good when tile times
//                           vary (edge tiles are smaller) — avoids idle threads
//    num_threads(omp_get_max_threads()) → use all logical cores
// ─────────────────────────────────────────────────────────────────────────────

void gemm_threaded(const Matrix& A, const Matrix& B, Matrix& C, int BLOCK) {
    int N  = A.rows;
    int N8 = (N / 8) * 8;
    int num_tiles = (N + BLOCK - 1) / BLOCK;   // number of tile-rows

    #pragma omp parallel for schedule(dynamic, 1) num_threads(omp_get_max_threads())
    for (int ti = 0; ti < num_tiles; ti++) {
        int ii    = ti * BLOCK;
        int i_end = std::min(ii + BLOCK, N);

        // ── for this tile-row, process all tile-columns ───────────────────
        for (int jj = 0; jj < N; jj += BLOCK) {
            int j_end = std::min(jj + BLOCK, N);

            for (int kk = 0; kk < N; kk += BLOCK) {
                int k_end = std::min(kk + BLOCK, N);

                // ── inner kernel: tiled + AVX2 ────────────────────────────
                for (int i = ii; i < i_end; i++) {
                    for (int k = kk; k < k_end; k++) {
                        __m256 a_vec = _mm256_set1_ps(A.at(i, k));

                        // vectorized j loop — 8 columns at a time
                        int j_vec_end = jj + ((j_end - jj) / 8) * 8;
                        for (int j = jj; j < j_vec_end; j += 8) {
                            __m256 b_vec = _mm256_loadu_ps(B.ptr(k) + j);
                            __m256 c_vec = _mm256_loadu_ps(C.ptr(i) + j);
                            c_vec = _mm256_fmadd_ps(a_vec, b_vec, c_vec);
                            _mm256_storeu_ps(C.ptr(i) + j, c_vec);
                        }

                        // scalar tail for this tile
                        float a_s = A.at(i, k);
                        for (int j = j_vec_end; j < j_end; j++) {
                            C.at(i, j) += a_s * B.at(k, j);
                        }
                    }
                }
                // ─────────────────────────────────────────────────────────
            }
        }
    }
    // Each thread worked on separate rows of C the whole time.
    // No synchronization needed — implicit barrier at end of parallel for.
}
