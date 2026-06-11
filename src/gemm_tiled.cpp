#include "gemm.h"

// ─────────────────────────────────────────────────────────────────────────────
//  VARIANT 2: Cache-Blocked (Tiled) GEMM
//
//  The problem with naive: for large N, the inner k-loop streams through
//  entire rows/columns that don't fit in L1 cache (~32KB on most Intel CPUs).
//  By the time we revisit a matrix element, it's been evicted.
//
//  The fix — tiling:
//  We divide all three matrices into square blocks of size BLOCK × BLOCK.
//  We process one block-triple at a time. Each block fits in L1 cache, so
//  we reuse every element BLOCK times before eviction instead of once.
//
//  Cache reuse ratio: naive = 1x,  tiled = BLOCK x  (64x with BLOCK=64)
//
//  Loop structure (6 nested loops):
//    outer 3: step through blocks  (ii, jj, kk in steps of BLOCK)
//    inner 3: work inside a block  (i, j, k)
// ─────────────────────────────────────────────────────────────────────────────

void gemm_tiled(const Matrix& A, const Matrix& B, Matrix& C, int BLOCK) {
    int N = A.rows;

    for (int ii = 0; ii < N; ii += BLOCK) {
        for (int jj = 0; jj < N; jj += BLOCK) {
            for (int kk = 0; kk < N; kk += BLOCK) {

                // ── inner kernel: multiply one tile of A with one tile of B ──
                int i_end = std::min(ii + BLOCK, N);   // handle edges where
                int j_end = std::min(jj + BLOCK, N);   // N is not divisible
                int k_end = std::min(kk + BLOCK, N);   // by BLOCK

                for (int i = ii; i < i_end; i++) {
                    for (int k = kk; k < k_end; k++) {
                        float a_ik = A.at(i, k);       // load once, reuse BLOCK times
                        for (int j = jj; j < j_end; j++) {
                            C.at(i, j) += a_ik * B.at(k, j);
                        }
                    }
                }
                // ─────────────────────────────────────────────────────────────
                // Note: we swapped the j and k inner loops compared to naive.
                // Now the innermost loop walks across a row of B (j increases)
                // — which IS contiguous in memory. Cache-friendly on both A and B.
                // ─────────────────────────────────────────────────────────────
            }
        }
    }
}
