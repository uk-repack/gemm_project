#include "gemm.h"

// ─────────────────────────────────────────────────────────────────────────────
//  VARIANT 1: Naive  —  the textbook triple loop
//
//  For each output cell C[i][j], we walk across row i of A and column j of B.
//  The problem: column j of B is NOT contiguous in memory (row-major layout).
//  Every B[k][j] access jumps by `N` floats = cache-unfriendly on the k loop.
// ─────────────────────────────────────────────────────────────────────────────
void gemm_naive(const Matrix& A, const Matrix& B, Matrix& C) {
    int N = A.rows;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++) {
                sum += A.at(i, k) * B.at(k, j);   // B column access = cache miss
            }
            C.at(i, j) = sum;
        }
    }
}
