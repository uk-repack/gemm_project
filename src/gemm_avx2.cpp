#include "gemm.h"

// ─────────────────────────────────────────────────────────────────────────────
//  VARIANT 3: AVX2 SIMD (Single Instruction, Multiple Data)
//
//  CPUs have special 256-bit "YMM" registers that hold 8 floats at once.
//  AVX2 intrinsics let us talk to those registers directly from C++.
//
//  Key intrinsics used:
//    _mm256_set1_ps(x)        — broadcast one float into all 8 lanes
//    _mm256_loadu_ps(ptr)     — load 8 contiguous floats from memory
//    _mm256_fmadd_ps(a, b, c) — fused multiply-add: a*b+c in ONE cycle
//    _mm256_storeu_ps(ptr, v) — store 8 floats back to memory
//
//  Loop structure: same i→k→j as tiled, but j steps by 8 instead of 1.
//  Each iteration of the j-loop processes 8 output columns simultaneously.
//
//  Requirement: N must be a multiple of 8, OR we handle the tail separately.
//  Here we pad the loop to the nearest multiple of 8 with a tail scalar loop.
// ─────────────────────────────────────────────────────────────────────────────

void gemm_avx2(const Matrix& A, const Matrix& B, Matrix& C) {
    int N = A.rows;
    int N8 = (N / 8) * 8;   // largest multiple of 8 that fits in N

    for (int i = 0; i < N; i++) {
        for (int k = 0; k < N; k++) {

            // broadcast A[i][k] into all 8 lanes of a 256-bit register
            // so we can multiply it against 8 B values at once
            __m256 a_vec = _mm256_set1_ps(A.at(i, k));

            // ── vectorized section: 8 columns at a time ───────────────────
            for (int j = 0; j < N8; j += 8) {
                // load 8 floats from row k of B  (contiguous — cache friendly)
                __m256 b_vec = _mm256_loadu_ps(B.ptr(k) + j);

                // load current partial sums from row i of C
                __m256 c_vec = _mm256_loadu_ps(C.ptr(i) + j);

                // fused multiply-add: c_vec = a_vec * b_vec + c_vec
                // ONE instruction replaces 8 multiplies + 8 adds
                c_vec = _mm256_fmadd_ps(a_vec, b_vec, c_vec);

                // store result back
                _mm256_storeu_ps(C.ptr(i) + j, c_vec);
            }

            // ── scalar tail: handle remaining columns (if N % 8 != 0) ─────
            float a_scalar = A.at(i, k);
            for (int j = N8; j < N; j++) {
                C.at(i, j) += a_scalar * B.at(k, j);
            }
        }
    }
}
