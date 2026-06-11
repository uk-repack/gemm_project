#pragma once
#include <vector>
#include <string>
#include <chrono>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <immintrin.h>  // AVX2

// ─────────────────────────────────────────────
//  Matrix: flat row-major float array
//  Element (i, j) = data[i * cols + j]
// ─────────────────────────────────────────────
struct Matrix {
    int rows, cols;
    std::vector<float> data;

    Matrix(int r, int c) : rows(r), cols(c), data(r * c, 0.0f) {}

    inline float& at(int i, int j)             { return data[i * cols + j]; }
    inline float  at(int i, int j) const       { return data[i * cols + j]; }
    inline float* ptr(int i = 0)               { return data.data() + i * cols; }
    inline const float* ptr(int i = 0) const   { return data.data() + i * cols; }
};

// ─────────────────────────────────────────────
//  Timer: returns elapsed milliseconds
// ─────────────────────────────────────────────
inline double time_ms(std::function<void()> fn) {
    auto t0 = std::chrono::high_resolution_clock::now();
    fn();
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ─────────────────────────────────────────────
//  GFLOP/s for an N×N matrix multiply:
//  2*N^3 floating-point ops (N^3 muls + N^3 adds)
// ─────────────────────────────────────────────
inline double gflops(int N, double ms) {
    return (2.0 * N * N * N) / (ms * 1e6);
}

// ─────────────────────────────────────────────
//  Fill matrix with random floats in [0, 1)
// ─────────────────────────────────────────────
void fill_random(Matrix& M);

// ─────────────────────────────────────────────
//  Verify two result matrices are close enough
// ─────────────────────────────────────────────
bool verify(const Matrix& ref, const Matrix& test, float tol = 1e-2f);

// ─────────────────────────────────────────────
//  GEMM variants  (C = A * B)
// ─────────────────────────────────────────────
void gemm_naive   (const Matrix& A, const Matrix& B, Matrix& C);
void gemm_tiled   (const Matrix& A, const Matrix& B, Matrix& C, int block = 64);
void gemm_avx2    (const Matrix& A, const Matrix& B, Matrix& C);
void gemm_threaded(const Matrix& A, const Matrix& B, Matrix& C, int block = 64);
