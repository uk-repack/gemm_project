#include "gemm.h"
#include <iostream>
#include <iomanip>
#include <string>
#include <cstdlib>
#include <omp.h>

void print_header() {
    std::cout << "\n";
    std::cout << std::left  << std::setw(28) << "Variant"
              << std::right << std::setw(12) << "Time"
              << std::setw(12) << "GFLOP/s"
              << std::setw(10) << "Speedup"
              << "   Check\n";
    std::cout << std::string(68, '-') << "\n";
}

void print_row(const std::string& name, double ms, double gf, double speedup, bool ok) {
    std::cout << std::left  << std::setw(28) << name
              << std::right << std::setw(10) << std::fixed << std::setprecision(1) << ms   << " ms"
              << std::setw(10) << std::setprecision(2) << gf   << " GF/s"
              << std::setw(9)  << std::setprecision(1) << speedup << "x"
              << "   " << (ok ? "✓" : "✗ MISMATCH")
              << "\n";
}

int main(int argc, char* argv[]) {
    int N = (argc > 1) ? std::atoi(argv[1]) : 512;

    std::cout << "══════════════════════════════════════════════════════════════\n";
    std::cout << "  CPU GEMM Benchmark   —   Matrix size: " << N << " x " << N << "\n";
    std::cout << "  Threads available:   " << omp_get_max_threads() << "\n";
    std::cout << "══════════════════════════════════════════════════════════════\n";

    srand(42);
    Matrix A(N, N), B(N, N), C_ref(N, N), C(N, N);
    fill_random(A);
    fill_random(B);

    auto reset_C = [&]{ std::fill(C.data.begin(), C.data.end(), 0.0f); };

    // ── Naive ─────────────────────────────────────────────────────────────────
    double t_naive = time_ms([&]{ gemm_naive(A, B, C_ref); });
    double base_ms = t_naive;

    print_header();
    print_row("Naive", t_naive, gflops(N, t_naive), 1.0, true);

    // ── Tiled ─────────────────────────────────────────────────────────────────
    reset_C();
    double t_tiled = time_ms([&]{ gemm_tiled(A, B, C, 64); });
    print_row("Cache-Blocked (tile=64)", t_tiled, gflops(N, t_tiled),
              base_ms / t_tiled, verify(C_ref, C));

    // ── AVX2 ──────────────────────────────────────────────────────────────────
    reset_C();
    double t_avx2 = time_ms([&]{ gemm_avx2(A, B, C); });
    print_row("AVX2 SIMD", t_avx2, gflops(N, t_avx2),
              base_ms / t_avx2, verify(C_ref, C));

    // ── Threaded (Tiled + AVX2 + OpenMP) ──────────────────────────────────────
    reset_C();
    double t_threaded = time_ms([&]{ gemm_threaded(A, B, C, 64); });
    print_row("AVX2 + OpenMP", t_threaded, gflops(N, t_threaded),
              base_ms / t_threaded, verify(C_ref, C));

    // ── Summary ───────────────────────────────────────────────────────────────
    std::cout << std::string(68, '=') << "\n";
    std::cout << "  Total speedup (Naive -> AVX2 + OpenMP): "
              << std::fixed << std::setprecision(1) << (base_ms / t_threaded) << "x\n";
    std::cout << std::string(68, '=') << "\n\n";

    return 0;
}
