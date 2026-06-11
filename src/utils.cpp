#include "gemm.h"
#include <cstdlib>
#include <cmath>
#include <iostream>

void fill_random(Matrix& M) {
    for (auto& v : M.data)
        v = static_cast<float>(rand()) / RAND_MAX;
}

bool verify(const Matrix& ref, const Matrix& test, float tol) {
    if (ref.rows != test.rows || ref.cols != test.cols) return false;
    for (int i = 0; i < ref.rows * ref.cols; i++) {
        if (std::fabs(ref.data[i] - test.data[i]) > tol) {
            std::cerr << "[MISMATCH] index " << i
                      << "  ref=" << ref.data[i]
                      << "  got=" << test.data[i] << "\n";
            return false;
        }
    }
    return true;
}
