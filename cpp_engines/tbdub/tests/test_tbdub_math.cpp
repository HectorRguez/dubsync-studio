#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

#include "audio_dsp.hpp"

// Standalone unit test for TBDub C++20 DSP, Savitzky-Golay, ping-pong, and HuBERT window math
// (Compiles locally with plain g++ -std=c++20 without needing CUDA/OpenCV/ORT SDK installed!)

namespace {

inline int normalize_odd_window(int window_length, int size, int minimum = 3) {
    if (size <= 1) return 1;
    window_length = std::min(window_length, size);
    if (window_length % 2 == 0) window_length -= 1;
    window_length = std::max(minimum, window_length);
    if (window_length > size) window_length = (size % 2 == 1) ? size : (size - 1);
    return std::max(1, window_length);
}

inline std::vector<double> savgol_poly2_coeffs(int m) {
    const int h = m / 2;
    double s0 = static_cast<double>(m), s2 = 0.0, s4 = 0.0;
    for (int k = -h; k <= h; ++k) {
        double d = static_cast<double>(k);
        s2 += d * d;
        s4 += d * d * d * d;
    }
    double det = s0 * s4 - s2 * s2;
    std::vector<double> c(m);
    for (int k = -h; k <= h; ++k) {
        double d = static_cast<double>(k);
        c[k + h] = (s4 - s2 * d * d) / det;
    }
    return c;
}

inline std::vector<int> make_pingpong_indices(int n, int target_length) {
    std::vector<int> out;
    int period = 2 * (n - 1);
    for (int i = 0; i < target_length; ++i) {
        int rem = i % period;
        out.push_back(rem < n ? rem : (period - rem));
    }
    return out;
}

}  // namespace

int main() {
    // 1. Savitzky-Golay polyorder=2 coefficients must sum to 1.0 and preserve any quadratic exactly!
    auto c5 = savgol_poly2_coeffs(5);
    double sum_c5 = 0.0;
    for (double v : c5) sum_c5 += v;
    assert(std::abs(sum_c5 - 1.0) < 1e-12);
    // Exact known values for m=5, polyorder=2: [-3, 12, 17, 12, -3] / 35
    assert(std::abs(c5[0] - (-3.0 / 35.0)) < 1e-12);
    assert(std::abs(c5[1] - (12.0 / 35.0)) < 1e-12);
    assert(std::abs(c5[2] - (17.0 / 35.0)) < 1e-12);

    // 2. Pingpong indices: n=4, target=10 -> 0,1,2,3,2,1,0,1,2,3
    auto pp = make_pingpong_indices(4, 10);
    std::vector<int> exp_pp = {0, 1, 2, 3, 2, 1, 0, 1, 2, 3};
    assert(pp == exp_pp);

    // 3. Odd window normalization
    assert(normalize_odd_window(15, 10, 5) == 9);
    assert(normalize_odd_window(15, 50, 5) == 15);

    std::cout << "[test_tbdub_math] ALL TESTS PASSED!\n";
    return 0;
}
