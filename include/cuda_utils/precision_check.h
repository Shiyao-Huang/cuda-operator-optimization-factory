#pragma once

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace cuda_case {

struct PrecisionTolerance {
  float rtol;
  float atol;
  const char* label;
};

inline constexpr PrecisionTolerance GetTolerance(float /* dummy */) {
  return {1e-5f, 1e-8f, "FP32"};
}

inline constexpr PrecisionTolerance GetTolerance(double /* dummy */) {
  return {1e-12, 1e-14, "FP64"};
}

inline constexpr PrecisionTolerance GetToleranceForBf16() {
  return {0.02f, 1e-5f, "BF16"};
}

inline constexpr PrecisionTolerance GetToleranceForFp8() {
  return {0.125f, 0.0625f, "FP8"};
}

struct ErrorStats {
  float max_abs_error = 0.0f;
  float mean_abs_error = 0.0f;
  float max_rel_error = 0.0f;
  float mean_rel_error = 0.0f;
  int error_count = 0;
  int total_count = 0;
  bool passed = false;
};

inline ErrorStats ComputeErrorStats(const float* actual, const float* expected,
                                    int count, float rtol, float atol) {
  ErrorStats stats;
  stats.total_count = count;
  double sum_abs = 0.0;
  double sum_rel = 0.0;

  for (int i = 0; i < count; ++i) {
    float abs_err = std::fabs(actual[i] - expected[i]);
    float rel_err = (std::fabs(expected[i]) > 1e-8f)
                        ? abs_err / std::fabs(expected[i])
                        : 0.0f;

    if (abs_err > stats.max_abs_error) stats.max_abs_error = abs_err;
    if (rel_err > stats.max_rel_error) stats.max_rel_error = rel_err;
    sum_abs += abs_err;
    sum_rel += rel_err;

    float tolerance = atol + rtol * std::fabs(expected[i]);
    if (abs_err > tolerance) {
      stats.error_count++;
    }
  }

  stats.mean_abs_error = static_cast<float>(sum_abs / count);
  stats.mean_rel_error = static_cast<float>(sum_rel / count);
  stats.passed = (stats.error_count == 0);
  return stats;
}

inline bool CheckClose(const float* actual, const float* expected,
                       int count, float rtol, float atol,
                       const std::string& label = "") {
  auto stats = ComputeErrorStats(actual, expected, count, rtol, atol);

  if (!label.empty()) {
    std::cout << "[PrecisionCheck] " << label << "\n"
              << "  max_abs_error: " << stats.max_abs_error << "\n"
              << "  mean_abs_error: " << stats.mean_abs_error << "\n"
              << "  max_rel_error: " << stats.max_rel_error << "\n"
              << "  error_count: " << stats.error_count << "/" << stats.total_count
              << "\n  result: " << (stats.passed ? "PASS" : "FAIL") << "\n";
  }
  return stats.passed;
}

}  // namespace cuda_case
