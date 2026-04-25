#pragma once

#include <algorithm>
#include <cstddef>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "cuda_utils/gpu_timer.h"

namespace cuda_case {

struct KernelBenchmarkConfig {
  std::string kernel_name;
  int warmup_iters = 10;
  int benchmark_iters = 100;
  bool emit_csv = true;
};

struct KernelBenchmarkResult {
  std::string kernel_name;
  std::string problem_shape;
  float time_ms_median = 0.0f;
  float time_ms_mean = 0.0f;
  float time_ms_min = 0.0f;
  float time_ms_max = 0.0f;
  double tflops = 0.0;
  double bandwidth_gbs = 0.0;
  double bandwidth_util = 0.0;
  double compute_util = 0.0;
};

inline float Median(std::vector<float> values) {
  std::sort(values.begin(), values.end());
  int n = static_cast<int>(values.size());
  if (n % 2 == 0) {
    return (values[n / 2 - 1] + values[n / 2]) / 2.0f;
  }
  return values[n / 2];
}

inline float Mean(const std::vector<float>& values) {
  double sum = 0.0;
  for (float v : values) sum += v;
  return static_cast<float>(sum / values.size());
}

template <typename KernelLaunchFn>
inline KernelBenchmarkResult BenchmarkKernel(
    const KernelBenchmarkConfig& config,
    const std::string& problem_shape,
    double flops,
    std::size_t bytes_moved,
    double peak_tflops,
    double peak_bandwidth_gbs,
    KernelLaunchFn launch_fn) {

  for (int i = 0; i < config.warmup_iters; ++i) {
    launch_fn();
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> times_ms;
  times_ms.reserve(config.benchmark_iters);

  for (int i = 0; i < config.benchmark_iters; ++i) {
    GpuTimer timer;
    timer.Start();
    launch_fn();
    float ms = timer.Stop();
    times_ms.push_back(ms);
  }

  float median_ms = Median(times_ms);
  float mean_ms = Mean(times_ms);
  float min_ms = *std::min_element(times_ms.begin(), times_ms.end());
  float max_ms = *std::max_element(times_ms.begin(), times_ms.end());

  double seconds = median_ms / 1000.0;
  double tflops = (flops > 0) ? flops / seconds / 1e12 : 0.0;
  double bandwidth_gbs = (bytes_moved > 0) ? bytes_moved / seconds / 1e9 : 0.0;
  double compute_util = (peak_tflops > 0) ? tflops / peak_tflops : 0.0;
  double bandwidth_util = (peak_bandwidth_gbs > 0) ? bandwidth_gbs / peak_bandwidth_gbs : 0.0;

  return {
      config.kernel_name, problem_shape,
      median_ms, mean_ms, min_ms, max_ms,
      tflops, bandwidth_gbs, bandwidth_util, compute_util
  };
}

inline std::string BenchmarkResultsToCsv(
    const std::vector<KernelBenchmarkResult>& results) {
  std::ostringstream oss;
  oss << "kernel,shape,time_ms_median,time_ms_mean,time_ms_min,time_ms_max,"
      << "tflops,bandwidth_gbs,bw_util,compute_util\n";
  oss << std::fixed << std::setprecision(4);
  for (const auto& r : results) {
    oss << r.kernel_name << ',' << r.problem_shape << ','
        << r.time_ms_median << ',' << r.time_ms_mean << ','
        << r.time_ms_min << ',' << r.time_ms_max << ','
        << r.tflops << ',' << r.bandwidth_gbs << ','
        << r.bandwidth_util << ',' << r.compute_util << '\n';
  }
  return oss.str();
}

inline std::string BenchmarkResultsToJson(
    const std::vector<KernelBenchmarkResult>& results) {
  std::ostringstream oss;
  oss << "[\n";
  oss << std::fixed << std::setprecision(4);
  for (std::size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    oss << "  {\n"
        << "    \"kernel\": \"" << r.kernel_name << "\",\n"
        << "    \"shape\": \"" << r.problem_shape << "\",\n"
        << "    \"time_ms_median\": " << r.time_ms_median << ",\n"
        << "    \"time_ms_mean\": " << r.time_ms_mean << ",\n"
        << "    \"time_ms_min\": " << r.time_ms_min << ",\n"
        << "    \"time_ms_max\": " << r.time_ms_max << ",\n"
        << "    \"tflops\": " << r.tflops << ",\n"
        << "    \"bandwidth_gbs\": " << r.bandwidth_gbs << ",\n"
        << "    \"bandwidth_util\": " << r.bandwidth_util << ",\n"
        << "    \"compute_util\": " << r.compute_util << "\n"
        << "  }";
    if (i + 1 != results.size()) oss << ',';
    oss << '\n';
  }
  oss << ']';
  return oss.str();
}

inline void PrintBenchmarkSummary(const KernelBenchmarkResult& r) {
  std::cout << "=== " << r.kernel_name << " [" << r.problem_shape << "] ===\n"
            << "  time:   " << r.time_ms_median << " ms (median)\n"
            << "  tflops: " << r.tflops << "\n"
            << "  bw:     " << r.bandwidth_gbs << " GB/s (" << r.bandwidth_util * 100 << "% util)\n"
            << "  mfpu:   " << r.compute_util * 100 << "%\n";
}

}  // namespace cuda_case
