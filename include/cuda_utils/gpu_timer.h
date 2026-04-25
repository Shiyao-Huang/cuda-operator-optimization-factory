#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "cuda_utils/error_check.h"

namespace cuda_case {

class GpuTimer {
 public:
  GpuTimer() {
    CUDA_CHECK(cudaEventCreate(&start_));
    CUDA_CHECK(cudaEventCreate(&stop_));
  }

  ~GpuTimer() {
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
  }

  void Start(cudaStream_t stream = nullptr) {
    CUDA_CHECK(cudaEventRecord(start_, stream));
  }

  float Stop(cudaStream_t stream = nullptr) {
    CUDA_CHECK(cudaEventRecord(stop_, stream));
    CUDA_CHECK(cudaEventSynchronize(stop_));
    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_, stop_));
    return elapsed_ms;
  }

 private:
  cudaEvent_t start_{};
  cudaEvent_t stop_{};
};

struct BenchmarkRecord {
  std::string name;
  float milliseconds = 0.0f;
  std::size_t bytes = 0;
};

inline std::string BenchmarkRecordsToCsv(const std::vector<BenchmarkRecord>& records) {
  std::ostringstream oss;
  oss << "name,milliseconds,bytes\n";
  oss << std::fixed << std::setprecision(4);
  for (const auto& record : records) {
    oss << record.name << ',' << record.milliseconds << ',' << record.bytes << '\n';
  }
  return oss.str();
}

inline std::string BenchmarkRecordsToJson(const std::vector<BenchmarkRecord>& records) {
  std::ostringstream oss;
  oss << "[\n";
  oss << std::fixed << std::setprecision(4);
  for (std::size_t i = 0; i < records.size(); ++i) {
    const auto& record = records[i];
    oss << "  {\"name\": \"" << record.name << "\", \"milliseconds\": " << record.milliseconds
        << ", \"bytes\": " << record.bytes << '}';
    if (i + 1 != records.size()) {
      oss << ',';
    }
    oss << '\n';
  }
  oss << ']';
  return oss.str();
}

}  // namespace cuda_case
