#include <cuda_runtime.h>

#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "cuda_utils/error_check.h"
#include "cuda_utils/gpu_timer.h"

namespace {

__global__ void saxpy_kernel(int n, float alpha, const float* x, float* y) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    y[idx] = alpha * x[idx] + y[idx];
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    int device_count = 0;
    const cudaError_t count_status = cudaGetDeviceCount(&device_count);
    if (count_status != cudaSuccess || device_count == 0) {
      std::cout << "cuda_benchmark_smoke: skipped because no CUDA device is available.\n";
      return 0;
    }

    const bool emit_json = argc > 1 && std::strcmp(argv[1], "--json") == 0;
    constexpr int kNumElements = 1 << 20;
    constexpr int kIters = 100;
    const std::size_t bytes = static_cast<std::size_t>(kNumElements) * sizeof(float);

    std::vector<float> host_x(kNumElements, 1.0f);
    std::vector<float> host_y(kNumElements, 2.0f);

    float* device_x = nullptr;
    float* device_y = nullptr;
    CUDA_CHECK(cudaMalloc(&device_x, bytes));
    CUDA_CHECK(cudaMalloc(&device_y, bytes));
    CUDA_CHECK(cudaMemcpy(device_x, host_x.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_y, host_y.data(), bytes, cudaMemcpyHostToDevice));

    const int threads = 256;
    const int blocks = (kNumElements + threads - 1) / threads;

    saxpy_kernel<<<blocks, threads>>>(kNumElements, 2.0f, device_x, device_y);
    GPU_ERROR_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());

    cuda_case::GpuTimer timer;
    timer.Start();
    for (int iter = 0; iter < kIters; ++iter) {
      saxpy_kernel<<<blocks, threads>>>(kNumElements, 2.0f, device_x, device_y);
    }
    GPU_ERROR_CHECK();
    const float total_ms = timer.Stop();

    CUDA_CHECK(cudaFree(device_x));
    CUDA_CHECK(cudaFree(device_y));

    const std::vector<cuda_case::BenchmarkRecord> records = {{
        .name = "saxpy_smoke",
        .milliseconds = total_ms / static_cast<float>(kIters),
        .bytes = bytes * 2,
    }};

    std::cout << (emit_json ? cuda_case::BenchmarkRecordsToJson(records)
                            : cuda_case::BenchmarkRecordsToCsv(records))
              << '\n';
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
