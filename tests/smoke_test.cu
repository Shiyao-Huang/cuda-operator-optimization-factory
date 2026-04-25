#include <cuda_runtime.h>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "cuda_utils/error_check.h"

namespace {

__global__ void vector_add_kernel(const float* a, const float* b, float* c, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    c[idx] = a[idx] + b[idx];
  }
}

}  // namespace

int main() {
  try {
    int device_count = 0;
    const cudaError_t count_status = cudaGetDeviceCount(&device_count);
    if (count_status != cudaSuccess || device_count == 0) {
      std::cout << "cuda_smoke_test: skipped because no CUDA device is available.\n";
      return 0;
    }

    constexpr int kNumElements = 1 << 10;
    const std::size_t bytes = static_cast<std::size_t>(kNumElements) * sizeof(float);
    std::vector<float> host_a(kNumElements, 1.0f);
    std::vector<float> host_b(kNumElements, 2.0f);
    std::vector<float> host_c(kNumElements, 0.0f);

    float* device_a = nullptr;
    float* device_b = nullptr;
    float* device_c = nullptr;
    CUDA_CHECK(cudaMalloc(&device_a, bytes));
    CUDA_CHECK(cudaMalloc(&device_b, bytes));
    CUDA_CHECK(cudaMalloc(&device_c, bytes));

    CUDA_CHECK(cudaMemcpy(device_a, host_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_b, host_b.data(), bytes, cudaMemcpyHostToDevice));

    const int threads = 256;
    const int blocks = (kNumElements + threads - 1) / threads;
    vector_add_kernel<<<blocks, threads>>>(device_a, device_b, device_c, kNumElements);
    GPU_ERROR_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(host_c.data(), device_c, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(device_a));
    CUDA_CHECK(cudaFree(device_b));
    CUDA_CHECK(cudaFree(device_c));

    for (float value : host_c) {
      if (std::fabs(value - 3.0f) > 1e-5f) {
        std::cerr << "smoke test failed: expected 3.0 but got " << value << '\n';
        return 1;
      }
    }

    std::cout << "cuda_smoke_test: passed\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
