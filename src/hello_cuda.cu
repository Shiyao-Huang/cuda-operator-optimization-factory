#include <cuda_runtime.h>

#include <iostream>
#include <stdexcept>

#include "cuda_utils/error_check.h"

namespace {

__global__ void hello_kernel(int* value) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *value = 42;
  }
}

}  // namespace

int main() {
  try {
    int device_count = 0;
    const cudaError_t count_status = cudaGetDeviceCount(&device_count);
    if (count_status != cudaSuccess || device_count == 0) {
      std::cout << "hello_cuda: no CUDA device available (runtime status: "
                << cudaGetErrorString(count_status) << ")\n";
      return 0;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    CUDA_CHECK(cudaSetDevice(0));

    std::cout << "GPU 0: " << prop.name << " | compute capability sm_" << prop.major << prop.minor
              << " | shared memory per SM: " << prop.sharedMemPerMultiprocessor / 1024 << " KB\n";

    int* device_value = nullptr;
    CUDA_CHECK(cudaMalloc(&device_value, sizeof(int)));

    hello_kernel<<<1, 32>>>(device_value);
    GPU_ERROR_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());

    int host_value = 0;
    CUDA_CHECK(cudaMemcpy(&host_value, device_value, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(device_value));

    std::cout << "hello_cuda kernel result: " << host_value << '\n';
    return host_value == 42 ? 0 : 1;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
