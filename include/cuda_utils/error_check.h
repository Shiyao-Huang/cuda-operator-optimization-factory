#pragma once

#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>
#include <string>

namespace cuda_case {

inline void cuda_check(cudaError_t status, const char* expr, const char* file, int line) {
  if (status == cudaSuccess) {
    return;
  }

  std::ostringstream oss;
  oss << "CUDA call failed: " << expr << " at " << file << ':' << line << " -> "
      << cudaGetErrorString(status);
  throw std::runtime_error(oss.str());
}

inline void gpu_error_check(const char* file, int line) {
  const cudaError_t status = cudaGetLastError();
  if (status == cudaSuccess) {
    return;
  }

  std::ostringstream oss;
  oss << "CUDA kernel launch failed at " << file << ':' << line << " -> "
      << cudaGetErrorString(status);
  throw std::runtime_error(oss.str());
}

inline void cuda_check_sync(const char* file, int line) {
  cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize()", file, line);
  gpu_error_check(file, line);
}

}  // namespace cuda_case

#define CUDA_CHECK(call) ::cuda_case::cuda_check((call), #call, __FILE__, __LINE__)
#define GPU_ERROR_CHECK() ::cuda_case::gpu_error_check(__FILE__, __LINE__)
#define CUDA_CHECK_SYNC() ::cuda_case::cuda_check_sync(__FILE__, __LINE__)
