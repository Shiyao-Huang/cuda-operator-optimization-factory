#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

#include "cuda_utils/benchmark_reporter.h"
#include "cuda_utils/error_check.h"
#include "cuda_utils/gpu_info.h"
#include "cuda_utils/precision_check.h"
#include "cuda_utils/reference_kernels.h"

#define CUBLAS_CHECK(call)                                                      \
  do {                                                                          \
    cublasStatus_t status = call;                                               \
    if (status != CUBLAS_STATUS_SUCCESS) {                                       \
      std::cerr << "cuBLAS error at " << __FILE__ << ":" << __LINE__ << " -> "  \
                << status << "\n";                                               \
      return 1;                                                                 \
    }                                                                           \
  } while (0)

int main() {
  try {
    int dc = 0;
    if (cudaGetDeviceCount(&dc) != cudaSuccess || dc == 0) return 0;

    auto gpu = cuda_case::GetGpuInfo(0);
    cuda_case::PrintGpuInfo(gpu);
    double peak_tflops = cuda_case::GetPeakTflops(gpu);

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));

    float alpha = 1.0f, beta = 0.0f;

    struct Cfg { int M, N, K; };
    std::vector<Cfg> configs = {
        {128, 128, 128}, {256, 256, 256}, {512, 512, 512},
        {1024, 1024, 1024}, {2048, 2048, 2048}, {4096, 4096, 4096},
    };

    std::vector<cuda_case::KernelBenchmarkResult> results;

    std::cout << "\n=== cuBLAS SGEMM Baseline ===\n";
    for (auto& c : configs) {
      std::size_t bA = (std::size_t)c.M * c.K * 4;
      std::size_t bB = (std::size_t)c.K * c.N * 4;
      std::size_t bC = (std::size_t)c.M * c.N * 4;
      float *dA, *dB, *dC;
      CUDA_CHECK(cudaMalloc(&dA, bA));
      CUDA_CHECK(cudaMalloc(&dB, bB));
      CUDA_CHECK(cudaMalloc(&dC, bC));

      // Warmup
      CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                               c.N, c.M, c.K, &alpha, dB, c.N, dA, c.K, &beta, dC, c.N));
      CUDA_CHECK(cudaDeviceSynchronize());

      std::string shape = std::to_string(c.M) + "x" + std::to_string(c.N) + "x" + std::to_string(c.K);
      auto result = cuda_case::BenchmarkKernel(
          cuda_case::KernelBenchmarkConfig{"cublas_sgemm", 5, 30}, shape,
          cuda_case::reference::GemmFlops(c.M, c.N, c.K),
          bA + bB + bC * 2, peak_tflops, gpu.peak_bandwidth_gbs,
          [&]() {
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                     c.N, c.M, c.K, &alpha, dB, c.N, dA, c.K, &beta, dC, c.N));
          });

      cuda_case::PrintBenchmarkSummary(result);
      results.push_back(result);

      // Correctness for small
      if (c.M * c.N <= 256 * 256) {
        std::vector<float> hA(c.M * c.K), hB(c.K * c.N);
        cuda_case::reference::FillRandom(hA.data(), c.M * c.K);
        cuda_case::reference::FillRandom(hB.data(), c.K * c.N, -1, 1, 123);
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), bA, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), bB, cudaMemcpyHostToDevice));
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 c.N, c.M, c.K, &alpha, dB, c.N, dA, c.K, &beta, dC, c.N));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hC(c.M * c.N), ref(c.M * c.N, 0);
        CUDA_CHECK(cudaMemcpy(hC.data(), dC, bC, cudaMemcpyDeviceToHost));
        cuda_case::reference::GemmFp32(c.M, c.N, c.K, hA.data(), hB.data(), ref.data());
        cuda_case::CheckClose(hC.data(), ref.data(), c.M * c.N, 1e-3f, 1e-3f, "cublas_" + shape);
      }

      CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
    }

    std::cout << "\n=== cuBLAS Oracle Baseline ===\n";
    std::cout << cuda_case::BenchmarkResultsToCsv(results);

    cublasDestroy(handle);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << "\n";
    return 1;
  }
}
