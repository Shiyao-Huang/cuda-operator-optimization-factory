#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "cuda_utils/benchmark_reporter.h"
#include "cuda_utils/error_check.h"
#include "cuda_utils/gpu_info.h"
#include "cuda_utils/precision_check.h"
#include "cuda_utils/reference_kernels.h"

namespace {

__global__ void naive_gemm_kernel(int M, int N, int K, const float* A,
                                  const float* B, float* C) {
  int m = blockIdx.y * blockDim.y + threadIdx.y;
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (m < M && n < N) {
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
      sum += A[m * K + k] * B[k * N + n];
    }
    C[m * N + n] = sum;
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    int device_count = 0;
    const cudaError_t count_status = cudaGetDeviceCount(&device_count);
    if (count_status != cudaSuccess || device_count == 0) {
      std::cout << "benchmark_gemm: skipped (no CUDA device)\n";
      return 0;
    }

    bool emit_json = argc > 1 && std::strcmp(argv[1], "--json") == 0;

    auto gpu = cuda_case::GetGpuInfo(0);
    cuda_case::PrintGpuInfo(gpu);

    double peak_tflops = cuda_case::GetPeakTflops(gpu);

    struct GemmConfig {
      int M, N, K;
    };

    std::vector<GemmConfig> configs = {
        {128, 128, 128},
        {256, 256, 256},
        {512, 512, 512},
        {1024, 1024, 1024},
        {2048, 2048, 2048},
        {4096, 4096, 4096},
        {1, 4096, 4096},
        {4096, 1, 4096},
        {128, 128, 65536},
    };

    std::vector<cuda_case::KernelBenchmarkResult> results;

    for (const auto& cfg : configs) {
      std::size_t bytes_A = static_cast<std::size_t>(cfg.M) * cfg.K * sizeof(float);
      std::size_t bytes_B = static_cast<std::size_t>(cfg.K) * cfg.N * sizeof(float);
      std::size_t bytes_C = static_cast<std::size_t>(cfg.M) * cfg.N * sizeof(float);
      std::size_t total_bytes = bytes_A + bytes_B + bytes_C * 2;

      float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
      CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
      CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
      CUDA_CHECK(cudaMalloc(&d_C, bytes_C));

      std::vector<float> h_A(cfg.M * cfg.K);
      std::vector<float> h_B(cfg.K * cfg.N);
      cuda_case::reference::FillRandom(h_A.data(), cfg.M * cfg.K);
      cuda_case::reference::FillRandom(h_B.data(), cfg.K * cfg.N, -1.0f, 1.0f, 123);

      CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes_A, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes_B, cudaMemcpyHostToDevice));

      dim3 block(16, 16);
      dim3 grid((cfg.N + block.x - 1) / block.x, (cfg.M + block.y - 1) / block.y);

      std::string shape = std::to_string(cfg.M) + "x" +
                          std::to_string(cfg.N) + "x" +
                          std::to_string(cfg.K);

      int iters = (cfg.M * cfg.N > 1024 * 1024) ? 50 : 100;
      int warmup = (cfg.M * cfg.N > 1024 * 1024) ? 5 : 10;

      cuda_case::KernelBenchmarkConfig bench_config{
          "naive_gemm_fp32", warmup, iters};

      auto result = cuda_case::BenchmarkKernel(
          bench_config, shape,
          cuda_case::reference::GemmFlops(cfg.M, cfg.N, cfg.K),
          total_bytes, peak_tflops, gpu.peak_bandwidth_gbs,
          [&]() { naive_gemm_kernel<<<grid, block>>>(cfg.M, cfg.N, cfg.K, d_A, d_B, d_C); });

      cuda_case::PrintBenchmarkSummary(result);
      results.push_back(result);

      if (cfg.M * cfg.N <= 256 * 256) {
        std::vector<float> h_C(cfg.M * cfg.N);
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));

        std::vector<float> ref_C(cfg.M * cfg.N, 0.0f);
        cuda_case::reference::GemmFp32(cfg.M, cfg.N, cfg.K, h_A.data(), h_B.data(), ref_C.data());

        bool ok = cuda_case::CheckClose(h_C.data(), ref_C.data(), cfg.M * cfg.N,
                                         1e-3f, 1e-3f, "gemm_" + shape);
        if (!ok) {
          std::cerr << "CORRECTNESS CHECK FAILED for " << shape << "\n";
        }
      }

      CUDA_CHECK(cudaFree(d_A));
      CUDA_CHECK(cudaFree(d_B));
      CUDA_CHECK(cudaFree(d_C));
    }

    std::cout << "\n=== Summary ===\n";
    std::cout << (emit_json ? cuda_case::BenchmarkResultsToJson(results)
                            : cuda_case::BenchmarkResultsToCsv(results));

    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
