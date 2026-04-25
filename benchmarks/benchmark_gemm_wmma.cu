#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <mma.h>

#include <cstddef>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "cuda_utils/benchmark_reporter.h"
#include "cuda_utils/error_check.h"
#include "cuda_utils/gpu_info.h"
#include "cuda_utils/precision_check.h"
#include "cuda_utils/reference_kernels.h"
#include "kernels/gemm/gemm_wmma.cuh"

#define CUBLAS_CHECK(call)                                                      \
  do {                                                                          \
    cublasStatus_t status = call;                                               \
    if (status != CUBLAS_STATUS_SUCCESS) {                                       \
      std::cerr << "cuBLAS error at " << __FILE__ << ":" << __LINE__            \
                << " -> " << status << "\n";                                     \
      return 1;                                                                 \
    }                                                                           \
  } while (0)

namespace {

// WMMA 128x128 tile, 4x4 warps (16 warps = 512 threads)
void launch_wmma_128x128_4x4(int M, int N, int K,
                              const __nv_bfloat16* A, const __nv_bfloat16* B,
                              float* C, cudaStream_t stream) {
  constexpr int TM = 128, TN = 128, BK = 16, WM = 4, WN = 4;
  dim3 grid((N + TN - 1) / TN, (M + TM - 1) / TM);
  cuda_case::kernels::gemm_wmma_bf16_kernel<TM, TN, BK, WM, WN>
      <<<grid, WM * WN * 32, 0, stream>>>(M, N, K, A, B, C);
}

// WMMA 128x64 tile, 4x2 warps (8 warps = 256 threads)
void launch_wmma_128x64_4x2(int M, int N, int K,
                              const __nv_bfloat16* A, const __nv_bfloat16* B,
                              float* C, cudaStream_t stream) {
  constexpr int TM = 128, TN = 64, BK = 16, WM = 4, WN = 2;
  dim3 grid((N + TN - 1) / TN, (M + TM - 1) / TM);
  cuda_case::kernels::gemm_wmma_bf16_kernel<TM, TN, BK, WM, WN>
      <<<grid, WM * WN * 32, 0, stream>>>(M, N, K, A, B, C);
}

// WMMA 64x128 tile, 2x4 warps (8 warps = 256 threads)
void launch_wmma_64x128_2x4(int M, int N, int K,
                              const __nv_bfloat16* A, const __nv_bfloat16* B,
                              float* C, cudaStream_t stream) {
  constexpr int TM = 64, TN = 128, BK = 16, WM = 2, WN = 4;
  dim3 grid((N + TN - 1) / TN, (M + TM - 1) / TM);
  cuda_case::kernels::gemm_wmma_bf16_kernel<TM, TN, BK, WM, WN>
      <<<grid, WM * WN * 32, 0, stream>>>(M, N, K, A, B, C);
}

// WMMA 64x64 tile, 2x2 warps (4 warps = 128 threads)
void launch_wmma_64x64_2x2(int M, int N, int K,
                             const __nv_bfloat16* A, const __nv_bfloat16* B,
                             float* C, cudaStream_t stream) {
  constexpr int TM = 64, TN = 64, BK = 16, WM = 2, WN = 2;
  dim3 grid((N + TN - 1) / TN, (M + TM - 1) / TM);
  cuda_case::kernels::gemm_wmma_bf16_kernel<TM, TN, BK, WM, WN>
      <<<grid, WM * WN * 32, 0, stream>>>(M, N, K, A, B, C);
}

struct KernelEntry {
  std::string name;
  void (*launch)(int, int, int, const __nv_bfloat16*, const __nv_bfloat16*, float*, cudaStream_t);
};

std::vector<KernelEntry> kernels = {
    {"wmma_128x128_4x4", launch_wmma_128x128_4x4},
    {"wmma_128x64_4x2", launch_wmma_128x64_4x2},
    {"wmma_64x128_2x4", launch_wmma_64x128_2x4},
    {"wmma_64x64_2x2", launch_wmma_64x64_2x2},
};

struct GemmConfig { int M, N, K; };
std::vector<GemmConfig> configs = {
    {128, 128, 128},
    {512, 512, 512},
    {1024, 1024, 1024},
    {2048, 2048, 2048},
    {4096, 4096, 4096},
};

std::vector<__nv_bfloat16> ToBf16(const std::vector<float>& in) {
  std::vector<__nv_bfloat16> out(in.size());
  for (size_t i = 0; i < in.size(); ++i)
    out[i] = __float2bfloat16_rn(in[i]);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    int dc = 0;
    if (cudaGetDeviceCount(&dc) != cudaSuccess || dc == 0) return 0;

    bool emit_json = argc > 1 && std::strcmp(argv[1], "--json") == 0;
    auto gpu = cuda_case::GetGpuInfo(0);
    cuda_case::PrintGpuInfo(gpu);
    double peak_tflops = cuda_case::GetPeakTflops(gpu);

    // cuBLAS BF16 baseline
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));

    float alpha_f = 1.0f, beta_f = 0.0f;
    const float alpha_bf16 = 1.0f, beta_bf16 = 0.0f;

    std::vector<cuda_case::KernelBenchmarkResult> results;

    std::cout << "\n=== cuBLAS BF16 (cublasGemmEx) Oracle Baseline ===\n";
    for (auto& c : configs) {
      std::size_t bA = (std::size_t)c.M * c.K * sizeof(__nv_bfloat16);
      std::size_t bB = (std::size_t)c.K * c.N * sizeof(__nv_bfloat16);
      std::size_t bC = (std::size_t)c.M * c.N * sizeof(float);
      __nv_bfloat16 *dA, *dB;
      float *dC;
      CUDA_CHECK(cudaMalloc(&dA, bA));
      CUDA_CHECK(cudaMalloc(&dB, bB));
      CUDA_CHECK(cudaMalloc(&dC, bC));

      // Warmup
      cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                   c.N, c.M, c.K,
                   &alpha_bf16,
                   dB, CUDA_R_16BF, c.N,
                   dA, CUDA_R_16BF, c.K,
                   &beta_bf16,
                   dC, CUDA_R_32F, c.N,
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      CUDA_CHECK(cudaDeviceSynchronize());

      std::string shape = std::to_string(c.M) + "x" + std::to_string(c.N) + "x" + std::to_string(c.K);
      auto result = cuda_case::BenchmarkKernel(
          cuda_case::KernelBenchmarkConfig{"cublas_bf16_tensor", 5, 30}, shape,
          cuda_case::reference::GemmFlops(c.M, c.N, c.K),
          bA + bB + bC * 2, peak_tflops, gpu.peak_bandwidth_gbs,
          [&]() {
            cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                         c.N, c.M, c.K,
                         &alpha_bf16,
                         dB, CUDA_R_16BF, c.N,
                         dA, CUDA_R_16BF, c.K,
                         &beta_bf16,
                         dC, CUDA_R_32F, c.N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
          });
      cuda_case::PrintBenchmarkSummary(result);
      results.push_back(result);

      CUDA_CHECK(cudaFree(dA));
      CUDA_CHECK(cudaFree(dB));
      CUDA_CHECK(cudaFree(dC));
    }

    // Custom WMMA kernels
    for (const auto& kernel : kernels) {
      std::cout << "\n========== " << kernel.name << " ==========\n";
      for (const auto& cfg : configs) {
        std::size_t bA = (std::size_t)cfg.M * cfg.K * sizeof(__nv_bfloat16);
        std::size_t bB = (std::size_t)cfg.K * cfg.N * sizeof(__nv_bfloat16);
        std::size_t bC = (std::size_t)cfg.M * cfg.N * sizeof(float);
        __nv_bfloat16 *dA, *dB;
        float *dC;
        CUDA_CHECK(cudaMalloc(&dA, bA));
        CUDA_CHECK(cudaMalloc(&dB, bB));
        CUDA_CHECK(cudaMalloc(&dC, bC));

        // Fill with data for correctness check
        std::vector<float> hA_f(cfg.M * cfg.K), hB_f(cfg.K * cfg.N);
        cuda_case::reference::FillRandom(hA_f.data(), cfg.M * cfg.K);
        cuda_case::reference::FillRandom(hB_f.data(), cfg.K * cfg.N, -1, 1, 123);
        auto hA = ToBf16(hA_f);
        auto hB = ToBf16(hB_f);
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), bA, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), bB, cudaMemcpyHostToDevice));

        std::string shape = std::to_string(cfg.M) + "x" + std::to_string(cfg.N) + "x" + std::to_string(cfg.K);

        auto result = cuda_case::BenchmarkKernel(
            cuda_case::KernelBenchmarkConfig{kernel.name, 5, 30}, shape,
            cuda_case::reference::GemmFlops(cfg.M, cfg.N, cfg.K),
            bA + bB + bC * 2, peak_tflops, gpu.peak_bandwidth_gbs,
            [&]() { kernel.launch(cfg.M, cfg.N, cfg.K, dA, dB, dC, nullptr); });

        if (cudaGetLastError() != cudaSuccess) {
          std::cout << "  [SKIP] launch error\n";
          CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
          continue;
        }

        cuda_case::PrintBenchmarkSummary(result);
        results.push_back(result);

        // Correctness for small sizes
        if (cfg.M * cfg.N <= 256 * 256) {
          std::vector<float> hC(cfg.M * cfg.N);
          CUDA_CHECK(cudaMemcpy(hC.data(), dC, bC, cudaMemcpyDeviceToHost));
          std::vector<float> ref(cfg.M * cfg.N, 0);
          cuda_case::reference::GemmFp32(cfg.M, cfg.N, cfg.K, hA_f.data(), hB_f.data(), ref.data());
          cuda_case::CheckClose(hC.data(), ref.data(), cfg.M * cfg.N,
                                0.02f, 0.02f, kernel.name + "_" + shape);
        }

        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
      }
    }

    std::cout << "\n========== Full Results (CSV) ==========\n";
    std::cout << (emit_json ? cuda_case::BenchmarkResultsToJson(results)
                            : cuda_case::BenchmarkResultsToCsv(results));

    cublasDestroy(handle);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
