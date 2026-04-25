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
#include "kernels/gemm/gemm_level3.cuh"

#define CUBLAS_CHECK(call)                                                      \
  do {                                                                          \
    cublasStatus_t status = call;                                               \
    if (status != CUBLAS_STATUS_SUCCESS) {                                       \
      std::cerr << "cuBLAS error: " << status << "\n";                          \
    }                                                                           \
  } while (0)

namespace {

// Level 2 baseline (for comparison)
void launch_wmma_128x128(int M, int N, int K,
                          const __nv_bfloat16* A, const __nv_bfloat16* B,
                          float* C, cudaStream_t stream) {
  dim3 grid((N + 127) / 128, (M + 127) / 128);
  cuda_case::kernels::gemm_wmma_bf16_kernel<128, 128, 16, 4, 4>
      <<<grid, 512, 0, stream>>>(M, N, K, A, B, C);
}

// Level 3: Pipelined 256x128 tile, BK=16, 8x4 warps (32 warps = 1024 threads)
void launch_level3_256x128_bk16(int M, int N, int K,
                                  const __nv_bfloat16* A, const __nv_bfloat16* B,
                                  float* C, cudaStream_t stream) {
  dim3 grid((N + 127) / 128, (M + 255) / 256);
  cuda_case::kernels::gemm_wmma_pipelined_kernel<256, 128, 16, 8, 4>
      <<<grid, 1024, 0, stream>>>(M, N, K, A, B, C);
}

// Level 3: Pipelined 256x64 tile, BK=16, 4x4 warps (16 warps = 512 threads)
void launch_level3_256x64_bk16(int M, int N, int K,
                                  const __nv_bfloat16* A, const __nv_bfloat16* B,
                                  float* C, cudaStream_t stream) {
  dim3 grid((N + 63) / 64, (M + 255) / 256);
  cuda_case::kernels::gemm_wmma_pipelined_kernel<256, 64, 16, 4, 4>
      <<<grid, 512, 0, stream>>>(M, N, K, A, B, C);
}

// Level 3: Pipelined 128x128 tile, BK=32, 4x4 warps (16 warps = 512 threads)
void launch_level3_128x128_bk32(int M, int N, int K,
                                  const __nv_bfloat16* A, const __nv_bfloat16* B,
                                  float* C, cudaStream_t stream) {
  dim3 grid((N + 127) / 128, (M + 127) / 128);
  cuda_case::kernels::gemm_wmma_pipelined_kernel<128, 128, 32, 4, 4>
      <<<grid, 512, 0, stream>>>(M, N, K, A, B, C);
}

// Level 3: Pipelined 128x64 tile, BK=16, 4x2 warps (8 warps = 256 threads)
void launch_level3_128x64_bk16(int M, int N, int K,
                                  const __nv_bfloat16* A, const __nv_bfloat16* B,
                                  float* C, cudaStream_t stream) {
  dim3 grid((N + 63) / 64, (M + 127) / 128);
  cuda_case::kernels::gemm_wmma_pipelined_kernel<128, 64, 16, 4, 2>
      <<<grid, 256, 0, stream>>>(M, N, K, A, B, C);
}

struct KernelEntry {
  std::string name;
  void (*launch)(int, int, int, const __nv_bfloat16*, const __nv_bfloat16*, float*, cudaStream_t);
};

std::vector<KernelEntry> kernels = {
    {"level2_wmma_128x128", launch_wmma_128x128},
    {"level3_256x128_bk16", launch_level3_256x128_bk16},
    {"level3_256x64_bk16", launch_level3_256x64_bk16},
    {"level3_128x128_bk32", launch_level3_128x128_bk32},
    {"level3_128x64_bk16", launch_level3_128x64_bk16},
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

    cublasHandle_t handle;
    cublasCreate(&handle);
    cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);
    const float alpha = 1.0f, beta = 0.0f;

    std::vector<cuda_case::KernelBenchmarkResult> results;

    // cuBLAS BF16 baseline
    std::cout << "\n=== cuBLAS BF16 Oracle ===\n";
    for (auto& c : configs) {
      std::size_t bA = (std::size_t)c.M * c.K * sizeof(__nv_bfloat16);
      std::size_t bB = (std::size_t)c.K * c.N * sizeof(__nv_bfloat16);
      std::size_t bC = (std::size_t)c.M * c.N * sizeof(float);
      __nv_bfloat16 *dA, *dB;
      float *dC;
      cudaMalloc(&dA, bA); cudaMalloc(&dB, bB); cudaMalloc(&dC, bC);

      cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, c.N, c.M, c.K,
                   &alpha, dB, CUDA_R_16BF, c.N, dA, CUDA_R_16BF, c.K,
                   &beta, dC, CUDA_R_32F, c.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      cudaDeviceSynchronize();

      std::string shape = std::to_string(c.M) + "x" + std::to_string(c.N) + "x" + std::to_string(c.K);
      auto result = cuda_case::BenchmarkKernel(
          cuda_case::KernelBenchmarkConfig{"cublas_bf16", 5, 30}, shape,
          cuda_case::reference::GemmFlops(c.M, c.N, c.K),
          bA + bB + bC * 2, peak_tflops, gpu.peak_bandwidth_gbs,
          [&]() {
            cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, c.N, c.M, c.K,
                         &alpha, dB, CUDA_R_16BF, c.N, dA, CUDA_R_16BF, c.K,
                         &beta, dC, CUDA_R_32F, c.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
          });
      cuda_case::PrintBenchmarkSummary(result);
      results.push_back(result);
      cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }

    // Custom kernels
    for (const auto& kernel : kernels) {
      std::cout << "\n========== " << kernel.name << " ==========\n";
      for (const auto& cfg : configs) {
        std::size_t bA = (std::size_t)cfg.M * cfg.K * sizeof(__nv_bfloat16);
        std::size_t bB = (std::size_t)cfg.K * cfg.N * sizeof(__nv_bfloat16);
        std::size_t bC = (std::size_t)cfg.M * cfg.N * sizeof(float);
        __nv_bfloat16 *dA, *dB;
        float *dC;
        cudaMalloc(&dA, bA); cudaMalloc(&dB, bB); cudaMalloc(&dC, bC);

        std::vector<float> hA_f(cfg.M * cfg.K), hB_f(cfg.K * cfg.N);
        cuda_case::reference::FillRandom(hA_f.data(), cfg.M * cfg.K);
        cuda_case::reference::FillRandom(hB_f.data(), cfg.K * cfg.N, -1, 1, 123);
        auto hA = ToBf16(hA_f);
        auto hB = ToBf16(hB_f);
        cudaMemcpy(dA, hA.data(), bA, cudaMemcpyHostToDevice);
        cudaMemcpy(dB, hB.data(), bB, cudaMemcpyHostToDevice);

        std::string shape = std::to_string(cfg.M) + "x" + std::to_string(cfg.N) + "x" + std::to_string(cfg.K);

        auto result = cuda_case::BenchmarkKernel(
            cuda_case::KernelBenchmarkConfig{kernel.name, 5, 30}, shape,
            cuda_case::reference::GemmFlops(cfg.M, cfg.N, cfg.K),
            bA + bB + bC * 2, peak_tflops, gpu.peak_bandwidth_gbs,
            [&]() { kernel.launch(cfg.M, cfg.N, cfg.K, dA, dB, dC, nullptr); });

        if (cudaGetLastError() != cudaSuccess) {
          std::cout << "  [SKIP] launch error\n";
          cudaFree(dA); cudaFree(dB); cudaFree(dC);
          continue;
        }

        cuda_case::PrintBenchmarkSummary(result);
        results.push_back(result);

        if (cfg.M * cfg.N <= 256 * 256) {
          std::vector<float> hC(cfg.M * cfg.N);
          cudaMemcpy(hC.data(), dC, bC, cudaMemcpyDeviceToHost);
          std::vector<float> ref(cfg.M * cfg.N, 0);
          cuda_case::reference::GemmFp32(cfg.M, cfg.N, cfg.K, hA_f.data(), hB_f.data(), ref.data());
          cuda_case::CheckClose(hC.data(), ref.data(), cfg.M * cfg.N,
                                0.02f, 0.02f, kernel.name + "_" + shape);
        }
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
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
