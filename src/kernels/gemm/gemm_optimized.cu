#include <cuda_runtime.h>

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
#include "gemm_tiled.cuh"

namespace {

void launch_tiled_32(int M, int N, int K, const float* A, const float* B,
                     float* C, cudaStream_t stream) {
  dim3 block(32, 32);
  dim3 grid((N + 31) / 32, (M + 31) / 32);
  cuda_case::kernels::gemm_tiled_2d_kernel<32, 32, 32>
      <<<grid, block, 0, stream>>>(M, N, K, A, B, C);
}

// 128x128 tile, 8x8 per thread, block=16x16=256 threads, BK=16
void launch_regtile_128_8x8_bk16(int M, int N, int K, const float* A, const float* B,
                                 float* C, cudaStream_t stream) {
  constexpr int TILE_M = 128, TILE_N = 128, BK = 16, TM = 8, TN = 8;
  constexpr int BM = TILE_M / TM;  // 16
  constexpr int BN = TILE_N / TN;  // 16
  dim3 block(BN, BM);  // 16x16 = 256 threads
  dim3 grid((N + TILE_N - 1) / TILE_N, (M + TILE_M - 1) / TILE_M);
  cuda_case::kernels::gemm_register_tiled_kernel<TILE_M, TILE_N, BK, TM, TN>
      <<<grid, block, 0, stream>>>(M, N, K, A, B, C);
}

// 128x64 tile, 8x4 per thread, block=16x16=256 threads, BK=16
void launch_regtile_128x64_8x4_bk16(int M, int N, int K, const float* A, const float* B,
                                     float* C, cudaStream_t stream) {
  constexpr int TILE_M = 128, TILE_N = 64, BK = 16, TM = 8, TN = 4;
  constexpr int BM = TILE_M / TM;  // 16
  constexpr int BN = TILE_N / TN;  // 16
  dim3 block(BN, BM);  // 16x16 = 256 threads
  dim3 grid((N + TILE_N - 1) / TILE_N, (M + TILE_M - 1) / TILE_M);
  cuda_case::kernels::gemm_register_tiled_kernel<TILE_M, TILE_N, BK, TM, TN>
      <<<grid, block, 0, stream>>>(M, N, K, A, B, C);
}

// 128x128 tile, 4x4 per thread, block=32x32=1024 threads, BK=8
void launch_regtile_128_4x4_bk8(int M, int N, int K, const float* A, const float* B,
                                float* C, cudaStream_t stream) {
  constexpr int TILE_M = 128, TILE_N = 128, BK = 8, TM = 4, TN = 4;
  constexpr int BM = TILE_M / TM;  // 32
  constexpr int BN = TILE_N / TN;  // 32
  dim3 block(BN, BM);  // 32x32 = 1024 threads
  dim3 grid((N + TILE_N - 1) / TILE_N, (M + TILE_M - 1) / TILE_M);
  cuda_case::kernels::gemm_register_tiled_kernel<TILE_M, TILE_N, BK, TM, TN>
      <<<grid, block, 0, stream>>>(M, N, K, A, B, C);
}

// 64x128 tile, 4x4 per thread, block=16x32=512 threads, BK=16
void launch_regtile_64x128_4x4_bk16(int M, int N, int K, const float* A, const float* B,
                                    float* C, cudaStream_t stream) {
  constexpr int TILE_M = 64, TILE_N = 128, BK = 16, TM = 4, TN = 4;
  constexpr int BM = TILE_M / TM;  // 16
  constexpr int BN = TILE_N / TN;  // 32
  dim3 block(BN, BM);  // 32x16 = 512 threads
  dim3 grid((N + TILE_N - 1) / TILE_N, (M + TILE_M - 1) / TILE_M);
  cuda_case::kernels::gemm_register_tiled_kernel<TILE_M, TILE_N, BK, TM, TN>
      <<<grid, block, 0, stream>>>(M, N, K, A, B, C);
}

struct KernelEntry {
  std::string name;
  void (*launch)(int, int, int, const float*, const float*, float*, cudaStream_t);
};

std::vector<KernelEntry> kernels = {
    {"tiled2d_32x32x32", launch_tiled_32},
    {"regtile_128x128_8x8_bk16", launch_regtile_128_8x8_bk16},
    {"regtile_128x64_8x4_bk16", launch_regtile_128x64_8x4_bk16},
    {"regtile_128x128_4x4_bk8", launch_regtile_128_4x4_bk8},
    {"regtile_64x128_4x4_bk16", launch_regtile_64x128_4x4_bk16},
};

struct GemmConfig { int M, N, K; };
std::vector<GemmConfig> configs = {
    {128, 128, 128},
    {512, 512, 512},
    {1024, 1024, 1024},
    {2048, 2048, 2048},
    {4096, 4096, 4096},
};

}  // namespace

int main(int argc, char** argv) {
  try {
    int dc = 0;
    if (cudaGetDeviceCount(&dc) != cudaSuccess || dc == 0) return 0;

    bool emit_json = argc > 1 && std::strcmp(argv[1], "--json") == 0;
    auto gpu = cuda_case::GetGpuInfo(0);
    cuda_case::PrintGpuInfo(gpu);
    double peak_tflops = cuda_case::GetPeakTflops(gpu);
    std::vector<cuda_case::KernelBenchmarkResult> all_results;

    for (const auto& kernel : kernels) {
      std::cout << "\n========== " << kernel.name << " ==========\n";
      for (const auto& cfg : configs) {
        std::size_t bA = (std::size_t)cfg.M * cfg.K * 4;
        std::size_t bB = (std::size_t)cfg.K * cfg.N * 4;
        std::size_t bC = (std::size_t)cfg.M * cfg.N * 4;
        float *dA, *dB, *dC;
        CUDA_CHECK(cudaMalloc(&dA, bA));
        CUDA_CHECK(cudaMalloc(&dB, bB));
        CUDA_CHECK(cudaMalloc(&dC, bC));

        std::vector<float> hA(cfg.M * cfg.K), hB(cfg.K * cfg.N);
        cuda_case::reference::FillRandom(hA.data(), cfg.M * cfg.K);
        cuda_case::reference::FillRandom(hB.data(), cfg.K * cfg.N, -1, 1, 123);
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), bA, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), bB, cudaMemcpyHostToDevice));

        std::string shape = std::to_string(cfg.M) + "x" + std::to_string(cfg.N) + "x" + std::to_string(cfg.K);
        bool small = cfg.M * cfg.N <= 512 * 512;

        auto result = cuda_case::BenchmarkKernel(
            cuda_case::KernelBenchmarkConfig{kernel.name, 5, small ? 100 : 30},
            shape,
            cuda_case::reference::GemmFlops(cfg.M, cfg.N, cfg.K),
            bA + bB + bC * 2, peak_tflops, gpu.peak_bandwidth_gbs,
            [&]() { kernel.launch(cfg.M, cfg.N, cfg.K, dA, dB, dC, nullptr); });

        if (cudaGetLastError() != cudaSuccess) {
          std::cout << "  [SKIP] launch error\n";
          CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
          continue;
        }

        cuda_case::PrintBenchmarkSummary(result);
        all_results.push_back(result);

        if (cfg.M * cfg.N <= 256 * 256) {
          std::vector<float> hC(cfg.M * cfg.N);
          CUDA_CHECK(cudaMemcpy(hC.data(), dC, bC, cudaMemcpyDeviceToHost));
          std::vector<float> ref(cfg.M * cfg.N, 0);
          cuda_case::reference::GemmFp32(cfg.M, cfg.N, cfg.K, hA.data(), hB.data(), ref.data());
          cuda_case::CheckClose(hC.data(), ref.data(), cfg.M * cfg.N, 1e-3f, 1e-3f, kernel.name + "_" + shape);
        }

        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
      }
    }

    std::cout << "\n========== Full Results (CSV) ==========\n";
    std::cout << (emit_json ? cuda_case::BenchmarkResultsToJson(all_results)
                            : cuda_case::BenchmarkResultsToCsv(all_results));
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
