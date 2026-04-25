#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "cuda_utils/benchmark_reporter.h"
#include "cuda_utils/error_check.h"
#include "cuda_utils/gpu_info.h"
#include "cuda_utils/precision_check.h"
#include "cuda_utils/reference_kernels.h"
#include "cuda_utils/types.h"

namespace cuda_case::kernels {
namespace {

constexpr int kBlockX = 16;
constexpr int kBlockY = 16;
constexpr int kTileK = 16;

enum class ActivationType : int {
  kRelu = 0,
  kGelu = 1,
  kSilu = 2,
};

__device__ __forceinline__ float apply_activation(float x, ActivationType act) {
  switch (act) {
    case ActivationType::kRelu:
      return fmaxf(x, 0.0f);
    case ActivationType::kGelu: {
      constexpr float kAlpha = 0.7978845608f;   // sqrt(2/pi)
      constexpr float kCoeff = 0.044715f;
      float cubic = x * x * x;
      return 0.5f * x * (1.0f + tanhf(kAlpha * (x + kCoeff * cubic)));
    }
    case ActivationType::kSilu:
      return x / (1.0f + expf(-x));
  }
  return x;
}

__global__ void gemm_tiled_fp32_kernel(int M, int N, int K,
                                       const bf16_t* __restrict__ A,
                                       const bf16_t* __restrict__ B,
                                       float* __restrict__ C) {
  __shared__ bf16_t sA[kBlockY][kTileK];
  __shared__ bf16_t sB[kTileK][kBlockX];

  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  float sum = 0.0f;

  for (int k0 = 0; k0 < K; k0 += kTileK) {
    int a_col = k0 + threadIdx.x;
    int b_row = k0 + threadIdx.y;

    sA[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : __float2bfloat16_rn(0.0f);
    sB[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[b_row * N + col] : __float2bfloat16_rn(0.0f);
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < kTileK; ++k) {
      sum += __bfloat162float(sA[threadIdx.y][k]) * __bfloat162float(sB[k][threadIdx.x]);
    }
    __syncthreads();
  }

  if (row < M && col < N) {
    C[row * N + col] = sum;
  }
}

__global__ void bias_add_kernel(const float* __restrict__ C,
                                const bf16_t* __restrict__ bias,
                                float* __restrict__ E,
                                int M,
                                int N) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < M && col < N) {
    E[row * N + col] = C[row * N + col] + __bfloat162float(bias[col]);
  }
}

__global__ void activation_store_kernel(const float* __restrict__ E,
                                        bf16_t* __restrict__ D,
                                        int M,
                                        int N,
                                        ActivationType act) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < M && col < N) {
    D[row * N + col] = __float2bfloat16_rn(apply_activation(E[row * N + col], act));
  }
}

__global__ void fused_gemm_bias_activation_kernel(int M, int N, int K,
                                                  const bf16_t* __restrict__ A,
                                                  const bf16_t* __restrict__ B,
                                                  const bf16_t* __restrict__ bias,
                                                  bf16_t* __restrict__ D,
                                                  ActivationType act) {
  __shared__ bf16_t sA[kBlockY][kTileK];
  __shared__ bf16_t sB[kTileK][kBlockX];

  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  float sum = 0.0f;

  for (int k0 = 0; k0 < K; k0 += kTileK) {
    int a_col = k0 + threadIdx.x;
    int b_row = k0 + threadIdx.y;

    sA[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : __float2bfloat16_rn(0.0f);
    sB[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[b_row * N + col] : __float2bfloat16_rn(0.0f);
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < kTileK; ++k) {
      sum += __bfloat162float(sA[threadIdx.y][k]) * __bfloat162float(sB[k][threadIdx.x]);
    }
    __syncthreads();
  }

  if (row < M && col < N) {
    float x = sum + __bfloat162float(bias[col]);
    D[row * N + col] = __float2bfloat16_rn(apply_activation(x, act));
  }
}

void launch_separate_pipeline(int M, int N, int K,
                              const bf16_t* A,
                              const bf16_t* B,
                              const bf16_t* bias,
                              float* workspace,
                              float* epilogue_workspace,
                              bf16_t* D,
                              ActivationType act,
                              cudaStream_t stream = nullptr) {
  dim3 block(kBlockX, kBlockY);
  dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
  gemm_tiled_fp32_kernel<<<grid, block, 0, stream>>>(M, N, K, A, B, workspace);
  bias_add_kernel<<<grid, block, 0, stream>>>(workspace, bias, epilogue_workspace, M, N);
  activation_store_kernel<<<grid, block, 0, stream>>>(epilogue_workspace, D, M, N, act);
}

void launch_fused_pipeline(int M, int N, int K,
                           const bf16_t* A,
                           const bf16_t* B,
                           const bf16_t* bias,
                           bf16_t* D,
                           ActivationType act,
                           cudaStream_t stream = nullptr) {
  dim3 block(kBlockX, kBlockY);
  dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
  fused_gemm_bias_activation_kernel<<<grid, block, 0, stream>>>(M, N, K, A, B, bias, D, act);
}

std::vector<bf16_t> ToBf16(const std::vector<float>& input) {
  std::vector<bf16_t> out(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) out[i] = __float2bfloat16_rn(input[i]);
  return out;
}

std::vector<float> ToFloat(const std::vector<bf16_t>& input) {
  std::vector<float> out(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) out[i] = __bfloat162float(input[i]);
  return out;
}

float apply_activation_host(float x, ActivationType act) {
  switch (act) {
    case ActivationType::kRelu:
      return std::max(x, 0.0f);
    case ActivationType::kGelu: {
      constexpr float kAlpha = 0.7978845608f;
      constexpr float kCoeff = 0.044715f;
      float cubic = x * x * x;
      return 0.5f * x * (1.0f + std::tanh(kAlpha * (x + kCoeff * cubic)));
    }
    case ActivationType::kSilu:
      return x / (1.0f + std::exp(-x));
  }
  return x;
}

void reference_fused_gemm_bias_activation(int M, int N, int K,
                                          const std::vector<float>& A,
                                          const std::vector<float>& B,
                                          const std::vector<float>& bias,
                                          std::vector<float>* out,
                                          ActivationType act) {
  out->assign(static_cast<std::size_t>(M) * N, 0.0f);
  cuda_case::reference::GemmFp32(M, N, K, A.data(), B.data(), out->data());
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float x = (*out)[m * N + n] + bias[n];
      (*out)[m * N + n] = apply_activation_host(x, act);
    }
  }
}

const char* ActivationName(ActivationType act) {
  switch (act) {
    case ActivationType::kRelu: return "relu";
    case ActivationType::kGelu: return "gelu";
    case ActivationType::kSilu: return "silu";
  }
  return "unknown";
}

}  // namespace
}  // namespace cuda_case::kernels

int main(int argc, char** argv) {
  try {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
      std::cout << "kernel_fusion: skipped (no CUDA device)\n";
      return 0;
    }

    bool emit_json = argc > 1 && std::strcmp(argv[1], "--json") == 0;
    constexpr int M = 4096;
    constexpr int N = 4096;
    constexpr int K = 64;
    const std::size_t a_elems = static_cast<std::size_t>(M) * K;
    const std::size_t b_elems = static_cast<std::size_t>(K) * N;
    const std::size_t c_elems = static_cast<std::size_t>(M) * N;

    std::vector<float> hA_f(a_elems), hB_f(b_elems), hBias_f(N);
    cuda_case::reference::FillRandom(hA_f.data(), static_cast<int>(a_elems), -1.0f, 1.0f, 7);
    cuda_case::reference::FillRandom(hB_f.data(), static_cast<int>(b_elems), -1.0f, 1.0f, 17);
    cuda_case::reference::FillRandom(hBias_f.data(), N, -0.5f, 0.5f, 27);

    auto hA = cuda_case::kernels::ToBf16(hA_f);
    auto hB = cuda_case::kernels::ToBf16(hB_f);
    auto hBias = cuda_case::kernels::ToBf16(hBias_f);
    std::vector<cuda_case::bf16_t> hOutFused(c_elems), hOutSeparate(c_elems);

    cuda_case::bf16_t *dA = nullptr, *dB = nullptr, *dBias = nullptr, *dOut = nullptr;
    float *dWorkspace = nullptr, *dEpilogue = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, a_elems * sizeof(cuda_case::bf16_t)));
    CUDA_CHECK(cudaMalloc(&dB, b_elems * sizeof(cuda_case::bf16_t)));
    CUDA_CHECK(cudaMalloc(&dBias, N * sizeof(cuda_case::bf16_t)));
    CUDA_CHECK(cudaMalloc(&dOut, c_elems * sizeof(cuda_case::bf16_t)));
    CUDA_CHECK(cudaMalloc(&dWorkspace, c_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dEpilogue, c_elems * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), a_elems * sizeof(cuda_case::bf16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), b_elems * sizeof(cuda_case::bf16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dBias, hBias.data(), N * sizeof(cuda_case::bf16_t), cudaMemcpyHostToDevice));

    auto gpu = cuda_case::GetGpuInfo(0);
    cuda_case::PrintGpuInfo(gpu);
    double peak_tflops = cuda_case::GetPeakTflops(gpu);
    std::vector<cuda_case::KernelBenchmarkResult> results;
    std::vector<cuda_case::kernels::ActivationType> activations = {
        cuda_case::kernels::ActivationType::kRelu,
        cuda_case::kernels::ActivationType::kGelu,
        cuda_case::kernels::ActivationType::kSilu,
    };

    for (auto act : activations) {
      std::string shape = std::string("M4096_N4096_K64_") + cuda_case::kernels::ActivationName(act);
      auto fused = cuda_case::BenchmarkKernel(
          cuda_case::KernelBenchmarkConfig{std::string("fused_") + cuda_case::kernels::ActivationName(act), 5, 30},
          shape,
          cuda_case::reference::GemmFlops(M, N, K),
          a_elems * sizeof(cuda_case::bf16_t) + b_elems * sizeof(cuda_case::bf16_t) +
              N * sizeof(cuda_case::bf16_t) + c_elems * sizeof(cuda_case::bf16_t),
          peak_tflops, gpu.peak_bandwidth_gbs,
          [&]() {
            cuda_case::kernels::launch_fused_pipeline(M, N, K, dA, dB, dBias, dOut, act);
          });
      cuda_case::PrintBenchmarkSummary(fused);
      results.push_back(fused);

      auto separate = cuda_case::BenchmarkKernel(
          cuda_case::KernelBenchmarkConfig{std::string("separate_") + cuda_case::kernels::ActivationName(act), 5, 30},
          shape,
          cuda_case::reference::GemmFlops(M, N, K),
          a_elems * sizeof(cuda_case::bf16_t) + b_elems * sizeof(cuda_case::bf16_t) +
              N * sizeof(cuda_case::bf16_t) + c_elems * (2 * sizeof(float) + sizeof(cuda_case::bf16_t)),
          peak_tflops, gpu.peak_bandwidth_gbs,
          [&]() {
            cuda_case::kernels::launch_separate_pipeline(M, N, K, dA, dB, dBias, dWorkspace, dEpilogue, dOut, act);
          });
      cuda_case::PrintBenchmarkSummary(separate);
      results.push_back(separate);

      CUDA_CHECK(cudaMemset(dOut, 0, c_elems * sizeof(cuda_case::bf16_t)));
      cuda_case::kernels::launch_fused_pipeline(M, N, K, dA, dB, dBias, dOut, act);
      CUDA_CHECK_SYNC();
      CUDA_CHECK(cudaMemcpy(hOutFused.data(), dOut, c_elems * sizeof(cuda_case::bf16_t), cudaMemcpyDeviceToHost));

      CUDA_CHECK(cudaMemset(dOut, 0, c_elems * sizeof(cuda_case::bf16_t)));
      cuda_case::kernels::launch_separate_pipeline(M, N, K, dA, dB, dBias, dWorkspace, dEpilogue, dOut, act);
      CUDA_CHECK_SYNC();
      CUDA_CHECK(cudaMemcpy(hOutSeparate.data(), dOut, c_elems * sizeof(cuda_case::bf16_t), cudaMemcpyDeviceToHost));

      auto fused_f = cuda_case::kernels::ToFloat(hOutFused);
      auto separate_f = cuda_case::kernels::ToFloat(hOutSeparate);
      std::vector<float> refA = cuda_case::kernels::ToFloat(hA);
      std::vector<float> refB = cuda_case::kernels::ToFloat(hB);
      std::vector<float> refBias = cuda_case::kernels::ToFloat(hBias);
      std::vector<float> ref;
      cuda_case::kernels::reference_fused_gemm_bias_activation(M, N, K, refA, refB, refBias, &ref, act);

      float rtol = cuda_case::GetToleranceForBf16().rtol * 4.0f;
      float atol = cuda_case::GetToleranceForBf16().atol * 4.0f;
      cuda_case::CheckClose(fused_f.data(), ref.data(), static_cast<int>(c_elems), rtol, atol,
                            std::string("fused_vs_ref_") + cuda_case::kernels::ActivationName(act));
      cuda_case::CheckClose(separate_f.data(), ref.data(), static_cast<int>(c_elems), rtol, atol,
                            std::string("separate_vs_ref_") + cuda_case::kernels::ActivationName(act));
      cuda_case::CheckClose(fused_f.data(), separate_f.data(), static_cast<int>(c_elems), rtol, atol,
                            std::string("fused_vs_separate_") + cuda_case::kernels::ActivationName(act));

      float speedup = separate.time_ms_median / fused.time_ms_median;
      std::cout << "[FusionSpeedup] " << cuda_case::kernels::ActivationName(act)
                << " speedup=" << speedup << "x\n";
    }

    std::cout << "\n========== Full Results (CSV) ==========\n";
    std::cout << (emit_json ? cuda_case::BenchmarkResultsToJson(results)
                            : cuda_case::BenchmarkResultsToCsv(results));

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dBias));
    CUDA_CHECK(cudaFree(dOut));
    CUDA_CHECK(cudaFree(dWorkspace));
    CUDA_CHECK(cudaFree(dEpilogue));
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
