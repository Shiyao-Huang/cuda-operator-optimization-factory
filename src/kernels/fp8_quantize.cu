#include <cuda_bf16.h>
#include <cuda_fp8.h>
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

constexpr int kBlockThreads = 128;
constexpr int kWarpsPerBlock = kBlockThreads / kWarpSize;
constexpr float kFp8E4m3Max = 448.0f;

__device__ inline float warp_reduce_max(float v) {
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
  }
  return v;
}

__global__ void fp8_quantize_per_token_kernel(const bf16_t* __restrict__ input,
                                              fp8_e4m3_t* __restrict__ output,
                                              float* __restrict__ scales,
                                              int tokens,
                                              int dim) {
  int warp_id_in_block = threadIdx.x / kWarpSize;
  int lane = threadIdx.x % kWarpSize;
  int token = blockIdx.x * kWarpsPerBlock + warp_id_in_block;
  if (token >= tokens) return;

  const bf16_t* token_in = input + static_cast<std::size_t>(token) * dim;
  fp8_e4m3_t* token_out = output + static_cast<std::size_t>(token) * dim;

  float amax = 0.0f;
  for (int d = lane; d < dim; d += kWarpSize) {
    amax = fmaxf(amax, fabsf(__bfloat162float(token_in[d])));
  }
  amax = warp_reduce_max(amax);
  float scale = amax / kFp8E4m3Max + 1e-12f;
  scale = (amax == 0.0f) ? 1.0f : scale;

  if (lane == 0) {
    scales[token] = scale;
  }

  for (int d = lane; d < dim; d += kWarpSize) {
    float x = __bfloat162float(token_in[d]) / scale;
    x = fminf(kFp8E4m3Max, fmaxf(-kFp8E4m3Max, x));
    token_out[d] = static_cast<fp8_e4m3_t>(x);
  }
}

__global__ void fp8_dequantize_per_token_kernel(const fp8_e4m3_t* __restrict__ input,
                                                const float* __restrict__ scales,
                                                float* __restrict__ output,
                                                int tokens,
                                                int dim) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = tokens * dim;
  if (idx >= total) return;

  int token = idx / dim;
  output[idx] = static_cast<float>(input[idx]) * scales[token];
}

void launch_fp8_quantize_per_token(const bf16_t* input,
                                   fp8_e4m3_t* output,
                                   float* scales,
                                   int tokens,
                                   int dim,
                                   cudaStream_t stream = nullptr) {
  dim3 block(kBlockThreads);
  dim3 grid((tokens + kWarpsPerBlock - 1) / kWarpsPerBlock);
  fp8_quantize_per_token_kernel<<<grid, block, 0, stream>>>(input, output, scales, tokens, dim);
}

void launch_fp8_dequantize_per_token(const fp8_e4m3_t* input,
                                     const float* scales,
                                     float* output,
                                     int tokens,
                                     int dim,
                                     cudaStream_t stream = nullptr) {
  dim3 block(256);
  dim3 grid((tokens * dim + block.x - 1) / block.x);
  fp8_dequantize_per_token_kernel<<<grid, block, 0, stream>>>(input, scales, output, tokens, dim);
}

std::vector<bf16_t> ToBf16(const std::vector<float>& input) {
  std::vector<bf16_t> output(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    output[i] = __float2bfloat16_rn(input[i]);
  }
  return output;
}

}  // namespace
}  // namespace cuda_case::kernels

int main(int argc, char** argv) {
  try {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
      std::cout << "fp8_quantize: skipped (no CUDA device)\n";
      return 0;
    }

    bool emit_json = argc > 1 && std::strcmp(argv[1], "--json") == 0;
    constexpr int tokens = 4096;
    constexpr int dim = 512;
    const std::size_t elems = static_cast<std::size_t>(tokens) * dim;

    std::vector<float> h_input_f(elems);
    cuda_case::reference::FillRandom(h_input_f.data(), static_cast<int>(elems), -8.0f, 8.0f, 1234);
    auto h_input = cuda_case::kernels::ToBf16(h_input_f);

    cuda_case::bf16_t* d_input = nullptr;
    cuda_case::fp8_e4m3_t* d_output = nullptr;
    float *d_scales = nullptr, *d_dequant = nullptr;
    CUDA_CHECK(cudaMalloc(&d_input, elems * sizeof(cuda_case::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_output, elems * sizeof(cuda_case::fp8_e4m3_t)));
    CUDA_CHECK(cudaMalloc(&d_scales, tokens * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dequant, elems * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), elems * sizeof(cuda_case::bf16_t), cudaMemcpyHostToDevice));

    auto gpu = cuda_case::GetGpuInfo(0);
    cuda_case::PrintGpuInfo(gpu);
    double peak_tflops = cuda_case::GetPeakTflops(gpu);

    std::vector<cuda_case::KernelBenchmarkResult> results;
    cuda_case::KernelBenchmarkConfig config{"fp8_quantize_per_token", 10, 50};
    auto result = cuda_case::BenchmarkKernel(
        config,
        "tokens4096_dim512",
        0.0,
        elems * (sizeof(cuda_case::bf16_t) + sizeof(cuda_case::fp8_e4m3_t)) + tokens * sizeof(float),
        peak_tflops,
        gpu.peak_bandwidth_gbs,
        [&]() {
          cuda_case::kernels::launch_fp8_quantize_per_token(d_input, d_output, d_scales, tokens, dim);
        });
    cuda_case::PrintBenchmarkSummary(result);
    results.push_back(result);

    cuda_case::kernels::launch_fp8_dequantize_per_token(d_output, d_scales, d_dequant, tokens, dim);
    CUDA_CHECK_SYNC();

    std::vector<float> h_dequant(elems);
    std::vector<float> h_scales(tokens);
    CUDA_CHECK(cudaMemcpy(h_dequant.data(), d_dequant, elems * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_scales.data(), d_scales, tokens * sizeof(float), cudaMemcpyDeviceToHost));

    bool scale_ok = true;
    for (float s : h_scales) scale_ok = scale_ok && (s > 0.0f);
    std::cout << "scale positive check: " << (scale_ok ? "PASS" : "FAIL") << '\n';

    float rtol = 0.2f;
    float atol = 4.0f;
    bool ok = cuda_case::CheckClose(h_dequant.data(), h_input_f.data(), static_cast<int>(elems),
                                    rtol, atol, "fp8_quantize_roundtrip");

    std::cout << "\n========== Full Results (CSV) ==========" << '\n';
    std::cout << (emit_json ? cuda_case::BenchmarkResultsToJson(results)
                            : cuda_case::BenchmarkResultsToCsv(results));

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_scales));
    CUDA_CHECK(cudaFree(d_dequant));
    return (ok && scale_ok) ? 0 : 1;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
