#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "cuda_utils/benchmark_reporter.h"
#include "cuda_utils/error_check.h"
#include "cuda_utils/gpu_info.h"
#include "cuda_utils/precision_check.h"
#include "cuda_utils/reference_kernels.h"

namespace {

__global__ void axpy_kernel(int n, float alpha, const float* x, float* y) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    y[idx] = alpha * x[idx] + y[idx];
  }
}

__global__ void simple_gemm_2x2_kernel(const float* A, const float* B, float* C) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    C[0] = A[0] * B[0] + A[1] * B[2];
    C[1] = A[0] * B[1] + A[1] * B[3];
    C[2] = A[2] * B[0] + A[3] * B[2];
    C[3] = A[2] * B[1] + A[3] * B[3];
  }
}

const char* TestPass(bool condition, const char* name) {
  if (condition) {
    std::cout << "  [PASS] " << name << "\n";
    return "PASS";
  } else {
    std::cout << "  [FAIL] " << name << "\n";
    return "FAIL";
  }
}

}  // namespace

int main() {
  try {
    int device_count = 0;
    cudaError_t status = cudaGetDeviceCount(&device_count);
    if (status != cudaSuccess || device_count == 0) {
      std::cout << "test_framework_sanity: skipped (no CUDA device)\n";
      return 0;
    }

    int passed = 0;
    int total = 0;

    std::cout << "=== Framework Sanity Tests ===\n\n";

    // --- Test 1: GpuTimer ---
    {
      std::cout << "[GpuTimer]\n";
      cuda_case::GpuTimer timer;

      float* d_dummy = nullptr;
      CUDA_CHECK(cudaMalloc(&d_dummy, sizeof(float)));

      timer.Start();
      cuda_case::GpuTimer timer2;
      for (int i = 0; i < 100; ++i) {
        axpy_kernel<<<1, 1>>>(1, 1.0f, d_dummy, d_dummy);
      }
      float elapsed = timer.Stop();

      total++;
      passed += (TestPass(elapsed > 0.0f, "timer returns positive elapsed") == "PASS" ? 1 : 0);

      CUDA_CHECK(cudaFree(d_dummy));
      std::cout << "\n";
    }

    // --- Test 2: PrecisionCheck ---
    {
      std::cout << "[PrecisionCheck]\n";

      std::vector<float> a = {1.0f, 2.0f, 3.0f, 4.0f};
      std::vector<float> b = {1.0f, 2.0f, 3.0f, 4.0f};

      total++;
      passed += (TestPass(cuda_case::CheckClose(a.data(), b.data(), 4, 1e-5f, 1e-8f),
                           "identical arrays pass") == "PASS" ? 1 : 0);

      b[2] = 3.0001f;
      total++;
      passed += (TestPass(cuda_case::CheckClose(a.data(), b.data(), 4, 1e-3f, 1e-3f),
                           "small tolerance check") == "PASS" ? 1 : 0);

      auto stats = cuda_case::ComputeErrorStats(a.data(), b.data(), 4, 1e-3f, 1e-3f);
      total++;
      passed += (TestPass(stats.max_abs_error > 0.0f,
                           "error stats detects difference") == "PASS" ? 1 : 0);

      std::cout << "\n";
    }

    // --- Test 3: CPU Reference GEMM ---
    {
      std::cout << "[Reference GEMM]\n";

      std::vector<float> A = {1, 2, 3, 4};
      std::vector<float> B = {5, 6, 7, 8};
      std::vector<float> C(4, 0.0f);

      cuda_case::reference::GemmFp32(2, 2, 2, A.data(), B.data(), C.data());

      // [1 2] * [5 6] = [19 22]
      // [3 4]   [7 8]   [43 50]
      std::vector<float> expected = {19, 22, 43, 50};
      total++;
      passed += (TestPass(cuda_case::CheckClose(C.data(), expected.data(), 4, 1e-5f, 1e-8f),
                           "2x2 GEMM correct") == "PASS" ? 1 : 0);

      double flops = cuda_case::reference::GemmFlops(2, 2, 2);
      total++;
      passed += (TestPass(flops == 16.0, "GemmFlops returns 2*M*N*K = 16") == "PASS" ? 1 : 0);

      std::cout << "\n";
    }

    // --- Test 4: CPU Reference Softmax ---
    {
      std::cout << "[Reference Softmax]\n";

      std::vector<float> input = {1.0f, 2.0f, 3.0f};
      std::vector<float> output(3);

      cuda_case::reference::SoftmaxFp32(input.data(), output.data(), 1, 3);

      float sum = output[0] + output[1] + output[2];
      total++;
      passed += (TestPass(std::fabs(sum - 1.0f) < 1e-5f,
                           "softmax sums to 1.0") == "PASS" ? 1 : 0);

      total++;
      passed += (TestPass(output[2] > output[1] && output[1] > output[0],
                           "softmax preserves ordering") == "PASS" ? 1 : 0);

      std::cout << "\n";
    }

    // --- Test 5: CPU Reference FP8 Quantize/Dequantize ---
    {
      std::cout << "[Reference FP8 Quantize]\n";

      std::vector<float> input = {1.0f, -2.0f, 0.5f, -0.5f, 0.0f};
      std::vector<uint8_t> quantized(5);
      std::vector<float> scales(1);
      std::vector<float> dequantized(5);

      cuda_case::reference::Fp8QuantizePerToken(input.data(), quantized.data(),
                                                scales.data(), 1, 5);
      cuda_case::reference::Fp8Dequantize(quantized.data(), scales.data(),
                                          dequantized.data(), 1, 5);

      total++;
      passed += (TestPass(scales[0] > 0.0f, "scale is positive") == "PASS" ? 1 : 0);

      float rel_err = std::fabs(dequantized[0] - input[0]) / std::fabs(input[0]);
      total++;
      passed += (TestPass(rel_err < 0.15f, "round-trip error < 15%") == "PASS" ? 1 : 0);

      std::cout << "\n";
    }

    // --- Test 6: GPU Reference (axpy correctness) ---
    {
      std::cout << "[GPU Correctness: axpy]\n";

      constexpr int N = 256;
      std::vector<float> h_x(N), h_y(N), h_result(N);
      for (int i = 0; i < N; ++i) {
        h_x[i] = static_cast<float>(i);
        h_y[i] = static_cast<float>(i * 2);
      }

      float *d_x = nullptr, *d_y = nullptr;
      CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_y, N * sizeof(float)));
      CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_y, h_y.data(), N * sizeof(float), cudaMemcpyHostToDevice));

      axpy_kernel<<<1, N>>>(N, 3.0f, d_x, d_y);
      GPU_ERROR_CHECK();
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(h_result.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));

      std::vector<float> expected(N);
      for (int i = 0; i < N; ++i) {
        expected[i] = 3.0f * h_x[i] + 2.0f * static_cast<float>(i);
      }

      total++;
      passed += (TestPass(cuda_case::CheckClose(h_result.data(), expected.data(),
                                                 N, 1e-5f, 1e-8f),
                           "axpy 3*x + 2*i matches CPU") == "PASS" ? 1 : 0);

      CUDA_CHECK(cudaFree(d_x));
      CUDA_CHECK(cudaFree(d_y));
      std::cout << "\n";
    }

    // --- Test 7: GPU Info ---
    {
      std::cout << "[GpuInfo]\n";

      auto info = cuda_case::GetGpuInfo(0);
      total++;
      passed += (TestPass(!info.name.empty(), "GPU name not empty") == "PASS" ? 1 : 0);

      total++;
      passed += (TestPass(info.sm_count > 0, "SM count > 0") == "PASS" ? 1 : 0);

      total++;
      passed += (TestPass(info.peak_bandwidth_gbs > 0.0, "bandwidth estimate > 0") == "PASS" ? 1 : 0);

      cuda_case::PrintGpuInfo(info);
      std::cout << "\n";
    }

    // --- Summary ---
    std::cout << "=== Results: " << passed << "/" << total << " passed ===\n";
    return (passed == total) ? 0 : 1;

  } catch (const std::exception& ex) {
    std::cerr << "EXCEPTION: " << ex.what() << '\n';
    return 1;
  }
}
