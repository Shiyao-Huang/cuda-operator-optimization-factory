#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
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
constexpr int kTileK = 32;
constexpr int kMaxWarps = kBlockThreads / kWarpSize;

__device__ inline float warp_reduce_sum(float v) {
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffff, v, offset);
  }
  return v;
}

__device__ inline float block_reduce_sum(float v) {
  __shared__ float warp_sums[kMaxWarps];
  int lane = threadIdx.x & (kWarpSize - 1);
  int warp = threadIdx.x / kWarpSize;

  v = warp_reduce_sum(v);
  if (lane == 0) warp_sums[warp] = v;
  __syncthreads();

  float out = (lane < (blockDim.x + kWarpSize - 1) / kWarpSize) ? warp_sums[lane] : 0.0f;
  if (warp == 0) out = warp_reduce_sum(out);
  return out;
}

__global__ void flash_attention_tiled_kernel(const bf16_t* __restrict__ q,
                                             const bf16_t* __restrict__ k,
                                             const bf16_t* __restrict__ v,
                                             bf16_t* __restrict__ o,
                                             int batch,
                                             int heads,
                                             int seqlen_q,
                                             int seqlen_k,
                                             int head_dim,
                                             bool causal) {
  int q_index = blockIdx.x;
  int bh = blockIdx.y;
  int b = bh / heads;
  int h = bh % heads;

  if (b >= batch || h >= heads || q_index >= seqlen_q) return;

  const std::size_t q_head_offset = (static_cast<std::size_t>(b) * heads + h) * seqlen_q * head_dim;
  const std::size_t kv_head_offset = (static_cast<std::size_t>(b) * heads + h) * seqlen_k * head_dim;
  const bf16_t* q_ptr = q + q_head_offset + static_cast<std::size_t>(q_index) * head_dim;
  const bf16_t* k_ptr = k + kv_head_offset;
  const bf16_t* v_ptr = v + kv_head_offset;
  bf16_t* o_ptr = o + q_head_offset + static_cast<std::size_t>(q_index) * head_dim;

  extern __shared__ unsigned char shared_raw[];
  bf16_t* sk = reinterpret_cast<bf16_t*>(shared_raw);
  bf16_t* sv = sk + kTileK * head_dim;
  float* scores = reinterpret_cast<float*>(sv + kTileK * head_dim);
  float* weights = scores + kTileK;
  float* scalar = weights + kTileK;  // [m, l, scale_old, inv_l_new]

  float m_i = -std::numeric_limits<float>::infinity();
  float l_i = 0.0f;
  const float scale = rsqrtf(static_cast<float>(head_dim));

  for (int tile_start = 0; tile_start < seqlen_k; tile_start += kTileK) {
    int valid_k = (seqlen_k - tile_start < kTileK) ? (seqlen_k - tile_start) : kTileK;

    for (int idx = threadIdx.x; idx < valid_k * head_dim; idx += blockDim.x) {
      int token = idx / head_dim;
      int d = idx % head_dim;
      sk[idx] = k_ptr[static_cast<std::size_t>(tile_start + token) * head_dim + d];
      sv[idx] = v_ptr[static_cast<std::size_t>(tile_start + token) * head_dim + d];
    }
    __syncthreads();

    for (int token = 0; token < valid_k; ++token) {
      int kv_index = tile_start + token;
      float partial = 0.0f;
      if (!causal || kv_index <= q_index) {
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
          partial += __bfloat162float(q_ptr[d]) *
                     __bfloat162float(sk[token * head_dim + d]);
        }
        partial = block_reduce_sum(partial);
      }

      if (threadIdx.x == 0) {
        scores[token] = (!causal || kv_index <= q_index)
                            ? partial * scale
                            : -std::numeric_limits<float>::infinity();
      }
      __syncthreads();
    }

    if (threadIdx.x == 0) {
      float tile_max = -std::numeric_limits<float>::infinity();
      for (int token = 0; token < valid_k; ++token) {
        tile_max = fmaxf(tile_max, scores[token]);
      }

      float new_m = fmaxf(m_i, tile_max);
      float exp_old = (l_i > 0.0f) ? expf(m_i - new_m) : 0.0f;
      float tile_sum = 0.0f;
      for (int token = 0; token < valid_k; ++token) {
        float w = (scores[token] == -std::numeric_limits<float>::infinity()) ? 0.0f : expf(scores[token] - new_m);
        weights[token] = w;
        tile_sum += w;
      }

      float new_l = exp_old * l_i + tile_sum;
      float scale_old = (new_l > 0.0f) ? (exp_old * l_i / new_l) : 0.0f;
      float inv_l_new = (new_l > 0.0f) ? (1.0f / new_l) : 0.0f;

      scalar[0] = new_m;
      scalar[1] = new_l;
      scalar[2] = scale_old;
      scalar[3] = inv_l_new;

      m_i = new_m;
      l_i = new_l;
    }
    __syncthreads();

    float scale_old = scalar[2];
    float inv_l_new = scalar[3];
    float updated = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      float acc = (tile_start == 0) ? 0.0f : __bfloat162float(o_ptr[d]);
      if (tile_start != 0) acc *= scale_old;
      for (int token = 0; token < valid_k; ++token) {
        acc += weights[token] * inv_l_new *
               __bfloat162float(sv[token * head_dim + d]);
      }
      o_ptr[d] = __float2bfloat16_rn(acc);
      updated = acc;
    }
    (void)updated;
    __syncthreads();
  }
}

void launch_flash_attention_tiled(const bf16_t* q,
                                  const bf16_t* k,
                                  const bf16_t* v,
                                  bf16_t* o,
                                  int batch,
                                  int heads,
                                  int seqlen_q,
                                  int seqlen_k,
                                  int head_dim,
                                  bool causal,
                                  cudaStream_t stream = nullptr) {
  dim3 grid(seqlen_q, batch * heads);
  dim3 block(kBlockThreads);
  std::size_t shared_bytes = static_cast<std::size_t>(2 * kTileK * head_dim) * sizeof(bf16_t) +
                             static_cast<std::size_t>(2 * kTileK + 4) * sizeof(float);
  flash_attention_tiled_kernel<<<grid, block, shared_bytes, stream>>>(
      q, k, v, o, batch, heads, seqlen_q, seqlen_k, head_dim, causal);
}

std::vector<bf16_t> ToBf16(const std::vector<float>& input) {
  std::vector<bf16_t> output(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    output[i] = __float2bfloat16_rn(input[i]);
  }
  return output;
}

std::vector<float> ToFloat(const std::vector<bf16_t>& input) {
  std::vector<float> output(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    output[i] = __bfloat162float(input[i]);
  }
  return output;
}

}  // namespace
}  // namespace cuda_case::kernels

int main(int argc, char** argv) {
  try {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
      std::cout << "attention_kernel: skipped (no CUDA device)\n";
      return 0;
    }

    bool causal = false;
    bool emit_json = argc > 1 && std::strcmp(argv[1], "--json") == 0;

    constexpr int batch = 2;
    constexpr int heads = 4;
    constexpr int seqlen_q = 128;
    constexpr int seqlen_k = 128;
    constexpr int head_dim = 64;
    const std::size_t q_elems = static_cast<std::size_t>(batch) * heads * seqlen_q * head_dim;
    const std::size_t kv_elems = static_cast<std::size_t>(batch) * heads * seqlen_k * head_dim;

    std::vector<float> h_q_f(q_elems), h_k_f(kv_elems), h_v_f(kv_elems);
    cuda_case::reference::FillRandom(h_q_f.data(), static_cast<int>(q_elems), -1.0f, 1.0f, 7);
    cuda_case::reference::FillRandom(h_k_f.data(), static_cast<int>(kv_elems), -1.0f, 1.0f, 17);
    cuda_case::reference::FillRandom(h_v_f.data(), static_cast<int>(kv_elems), -1.0f, 1.0f, 27);

    std::vector<float> h_ref(q_elems, 0.0f);
    cuda_case::reference::AttentionFp32(h_q_f.data(), h_k_f.data(), h_v_f.data(), h_ref.data(),
                                        batch, heads, seqlen_q, seqlen_k, head_dim);

    auto h_q = cuda_case::kernels::ToBf16(h_q_f);
    auto h_k = cuda_case::kernels::ToBf16(h_k_f);
    auto h_v = cuda_case::kernels::ToBf16(h_v_f);
    std::vector<cuda_case::bf16_t> h_o(q_elems);

    cuda_case::bf16_t *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, q_elems * sizeof(cuda_case::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_k, kv_elems * sizeof(cuda_case::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_v, kv_elems * sizeof(cuda_case::bf16_t)));
    CUDA_CHECK(cudaMalloc(&d_o, q_elems * sizeof(cuda_case::bf16_t)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(cuda_case::bf16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_elems * sizeof(cuda_case::bf16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_elems * sizeof(cuda_case::bf16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_o, 0, q_elems * sizeof(cuda_case::bf16_t)));

    auto gpu = cuda_case::GetGpuInfo(0);
    cuda_case::PrintGpuInfo(gpu);
    double peak_tflops = cuda_case::GetPeakTflops(gpu);
    std::vector<cuda_case::KernelBenchmarkResult> results;

    cuda_case::KernelBenchmarkConfig config{"flash_attention_tiled", 5, 20};
    auto result = cuda_case::BenchmarkKernel(
        config,
        "b2_h4_q128_k128_d64",
        cuda_case::reference::AttentionFlops(batch, heads, seqlen_q, seqlen_k, head_dim),
        (q_elems + 2 * kv_elems + q_elems) * sizeof(cuda_case::bf16_t),
        peak_tflops,
        gpu.peak_bandwidth_gbs,
        [&]() {
          cuda_case::kernels::launch_flash_attention_tiled(
              d_q, d_k, d_v, d_o, batch, heads, seqlen_q, seqlen_k, head_dim, causal);
        });
    cuda_case::PrintBenchmarkSummary(result);
    results.push_back(result);

    CUDA_CHECK(cudaMemcpy(h_o.data(), d_o, q_elems * sizeof(cuda_case::bf16_t), cudaMemcpyDeviceToHost));
    auto h_o_f = cuda_case::kernels::ToFloat(h_o);

    float rtol = 0.1f;
    float atol = 0.005f;
    bool ok = cuda_case::CheckClose(h_o_f.data(), h_ref.data(), static_cast<int>(q_elems),
                                    rtol, atol, "flash_attention_tiled_vs_reference");

    std::cout << "\n========== Full Results (CSV) ==========" << '\n';
    std::cout << (emit_json ? cuda_case::BenchmarkResultsToJson(results)
                            : cuda_case::BenchmarkResultsToCsv(results));

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_o));

    return ok ? 0 : 1;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
