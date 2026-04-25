#pragma once

#include <cuda_runtime.h>

namespace cuda_case {
namespace kernels {

// Basic 2D tiling: one output element per thread
template <int TM, int TN, int TK>
__global__ void gemm_tiled_2d_kernel(int M, int N, int K, const float* __restrict__ A,
                                     const float* __restrict__ B, float* __restrict__ C) {
  __shared__ float sA[TM][TK];
  __shared__ float sB[TK][TN];

  int row = blockIdx.y * TM + threadIdx.y;
  int col = blockIdx.x * TN + threadIdx.x;

  float sum = 0.0f;

  for (int k_tile = 0; k_tile < K; k_tile += TK) {
    if (row < M && (k_tile + threadIdx.x) < K) {
      sA[threadIdx.y][threadIdx.x] = A[row * K + k_tile + threadIdx.x];
    } else {
      sA[threadIdx.y][threadIdx.x] = 0.0f;
    }

    if ((k_tile + threadIdx.y) < K && col < N) {
      sB[threadIdx.y][threadIdx.x] = B[(k_tile + threadIdx.y) * N + col];
    } else {
      sB[threadIdx.y][threadIdx.x] = 0.0f;
    }

    __syncthreads();

    #pragma unroll
    for (int k = 0; k < TK; ++k) {
      sum += sA[threadIdx.y][k] * sB[k][threadIdx.x];
    }

    __syncthreads();
  }

  if (row < M && col < N) {
    C[row * N + col] = sum;
  }
}

// Register-tiled GEMM: each thread computes TM_OUT x TN_OUT output block
// Block size: (TILE_N / TN_OUT, TILE_M / TM_OUT)
// Shared memory: sA[TILE_M][BK], sB[BK][TILE_N]
template <int TILE_M, int TILE_N, int BK, int TM_OUT, int TN_OUT>
__global__ void __launch_bounds__(256)
gemm_register_tiled_kernel(int M, int N, int K,
                           const float* __restrict__ A,
                           const float* __restrict__ B,
                           float* __restrict__ C) {
  static_assert(TILE_M % TM_OUT == 0, "TILE_M must be divisible by TM_OUT");
  static_assert(TILE_N % TN_OUT == 0, "TILE_N must be divisible by TN_OUT");

  __shared__ float sA[TILE_M][BK];
  __shared__ float sB[BK][TILE_N];

  constexpr int BLOCK_M = TILE_M / TM_OUT;
  constexpr int BLOCK_N = TILE_N / TN_OUT;
  static_assert(BLOCK_M * BLOCK_N <= 1024, "Too many threads");

  int ty = threadIdx.y;  // 0..BLOCK_M-1
  int tx = threadIdx.x;  // 0..BLOCK_N-1
  int tid = ty * BLOCK_N + tx;

  int block_row = blockIdx.y * TILE_M;
  int block_col = blockIdx.x * TILE_N;

  // Register accumulators
  float accum[TM_OUT][TN_OUT] = {};

  for (int k_tile = 0; k_tile < K; k_tile += BK) {
    // Cooperative loading of sA: TILE_M * BK elements
    // Each thread loads multiple elements if needed
    constexpr int sA_total = TILE_M * BK;
    constexpr int num_threads = BLOCK_M * BLOCK_N;
    constexpr int loads_per_thread_a = (sA_total + num_threads - 1) / num_threads;

    #pragma unroll
    for (int i = 0; i < loads_per_thread_a; ++i) {
      int idx = tid + i * num_threads;
      if (idx < sA_total) {
        int r = idx / BK;
        int c = idx % BK;
        int gr = block_row + r;
        int gc = k_tile + c;
        sA[r][c] = (gr < M && gc < K) ? A[gr * K + gc] : 0.0f;
      }
    }

    // Cooperative loading of sB: BK * TILE_N elements
    constexpr int sB_total = BK * TILE_N;
    constexpr int loads_per_thread_b = (sB_total + num_threads - 1) / num_threads;

    #pragma unroll
    for (int i = 0; i < loads_per_thread_b; ++i) {
      int idx = tid + i * num_threads;
      if (idx < sB_total) {
        int r = idx / TILE_N;
        int c = idx % TILE_N;
        int gr = k_tile + r;
        int gc = block_col + c;
        sB[r][c] = (gr < K && gc < N) ? B[gr * N + gc] : 0.0f;
      }
    }

    __syncthreads();

    // Compute: each thread does TM_OUT x TN_OUT outputs
    #pragma unroll
    for (int k = 0; k < BK; ++k) {
      #pragma unroll
      for (int mi = 0; mi < TM_OUT; ++mi) {
        float a_val = sA[ty * TM_OUT + mi][k];
        #pragma unroll
        for (int ni = 0; ni < TN_OUT; ++ni) {
          accum[mi][ni] += a_val * sB[k][tx * TN_OUT + ni];
        }
      }
    }

    __syncthreads();
  }

  // Write results
  #pragma unroll
  for (int mi = 0; mi < TM_OUT; ++mi) {
    int row = block_row + ty * TM_OUT + mi;
    if (row < M) {
      #pragma unroll
      for (int ni = 0; ni < TN_OUT; ++ni) {
        int col = block_col + tx * TN_OUT + ni;
        if (col < N) {
          C[row * N + col] = accum[mi][ni];
        }
      }
    }
  }
}

}  // namespace kernels
}  // namespace cuda_case
