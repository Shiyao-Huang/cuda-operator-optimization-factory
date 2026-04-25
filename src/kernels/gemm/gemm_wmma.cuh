#pragma once

#include <cuda_runtime.h>
#include <mma.h>

namespace cuda_case {
namespace kernels {

// WMMA BF16 GEMM using nvcuda::wmma Tensor Cores
// Each warp computes a grid of 16x16x16 MMA operations
// Block of warps cooperates on shared memory loading and output writing
//
// Template params:
//   TILE_M, TILE_N: Output tile per block (must be multiples of 16)
//   BK: K-dimension tile size (must be 16 for WMMA)
//   WARPS_M, WARPS_N: Warp grid dimensions within block
//   Total threads = WARPS_M * WARPS_N * 32
//
// A: M x K (row-major, BF16)
// B: K x N (row-major, BF16)
// C: M x N (row-major, FP32 output)
template <int TILE_M, int TILE_N, int BK, int WARPS_M, int WARPS_N>
__global__ void __launch_bounds__(WARPS_M* WARPS_N* 32)
gemm_wmma_bf16_kernel(int M, int N, int K,
                      const __nv_bfloat16* __restrict__ A,
                      const __nv_bfloat16* __restrict__ B,
                      float* __restrict__ C) {
  static_assert(TILE_M % 16 == 0, "TILE_M must be multiple of 16");
  static_assert(TILE_N % 16 == 0, "TILE_N must be multiple of 16");
  static_assert(BK == 16, "BK must be 16 for WMMA");

  using namespace nvcuda::wmma;

  constexpr int WARP_SIZE = 32;
  constexpr int NUM_WARPS = WARPS_M * WARPS_N;
  constexpr int BLOCK_SIZE = NUM_WARPS * WARP_SIZE;

  // Shared memory for A and B tiles (BF16 for Tensor Core)
  __shared__ __nv_bfloat16 sA[TILE_M][BK];
  __shared__ __nv_bfloat16 sB[BK][TILE_N];
  // Shared memory for output staging (FP32)
  __shared__ float sC[TILE_M][TILE_N];

  // Warp assignment
  int warp_id = threadIdx.x / WARP_SIZE;

  // This warp's position within the block tile
  int warp_row = (warp_id / WARPS_N) * (TILE_M / WARPS_M);
  int warp_col = (warp_id % WARPS_N) * (TILE_N / WARPS_N);

  // Global block position
  int block_row = blockIdx.y * TILE_M;
  int block_col = blockIdx.x * TILE_N;

  // Each warp covers (TILE_M/WARPS_M) x (TILE_N/WARPS_N) output
  // subdivided into 16x16 fragments
  constexpr int FRAGS_M = (TILE_M / WARPS_M) / 16;
  constexpr int FRAGS_N = (TILE_N / WARPS_N) / 16;

  // FP32 accumulator fragments
  fragment<accumulator, 16, 16, 16, float> acc[FRAGS_M][FRAGS_N];
  #pragma unroll
  for (int fm = 0; fm < FRAGS_M; ++fm)
    #pragma unroll
    for (int fn = 0; fn < FRAGS_N; ++fn)
      fill_fragment(acc[fm][fn], 0.0f);

  // Input fragments
  fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> frag_a[FRAGS_M];
  fragment<matrix_b, 16, 16, 16, __nv_bfloat16, row_major> frag_b[FRAGS_N];

  // Cooperative loading params
  constexpr int sA_elems = TILE_M * BK;
  constexpr int sB_elems = BK * TILE_N;
  constexpr int loads_a = (sA_elems + BLOCK_SIZE - 1) / BLOCK_SIZE;
  constexpr int loads_b = (sB_elems + BLOCK_SIZE - 1) / BLOCK_SIZE;

  // Main loop over K tiles
  for (int k_tile = 0; k_tile < K; k_tile += BK) {
    // Load sA cooperatively
    #pragma unroll
    for (int i = 0; i < loads_a; ++i) {
      int idx = threadIdx.x + i * BLOCK_SIZE;
      if (idx < sA_elems) {
        int r = idx / BK;
        int c = idx % BK;
        int gr = block_row + r;
        int gc = k_tile + c;
        sA[r][c] = (gr < M && gc < K) ? A[gr * K + gc] : __float2bfloat16_rn(0.0f);
      }
    }
    // Load sB cooperatively
    #pragma unroll
    for (int i = 0; i < loads_b; ++i) {
      int idx = threadIdx.x + i * BLOCK_SIZE;
      if (idx < sB_elems) {
        int r = idx / TILE_N;
        int c = idx % TILE_N;
        int gr = k_tile + r;
        int gc = block_col + c;
        sB[r][c] = (gr < K && gc < N) ? B[gr * N + gc] : __float2bfloat16_rn(0.0f);
      }
    }
    __syncthreads();

    // Load fragments from shared memory and compute
    #pragma unroll
    for (int fm = 0; fm < FRAGS_M; ++fm)
      load_matrix_sync(frag_a[fm], &sA[warp_row + fm * 16][0], BK);

    #pragma unroll
    for (int fn = 0; fn < FRAGS_N; ++fn)
      load_matrix_sync(frag_b[fn], &sB[0][warp_col + fn * 16], TILE_N);

    #pragma unroll
    for (int fm = 0; fm < FRAGS_M; ++fm)
      #pragma unroll
      for (int fn = 0; fn < FRAGS_N; ++fn)
        mma_sync(acc[fm][fn], frag_a[fm], frag_b[fn], acc[fm][fn]);

    __syncthreads();
  }

  // Store accumulators to shared memory sC
  #pragma unroll
  for (int fm = 0; fm < FRAGS_M; ++fm)
    #pragma unroll
    for (int fn = 0; fn < FRAGS_N; ++fn)
      store_matrix_sync(&sC[warp_row + fm * 16][warp_col + fn * 16],
                        acc[fm][fn], TILE_N, mem_row_major);

  __syncthreads();

  // Cooperative write from sC to global C
  constexpr int total_out = TILE_M * TILE_N;
  constexpr int out_per_thread = (total_out + BLOCK_SIZE - 1) / BLOCK_SIZE;
  #pragma unroll
  for (int i = 0; i < out_per_thread; ++i) {
    int idx = threadIdx.x + i * BLOCK_SIZE;
    if (idx < total_out) {
      int r = idx / TILE_N;
      int c = idx % TILE_N;
      int gr = block_row + r;
      int gc = block_col + c;
      if (gr < M && gc < N)
        C[gr * N + gc] = sC[r][c];
    }
  }
}

}  // namespace kernels
}  // namespace cuda_case
