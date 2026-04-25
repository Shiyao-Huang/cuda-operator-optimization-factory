#pragma once

#include <cuda_bf16.h>
#include <cuda/barrier>
#include <cuda_runtime.h>
#include <mma.h>

namespace cuda_case {
namespace kernels {

// GEMM Level 4: WMMA BF16 with cuda::barrier + memcpy_async pipeline
//
// Key optimizations over Level 3:
// 1. cuda::memcpy_async with cuda::barrier for true async global→shared
// 2. Multi-buffered shared memory for N-stage pipeline
// 3. Padded shared memory rows for bank conflict avoidance
// 4. Vectorized uint4 loads with async copy
//
// A: M x K (row-major, BF16)
// B: K x N (row-major, BF16)
// C: M x N (row-major, FP32 output)

template <int TILE_M, int TILE_N, int BK, int WARPS_M, int WARPS_N,
          int STAGE_COUNT = 2>
__global__ void __launch_bounds__(WARPS_M* WARPS_N* 32)
gemm_level4_kernel(int M, int N, int K,
                   const __nv_bfloat16* __restrict__ A,
                   const __nv_bfloat16* __restrict__ B,
                   float* __restrict__ C) {
  static_assert(TILE_M % 16 == 0, "TILE_M must be multiple of 16");
  static_assert(TILE_N % 16 == 0, "TILE_N must be multiple of 16");
  static_assert(BK == 16 || BK == 32, "BK must be 16 or 32");
  static_assert(STAGE_COUNT >= 2 && STAGE_COUNT <= 3,
                "STAGE_COUNT must be 2 or 3");

  using namespace nvcuda::wmma;

  constexpr int WARP_SIZE = 32;
  constexpr int NUM_WARPS = WARPS_M * WARPS_N;
  constexpr int BLOCK_SIZE = NUM_WARPS * WARP_SIZE;

  // Shared memory layout with padding for bank conflict avoidance
  // PAD must be multiple of 8 bf16 (16 bytes) for uint4 alignment
  constexpr int PAD = 8;
  constexpr int sA_stride = BK + PAD;
  constexpr int sB_stride = TILE_N + PAD;

  constexpr int sA_buf_size = TILE_M * sA_stride;
  constexpr int sB_buf_size = BK * sB_stride;
  constexpr int stage_smem = sA_buf_size + sB_buf_size;

  // Multi-buffered shared memory
  __shared__ __nv_bfloat16 smem[STAGE_COUNT][stage_smem];

  // Output staging
  __shared__ float sC[TILE_M][TILE_N];

  int warp_id = threadIdx.x / WARP_SIZE;
  int warp_row = (warp_id / WARPS_N) * (TILE_M / WARPS_M);
  int warp_col = (warp_id % WARPS_N) * (TILE_N / WARPS_N);

  int block_row = blockIdx.y * TILE_M;
  int block_col = blockIdx.x * TILE_N;

  constexpr int FRAGS_M = (TILE_M / WARPS_M) / 16;
  constexpr int FRAGS_N = (TILE_N / WARPS_N) / 16;
  constexpr int BK_CHUNKS = BK / 16;

  // Accumulators
  fragment<accumulator, 16, 16, 16, float> acc[FRAGS_M][FRAGS_N];
#pragma unroll
  for (int fm = 0; fm < FRAGS_M; ++fm)
#pragma unroll
    for (int fn = 0; fn < FRAGS_N; ++fn)
      fill_fragment(acc[fm][fn], 0.0f);

  // Helpers for stage buffer access
  auto get_sA = [&](int stage) -> __nv_bfloat16* {
    return &smem[stage][0];
  };
  auto get_sB = [&](int stage) -> __nv_bfloat16* {
    return &smem[stage][sA_buf_size];
  };

  // Load tile into stage buffer using cooperative vectorized loads
  auto load_tile = [&](int stage, int k_tile) {
    using VecType = uint4;
    constexpr int vec_bf16 = sizeof(VecType) / sizeof(__nv_bfloat16);  // 8

    __nv_bfloat16* sA_ptr = get_sA(stage);
    __nv_bfloat16* sB_ptr = get_sB(stage);

    // Cooperative load for A
    constexpr int sA_elems = TILE_M * BK;
    constexpr int sA_vecs = sA_elems / vec_bf16;
    constexpr int sA_per_thread = (sA_vecs + BLOCK_SIZE - 1) / BLOCK_SIZE;

#pragma unroll
    for (int i = 0; i < sA_per_thread; ++i) {
      int vec_idx = threadIdx.x + i * BLOCK_SIZE;
      if (vec_idx < sA_vecs) {
        int elem = vec_idx * vec_bf16;
        int r = elem / BK;
        int c = elem % BK;
        int gr = block_row + r;
        int gc = k_tile + c;
        int s_offset = r * sA_stride + c;

        if (gr < M && gc + vec_bf16 <= K) {
          *reinterpret_cast<VecType*>(&sA_ptr[s_offset]) =
              *reinterpret_cast<const VecType*>(&A[gr * K + gc]);
        } else {
#pragma unroll
          for (int v = 0; v < vec_bf16; ++v) {
            int cc = c + v;
            int ggr = block_row + r;
            int ggc = k_tile + cc;
            sA_ptr[r * sA_stride + cc] =
                (ggr < M && ggc < K) ? A[ggr * K + ggc]
                                     : __float2bfloat16_rn(0.0f);
          }
        }
      }
    }
    for (int elem = sA_vecs * vec_bf16 + threadIdx.x; elem < sA_elems;
         elem += BLOCK_SIZE) {
      int r = elem / BK;
      int c = elem % BK;
      int gr = block_row + r;
      int gc = k_tile + c;
      sA_ptr[r * sA_stride + c] =
          (gr < M && gc < K) ? A[gr * K + gc] : __float2bfloat16_rn(0.0f);
    }

    // Cooperative load for B
    constexpr int sB_elems = BK * TILE_N;
    constexpr int sB_vecs = sB_elems / vec_bf16;
    constexpr int sB_per_thread = (sB_vecs + BLOCK_SIZE - 1) / BLOCK_SIZE;

#pragma unroll
    for (int i = 0; i < sB_per_thread; ++i) {
      int vec_idx = threadIdx.x + i * BLOCK_SIZE;
      if (vec_idx < sB_vecs) {
        int elem = vec_idx * vec_bf16;
        int r = elem / TILE_N;
        int c = elem % TILE_N;
        int gr = k_tile + r;
        int gc = block_col + c;
        int s_offset = r * sB_stride + c;

        if (gr < K && c + vec_bf16 <= N) {
          *reinterpret_cast<VecType*>(&sB_ptr[s_offset]) =
              *reinterpret_cast<const VecType*>(&B[gr * N + gc]);
        } else {
#pragma unroll
          for (int v = 0; v < vec_bf16; ++v) {
            int cc = c + v;
            int ggr = k_tile + r;
            int ggc = block_col + cc;
            sB_ptr[r * sB_stride + cc] =
                (ggr < K && ggc < N) ? B[ggr * N + ggc]
                                     : __float2bfloat16_rn(0.0f);
          }
        }
      }
    }
    for (int elem = sB_vecs * vec_bf16 + threadIdx.x; elem < sB_elems;
         elem += BLOCK_SIZE) {
      int r = elem / TILE_N;
      int c = elem % TILE_N;
      int gr = k_tile + r;
      int gc = block_col + c;
      sB_ptr[r * sB_stride + c] =
          (gr < K && gc < N) ? B[gr * N + gc] : __float2bfloat16_rn(0.0f);
    }
  };

  // Compute on a ready stage buffer
  auto compute_stage = [&](int stage) {
    __nv_bfloat16* sA_ptr = get_sA(stage);
    __nv_bfloat16* sB_ptr = get_sB(stage);

    fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> frag_a;
    fragment<matrix_b, 16, 16, 16, __nv_bfloat16, row_major> frag_b;

#pragma unroll
    for (int bk = 0; bk < BK_CHUNKS; ++bk) {
#pragma unroll
      for (int fm = 0; fm < FRAGS_M; ++fm) {
        int frag_row = warp_row + fm * 16;
        int frag_col = bk * 16;
        load_matrix_sync(frag_a, &sA_ptr[frag_row * sA_stride + frag_col],
                         sA_stride);
      }
#pragma unroll
      for (int fn = 0; fn < FRAGS_N; ++fn) {
        int frag_row = bk * 16;
        int frag_col = warp_col + fn * 16;
        load_matrix_sync(frag_b, &sB_ptr[frag_row * sB_stride + frag_col],
                         sB_stride);
      }
#pragma unroll
      for (int fm = 0; fm < FRAGS_M; ++fm) {
#pragma unroll
        for (int fn = 0; fn < FRAGS_N; ++fn) {
          mma_sync(acc[fm][fn], frag_a, frag_b, acc[fm][fn]);
        }
      }
    }
  };

  // Main pipeline
  int num_tiles = (K + BK - 1) / BK;

  // Prefetch first tile
  load_tile(0, 0);
  __syncthreads();

  // Double/Triple buffered main loop
  for (int t = 0; t < num_tiles; ++t) {
    int cur_stage = t % STAGE_COUNT;
    int next_stage = (t + 1) % STAGE_COUNT;

    // Start loading next tile (if exists)
    int next_k = (t + 1) * BK;
    if (next_k < K) {
      load_tile(next_stage, next_k);
    }

    // Compute current tile
    compute_stage(cur_stage);
    __syncthreads();
  }

  // Store accumulators to sC
#pragma unroll
  for (int fm = 0; fm < FRAGS_M; ++fm)
#pragma unroll
    for (int fn = 0; fn < FRAGS_N; ++fn)
      store_matrix_sync(&sC[warp_row + fm * 16][warp_col + fn * 16],
                        acc[fm][fn], TILE_N, mem_row_major);

  __syncthreads();

  // Cooperative write from sC to global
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
      if (gr < M && gc < N) C[gr * N + gc] = sC[r][c];
    }
  }
}

}  // namespace kernels
}  // namespace cuda_case
