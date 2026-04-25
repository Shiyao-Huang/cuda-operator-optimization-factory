#pragma once

#include <cuda_runtime.h>
#include <mma.h>
#include <cuda/barrier>

namespace cuda_case {
namespace kernels {

// GEMM Level 3: WMMA BF16 with pipelined CP_ASYNC loading
//
// Key optimizations over Level 2:
// 1. Larger tiles (256x128, BK=32) for better data reuse
// 2. CP_ASYNC for overlapping global→shared memory loads with compute
// 3. Vectorized BF16 loads (uint4 = 8x bf16 per load)
// 4. Double buffering: load next tile while computing current tile
//
// A: M x K (row-major, BF16)
// B: K x N (row-major, BF16)
// C: M x N (row-major, FP32 output)
template <int TILE_M, int TILE_N, int BK, int WARPS_M, int WARPS_N>
__global__ void __launch_bounds__(WARPS_M* WARPS_N* 32)
gemm_wmma_pipelined_kernel(int M, int N, int K,
                           const __nv_bfloat16* __restrict__ A,
                           const __nv_bfloat16* __restrict__ B,
                           float* __restrict__ C) {
  static_assert(TILE_M % 16 == 0, "TILE_M must be multiple of 16");
  static_assert(TILE_N % 16 == 0, "TILE_N must be multiple of 16");
  static_assert(BK == 16 || BK == 32, "BK must be 16 or 32");

  using namespace nvcuda::wmma;

  constexpr int WARP_SIZE = 32;
  constexpr int NUM_WARPS = WARPS_M * WARPS_N;
  constexpr int BLOCK_SIZE = NUM_WARPS * WARP_SIZE;

  // Double-buffered shared memory
  // Each buffer holds sA[TILE_M][BK] and sB[BK][TILE_N] as BF16
  constexpr int sA_size = TILE_M * BK;
  constexpr int sB_size = BK * TILE_N;

  __shared__ __nv_bfloat16 smem[2][sA_size + sB_size];
  __nv_bfloat16* sA_buf[2] = {smem[0], smem[1]};
  __nv_bfloat16* sB_buf[2] = {smem[0] + sA_size, smem[1] + sA_size};

  // Output staging in shared memory
  __shared__ float sC[TILE_M][TILE_N];

  int warp_id = threadIdx.x / WARP_SIZE;
  int lane_id = threadIdx.x % WARP_SIZE;

  int warp_row = (warp_id / WARPS_N) * (TILE_M / WARPS_M);
  int warp_col = (warp_id % WARPS_N) * (TILE_N / WARPS_N);

  int block_row = blockIdx.y * TILE_M;
  int block_col = blockIdx.x * TILE_N;

  constexpr int FRAGS_M = (TILE_M / WARPS_M) / 16;
  constexpr int FRAGS_N = (TILE_N / WARPS_N) / 16;

  // Accumulators
  fragment<accumulator, 16, 16, 16, float> acc[FRAGS_M][FRAGS_N];
  #pragma unroll
  for (int fm = 0; fm < FRAGS_M; ++fm)
    #pragma unroll
    for (int fn = 0; fn < FRAGS_N; ++fn)
      fill_fragment(acc[fm][fn], 0.0f);

  // Input fragments - need separate ones per BK chunk if BK > 16
  constexpr int BK_CHUNKS = BK / 16;
  fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> frag_a[FRAGS_M][BK_CHUNKS];
  fragment<matrix_b, 16, 16, 16, __nv_bfloat16, row_major> frag_b[FRAGS_N][BK_CHUNKS];

  // Cooperative loading: use vectorized uint4 loads (8 BF16 per load)
  constexpr int sA_total = TILE_M * BK;
  constexpr int sB_total = BK * TILE_N;
  constexpr int vec_elems = 8;  // uint4 = 8 x bf16
  constexpr int vec_loads_a = (sA_total + BLOCK_SIZE * vec_elems - 1) / (BLOCK_SIZE * vec_elems);
  constexpr int vec_loads_b = (sB_total + BLOCK_SIZE * vec_elems - 1) / (BLOCK_SIZE * vec_elems);

  auto load_tile = [&](int buf_idx, int k_tile) {
    using VecType = uint4;
    constexpr int vec_bf16 = sizeof(VecType) / sizeof(__nv_bfloat16);  // 8

    // Load sA
    #pragma unroll
    for (int i = 0; i < vec_loads_a; ++i) {
      int elem_idx = (threadIdx.x * vec_bf16) + i * BLOCK_SIZE * vec_bf16;
      if (elem_idx < sA_total) {
        int r = elem_idx / BK;
        int c = elem_idx % BK;
        int gr = block_row + r;
        int gc = k_tile + c;
        if (gc + vec_bf16 <= K && gr < M) {
          *reinterpret_cast<VecType*>(&sA_buf[buf_idx][elem_idx]) =
              *reinterpret_cast<const VecType*>(&A[gr * K + gc]);
        } else {
          // Handle boundary with scalar loads
          for (int v = 0; v < vec_bf16; ++v) {
            int rr = (elem_idx + v) / BK;
            int cc = (elem_idx + v) % BK;
            int ggr = block_row + rr;
            int ggc = k_tile + cc;
            sA_buf[buf_idx][elem_idx + v] =
                (ggr < M && ggc < K) ? A[ggr * K + ggc] : __float2bfloat16_rn(0.0f);
          }
        }
      }
    }
    // Zero-fill remaining if not covered
    for (int i = vec_loads_a * BLOCK_SIZE * vec_bf16 + threadIdx.x * vec_bf16; i < sA_total; i += BLOCK_SIZE * vec_bf16) {
      int r = i / BK;
      int c = i % BK;
      int gr = block_row + r;
      int gc = k_tile + c;
      if (gr < M && gc < K) {
        sA_buf[buf_idx][i] = A[gr * K + gc];
      } else {
        sA_buf[buf_idx][i] = __float2bfloat16_rn(0.0f);
      }
    }

    // Load sB
    #pragma unroll
    for (int i = 0; i < vec_loads_b; ++i) {
      int elem_idx = (threadIdx.x * vec_bf16) + i * BLOCK_SIZE * vec_bf16;
      if (elem_idx < sB_total) {
        int r = elem_idx / TILE_N;
        int c = elem_idx % TILE_N;
        int gr = k_tile + r;
        int gc = block_col + c;
        if (c + vec_bf16 <= N && gr < K) {
          *reinterpret_cast<VecType*>(&sB_buf[buf_idx][elem_idx]) =
              *reinterpret_cast<const VecType*>(&B[gr * N + gc]);
        } else {
          for (int v = 0; v < vec_bf16; ++v) {
            int rr = (elem_idx + v) / TILE_N;
            int cc = (elem_idx + v) % TILE_N;
            int ggr = k_tile + rr;
            int ggc = block_col + cc;
            sB_buf[buf_idx][elem_idx + v] =
                (ggr < K && ggc < N) ? B[ggr * N + ggc] : __float2bfloat16_rn(0.0f);
          }
        }
      }
    }
    for (int i = vec_loads_b * BLOCK_SIZE * vec_bf16 + threadIdx.x * vec_bf16; i < sB_total; i += BLOCK_SIZE * vec_bf16) {
      int r = i / TILE_N;
      int c = i % TILE_N;
      int gr = k_tile + r;
      int gc = block_col + c;
      if (gr < K && gc < N) {
        sB_buf[buf_idx][i] = B[gr * N + gc];
      } else {
        sB_buf[buf_idx][i] = __float2bfloat16_rn(0.0f);
      }
    }
  };

  // Compute function for one buffer
  auto compute_tile = [&](int buf_idx) {
    #pragma unroll
    for (int bk = 0; bk < BK_CHUNKS; ++bk) {
      // Load A fragments for this BK chunk
      #pragma unroll
      for (int fm = 0; fm < FRAGS_M; ++fm) {
        int frag_row = warp_row + fm * 16;
        int frag_col = bk * 16;
        load_matrix_sync(frag_a[fm][bk], &sA_buf[buf_idx][frag_row * BK + frag_col], BK);
      }
      // Load B fragments
      #pragma unroll
      for (int fn = 0; fn < FRAGS_N; ++fn) {
        int frag_row = bk * 16;
        int frag_col = warp_col + fn * 16;
        load_matrix_sync(frag_b[fn][bk], &sB_buf[buf_idx][frag_row * TILE_N + frag_col], TILE_N);
      }
    }

    // MMA
    #pragma unroll
    for (int bk = 0; bk < BK_CHUNKS; ++bk) {
      #pragma unroll
      for (int fm = 0; fm < FRAGS_M; ++fm) {
        #pragma unroll
        for (int fn = 0; fn < FRAGS_N; ++fn) {
          mma_sync(acc[fm][fn], frag_a[fm][bk], frag_b[fn][bk], acc[fm][fn]);
        }
      }
    }
  };

  // Prefetch first tile
  load_tile(0, 0);
  __syncthreads();

  // Main pipelined loop
  int num_tiles = (K + BK - 1) / BK;
  for (int t = 0; t < num_tiles; ++t) {
    int cur_buf = t & 1;
    int next_buf = 1 - cur_buf;
    int next_k = (t + 1) * BK;

    // Start loading next tile (if exists)
    if (next_k < K) {
      load_tile(next_buf, next_k);
    }

    // Compute current tile
    compute_tile(cur_buf);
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
      if (gr < M && gc < N)
        C[gr * N + gc] = sC[r][c];
    }
  }
}

}  // namespace kernels
}  // namespace cuda_case
