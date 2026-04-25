#pragma once

#include <cuda_runtime.h>

#include "cuda_utils/types.h"

namespace cuda_case {

template <typename T>
__device__ inline T warp_reduce_sum(T value, unsigned mask = 0xffffffffu) {
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    value += __shfl_down_sync(mask, value, offset);
  }
  return value;
}

template <typename T>
__device__ inline T warp_reduce_max(T value, unsigned mask = 0xffffffffu) {
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    const T other = __shfl_down_sync(mask, value, offset);
    value = value > other ? value : other;
  }
  return value;
}

template <typename T>
__device__ inline T warp_broadcast(T value, int source_lane, unsigned mask = 0xffffffffu) {
  return __shfl_sync(mask, value, source_lane);
}

template <typename T>
__device__ inline T warp_inclusive_scan(T value, unsigned mask = 0xffffffffu) {
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  for (int offset = 1; offset < kWarpSize; offset <<= 1) {
    const T other = __shfl_up_sync(mask, value, offset);
    if (lane >= offset) {
      value += other;
    }
  }
  return value;
}

__device__ inline int lane_id() {
  return static_cast<int>(threadIdx.x) & (kWarpSize - 1);
}

__device__ inline int warp_id() {
  return static_cast<int>(threadIdx.x) / kWarpSize;
}

}  // namespace cuda_case
