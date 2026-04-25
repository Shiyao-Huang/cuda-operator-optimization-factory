#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace cuda_case {

using fp16_t = __half;
using bf16_t = __nv_bfloat16;
using fp8_e4m3_t = __nv_fp8_e4m3;
using fp8_e5m2_t = __nv_fp8_e5m2;
using float32_t = float;
using index_t = std::int32_t;
using long_index_t = std::int64_t;

constexpr int kWarpSize = 32;

template <typename T>
struct alignas(sizeof(T) * 2) Vec2 {
  T x;
  T y;
};

template <typename T>
struct alignas(sizeof(T) * 4) Vec4 {
  T x;
  T y;
  T z;
  T w;
};

}  // namespace cuda_case
