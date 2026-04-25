#pragma once

#include <cuda_runtime.h>

#include <iostream>
#include <string>

namespace cuda_case {

struct GpuInfo {
  std::string name;
  int device_id = 0;
  int sm_major = 0;
  int sm_minor = 0;
  int sm_count = 0;
  std::size_t total_memory = 0;
  int memory_clock_mhz = 0;
  int memory_bus_width = 0;
  double peak_bandwidth_gbs = 0.0;
};

inline GpuInfo GetGpuInfo(int device_id = 0) {
  GpuInfo info;
  info.device_id = device_id;

  cudaDeviceProp prop;
  cudaError_t status = cudaGetDeviceProperties(&prop, device_id);
  if (status != cudaSuccess) return info;

  info.name = prop.name;
  info.sm_major = prop.major;
  info.sm_minor = prop.minor;
  info.sm_count = prop.multiProcessorCount;
  info.total_memory = prop.totalGlobalMem;
  info.memory_clock_mhz = prop.memoryClockRate / 1000;
  info.memory_bus_width = prop.memoryBusWidth;

  double clock_ghz = info.memory_clock_mhz / 1000.0;
  double bytes_per_cycle = info.memory_bus_width / 8.0;
  double hbm_type_multiplier = 2.0;
  info.peak_bandwidth_gbs = clock_ghz * bytes_per_cycle * hbm_type_multiplier;

  return info;
}

inline double GetPeakTflops(const GpuInfo& info) {
  double fp16_tensor_ops_per_sm_per_clock = 256.0;
  if (info.sm_major >= 9) fp16_tensor_ops_per_sm_per_clock = 512.0;

  double clock_ghz = 1.0;
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, info.device_id) == cudaSuccess) {
    clock_ghz = prop.clockRate / 1e6;
  }

  return info.sm_count * fp16_tensor_ops_per_sm_per_clock * clock_ghz * 2 / 1e12;
}

inline void PrintGpuInfo(const GpuInfo& info) {
  std::cout << "=== GPU Info ===\n"
            << "  Device:     " << info.name << "\n"
            << "  SM:         " << info.sm_major << "." << info.sm_minor
            << " (" << info.sm_count << " SMs)\n"
            << "  Memory:     " << info.total_memory / (1024 * 1024) << " MB\n"
            << "  BW (est):   " << info.peak_bandwidth_gbs << " GB/s\n";
}

}  // namespace cuda_case
