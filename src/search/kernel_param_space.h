#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <sstream>
#include <string>
#include <vector>

namespace cuda_case::search {

// 该头文件定义可搜索的 kernel 参数空间，目标是：
// 1. 把 GEMM / Attention / Conv 的关键调优维度显式化；
// 2. 提供硬件约束检查，避免生成明显非法的候选；
// 3. 为后续自动搜索系统提供统一的参数化 kernel 描述。

constexpr int kWarpSize = 32;
constexpr int kRegistersPerThreadHardLimit = 255;

enum class KernelKind {
  kGemm,
  kAttention,
  kConvFprop,
};

enum class MathInstruction {
  kSimt,
  kTensorOp,
  kWmma,
  kWgmma,
};

enum class DataType {
  kFp32,
  kTf32,
  kFp16,
  kBf16,
  kFp8E4M3,
  kFp8E5M2,
  kInt8,
};

enum class SharedMemoryLayout {
  kRowMajor,
  kColumnMajor,
  kSwizzle32B,
  kSwizzle64B,
  kSwizzle128B,
};

enum class PipelinePolicy {
  kSingleStage,
  kDoubleBuffer,
  kMultistage,
  kWarpSpecialized,
  kWarpSpecializedPingPong,
};

enum class SchedulerPolicy {
  kStatic,
  kStreamK,
  kPersistentTile,
  kSplitK,
  kSplitKv,
};

enum class AttentionMode {
  kMhaPrefill,
  kMhaDecode,
  kMlaDecode,
};

enum class ConvLayout {
  kNhwc,
  kNchw,
};

inline const char* ToString(KernelKind v) {
  switch (v) {
    case KernelKind::kGemm: return "gemm";
    case KernelKind::kAttention: return "attention";
    case KernelKind::kConvFprop: return "conv_fprop";
  }
  return "unknown";
}

inline const char* ToString(MathInstruction v) {
  switch (v) {
    case MathInstruction::kSimt: return "simt";
    case MathInstruction::kTensorOp: return "tensorop";
    case MathInstruction::kWmma: return "wmma";
    case MathInstruction::kWgmma: return "wgmma";
  }
  return "unknown";
}

inline const char* ToString(DataType v) {
  switch (v) {
    case DataType::kFp32: return "fp32";
    case DataType::kTf32: return "tf32";
    case DataType::kFp16: return "fp16";
    case DataType::kBf16: return "bf16";
    case DataType::kFp8E4M3: return "fp8_e4m3";
    case DataType::kFp8E5M2: return "fp8_e5m2";
    case DataType::kInt8: return "int8";
  }
  return "unknown";
}

inline const char* ToString(SharedMemoryLayout v) {
  switch (v) {
    case SharedMemoryLayout::kRowMajor: return "row_major";
    case SharedMemoryLayout::kColumnMajor: return "col_major";
    case SharedMemoryLayout::kSwizzle32B: return "swizzle32b";
    case SharedMemoryLayout::kSwizzle64B: return "swizzle64b";
    case SharedMemoryLayout::kSwizzle128B: return "swizzle128b";
  }
  return "unknown";
}

inline const char* ToString(PipelinePolicy v) {
  switch (v) {
    case PipelinePolicy::kSingleStage: return "single_stage";
    case PipelinePolicy::kDoubleBuffer: return "double_buffer";
    case PipelinePolicy::kMultistage: return "multistage";
    case PipelinePolicy::kWarpSpecialized: return "warp_specialized";
    case PipelinePolicy::kWarpSpecializedPingPong: return "warp_specialized_pingpong";
  }
  return "unknown";
}

inline const char* ToString(SchedulerPolicy v) {
  switch (v) {
    case SchedulerPolicy::kStatic: return "static";
    case SchedulerPolicy::kStreamK: return "stream_k";
    case SchedulerPolicy::kPersistentTile: return "persistent_tile";
    case SchedulerPolicy::kSplitK: return "split_k";
    case SchedulerPolicy::kSplitKv: return "split_kv";
  }
  return "unknown";
}

inline const char* ToString(AttentionMode v) {
  switch (v) {
    case AttentionMode::kMhaPrefill: return "mha_prefill";
    case AttentionMode::kMhaDecode: return "mha_decode";
    case AttentionMode::kMlaDecode: return "mla_decode";
  }
  return "unknown";
}

inline const char* ToString(ConvLayout v) {
  switch (v) {
    case ConvLayout::kNhwc: return "nhwc";
    case ConvLayout::kNchw: return "nchw";
  }
  return "unknown";
}

inline int BytesPerElement(DataType type) {
  switch (type) {
    case DataType::kFp32:
    case DataType::kTf32: return 4;
    case DataType::kFp16:
    case DataType::kBf16: return 2;
    case DataType::kFp8E4M3:
    case DataType::kFp8E5M2:
    case DataType::kInt8: return 1;
  }
  return 0;
}

struct TileShape {
  int m = 1;
  int n = 1;
  int k = 1;

  bool IsValid() const { return m > 0 && n > 0 && k > 0; }

  std::string ToString() const {
    return std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k);
  }
};

struct WarpArrangement {
  int m = 1;
  int n = 1;
  int k = 1;

  int NumWarps() const { return m * n * k; }
  int ThreadsPerBlock() const { return NumWarps() * kWarpSize; }
  bool IsValid() const { return m > 0 && n > 0 && k > 0; }

  std::string ToString() const {
    return std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k);
  }
};

struct RegisterTile {
  int m = 1;
  int n = 1;
  int k_pack = 1;

  bool IsValid() const { return m > 0 && n > 0 && k_pack > 0; }

  int AccumulatorElements() const { return m * n; }

  std::string ToString() const {
    return std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k_pack);
  }
};

struct VectorAccess {
  int a_bytes = 16;
  int b_bytes = 16;
  int c_bytes = 16;

  bool IsValid() const {
    return a_bytes > 0 && b_bytes > 0 && c_bytes > 0 &&
           a_bytes <= 32 && b_bytes <= 32 && c_bytes <= 32;
  }
};

struct HardwareLimits {
  int sm_major = 8;
  int sm_minor = 0;
  int warp_size = kWarpSize;
  int max_threads_per_block = 1024;
  int max_shared_mem_per_block = 99 * 1024;
  int max_registers_per_sm = 65536;
  int max_registers_per_thread = kRegistersPerThreadHardLimit;
  int max_blocks_per_sm = 32;
  int max_warps_per_sm = 64;
  int sm_count = 1;
  bool supports_tensor_cores = true;
  bool supports_cp_async = true;
  bool supports_tma = false;
  bool supports_wgmma = false;

  static HardwareLimits FromDeviceProp(const cudaDeviceProp& prop) {
    HardwareLimits hw;
    hw.sm_major = prop.major;
    hw.sm_minor = prop.minor;
    hw.warp_size = prop.warpSize;
    hw.max_threads_per_block = prop.maxThreadsPerBlock;
    hw.max_shared_mem_per_block = static_cast<int>(prop.sharedMemPerBlockOptin > 0
                                                       ? prop.sharedMemPerBlockOptin
                                                       : prop.sharedMemPerBlock);
    hw.max_registers_per_sm = prop.regsPerMultiprocessor;
    hw.max_registers_per_thread = prop.regsPerBlock > 0 ? kRegistersPerThreadHardLimit
                                                        : kRegistersPerThreadHardLimit;
    hw.sm_count = prop.multiProcessorCount;
    hw.supports_tensor_cores = prop.major >= 7;
    hw.supports_cp_async = prop.major >= 8;
    hw.supports_tma = prop.major >= 9;
    hw.supports_wgmma = prop.major >= 9;
    return hw;
  }

  bool IsHopperOrNewer() const { return sm_major >= 9; }
};

struct ConstraintCheck {
  bool ok = true;
  int estimated_threads_per_block = 0;
  int estimated_registers_per_thread = 0;
  int estimated_shared_bytes = 0;
  int estimated_blocks_per_sm = 0;
  std::vector<std::string> reasons;

  void AddFailure(const std::string& reason) {
    ok = false;
    reasons.push_back(reason);
  }
};

struct GemmKernelConfig {
  KernelKind kind = KernelKind::kGemm;
  MathInstruction instruction = MathInstruction::kTensorOp;
  DataType input_type = DataType::kBf16;
  DataType accum_type = DataType::kFp32;
  TileShape cta_tile{128, 128, 32};
  TileShape warp_tile{64, 64, 32};
  TileShape instruction_tile{16, 16, 16};
  WarpArrangement warp_arrangement{2, 2, 1};
  RegisterTile register_tile{8, 8, 1};
  SharedMemoryLayout smem_a = SharedMemoryLayout::kSwizzle128B;
  SharedMemoryLayout smem_b = SharedMemoryLayout::kSwizzle128B;
  PipelinePolicy pipeline = PipelinePolicy::kMultistage;
  SchedulerPolicy scheduler = SchedulerPolicy::kStatic;
  VectorAccess vector_access{16, 16, 16};
  int pipeline_stages = 3;
  int split_k_slices = 1;
  bool use_async_copy = true;
  bool use_tma = false;
  bool use_warp_specialization = false;
  bool fuse_epilogue = false;

  std::string ToString() const {
    std::ostringstream oss;
    oss << "gemm{" << cuda_case::search::ToString(instruction)
        << ",cta=" << cta_tile.ToString()
        << ",warp=" << warp_tile.ToString()
        << ",mma=" << instruction_tile.ToString()
        << ",warps=" << warp_arrangement.ToString()
        << ",regs=" << register_tile.ToString()
        << ",stages=" << pipeline_stages
        << ",vec=" << vector_access.a_bytes << "/" << vector_access.b_bytes
        << ",smem=" << cuda_case::search::ToString(smem_a) << "/" << cuda_case::search::ToString(smem_b)
        << ",sched=" << cuda_case::search::ToString(scheduler)
        << '}';
    return oss.str();
  }
};

struct AttentionKernelConfig {
  KernelKind kind = KernelKind::kAttention;
  AttentionMode mode = AttentionMode::kMhaPrefill;
  MathInstruction instruction = MathInstruction::kTensorOp;
  DataType q_type = DataType::kBf16;
  DataType kv_type = DataType::kBf16;
  DataType accum_type = DataType::kFp32;
  TileShape qk_tile{64, 64, 64};
  TileShape pv_tile{64, 64, 64};
  WarpArrangement warp_arrangement{2, 2, 1};
  RegisterTile register_tile{4, 8, 1};
  SharedMemoryLayout smem_q = SharedMemoryLayout::kRowMajor;
  SharedMemoryLayout smem_k = SharedMemoryLayout::kSwizzle64B;
  SharedMemoryLayout smem_v = SharedMemoryLayout::kSwizzle64B;
  PipelinePolicy pipeline = PipelinePolicy::kMultistage;
  SchedulerPolicy scheduler = SchedulerPolicy::kStatic;
  VectorAccess vector_access{16, 16, 16};
  int pipeline_stages = 2;
  int head_dim = 128;
  int split_kv = 1;
  bool causal = true;
  bool use_online_softmax = true;
  bool use_q_in_register = false;
  bool use_tma = false;
  bool use_tile_scheduler = false;
  bool use_fp8_kv_cache = false;

  std::string ToString() const {
    std::ostringstream oss;
    oss << "attention{" << cuda_case::search::ToString(mode)
        << ",qk=" << qk_tile.ToString()
        << ",pv=" << pv_tile.ToString()
        << ",warps=" << warp_arrangement.ToString()
        << ",regs=" << register_tile.ToString()
        << ",hdim=" << head_dim
        << ",stages=" << pipeline_stages
        << ",split_kv=" << split_kv
        << ",vec=" << vector_access.a_bytes << "/" << vector_access.b_bytes
        << ",sched=" << cuda_case::search::ToString(scheduler)
        << '}';
    return oss.str();
  }
};

struct ConvKernelConfig {
  KernelKind kind = KernelKind::kConvFprop;
  MathInstruction instruction = MathInstruction::kTensorOp;
  DataType input_type = DataType::kFp16;
  DataType weight_type = DataType::kFp16;
  DataType accum_type = DataType::kFp32;
  ConvLayout layout = ConvLayout::kNhwc;
  TileShape cta_tile{128, 128, 32};
  TileShape warp_tile{64, 64, 32};
  TileShape instruction_tile{16, 8, 16};
  WarpArrangement warp_arrangement{2, 2, 1};
  RegisterTile register_tile{8, 8, 1};
  SharedMemoryLayout smem_act = SharedMemoryLayout::kSwizzle64B;
  SharedMemoryLayout smem_filter = SharedMemoryLayout::kSwizzle64B;
  PipelinePolicy pipeline = PipelinePolicy::kMultistage;
  SchedulerPolicy scheduler = SchedulerPolicy::kStatic;
  VectorAccess vector_access{16, 16, 16};
  int pipeline_stages = 3;
  int split_k_slices = 1;
  int stride_h = 1;
  int stride_w = 1;
  bool use_implicit_gemm = true;
  bool use_async_copy = true;

  std::string ToString() const {
    std::ostringstream oss;
    oss << "conv{" << cuda_case::search::ToString(layout)
        << ",cta=" << cta_tile.ToString()
        << ",warp=" << warp_tile.ToString()
        << ",mma=" << instruction_tile.ToString()
        << ",warps=" << warp_arrangement.ToString()
        << ",regs=" << register_tile.ToString()
        << ",stages=" << pipeline_stages
        << ",split_k=" << split_k_slices
        << '}';
    return oss.str();
  }
};

inline int DivideRoundUp(int x, int y) {
  return (x + y - 1) / y;
}

inline int EstimateRegisterCount(const RegisterTile& reg_tile,
                                 const WarpArrangement& warps,
                                 DataType accum_type,
                                 int extra_scalars) {
  const int accum_bytes = BytesPerElement(accum_type);
  const int accum_regs = DivideRoundUp(reg_tile.AccumulatorElements() * accum_bytes, 4);
  const int iterator_regs = 16 + warps.NumWarps() * 2;
  return accum_regs + iterator_regs + extra_scalars;
}

inline int EstimateGemmSharedBytes(const GemmKernelConfig& cfg) {
  const int a_stage = cfg.cta_tile.m * cfg.cta_tile.k * BytesPerElement(cfg.input_type);
  const int b_stage = cfg.cta_tile.k * cfg.cta_tile.n * BytesPerElement(cfg.input_type);
  const int epilogue_bytes = cfg.fuse_epilogue ? cfg.cta_tile.m * cfg.cta_tile.n * 4 : 0;
  return cfg.pipeline_stages * (a_stage + b_stage) + epilogue_bytes;
}

inline int EstimateAttentionSharedBytes(const AttentionKernelConfig& cfg) {
  const int q_bytes = cfg.use_q_in_register ? 0 : cfg.qk_tile.m * cfg.head_dim * BytesPerElement(cfg.q_type);
  const int k_bytes = cfg.qk_tile.n * cfg.head_dim * BytesPerElement(cfg.kv_type);
  const int v_bytes = cfg.pv_tile.n * cfg.head_dim * BytesPerElement(cfg.kv_type);
  const int softmax_bytes = cfg.qk_tile.m * cfg.qk_tile.n * static_cast<int>(sizeof(float));
  const int stats_bytes = cfg.qk_tile.m * 4 * static_cast<int>(sizeof(float));
  return cfg.pipeline_stages * (q_bytes + k_bytes + v_bytes) + softmax_bytes + stats_bytes;
}

inline int EstimateConvSharedBytes(const ConvKernelConfig& cfg) {
  const int act_stage = cfg.cta_tile.m * cfg.cta_tile.k * BytesPerElement(cfg.input_type);
  const int filter_stage = cfg.cta_tile.k * cfg.cta_tile.n * BytesPerElement(cfg.weight_type);
  return cfg.pipeline_stages * (act_stage + filter_stage);
}

inline int EstimateBlocksPerSm(const HardwareLimits& hw, int threads_per_block,
                               int registers_per_thread, int shared_bytes) {
  if (threads_per_block <= 0 || registers_per_thread <= 0 || shared_bytes < 0) return 0;
  const int blocks_by_threads = std::max(1, hw.max_threads_per_block / threads_per_block);
  const int blocks_by_warps = std::max(1, hw.max_warps_per_sm / DivideRoundUp(threads_per_block, hw.warp_size));
  const int blocks_by_regs = std::max(1, hw.max_registers_per_sm / (threads_per_block * registers_per_thread));
  const int blocks_by_smem = shared_bytes == 0 ? hw.max_blocks_per_sm
                                               : std::max(1, hw.max_shared_mem_per_block / shared_bytes);
  return std::max(0, std::min(std::min(blocks_by_threads, blocks_by_warps),
                              std::min(blocks_by_regs, std::min(blocks_by_smem, hw.max_blocks_per_sm))));
}

inline ConstraintCheck ValidateGemmConfig(const GemmKernelConfig& cfg, const HardwareLimits& hw) {
  ConstraintCheck check;
  check.estimated_threads_per_block = cfg.warp_arrangement.ThreadsPerBlock();
  check.estimated_registers_per_thread =
      EstimateRegisterCount(cfg.register_tile, cfg.warp_arrangement, cfg.accum_type, 20 + cfg.pipeline_stages * 4);
  check.estimated_shared_bytes = EstimateGemmSharedBytes(cfg);
  check.estimated_blocks_per_sm = EstimateBlocksPerSm(
      hw, check.estimated_threads_per_block, check.estimated_registers_per_thread, check.estimated_shared_bytes);

  if (!cfg.cta_tile.IsValid() || !cfg.warp_tile.IsValid() || !cfg.instruction_tile.IsValid()) {
    check.AddFailure("tile shape 非法");
  }
  if (!cfg.warp_arrangement.IsValid() || !cfg.register_tile.IsValid() || !cfg.vector_access.IsValid()) {
    check.AddFailure("warp/register/vector 参数非法");
  }
  if (cfg.pipeline_stages <= 0) {
    check.AddFailure("pipeline_stages 必须大于 0");
  }
  if (cfg.cta_tile.m % cfg.warp_tile.m != 0 || cfg.cta_tile.n % cfg.warp_tile.n != 0) {
    check.AddFailure("CTA tile 必须可被 warp tile 整除");
  }
  if (cfg.cta_tile.k % cfg.instruction_tile.k != 0) {
    check.AddFailure("CTA K tile 必须对齐 instruction K");
  }
  if (cfg.warp_arrangement.NumWarps() * cfg.warp_tile.m != cfg.cta_tile.m * cfg.warp_arrangement.n) {
    // 这里不要求严格相等，只做弱约束提示，避免过度耦合。
  }
  if (check.estimated_threads_per_block > hw.max_threads_per_block) {
    check.AddFailure("threads_per_block 超过硬件上限");
  }
  if (check.estimated_registers_per_thread > hw.max_registers_per_thread) {
    check.AddFailure("registers_per_thread 超过经验硬上限 255");
  }
  if (check.estimated_shared_bytes > hw.max_shared_mem_per_block) {
    check.AddFailure("shared memory 超过 block 上限");
  }
  if (cfg.instruction == MathInstruction::kTensorOp && !hw.supports_tensor_cores) {
    check.AddFailure("当前硬件不支持 Tensor Core");
  }
  if (cfg.instruction == MathInstruction::kWgmma && !hw.supports_wgmma) {
    check.AddFailure("WGMMA 仅支持 Hopper/SM90+");
  }
  if (cfg.use_tma && !hw.supports_tma) {
    check.AddFailure("TMA 仅支持 Hopper/SM90+");
  }
  if (cfg.use_async_copy && !hw.supports_cp_async) {
    check.AddFailure("cp.async 仅支持 Ampere/SM80+");
  }
  if ((cfg.instruction == MathInstruction::kWgmma || cfg.use_warp_specialization) &&
      cfg.warp_arrangement.NumWarps() < 4) {
    check.AddFailure("WGMMA / warp-specialized 方案至少需要 4 个 warp（1 个 warpgroup）");
  }
  if (cfg.vector_access.a_bytes % BytesPerElement(cfg.input_type) != 0 ||
      cfg.vector_access.b_bytes % BytesPerElement(cfg.input_type) != 0) {
    check.AddFailure("vector width 必须与元素字节数对齐");
  }
  if (check.estimated_blocks_per_sm <= 0) {
    check.AddFailure("估算 occupancy 为 0，参数组合不可用");
  }
  return check;
}

inline ConstraintCheck ValidateAttentionConfig(const AttentionKernelConfig& cfg, const HardwareLimits& hw) {
  ConstraintCheck check;
  check.estimated_threads_per_block = cfg.warp_arrangement.ThreadsPerBlock();
  check.estimated_registers_per_thread =
      EstimateRegisterCount(cfg.register_tile, cfg.warp_arrangement, cfg.accum_type,
                            28 + cfg.pipeline_stages * 6 + (cfg.use_q_in_register ? 16 : 0));
  check.estimated_shared_bytes = EstimateAttentionSharedBytes(cfg);
  check.estimated_blocks_per_sm = EstimateBlocksPerSm(
      hw, check.estimated_threads_per_block, check.estimated_registers_per_thread, check.estimated_shared_bytes);

  if (!cfg.qk_tile.IsValid() || !cfg.pv_tile.IsValid()) {
    check.AddFailure("attention tile 非法");
  }
  if (cfg.head_dim <= 0 || (cfg.head_dim % 8 != 0)) {
    check.AddFailure("head_dim 必须为 8 的倍数");
  }
  if (cfg.pipeline_stages <= 0) {
    check.AddFailure("pipeline_stages 必须大于 0");
  }
  if (cfg.split_kv <= 0) {
    check.AddFailure("split_kv 必须大于 0");
  }
  if (cfg.mode == AttentionMode::kMhaDecode && cfg.qk_tile.m > 32) {
    check.AddFailure("decode 场景通常要求较小 Q tile（建议 <= 32）");
  }
  if (cfg.mode == AttentionMode::kMlaDecode && !cfg.use_tile_scheduler) {
    check.AddFailure("MLA decode 建议启用 tile scheduler / split-kv");
  }
  if (cfg.mode == AttentionMode::kMlaDecode && !cfg.use_q_in_register) {
    check.AddFailure("MLA decode 倾向 Q in register，以贴近 FlashMLA 路径");
  }
  if (cfg.use_fp8_kv_cache && cfg.kv_type != DataType::kFp8E4M3 && cfg.kv_type != DataType::kFp8E5M2) {
    check.AddFailure("启用 FP8 KV cache 时 kv_type 必须为 FP8");
  }
  if (cfg.use_tma && !hw.supports_tma) {
    check.AddFailure("TMA 仅支持 Hopper/SM90+");
  }
  if (cfg.instruction == MathInstruction::kWgmma && !hw.supports_wgmma) {
    check.AddFailure("attention WGMMA 仅支持 Hopper/SM90+");
  }
  if (check.estimated_threads_per_block > hw.max_threads_per_block) {
    check.AddFailure("threads_per_block 超过硬件上限");
  }
  if (check.estimated_registers_per_thread > hw.max_registers_per_thread) {
    check.AddFailure("registers_per_thread 超过经验硬上限 255");
  }
  if (check.estimated_shared_bytes > hw.max_shared_mem_per_block) {
    check.AddFailure("shared memory 超过 block 上限");
  }
  if (check.estimated_blocks_per_sm <= 0) {
    check.AddFailure("估算 occupancy 为 0，参数组合不可用");
  }
  return check;
}

inline ConstraintCheck ValidateConvConfig(const ConvKernelConfig& cfg, const HardwareLimits& hw) {
  ConstraintCheck check;
  check.estimated_threads_per_block = cfg.warp_arrangement.ThreadsPerBlock();
  check.estimated_registers_per_thread =
      EstimateRegisterCount(cfg.register_tile, cfg.warp_arrangement, cfg.accum_type, 24 + cfg.pipeline_stages * 4);
  check.estimated_shared_bytes = EstimateConvSharedBytes(cfg);
  check.estimated_blocks_per_sm = EstimateBlocksPerSm(
      hw, check.estimated_threads_per_block, check.estimated_registers_per_thread, check.estimated_shared_bytes);

  if (!cfg.cta_tile.IsValid() || !cfg.warp_tile.IsValid() || !cfg.instruction_tile.IsValid()) {
    check.AddFailure("conv tile 非法");
  }
  if (cfg.pipeline_stages <= 0 || cfg.split_k_slices <= 0) {
    check.AddFailure("pipeline_stages / split_k_slices 必须大于 0");
  }
  if (!cfg.use_implicit_gemm) {
    check.AddFailure("当前搜索空间仅覆盖 implicit GEMM conv");
  }
  if (cfg.layout != ConvLayout::kNhwc && cfg.instruction != MathInstruction::kSimt) {
    check.AddFailure("Tensor Core conv 优先要求 NHWC 布局");
  }
  if (check.estimated_threads_per_block > hw.max_threads_per_block) {
    check.AddFailure("threads_per_block 超过硬件上限");
  }
  if (check.estimated_registers_per_thread > hw.max_registers_per_thread) {
    check.AddFailure("registers_per_thread 超过经验硬上限 255");
  }
  if (check.estimated_shared_bytes > hw.max_shared_mem_per_block) {
    check.AddFailure("shared memory 超过 block 上限");
  }
  if (cfg.use_async_copy && !hw.supports_cp_async) {
    check.AddFailure("cp.async 仅支持 Ampere/SM80+");
  }
  if (check.estimated_blocks_per_sm <= 0) {
    check.AddFailure("估算 occupancy 为 0，参数组合不可用");
  }
  return check;
}

inline std::vector<GemmKernelConfig> DefaultGemmSearchSpace(const HardwareLimits& hw) {
  const std::array<TileShape, 5> cta_tiles = {{{64, 64, 32}, {128, 64, 32}, {128, 128, 32},
                                               {256, 128, 32}, {128, 256, 64}}};
  const std::array<TileShape, 4> warp_tiles = {{{32, 32, 32}, {64, 32, 32}, {64, 64, 32}, {64, 64, 64}}};
  const std::array<RegisterTile, 4> reg_tiles = {{{4, 4, 1}, {8, 4, 1}, {8, 8, 1}, {16, 8, 1}}};
  const std::array<int, 4> stages = {{2, 3, 4, 5}};
  const std::array<int, 3> vec_bytes = {{8, 16, 32}};
  const std::array<SharedMemoryLayout, 3> layouts = {{SharedMemoryLayout::kSwizzle32B,
                                                       SharedMemoryLayout::kSwizzle64B,
                                                       SharedMemoryLayout::kSwizzle128B}};

  std::vector<GemmKernelConfig> out;
  for (const auto& cta : cta_tiles) {
    for (const auto& warp : warp_tiles) {
      if (cta.m % warp.m != 0 || cta.n % warp.n != 0 || cta.k % warp.k != 0) continue;
      for (const auto& reg : reg_tiles) {
        for (int stage : stages) {
          for (int vec : vec_bytes) {
            for (auto layout_a : layouts) {
              for (auto layout_b : layouts) {
                GemmKernelConfig cfg;
                cfg.cta_tile = cta;
                cfg.warp_tile = warp;
                cfg.instruction_tile = hw.IsHopperOrNewer() ? TileShape{64, 64, 16} : TileShape{16, 16, 16};
                cfg.warp_arrangement = {cta.m / warp.m, cta.n / warp.n, 1};
                cfg.register_tile = reg;
                cfg.pipeline_stages = stage;
                cfg.vector_access = {vec, vec, 16};
                cfg.smem_a = layout_a;
                cfg.smem_b = layout_b;
                cfg.input_type = hw.IsHopperOrNewer() ? DataType::kBf16 : DataType::kFp16;
                cfg.instruction = hw.IsHopperOrNewer() ? MathInstruction::kWgmma : MathInstruction::kTensorOp;
                cfg.pipeline = hw.IsHopperOrNewer() ? PipelinePolicy::kWarpSpecializedPingPong
                                                    : PipelinePolicy::kMultistage;
                cfg.scheduler = (cta.m >= 256 || cta.n >= 256) ? SchedulerPolicy::kPersistentTile
                                                                : SchedulerPolicy::kStatic;
                cfg.use_async_copy = hw.supports_cp_async;
                cfg.use_tma = hw.supports_tma && cta.k >= 64;
                cfg.use_warp_specialization = hw.IsHopperOrNewer() && cfg.warp_arrangement.NumWarps() >= 4;
                if (ValidateGemmConfig(cfg, hw).ok) out.push_back(cfg);
              }
            }
          }
        }
      }
    }
  }
  return out;
}

inline std::vector<AttentionKernelConfig> DefaultAttentionSearchSpace(const HardwareLimits& hw) {
  const std::array<int, 5> head_dims = {{64, 96, 128, 192, 256}};
  const std::array<int, 4> q_tiles = {{1, 16, 32, 64}};
  const std::array<int, 4> kv_tiles = {{32, 64, 128, 256}};
  const std::array<int, 3> stages = {{2, 3, 4}};
  const std::array<int, 2> split_kv_values = {{1, 2}};
  const std::array<int, 3> vec_bytes = {{8, 16, 32}};

  std::vector<AttentionKernelConfig> out;
  for (auto mode : {AttentionMode::kMhaPrefill, AttentionMode::kMhaDecode, AttentionMode::kMlaDecode}) {
    for (int head_dim : head_dims) {
      for (int q_tile : q_tiles) {
        for (int kv_tile : kv_tiles) {
          for (int stage : stages) {
            for (int split_kv : split_kv_values) {
              for (int vec : vec_bytes) {
                AttentionKernelConfig cfg;
                cfg.mode = mode;
                cfg.head_dim = head_dim;
                cfg.qk_tile = {q_tile, kv_tile, head_dim};
                cfg.pv_tile = {q_tile, kv_tile, head_dim};
                cfg.warp_arrangement = (q_tile <= 16) ? WarpArrangement{1, 4, 1} : WarpArrangement{2, 2, 1};
                cfg.register_tile = (q_tile <= 16) ? RegisterTile{4, 16, 1} : RegisterTile{8, 8, 1};
                cfg.pipeline_stages = stage;
                cfg.vector_access = {vec, vec, vec};
                cfg.scheduler = (mode == AttentionMode::kMlaDecode || split_kv > 1)
                                    ? SchedulerPolicy::kSplitKv
                                    : SchedulerPolicy::kStatic;
                cfg.use_q_in_register = (mode != AttentionMode::kMhaPrefill);
                cfg.use_tile_scheduler = (mode == AttentionMode::kMlaDecode);
                cfg.use_tma = hw.supports_tma && kv_tile >= 128;
                cfg.use_fp8_kv_cache = (mode == AttentionMode::kMlaDecode);
                cfg.kv_type = cfg.use_fp8_kv_cache ? DataType::kFp8E4M3 : DataType::kBf16;
                cfg.instruction = hw.IsHopperOrNewer() ? MathInstruction::kWgmma : MathInstruction::kTensorOp;
                cfg.pipeline = (mode == AttentionMode::kMlaDecode && hw.IsHopperOrNewer())
                                   ? PipelinePolicy::kWarpSpecialized
                                   : PipelinePolicy::kMultistage;
                cfg.split_kv = split_kv;
                if (ValidateAttentionConfig(cfg, hw).ok) out.push_back(cfg);
              }
            }
          }
        }
      }
    }
  }
  return out;
}

inline std::vector<ConvKernelConfig> DefaultConvSearchSpace(const HardwareLimits& hw) {
  const std::array<TileShape, 4> cta_tiles = {{{64, 64, 32}, {128, 64, 32}, {128, 128, 32}, {128, 128, 64}}};
  const std::array<TileShape, 4> warp_tiles = {{{32, 32, 32}, {64, 32, 32}, {64, 64, 32}, {64, 64, 64}}};
  const std::array<RegisterTile, 3> reg_tiles = {{{4, 4, 1}, {8, 4, 1}, {8, 8, 1}}};
  const std::array<int, 3> stages = {{2, 3, 4}};
  const std::array<int, 3> split_k = {{1, 2, 4}};

  std::vector<ConvKernelConfig> out;
  for (const auto& cta : cta_tiles) {
    for (const auto& warp : warp_tiles) {
      if (cta.m % warp.m != 0 || cta.n % warp.n != 0 || cta.k % warp.k != 0) continue;
      for (const auto& reg : reg_tiles) {
        for (int stage : stages) {
          for (int sk : split_k) {
            ConvKernelConfig cfg;
            cfg.cta_tile = cta;
            cfg.warp_tile = warp;
            cfg.instruction_tile = hw.IsHopperOrNewer() ? TileShape{16, 8, 16} : TileShape{16, 16, 16};
            cfg.warp_arrangement = {cta.m / warp.m, cta.n / warp.n, 1};
            cfg.register_tile = reg;
            cfg.pipeline_stages = stage;
            cfg.split_k_slices = sk;
            cfg.pipeline = stage >= 3 ? PipelinePolicy::kMultistage : PipelinePolicy::kDoubleBuffer;
            cfg.scheduler = sk > 1 ? SchedulerPolicy::kSplitK : SchedulerPolicy::kStatic;
            cfg.use_async_copy = hw.supports_cp_async;
            cfg.input_type = DataType::kFp16;
            cfg.weight_type = DataType::kFp16;
            cfg.accum_type = DataType::kFp32;
            if (ValidateConvConfig(cfg, hw).ok) out.push_back(cfg);
          }
        }
      }
    }
  }
  return out;
}

// -----------------------------
// 参数化 kernel template 骨架
// -----------------------------
// 约定：Config 需要暴露下列 constexpr 字段，便于将搜索空间与具体 kernel 模板对接。

template <typename Config>
struct GemmKernelTemplate {
  static constexpr KernelKind kKind = KernelKind::kGemm;
  static constexpr int kThreads = Config::kWarpCount * kWarpSize;
  static constexpr int kStages = Config::kPipelineStages;
  static constexpr SharedMemoryLayout kLayoutA = Config::kLayoutA;
  static constexpr SharedMemoryLayout kLayoutB = Config::kLayoutB;
  static constexpr bool kUseTma = Config::kUseTma;
  static constexpr bool kUseAsyncCopy = Config::kUseAsyncCopy;

  template <typename ElementA, typename ElementB, typename ElementC>
  __device__ static void Mainloop(const ElementA* /*A*/, const ElementB* /*B*/, ElementC* /*C*/) {
    // 这里只提供参数化骨架；真实实现可在后续将 Config 常量灌入 mma mainloop / epilogue。
  }
};

template <typename Config>
struct AttentionKernelTemplate {
  static constexpr KernelKind kKind = KernelKind::kAttention;
  static constexpr int kThreads = Config::kWarpCount * kWarpSize;
  static constexpr int kStages = Config::kPipelineStages;
  static constexpr bool kUseOnlineSoftmax = Config::kUseOnlineSoftmax;
  static constexpr bool kUseQInRegister = Config::kUseQInRegister;
  static constexpr bool kUseTileScheduler = Config::kUseTileScheduler;

  template <typename ElementQ, typename ElementK, typename ElementV, typename ElementO>
  __device__ static void Mainloop(const ElementQ* /*q*/, const ElementK* /*k*/, const ElementV* /*v*/, ElementO* /*o*/) {
  }
};

template <typename Config>
struct ConvKernelTemplate {
  static constexpr KernelKind kKind = KernelKind::kConvFprop;
  static constexpr int kThreads = Config::kWarpCount * kWarpSize;
  static constexpr int kStages = Config::kPipelineStages;
  static constexpr bool kUseImplicitGemm = Config::kUseImplicitGemm;
  static constexpr bool kUseAsyncCopy = Config::kUseAsyncCopy;

  template <typename ElementInput, typename ElementFilter, typename ElementOutput>
  __device__ static void Mainloop(const ElementInput* /*x*/, const ElementFilter* /*w*/, ElementOutput* /*y*/) {
  }
};

}  // namespace cuda_case::search
