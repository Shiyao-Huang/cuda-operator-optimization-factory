# CUDA 算子优化技术调研

> 调研日期: 2026-04-25
> 调研人: CUDA 研究员

---

## 1. FlashAttention 系列

### 1.1 FlashAttention-1 (2022, Tri Dao et al.)

**核心思想**: Tiling（分块计算）避免实例化完整 N×N 注意力矩阵。

**关键创新**:
- **Online Softmax**: 分块计算 softmax，无需存储完整 S = QK^T 矩阵
  ```
  对每个 block:
    1. 计算 S_block = Q_block @ K_block^T
    2. 在线更新 running max (m) 和 running sum (l)
    3. 更新累积输出 O = (l_old / l_new) * O_old + (exp(m_old - m_new) / l_new) * P_block @ V_block
  ```
- **SRAM 利用**: 将 Q/K/V 块放入 SRAM (shared memory)，减少 HBM 访问次数
- **复杂度**: 从 O(N²) HBM 访问降至 O(N²d²/M) 其中 M 是 SRAM 大小

**局限**: 仍有许多非矩阵乘法操作（softmax, rescaling），Tensor Core 利用率不够高。

### 1.2 FlashAttention-2 (2023)

**关键改进**:
- **更好的 work partitioning**: 减少 non-Matmul FLOPs，将更多操作分配到 thread 而非 warp
- **并行化策略**: 按 batch 和 head 数分配 thread block，序列长度维并行在 thread 内
- **反向传播优化**: 重计算策略避免存储中间激活
- **性能**: 在 A100 上达到 50-73% 理论峰值（FP16/BF16）

### 1.3 FlashAttention-3 (2024, Hopper 专用)

**针对 H100/H800 的三大优化**:
1. **异步**: 使用 TMA (Tensor Memory Accelerator) 异步加载 Q/K/V 到 shared memory
2. **Warp-Specialization**: 生产者-消费者模式，部分 warp 专门做数据搬运，其他做计算
3. **FP32 累积的 GMMA**: 使用 Hopper 的 Tensor Core 在 FP8 输入下做 FP32 累积

**FP8 支持**: 利用 Hopper 的 `cp.async.bulk` + `wgmma.mma_async` 实现 FP8 e4m3/e5m2 输入、FP32 累积。

---

## 2. Kernel Fusion 技术

### 2.1 算子融合原理

将多个独立的 kernel 合并为一个 kernel 执行，避免中间结果的 HBM 写回和重新加载。

**融合收益**:
```
未融合:  Kernel1 → HBM write → Kernel2 → HBM write → Kernel3
融合后:  Kernel1 → register/shared → Kernel2 → register/shared → Kernel3
```

### 2.2 常见融合模式

| 模式 | 示例 | 收益类型 |
|------|------|----------|
| Elementwise 融合 | bias + gelu + dropout | 带宽 |
| Reduction + Broadcast | LayerNorm + residual add | 带宽 |
| GEMM + Elementwise | MatMul + bias + activation | 带宽 + 延迟 |
| Attention 全融合 | QK^T + softmax + dropout + PV | 带宽（避免 O(N²) 中间结果） |

### 2.3 融合工具链

| 工具 | 特点 |
|------|------|
| CUDA Graph | API 级别 fusion，减少 kernel launch 开销 |
| Triton | Python DSL，自动生成 fused kernel |
| CUTLASS | C++ 模板库，支持 device-side epilogue fusion |
| TVM | 编译器级自动 fusion |
| cuDNN Fusion | API 级别的预定义融合 pattern |

---

## 3. Tensor Core 利用

### 3.1 Tensor Core 架构演进

| 架构 | Tensor Core | 支持精度 | MMA 指令 |
|------|------------|----------|----------|
| Volta (V100) | 第1代 | FP16 | HMMA.884 |
| Turing (T4) | 第2代 | FP16, INT8, INT4, INT1 | HMMA.884 |
| Ampere (A100) | 第3代 | FP16, BF16, TF32, INT8, INT4 | HMMA.1688 |
| Hopper (H100) | 第4代 | FP16, BF16, TF32, FP8, INT8 | WGMMA (warpgroup) |

### 3.2 FP8 混合精度

**Hopper FP8 Tensor Core**:
- 输入类型: `fp8_e4m3` (4位指数, 3位尾数, 范围 ±448) 或 `fp8_e5m2` (5位指数, 2位尾数, 范围 ±57344)
- 累积类型: FP32
- MMA 尺寸: 128×128 (warpgroup), 每周期 2048 FP8 OPs

**FP8 使用策略**:
```
前向传播:  W (FP8) × X (FP8) → FP32 → FP8/BF16 输出
KV Cache:  K/V (FP8 e4m3) × Q (BF16) → FP32 累积 → BF16 输出
反向传播:  W (FP8 e4m3) × X (FP8 e5m2) → FP32 累积
```

### 3.3 WGMMA (Warp Group Matrix Multiply Accumulate)

Hopper 的 WGMMA 指令是 FlashMLA 的核心计算原语：
- 一个 warp group (4 warps, 128 threads) 协作执行一次矩阵乘
- A 矩阵可以从 shared memory 或 register 读取
- B 矩阵从 shared memory 读取（swizzled layout）
- 累积结果在 register 中

```cpp
// CUTLASS/CuTe 中的使用
using TiledMMA_QK = decltype(cute::make_tiled_mma(
    cute::GMMA::ss_op_selector<!InputT, !InputT, 128>{},  // ss = shared-shared
    cute::Layout<cute::_1>{},
    cute::Layout<cute::_1>{}));
```

---

## 4. Memory Hierarchy 优化

### 4.1 GPU 内存层次

```
Register (per thread)     ~256 KB/SM    延迟: 1 cycle
Shared Memory (per block) ~228 KB/SM    延迟: ~30 cycles
L1 Cache (per SM)         ~128 KB/SM    延迟: ~30 cycles
L2 Cache (shared)         ~50 MB        延迟: ~200 cycles
HBM (global memory)       ~80 GB        延迟: ~400 cycles
```

### 4.2 Register Tiling

将数据保持在 register 中减少 shared memory 访问：
- **FlashMLA 的 Q-in-register 模式**: 当 Q 序列较短（decode 阶段 seqlen_q=1），Q 可以放在 register
- **Register blocking**: 每个线程持有输出矩阵的一个小 tile

### 4.3 Shared Memory 优化

**Bank Conflict 消除**:
- Shared memory 分为 32 个 bank，每个 bank 4 字节宽
- 同一 warp 内多个线程访问同一 bank 的不同地址 → bank conflict（序列化）
- 解决方案: Swizzle（地址变换），padding，或使用 CuTe 的 swizzled layout

**FlashMLA 的 Swizzle 策略**:
```cpp
// 根据 tile 大小自动选择 swizzle 级别
SW128: 每 128 字节做地址 XOR，消除最大范围 bank conflict
SW64:  每 64 字节做地址 XOR
SW32:  每 32 字节做地址 XOR
```

### 4.4 全局内存访问优化

**Coalesced Access（合并访问）**:
- 同一 warp 的连续线程访问连续地址 → 单次事务
- 关键: 确保 thread index 与 memory address 的映射是连续的

**Vectorized Load/Store**:
```cpp
// BF16: 128-bit 加载 = 8 个 BF16 元素
const uint4* ptr = reinterpret_cast<const uint4*>(src);
uint4 val = *ptr;  // 一次加载 16 字节

// FP8: 32-bit 加载 = 4 个 FP8 元素
const uint* ptr = reinterpret_cast<const uint*>(src);
uint val = *ptr;   // 一次加载 4 字节
```

---

## 5. Warp-Level Primitives

### 5.1 Warp Shuffle 指令

允许同一 warp 内线程直接交换 register 数据，不经过 shared memory：

| 指令 | 功能 | 典型用途 |
|------|------|----------|
| `__shfl_sync(mask, var, srcLane)` | 从指定 lane 获取值 | 广播 |
| `__shfl_xor_sync(mask, var, laneMask)` | 与 XOR 后的 lane 交换 | 规约（reduce） |
| `__shfl_up_sync(mask, var, delta)` | 从低 lane 获取值 | 前缀和（scan） |
| `__shfl_down_sync(mask, var, delta)` | 从高 lane 获取值 | 后缀和 |

### 5.2 Warp-Level 规约模式

**Butterfly Reduction（蝶形规约）**:
```cpp
// Warp 内 32 线程求最大值
T val = /* 每个线程的局部值 */;
val = max(val, __shfl_xor_sync(0xffffffff, val, 16));
val = max(val, __shfl_xor_sync(0xffffffff, val, 8));
val = max(val, __shfl_xor_sync(0xffffffff, val, 4));
val = max(val, __shfl_xor_sync(0xffffffff, val, 2));
val = max(val, __shfl_xor_sync(0xffffffff, val, 1));
// 现在 lane 0 持有全局最大值
```

### 5.3 Cooperative Groups

CUDA 9+ 引入的灵活同步机制：
```cpp
namespace cg = cooperative_groups;
auto block = cg::this_thread_block();
auto warp = cg::tiled_partition<32>(block);
auto tile = cg::tiled_partition<8>(warp);

warp.sync();       // warp 内同步
block.sync();      // block 内同步
```

**FlashMLA 的 Named Barrier**: Hopper 特有，允许 sub-warp-group 级别的精细同步：
```cpp
// 在 warp group (128 threads) 内使用编号 barrier
asm volatile("bar.sync %0, %1;" :: "n"(barrier_id), "n"(num_threads));
```

---

## 6. 性能分析框架

### 6.1 Roofline Model

判断 kernel 是计算受限还是带宽受限：

```
Arithmetic Intensity = FLOPs / Bytes_transferred

如果 AI > Peak_FLOPS / Peak_Bandwidth → 计算受限
如果 AI < Peak_FLOPS / Peak_Bandwidth → 带宽受限

H100 SXM5 阈值: 989 TFLOPS / 3352 GB/s ≈ 295 FLOP/Byte
A100 SXM4 阈值: 312 TFLOPS / 2039 GB/s ≈ 153 FLOP/Byte
```

### 6.2 关键算子的 Arithmetic Intensity

| 算子 | AI (BF16) | AI (FP8) | 瓶颈类型 |
|------|-----------|----------|----------|
| GEMM (M,N,K large) | >200 | >300 | 计算 |
| Attention (decode) | ~1-5 | ~1-5 | 带宽 |
| Attention (prefill) | ~50-100 | ~50-100 | 混合 |
| Elementwise (bias, activation) | ~0.25 | ~0.25 | 带宽 |
| LayerNorm | ~1-2 | ~1-2 | 带宽 |
| Softmax | ~0.5 | ~0.5 | 带宽 |

---

## 7. 参考资源

### 论文
1. **FlashAttention**: Tri Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", NeurIPS 2022
2. **FlashAttention-2**: Tri Dao, "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning", 2023
3. **FlashAttention-3**: Tri Dao et al., "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision", 2024
4. **FlashMLA**: 美团, "FlashMLA: Efficient MLA Decoding Kernel for Hopper GPUs", 2025
5. **CUTLASS**: NVIDIA, "CUTLASS: Fast Linear Algebra on CUDA"

### 项目仓库
- FlashAttention: https://github.com/Dao-AILab/flash-attention
- FlashMLA: https://github.com/meituan-longcat/FlashMLA
- CUTLASS: https://github.com/NVIDIA/cutlass
- CuTe: 包含在 CUTLASS 中的 layout/tensor 抽象库

### 文档
- NVIDIA CUDA Programming Guide
- NVIDIA Hopper Architecture Guide
- CUTLASS Documentation: https://github.com/NVIDIA/cutlass/tree/main/media/docs
