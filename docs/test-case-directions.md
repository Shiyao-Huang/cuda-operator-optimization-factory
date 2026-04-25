# CUDA 算子优化测试案例方向

> 编写日期: 2026-04-25
> 编写人: CUDA 研究员
> 用途: 指导团队 CUDA 算子优化实验的测试方向和基准设计

---

## 1. 测试案例设计原则

### 1.1 评估指标

| 指标 | 含义 | 测量方法 |
|------|------|----------|
| **执行时间** | Kernel 端到端耗时 | `cudaEventRecord` 或 Nsight Systems |
| **带宽利用率** | 实际带宽 / 理论峰值 | `有效数据量 / 执行时间 / 峰值带宽` |
| **算力利用率 (MFU)** | 实际 FLOPS / 理论峰值 | `FLOPs / 执行时间 / 峰值 TFLOPS` |
| **正确性** | 输出精度是否匹配参考实现 | 最大绝对误差 / 相对误差 |
| **可扩展性** | 随问题规模变化的性能曲线 | 不同 M/N/K 下的性能数据 |

### 1.2 对比基线

每个优化案例都需要明确的基线：

| 层级 | 基线选择 |
|------|----------|
| 最底层 | 朴素 CUDA 实现（直接翻译数学公式） |
| 库级别 | cuBLAS / cuDNN 官方实现 |
| 业界最优 | FlashAttention / CUTLASS Epilogue 等 |
| 理论上限 | Roofline Model 计算的理论峰值 |

---

## 2. 方向一：矩阵乘法优化（GEMM）

### 2.1 为什么从 GEMM 开始

GEMM 是所有深度学习算子的基础，覆盖了 CUDA 优化的核心技术：
- Shared memory tiling
- Register tiling
- Tensor Core (HMMA/WGMMA)
- Bank conflict 消除
- 双缓冲 / 流水线

### 2.2 渐进式优化路径

| 阶段 | 实现 | 关键技术 | 目标性能 |
|------|------|----------|----------|
| v0 | 朴素实现: 每线程算一个元素 | 全局内存直接访问 | <5% 峰值 |
| v1 | Shared memory tiling | 块级数据复用 | 20-30% 峰值 |
| v2 | Register tiling + 1D-BC | 每线程算 4x4 小块 | 40-50% 峰值 |
| v3 | 2D-BC (2D Bank Conflict free) | Swizzled layout | 60-70% 峰值 |
| v4 | Tensor Core HMMA | 使用 `wmma`/`mma.sync` | 70-80% 峰值 |
| v5 | Hopper WGMMA (SM90) | `wgmma.mma_async` | 80-90% 峰值 |
| v6 | TMA + Double Buffer + Pipeline | 异步加载 + 计算重叠 | >85% 峰值 |

### 2.3 测试参数

```python
# GEMM: C = alpha * A @ B + beta * C
# M, N, K 覆盖不同场景

# 计算受限 (大矩阵)
test_cases_compute = [
    (1024, 1024, 1024),   # 均衡
    (4096, 4096, 4096),   # 大矩阵
    (8192, 8192, 8192),   # 极大矩阵
    (1, 4096, 4096),      # 瘦长 A (类似 Attention decode)
    (4096, 1, 4096),      # 瘦长 B
    (128, 128, 65536),    # 长 K (类似投影层)
]

# 数据类型
dtypes = [torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn]
```

### 2.4 对比基线

```python
# PyTorch matmul (内部调用 cuBLAS)
baseline = lambda a, b: torch.matmul(a, b)

# cuBLAS 直接调用
# cublasGemmEx / cublasLtMatmul
```

---

## 3. 方向二：Attention Kernel 优化

### 3.1 标准 FlashAttention 优化路径

| 阶段 | 实现 | 关键技术 |
|------|------|----------|
| v0 | PyTorch 原生: `Q @ K.T → softmax → @ V` | O(N²) 显存，无优化 |
| v1 | 分块计算 (naive tiling) | 减少 HBM 读写 |
| v2 | Online softmax + 分块累积 | FlashAttention-1 核心思想 |
| v3 | FlashAttention-2 风格 | 更好的 work partitioning |
| v4 | FlashAttention-3 风格 (Hopper) | TMA + Warp-specialization + FP8 |

### 3.2 测试参数

```python
# Attention: O = softmax(Q @ K^T / sqrt(d)) @ V
attention_configs = [
    # (batch, num_heads, seq_len_q, seq_len_k, head_dim)
    # Prefill (长序列)
    (1, 32, 2048, 2048, 128),    # 标准 prefill
    (1, 32, 4096, 4096, 128),    # 长序列 prefill
    (1, 32, 8192, 8192, 128),    # 极长序列
    (4, 32, 1024, 1024, 128),    # 多 batch

    # Decode (单 token query)
    (1, 32, 1, 2048, 128),       # 标准 decode
    (1, 32, 1, 4096, 128),       # 长上下文 decode
    (1, 32, 1, 16384, 128),      # 超长上下文 decode
    (32, 32, 1, 1024, 128),      # 大 batch decode

    # GQA / MQA
    (1, 32, 2048, 2048, 128, 8),   # GQA: 32 query heads, 8 KV heads
    (1, 32, 2048, 2048, 128, 1),   # MQA: 32 query heads, 1 KV head
]
```

### 3.3 MLA 专用测试

```python
# MLA (Multi-head Latent Attention) - 来自 FlashMLA
mla_configs = [
    # (batch, num_heads_q, num_heads_k, seqlen_q, seqlen_k, dim_v, dim_rope)
    (1, 128, 1, 1, 2048, 512, 64),    # 单 token decode
    (1, 128, 1, 1, 4096, 512, 64),    # 长序列 decode
    (1, 128, 1, 1, 8192, 512, 64),    # 超长 decode
    (1, 128, 1, 1, 16384, 512, 64),   # 极长 decode
    (1, 128, 1, 128, 2048, 512, 64),  # prefill batch
]
```

### 3.4 性能基线

- `torch.nn.functional.scaled_dot_product_attention` (PyTorch SDPA)
- `flash_attn_func` (FlashAttention-2 官方)
- FlashMLA 官方 kernel（MLA 场景）

---

## 4. 方向三：Memory-Bound 算子优化

### 4.1 什么是 Memory-Bound 算子

Arithmetic Intensity (AI) < 峰值FLOPS / 峰值带宽 的算子。这类算子的瓶颈是数据搬运，而非计算。

### 4.2 测试案例

#### 4.2.1 Elementwise 融合

```python
# 未融合: 3 次 kernel launch, 3 次 HBM 读写
x = x + bias       # kernel 1
x = gelu(x)        # kernel 2
x = dropout(x)     # kernel 3

# 融合: 1 次 kernel, 1 次读 + 1 次写
x = fused_bias_gelu_dropout(x, bias, p=0.1)
```

| 参数 | 范围 |
|------|------|
| 数据大小 | 1K, 64K, 1M, 16M, 64M 元素 |
| 数据类型 | BF16, FP16, FP32, FP8 |
| 操作组合 | bias+relu, bias+gelu, layernorm+residual |

#### 4.2.2 Reduction 算子

```python
# Softmax
# Kernel: 在线 softmax (Flash 风格，避免 O(N²) 中间结果)
softmax_configs = [
    (1024,),    # 短序列
    (4096,),    # 中等序列
    (16384,),   # 长序列
    (65536,),   # 极长序列
]

# LayerNorm / RMSNorm
layernorm_configs = [
    (768,),     # 小模型
    (2048,),    # 中等模型
    (4096,),    # 大模型
    (8192,),    # 超大模型
]
```

#### 4.2.3 Prefix Sum (Scan)

```python
# 并行前缀和 — CUDA 并行算法的基础
scan_configs = [
    (1024,),
    (65536,),
    (1048576,),   # 1M
    (16777216,),  # 16M
]
# 实现: Blelloch scan (work-efficient) vs Kogge-Stone (step-efficient)
```

### 4.3 优化技术

| 技术 | 适用场景 | 收益 |
|------|----------|------|
| Vectorized load (uint4/uint) | 所有 memory-bound | 2-8x 带宽提升 |
| Kernel fusion | Elementwise 组合 | 减少 HBM 读写次数 |
| Warp shuffle reduction | Reduction 操作 | 零额外内存规约 |
| Shared memory staging | Scan / Reduction | 避免 bank conflict |
| Grid-stride loop | 大规模数据 | 减少 kernel launch 开销 |

---

## 5. 方向四：Compute-Bound 算子优化

### 5.1 什么是 Compute-Bound 算子

AI > 阈值的算子，瓶颈是 GPU 计算单元，需要最大化 Tensor Core 利用率。

### 5.2 测试案例

#### 5.2.1 大矩阵乘法 (GEMM)

已在方向一中覆盖。重点测试：

```python
# 大规模 GEMM — 计算受限
large_gemm = [
    (4096, 4096, 4096),    # ~68 GFLOP
    (8192, 4096, 8192),    # ~274 GFLOP
    (8192, 8192, 8192),    # ~1099 GFLOP
]
```

#### 5.2.2 Conv2D (卷积)

```python
# im2col + GEMM 方式 vs Winograd vs Direct convolution
conv_configs = [
    # (N, C, H, W, K, R, S, stride, padding)
    (1, 64, 56, 56, 64, 3, 3, 1, 1),    # ResNet layer1
    (1, 128, 28, 28, 128, 3, 3, 1, 1),  # ResNet layer2
    (1, 256, 14, 14, 256, 3, 3, 1, 1),  # ResNet layer3
]
```

#### 5.2.3 Attention Prefill

```python
# 大规模 prefill — 计算受限
prefill_compute = [
    (1, 32, 4096, 4096, 128),    # ~34 GFLOP
    (1, 32, 8192, 8192, 128),    # ~137 GFLOP
    (1, 64, 4096, 4096, 128),    # ~68 GFLOP
]
```

### 5.3 优化技术

| 技术 | 适用场景 | 收益 |
|------|----------|------|
| Tensor Core (HMMA/WGMMA) | GEMM, Conv | 4-16x 吞吐 |
| FP8 混合精度 | Hopper GEMM/Attention | 2x 吞吐 vs BF16 |
| Double buffering | 所有计算受限算子 | 隐藏延迟 |
| Warp-specialization | Hopper kernel | 10-20% 提升 |
| CUTLASS Pipeline | GEMM | 接近峰值性能 |

---

## 6. 方向五：FP8 混合精度实验

### 6.1 实验目标

验证 Hopper FP8 Tensor Core 在实际算子中的精度和性能收益。

### 6.2 测试案例

#### 6.2.1 FP8 GEMM

```python
# A (FP8) @ B (FP8) → C (FP32/BF16)
fp8_gemm_configs = [
    # (M, N, K, A_type, B_type, accum_type)
    (4096, 4096, 4096, "e4m3", "e4m3", "fp32"),
    (8192, 8192, 8192, "e4m3", "e4m3", "fp32"),
    # 混合: e4m3 权重 + e5m2 激活 (反向传播)
    (4096, 4096, 4096, "e5m2", "e4m3", "fp32"),
]
```

#### 6.2.2 FP8 Per-Token 量化 (FlashMLA 风格)

```python
# KV Cache 量化: BF16 → FP8 e4m3 + per-token scale
quantize_configs = [
    # (batch, seq_len, num_heads, dim_v)
    (1, 2048, 32, 512),
    (1, 4096, 32, 512),
    (1, 8192, 32, 512),
]
```

#### 6.2.3 FP8 Attention (量化 KV Cache + BF16 Query)

```python
# Q (BF16) × K_cache (FP8) → FP32 累积 → Attention Score
# 类似 FlashMLA 的 FP8 解码路径
fp8_attention_configs = [
    (1, 128, 1, 1, 4096, 512, 64),   # decode
    (1, 128, 1, 1, 8192, 512, 64),   # 长序列 decode
]
```

### 6.3 精度验证

```python
def verify_accuracy(optimized_output, reference_output, atol=1e-2, rtol=1e-2):
    """FP8 量化的合理精度容差"""
    max_abs_diff = (optimized_output - reference_output).abs().max().item()
    rel_diff = (max_abs_diff / reference_output.abs().max().item())
    return max_abs_diff < atol or rel_diff < rtol
```

---

## 7. Benchmark 框架设计

### 7.1 测试流程

```
对每个测试案例:
    1. Warmup (10 iterations) — 消除 JIT 编译 / 缓存影响
    2. Benchmark (100 iterations) — 取中位数执行时间
    3. 正确性验证 — 与参考实现对比
    4. Profiling — Nsight Compute 分析瓶颈
    5. 记录结果 — 统一的 JSON/CSV 格式
```

### 7.2 结果记录格式

```json
{
    "kernel_name": "flash_mla_fp8_decode",
    "gpu": "H800_SXM5",
    "config": {"batch": 1, "seqlen_k": 4096, "dim_v": 512},
    "metrics": {
        "time_ms": 0.123,
        "bandwidth_gbs": 2850,
        "tflops": 650,
        "bandwidth_util": 0.85,
        "compute_util": 0.65
    },
    "accuracy": {
        "max_abs_error": 0.003,
        "cosine_sim": 0.9999
    },
    "baseline_comparison": {
        "vs_cublas": "1.02x",
        "vs_flash_attn": "0.98x"
    }
}
```

### 7.3 Roofline 分析

每个 kernel 都应标注其在 Roofline 图上的位置：

```python
def roofline_position(flops, bytes_transferred, peak_flops, peak_bandwidth):
    ai = flops / bytes_transferred
    ridge = peak_flops / peak_bandwidth
    if ai > ridge:
        return "compute-bound", ai
    else:
        return "memory-bound", ai
```

---

## 8. 实验优先级排序

| 优先级 | 方向 | 预计 GPU 时间 | 依赖 |
|--------|------|-------------|------|
| P0 | GEMM 基础优化 (v0-v4) | 15h | A100 |
| P0 | Attention 优化 (v0-v3) | 20h | A100 |
| P1 | GEMM Hopper (v5-v6) | 10h | H800 |
| P1 | FP8 量化 + FlashMLA 复现 | 20h | H800 |
| P2 | Memory-bound 算子融合 | 10h | A100 |
| P2 | Compute-bound 高级优化 | 10h | H800 |
| P3 | Roofline 分析 + 报告 | 5h | A100+H800 |

**总计**: ~90 小时 GPU 时间

---

## 9. 参考资料

- [FlashMLA 深度分析](flashmla-deep-analysis.md) — MLA 架构和 FP8 kernel 技术
- [CUDA 优化技术调研](cuda-optimization-techniques.md) — FlashAttention 演进、Tensor Core、Memory 优化
- [GPU 市场调研](gpu-market-research.md) — 可用 GPU 型号和价格
- [GPU 采购推荐](gpu-procurement-recommendation.md) — 实验环境选择
- CUTLASS Examples: https://github.com/NVIDIA/cutlass/tree/main/examples
- FlashAttention Benchmark: https://github.com/Dao-AILab/flash-attention/tree/main/benchmarks
