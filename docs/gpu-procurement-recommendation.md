# GPU 算力采购推荐方案

> 编写日期: 2026-04-25
> 编写人: CUDA 研究员
> 用途: 供团队决策 GPU 采购/租赁方案

---

## 1. 采购需求分析

### 1.1 项目实验需求

本项目（CUDA 算子优化工厂）需要覆盖以下实验场景：

| 实验方向 | 最低 GPU 要求 | 理想 GPU | 原因 |
|----------|-------------|----------|------|
| GEMM 基础优化 | RTX 4090 (sm_89) | A100 80GB (sm_80) | GEMM 在所有架构通用，A100 有更成熟的 Tensor Core 工具链 |
| Attention kernel 优化 | A100 80GB (sm_80) | A100 80GB | BF16 Tensor Core + 2039 GB/s 带宽验证 memory-bound 优化 |
| FlashMLA 复现 | **H800 80GB (sm_90)** | H100/H800 | FlashMLA 依赖 Hopper TMA/WGMMA，仅 SM90 支持 |
| FP8 混合精度实验 | **H800 80GB (sm_90)** | H100/H800 | FP8 WGMMA 仅 Hopper 架构支持 |
| Memory-bound 算子 | A100 80GB | A100 80GB | 2039 GB/s 带宽足够验证优化效果 |

### 1.2 关键约束

- **FlashMLA + FP8 是核心方向**，必须有一台 Hopper 架构 GPU (SM90)
- GEMM / Attention 基础实验可用 A100 覆盖，成本更低
- RTX 4090 无 FP8 Tensor Core，不能作为主力实验机器

---

## 2. 推荐方案

### 方案 A: 最小可行方案（预算优先）

> 适合快速启动，后续按需扩展

| 项目 | 配置 | 费用估算 |
|------|------|----------|
| **主 GPU** | AutoDL 租用 H800 80GB × 1 | ¥12-20/hr |
| **辅助 GPU** | AutoDL 租用 A100 80GB × 1 | ¥7-12/hr |
| **预计使用时长** | 40-60 小时（首批实验） | - |
| **首批预算** | H800 40h + A100 20h | ~¥620-1040 |

**优点**: 成本最低，按需启停，灵活性高
**缺点**: 长期使用成本会超过购买；AutoDL 实例可能排队

### 方案 B: 推荐方案（性价比最优）

> 适合团队持续开发 1-3 个月

| 项目 | 配置 | 费用估算 |
|------|------|----------|
| **长期租赁** | AutoDL H800 80GB × 1（包月） | ~¥5,000-8,000/月 |
| **按需补充** | AutoDL A100 80GB 按时（调试用） | ~¥7-12/hr × 20h = ¥140-240 |
| **首月预算** | - | ~¥5,140-8,240 |
| **三月预算** | - | ~¥15,000-24,000 |

**优点**: H800 包月价格优惠；主力机器持续可用；A100 按需补充灵活
**缺点**: 包月期间闲置也计费

### 方案 C: 全面方案（时间优先）

> 适合追求效率、多实验并行

| 项目 | 配置 | 费用估算 |
|------|------|----------|
| **主力** | AutoDL H800 80GB × 1（包月） | ~¥5,000-8,000/月 |
| **并行实验** | AutoDL A100 80GB × 1（包月） | ~¥3,000-5,000/月 |
| **调试** | AutoDL RTX 4090 × 1（按时） | ~¥2-3/hr |
| **月度预算** | - | ~¥8,000-13,000/月 |

**优点**: 多实验可并行，不互相阻塞
**缺点**: 预算较高

---

## 3. GPU 选型决策矩阵

### 3.1 是否需要 Hopper (H800/H100)?

| 场景 | 需要 Hopper? | 说明 |
|------|-------------|------|
| 复现 FlashMLA FP8 kernel | **必须** | TMA/WGMMA/named barrier 是 Hopper 独有 |
| FP8 per-token 量化实验 | **必须** | FP8 WGMMA 仅 SM90 |
| BF16 Attention 优化 | 否 | A100 的 HMMA.1688 足够 |
| GEMM tiling 优化 | 否 | 所有架构适用 |
| Memory-bound 算子优化 | 否 | A100 带宽足够验证 |

### 3.2 H800 vs H100

| 对比项 | H800 SXM5 | H100 SXM5 |
|--------|-----------|-----------|
| FP16/FP8 算力 | 989/1979 TFLOPS | 989/1979 TFLOPS |
| 内存带宽 | 3352 GB/s | 3352 GB/s |
| NVLink 带宽 | 400 GB/s (受限) | 900 GB/s |
| 国内可用性 | 国内合法销售 | 出口限制 |
| AutoDL 价格 | ¥12-20/hr | ¥15-25/hr (如可用) |
| **推荐** | **国内首选** | 海外可用 |

**结论**: 国内团队选 H800，性价比和可用性都更优。

### 3.3 A100 vs A800

| 对比项 | A100 SXM4 | A800 SXM4 |
|--------|-----------|-----------|
| FP16 算力 | 312 TFLOPS | 312 TFLOPS |
| 内存带宽 | 2039 GB/s | 2039 GB/s |
| NVLink | 600 GB/s | 400 GB/s (受限) |
| AutoDL 价格 | ¥7-12/hr | ¥5-8/hr |
| **推荐** | 单卡无需 NVLink 时选 A800 更便宜 |

**结论**: 单卡实验场景，A800 性价比更高。

---

## 4. 环境配置清单

### 4.1 软件环境（所有方案通用）

```
CUDA Toolkit:    12.4+ (Hopper TMA 需要 12.4+)
驱动版本:         >=545.23.8
编译器:           nvcc 12.4+ (支持 sm_90a)
CUTLASS:         3.5+ (支持 Hopper WGMMA + CuTe)
Python:          3.10+
PyTorch:         2.3+ (CUDA 12.4)
Nsight Compute:  2024.1+ (kernel profiling)
Nsight Systems:  2024.1+ (system-level trace)
```

### 4.2 AutoDL 环境初始化脚本（建议）

```bash
# 选择 CUDA 12.4 基础镜像
# 安装 CUTLASS
git clone https://github.com/NVIDIA/cutlass.git -b v3.5.0
cd cutlass && mkdir build && cd build
cmake .. -DCUTLASS_NVCC_ARCHS=90a -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

# 安装 Nsight 工具（通常预装）
# 验证环境
nvcc --version
nvidia-smi
```

---

## 5. 采购决策流程

```
Step 1: 确定预算范围
    ↓
Step 2: 选择方案 (A/B/C)
    ↓
Step 3: 注册 AutoDL 账号 + 学生认证（如有）
    ↓
Step 4: 选择数据中心（推荐上海/北京，延迟低）
    ↓
Step 5: 创建实例
    - 镜像: PyTorch 2.3 + CUDA 12.4
    - 数据盘: 勾选（持久化代码和数据）
    - SSH 公钥: 提前配置
    ↓
Step 6: 环境初始化（见 4.2）
    ↓
Step 7: 开始实验
```

---

## 6. 时间与预算规划

### 6.1 各阶段 GPU 需求

| 阶段 | 内容 | GPU | 预计时长 | 费用 |
|------|------|-----|----------|------|
| Phase 1: 环境搭建 | CUTLASS 编译、FlashMLA clone、环境验证 | RTX 4090 | 5h | ~¥15 |
| Phase 2: GEMM 优化 | 矩阵乘法 tiling、Tensor Core、shared memory | A100 80GB | 15h | ~¥150 |
| Phase 3: Attention 优化 | FlashAttention 2 复现、online softmax | A100 80GB | 20h | ~¥200 |
| Phase 4: FlashMLA FP8 | FlashMLA 复现、FP8 量化、Split-KV | **H800 80GB** | 40h | ~¥640 |
| Phase 5: 对比实验 | 性能对比、Roofline 分析、报告 | A100 + H800 | 15h | ~¥250 |
| **合计** | - | - | **95h** | **~¥1,255** |

### 6.2 费用优化建议

1. **调试阶段用便宜卡**: 代码逻辑调试用 RTX 4090 (¥2-3/hr)，确认无误后切到 H800
2. **非高峰期运行**: AutoDL 深间/凌晨价格更低
3. **包月 vs 按时**: 如果 H800 使用超过 250 小时/月，包月更划算
4. **数据盘持久化**: 每次关机前 push 代码到 git，数据盘保存大文件
5. **镜像保存**: 配置好环境后保存自定义镜像，避免重复配置

---

## 7. 最终推荐

### 首选: 方案 B（推荐方案）

**核心配置: AutoDL H800 80GB 包月 + A100 80GB 按需**

理由:
1. H800 是 FlashMLA 和 FP8 实验的**硬性要求**，包月确保随时可用
2. A100 按 时 补充用于非 FP8 实验，成本可控
3. 总预算在 ¥5,000-8,000/月，对于 CUDA 算子优化项目合理
4. AutoDL 支持 SSH + JupyterLab，开发体验好

### 备选: 方案 A（最小可行）

**如果预算紧张**: 先按时租 H800 做核心实验（FlashMLA + FP8），其余用 RTX 4090 验证逻辑。

---

## 8. 注意事项

1. **AutoDL 具体价格需登录后查看**，以上为行业参考价，实际可能有波动
2. **H800 在高峰期可能排队**，建议提前创建实例
3. **学生认证**可享受额外折扣，建议团队中在校学生完成认证
4. **数据安全**: 重要代码通过 git 管理，不要仅依赖 AutoDL 数据盘
5. **GPU 型号确认**: 创建实例时确认是 SXM 版本（带宽更高）还是 PCIe 版本
6. **对比平台**: 可同时关注恒源云 (gpushare.com)，有时同型号价格更低

---

> 参考文档: [GPU 算力市场调研](gpu-market-research.md) | [CUDA 优化技术调研](cuda-optimization-techniques.md) | [FlashMLA 深度分析](flashmla-deep-analysis.md)
