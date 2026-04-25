# Karpathy autoresearch 项目分析

> 项目地址: https://github.com/karpathy/autoresearch
> 分析日期: 2026-04-25
> 分析人: CUDA 研究员

---

## 1. 项目概述

autoresearch 是 Andrej Karpathy 于 2026 年 3 月发布的实验性项目，核心思想：**让 AI agent 在单 GPU 上自主进行 LLM 训练实验**。

Agent 修改代码 → 训练 5 分钟 → 检查结果 → 保留或丢弃 → 循环。人类睡觉，agent 自主完成约 100 次实验。

---

## 2. 架构设计

### 2.1 三文件架构

| 文件 | 职责 | 谁修改 |
|------|------|--------|
| `prepare.py` | 数据准备、tokenizer、dataloader、评估 | **不可修改** |
| `train.py` | 完整 GPT 模型 + 优化器 + 训练循环 | **Agent 修改** |
| `program.md` | Agent 指令（类似 skill prompt） | **人类修改** |

### 2.2 设计哲学

- **单文件可修改**: Agent 只改 `train.py`，scope 可控，diff 可审查
- **固定时间预算**: 训练始终 5 分钟，所有实验直接可比
- **自包含**: 仅依赖 PyTorch + 少量包，无分布式
- **单指标优化**: `val_bpb` (validation bits per byte) 越低越好

---

## 3. 技术细节

### 3.1 模型架构 (train.py)

```
GPT Config (默认):
- sequence_len: 2048
- vocab_size: 32768
- n_layer (DEPTH): 8
- n_head: 6 (根据 ASPECT_RATIO 自动计算)
- n_embd: 768 (DEPTH * ASPECT_RATIO = 8 * 64)
- head_dim: 128
- window_pattern: "SSSL" (滑动窗口注意力)
```

**关键创新**:
1. **Value Embedding (ResFormer)**: 在交替层注入 value embedding，用 input-dependent gate 控制混合比例
2. **Per-layer residual scaling**: `resid_lambdas` 和 `x0_lambdas` 两个可学习参数控制残差连接
3. **滑动窗口注意力**: "SSSL" pattern，大部分层用半窗口，最后一层用全窗口
4. **Logit softcapping**: `logits = 15 * tanh(logits / 15)`，防止极端 logit
5. **QK Norm**: Query 和 Key 在 attention 前做 RMSNorm

### 3.2 优化器 (MuonAdamW)

混合优化器，根据参数类型选择不同策略：

| 参数类型 | 优化器 | 特点 |
|----------|--------|------|
| 2D 矩阵 (transformer 层) | **Muon** | Polar Express 正交化 + NorMuon 方差缩减 |
| Embedding / Unembedding | AdamW | 高学习率 (0.6) |
| Per-layer scalar | AdamW | x0_lambda 用更高学习率 (0.5) |

**Muon 优化器核心**:
```python
# Polar Express: 近似正交化 (5步迭代)
X = X / (X.norm() * 1.02 + 1e-6)
for a, b, c in polar_express_coeffs[:ns_steps]:
    A = X.mT @ X
    B = b * A + c * (A @ A)
    X = a * X + X @ B
# NorMuon: 方差缩减归一化
# Cautious weight decay: 只在梯度与参数同号时才 decay
```

### 3.3 训练配置

```python
TOTAL_BATCH_SIZE = 2**19  # ~524K tokens/step
DEVICE_BATCH_SIZE = 128   # micro batch
grad_accum_steps = TOTAL_BATCH_SIZE / (128 * 2048)  # 梯度累积

# LR Schedule
WARMUP_RATIO = 0.0       # 无 warmup
WARMDOWN_RATIO = 0.5     # 后 50% 时间做 cooldown
MATRIX_LR = 0.04         # Muon 学习率
WEIGHT_DECAY = 0.2       # Cautious weight decay

# Muon momentum schedule
momentum: 0.85 → 0.95 (线性增长，300 步后稳定)
```

### 3.4 Attention 实现

使用 FlashAttention-3 (`fa3.flash_attn_func`)，支持滑动窗口：
```python
# Hopper GPU 用 varunneal/flash-attention-3
# 非 Hopper 用 kernels-community/flash-attn3
y = fa3.flash_attn_func(q, k, v, causal=True, window_size=window_size)
```

### 3.5 性能优化

```python
# 1. torch.compile 全图编译
model = torch.compile(model, dynamic=False)

# 2. torch.compile 优化器 step 函数
@torch.compile(dynamic=False, fullgraph=True)
def adamw_step_fused(...): ...
def muon_step_fused(...): ...

# 3. BF16 autocast
autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

# 4. GC 管理: 禁用 Python GC 避免 ~500ms stall
gc.collect(); gc.freeze(); gc.disable()

# 5. 0-D CPU tensor 避免 torch.compile 重编译
self._adamw_step_t = torch.tensor(0.0, device="cpu")  # 而非 Python float
```

---

## 4. 实验循环 (program.md)

```
LOOP FOREVER:
1. 查看 git 状态
2. 修改 train.py（实验想法）
3. git commit
4. 运行: uv run train.py > run.log 2>&1
5. 读取结果: grep "^val_bpb:" run.log
6. 记录到 results.tsv (commit, val_bpb, memory_gb, status, description)
7. 如果 val_bpb 改善 → 保留 commit，继续
8. 如果 val_bpb 变差 → git reset 回退
```

**关键规则**:
- 永不停止，除非人类手动中断
- 简单性原则: 等效改进但更简单 → 保留；小改进 + 大复杂度 → 丢弃
- 超时 10 分钟视为失败
- 崩溃可快速修复则重试，否则跳过

---

## 5. 与 CUDA 算子优化工厂的关联

### 5.1 可借鉴的模式

| autoresearch 模式 | 适用于我们的项目 |
|-------------------|------------------|
| **自动化实验循环** | CUDA kernel 调参自动化：修改参数 → 编译 → 运行 benchmark → 记录结果 → 决策 |
| **固定时间预算** | 每个 kernel 优化迭代限 5 分钟编译+测试 |
| **单指标优化** | 每个算子关注一个核心指标（GEMM → TFLOPS，Attention → 带宽利用率） |
| **Git 追踪实验** | 每个优化 commit 对应一组 benchmark 结果 |
| **results.tsv 日志** | 类似我们的 benchmark JSON 格式 |
| **program.md as skill** | 我们的 CLAUDE.md / AGENTS.md 也是类似的角色 |

### 5.2 不适用之处

| autoresearch 特点 | 我们的情况 |
|-------------------|-----------|
| 纯 Python，torch.compile | 我们写 CUDA C++，需要 nvcc 编译 |
| 单 GPU 训练 | 我们需要多种 GPU 验证（A100 + H800） |
| val_bpb 单指标 | 我们有多个指标（时间、带宽、算力、正确性） |
| Agent 改代码 | CUDA kernel 调优的搜索空间不同于训练超参 |

### 5.3 可直接复用的代码

1. **FlashAttention-3 集成方式**: `kernels` 包的使用方式，自动检测 GPU 架构选择 FA3 实现
2. **Benchmark 日志格式**: `results.tsv` 的简洁记录方式
3. **GC 优化技巧**: `gc.freeze()` + `gc.disable()` 避免 Python GC 干扰计时
4. **0-D tensor trick**: 避免 `torch.compile` 重编译的模式

---

## 6. 扩展方向

### 6.1 如果要在 autoresearch 框架上做 CUDA 算子研究

可以修改 `program.md` 让 agent 尝试：
- 调整 `HEAD_DIM`、`WINDOW_PATTERN` 观察对 MFU 和 val_bpb 的影响
- 修改 `DEVICE_BATCH_SIZE` 和 `TOTAL_BATCH_SIZE` 观察内存和吞吐的 trade-off
- 调整 `ASPECT_RATIO` 和 `DEPTH` 探索模型规模效应

### 6.2 可参考的 Fork

| Fork | 平台 | 适用场景 |
|------|------|----------|
| miolini/autoresearch-macos | macOS | MPS 后端测试 |
| trevin-creator/autoresearch-mlx | macOS | MLX 框架 |
| jsegov/autoresearch-win-rtx | Windows RTX | 消费级 GPU |
| andyluo7/autoresearch | AMD | ROCm 支持 |

---

## 7. 总结

autoresearch 是一个精巧的**自主实验框架**，核心价值不在训练代码本身，而在：

1. **实验自动化范式**: Agent 循环 + Git 追踪 + 单指标决策
2. **极简设计**: 3 个文件，5 分钟时间预算，1 个指标
3. **Programmable instructions**: `program.md` 作为 agent 的可编程指令

这种范式可以移植到 CUDA 算子优化场景，但需要适配 C++ 编译流程和多指标评估体系。

---

> 参考链接:
> - 项目: https://github.com/karpathy/autoresearch
> - nanochat (上游): https://github.com/karpathy/nanochat
> - FlashAttention-3: https://github.com/Dao-AILab/flash-attention
