# CUDA Kernel 搜索空间设计

> 日期：2026-04-25  
> 产出文件：`src/search/kernel_param_space.h`

## 1. 目标

为自动化算子优化系统定义**统一、可枚举、可裁剪**的 kernel 搜索空间，使系统能够围绕：

- 输入：某算法 / 某算子 / 某 GPU
- 输出：该 GPU 上持续迭代得到的最优 kernel 参数组合

重点覆盖三类算子：

1. **GEMM**：最核心的 Tensor Core / WGMMA 搜索入口
2. **Attention / MLA**：覆盖 prefill、decode、Split-KV、FP8 KV cache
3. **Conv**：以 implicit GEMM 路线为主，方便复用 GEMM 主循环能力

---

## 2. 设计原则

### 2.1 搜索维度必须映射到真实性能瓶颈

本搜索空间只保留会实质影响以下指标的参数：

- HBM 带宽利用率
- Tensor Core / WGMMA 吞吐
- SM occupancy
- Shared memory bank conflict
- Register pressure
- Global→shared / shared→register 的流水重叠程度

### 2.2 参数要能直连模板 kernel

`kernel_param_space.h` 不只是“超参数清单”，而是**参数化 kernel 模板的配置描述层**。后续可以直接将搜索结果灌入：

- GEMM mainloop
- Attention online softmax 主循环
- Conv implicit GEMM 迭代器

### 2.3 先做强约束剪枝，再做 benchmark 搜索

不是所有组合都值得编译。必须先做：

- 线程数约束
- shared memory 约束
- registers/thread 约束
- 架构能力约束（cp.async / TMA / WGMMA）
- 数据类型与向量宽度对齐约束

这样才能把搜索从“爆炸式穷举”变成“可执行候选集合”。

---

## 3. 核心搜索维度

`kernel_param_space.h` 中统一抽象了以下维度：

| 维度 | 含义 | 典型取值 |
|---|---|---|
| CTA Tile | block 级 M/N/K tile | 64x64x32, 128x128x32, 256x128x32 |
| Warp Tile | warp / warpgroup 级 tile | 32x32x32, 64x64x32 |
| Instruction Tile | MMA / WMMA / WGMMA 原子 tile | 16x16x16, 16x8x16, 64x64x16 |
| Warp Arrangement | block 内 warp 拓扑 | 2x2x1, 4x2x1 |
| Register Tile | 每线程寄存器累加块 | 4x4, 8x4, 8x8, 16x8 |
| Shared Memory Layout | shared 内存布局 | row-major, swizzle32/64/128 |
| Pipeline Stages | 流水线深度 | 2, 3, 4, 5 |
| Pipeline Policy | 单缓冲/双缓冲/多 stage/warp-specialized | multistage, warp_specialized |
| Vector Access Width | 全局访存向量化宽度 | 8, 16, 32 bytes |
| Scheduler | tile 调度策略 | static, persistent, split-k, split-kv |

---

## 4. GEMM 搜索空间

### 4.1 重点参数

GEMM 搜索空间由 `GemmKernelConfig` 描述，主要字段包括：

- `cta_tile`
- `warp_tile`
- `instruction_tile`
- `warp_arrangement`
- `register_tile`
- `smem_a` / `smem_b`
- `pipeline_stages`
- `vector_access`
- `scheduler`
- `use_async_copy` / `use_tma`
- `use_warp_specialization`

### 4.2 默认候选

默认枚举策略：

- CTA Tile：`64x64x32`、`128x64x32`、`128x128x32`、`256x128x32`、`128x256x64`
- Warp Tile：`32x32x32`、`64x32x32`、`64x64x32`、`64x64x64`
- Register Tile：`4x4`、`8x4`、`8x8`、`16x8`
- Pipeline Stage：`2~5`
- Shared Layout：`swizzle32/64/128`
- Vector Width：`8/16/32 bytes`

### 4.3 与 CUTLASS 的对应关系

这套抽象基本对应 CUTLASS / CuTe 的三层 tile：

- **Threadblock / CTA tile**
- **Warp / Warpgroup tile**
- **Instruction tile**

同时保留：

- multistage pipeline
- persistent tile scheduler
- swizzled shared layout
- Hopper 上的 WGMMA / TMA 路径

因此后续可以把 `GemmKernelConfig` 直接映射到 CUTLASS 风格 template 参数组合。

---

## 5. Attention / MLA 搜索空间

### 5.1 重点参数

`AttentionKernelConfig` 覆盖：

- `mode`：`mha_prefill` / `mha_decode` / `mla_decode`
- `qk_tile` / `pv_tile`
- `warp_arrangement`
- `register_tile`
- `head_dim`
- `pipeline_stages`
- `split_kv`
- `use_online_softmax`
- `use_q_in_register`
- `use_tile_scheduler`
- `use_fp8_kv_cache`
- `use_tma`

### 5.2 为什么单独强调这些维度

Attention 与 GEMM 的主要差异在于：

1. **softmax 归一化是状态机**，不是纯乘加
2. **QK 和 PV 两段 tile 结构不同**
3. decode 场景中 `seqlen_q` 很小，往往适合 **Q in register**
4. MLA / FlashMLA 路线依赖：
   - Split-KV
   - tile scheduler
   - FP8 KV cache
   - Hopper 的 TMA / WGMMA / named barrier 思路

### 5.3 默认策略

- head_dim：`64, 96, 128, 192, 256`
- Q Tile：`1, 16, 32, 64`
- KV Tile：`32, 64, 128, 256`
- Pipeline Stage：`2, 3, 4`
- Split-KV：`1, 2`
- Vector Width：`8, 16, 32 bytes`

其中：

- **decode / MLA** 默认启用 `use_q_in_register`
- **MLA decode** 默认启用 `use_tile_scheduler`
- **MLA decode** 默认将 `kv_type` 切到 `FP8 e4m3`

这正是从 FlashMLA 路线抽取出来的搜索轴。

---

## 6. Conv 搜索空间

### 6.1 当前范围

`ConvKernelConfig` 当前只覆盖 **forward implicit GEMM** 路径，重点字段：

- `layout`：`NHWC / NCHW`
- `cta_tile`
- `warp_tile`
- `instruction_tile`
- `register_tile`
- `pipeline_stages`
- `split_k_slices`
- `use_implicit_gemm`
- `use_async_copy`

### 6.2 为什么优先 implicit GEMM

因为它最容易和 GEMM 搜索框架统一：

- 激活块 → A matrix
- filter 块 → B matrix
- 输出块 → C matrix

这样后续在 autotuner 层可以复用：

- tile 筛选逻辑
- occupancy 估算逻辑
- benchmark 记录逻辑

---

## 7. 约束系统

头文件里实现了三类验证函数：

- `ValidateGemmConfig(...)`
- `ValidateAttentionConfig(...)`
- `ValidateConvConfig(...)`

返回 `ConstraintCheck`，其中包含：

- 是否通过 `ok`
- 估算线程数 `estimated_threads_per_block`
- 估算寄存器压力 `estimated_registers_per_thread`
- 估算 shared memory `estimated_shared_bytes`
- 估算 blocks/SM `estimated_blocks_per_sm`
- 失败原因 `reasons`

### 7.1 当前约束覆盖

#### 通用约束

- `threads_per_block <= 1024`
- `registers_per_thread <= 255`
- `shared_bytes <= max_shared_mem_per_block`
- `estimated_blocks_per_sm > 0`

#### 架构约束

- Tensor Core：Volta+ / Turing+ / Ampere+ / Hopper+
- `cp.async`：Ampere (SM80)+
- `TMA`：Hopper (SM90)+
- `WGMMA`：Hopper (SM90)+

#### 语义约束

- decode 场景 Q tile 不宜过大
- MLA decode 需要 tile scheduler / split-kv 思路
- FP8 KV cache 时数据类型必须是 FP8
- Tensor Core conv 优先要求 NHWC

---

## 8. 参数化 kernel template 骨架

头文件中同时提供三个模板骨架：

- `GemmKernelTemplate<Config>`
- `AttentionKernelTemplate<Config>`
- `ConvKernelTemplate<Config>`

用途不是直接跑，而是把**搜索参数层**和**kernel 实现层**对接起来。

### 8.1 预期接法

后续真实 kernel 可以定义：

```cpp
struct MyGemmConfig {
  static constexpr int kWarpCount = 8;
  static constexpr int kPipelineStages = 4;
  static constexpr auto kLayoutA = cuda_case::search::SharedMemoryLayout::kSwizzle128B;
  static constexpr auto kLayoutB = cuda_case::search::SharedMemoryLayout::kSwizzle128B;
  static constexpr bool kUseTma = true;
  static constexpr bool kUseAsyncCopy = true;
};
```

然后在 kernel 内通过 `GemmKernelTemplate<MyGemmConfig>` 统一访问这些 constexpr 参数。

这一步能让**搜索器输出**直接成为**模板实例输入**。

---

## 9. 对自动搜索工厂的意义

这份搜索空间定义解决了三件关键事：

1. **把“调 kernel”变成结构化搜索问题**  
   不再靠手写 if-else 试参数，而是变成标准候选集合。

2. **把硬件知识前移到搜索空间层**  
   Ampere/Hopper 的能力边界先剪枝，再编译 benchmark。

3. **为后续 agent/autotuner 留出统一接口**  
   agent 只需要：
   - 读取硬件能力
   - 枚举候选
   - 过滤非法组合
   - 编译运行
   - 写回结果

---

## 10. 下一步建议

### P0

- 增加 `KernelSearchProblem`：把 M/N/K、head_dim、stride、layout、dtype 作为问题描述输入
- 增加 `ScoreConfig(...)`：在真实 benchmark 前先做静态排序（occupancy、reuse、vector width）
- 增加 `SerializeConfig(...)`：将 config 转成 JSON / CSV，便于结果持久化

### P1

- 对接 CUTLASS/CuTe template 映射层
- 加入 Hopper 专用字段：cluster shape、warpgroup role、TMA multicast
- 为 Attention 增加 named barrier / split-KV combine 参数

### P2

- 把搜索空间接入 agent-driven compile/benchmark loop
- 每个候选自动产出：
  - 编译命令
  - kernel 名
  - benchmark 标签
  - correctness 配置

---

## 11. 参考来源

- FlashMLA：Hopper 上 MLA decode、Split-KV、FP8 KV cache、tile scheduler、swizzled shared layout
- CUTLASS / CuTe：CTA/Warp/Instruction 多层 tile、multistage pipeline、shared memory layout 抽象

这两类系统共同说明：**高性能 CUDA kernel 的搜索空间，核心不是“单个 tile 大小”，而是一组耦合参数**：

- tile
- warp 拓扑
- register blocking
- smem layout
- pipeline 深度
- vectorization
- scheduler
- hardware-specific feature flags

这也是 `kernel_param_space.h` 的设计中心。
