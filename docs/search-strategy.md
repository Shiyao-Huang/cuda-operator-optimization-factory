# CUDA 算子自动搜索策略设计

> 文件对应实现：`src/search/search_engine.cu`
> 更新时间：2026-04-25
> 目标：给定搜索空间定义，自动搜索出当前 GPU / 当前算子下更优的 kernel 配置。

---

## 1. 设计目标

本搜索框架面向 CUDA kernel autotuning，聚焦以下能力：

1. **统一搜索入口**：输入搜索空间，输出最优 kernel 配置。
2. **多策略可切换**：支持网格搜索、随机搜索、贝叶斯优化、进化搜索。
3. **时间预算优先**：参考 Karpathy `autoresearch` 的“**固定 5 分钟实验预算**”范式。
4. **可恢复**：支持 `checkpoint/resume`，允许中断后继续搜索。
5. **先做框架，后接真实 kernel**：当前实现先提供一个可运行的 demo objective；后续可无缝替换为真实 benchmark 回调。

---

## 2. 核心思想

### 2.1 为什么需要多种搜索策略

不同算子、不同搜索空间，适合的策略不同：

| 策略 | 适用场景 | 优点 | 局限 |
|---|---|---|---|
| 网格搜索 | 参数空间很小 | 完整覆盖，结果稳定 | 维度稍大就爆炸 |
| 随机搜索 | 中大搜索空间 | 实现简单，单位时间收益高 | 不能利用历史信息 |
| 贝叶斯优化 | 代价高、试验预算少 | 能利用历史观测，少样本下更高效 | 实现复杂，对 surrogate 敏感 |
| 进化搜索 | 离散空间、组合空间 | 擅长探索复杂非凸空间 | 参数较多，需要控制种群质量 |

所以工程上不应只押注一种方法，而应让搜索框架支持**按空间规模 / 时间预算 / kernel 类型动态切换**。

### 2.2 对 Karpathy autoresearch 范式的借鉴

本实现直接吸收 autoresearch 的 3 个关键做法：

1. **固定时间预算**：不追求“搜完所有配置”，而是“在 5 分钟内找最好结果”。
2. **每次试验都是可比较单元**：每个 candidate 都得到统一 score。
3. **中断可恢复**：实验是长流程，必须允许 agent / 机器中断后恢复。

对 CUDA autotuning 来说，一个 trial 可以对应：

- 生成 kernel 配置
- 编译 / 运行 benchmark
- 收集 `runtime / TFLOPS / bandwidth util / compute util / correctness`
- 计算统一 score
- 写 checkpoint

---

## 3. 当前实现结构

`src/search/search_engine.cu` 中主要包含：

### 3.1 SearchSpace

负责描述离散搜索空间：

- 参数名，例如 `tile_m / tile_n / num_stages / num_warps / split_k`
- 每个参数的候选集合
- 配置枚举 / 随机采样 / 交叉 / 变异
- 将配置转成签名字符串，便于去重与 checkpoint

### 3.2 SearchEngine

统一执行入口：

- `RunGrid`
- `RunRandom`
- `RunBayes`
- `RunEvolution`

并统一处理：

- 时间预算截止
- 最大 trial 数限制
- 结果缓存
- best config 更新
- checkpoint 定期写盘
- resume 加载历史记录

### 3.3 Objective 抽象

当前文件中提供了 `DemoObjective`，它是一个**模拟 H800 上 GEMM-like kernel 行为**的 surrogate objective，用来证明搜索框架本身已经可运行。

后续接真实 kernel 时，只需要把这个回调替换成：

```cpp
EvaluationResult RealObjective(const KernelConfig& cfg, const SearchSpace& space) {
  // 1. 根据 cfg 生成 kernel launch/config 宏参数
  // 2. 编译或直接 dispatch 目标 kernel
  // 3. 调 benchmark
  // 4. 收集 runtime, TFLOPS, bandwidth util, correctness
  // 5. 组装 EvaluationResult 返回
}
```

也就是说，**搜索框架与被搜索 kernel 已解耦**。

---

## 4. 四种策略实现说明

## 4.1 网格搜索 Grid Search

特点：

- 使用全枚举遍历整个离散空间
- 仅适用于参数空间很小的情况
- 结果最稳定，可作为“oracle-lite”参考

适用：

- 参数维度 <= 4
- 每维取值数不大
- 希望离线一次性扫全空间

不适用：

- `tile × warp × stage × split_k × vectorized load × swizzle ...` 这种多维组合空间

---

## 4.2 随机搜索 Random Search

特点：

- 从未访问配置里均匀随机采样
- 成本最低，鲁棒性高
- 在早期探索阶段通常比“手工规则搜索”更有效

适用：

- 初始 baseline
- 大空间快速试水
- 时间非常紧时的默认保底策略

工程建议：

- 可先随机搜索 32~128 次，快速摸到热点区域
- 其结果可作为后续贝叶斯 / 进化搜索的 warm start

---

## 4.3 贝叶斯优化 Bayes Search

当前实现使用的是**轻量 surrogate + UCB acquisition**：

1. 先随机 warmup 若干次
2. 根据历史观测构造 RBF 风格 surrogate
3. 对候选点计算：

```text
acquisition = mean + beta * sigma
```

其中：

- `mean`：候选点预测收益
- `sigma`：候选点不确定性
- `beta`：探索/利用平衡项

这不是依赖外部库的完整 Gaussian Process，但在离散 kernel 调参场景里已经具备了“**用历史结果指导后续采样**”的关键能力。

适用：

- 单次 trial 昂贵
- 预算很少（例如 20~80 次）
- 搜索空间虽大，但局部结构较平滑

后续可升级方向：

- 替换为真正的 GP / TPE / Tree-structured Parzen Estimator
- 引入 correctness 失败惩罚与 compile fail 先验
- 加入 multi-objective acquisition（吞吐 / 带宽 / 精度）

---

## 4.4 进化搜索 Evolution Search

当前实现是标准遗传式流程：

1. 随机初始化种群
2. 保留 elite
3. tournament selection
4. uniform crossover
5. mutation
6. 重复迭代直到预算耗尽

适用：

- 高维离散空间
- 参数之间耦合强
- 存在大量局部最优

典型适配参数：

- tile size
- num warps
- pipeline stages
- split-k
- vectorized load width
- swizzle / layout mode

这是 CUDA autotuning 很自然的搜索方式，因为 kernel 配置本身就很像“离散基因”。

---

## 5. checkpoint / resume 设计

当前实现默认把搜索历史写到：

```text
reports/search/<strategy>.ckpt.tsv
```

每条记录包含：

- iteration
- strategy
- config indices
- score
- runtime_ms
- throughput
- bandwidth_util
- compute_util
- valid
- note

恢复时：

- 读取历史记录
- 恢复已评估 config cache
- 恢复 best config / best score
- 继续搜索未访问点

优点：

1. 不依赖 JSON 库，便于在纯 C++/CUDA 项目里快速集成
2. 文本可读，方便排查 trial 历史
3. 对 agent 中断、SSH 断连、机器重启更友好

---

## 6. 统一 score 设计建议

真实 kernel 接入时，不建议只看单个指标，例如只看 runtime。建议统一成复合 score，例如：

```text
score = throughput
      + α * bandwidth_util
      + β * compute_util
      - γ * correctness_penalty
      - δ * compile_failure_penalty
```

其中：

- **memory-bound 算子**：增大 `α`
- **compute-bound 算子**：增大 `β`
- **数值敏感算子**：增大 correctness penalty

这样才能贴合用户提出的最终目标：

- memory-bound 时尽量打满 HBM
- compute-bound 时尽量打满 Tensor Core 吞吐

---

## 7. 从 demo 走向真实 autotuning 的接入路径

建议下一步按下面顺序落地：

### 第一步：接 GEMM autotuning

将搜索空间映射到：

- `tile_m`
- `tile_n`
- `block_k`
- `num_warps`
- `num_stages`
- `split_k`
- `vector_bytes`

objective 则调用：

- 本仓库已有 GEMM kernel
- benchmark runner
- correctness check

### 第二步：接 Attention autotuning

搜索项包括：

- block size
- q/k/v tile
- stage 数
- online softmax 分块方式
- shared memory / register staging 参数

### 第三步：接 FP8 / MLA / Fusion

重点把搜索器与以下真实目标对接：

- 精度约束
- cache 命中行为
- HBM / Tensor Core 双约束
- kernel fusion 的 launch overhead 收益

---

## 8. 推荐使用方式

### 8.1 全策略快速对比

```bash
./search_engine --mode all --max-trials 48 --time-budget 300
```

### 8.2 单策略运行

```bash
./search_engine --strategy random --max-trials 64 --time-budget 300
./search_engine --strategy bayes --max-trials 48 --time-budget 300
./search_engine --strategy evolution --max-trials 64 --time-budget 300
```

### 8.3 断点恢复

```bash
./search_engine --strategy bayes \
  --max-trials 80 \
  --time-budget 300 \
  --checkpoint reports/search/bayes.ckpt.tsv \
  --resume
```

---

## 9. 当前版本的边界

当前版本已经完成：

- 搜索空间抽象
- 四种搜索策略
- checkpoint/resume
- 5 分钟预算控制
- demo objective 验证框架闭环

当前版本尚未完成：

- 与真实 CUDA kernel benchmark 自动编译/运行联动
- 多目标 Pareto 前沿搜索
- 针对 compile fail / correctness fail 的智能约束建模
- 跨 GPU 的历史经验迁移

---

## 10. Legion First：搜索策略的核心不是框架，而是 Agent Legion

根据用户最新纠正，**真正的搜索策略不是某个固定的 grid / bayes / evolution 实现**，而是由多个 agent 组成的 Legion：

- agent 读取 benchmark / correctness / NCU 结果
- agent 判断当前瓶颈属于 memory-bound 还是 compute-bound
- agent 决定下一轮改 tile / warp / stage / layout / pipeline / 数值格式 / kernel 结构
- agent 触发编译、运行、评估、记录
- agent 之间比较方案、继承有效策略、淘汰失败路径

因此，`search_engine.cu` 的定位需要重新明确：

- **它不是最终的大脑**
- **它是 Legion 可调用的底层实验工具**
- **真正的大脑是会协作、会反思、会持续迭代的 agent 集群**

### 10.1 分层理解

可以把系统分成三层：

1. **Tool Layer（工具层）**
   - `search_engine.cu`
   - benchmark pipeline
   - compile/run/profile 脚本
   - checkpoint / results / wiki

2. **Strategy Layer（策略层）**
   - 单个 agent 的局部判断逻辑
   - 例如：发现 occupancy 不足 → 优先减小 shared memory pressure
   - 例如：发现 Tensor Core 利用率极低 → 优先尝试 WGMMA / BF16 / FP8 路线

3. **Legion Layer（核心层）**
   - 多 agent 并行探索不同优化路径
   - 共享经验、保留成功策略、淘汰失败变体
   - 持续演化 genome / protocol / search policy

用户强调的“不要被框架限制”，本质上就是要求把**策略权**交给 agent，而不是锁死在单一算法中。

### 10.2 这四种静态算法现在的正确定位

当前已经实现的 4 类静态算法仍然有价值，但它们应当被降级为 Legion 的**工具能力**：

- Grid Search：作为小空间穷举器
- Random Search：作为冷启动探测器
- Bayes Search：作为少样本利用器
- Evolution Search：作为离散组合空间的变异器

也就是说，未来更合理的调用方式不是：

> 系统固定使用某一种搜索算法

而是：

> agent 根据当前实验阶段主动选择工具：先 random 探热点，再 evolution 扩展，再用 bayes 精修

### 10.3 面向用户愿景的下一步

如果要贴近“算法 + 硬件 → 持续优化 CUDA 算子”的终极目标，后续应把搜索策略继续升级为：

- agent-native optimize loop
- NCU-driven bottleneck reasoning
- strategy memory（记录哪些优化在什么硬件/算子上有效）
- multi-agent parallel trial scheduling
- genome evolution / role specialization

届时，`search_engine.cu` 负责**执行试验**，而 Legion 负责**决定试验**。

## 10. 总结

这次实现的重点不是“再写一个 benchmark”，而是先把**自动搜索引擎骨架**搭起来：

- 能描述搜索空间
- 能切换搜索策略
- 能在固定预算内自动探索
- 能持久化和恢复
- 能为真实 CUDA kernel autotuning 留出标准接入口

它和仓库里已有 GEMM / Attention / FP8 kernel 的关系是：

> 这些 kernel 提供“被搜索对象”，`search_engine.cu` 提供“搜索控制器”。

下一步只要把 objective 替换成真实 benchmark 调用，就能从“demo 搜索器”推进到“面向 H800 的算子优化工厂”。
