# Benchmark 自动化流水线设计

## 目标

围绕 `cudaCase` 建立一条可重复执行的自动化链路：

1. **代码生成**：kernel template → 具体 `.cu` 文件
2. **编译**：`cmake + nvcc`
3. **运行 benchmark**：本地或 H800 远程执行
4. **结果收集**：时间、TFLOPS、带宽利用率、正确性
5. **结果入库**：JSON + SQLite
6. **异常兜底**：编译失败、运行时报错、超时、JSON 解析失败

产物脚本：`src/search/benchmark_pipeline.py`

---

## 设计原则（参考 Karpathy autoresearch）

参考 `autoresearch`，这里采用同样的实验自动化范式，但适配 CUDA 场景：

### 1. 固定实验入口

像 autoresearch 固定 `train.py` 一样，我们固定流水线入口：

```bash
python3 src/search/benchmark_pipeline.py --config configs/benchmark_pipeline.h800.json
```

这样实验循环能被 agent 或 cron 稳定调用。

### 2. 单次实验完整闭环

一次 run 必须完整记录：

- 生成了哪些代码
- 用什么参数编译
- 跑了哪些 benchmark
- 结果是否正确
- 失败发生在哪一步

对应脚本输出中会有：

- `steps[]`
- `benchmarks[]`
- `error`
- `status`

### 3. 结果可比、可追溯

每次实验都会生成：

- `artifacts/benchmark_runs/<run_id>.json`
- `artifacts/benchmark_runs/results.sqlite`

这与 autoresearch 的 `results.tsv` 思路一致，只是这里扩展为结构化存储，便于后续做：

- 最优 kernel 选择
- 参数搜索排名
- HTML 汇报
- 回归检测

### 4. 错误不是中断点，而是实验结果

编译失败、超时、运行错误都应被视作“实验样本”。

脚本会把失败信息写入：

- `runs.error_step`
- `runs.error_message`
- JSON 里的 `error.stdout/stderr`

这样搜索器可以自动跳过坏配置，而不是人工介入后丢失上下文。

---

## 流水线架构

```text
GenerationTask[]
    ↓
SyncTask[]（可选，推送到远端 H800）
    ↓
BuildTask
    ↓
BenchmarkTask[]
    ↓
JSON / SQLite ResultStore
```

核心对象：

- `PipelineConfig`：总配置
- `GenerationTask`：模板生成任务
- `SyncTask`：本地 → 远端同步任务
- `BuildTask`：CMake/NVCC 编译任务
- `BenchmarkTask`：benchmark 执行项
- `ResultStore`：结果落盘与建表
- `BenchmarkPipeline`：编排器

---

## 脚本能力说明

## 1. 代码生成

通过 `generation[]` 定义模板替换：

```json
{
  "template": "templates/gemm/kernel_template.cu",
  "output": "generated/gemm/gemm_128x128_bf16.cu",
  "replacements": {
    "TILE_M": 128,
    "TILE_N": 128,
    "STAGES": 3
  }
}
```

替换规则为：

- 模板占位符：`{{KEY}}`
- 输出文件自动创建父目录

适合后续自动搜索：

- tile size
- warp 布局
- stage 数
- 数据类型
- epilogue fusion 开关

## 2. 本地/远端编译

### 本地模式

默认使用：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### 远端 H800 模式

如果配置了 `remote`，则通过 `ssh` 执行命令：

- `ssh`：远端编译/运行
- `scp`：同步生成文件或拉回产物

当前脚本支持：

- 指定 `host/user/port`
- 指定 `remote_workdir`
- 指定 `identity_file`
- 追加 `ssh_options`

这适合当前已知 H800 机器：远端工作目录固定，脚本在本地发起编排。

## 3. benchmark 运行

每个 `BenchmarkTask` 描述一个可执行 benchmark：

```json
{
  "name": "benchmark_gemm_wmma",
  "executable": "./build/benchmarks/benchmark_gemm_wmma",
  "args": ["--json"],
  "timeout_sec": 900,
  "tags": {
    "family": "gemm",
    "precision": "bf16"
  }
}
```

脚本执行后：

- 优先从 stdout 里提取 JSON 数组/对象
- 若无法提取 JSON，则仍保留原始 stdout/stderr
- 自动推断正确性：`PASS / FAIL / ERROR`

## 4. 结果入库

### JSON

每次 run 会落一个完整 JSON：

- 实验元数据
- 每个步骤的耗时
- benchmark 结果
- 失败上下文

### SQLite

当前建了两张表：

#### `runs`

记录一次完整流水线执行：

- `run_id`
- `pipeline_name`
- `target_device`
- `status`
- `started_at / finished_at`
- `error_step / error_message`

#### `benchmark_results`

记录拆开的 benchmark 结果行：

- `benchmark_name`
- `kernel_name`
- `problem_shape`
- `time_ms_*`
- `tflops`
- `bandwidth_gbs`
- `bandwidth_util`
- `compute_util`
- `correctness`

后续可以直接做 SQL 排序：

```sql
SELECT benchmark_name, kernel_name, problem_shape, tflops
FROM benchmark_results
WHERE correctness = 'pass'
ORDER BY tflops DESC
LIMIT 20;
```

---

## 错误处理策略

## 1. 编译失败

触发点：

- CMake configure 失败
- `cmake --build` 失败
- NVCC 编译错误

处理方式：

- 抛出 `CommandExecutionError`
- 记录 `step=cmake-configure` 或 `step=cmake-build`
- 保存 `stdout/stderr`
- run 状态写成 `failed`

## 2. 运行时错误

触发点：

- benchmark 退出码非 0
- CUDA runtime/cublas error
- ssh/scp 调用失败

处理方式：

- 统一归类为 `CommandExecutionError`
- 保留退出码与命令
- 写回 JSON/SQLite

## 3. 超时

每个 build / benchmark 都有 `timeout_sec`。

超时后：

- 中断 subprocess
- 返回“步骤超时”错误
- 将已有 stdout/stderr 一并写入结果

这适合 CUDA 搜索场景里的坏 kernel：

- 死循环
- launch hang
- 极慢配置

## 4. JSON 解析失败

有些 benchmark 会先打印 GPU 信息，再打印 JSON；也有些旧程序只打印文本。

脚本策略：

- 从 stdout 尾部反向扫描 JSON 片段
- 若解析失败，不让整个 run 失败
- 仍保存原始输出，correctness 标记为 `pass/fail/unknown`

---

## 默认流水线

不传 `--config` 时，脚本会使用默认流水线，编译并运行现有 GEMM 相关 benchmark：

- `benchmark_gemm`
- `benchmark_cublas_baseline`
- `benchmark_gemm_wmma`
- `benchmark_gemm_level3`

命令：

```bash
python3 src/search/benchmark_pipeline.py
```

这适合作为最小可用版本验证。

---

## H800 配置示例

先生成示例配置：

```bash
python3 src/search/benchmark_pipeline.py \
  --write-example-config configs/benchmark_pipeline.h800.json
```

然后按实际机器信息修改，例如：

```json
{
  "name": "h800-benchmark-pipeline",
  "project_root": ".",
  "target_device": "H800",
  "remote": {
    "host": "connect.westb.seetacloud.com",
    "user": "root",
    "port": 47264,
    "remote_workdir": "/home/ubuntu/work/cudaCase"
  },
  "build": {
    "build_dir": "build",
    "build_type": "Release",
    "cmake_configure_args": [
      "-DCUDA_CASE_CUDA_ARCHITECTURES=90",
      "-DCUDA_CASE_BUILD_BENCHMARKS=ON"
    ],
    "targets": [
      "benchmark_gemm",
      "benchmark_gemm_wmma",
      "benchmark_gemm_level3"
    ]
  },
  "benchmarks": [
    {
      "name": "benchmark_gemm_wmma",
      "executable": "./build/benchmarks/benchmark_gemm_wmma",
      "args": ["--json"],
      "timeout_sec": 900,
      "tags": {
        "kernel_family": "gemm",
        "precision": "bf16"
      }
    }
  ]
}
```

执行：

```bash
python3 src/search/benchmark_pipeline.py --config configs/benchmark_pipeline.h800.json
```

---

## 与自动搜索器的衔接方式

这个脚本本身不负责“搜索策略”，它负责把实验闭环标准化。

后续搜索器只需要负责两件事：

1. 生成新的模板替换参数
2. 调用本脚本执行一次 run

推荐上层循环：

```text
候选参数生成
  ↓
写入 generation 配置
  ↓
benchmark_pipeline.py
  ↓
读 SQLite/JSON 结果
  ↓
保留最优配置 / 淘汰失败配置
  ↓
继续下一轮
```

这和 autoresearch 的：

```text
改代码 → 跑实验 → 记录结果 → 保留/回退
```

是同一个闭环，只是这里把训练替换成了 CUDA 编译与 benchmark。

---

## 后续建议

下一步建议按优先级推进：

### P0

- 接入 attention / fp8 benchmark 到 `PipelineConfig.benchmarks`
- 增加 `git_commit / git_diff / hostname / gpu_name` 元数据采集
- 增加远端结果回传（例如把远端 JSON 拉回本地归档）

### P1

- 增加参数搜索批量模式：一次配置里描述多个候选 kernel
- 增加 best-result 汇总 SQL / HTML 生成
- 增加回归检测：同一 shape 下性能下降自动标红

### P2

- 将 pipeline 作为 hourly report 的数据源
- 对接 agent loop：自动生成候选 → 跑 H800 → 产出 HTML 汇报
- 扩展到 CUTLASS / Triton / PyTorch extension 的统一评测入口

---

## 快速检查命令

打印默认配置：

```bash
python3 src/search/benchmark_pipeline.py --print-default-config
```

语法检查：

```bash
python3 -m py_compile src/search/benchmark_pipeline.py
```

运行默认流水线：

```bash
python3 src/search/benchmark_pipeline.py
```

---

## 总结

当前实现已经把 CUDA benchmark 自动化链路里的关键骨架补齐：

- 有编排器
- 有本地/远端执行抽象
- 有模板生成入口
- 有 benchmark 结果解析
- 有 JSON/SQLite 入库
- 有失败/超时兜底

这足够作为后续 **H800 CUDA 算子自动搜索工厂** 的底座。
