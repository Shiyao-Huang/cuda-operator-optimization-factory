# cudaCase

CUDA 算子优化项目基础骨架：

- `CMakeLists.txt`：CUDA 12.x + sm_80/sm_90 构建配置
- `include/cuda_utils/`：类型、错误检查、warp 原语、GPU timer
- `src/hello_cuda.cu`：最小可运行 CUDA 示例
- `tests/smoke_test.cu`：向量加法 smoke test
- `benchmarks/benchmark_smoke.cu`：基于 `cudaEvent` 的 benchmark 样例，支持 CSV / JSON 输出
- `src/kernels/`：后续 GEMM / Attention / FP8 / fusion kernel 的落点目录

下一步可在 `src/kernels/` 中继续接入 Tensor Core GEMM、FlashAttention-style kernel、FP8 量化与 fusion 示例。
