# PR #71490 — [Perf][V1] Avoid filling ones tensor in single-token sampler count kernel

> 主题：主线一 · GPU 采样热路径缓冲与访存优化

## 基础信息

- 合入 main（Merge commit: `a38bef8`）
- 分支 `QRMM:perf/gpu-sampler-ones-buffer`（基于 `215acf2c54`，同步 `c185634`）
- 维护者 yewentao256（Peter）Approve，Buildkite CI #110341（231 项检查）通过后合并

## 痛点

非投机采样单 token GPU 路径（`Sampler.__call__`）每次通过 `new_ones` 分配并填充全 1 张量，随后 Triton kernel 仍需读取该缓冲区，产生多余填充与访存开销。

## 改动（+38 / -3 LOC）

- `vllm/v1/worker/gpu/input_batch.py`：`_get_num_sampled_and_rejected_kernel` 新增编译期常量 `IS_SINGLE_TOKEN: tl.constexpr`，为 True 时静态置 `num_sampled = 1` 并跳过输入计数张量读取；`get_num_sampled_and_rejected` 新增 `single_token: bool = False`。
- `vllm/v1/worker/gpu/sample/sampler.py`：`Sampler.__call__` 改用 `sl.new_empty(n)` 替代 `new_ones` 并传入 `single_token=True`。
- `tests/v1/worker/test_gpu_input_batch_v2.py`：补充单 token kernel 单测；`RejectionSampler` 与 CPU runner 保持隔离。

## 验证与数据

- 环境：AutoDL 容器（NVIDIA RTX PRO 6000，Python 3.12.3，PyTorch 2.14.0+cu130）。
- batch=1~2048 整体加速 **1.22x ~ 1.88x**（典型区间由 3.98–4.16 μs 降至 2.32–2.33 μs，即 1.71x–1.79x；单点如 batch=1 约 1.54x，batch=8 达 1.88x）。
- 单测、`vllm bench serve`、`vllm bench latency` 与 `lm_eval` 均通过。

## 协作与排障

- 按评审精简测试体量。
- 面对 #109999（ZMQ 超时、`VllmConfig` 校验报错）与 #110145（`ErgoMegaMoEExperts.__init__` 缺参），先做调用链隔离分析，再比对父提交 `215acf2c54` 在 main 上的 #109997 复现记录，确认属上游 pre-existing failure 后同步 main 重跑通过，避免盲目修改重置 Approve。
