# GPU 云实例环境构建与 vLLM PR 验证 Runbook

> **适用场景**：在云端 GPU 实例（如 AutoDL NVIDIA RTX PRO 6000，常见栈为 Python 3.12.3 + PyTorch `2.14.0+cu130`）上验证 vLLM 改动、跑微基准与端到端评测，并留存可直接贴入 PR 评论的原始日志。日常看代码、改文档或纯 CPU 逻辑开发仍在本地 MacBook Air（`darwin_arm64`）完成，降低云算力成本。

## 一、开机与基础底座对齐（10 分钟内完成）

1. **核对显卡驱动与 PyTorch/CUDA 基线**
   * 进容器第一时间检查显卡状态、驱动及 PyTorch/CUDA 版本是否与目标 `vllm` 版本对齐，防止因 `torch` 版本错配（例如旧版本 `torch` 对接新版 `vllm`）导致 `torch.ops._C` 算子缺失（如 `cutlass_scaled_mm_supports_fp8`、`get_cuda_view_from_cpu_tensor`、`rotary_embedding`、`dynamic_scaled_fp8_quant`、`dynamic_per_token_scaled_fp8_quant`、`silu_and_mul`、`fused_add_rms_norm` 等）。
   * 优先选择版本匹配的镜像或轮子/预编译包方案，减少重编 C++/CUDA 扩展的时间消耗。

2. **统一使用 `uv` 管理 `/root/.venv`**
   * 固定在 `/root/.venv` 虚拟环境中通过 `uv` 装包与隔离依赖，避免污染系统 Python。
   * 若遇到 `pip` 或 `tenacity` 等依赖缺失或冲突，优先在 `/root/.venv` 内用 `uv` 补齐，不要在系统环境随意安装包。

## 二、拉取代码与可编辑安装（防断连 + 快迭代）

1. **稳健克隆与分支拉取（防 `RPC failed` / `early EOF`）**
   * `vllm` 仓库体积大，网络波动时直接完整克隆容易出现 `RPC failed` 或 `early EOF`。
   * 可先浅克隆（如 `--depth=1`）或分步 `fetch` 目标 PR 分支，遇到断连及时重试，确认本地分支与远端 commit 对齐。

2. **可编辑安装与测试/评测依赖预检**
   * 在 `/root/.venv` 下完成 `vllm` 可编辑安装（按仓库规范处理构建隔离与依赖），使修改 `vllm/v1/...` 下的 Python/Triton 代码时无需每次全量重编 C++ 扩展。
   * 跑 `pytest`、`vllm bench` 或 `lm_eval` 前先检查导入是否顺畅；若遇到 `cpuinfo`、`tvm_ffi` 等缺失导致 `pytest` 收集阶段报错，提前补齐对应依赖，避免卡在 import 阶段。

## 三、分层验证流水线（先快后慢、先等价再性能）

严格按四层推进，确认底层正确与正向收益后再上重型任务：

1. **第 1 层：定向单元测试**
   * 只跑与当前 PR 直接相关的 `pytest` 用例（例如 `test_gpu_input_batch_v2.py` 中的 `test_single_token_sampled_counts_ignore_stale_buffer` 或 `test_gpu_rejection_sampler_chunking.py`），快速验证功能与边界。
2. **第 2 层：数值等价性与输出校验**
   * 覆盖多个 batch size / shape，对比改动前后输出数值或校验摘要（如 `out_sha256` / 数值容差），确认无 stale buffer 残留或意外精度偏移。
3. **第 3 层：微基准测试（Micro-benchmark）**
   * 固定 warm-up 轮数与统计口径，覆盖 `batch=1` 到较大 batch（如 `1..2048`）区间，记录单步/单次延迟（`μs`/`ms`）与加速比，观察小 batch 与大 batch 的差异。
4. **第 4 层：端到端基准与任务评测**
   * 微基准有明确收益后，再执行 `vllm bench latency`、`vllm bench serve` 以及 `lm_eval`（如 `gsm8k`）验证真实推理链路与任务表现。
   * 完整保留复现命令与未修饰的原始终端输出（按 maintainer 规范避免用 AI 汇总表替代原始日志），便于贴入 PR 评论。

## 四、防踩坑与成本控制清单

* **按验证窗口启停实例**：拿到关键测试日志与基准数据后及时停机/释放实例，日常代码梳理与文档维护留在本地 MacBook Air。
* **先看分支与 Review 状态再动手**：切分支、合 `main` 或补提交前先核对 `git status` 与当前分支；若 PR 已获 maintainer `Approve`，避免无意义的额外 commit 导致评审状态重置。
* **先分清“环境/依赖错”还是“代码错”**：遇到 `ModuleNotFoundError`、缺少 `torch.ops._C` 符号或网络下载超时，优先排查环境与依赖版本匹配度，不盲目改业务代码去迁就环境问题。

## 五、每次开机的 4 步速查 Checklist

1. 检查显卡与 PyTorch/CUDA：`nvidia-smi` 与 `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`
2. 激活并核对 `/root/.venv` 与 `uv` 依赖（含 `vllm` 及 `pytest` / `lm_eval` 所需包）
3. 按 `定向 pytest -> 等价性校验 -> 微基准 -> vllm bench / lm_eval` 顺序执行并保存原始终端日志
4. 确认日志齐备后及时停机/释放 GPU 实例
