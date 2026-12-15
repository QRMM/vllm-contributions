# GPU 云实例环境构建与 vLLM PR 验证 Runbook

> **适用场景**：在云端 GPU 实例（如 AutoDL NVIDIA RTX PRO 6000，常见栈为 Python 3.12.3 + PyTorch `2.14.0+cu130`）上验证 vLLM 改动、跑微基准与端到端评测，并留存可直接贴入 PR 评论的原始日志。日常看代码、改文档或纯 CPU 逻辑开发仍在本地 MacBook Air（`darwin_arm64`）完成，降低云算力成本。

## 纯 Python 修改的标准极速路径（固定顺序，绝不绕远路）

当 PR 仅涉及 Python / Triton 代码修改（无需改动 C++/CUDA 扩展）时，严格按以下 3 步顺序执行：

1. **预编译可编辑安装（不走本地 `build_ext` 全量编译）**
   * 直接复用预编译二进制完成可编辑安装，避免触发耗时的本地 C++/CUDA 全量编译：
     ```bash
     VLLM_USE_PRECOMPILED=1 uv pip install --no-build-isolation --no-deps -e .
     ```
2. **一次性按 `requirements/` 补齐依赖（杜绝逐个 `ModuleNotFoundError` 排查）**
   * 过滤掉环境中已装好的 `torch`、`triton`、`nvidia-*` 等底层包后，整份安装 `requirements/common.txt` 以及本次验证所需的测试/评测依赖（如 `requirements/test.txt`、`lm_eval` 等），一次性把运行与测试依赖补齐，不要跑一次报错再逐个 `uv pip install` 补包。
     ```bash
     grep -Ev '^(torch|triton|nvidia-)' requirements/common.txt > /tmp/vllm-common-filtered.txt
     uv pip install -r /tmp/vllm-common-filtered.txt
     # 按需补齐测试/评测依赖（同样过滤底层包或直接安装 pytest / lm_eval 等）
     ```
3. **固定四层验证顺序**
   * 严格按以下顺序逐层推进，前一层通过后再进入下一层：
     `定向 pytest` -> `微基准与数值等价性` -> `vllm bench serve` / `vllm bench latency` -> `lm_eval`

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

---

## 六、实战沉淀：AutoDL RTX PRO 6000 预编译验证流程与复用模板

> **实测环境**：AutoDL · NVIDIA RTX PRO 6000 Blackwell Server Edition / CUDA 13.0 / Python 3.12.3 / PyTorch `2.14.0+cu130`

### 1. 关键避坑点

1. **跳过本地 C++/CUDA/Rust 源码编译，直接走预编译轮子**
   * 设置 `VLLM_USE_PRECOMPILED=1`、`SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0.dev0`、`VCS_VERSIONING_PRETEND_VERSION=0.0.0.dev0`，配合 `uv pip install -v --python /root/.venv/bin/python --no-build-isolation --no-deps -e .`，避免在容器内长时间编译 C++/CUDA 或触发 Rust 构建。
2. **保护已有 `torch` / `triton` / `nvidia-*` 环境不被覆盖**
   * 过滤 `requirements/common.txt` 中的 `torch|triton|torchvision|torchaudio|nvidia-|xformers|flashinfer` 生成 `/root/autodl-tmp/common-nontorch.txt`，再按需单独安装缺失轮子（如 `flashinfer-python==0.7.7`、`pynvml`、`nvidia-ml-py`、`torchvision`、`lm-eval==0.4.13`），避免重装或破坏现有 `2.14.0+cu130` 栈。
3. **指定大容量盘缓存与 copy 模式**
   * 将 `TMPDIR` 和 `UV_CACHE_DIR` 指向 `/root/autodl-tmp/...`，并设置 `UV_LINK_MODE=copy`，缓解系统盘空间压力并避免跨文件系统硬链接报错。
4. **国内网络拉取 HuggingFace 模型/数据集走镜像**
   * `vllm bench latency` 与 `lm_eval` 阶段加上 `HF_ENDPOINT=https://hf-mirror.com` 及 `HF_HUB_DOWNLOAD_TIMEOUT=15`，避免直连超时；同时注意 `--load-format dummy` 属于冒烟/通路验证，`lm_eval` 跑出 0 分是随机权重下的预期结果。
5. **微秒级测量的正常波动**
   * 几微秒（`~1.3–8 μs`）级别的切片 vs `arange` 测量受 CUDA Event 粒度、Host launch 开销与容器宿主机负载影响，跨次运行存在轻微抖动，重点关注数值等价性（`equal=True`）与整体加速倍数区间。
6. **关机止损**
   * 验证与日志落盘完成后及时关机/释放实例，避免闲置计费。

### 2. 可直接复用的成功命令与关键结果

#### （1）环境与预编译可编辑安装

```bash
cd /root/vllm
export PATH="/root/.venv/bin:/root/.local/bin:$PATH"
export TMPDIR="/root/autodl-tmp/tmp"
export UV_CACHE_DIR="/root/autodl-tmp/uv-cache"
export UV_LINK_MODE=copy
mkdir -p "$TMPDIR" "$UV_CACHE_DIR"

SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0.dev0 \
VCS_VERSIONING_PRETEND_VERSION=0.0.0.dev0 \
VLLM_USE_PRECOMPILED=1 \
UV_NO_PROGRESS=1 \
uv pip install -v --python /root/.venv/bin/python --no-build-isolation --no-deps -e .

grep -vE '^(torch|triton|torchvision|torchaudio|nvidia-|xformers|flashinfer)' requirements/common.txt \
  > /root/autodl-tmp/common-nontorch.txt

UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=2 UV_NO_PROGRESS=1 \
uv pip install --python /root/.venv/bin/python \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  -r /root/autodl-tmp/common-nontorch.txt \
  flashinfer-python --no-deps && \
UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=2 UV_NO_PROGRESS=1 \
uv pip install --python /root/.venv/bin/python \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  pynvml nvidia-ml-py torchvision --no-deps
```

* **结果**：安装为 `vllm==0.0.0.dev0+precompiled`（跳过本地 Rust 与 C++/CUDA 编译），关键依赖包括 `flashinfer-python==0.7.7`、`pynvml==13.0.1`、`nvidia-ml-py==13.620.70`、`torchvision==0.29.2`、`lm-eval==0.4.13`。

#### （2）定向 `pytest`

```bash
/root/.venv/bin/pytest tests/v1/worker/test_gpu_input_batch_v2.py \
  -k "cu_num_logits or num_logits or input_batch" -v | cat

/root/.venv/bin/pytest tests/v1/worker/test_gpu_model_runner_v2.py \
  -k "cu_num_logits or num_logits" -v | cat
```

* **结果**：`test_gpu_input_batch_v2.py` 命中 `16 passed`（首轮 `4.73s`，复现轮 `4.00s`）；`test_gpu_model_runner_v2.py` `45 deselected in 0.82s`。

#### （3）数值等价性与 CUDA Event 微基准（`bench_cu_num_logits.py`）

```bash
cat <<'EOF' > /root/autodl-tmp/bench_cu_num_logits.py
import time
import torch


def main():
    assert torch.cuda.is_available(), "CUDA is required"
    device = torch.device("cuda")
    prop = torch.cuda.get_device_properties(device)
    print(f"Device: {prop.name}, PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}")

    max_reqs = 2048
    persistent_buf = torch.arange(max_reqs + 1, device=device, dtype=torch.int32)
    sizes = [1, 4, 16, 32, 64, 128, 256, 512, 1024, 2048]

    all_equal = True
    for n in sizes:
        ref = torch.arange(n + 1, device=device, dtype=torch.int32)
        got = persistent_buf[: n + 1]
        equal = torch.equal(ref, got)
        all_equal = all_equal and equal
        print(f"num_reqs={n:4d} | equal={equal} | shape={tuple(got.shape)}")
    assert all_equal, "Numerical equivalence check failed"

    warmup = 200
    iters = 2000
    print("\nnum_reqs | arange (us) | persistent_slice (us) | speedup")
    print("-" * 58)
    for n in sizes:
        for _ in range(warmup):
            _ = torch.arange(n + 1, device=device, dtype=torch.int32)
            _ = persistent_buf[: n + 1]
        torch.cuda.synchronize()

        start_ref = torch.cuda.Event(enable_timing=True)
        end_ref = torch.cuda.Event(enable_timing=True)
        start_ref.record()
        for _ in range(iters):
            _ = torch.arange(n + 1, device=device, dtype=torch.int32)
        end_ref.record()
        torch.cuda.synchronize()
        ref_us = (start_ref.elapsed_time(end_ref) * 1000.0) / iters

        start_new = torch.cuda.Event(enable_timing=True)
        end_new = torch.cuda.Event(enable_timing=True)
        start_new.record()
        for _ in range(iters):
            _ = persistent_buf[: n + 1]
        end_new.record()
        torch.cuda.synchronize()
        new_us = (start_new.elapsed_time(end_new) * 1000.0) / iters

        speedup = ref_us / new_us if new_us > 0 else float("inf")
        print(f"{n:8d} | {ref_us:11.3f} | {new_us:21.3f} | {speedup:6.2f}x")


if __name__ == "__main__":
    main()
EOF

/root/.venv/bin/python /root/autodl-tmp/bench_cu_num_logits.py \
  2>&1 | tee /root/autodl-tmp/bench_cu_num_logits.log | cat
```

* **结果**：`num_reqs` `1..2048` 全部 `equal=True`；切片耗时约 `1.35–1.54 μs`，对比 `torch.arange`（约 `6.17–8.20 μs`）稳定获得约 **`4.26x–5.59x`** 加速（最新记录 `4.30x–5.53x`）。

#### （4）端到端延迟基准（`vllm bench latency`）

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DOWNLOAD_TIMEOUT=15

/root/.venv/bin/vllm bench latency \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --load-format dummy \
  --enforce-eager \
  --batch-size 16 \
  --input-len 128 \
  --output-len 16 \
  --num-iters-warmup 2 \
  --num-iters 5 \
  2>&1 | tee /root/autodl-tmp/vllm-bench.log | cat
```

* **结果**：Avg latency 约 `0.240s`（最新记录 `0.2398s`，p50 `0.2395s`、p90 `0.2415s`、p99 `0.2416s`）。

#### （5）评测通路冒烟（`lm_eval`）

```bash
/root/.venv/bin/lm_eval \
  --model vllm \
  --model_args pretrained=Qwen/Qwen2.5-0.5B-Instruct,load_format=dummy,enforce_eager=True,dtype=bfloat16 \
  --tasks gsm8k \
  --limit 5 \
  --batch_size 16 \
  2>&1 | tee /root/autodl-tmp/lm-eval.log | cat
```

* **结果**：`gsm8k`（`--limit 5`）`flexible-extract` 与 `strict-match` 的 `exact_match` 均为 `0 (± 0)`，两轮复现结果一致。
