# PR #70576 — [Perf][CPU] Add fast path for frequency/presence-only penalties in CPUPenalties

> 主题：主线二 · CPU 采样与后处理瓶颈消除

## 基础信息

- 合入 `vllm-project:main`（Merge commit: `650396c`）
- 分支 `QRMM:perf/cpu-penalties-fp-only`
- 获 yewentao256 Approve，Buildkite CI #109194（86 checks passed）

## 痛点

`CPUPenalties.apply()` 在仅启用 `frequency_penalty` / `presence_penalty`（`repetition_penalty == 1.0`，fp_only）时，仍对整条历史序列（prompt + output）做去重扫描，长 prompt 或大 batch 下开销放大。

## 改动

- `vllm/v1/worker/cpu/logits_processors.py`（核心逻辑约 30 行）：`CPUPenalties.apply()` 入口检测整批满足 `repetition_penalty == 1.0` 时走 fast path，跳过整条历史去重扫描，仅基于已统计 output token 频次计算；mixed 或 rep_all 安全回退原完整路径。
- `tests/v1/worker/cpu/test_cpu_logits_processors.py`：补充 fast-path 等价性（`match_reference[1.0]`）、多请求行独立性（`keep_request_rows_independent`）与 slot 复用清理（`clear_reused_slot`）单测。

## 验证与数据

环境：Apple Silicon macOS（arm64），torch=2.15.0，threads=4，vocab=151936，output_len=256，warmup=3，iters=20；覆盖 3 场景 × bs ∈ {1, 16, 64} × prompt ∈ {128, 2048, 8192} 共 27 组配置。

fp_only（median_ms，base → pr）：

| bs \ prompt | 128 | 2048 | 8192 |
|---|---|---|---|
| 1 | 0.052 → 0.036（1.44x） | 0.081 → 0.034（2.38x） | 0.345 → 0.032（10.78x） |
| 16 | 0.461 → 0.193（2.39x） | 1.643 → 0.204（8.05x） | 5.340 → 0.199（26.83x） |
| 64 | 1.681 → 0.661（2.54x） | 6.523 → 0.646（10.10x） | 23.402 → 0.650（**36.00x**） |

![PR #70576 fp_only 加速比柱状图](../visuals/70576-speedup-bars.svg)

> 图表由 [`scripts/plot_perf.py`](../scripts/plot_perf.py) 从上表自动生成。

- 27 组配置 `out_sha256` 逐位一致。
- mixed 基本持平（如 bs=64, prompt=8192 为 23.458 vs 23.482 ms），rep_all（bs=1）仅增约 3–5 μs。

## 协作与排障

- 精简改动至约 30 行并明确披露纯 Torch 微基准范围与非目标路径开销。
- CI #109194 显示 `Passed in 1h 12m and blocked` 时，深入 CPU -> Arm CPU Tests Shard 3/3（amzn/arm64）日志逐行确认用例真实 PASSED 而非跳过。
