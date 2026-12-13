# PR #70753 — [Perf][CPU] Only extract required history suffix in CPUBadWords

> 主题：主线二 · CPU 采样与后处理瓶颈消除

## 基础信息

- 合入 `vllm-project:main`（Merge commit: `2dab6d9`）
- 分支 `perf/cpu-bad-words-suffix`（最终提交 `e07182397b`）
- Buildkite CI #109375 通过

## 痛点

非 x86、无 Triton 独立 CPU 后端下，`CPUBadWords` decode 每步提取并切片完整已生成输出历史做前缀匹配，导致耗时随 out_len 线性恶化。

## 改动

净改动 54 LOC（+37 / -17）。

- `vllm/v1/worker/cpu/logits_processors.py`（+12 / -11）：对最大长度 $K_{\max}$ 的禁用词集合，仅切片满足最大前缀所需的 committed-output 后缀（最多回看 $P_{\max} = K_{\max} - 1$ 个 token），将历史提取开销从随 out_len 线性增长收敛为近似常数级；`add_request` 预缓存不可变 tuple 前缀并去掉冗余长度守卫，保留 slot 复用清理、committed + expanded 多行拼接及 -1 行跳过语义。
- `tests/v1/worker/cpu/test_cpu_logits_processors.py`（+25 / -6）：删除独立文件 `test_cpu_bad_words_python.py`（-84 行），将 7 条 bad_words 用例并入现有套件。

## 验证与数据

- 环境：macOS darwin_arm64，torch 2.15.0，threads=1，单请求单行 decode；覆盖 out_len ∈ {128, 1024, 8192, 32000} × n_bw ∈ {1, 16, 128} × max_pfx ∈ {0, 3, 7}。
- 注入单测（main/pr/head 均 11 passed）、20,000 组随机 batch 差分 fuzzing（70226 masked entries 逐位一致）及 6 类边界/状态变异测试全部检出 FAILED。

单步 apply 耗时（main → head）：

| out_len | 配置 1 | 配置 2 | 配置 3 |
|---|---|---|---|
| 128 | 5.08 → 3.72 μs（0.73x） | 5.90 → 3.93 μs（0.66x） | 18.26 → 7.63 μs（0.42x） |
| 1024 | 11.09 → 3.67 μs（0.33x） | 12.03 → 3.88 μs（0.32x） | 25.00 → 7.66 μs（0.31x） |
| 8192 | 61.45 → 3.79 μs（0.06x） | 62.05 → 3.92 μs（0.06x） | 75.38 → 7.66 μs（0.10x） |
| 32000 | 224.76 → 3.83 μs（0.02x） | 227.30 → 3.95 μs（0.02x） | 238.73 → 7.78 μs（0.03x） |

> 注：原始记录每个 out_len 给出 3 组数据，未逐一标注对应的 n_bw / max_pfx 组合，表中以“配置 1/2/3”按原顺序列出。

out_len 增至 32k 时 head 稳定在 3.67–7.78 μs。

![PR #70753 单步 apply 耗时曲线（main vs head）](../visuals/70753-latency-curve.svg)

> 图表由 [`scripts/plot_perf.py`](../scripts/plot_perf.py) 从上表自动生成。

## 协作与排障

- 按 yewentao256 建议删独立测试文件并收敛 diff 至 54 LOC。
- 评论贴出未经修饰的完整原始终端输出。
- 在 Arm CPU Tests Shard 3/3（amzn/arm64）逐条核验 7 条用例 PASSED。
