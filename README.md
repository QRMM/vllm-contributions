[English Overview](README_en.md)

# vLLM 开源贡献档案（7 个已合入 PR）· 详细版

> **维护说明**：本档案记录已合入 vllm-project/vllm main 分支的 7 个 PR。后续新增合入 PR 时，按同一结构追加卡片并更新顶部统计与全景表即可。
>
> - 精简版速查卡：[summary-short.md](./summary-short.md)
> - 单 PR 卡片：[pr-cards/](./pr-cards/)
> - 基准数据：[benchmarks/vllm/](./benchmarks/vllm/)　·　图表素材：[visuals/](./visuals/)（由 [scripts/plot_perf.py](./scripts/plot_perf.py) 生成：`python3 scripts/plot_perf.py`）
> - 面试与排障速查：[interview-playbook.md](./interview-playbook.md)
> - GPU 云实例验证手册：[runbook-gpu-testing.md](./runbook-gpu-testing.md)

## 0. 全局概览与主题聚类

**合计规模**：7 个已合入 PR，覆盖性能优化（3 个）与参数/协议校验收敛重构（4 个）两大方向。

- **主线一：GPU 采样热路径缓冲与访存优化（#71490）**
  聚焦非投机采样单 token GPU 路径，省去全 1 张量填充与 kernel 内冗余显存读取。
- **主线二：CPU 采样与后处理瓶颈消除（#70576、#70753）**
  针对独立 CPU 路径与长序列/多请求场景，消除全量历史扫描与线性退化，保留回退路径与严格数值等价性。
- **主线三：参数校验与接口契约收敛（#69334、#70512、#71022、#69793）**
  解决 Python bool 继承 int 导致的布尔值静默放行、非整浮点报错不一致及跨接口规则分散问题，形成 #69334 → #70512 → #71022 演进链与 DefaultModelLoader 边界修复。

### 性能可视化

| PR #70753 · CPUBadWords 耗时曲线 | PR #70576 · CPUPenalties fp_only 加速比 |
|---|---|
| ![70753 latency curve](./visuals/70753-latency-curve.svg) | ![70576 speedup bars](./visuals/70576-speedup-bars.svg) |

### 全景表

| # | PR | 类型 | 主题 | Merge commit | 关键结果 | 卡片 |
|---|---|---|---|---|---|---|
| 1 | #71490 | Perf | 主线一 | `a38bef8` | GPU 单 token 采样 1.22x ~ 1.88x | [卡片](./pr-cards/71490-gpu-sampler-ones-buffer.md) |
| 2 | #70576 | Perf | 主线二 | `650396c` | fp_only 最高 36.00x，27 组 out_sha256 一致 | [卡片](./pr-cards/70576-cpu-penalties-fp-only.md) |
| 3 | #70753 | Perf | 主线二 | `2dab6d9` | out_len=32000 降至 0.02x–0.03x 耗时 | [卡片](./pr-cards/70753-cpu-bad-words-suffix.md) |
| 4 | #69334 | Bugfix | 主线三 | `6b4248e` | Completion logprobs 整数校验，18 passed | [卡片](./pr-cards/69334-completion-logprobs-int.md) |
| 5 | #70512 | Bugfix | 主线三 | `37f7528` | Chat / Responses 整数校验，20 passed | [卡片](./pr-cards/70512-chat-responses-logprobs-int.md) |
| 6 | #71022 | Refactor | 主线三 | `c6b6568` | 抽离 validate_integer_input，mismatches: [] | [卡片](./pr-cards/71022-openai-integer-validation-helper.md) |
| 7 | #69793 | Bugfix | 主线三 | `8aceb97` | num_threads 拒绝 bool，CI 91 项通过 | [卡片](./pr-cards/69793-loader-num-threads-bool.md) |

## 1. PR #71490 — [Perf][V1] Avoid filling ones tensor in single-token sampler count kernel

> 主题：主线一 · GPU 采样热路径缓冲与访存优化

### 基础信息

- 合入 main（Merge commit: `a38bef8`）
- 分支 `QRMM:perf/gpu-sampler-ones-buffer`（基于 `215acf2c54`，同步 `c185634`）
- 维护者 yewentao256（Peter）Approve，Buildkite CI #110341（231 项检查）通过后合并

### 痛点

非投机采样单 token GPU 路径（`Sampler.__call__`）每次通过 `new_ones` 分配并填充全 1 张量，随后 Triton kernel 仍需读取该缓冲区，产生多余填充与访存开销。

### 改动（+38 / -3 LOC）

- `vllm/v1/worker/gpu/input_batch.py`：`_get_num_sampled_and_rejected_kernel` 新增编译期常量 `IS_SINGLE_TOKEN: tl.constexpr`，为 True 时静态置 `num_sampled = 1` 并跳过输入计数张量读取；`get_num_sampled_and_rejected` 新增 `single_token: bool = False`。
- `vllm/v1/worker/gpu/sample/sampler.py`：`Sampler.__call__` 改用 `sl.new_empty(n)` 替代 `new_ones` 并传入 `single_token=True`。
- `tests/v1/worker/test_gpu_input_batch_v2.py`：补充单 token kernel 单测；`RejectionSampler` 与 CPU runner 保持隔离。

### 验证与数据

- 环境：AutoDL 容器（NVIDIA RTX PRO 6000，Python 3.12.3，PyTorch 2.14.0+cu130）。
- batch=1~2048 整体加速 **1.22x ~ 1.88x**（典型区间由 3.98–4.16 μs 降至 2.32–2.33 μs，即 1.71x–1.79x；单点如 batch=1 约 1.54x，batch=8 达 1.88x）。
- 单测、`vllm bench serve`、`vllm bench latency` 与 `lm_eval` 均通过。

### 协作与排障

- 按评审精简测试体量。
- 面对 #109999（ZMQ 超时、`VllmConfig` 校验报错）与 #110145（`ErgoMegaMoEExperts.__init__` 缺参），先做调用链隔离分析，再比对父提交 `215acf2c54` 在 main 上的 #109997 复现记录，确认属上游 pre-existing failure 后同步 main 重跑通过，避免盲目修改重置 Approve。

> 独立卡片：[pr-cards/71490-gpu-sampler-ones-buffer.md](./pr-cards/71490-gpu-sampler-ones-buffer.md)

---

## 2. PR #70576 — [Perf][CPU] Add fast path for frequency/presence-only penalties in CPUPenalties

> 主题：主线二 · CPU 采样与后处理瓶颈消除

### 基础信息

- 合入 `vllm-project:main`（Merge commit: `650396c`）
- 分支 `QRMM:perf/cpu-penalties-fp-only`
- 获 yewentao256 Approve，Buildkite CI #109194（86 checks passed）

### 痛点

`CPUPenalties.apply()` 在仅启用 `frequency_penalty` / `presence_penalty`（`repetition_penalty == 1.0`，fp_only）时，仍对整条历史序列（prompt + output）做去重扫描，长 prompt 或大 batch 下开销放大。

### 改动

- `vllm/v1/worker/cpu/logits_processors.py`（核心逻辑约 30 行）：`CPUPenalties.apply()` 入口检测整批满足 `repetition_penalty == 1.0` 时走 fast path，跳过整条历史去重扫描，仅基于已统计 output token 频次计算；mixed 或 rep_all 安全回退原完整路径。
- `tests/v1/worker/cpu/test_cpu_logits_processors.py`：补充 fast-path 等价性（`match_reference[1.0]`）、多请求行独立性（`keep_request_rows_independent`）与 slot 复用清理（`clear_reused_slot`）单测。

### 验证与数据

环境：Apple Silicon macOS（arm64），torch=2.15.0，threads=4，vocab=151936，output_len=256，warmup=3，iters=20；覆盖 3 场景 × bs ∈ {1, 16, 64} × prompt ∈ {128, 2048, 8192} 共 27 组配置。

fp_only（median_ms，base → pr）：

| bs \ prompt | 128 | 2048 | 8192 |
|---|---|---|---|
| 1 | 0.052 → 0.036（1.44x） | 0.081 → 0.034（2.38x） | 0.345 → 0.032（10.78x） |
| 16 | 0.461 → 0.193（2.39x） | 1.643 → 0.204（8.05x） | 5.340 → 0.199（26.83x） |
| 64 | 1.681 → 0.661（2.54x） | 6.523 → 0.646（10.10x） | 23.402 → 0.650（**36.00x**） |

![PR #70576 fp_only 加速比柱状图](./visuals/70576-speedup-bars.svg)

- 27 组配置 `out_sha256` 逐位一致。
- mixed 基本持平（如 bs=64, prompt=8192 为 23.458 vs 23.482 ms），rep_all（bs=1）仅增约 3–5 μs。

### 协作与排障

- 精简改动至约 30 行并明确披露纯 Torch 微基准范围与非目标路径开销。
- CI #109194 显示 `Passed in 1h 12m and blocked` 时，深入 CPU -> Arm CPU Tests Shard 3/3（amzn/arm64）日志逐行确认用例真实 PASSED 而非跳过。

> 独立卡片：[pr-cards/70576-cpu-penalties-fp-only.md](./pr-cards/70576-cpu-penalties-fp-only.md)

---

## 3. PR #70753 — [Perf][CPU] Only extract required history suffix in CPUBadWords

> 主题：主线二 · CPU 采样与后处理瓶颈消除

### 基础信息

- 合入 `vllm-project:main`（Merge commit: `2dab6d9`）
- 分支 `perf/cpu-bad-words-suffix`（最终提交 `e07182397b`）
- Buildkite CI #109375 通过

### 痛点

非 x86、无 Triton 独立 CPU 后端下，`CPUBadWords` decode 每步提取并切片完整已生成输出历史做前缀匹配，导致耗时随 out_len 线性恶化。

### 改动

净改动 54 LOC（+37 / -17）。

- `vllm/v1/worker/cpu/logits_processors.py`（+12 / -11）：对最大长度 $K_{\max}$ 的禁用词集合，仅切片满足最大前缀所需的 committed-output 后缀（最多回看 $P_{\max} = K_{\max} - 1$ 个 token），将历史提取开销从随 out_len 线性增长收敛为近似常数级；`add_request` 预缓存不可变 tuple 前缀并去掉冗余长度守卫，保留 slot 复用清理、committed + expanded 多行拼接及 -1 行跳过语义。
- `tests/v1/worker/cpu/test_cpu_logits_processors.py`（+25 / -6）：删除独立文件 `test_cpu_bad_words_python.py`（-84 行），将 7 条 bad_words 用例并入现有套件。

### 验证与数据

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

![PR #70753 单步 apply 耗时曲线（main vs head）](./visuals/70753-latency-curve.svg)

### 协作与排障

- 按 yewentao256 建议删独立测试文件并收敛 diff 至 54 LOC。
- 评论贴出未经修饰的完整原始终端输出。
- 在 Arm CPU Tests Shard 3/3（amzn/arm64）逐条核验 7 条用例 PASSED。

> 独立卡片：[pr-cards/70753-cpu-bad-words-suffix.md](./pr-cards/70753-cpu-bad-words-suffix.md)

---

## 4. PR #69334 — [Bugfix][Frontend] Reject non-integer logprobs values in CompletionRequest

> 主题：主线三 · 参数校验与接口契约收敛（#69334 → #70512 → #71022 链路起点）

### 基础信息

- 2026-11-28 由 vllm-bot squash 合入 `vllm-project:main`（Merge commit: `6b4248ecf24eee659d35b041d9a84d0eedcd73ed`）
- 分支 `QRMM:fix/completion-logprobs-int`（13 commits）
- 获 DarkLight1337 批准，95 checks passed
- 为 #69334 → #70512 → #71022 链路起点

### 痛点

Python 中 `bool` 继承自 `int`，原 `mode="before"` 校验仅拦截非 `(int, float)`，导致 `True`/`False` 被 Pydantic 转为 1/0；`1.5` 报 Pydantic 原生 `ValidationError` 而非 `VLLMValidationError`；`-0.5` 走到范围检查报出 `"logprobs must be a positive value or -1."`。

### 改动（4 个文件，+20 / -3）

- `vllm/entrypoints/openai/completion/protocol.py`（+6 / -1）：`CompletionRequest.check_logprobs`（`mode="before"`）同时拦截 `bool` 与非整值 float（`not field_value.is_integer()`），统一抛 `VLLMValidationError(f"{field_name} must be an integer.", ...)`。
- 测试改动：
  - `test_completion_error.py`（+12）新增 8 组参数化用例；
  - `test_completion_with_prompt_embeds.py`（+1 / -1）将 `"prompt_logprobs": True` 改为 `1`；
  - `test_sagemaker_stateful_sessions.py`（+1 / -1）将 `"logprobs": False` 改为 `0`。

### 验证与数据

- `probe.py` 对比显示合入后 `True`、`False`、`1.5`、`-0.5`、`"2"` 统一返回 `VLLMValidationError: ... must be an integer.`，合法值与 `-2` 范围检查行为保留。
- 新测在修改前树跑出 8 failed, 10 passed，合入后 18 passed。

### 协作与排障

定位出 SageMaker 与 prompt_embeds 存量测试因误传 bool 触发 400，修正后保障测试走到各自目标断言路径（后续迁至 `tests/entrypoints/e2e/...` 改动保留）。

> 独立卡片：[pr-cards/69334-completion-logprobs-int.md](./pr-cards/69334-completion-logprobs-int.md)

---

## 5. PR #70512 — [Bugfix][OpenAI] Validate integer logprobs across Chat and Responses APIs

> 主题：主线三 · 参数校验与接口契约收敛（#69334 → #70512 → #71022）

### 基础信息

- 2026-12-01 由 vllm-bot squash 合入 `vllm-project:main`（Merge commit: `37f7528f91731b1ea3986a05fb48917795def6e9`）
- 分支 `QRMM:fix/chat-logprobs-int`（4 commits）
- 获 chrikrah 与 DarkLight1337 批准，Buildkite #106714 重试通过（16 checks passed）
- 合入原独立提交 #70563，后续由 #71022 抽离为公共函数

### 痛点

- Chat 侧 `prompt_logprobs` / `top_logprobs` 存在 bool 变 1/0、`1.5` 报 Pydantic 错、`-0.5` 报范围错问题；
- Responses 侧 `top_logprobs` 缺前置整数校验，还会把 `"2"` 转为 `2`（与 Chat 不一致）。

### 改动（4 个文件，+57 / -1）

- `vllm/entrypoints/openai/chat_completion/protocol.py`（+6 / -1）：扩展 `mode="before"` 拦截 bool 与非整 float。
- `vllm/entrypoints/openai/responses/protocol.py`（+16）：新增 `_validate_top_logprobs`（`mode="before"`）统一拦截非法输入并抛 `VLLMValidationError`。
- `tests/entrypoints/openai/chat_completion/test_chat_error.py`（+11）与 `tests/entrypoints/openai/responses/test_protocol.py`（+24）：补充正反例参数化测试。

### 验证与数据

- 修改前树跑新测试 13 failed, 7 passed，合入后 20 passed（新增 18 + 原有 2）。
- 非法输入统一报 `VLLMValidationError ... must be an integer.`，`2.0` 仍接收为 `2`。

### 协作与排障

- 按 DarkLight1337 建议并入 #70563 统一跑 CI 与评审。
- Buildkite #106509 出现 2 项无关失败后合入 main 并 `/ci retry`（#106714）通过。

> 独立卡片：[pr-cards/70512-chat-responses-logprobs-int.md](./pr-cards/70512-chat-responses-logprobs-int.md)

---

## 6. PR #71022 — [Refactor][OpenAI] Extract shared integer input validation helper

> 主题：主线三 · 参数校验与接口契约收敛（#69334 → #70512 → #71022）

### 基础信息

- 2026-12-02 由 vllm-bot squash 合入 `vllm-project:main`（Merge commit: `c6b6568856d4eea14956af0e70746651c775402f`）
- 分支 `QRMM:refactor/openai-integer-validation`（6 commits，最终 head `1f358b15df`）
- 获 DarkLight1337 批准

### 痛点

Chat、Completion、Responses 三处 `mode="before"` 校验逻辑与 `VLLMValidationError` 构造重复，分散维护易漏改。

### 改动（5 个文件，+53 / -36）

- `vllm/entrypoints/openai/utils.py`（+20）：新增 `validate_integer_input(value, field_name)`，放行 `None`、非 bool 的 int 及满足 `math.isfinite(value) and value.is_integer()` 的 float，其余抛 `VLLMValidationError`，原样返回合法值。
- 三大协议复用：精简 `chat_completion/protocol.py`、`completion/protocol.py` 为单行调用与 `responses/protocol.py` 的 `_validate_top_logprobs`。
- 测试与迁移：新增 `tests/entrypoints/openai/test_utils.py`（+27），后经 #73017 迁至 `tests/entrypoints/unit_tests/openai/test_utils.py`。

### 验证与数据

- 纯重构无性能基准。
- 29 类输入逐项比对 `mismatches: []` 零差异。
- 迁移后本地单测 15 passed（缺 meteorjson 的部分环境用例未收集）。

### 协作与排障

按 DarkLight1337 反馈定位于 `utils.py`（`eee75ee752`），保留带反引号错误格式与各端点特有边界/联动规则。

> 独立卡片：[pr-cards/71022-openai-integer-validation-helper.md](./pr-cards/71022-openai-integer-validation-helper.md)

---

## 7. PR #69793 — [Bugfix] Reject boolean values for model loader num_threads

> 主题：主线三 · 参数校验与接口契约收敛（DefaultModelLoader 边界修复）

### 基础信息

- 合入 `vllm-project:main`（Merge commit: `8aceb97`）
- 分支 `qrmm/loader-num-threads-bool`
- 经 yewentao256 审核打上 `ready` 标签并运行 Buildkite CI #106435（91 checks passed）后合并

### 痛点

`DefaultModelLoader.__init__` 原条件 `isinstance(num_threads, int) and num_threads > 0` 会把 `num_threads=True` 当成 1 放行。

### 改动（1 个文件，+3 / -1）

- `vllm/model_executor/model_loader/default_loader.py` 增加 `and not isinstance(num_threads, bool)`，传入 `True` 时抛出 `ValueError`，其余值原有行为不变。

### 验证与数据

- 无性能加速比指标。
- 本地运行 `.venv/bin/python -m pytest tests/model_executor/model_loader/test_registry.py -v` 结果 `10 passed, 1 warning in 0.98s`。
- Buildkite CI #106435 通过 91 项检查。

### 协作与排障

- 首版（`fad0c0ecb5`）在 `test_registry.py` 增补 2 条测试，review 阶段经 `a483a65`（Co-authored-by: Wentao Ye）回退测试改动，最终保留最小改动合入。
- 针对 fork 仓库默认关闭自动审查与全量 CI，经维护者打标并 `/ci run` 完成闭环。

> 独立卡片：[pr-cards/69793-loader-num-threads-bool.md](./pr-cards/69793-loader-num-threads-bool.md)

---

