# 面试与排障速查清单（Interview Playbook）

> 配套资料：[README.md](./README.md)（详细版）· [summary-short.md](./summary-short.md)（精简版）· [pr-cards/](./pr-cards/)
>
> 使用方式：每题先给 **30 秒版**（结论 + 一个数字），被追问再展开 **要点**。凡是数字均可在对应 PR 卡片里溯源，不要临场发挥额外数据。

---

## 0. 开场 1 分钟自我陈述（模板）

> 我在 vLLM 主仓合入了 7 个 PR，分三条线：
> ① GPU 采样热路径（#71490），用 `tl.constexpr` 编译期特化 + `new_empty` 去掉单 token 场景的无效填充和读访存，1.22x–1.88x；
> ② CPU 后处理（#70576、#70753），把随历史长度线性增长的扫描收敛成按需计算，fp_only 最高 36x、bad_words 在 32k 输出下耗时降到原来的 2%–3%，并用 sha256 逐位比对、2 万组差分 fuzzing 和变异测试证明等价；
> ③ 输入校验（#69334 → #70512 → #71022、#69793），修掉 Python `bool` 继承 `int` 导致的静默放行，统一三个 OpenAI 接口的报错契约并抽出公共 helper。
> 共同点是：**改动小、带等价性证据、CI 失败先归因再动手**。

---

## 1. GPU 单 token 采样路径（#71490）

### Q1.1 这个 PR 解决了什么问题？（30 秒版）

非投机采样的单 token 路径里，每步都会 `new_ones` 分配并填充一个全 1 计数张量，再交给 Triton kernel 读回来——而单 token 场景下这个值恒为 1，是"已知常量"。PR 让 kernel 在编译期就知道这一点：不填充、不读取。RTX PRO 6000 上 batch=1~2048 整体 **1.22x~1.88x**（典型 3.98–4.16 μs → 2.32–2.33 μs）。

### Q1.2 为什么用 `IS_SINGLE_TOKEN: tl.constexpr`，而不是普通运行时参数 / `if` 分支？

- **`tl.constexpr` 是编译期常量**：Triton 会按其取值分别 JIT 出不同的 kernel 特化版本。`IS_SINGLE_TOKEN=True` 的版本里 `num_sampled = 1` 被静态折叠，**读取计数张量的 load 指令在生成代码中直接不存在**。
- 运行时参数 + `if`：分支仍在 kernel 里，指针参数仍需有效，编译器未必能消掉 load；GPU 上还可能带来额外寄存器/分支开销。
- 代价可控：只多一个特化版本（True/False 两份），首次编译后有缓存，不影响稳态。
- 追问"会不会触发频繁重编译？"→ 取值只有两种，且同一调用点取值固定，不会抖动。

### Q1.3 为什么 `new_ones` → `new_empty` 是安全的？

- `new_ones` = 分配 + **一次填充 kernel（写全显存）**；`new_empty` 只分配，不写。
- 安全前提：`single_token=True` 时 kernel **不再读取**这块缓冲区，内容是否初始化无关紧要。
- 面试要主动说出风险点：如果将来有别的代码读这个缓冲区就会读到垃圾值——所以改动只发生在 `Sampler.__call__` 这一处调用点，并用单测覆盖单 token kernel 行为。
- 收益来源两部分：省一次填充（写），省 kernel 内一次读（读），且都随 batch 线性，batch 越大越明显。

### Q1.4 "零侵入隔离"具体怎么做的？

- `get_num_sampled_and_rejected` 新增参数 `single_token: bool = False`，**默认值保持旧行为**，其他调用方一行不改。
- 只有 `Sampler.__call__`（非投机、单 token）显式传 `single_token=True`。
- `RejectionSampler`（投机解码，每步可能接受多 token）与 CPU runner 保持隔离、不走新分支。
- 改动规模 +38 / -3 LOC；按评审意见精简测试体量。

### Q1.5 怎么证明没影响正确性 / 端到端效果？

微基准（batch 扫描 1~2048）+ 单测 + `vllm bench serve` + `vllm bench latency` + `lm_eval` 全部通过。环境：AutoDL 容器，NVIDIA RTX PRO 6000，Python 3.12.3，PyTorch 2.14.0+cu130。

### Q1.6 CI 挂了怎么判断是不是你的锅？（上游基线交叉比对）

遇到 #109999（ZMQ 超时、`VllmConfig` 校验报错）与 #110145（`ErgoMegaMoEExperts.__init__` 缺参）时的处理流程：

1. **调用链隔离**：失败栈是否经过我改的 `input_batch.py` / `sampler.py`？——没有，ZMQ 超时、配置校验、MoE 构造参数都与采样计数 kernel 无关。
2. **找上游基线**：查我分支的父提交 `215acf2c54` 在 main 上的 CI 记录（#109997），发现同样的失败已复现 → 属于 **pre-existing failure**。
3. **同步 main 重跑**：上游修复后同步（`c185634`），CI #110341（231 项检查）通过。
4. **不盲改**：不为"让 CI 变绿"去改无关代码——那会重置已有 Approve、扩大 diff、增加评审负担。

> 一句话：**先归因、再比基线、最后同步重跑；证据贴在 PR 评论里。**

---

## 2. CPU 后处理（#70576、#70753）

### Q2.1 #70576：为什么 fp_only 可以跳过全量历史去重？

- 三种惩罚作用域不同：
  - `repetition_penalty`：作用于**出现过的 token 集合**，集合来源是 prompt + output 整条历史 → 需要对整条历史做去重。
  - `frequency_penalty` / `presence_penalty`：只依赖 **output token 的出现次数**（频次 / 是否出现）。
- 当整批 `repetition_penalty == 1.0`（乘 1 等于不惩罚），整条历史去重的结果**根本不会被用到**，属于纯浪费；只用已统计好的 output 频次即可。
- 判定粒度是**整批**：只要有一行 rep ≠ 1.0（mixed）或全批 rep（rep_all），就安全回退原完整路径——保证正确性优先，fast path 只是"可证明无副作用时的捷径"。
- 收益随 prompt 长度和 batch 放大：bs=64、prompt=8192 时 23.402 → 0.650 ms（**36.00x**）；mixed 基本持平（23.458 vs 23.482 ms），rep_all（bs=1）仅多约 3–5 μs 的判定开销。

### Q2.2 #70576 如何证明等价？

- **27 组配置**（3 场景 × bs ∈ {1,16,64} × prompt ∈ {128,2048,8192}）输出 `out_sha256` **逐位一致**——不是 allclose，是 bit-exact。
- 单测三类：fast-path 与参考实现等价（`match_reference[1.0]`）、多请求行互不干扰（`keep_request_rows_independent`）、slot 复用后状态被清理（`clear_reused_slot`）。
- 主动披露边界：这是纯 Torch 微基准，并说明了非目标路径（mixed / rep_all）的开销。

### Q2.3 #70753：为什么 bad_words 只需要 `K_max - 1` 长度的后缀？

- bad_words 的语义：长度为 K 的禁用序列 `[t1, ..., tK]`，当**最近生成的 K-1 个 token 恰好等于前缀 `[t1..t(K-1)]`** 时，下一步禁止 `tK`。
- 因此判断任何一个禁用词，最多只需要看最近 `K-1` 个 token；对整个集合，取最长禁用词 `K_max`，回看 `P_max = K_max - 1` 个 token 就足够。
- 再往前的历史**不可能**影响任何一个禁用词的匹配结果 → 切片完整历史是纯浪费，且随 out_len 线性增长。
- 效果：历史提取从 O(out_len) 收敛为近似 O(K_max)；out_len=32000 时 224.76–238.73 μs → 3.83–7.78 μs（0.02x–0.03x），head 在 128~32k 区间稳定在 3.67–7.78 μs。
- 附带优化：`add_request` 时预缓存不可变 tuple 前缀，去掉冗余长度守卫。
- 必须保住的语义：slot 复用清理、committed + expanded 多行拼接、`-1` 行跳过。

### Q2.4 #70753 用了哪些手段保证正确性？各自防什么？

| 手段 | 规模 / 结果 | 防的是什么 |
|---|---|---|
| 单测 | main / pr / head 均 11 passed | 已知用例回归 |
| 随机 batch 差分 fuzzing | 20,000 组，70226 个 masked entries 与 main 逐位一致 | 人想不到的输入组合（长度、前缀重叠、多行） |
| 变异测试 | 6 类边界/状态变异全部被检出（测试报 FAILED） | 测试本身是否"有牙齿"——故意改坏代码，测试必须能抓到 |
| ARM64 CI shard 日志 | Arm CPU Tests Shard 3/3（amzn/arm64）逐条核验 7 条用例 PASSED | 用例真的在目标平台跑了，而不是被 skip |

- 追问"变异测试是什么？"→ 人为注入边界/状态类 bug，确认测试会失败（讲解时可举"后缀少取 1 个、slot 复用未清理、`-1` 行未跳过"这类例子；**具体 6 类变异请以 PR 评论中的原始记录为准**）。**测试全绿不等于测试有效，变异被杀才说明测试能发现问题。**

### Q2.5 为什么要去 ARM64 shard 日志里逐行看？

- 这些 CPU 后处理代码只在**非 x86、无 Triton** 的独立 CPU 后端上走到，x86 shard 跑过不能代表覆盖。
- Buildkite 汇总状态可能有误导：#70576 时显示 `Passed in 1h 12m and blocked`，所以进入 CPU → Arm CPU Tests Shard 3/3 日志，**确认用例名逐条出现且为 PASSED，而不是 SKIPPED / 未收集**。
- 同样方法用于 #70753 的 7 条 bad_words 用例。

### Q2.6 评审协作上做了什么取舍？

- #70576：核心逻辑压到约 30 行，便于评审一眼看清 fast path 条件与回退。
- #70753：按 yewentao256 建议删除独立测试文件 `test_cpu_bad_words_python.py`（-84 行），7 条用例并入现有套件，净 diff 收敛到 54 LOC；评论里贴**未修饰的完整原始终端输出**，增强可信度。

---

## 3. 校验与重构（#69334、#70512、#71022、#69793）

### Q3.1 "bool 继承 int" 具体坑在哪？

```python
>>> isinstance(True, int)
True
>>> True + 1
2
```

- 任何 `isinstance(x, int)` 检查都会放行 `True/False`；Pydantic 宽松模式下 `True` 会被转成 `1`。
- 实际后果：
  - `logprobs=True` 被当成 `logprobs=1` 静默执行（#69334 / #70512）；
  - `DefaultModelLoader(num_threads=True)` 被当成 1 个线程放行（#69793）。
- 修法：先排除 bool，再判 int —— `isinstance(x, int) and not isinstance(x, bool)`。

### Q3.2 为什么一定要 `mode="before"` 前置拦截？

- Pydantic 校验分阶段：`before` 拿到的是**用户原始输入**；类型转换之后（`after`）拿到的已经是转换后的值。
- 到 after 阶段 `True` 已经变成 `1`、`"2"` 可能已变成 `2`——**信息已丢失，无法区分**。
- 前置拦截的另外两个收益：
  1. **错误类型统一**：原先 `1.5` 报 Pydantic 原生 `ValidationError`，`-0.5` 走到范围检查报 `"logprobs must be a positive value or -1."`；现在统一 `VLLMValidationError: ... must be an integer.`，客户端拿到一致的 400。
  2. **错误语义准确**：`-0.5` 的根本问题是"不是整数"，而不是"范围不对"。
- 保留的行为：合法整数、`2.0`（接收为 2）、`-2` 等仍走原有范围检查。

### Q3.3 三个 PR 的演进链怎么讲？

1. **#69334（Completion）**：`CompletionRequest.check_logprobs` 同时拦截 bool 与非整 float；新测试修改前 8 failed / 10 passed，合入后 18 passed。
2. **#70512（Chat + Responses）**：Chat 的 `prompt_logprobs`/`top_logprobs` 同样修复；Responses 的 `top_logprobs` 原本没有前置整数校验，还会把 `"2"` 转成 `2`（与 Chat 不一致）→ 新增 `_validate_top_logprobs`。修改前 13 failed / 7 passed，合入后 20 passed。按维护者建议并入 #70563 一起评审。
3. **#71022（重构）**：三处重复逻辑抽成 `vllm/entrypoints/openai/utils.py::validate_integer_input(value, field_name)`，各协议改为单行调用。

> 节奏：**先在一个端点修好并验证 → 推广到其他端点 → 出现三份重复后再抽象**，而不是一上来就做大重构。

### Q3.4 抽公共函数时如何保证"契约不变"？

- 明确契约（helper 的输入/输出行为）：
  - 放行：`None`、非 bool 的 `int`、满足 `math.isfinite(value) and value.is_integer()` 的 `float`；
  - 其余一律抛 `VLLMValidationError`；
  - **合法值原样返回**（不在 helper 里做类型转换，后续交给 Pydantic，避免改变下游行为）。
- 保留细节：带反引号的错误消息格式；**各端点特有的范围/联动规则留在各自协议里**，helper 只管"是不是整数"这一件事（单一职责）。
- 证据：**29 类输入**在重构前后逐项比对，`mismatches: []` 零差异；新增 `test_utils.py`（后经 #73017 迁至 `tests/entrypoints/unit_tests/openai/test_utils.py`），迁移后本地 15 passed。
- 放置位置按 DarkLight1337 反馈定在 `utils.py`（`eee75ee752`）。
- 纯重构：明确声明无性能基准，不夸大。

### Q3.5 存量测试为什么会被你的修复"打挂"？怎么处理？

- 收紧校验后，两个存量测试开始返回 400：
  - `test_completion_with_prompt_embeds.py` 传了 `"prompt_logprobs": True`；
  - `test_sagemaker_stateful_sessions.py` 传了 `"logprobs": False`。
- 判断：这是测试**本身误传 bool**，以前被静默转成 1/0 才"碰巧通过"——恰好印证了 bug 的存在。
- 处理：分别改为 `1` / `0`，让测试重新走到**各自真正要验证的断言路径**，而不是为了绿去放松校验。
- 后续这些测试迁到 `tests/entrypoints/e2e/...`，改动被保留。

### Q3.6 #69793 为什么最后连测试都没加？

- 改动只有 `default_loader.py` +3 / -1：条件追加 `and not isinstance(num_threads, bool)`，传 `True` 抛 `ValueError`，其他值行为不变。
- 首版（`fad0c0ecb5`）在 `test_registry.py` 加了 2 条测试；评审阶段经 `a483a65`（Co-authored-by: Wentao Ye）回退测试改动，**尊重维护者对测试套件体量的取舍**，保留最小改动合入。
- 验证：本地 `test_registry.py` 10 passed（0.98s），Buildkite CI #106435 91 项检查通过。
- 流程点：fork 仓库默认不跑自动审查和全量 CI，需要维护者打 `ready` 标签并 `/ci run`。

---

## 4. 通用排障 SOP（可迁移到任何开源 PR）

1. **读失败栈 → 画调用链**：失败点是否经过我改动的文件 / 函数？
2. **找基线**：父提交在 main 上是否同样失败？有无已知 issue / 他人 PR 复现？
3. **核实"绿"的真实性**：到目标平台 shard 日志确认用例 PASSED，而非 SKIPPED / 未收集。
4. **同步 main + `/ci retry`**：而不是在自己 PR 里修无关问题。
5. **证据上墙**：把归因过程、基线链接、原始终端输出贴进 PR 评论，降低维护者的判断成本。
6. **保护已有 Approve**：非必要不 push 新提交；必须改时说明原因。

## 5. 高频"刁钻追问"快答

| 追问 | 要点 |
|---|---|
| 36x 是不是挑了最好看的点？ | 27 组全部列出，最低 1.44x（bs=1, prompt=128）；同时披露 mixed 持平、rep_all 小幅开销；纯 Torch 微基准。 |
| 0.02x 是怎么算的？ | head / main 耗时比，越小越好；32k 时 3.83 / 224.76 ≈ 0.017。 |
| 微基准提升能代表端到端吗？ | 不能直接等同；#71490 额外跑了 `vllm bench serve/latency` 与 `lm_eval`；CPU 两个 PR 明确说明是 apply 级微基准。 |
| 为什么不直接把 bool 当 int 接受，兼容性更好？ | OpenAI 语义下 `logprobs` 是整数；静默把 `True` 当 1 会掩盖客户端 bug，且三接口行为不一致；显式 400 更可预测。 |
| `math.isfinite` 是否多余？ | `inf/nan` 的 `is_integer()` 本身就返回 False，加 `isfinite` 是把契约写明白、防御未来改动，可读性优先。 |
| 如果维护者不同意你的方案？ | 实例：按意见删独立测试文件、回退测试改动、合并 #70563、调整 helper 位置——目标是合入，不是坚持自己的写法。 |
