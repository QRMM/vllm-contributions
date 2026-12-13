# 精简版：投递 / 面试速查卡（7 个合入 PR）

> 详细版见 [README.md](./README.md)，单 PR 卡片见 [pr-cards/](./pr-cards/)。

## 开源履历一句话总览

累计合入 vllm-project/vllm main 分支 **7 个 PR**，横跨 GPU 采样热路径、CPU 采样/后处理长序列与高频路径、OpenAI/Loader 输入校验与重构治理；所有变更均附带等价性/回归测试、微基准或端到端验证及 CI 排障记录。

## 核心量化战绩

- **[#71490](./pr-cards/71490-gpu-sampler-ones-buffer.md)（GPU 单 token 采样计数核）**：`IS_SINGLE_TOKEN: tl.constexpr` + `new_empty` 省去填充与读访存，RTX PRO 6000（batch=1~2048）整体 **1.22x~1.88x** 加速，通过 `vllm bench` 与 `lm_eval` 验证。
- **[#70576](./pr-cards/70576-cpu-penalties-fp-only.md)（CPUPenalties fp_only 快路径）**：跳过全量历史去重扫描并保留回退，27 组配置 `out_sha256` 逐位一致，fp_only 最高 **36.00x**（23.402 → 0.650 ms at bs=64, prompt=8192）。
- **[#70753](./pr-cards/70753-cpu-bad-words-suffix.md)（CPUBadWords 历史后缀裁剪）**：只取最大前缀所需后缀（$K_{\max}-1$）并预缓存 tuple 前缀，净 54 LOC，20,000 组随机 batch fuzzing + 6 类变异测试全过，out_len=32000 单步耗时由 224.76–238.73 μs 降至 **3.83–7.78 μs（0.02x–0.03x）**。
- **[#69334](./pr-cards/69334-completion-logprobs-int.md) → [#70512](./pr-cards/70512-chat-responses-logprobs-int.md) → [#71022](./pr-cards/71022-openai-integer-validation-helper.md)（OpenAI 整数校验与公共 helper 抽离）**：修复 bool 静默转 int 与非整浮点报错不一致，覆盖 Completion / Chat / Responses 并抽离 `validate_integer_input`（29 类输入比对 `mismatches: []` 零差异）。
- **[#69793](./pr-cards/69793-loader-num-threads-bool.md)（DefaultModelLoader num_threads 布尔值拦截）**：+3 / -1 行补充 `not isinstance(num_threads, bool)`，修正 `True` 误放行问题，`test_registry.py` 10 passed、CI #106435 91 项通过。
