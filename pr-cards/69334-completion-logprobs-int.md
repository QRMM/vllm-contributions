# PR #69334 — [Bugfix][Frontend] Reject non-integer logprobs values in CompletionRequest

> 主题：主线三 · 参数校验与接口契约收敛（#69334 → #70512 → #71022 链路起点）

## 基础信息

- 2026-11-28 由 vllm-bot squash 合入 `vllm-project:main`（Merge commit: `6b4248ecf24eee659d35b041d9a84d0eedcd73ed`）
- 分支 `QRMM:fix/completion-logprobs-int`（13 commits）
- 获 DarkLight1337 批准，95 checks passed
- 为 #69334 → #70512 → #71022 链路起点

## 痛点

Python 中 `bool` 继承自 `int`，原 `mode="before"` 校验仅拦截非 `(int, float)`，导致 `True`/`False` 被 Pydantic 转为 1/0；`1.5` 报 Pydantic 原生 `ValidationError` 而非 `VLLMValidationError`；`-0.5` 走到范围检查报出 `"logprobs must be a positive value or -1."`。

## 改动（4 个文件，+20 / -3）

- `vllm/entrypoints/openai/completion/protocol.py`（+6 / -1）：`CompletionRequest.check_logprobs`（`mode="before"`）同时拦截 `bool` 与非整值 float（`not field_value.is_integer()`），统一抛 `VLLMValidationError(f"{field_name} must be an integer.", ...)`。
- 测试改动：
  - `test_completion_error.py`（+12）新增 8 组参数化用例；
  - `test_completion_with_prompt_embeds.py`（+1 / -1）将 `"prompt_logprobs": True` 改为 `1`；
  - `test_sagemaker_stateful_sessions.py`（+1 / -1）将 `"logprobs": False` 改为 `0`。

## 验证与数据

- `probe.py` 对比显示合入后 `True`、`False`、`1.5`、`-0.5`、`"2"` 统一返回 `VLLMValidationError: ... must be an integer.`，合法值与 `-2` 范围检查行为保留。
- 新测在修改前树跑出 8 failed, 10 passed，合入后 18 passed。

## 协作与排障

定位出 SageMaker 与 prompt_embeds 存量测试因误传 bool 触发 400，修正后保障测试走到各自目标断言路径（后续迁至 `tests/entrypoints/e2e/...` 改动保留）。
