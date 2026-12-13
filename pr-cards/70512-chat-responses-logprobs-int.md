# PR #70512 — [Bugfix][OpenAI] Validate integer logprobs across Chat and Responses APIs

> 主题：主线三 · 参数校验与接口契约收敛（#69334 → #70512 → #71022）

## 基础信息

- 2026-12-01 由 vllm-bot squash 合入 `vllm-project:main`（Merge commit: `37f7528f91731b1ea3986a05fb48917795def6e9`）
- 分支 `QRMM:fix/chat-logprobs-int`（4 commits）
- 获 chrikrah 与 DarkLight1337 批准，Buildkite #106714 重试通过（16 checks passed）
- 合入原独立提交 #70563，后续由 #71022 抽离为公共函数

## 痛点

- Chat 侧 `prompt_logprobs` / `top_logprobs` 存在 bool 变 1/0、`1.5` 报 Pydantic 错、`-0.5` 报范围错问题；
- Responses 侧 `top_logprobs` 缺前置整数校验，还会把 `"2"` 转为 `2`（与 Chat 不一致）。

## 改动（4 个文件，+57 / -1）

- `vllm/entrypoints/openai/chat_completion/protocol.py`（+6 / -1）：扩展 `mode="before"` 拦截 bool 与非整 float。
- `vllm/entrypoints/openai/responses/protocol.py`（+16）：新增 `_validate_top_logprobs`（`mode="before"`）统一拦截非法输入并抛 `VLLMValidationError`。
- `tests/entrypoints/openai/chat_completion/test_chat_error.py`（+11）与 `tests/entrypoints/openai/responses/test_protocol.py`（+24）：补充正反例参数化测试。

## 验证与数据

- 修改前树跑新测试 13 failed, 7 passed，合入后 20 passed（新增 18 + 原有 2）。
- 非法输入统一报 `VLLMValidationError ... must be an integer.`，`2.0` 仍接收为 `2`。

## 协作与排障

- 按 DarkLight1337 建议并入 #70563 统一跑 CI 与评审。
- Buildkite #106509 出现 2 项无关失败后合入 main 并 `/ci retry`（#106714）通过。
