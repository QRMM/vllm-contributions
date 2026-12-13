# PR #71022 — [Refactor][OpenAI] Extract shared integer input validation helper

> 主题：主线三 · 参数校验与接口契约收敛（#69334 → #70512 → #71022）

## 基础信息

- 2026-12-02 由 vllm-bot squash 合入 `vllm-project:main`（Merge commit: `c6b6568856d4eea14956af0e70746651c775402f`）
- 分支 `QRMM:refactor/openai-integer-validation`（6 commits，最终 head `1f358b15df`）
- 获 DarkLight1337 批准

## 痛点

Chat、Completion、Responses 三处 `mode="before"` 校验逻辑与 `VLLMValidationError` 构造重复，分散维护易漏改。

## 改动（5 个文件，+53 / -36）

- `vllm/entrypoints/openai/utils.py`（+20）：新增 `validate_integer_input(value, field_name)`，放行 `None`、非 bool 的 int 及满足 `math.isfinite(value) and value.is_integer()` 的 float，其余抛 `VLLMValidationError`，原样返回合法值。
- 三大协议复用：精简 `chat_completion/protocol.py`、`completion/protocol.py` 为单行调用与 `responses/protocol.py` 的 `_validate_top_logprobs`。
- 测试与迁移：新增 `tests/entrypoints/openai/test_utils.py`（+27），后经 #73017 迁至 `tests/entrypoints/unit_tests/openai/test_utils.py`。

## 验证与数据

- 纯重构无性能基准。
- 29 类输入逐项比对 `mismatches: []` 零差异。
- 迁移后本地单测 15 passed（缺 meteorjson 的部分环境用例未收集）。

## 协作与排障

按 DarkLight1337 反馈定位于 `utils.py`（`eee75ee752`），保留带反引号错误格式与各端点特有边界/联动规则。
