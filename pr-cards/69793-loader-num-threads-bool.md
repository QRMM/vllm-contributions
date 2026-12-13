# PR #69793 — [Bugfix] Reject boolean values for model loader num_threads

> 主题：主线三 · 参数校验与接口契约收敛（DefaultModelLoader 边界修复）

## 基础信息

- 合入 `vllm-project:main`（Merge commit: `8aceb97`）
- 分支 `qrmm/loader-num-threads-bool`
- 经 yewentao256 审核打上 `ready` 标签并运行 Buildkite CI #106435（91 checks passed）后合并

## 痛点

`DefaultModelLoader.__init__` 原条件 `isinstance(num_threads, int) and num_threads > 0` 会把 `num_threads=True` 当成 1 放行。

## 改动（1 个文件，+3 / -1）

- `vllm/model_executor/model_loader/default_loader.py` 增加 `and not isinstance(num_threads, bool)`，传入 `True` 时抛出 `ValueError`，其余值原有行为不变。

## 验证与数据

- 无性能加速比指标。
- 本地运行 `.venv/bin/python -m pytest tests/model_executor/model_loader/test_registry.py -v` 结果 `10 passed, 1 warning in 0.98s`。
- Buildkite CI #106435 通过 91 项检查。

## 协作与排障

- 首版（`fad0c0ecb5`）在 `test_registry.py` 增补 2 条测试，review 阶段经 `a483a65`（Co-authored-by: Wentao Ye）回退测试改动，最终保留最小改动合入。
- 针对 fork 仓库默认关闭自动审查与全量 CI，经维护者打标并 `/ci run` 完成闭环。
