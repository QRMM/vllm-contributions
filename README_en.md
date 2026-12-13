[中文版](README.md)

# vLLM Open-Source Contributions — 7 Merged PRs

> A curated record of 7 pull requests merged into the `main` branch of [vllm-project/vllm](https://github.com/vllm-project/vllm), spanning GPU sampling hot paths, CPU sampling/post-processing on long sequences, and OpenAI / model-loader input validation and refactoring. Every change ships with equivalence or regression tests, micro-benchmarks or end-to-end validation, and documented CI triage.
>
> Detailed (Chinese) archive: [README.md](README.md) · Quick reference: [summary-short.md](summary-short.md) · Per-PR cards: [pr-cards/](pr-cards/) · Interview notes: [interview-playbook.md](interview-playbook.md)

## At a Glance

- **7 merged PRs**: 3 performance optimizations + 4 validation / contract-hardening changes (incl. 1 refactor).
- **Peak speedups**: up to **36.00x** (CPU penalties, fp_only), **~0.02x latency** at 32k output tokens (CPU bad words), **1.22x–1.88x** on the GPU single-token sampler path.
- **Correctness evidence**: bit-exact `out_sha256` across 27 configs, 20,000-case differential fuzzing, mutation testing, 29-input contract diff with zero mismatches.

## Overview Table

| # | PR | Type | Track | Merge commit | What changed | Key result | Card |
|---|---|---|---|---|---|---|---|
| 1 | [#71490](https://github.com/vllm-project/vllm/pull/71490) | Perf | GPU sampling | `a38bef8` | `IS_SINGLE_TOKEN: tl.constexpr` + `new_empty` instead of `new_ones` in the single-token sampler count kernel | **1.22x–1.88x** (batch 1–2048, RTX PRO 6000) | [card](pr-cards/71490-gpu-sampler-ones-buffer.md) |
| 2 | [#70576](https://github.com/vllm-project/vllm/pull/70576) | Perf | CPU post-processing | `650396c` | Fast path in `CPUPenalties.apply()` when the whole batch has `repetition_penalty == 1.0` | Up to **36.00x**; 27/27 configs bit-exact | [card](pr-cards/70576-cpu-penalties-fp-only.md) |
| 3 | [#70753](https://github.com/vllm-project/vllm/pull/70753) | Perf | CPU post-processing | `2dab6d9` | `CPUBadWords` slices only the last `K_max − 1` committed tokens; cached tuple prefixes | 224.76–238.73 μs → **3.83–7.78 μs** at out_len=32000 | [card](pr-cards/70753-cpu-bad-words-suffix.md) |
| 4 | [#69334](https://github.com/vllm-project/vllm/pull/69334) | Bugfix | Validation | `6b4248e` | `CompletionRequest` rejects `bool` and non-integer floats for logprobs in a `mode="before"` validator | 8 failed → **18 passed** | [card](pr-cards/69334-completion-logprobs-int.md) |
| 5 | [#70512](https://github.com/vllm-project/vllm/pull/70512) | Bugfix | Validation | `37f7528` | Same contract for Chat (`prompt_logprobs` / `top_logprobs`) and Responses (`top_logprobs`) | 13 failed → **20 passed** | [card](pr-cards/70512-chat-responses-logprobs-int.md) |
| 6 | [#71022](https://github.com/vllm-project/vllm/pull/71022) | Refactor | Validation | `c6b6568` | Extracted shared `validate_integer_input()` into `vllm/entrypoints/openai/utils.py` | 29 input classes, `mismatches: []` | [card](pr-cards/71022-openai-integer-validation-helper.md) |
| 7 | [#69793](https://github.com/vllm-project/vllm/pull/69793) | Bugfix | Validation | `8aceb97` | `DefaultModelLoader` rejects `num_threads=True` (+3 / −1) | 10 passed; CI #106435 (91 checks) | [card](pr-cards/69793-loader-num-threads-bool.md) |

## Three Optimization Tracks

### 1. GPU sampling hot path — buffer & memory-traffic reduction (#71490)

The non-speculative single-token path allocated and filled an all-ones count tensor every step, which the Triton kernel then read back. A compile-time flag `IS_SINGLE_TOKEN: tl.constexpr` lets the kernel statically set `num_sampled = 1` and skip the load entirely, so the caller can use `new_empty` and avoid the fill. The new parameter defaults to `False`, leaving `RejectionSampler` and the CPU runner untouched.

### 2. CPU sampling & post-processing — removing linear-in-history costs (#70576, #70753)

- **#70576**: frequency/presence penalties only depend on output-token counts; full-history (prompt + output) deduplication is needed only for `repetition_penalty`. When the whole batch has `repetition_penalty == 1.0`, the fast path skips that scan; mixed or repetition-enabled batches fall back to the original path.
- **#70753**: a bad word of length K can only match against the last K − 1 generated tokens, so extracting `P_max = K_max − 1` tokens is sufficient. History extraction drops from O(out_len) to roughly constant, while preserving slot-reuse cleanup, committed + expanded multi-row concatenation, and `-1` row skipping.

### 3. Input validation & API contract convergence (#69334 → #70512 → #71022, #69793)

Python's `bool` is a subclass of `int`, so `True`/`False` were silently accepted as `1`/`0`; non-integer floats produced inconsistent errors (native Pydantic `ValidationError` or a misleading range message). The fix rejects them in `mode="before"` validators — before type coercion erases the distinction — and returns a uniform `VLLMValidationError: ... must be an integer.` The pattern was applied to Completion, then Chat and Responses, then consolidated into one shared helper while keeping endpoint-specific range rules in place. #69793 applies the same `bool` guard to `DefaultModelLoader`.

## Key Metrics

![PR #70753 per-step apply latency: main vs head](visuals/70753-latency-curve.svg)

**#70753 — `CPUBadWords` per-step apply latency (μs, main → head)**, macOS darwin_arm64, torch 2.15.0, threads=1:

| out_len | (n_bw=1, max_pfx=0) | (n_bw=16, max_pfx=3) | (n_bw=128, max_pfx=7) |
|---|---|---|---|
| 128 | 5.08 → 3.72 (0.73x) | 5.90 → 3.93 (0.66x) | 18.26 → 7.63 (0.42x) |
| 1024 | 11.09 → 3.67 (0.33x) | 12.03 → 3.88 (0.32x) | 25.00 → 7.66 (0.31x) |
| 8192 | 61.45 → 3.79 (0.06x) | 62.05 → 3.92 (0.06x) | 75.38 → 7.66 (0.10x) |
| 32000 | 224.76 → 3.83 (0.02x) | 227.30 → 3.95 (0.02x) | 238.73 → 7.78 (0.03x) |

![PR #70576 fp_only speedup by batch size and prompt length](visuals/70576-speedup-bars.svg)

**#70576 — `CPUPenalties` fp_only median latency (ms, base → PR)**, Apple Silicon arm64, torch 2.15.0, threads=4, vocab=151936, output_len=256:

| bs \ prompt | 128 | 2048 | 8192 |
|---|---|---|---|
| 1 | 0.052 → 0.036 (1.44x) | 0.081 → 0.034 (2.38x) | 0.345 → 0.032 (10.78x) |
| 16 | 0.461 → 0.193 (2.39x) | 1.643 → 0.204 (8.05x) | 5.340 → 0.199 (26.83x) |
| 64 | 1.681 → 0.661 (2.54x) | 6.523 → 0.646 (10.10x) | 23.402 → 0.650 (**36.00x**) |

Non-target paths stay flat: mixed batches 23.458 vs 23.482 ms (bs=64, prompt=8192); repetition-only (bs=1) adds only ~3–5 μs.

**#71490 — GPU single-token sampler** (NVIDIA RTX PRO 6000, Python 3.12.3, PyTorch 2.14.0+cu130): typical 3.98–4.16 μs → 2.32–2.33 μs (1.71x–1.79x); overall 1.22x–1.88x across batch 1–2048 (1.54x at batch=1, 1.88x at batch=8).

## Reproducible Verification Highlights

| PR | Verification |
|---|---|
| #71490 | Unit tests for the single-token kernel; `vllm bench serve`, `vllm bench latency`, and `lm_eval` all pass. CI failures (#109999, #110145) traced to a pre-existing upstream issue via the parent commit's run (#109997); rebased and passed Buildkite #110341 (231 checks) without resetting approval. |
| #70576 | 27 configs (3 scenarios × bs {1, 16, 64} × prompt {128, 2048, 8192}) with bit-identical `out_sha256`; tests for reference equivalence, per-request row independence, and slot-reuse cleanup; Arm CPU shard logs checked line by line to confirm tests actually PASSED. |
| #70753 | 11/11 unit tests on main / PR / head; 20,000 randomized-batch differential fuzz cases (70,226 masked entries bit-identical); all 6 boundary/state mutants detected; 7 bad-words tests confirmed PASSED on the Arm CPU shard (amzn/arm64). Net diff 54 LOC. |
| #69334 / #70512 | New parameterized tests fail on the pre-change tree and pass after (8 → 18 passed; 13 → 20 passed); `probe.py` shows `True`, `False`, `1.5`, `-0.5`, `"2"` uniformly rejected while valid values and range checks are preserved. Fixed legacy tests that passed only because `bool` was coerced. |
| #71022 | Pure refactor: 29 input classes compared before/after with `mismatches: []`; dedicated helper tests (15 passed after migration). |
| #69793 | `test_registry.py` 10 passed; Buildkite CI #106435 (91 checks). Minimal diff retained per maintainer review. |

Charts are generated from the PR cards' tables with a stdlib-only script:

```bash
python3 scripts/plot_perf.py
```
