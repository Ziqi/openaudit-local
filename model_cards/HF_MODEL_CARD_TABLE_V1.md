---
license: mit
language:
  - en
library_name: mlx
pipeline_tag: text-generation
base_model: mlx-community/gemma-4-26b-a4b-it-4bit
base_model_relation: adapter
tags:
  - mlx
  - lora
  - rslora
  - gemma4
  - neuro-symbolic
  - table-footnotes
  - scientific-verification
  - structured-extraction
  - openaudit
  - apple-silicon
---

# `lora-openaudit-table-v1` — Track 11 Table-Footnote Protocol Exemption Binder (71 MB MLX rsLoRA)

## Architectural Contract: Zero Neural Adjudicative Authority

> **Zero Neural Adjudicative Authority (`0%` verdict power; `100%` 50-digit symbolic verification via `truthlens-openaudit`).**

`lora-openaudit-table-v1` is a lightweight (`74,393,144` bytes, ~71 MB) MLX `rsLoRA` specialist adapter for `Gemma-4-26B-A4B-it-4bit` dedicated to **Track 11 (`table_footnote_binding`)**: binding bottom table notes and footnote markers (`*`, `†`, `‡`, `§`, `a`, `b`, `1`, LaTeX `\tablenotes` / `$^\dagger$`, HTML `<tfoot>` / `<sup>`) strictly to their exact marked cells in Markdown, LaTeX, and HTML scientific tables.

- **No Verdict Authority**: This adapter emits pure, verbatim structured JSON bindings (`{"task_type":"table_footnote_binding","footnote_bindings":[...]}`) with **zero `verdict` fields** and zero subjective or normative judgments.
- **Zero False-Positive Protection for Benign Protocols**: By accurately binding disclosed mathematical protocol modifiers (multi-run `avg@R`, mITT/per-protocol evaluable denominators, population SD `ddof=0` / SEM / Likert item-granularity, and CFA correlated residual errors) while rejecting pure significance markers (`*p < 0.05`, Bonferroni), it enables the downstream 50-digit symbolic kernel [`truthlens-openaudit`](https://github.com/Ziqi/truthlens-openaudit) to eliminate conventional script false positives (`30.00%` $\rightarrow$ `0.00%` FPR).

---

## Artifact Verification & Integrity

| Field | Value |
| :--- | :--- |
| **Adapter Name** | `lora-openaudit-table-v1` |
| **Weights File** | `adapters.safetensors` |
| **Exact Byte Size** | `74,393,144` bytes (`70.95 MiB`) |
| **SHA-256** | `b702fee88b240c162180d04484d6a8291d4eae1b61c3bb97c28f6c82bdf1e537` |
| **Base Model** | `Gemma-4-26B-A4B-it-4bit` (MoE, 4B active params, pure Google Gemma-4 lineage) |
| **Adapter Architecture** | MLX `rsLoRA` (`rank = 16`, `alpha = 32.0`, effective scale $\alpha / \sqrt{r} = 8.0$) |
| **Target Modules** | All 30 dense transformer layers (`205` LoRA linear modules / `410` tensors: `self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`) |
| **Trainable Parameters** | `18.586M / 25,233.053M` (`0.074%`) |
| **Training Convergence** | `244` micro-batch iterations (`grad_accum = 4`, `lr = 2.0e-5`, `max_seq_length = 2304`, `mask_prompt = true`); `val_loss: 1.625 -> 0.012` (final `0.013`) |
| **Companion Specialist** | Pairs with [`lora-openaudit-slot-v6`](https://huggingface.co/sinoziqi/lora-openaudit-slot-v6) via `openaudit-local` Bridge `v1.5.3` |

---

## Track 11 Structured Footnote Binding Taxonomy

`lora-openaudit-table-v1` handles four mathematical protocol modifier classes across **Markdown**, **LaTeX** (`\begin{tabular}` + `\tablenotes`), and **HTML** (`<table>` + `<tfoot>`) tables:

1. **`avg_at_r`**: Multi-sample AI benchmark averaging (`avg@64`, `maj@32`, `cons@16`, $R$-run averages) with exact `benchmark`, `single_run_n`, `avg_runs_r`, and verbatim `reported_score`.
2. **`evaluable_n_override`**: Footnotes disclosing a modified/evaluable denominator $n \neq \text{header } N$ (`mITT`, per-protocol, complete-case subset) with `header_n`, `footnote_n`, `reported_score`, and optional `ci_low`/`ci_high`.
3. **`population_sd_or_sem`**: Footnotes disclosing population SD (`ddof=0` / $\sigma$), SEM (`s.e.m.`), or multi-item scale granularity (`items_per_scale`) with exact `header_n`, optional `footnote_n`, `mean`, `dispersion`, and `dispersion_kind`.
4. **`sem_correlated_errors`**: CFA/SEM table notes disclosing freely estimated correlated residual errors (`cov(e_i, e_j)` / modification indices) with construct `loadings`, `reported_cr`, and `reported_ave`.

**Hard-Negative & Cross-Row Precision Guarantees**:
- Pure statistical-significance markers (`*p < 0.05`, `**p < 0.01`, `***p < 0.001`, Bonferroni-adjusted) are **never** bound as protocol modifiers (`"footnote_bindings": []`).
- Multi-marker tables bind each qualifying marker strictly to its exact cell without bleeding across adjacent rows.

---

## Why Dual 71 MB Specialist Coexistence Beats Single-Adapter Rank-16 Merging

Exact 205-layer Frobenius spectral analysis between $\Delta W_{\text{slot-v6}}$ and $\Delta W_{\text{table-v1}}$ yields **`mean_delta_cosine = 0.006906`** (`min = -0.012425`, `max = 0.268694`), confirming that Track 11 table-footnote binding occupies a nearly orthogonal parameter subspace relative to Core 10 statistical slot extraction:

- **Frobenius-Optimal Exact Rank-16 SVD Merge (`merged-v1`)**: Retains only **`88.42%`** mean spectral energy (`min = 72.47%`, mean relative Frobenius truncation error **`32.93%`**), causing Track 11 blind-exam accuracy to degrade from `32/32 (100.0%)` to `30/32 (93.75%, -6.25 pp)`.
- **Solo `table-v1` on All 11 Tracks**: Achieves `32/32 (100.0%)` on Track 11, but incurs `1.67%` FPR (`1/60`) and `1.79x` slower latency (`3.559 s/item`) when forced to serve Core 10 tasks alone.
- **Dual `71 MB` Coexistence (`slot-v6` + `table-v1`, Bridge `v1.5.3`)**: Preserves **`32/32 (100.0%)`** on Track 11, **`86/88 (97.73%)`** on Core 10, **`0.00%` FPR (`0/60`)**, **`1.991 s/item`**, and **`14.411 GB`** peak Apple Silicon unified memory — strictly Pareto-optimal.

---

## Cryptographic Independent Blind Evaluation Summary

To uphold trainer-examiner physical isolation and prevent benchmark contamination/scraping, **no holdout prompt text or ground-truth figures are reproduced in this card**. All evaluations below were conducted by an isolated independent examiner over strictly decontaminated holdout suites (`0` exact leaks, `0` 14-gram leaks, `max_observed_10gram_jaccard = 0.0`):

### 1. `STAREXAM-PAPER2-120` (N = 120 Balanced 60/60 Adversarial Suite, 57 Corpora / 2,781 Rows Decontaminated)

- **Certificate Verdict**: **`GRADUATED_PASS`**
- **`exam_sha256`**: `abe2ed90ebb70217bab1858abcd564bbed2f8cc6434cf2db1674028c0e620af4`
- **`diploma_sha256`**: `81a8745e770f731c0e1dce532b9edc474d83dc737c300f2d0e88b15071a7f7cc`
- **`examiner_hmac_sha256`**: `27c0d6fca18670a91c5e1c529ace04f6501213c8366a38cf44944253867f276c`
- **Dual-Specialist Arm (d) Result**: **`118/120 (98.33%, 95% CI [94.11%, 99.80%])`**, **Track 11 `32/32 (100.0%)`** (`+50.0 pp` over solo `slot-v6`, `+6.25 pp` over Exact Rank-16 SVD `merged-v1`), **`FPR = 0.00% (0/60)`**, **`FNR_explicit = 0.00%`**, `0` `<think>` / `0` `verdict` leaks.

### 2. `STAREXAM-OAC014-TABLEV1-24` R2 (24-Item Track-11 + Regression Blind Exam, 57 JSONL / 2,679 Rows Decontaminated)

- **Certificate Verdict**: **`GRADUATED_PASS`**
- **`diploma_sha256`**: `fd7f13890b609e591e3973ee6d936fe537fcd2177482b2f10bb8529041bf1b4f`
- **Result**: Zero-hint `task="auto", adapter="auto"` dual-specialist mode **`24/24 (100.0%)`** (Track 11 **`16/16 = 100.0%`**, **`+62.50 pp`** vs. `slot-v6`; historical regression `reg8` **`8/8 = 100.0%`**; `0` `<think>` / `0` `verdict` leaks).

---

## Quickstart CLI Usage (`openaudit-local`)

Install Apple Silicon MLX dependencies (`pip install mlx mlx-lm`) and place the base model and adapters in `~/.cache/openaudit-local/` (or override via environment variables):

```bash
export OPENAUDIT_BASE_MODEL_DIR="$HOME/.cache/openaudit-local/models/gemma-4-26b-a4b-it-4bit"
export OPENAUDIT_SLOT_V6_DIR="$HOME/.cache/openaudit-local/adapters/lora-openaudit-slot-v6"
export OPENAUDIT_TABLE_V1_DIR="$HOME/.cache/openaudit-local/adapters/lora-openaudit-table-v1"

# 1. Verify runtime and canonical SHA-256 fingerprints (works without GPU)
openaudit-mlx-bridge --probe

# 2. Extract table footnote protocol bindings (auto-routes to table_v1)
openaudit-mlx-bridge --task auto --adapter auto \
  --input-file sample_markdown_table_with_footnotes.md

# 3. Warm single-load batch extraction across mixed prose & footnoted tables
openaudit-mlx-bridge --task auto --adapter auto --batch-jsonl mixed_tables.jsonl
```

When invoked on non-Apple-Silicon hosts or environments without `mlx`, `--probe` and `--route-only` remain fully functional in pure stdlib Python, while inference commands gracefully emit a structured JSON error (`"error_code": "MLX_NOT_AVAILABLE"`).

---

## Scope, Limitations, License & Academic Contact

- **Scope & Boundaries**: Strictly scoped to **English-language scientific preprints, manuscripts, and Markdown/LaTeX/HTML statistical tables**. Publisher-specific JATS/XML ingestion pipelines and non-English / multilingual extensions are explicitly outside the scope of this release.
- **License**: Adapter weights (`adapters.safetensors`, `adapter_config.json`) and companion bridge code are released under the **MIT License**. The base `Gemma-4-26B-A4B` weights remain governed by Google's upstream Apache-2.0 / Gemma license terms.
- **Author & Academic Contact**: **Ziqi Xiao** — ORCID [`0009-0009-8338-0363`](https://orcid.org/0009-0009-8338-0363) — `xiaoziqi@gmail.com`
