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
  - scientific-verification
  - structured-extraction
  - openaudit
  - apple-silicon
---

# `lora-openaudit-slot-v6` — Core 10-Track Neuro-Symbolic Statistical Slot Extractor (71 MB MLX rsLoRA)

## Architectural Contract: Zero Neural Adjudicative Authority

> **Zero Neural Adjudicative Authority (`0%` verdict power; `100%` 50-digit symbolic verification via `truthlens-openaudit`).**

`lora-openaudit-slot-v6` is a lightweight (`74,393,164` bytes, ~71 MB) MLX `rsLoRA` front-end extraction adapter for `Gemma-4-26B-A4B-it-4bit`. It performs **strictly neutral, verbatim structured JSON extraction** of reported statistics, sample sizes, tables, and experimental-design metadata from English-language scientific text, Markdown, and LaTeX tables.

- **No Verdict Authority**: This adapter never computes test statistics, never modifies inconsistent numbers, and never emits subjective intent or normative judgments.
- **Deterministic Downstream Proof**: Every extracted JSON object is verified by the pure-Python standard-library, 50-digit arbitrary-precision symbolic verification kernel [`truthlens-openaudit`](https://github.com/Ziqi/truthlens-openaudit) (`GRIM`, `GRIMMER`, `stat-verify`, `clinical-verify`, `ai-bench`, `sem-verify`, `ancova-df-check`, `contingency-2x2-verify`).

---

## Artifact Verification & Integrity

| Field | Value |
| :--- | :--- |
| **Adapter Name** | `lora-openaudit-slot-v6` |
| **Weights File** | `adapters.safetensors` |
| **Exact Byte Size** | `74,393,164` bytes (`70.95 MiB`) |
| **SHA-256** | `84e976305963b7d7d44574014c504fa364b7362cf1cdf22389ffba07698eafc7` |
| **Base Model** | `Gemma-4-26B-A4B-it-4bit` (MoE, 4B active params, pure Google Gemma-4 lineage) |
| **Adapter Architecture** | MLX `rsLoRA` (`rank = 16`, `alpha = 32.0`, effective scale $\alpha / \sqrt{r} = 8.0$) |
| **Target Modules** | All 30 dense transformer layers (`205` LoRA linear modules / `410` tensors: `self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`) |
| **Trainable Parameters** | `18.586M / 25,233.053M` (`0.074%`) |
| **Training Convergence** | `224` micro-batch iterations (`grad_accum = 4`, `lr = 2.0e-5`, `max_seq_length = 2304`, `mask_prompt = true`); `val_loss: 1.330 -> 0.004` |
| **Companion Specialist** | Pairs with [`lora-openaudit-table-v1`](https://huggingface.co/sinoziqi/lora-openaudit-table-v1) via `openaudit-local` Bridge `v1.5.3` |

---

## Covered Extraction Tracks (Core 10 Tracks)

1. **`stat_slot`**: Prose, OCR/PDF-noisy, and LaTeX statistical triplets ($t$, $F$, $\chi^2$, $r$, $z$, fractional Welch $df$, scientific-notation $p$-values) + means/SDs.
2. **`clinical_table`**: Multi-row clinical baseline/responder tables with arm-level $N$ inheritance, subgroup `k/n_sub`, and 95% CIs.
3. **`ai_bench_table`**: Nested multi-category AI benchmark leaderboards and macro-average reconciliation.
4. **`sem_measurement_table`**: CFA/PLS-SEM standardized factor loadings ($\lambda_i$), reported CR, and reported AVE with strict hard-negative rejection of regression/OR/correlation tables.
5. **`ancova_rm_prose`**: ANCOVA covariate-adjusted $df$, repeated-measures, and within-subject crossover design structure extraction.
6. **`rng_context_triage`**: Objective factual extraction of explicit Monte Carlo simulation, visual jitter (`geom_jitter`/`beeswarm`), and PRNG seed disclosures.
7. **`multi_model_table`**: Parallel multi-model regression/ANOVA tables (Model 1/2/3) with zero cross-column leakage.
8. **`sem_vs_sd_dispersion`**: Two-group Mean $\pm$ SEM vs. Mean $\pm$ SD dispersion disambiguation from headers, legends, and footnotes.
9. **`sem_merged_cfa_table`**: Merged-cell (`\multirow`) CFA tables with parenthetical loading SEs and summary envelope rows.
10. **`contingency_2x2_table`**: Clinical/epidemiological $2 \times 2$ event counts ($a, n_1, c, n_2, b, d$), Fisher/$\chi^2$ $p$-values, and odds ratios.

---

## Why Dual 71 MB Specialist Coexistence Beats Single-Adapter Rank-16 Merging

Rather than forcing Track 11 table-footnote binding (`lora-openaudit-table-v1`) and the Core 10 statistical extraction tracks (`lora-openaudit-slot-v6`) into a single merged rank-16 adapter, `openaudit-local` mounts both `71 MB` specialists side-by-side under deterministic zero-hint lexical routing (`Bridge v1.5.3`).

Across all **205 shared LoRA linear modules**, exact Frobenius inner-product spectral diagnostics between $\Delta W_{\text{slot-v6}} = A_1 B_1$ and $\Delta W_{\text{table-v1}} = A_2 B_2$ reveal near-orthogonal update subspaces:

| Spectral / Empirical Diagnostic | Measured Value | Interpretation |
| :--- | :---: | :--- |
| **205-Layer Mean Delta Cosine** | **`0.006906`** (`min = -0.012425`, `max = 0.268694`) | Near-orthogonal task subspaces across attention and MLP projections |
| **Frobenius-Optimal Exact Rank-16 SVD Merge Energy** | **`88.42%`** mean (`min = 72.47%`) | Inherent rank-16 subspace bottleneck when compressing rank-32 sums |
| **Mean Relative Frobenius Truncation Error** | **`32.93%`** (`max = 52.47%`) | Irreducible capacity loss even under mathematically optimal SVD merging |
| **Empirical Track 11 Dilution (`merged-v1` vs. Dual)** | **`93.75%` vs. `100.0%` (`-6.25 pp`)** | Dual 71 MB coexistence preserves zero-dilution accuracy at `14.411 GB` peak unified memory |

---

## Cryptographic Independent Blind Evaluation Summary

To uphold trainer-examiner physical isolation and prevent benchmark contamination/scraping, **no holdout prompt text or ground-truth figures are reproduced in this card**. All evaluations below were executed by an isolated independent examiner over strictly decontaminated holdout suites (`0` exact leaks, `0` 14-gram leaks, `max_observed_10gram_jaccard = 0.0`):

### 1. `STAREXAM-PAPER2-120` (N = 120 Balanced 60/60 Adversarial Suite, 57 Corpora / 2,781 Rows Decontaminated)

- **Certificate Verdict**: **`GRADUATED_PASS`**
- **`exam_sha256`**: `abe2ed90ebb70217bab1858abcd564bbed2f8cc6434cf2db1674028c0e620af4`
- **`diploma_sha256`**: `81a8745e770f731c0e1dce532b9edc474d83dc737c300f2d0e88b15071a7f7cc`
- **`examiner_hmac_sha256`**: `27c0d6fca18670a91c5e1c529ace04f6501213c8366a38cf44944253867f276c`

| Configuration (Single Apple Silicon Metal GPU) | Overall Accuracy | Core 10 (`88`) | Track 11 (`32`) | FPR (`N=60`) | Warm Latency | Peak Unified RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Arm (a) Pure LLM E2E (`Gemma-4-26B-A4B-it-4bit`, no kernel) | `83/120` (`69.17%`) | `65/88` (`73.86%`) | `18/32` (`56.25%`) | `5.00%` (`3/60`) | `1.529 s/item` | `13.681 GB` |
| Arm (b) Legacy Single-Convention Scripts (`GRIM`/`GRIMMER`/`statcheck`) | `64/120` (`53.33%`) | `49/88` (`55.68%`) | `15/32` (`46.88%`) | `30.00%` (`18/60`) | `0.001 s/item` | `0.00 GB` |
| Arm (c0) Zero-LoRA Base (`Gemma-4-26B-A4B-it-4bit`) + Symbolic Kernel | `114/120` (`95.00%`) | `82/88` (`93.18%`) | `32/32` (`100.0%`) | `1.67%` (`1/60`) | `1.672 s/item` | `14.082 GB` |
| Arm (c1) Solo `lora-openaudit-slot-v6` + Symbolic Kernel | `102/120` (`85.00%`) | `86/88` (`97.73%`) | `16/32` (`50.00%`) | `0.00%` (`0/60`) | `3.158 s/item` | `14.411 GB` |
| Arm (c2) Solo `lora-openaudit-table-v1` + Symbolic Kernel | `118/120` (`98.33%`) | `86/88` (`97.73%`) | `32/32` (`100.0%`) | `1.67%` (`1/60`) | `3.559 s/item` | `14.411 GB` |
| Arm (c3) Exact Rank-16 SVD `merged-v1` + Symbolic Kernel | `117/120` (`97.50%`) | `87/88` (`98.86%`) | `30/32` (`93.75%`) | `0.00%` (`0/60`) | `2.106 s/item` | `14.411 GB` |
| **Arm (d) Dual 71 MB Auto-Routed (`slot-v6` + `table-v1`, Bridge `v1.5.3`)** | **`118/120` (`98.33%`)** | **`86/88` (`97.73%`)** | **`32/32` (`100.0%`)** | **`0.00%` (`0/60`)** | **`1.991 s/item`** | **`14.411 GB`** |

### 2. `STAREXAM-OAC013-SLOTV6-4GEN-100` (100-Item 4-Generation Blind Ablation, 47 Corpora Decontaminated)

- **Certificate Verdict**: **`GRADUATED_PASS`** — `100/100 (100.0%)` operator exact and `100/100 (100.0%)` strict exact (`+8 pp` vs. base model, `+14 pp` vs. `slot-v4`, `+1 pp` vs. `slot-v5`, `0` `<think>` leaks).

---

## Quickstart CLI Usage (`openaudit-local`)

Install Apple Silicon MLX dependencies (`pip install mlx mlx-lm`) and place the base model and adapters in `~/.cache/openaudit-local/` (or override via environment variables):

```bash
export OPENAUDIT_BASE_MODEL_DIR="$HOME/.cache/openaudit-local/models/gemma-4-26b-a4b-it-4bit"
export OPENAUDIT_SLOT_V6_DIR="$HOME/.cache/openaudit-local/adapters/lora-openaudit-slot-v6"
export OPENAUDIT_TABLE_V1_DIR="$HOME/.cache/openaudit-local/adapters/lora-openaudit-table-v1"

# 1. Verify runtime and canonical SHA-256 fingerprints (works without GPU)
openaudit-mlx-bridge --probe

# 2. Extract structured JSON slots from an English statistical excerpt (single-item)
openaudit-mlx-bridge --task auto --adapter auto \
  --text "Intervention arm (n = 40, M = 18.45, SD = 3.12) vs. control (n = 40, M = 15.20, SD = 3.40), t(78) = 4.45, p < 0.001."

# 3. Warm single-load JSONL batch extraction (zero per-item cold start)
openaudit-mlx-bridge --task auto --adapter auto --batch-jsonl excerpts.jsonl
```

When invoked on non-Apple-Silicon hosts or environments without `mlx`, `--probe` and `--route-only` remain fully functional in pure stdlib Python, while inference commands gracefully emit a structured JSON error (`"error_code": "MLX_NOT_AVAILABLE"`).

---

## Scope, Limitations, License & Academic Contact

- **Scope & Boundaries**: Strictly scoped to **English-language scientific preprints, manuscripts, and Markdown/LaTeX/HTML statistical tables**. Publisher-specific JATS/XML ingestion pipelines and non-English / multilingual extensions are explicitly outside the scope of this release.
- **License**: Adapter weights (`adapters.safetensors`, `adapter_config.json`) and companion bridge code are released under the **MIT License**. The base `Gemma-4-26B-A4B` weights remain governed by Google's upstream Apache-2.0 / Gemma license terms.
- **Author & Academic Contact**: **Ziqi Xiao** — ORCID [`0009-0009-8338-0363`](https://orcid.org/0009-0009-8338-0363) — `xiaoziqi@gmail.com`
