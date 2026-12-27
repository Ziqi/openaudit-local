<!--
SPDX-FileCopyrightText: 2026 Ziqi Xiao (@Ziqi)
SPDX-License-Identifier: MIT
-->
# `openaudit-local` (`v0.5.1`) — Air-Gapped CLI Companion to `truthlens-openaudit`

> **English** | **[简体中文](README.zh-CN.md)**

Standalone, air-gapped CLI companion to [`truthlens-openaudit`](https://github.com/Ziqi/truthlens-openaudit) (`v0.6.0`, pure Python `>= 3.10` standard library, `dependencies = []`).

## Design Contract

1. **Structured Slot Extraction (`0%` Model Verdict Authority):** Optional Apple Silicon **`2 × 71 MB` MLX LoRA** adapters ([`sinoziqi/lora-openaudit-slot-v6`](https://huggingface.co/sinoziqi/lora-openaudit-slot-v6) for Core 10 statistical/table slot extraction and [`sinoziqi/lora-openaudit-table-v1`](https://huggingface.co/sinoziqi/lora-openaudit-table-v1) for Track 11 cross-row footnote binding over `mlx-community/gemma-4-26b-a4b-it-4bit`) perform structured JSON extraction only. Any model-emitted `verdict` field is stripped, and extracted inequality operators or footnote modifiers must match verbatim source spans before evaluation.
2. **50-Digit Closed-Interval Verification (`100%` Symbolic Arithmetic):** All granularity, dual-rounding (`ROUND_HALF_UP` and `ROUND_HALF_EVEN`), dual-denominator (`N-1` and `N`), multi-run `avg@R`, and `SEM` closed-interval checks are computed deterministically by `truthlens-openaudit` at 50-digit decimal precision. Reports arithmetic and structural inconsistencies only.
3. **Offline Terminal CLI:** Ships zero web servers, zero browser upload surfaces, and zero external API calls. On hosts without Apple Silicon MLX weights, `openaudit-local` runs pure-stdlib deterministic verification directly.

## Pre-Submission Agent Skill (`Claude Code` / `Cursor` / `Codex`)

- [`skills/openaudit-preflight/SKILL.md`](./skills/openaudit-preflight/SKILL.md): `<110`-line bilingual Pre-Submission Manuscript Seatbelt skill enforcing the Fail-Closed **Dual-Track Privacy Gate** (`Track A`: all unpublished manuscripts including PII-de-identified drafts stay 100% offline via `observatory_v4.html` or local CLI; `Track B`: published OA papers, public preprints, or user-authorized cloud inputs run 1-prompt deterministic checks via `openaudit preflight` and companion `openaudit-mcp` verifiers).

## Quickstart

```bash
# 1. Run built-in unit tests and cleanroom verification
python3 -m openaudit_local.cli self-test

# 2. Verify all 30 items in PUBLIC-REPRO-30 via deterministic interval solvers
python3 -m openaudit_local.cli repro-bench

# 3. Inspect local runtime & optional 2 x 71 MB MLX LoRA adapter status (0 GPU load)
python3 -m openaudit_local.cli doctor
python3 -m openaudit_local.mlx_bridge_cli --probe

# 4. Audit a local Markdown, LaTeX, HTML, .xlsx, .pzfx, or .pdf manuscript offline
python3 -m openaudit_local.cli audit path/to/manuscript.tex --md-out report.md --json-out report.json
```

## Package Layout

- `openaudit_local/cli.py`: `openaudit-local` CLI entrypoint (`doctor`, `audit`, `repro-bench`, `self-test`).
- `openaudit_local/mlx_bridge_cli.py` & `openaudit_slot_contracts.py`: Path-free Apple Silicon MLX bridge (`--probe`, `--route-only`, single-item, and warm single-load JSONL batch) resolving weights from `OPENAUDIT_*` environment variables, `~/.cache/openaudit-local/`, or the local Hugging Face Hub cache.
- `model_cards/` & `hf_configs/`: Model Cards and path-free `adapter_config.json` manifests for the **`2 × 71 MB` MLX LoRA** adapters (`lora-openaudit-slot-v6`, `SHA-256: 84e97630...`; `lora-openaudit-table-v1`, `SHA-256: b702fee8...`).
- `benchmarks/public_repro_30.jsonl`: **30-item Public Reproducibility & Calibration Suite (`PUBLIC-REPRO-30`)** covering all 11 tracks (`max_10gram = 0.0` disjoint from sealed blind evaluation sets).

## Archival DOI & License

- **Archival Preprint & Companion Record (CERN Zenodo DOI):** [`10.5281/zenodo.25324274`](https://doi.org/10.5281/zenodo.25324274)
- **Author:** Ziqi Xiao (ORCID: [`0009-0009-8338-0363`](https://orcid.org/0009-0009-8338-0363), `xiaoziqi@gmail.com`)
- **License:** MIT License (`SPDX-License-Identifier: MIT`) — see [`LICENSE`](LICENSE).
