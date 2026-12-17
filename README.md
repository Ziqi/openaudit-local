# `openaudit-local` (`v0.5.1`) — Air-Gapped CLI Neuro-Symbolic Verification Companion

`openaudit-local` is a standalone, **CLI-only** offline companion package to [`truthlens-openaudit`](https://github.com/Ziqi/truthlens-openaudit) (`v0.5.0`, pure Python `>=3.10` standard library, `dependencies = []`).

## Architectural Contract: Zero Neural Adjudicative Authority

1. **Zero Neural Verdict Power (`0%`)**: Local neural specialists (`lora-openaudit-slot-v6` for Core 10 statistical/table extraction and `lora-openaudit-table-v1` for Track 11 cross-row footnote binding, `71 MB` each over `mlx-community/gemma-4-26b-a4b-it-4bit`) perform **verbatim structured JSON slot extraction only**. Any neural `verdict` field is stripped, and every footnote modifier or $p$-value inequality operator is deterministically grounded against verbatim source spans (`G_span`).
2. **100% 50-Digit Symbolic Authority (`V_50`)**: All consistency, rounding (`ROUND_HALF_UP` $\cup$ `ROUND_HALF_EVEN`), denominator (`N-1` $\cup$ `N`), multi-roll `avg@R`, and water-filling `SEM` decisions are computed deterministically by `truthlens-openaudit`.
3. **Strictly Air-Gapped Terminal CLI**: Ships zero web servers, zero browser upload interfaces, and zero cloud API calls. On non-MLX hosts, `openaudit-local` degrades cleanly to pure-stdlib deterministic verification.

## Package Layout

- `openaudit_local/cli.py`: `openaudit-local` terminal entrypoint (`doctor`, `audit`, `repro-bench`, `self-test`).
- `openaudit_local/mlx_bridge_cli.py` & `openaudit_slot_contracts.py`: Path-free Apple Silicon MLX inference bridge (`--probe`, `--route-only`, single-item, and warm single-load JSONL batch) discovering weights via `OPENAUDIT_*` environment variables, `~/.cache/openaudit-local/`, or local Hugging Face Hub cache.
- `model_cards/` & `hf_configs/`: Hugging Face Model Cards and path-free `adapter_config.json` manifests for [`sinoziqi/lora-openaudit-slot-v6`](https://huggingface.co/sinoziqi/lora-openaudit-slot-v6) (`SHA-256: 84e97630...`) and [`sinoziqi/lora-openaudit-table-v1`](https://huggingface.co/sinoziqi/lora-openaudit-table-v1) (`SHA-256: b702fee8...`).
- `benchmarks/public_repro_30.jsonl`: **30-item Public Reproducibility & Calibration Suite (`PUBLIC-REPRO-30`)** spanning all 11 tracks (`max_10gram = 0.0` disjoint from the sealed 120-item `STAREXAM-PAPER2-120` blind evaluation vault, kept confidential to prevent web-crawler LLM benchmark contamination).

## Quickstart

```bash
# 1. Run built-in unit tests and cleanroom verification
python3 -m openaudit_local.cli self-test

# 2. Verify all 30 items in PUBLIC-REPRO-30 via 50-digit symbolic solvers
python3 -m openaudit_local.cli repro-bench

# 3. Inspect local runtime & optional Apple Silicon MLX specialist status (0 GPU load)
python3 -m openaudit_local.cli doctor
python3 -m openaudit_local.mlx_bridge_cli --probe

# 4. Audit a local Markdown, LaTeX, HTML, .xlsx, .pzfx, or .pdf manuscript offline
python3 -m openaudit_local.cli audit path/to/manuscript.tex --md-out report.md --json-out report.json
```

## License & Academic Contact

- **License**: MIT License (`SPDX-License-Identifier: MIT`)
- **Author**: Ziqi Xiao (ORCID: [`0009-0009-8338-0363`](https://orcid.org/0009-0009-8338-0363), `xiaoziqi@gmail.com`)

- **Paper 2 Preprint (CERN Zenodo DOI)**: [`10.5281/zenodo.25324274`](https://doi.org/10.5281/zenodo.25324274)
