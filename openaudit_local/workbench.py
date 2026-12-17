#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: 2026 Ziqi Xiao (@Ziqi)
# SPDX-License-Identifier: MIT
"""
OpenAudit Local Neuro-Symbolic Workbench (`openaudit_local_workbench.py` v0.1.0)
================================================================================
End-to-end offline pre-submission & empirical verification pipeline coupling:
  1. Optional local neural perception (`local-mlx` Apple Silicon `Gemma-4-26B-A4B MLX rsLoRA`
     invoked strictly out-of-process via JSON-in/JSON-out CLI bridge, or pre-extracted
     slot JSON) + built-in deterministic Markdown/LaTeX/text slot extractors; AND
  2. `truthlens-openaudit v0.4.0` pure-Python-stdlib 50-digit `Decimal` symbolic solvers
     (`verify_stat_triplet`, `verify_clinical_table_text`, `check_percentage_lattice`,
     `solve_clopper_pearson_candidates`, `check_grim_grimmer_sprite`, `lint_source_path`).

Architectural & Governance Guarantees:
  - Keeps `truthlens-openaudit` PyPI core 100% zero-dependency (`dependencies = []`).
  - Zero neural hallucination in verdicts: ANY neural `verdict` / `p_recomputed` field is
    discarded; 100% of mathematical decisions come from deterministic symbolic intervals.
  - Strict epistemic neutrality (3-part reporting: Observed Facts -> Dual-Rounding /
    Dual-Denominator Mathematical Tests -> Benign Technical Explanations) and cleanroom
    compliance (`STD-TL-OPENAUDIT-V1 v1.1.0`).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import pathlib
import re
import subprocess
import sys
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, ROUND_HALF_UP, localcontext
from typing import Any

try:
    import truthlens_openaudit as oa
except ModuleNotFoundError:
    for _cand in (
        pathlib.Path(__file__).resolve().parents[3] / "repos" / "truthlens-openaudit",
        pathlib.Path(__file__).resolve().parents[2] / "truthlens-openaudit",
    ):
        if (_cand / "truthlens_openaudit").is_dir():
            sys.path.insert(0, str(_cand))
            break
    import truthlens_openaudit as oa  # type: ignore[no-redef]

WORKBENCH_VERSION = "0.5.1"
DEFAULT_BRIDGE_SPEC_PATH = pathlib.Path("/tmp/openaudit_local_mlx_bridge.json")
FALLBACK_BRIDGE_SPEC_PATH = pathlib.Path.home() / ".config" / "openaudit-local" / "mlx_bridge.json"
TEXT_DOC_SUFFIXES = {".md", ".tex", ".txt", ".rst", ".html", ".htm"}
CONTAINER_SUFFIXES = {".xlsx", ".pzfx", ".prism", ".pdf", ".json", ".abf", ".fcs"}


def resolve_mlx_bridge_spec_path(explicit_path: pathlib.Path | None = None) -> pathlib.Path | None:
    """Resolve active local-mlx MLX bridge spec (explicit -> /tmp live spec -> workspace persistent mirror)."""
    if explicit_path is not None:
        return explicit_path if explicit_path.is_file() else None
    if DEFAULT_BRIDGE_SPEC_PATH.is_file():
        return DEFAULT_BRIDGE_SPEC_PATH
    if FALLBACK_BRIDGE_SPEC_PATH.is_file():
        return FALLBACK_BRIDGE_SPEC_PATH
    return None


def inspect_local_mlx_bridge_health(explicit_path: pathlib.Path | None = None) -> dict[str, Any]:
    """Non-invasive zero-GPU health & SHA-256 check for local Apple Silicon MLX LoRA companion (`slot-v6` / `table-v1`)."""
    spec_path = resolve_mlx_bridge_spec_path(explicit_path)
    if spec_path is None:
        try:
            from . import mlx_bridge_cli as _bundled_bridge
            probe = _bundled_bridge.build_bridge_spec(None)
            ready = bool(probe.get("bridge_ready"))
            act = probe.get("active_defaults") or {}
            return {
                "mlx_bridge_available": ready,
                "spec_path": "bundled:openaudit_local.mlx_bridge_cli",
                "schema_version": probe.get("schema_version", "openaudit-local-mlx-bridge/v1.5.3"),
                "adapter_key": act.get("text_slot_adapter_key", "slot_v6"),
                "adapter_name": act.get("text_slot_adapter_name", "lora-openaudit-slot-v6"),
                "sha256_verified": bool((probe.get("adapters") or {}).get("slot_v6", {}).get("sha256_verified")),
                "table_footnote_adapter_key": act.get("table_footnote_adapter_key", "table_v1"),
                "table_footnote_adapter_name": act.get("table_footnote_adapter_name", "lora-openaudit-table-v1"),
                "table_footnote_sha256_verified": bool((probe.get("adapters") or {}).get("table_v1", {}).get("sha256_verified")),
                "dual_specialist_coexistence": True,
                "runtime_ready": bool((probe.get("runtime") or {}).get("mlx_available")),
                "fallback_mode": "mlx-lora" if ready else "deterministic",
            }
        except Exception as exc:
            return {
                "mlx_bridge_available": False,
                "reason": f"no_bridge_spec_found:{exc}",
                "fallback_mode": "deterministic",
            }
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "mlx_bridge_available": False,
            "spec_path": str(spec_path),
            "reason": f"invalid_spec_json:{exc}",
            "fallback_mode": "deterministic",
        }

    act = spec.get("active_defaults") or {}
    ad_key = str(act.get("text_slot_adapter_key") or "slot_v6")
    ad_meta = (spec.get("adapters") or {}).get(ad_key) or {}
    ad_name = str(act.get("text_slot_adapter_name") or spec.get("adapter_name") or ad_meta.get("adapter_name") or "unknown")
    expected_sha = str(act.get("text_slot_adapter_sha256") or spec.get("adapter_sha256") or ad_meta.get("sha256") or "")
    weights_str = str(ad_meta.get("weights_path") or "")
    if not weights_str and act.get("text_slot_adapter_dir"):
        weights_str = str(pathlib.Path(str(act["text_slot_adapter_dir"])) / "adapters.safetensors")

    rt = spec.get("runtime") or {}
    venv_py = str(rt.get("venv_python") or "")
    cli_script = str(rt.get("cli_script") or "")
    custom_cmd = spec.get("command_argv") or spec.get("batch_command_argv")

    weights_ok = False
    actual_sha = ""
    weights_bytes = 0
    if weights_str and pathlib.Path(weights_str).is_file():
        wb_raw = pathlib.Path(weights_str).read_bytes()
        weights_bytes = len(wb_raw)
        actual_sha = hashlib.sha256(wb_raw).hexdigest()
        weights_ok = (not expected_sha) or (actual_sha == expected_sha)

    runtime_ok = bool(custom_cmd) or (
        bool(venv_py and pathlib.Path(venv_py).is_file())
        and bool(cli_script and pathlib.Path(cli_script).is_file())
    )
    table_ad_key = str(act.get("table_footnote_adapter_key") or "")
    table_ad_meta = (spec.get("adapters") or {}).get(table_ad_key) or {}
    table_sha_expected = str(act.get("table_footnote_adapter_sha256") or table_ad_meta.get("sha256") or "")
    table_weights_str = str(table_ad_meta.get("weights_path") or "")
    table_sha_actual = ""
    table_sha_ok = False
    if table_weights_str and pathlib.Path(table_weights_str).is_file():
        table_sha_actual = hashlib.sha256(pathlib.Path(table_weights_str).read_bytes()).hexdigest()
        table_sha_ok = (not table_sha_expected) or (table_sha_actual == table_sha_expected)

    ready = runtime_ok and (bool(custom_cmd) or weights_ok)
    return {
        "mlx_bridge_available": ready,
        "spec_path": str(spec_path),
        "schema_version": spec.get("schema_version", "custom"),
        "adapter_key": ad_key,
        "adapter_name": ad_name,
        "adapter_bytes": weights_bytes,
        "expected_sha256": expected_sha,
        "actual_sha256": actual_sha,
        "sha256_verified": weights_ok,
        "table_footnote_adapter_key": table_ad_key or None,
        "table_footnote_adapter_name": act.get("table_footnote_adapter_name") or table_ad_meta.get("adapter_name"),
        "table_footnote_sha256": table_sha_actual or None,
        "table_footnote_sha256_verified": table_sha_ok if table_ad_key else None,
        "dual_specialist_coexistence": bool((spec.get("capabilities") or {}).get("dual_specialist_coexistence_slot_v6_and_table_v1")),
        "runtime_ready": runtime_ok,
        "supported_tasks": ad_meta.get("supported_tasks", []),
        "fallback_mode": "mlx-lora" if ready else "deterministic",
    }


def convert_html_to_markdown_text(raw_html: str) -> str:
    """Convert HTML manuscript/report tables and footnote paragraphs into clean Markdown text using stdlib html.parser."""
    from html.parser import HTMLParser

    class _TableAwareExtractor(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self._skip_depth = 0
            self._in_table = False
            self._in_cell = False
            self._cur_cell: list[str] = []
            self._cur_row: list[str] = []
            self._rows: list[list[str]] = []
            self.blocks: list[str] = []
            self._para: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            t = tag.lower()
            if t in ("script", "style", "svg", "noscript"):
                self._skip_depth += 1
                return
            if self._skip_depth:
                return
            if t == "table":
                self._flush_para()
                self._in_table = True
                self._rows = []
            elif t == "tr" and self._in_table:
                self._cur_row = []
            elif t in ("th", "td") and self._in_table:
                self._in_cell = True
                self._cur_cell = []
            elif t in ("br",):
                if self._in_cell:
                    self._cur_cell.append(" ")
                else:
                    self._para.append("\n")

        def handle_endtag(self, tag: str) -> None:
            t = tag.lower()
            if t in ("script", "style", "svg", "noscript"):
                self._skip_depth = max(0, self._skip_depth - 1)
                return
            if self._skip_depth:
                return
            if t in ("th", "td") and self._in_cell:
                cell_txt = re.sub(r"\s+", " ", "".join(self._cur_cell)).strip().replace("|", "/")
                self._cur_row.append(cell_txt)
                self._in_cell = False
            elif t == "tr" and self._in_table:
                if any(self._cur_row):
                    self._rows.append(self._cur_row)
            elif t == "table" and self._in_table:
                self._in_table = False
                if self._rows:
                    ncol = max(len(r) for r in self._rows)
                    padded = [r + [""] * (ncol - len(r)) for r in self._rows]
                    md_lines = [
                        "| " + " | ".join(padded[0]) + " |",
                        "| " + " | ".join(["---"] * ncol) + " |",
                    ]
                    for r in padded[1:]:
                        md_lines.append("| " + " | ".join(r) + " |")
                    self.blocks.append("\n".join(md_lines))
                self._rows = []
            elif t in ("p", "div", "li", "caption", "figcaption", "tfoot", "h1", "h2", "h3", "h4"):
                self._flush_para()

        def handle_data(self, data: str) -> None:
            if self._skip_depth:
                return
            if self._in_cell:
                self._cur_cell.append(data)
            else:
                self._para.append(data)

        def _flush_para(self) -> None:
            txt = re.sub(r"[ \t]+", " ", "".join(self._para)).strip()
            self._para = []
            if txt:
                self.blocks.append(txt)

    parser = _TableAwareExtractor()
    parser.feed(raw_html)
    parser._flush_para()
    return "\n\n".join(parser.blocks)


def chunk_manuscript_for_slot_extraction(text: str, *, max_chunk_chars: int = 2800, max_chunks: int = 16) -> list[str]:
    """Segment long manuscripts into table+footnote blocks and quantitative prose chunks for single-load MLX batching."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chunk_chars:
        return [stripped]

    raw_blocks = re.split(r"\n{2,}", stripped)
    quant_cue_re = re.compile(
        r"(?:\|.*\||\\begin\{tabular|\b(?:p\s*[=<≤≥<>]\s*0?\.\d+|F\s*\(\s*\d+|t\s*\(\s*\d+|chi2|χ²|CR\b|AVE\b|95%\s*CI|mean\s*[±+-]|SD\b|SEM\b|avg@\d+|pass@\d+)\b)",
        re.I,
    )
    footnote_cue_re = re.compile(r"^\s*(?:[*†‡§¶]|Note[s]?[:.]|\^\{?[*†‡a-d]\}?)", re.I)

    merged_blocks: list[str] = []
    for blk in raw_blocks:
        b = blk.strip()
        if not b:
            continue
        # Keep footnote paragraphs glued directly to the preceding table block!
        if merged_blocks and (footnote_cue_re.match(b) or ("|" in merged_blocks[-1] and len(b) <= 450)):
            if len(merged_blocks[-1]) + 2 + len(b) <= max_chunk_chars + 600:
                merged_blocks[-1] = merged_blocks[-1] + "\n" + b
                continue
        if quant_cue_re.search(b):
            merged_blocks.append(b[:max_chunk_chars])

    if not merged_blocks:
        return [stripped[:max_chunk_chars]]

    packed: list[str] = []
    cur = ""
    for b in merged_blocks:
        if not cur:
            cur = b
        elif len(cur) + 2 + len(b) <= max_chunk_chars:
            cur = cur + "\n\n" + b
        else:
            packed.append(cur)
            cur = b
            if len(packed) >= max_chunks:
                break
    if cur and len(packed) < max_chunks:
        packed.append(cur)
    return packed
_SUPERSCRIPT_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")


def normalize_scientific_typography(text: str) -> str:
    """Normalize noisy PDF/OCR Unicode typography (U+2212 minus, thin spaces, superscript a × 10^-k) without float loss."""
    out = (
        text.replace("\u2212", "-")
        .replace("\u2012", "-")
        .replace("\u00a0", " ")
        .replace("\u2009", " ")
        .replace("\u202f", " ")
    )

    def _expand_sci(m: re.Match[str]) -> str:
        mant = m.group(1)
        exp_str = m.group(2).translate(_SUPERSCRIPT_MAP)
        try:
            exp_i = int(exp_str)
            if -12 <= exp_i <= 6:
                val = Decimal(f"{mant}e{exp_i}")
                return format(val, "f")
        except (ValueError, InvalidOperation):
            pass
        return f"{mant}e{exp_str}"

    out = re.sub(
        r"(\d+(?:\.\d+)?)\s*(?:\u00d7|x)\s*10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)",
        _expand_sci,
        out,
    )
    return out

# Standard public AI benchmark sample sizes (exact single-run denominators)
KNOWN_AI_BENCHMARK_DENOMINATORS: dict[str, int] = {
    "swe-bench verified": 500,
    "swebench verified": 500,
    "math-500": 500,
    "math500": 500,
    "humaneval": 164,
    "human-eval": 164,
    "gpqa-diamond": 198,
    "gpqa diamond": 198,
    "aime 2024": 30,
    "aime24": 30,
    "aime-2024": 30,
    "aime 2025": 30,
    "aime25": 30,
    "aime-2025": 30,
}

_ETA_P2_TAIL_RE = re.compile(
    r"(?:partial\s*(?:eta\^?2|η\^?2|eta-squared)|η_?p\^?2|eta_?p\^?2)\s*=\s*(0?\.\d+|\d+\.\d+)",
    re.IGNORECASE,
)
_INLINE_Z_TEST_RE = re.compile(
    r"\b[zZ]\s*=\s*([+-]?\d+(?:\.\d+)?)\s*[,;]\s*[pP]\s*([=<>])\s*(0?\.\d+|\d+\.\d+(?:[eE][+-]?\d+)?)",
)
_CLINICAL_PCT_CI_CELL_RE = re.compile(
    r"(?:(?P<count>\d[\d,]*)\s*(?:/\s*(?P<row_n>\d[\d,]*))?\s*\(\s*)?"
    r"(?P<pct>\d+(?:\.\d+)?)\s*%\s*\)?"
    r"\s*(?:\[\(\s*|\[\s*|\(\s*(?:95%\s*CI[:\s]*)?)"
    r"(?P<ci_lo>\d+(?:\.\d+)?)\s*%?\s*(?:,|–|—|-|\s+to\s+)\s*(?P<ci_hi>\d+(?:\.\d+)?)\s*%?"
    r"\s*(?:\]|\))",
    re.IGNORECASE,
)
_HEADER_ARM_N_RE = re.compile(r"\(\s*[nN]\s*=\s*(\d[\d,]*)\s*\)|\b[nN]\s*=\s*(\d[\d,]*)\b")
_MD_TABLE_ROW_RE = re.compile(r"^\s*\|(.+)\|\s*$")
_MD_SEP_CELL_RE = re.compile(r"^:?-{2,}:?$")
_CLEAN_NUM_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?%?$")


def _decimal_half_width(num_str: str) -> Decimal:
    s = num_str.strip().rstrip("%").strip()
    if "." not in s:
        return Decimal("0.5")
    decs = len(s.split(".", 1)[1])
    return Decimal(10) ** (-decs) / Decimal(2)


def compute_anova_partial_eta2(f_stat: str, df1: str, df2: str) -> dict[str, Any] | None:
    """Compute closed rounding interval for fixed-effects/RM-ANOVA partial eta^2 = (df1*F)/(df1*F+df2)."""
    try:
        with localcontext() as ctx:
            ctx.prec = 50
            f_val = Decimal(str(f_stat).strip())
            d1 = Decimal(str(df1).strip())
            d2 = Decimal(str(df2).strip())
            if f_val < 0 or d1 <= 0 or d2 <= 0:
                return None
            hw = _decimal_half_width(str(f_stat))
            f_lo = max(Decimal(0), f_val - hw)
            f_hi = f_val + hw
            eta_pt = (d1 * f_val) / (d1 * f_val + d2)
            eta_lo = (d1 * f_lo) / (d1 * f_lo + d2)
            eta_hi = (d1 * f_hi) / (d1 * f_hi + d2)
            return {
                "eta_p2_point": float(round(eta_pt, 6)),
                "eta_p2_interval": [float(round(eta_lo, 6)), float(round(eta_hi, 6))],
            }
    except (InvalidOperation, ZeroDivisionError):
        return None


def extract_markdown_tables(text: str) -> list[list[list[str]]]:
    """Extract pipe-delimited Markdown tables as 2D string grids (excluding separator lines)."""
    tables: list[list[list[str]]] = []
    cur: list[list[str]] = []
    for line in text.splitlines():
        m = _MD_TABLE_ROW_RE.match(line)
        if not m:
            if len(cur) >= 2:
                tables.append(cur)
            cur = []
            continue
        cells = [c.strip() for c in m.group(1).split("|")]
        if cells and all(_MD_SEP_CELL_RE.match(c.replace(" ", "")) for c in cells if c != ""):
            continue
        cur.append(cells)
    if len(cur) >= 2:
        tables.append(cur)
    return tables


def audit_ai_benchmark_tables(text: str) -> list[dict[str, Any]]:
    """Audit Markdown AI benchmark tables for single-run integer lattices and unweighted macro-averages."""
    findings: list[dict[str, Any]] = []
    for t_idx, grid in enumerate(extract_markdown_tables(text), 1):
        headers = grid[0]
        if len(headers) < 3:
            continue
        lower_headers = [h.lower() for h in headers]
        avg_cols = [
            i for i, h in enumerate(lower_headers)
            if i > 0 and any(k in h for k in ("avg", "average", "mean", "overall", "macro"))
        ]
        bench_denom_cols: dict[int, tuple[str, int]] = {}
        for i, h in enumerate(lower_headers):
            for b_key, denom in KNOWN_AI_BENCHMARK_DENOMINATORS.items():
                if b_key in h:
                    bench_denom_cols[i] = (headers[i], denom)
                    break

        # Also check row-oriented benchmarks (Row = Benchmark, Col = Model)
        for r_idx, row in enumerate(grid[1:], 1):
            if len(row) != len(headers):
                continue
            row_label = row[0]
            row_low = row_label.lower()

            # 1) Column-oriented benchmark lattice check (binary pass@1 percentage k/N * 100)
            for c_idx, (b_name, denom) in bench_denom_cols.items():
                cell = row[c_idx].strip().rstrip("%").strip()
                if not _CLEAN_NUM_RE.match(cell) or "." not in cell:
                    continue
                lat_res = oa.check_percentage_lattice(cell, denom)
                if not lat_res.get("consistent"):
                    compatible_r: list[int] = []
                    for r_mult in (2, 3, 4, 5, 8, 16, 32, 64):
                        if oa.check_percentage_lattice(cell, denom * r_mult).get("consistent"):
                            compatible_r.append(r_mult)
                            if len(compatible_r) >= 3:
                                break
                    findings.append(
                        {
                            "kind": "AI_BENCHMARK_LATTICE_OBSERVATION",
                            "table_index": t_idx,
                            "model_or_row": row_label,
                            "benchmark": b_name,
                            "single_run_n": denom,
                            "reported_score": cell,
                            "single_run_r1_status": lat_res["status"],
                            "nearest_r1_k": lat_res.get("nearest_integer_k"),
                            "nearest_r1_pct": lat_res.get("nearest_exact_pct"),
                            "smallest_compatible_avg_at_r": compatible_r,
                            "observed_facts": (
                                f"Table {t_idx} ('{row_label}', '{b_name}', N={denom}): reported '{cell}%' "
                                f"does not fall on the single-run R=1 pass@1 percentage lattice k/{denom}*100 "
                                f"(nearest k={lat_res.get('nearest_integer_k')} -> {lat_res.get('nearest_exact_pct')}%)."
                            ),
                            "mathematical_tests": (
                                f"Evaluated 50-digit Decimal k/N*100 percentage intervals under ROUND_HALF_UP and "
                                f"ROUND_HALF_EVEN at N={denom} (R=1 mismatch); compatible multi-sample avg@R={compatible_r or 'R>64'}."
                            ),
                            "benign_explanations": (
                                "Unannotated multi-seed / multi-sample avg@R stochastic evaluation (temperature > 0), "
                                "subset filtering, or integer-rounded external baseline citation."
                            ),
                        }
                    )

            # 2) Row-oriented benchmark lattice check (when row 0 is benchmark name)
            for b_key, denom in KNOWN_AI_BENCHMARK_DENOMINATORS.items():
                if b_key in row_low:
                    for c_idx in range(1, len(row)):
                        cell = row[c_idx].strip().rstrip("%").strip()
                        if not _CLEAN_NUM_RE.match(cell) or "." not in cell:
                            continue
                        lat_res = oa.check_percentage_lattice(cell, denom)
                        if not lat_res.get("consistent"):
                            compatible_r = [
                                r_m for r_m in (2, 3, 4, 5, 8, 16, 32, 64)
                                if oa.check_percentage_lattice(cell, denom * r_m).get("consistent")
                            ][:3]
                            findings.append(
                                {
                                    "kind": "AI_BENCHMARK_LATTICE_OBSERVATION",
                                    "table_index": t_idx,
                                    "model_or_row": headers[c_idx],
                                    "benchmark": row_label,
                                    "single_run_n": denom,
                                    "reported_score": cell,
                                    "single_run_r1_status": lat_res["status"],
                                    "nearest_r1_k": lat_res.get("nearest_integer_k"),
                                    "nearest_r1_pct": lat_res.get("nearest_exact_pct"),
                                    "smallest_compatible_avg_at_r": compatible_r,
                                    "observed_facts": (
                                        f"Table {t_idx} (Model '{headers[c_idx]}', Benchmark '{row_label}', N={denom}): "
                                        f"reported '{cell}%' departs from single-run R=1 lattice k/{denom}*100."
                                    ),
                                    "mathematical_tests": (
                                        f"50-digit Decimal dual-rounding k/N*100 check at N={denom} -> R=1 infeasible; "
                                        f"compatible avg@R multipliers: {compatible_r or 'R>64'}."
                                    ),
                                    "benign_explanations": (
                                        "Multi-run avg@R evaluation (temperature > 0) without inline R annotation, "
                                        "or cited literature score rounded under a different harness."
                                    ),
                                }
                            )
                    break

            # 3) Column-oriented unweighted macro-average closed-interval check
            if avg_cols and len(avg_cols) == 1:
                avg_c = avg_cols[0]
                comp_cols = [i for i in range(1, len(headers)) if i != avg_c]
                avg_str = row[avg_c].strip().rstrip("%").strip()
                comp_strs = [row[i].strip().rstrip("%").strip() for i in comp_cols]
                if _CLEAN_NUM_RE.match(avg_str) and len(comp_strs) >= 2 and all(_CLEAN_NUM_RE.match(s) for s in comp_strs):
                    with localcontext() as ctx:
                        ctx.prec = 50
                        vals = [Decimal(s) for s in comp_strs]
                        hws = [_decimal_half_width(s) for s in comp_strs]
                        m_cnt = Decimal(len(vals))
                        pt_mean = sum(vals) / m_cnt
                        lo_mean = sum(v - h for v, h in zip(vals, hws)) / m_cnt
                        hi_mean = sum(v + h for v, h in zip(vals, hws)) / m_cnt
                        rep_val = Decimal(avg_str)
                        rep_hw = _decimal_half_width(avg_str)
                        rep_lo = rep_val - rep_hw
                        rep_hi = rep_val + rep_hw
                        intersects = not (hi_mean < rep_lo or lo_mean > rep_hi)
                        exact_round_up = pt_mean.quantize(Decimal(avg_str), rounding=ROUND_HALF_UP) == rep_val
                        exact_round_even = pt_mean.quantize(Decimal(avg_str), rounding=ROUND_HALF_EVEN) == rep_val
                        if not intersects:
                            findings.append(
                                {
                                    "kind": "AI_MACRO_AVERAGE_OUT_OF_INTERVAL",
                                    "table_index": t_idx,
                                    "model_or_row": row_label,
                                    "component_count": len(vals),
                                    "reported_average": avg_str,
                                    "displayed_component_mean": str(round(pt_mean, 4)),
                                    "feasible_unrounded_mean_interval": [str(round(lo_mean, 4)), str(round(hi_mean, 4))],
                                    "reported_target_interval": [str(round(rep_lo, 4)), str(round(rep_hi, 4))],
                                    "observed_facts": (
                                        f"Table {t_idx} row '{row_label}': printed summary '{avg_str}' across "
                                        f"{len(vals)} displayed sub-scores (displayed mean {round(pt_mean, 4)})."
                                    ),
                                    "mathematical_tests": (
                                        f"Propagating individual cell rounding half-widths yields closed unweighted mean "
                                        f"interval [{round(lo_mean, 4)}, {round(hi_mean, 4)}], disjoint from [{round(rep_lo, 4)}, {round(rep_hi, 4)}]."
                                    ),
                                    "benign_explanations": (
                                        "Task-size / token-count weighted aggregation rather than unweighted macro-average, "
                                        "inclusion of omitted sub-tasks, or late sub-score update before summary refresh."
                                    ),
                                }
                            )
                        elif not (exact_round_up or exact_round_even):
                            findings.append(
                                {
                                    "kind": "AI_MACRO_AVERAGE_PRE_ROUNDING_COMPATIBLE",
                                    "table_index": t_idx,
                                    "model_or_row": row_label,
                                    "component_count": len(vals),
                                    "reported_average": avg_str,
                                    "displayed_component_mean": str(round(pt_mean, 4)),
                                    "feasible_unrounded_mean_interval": [str(round(lo_mean, 4)), str(round(hi_mean, 4))],
                                }
                            )
    return findings


def audit_clinical_ci_cells(text: str) -> list[dict[str, Any]]:
    """Scan Markdown tables for binomial `pct% [ci_low, ci_high]` cells under arm-header `(N = ...)`."""
    findings: list[dict[str, Any]] = []
    for t_idx, grid in enumerate(extract_markdown_tables(text), 1):
        headers = grid[0]
        arm_ns: dict[int, int] = {}
        for c_idx, h in enumerate(headers):
            m_n = _HEADER_ARM_N_RE.search(h)
            if m_n:
                raw_n = (m_n.group(1) or m_n.group(2)).replace(",", "")
                arm_ns[c_idx] = int(raw_n)
        if not arm_ns:
            continue
        for row in grid[1:]:
            if len(row) != len(headers):
                continue
            endpoint_label = row[0]
            if oa.is_continuous_percentage_measure(endpoint_label) or oa.is_derived_or_imputed_percentage_endpoint(endpoint_label):
                continue
            for c_idx, header_n in arm_ns.items():
                m_cell = _CLINICAL_PCT_CI_CELL_RE.search(row[c_idx])
                if not m_cell:
                    continue
                pct_s = m_cell.group("pct")
                ci_lo = m_cell.group("ci_lo")
                ci_hi = m_cell.group("ci_hi")
                denom_n = int(m_cell.group("row_n").replace(",", "")) if m_cell.group("row_n") else header_n
                count_k = int(m_cell.group("count").replace(",", "")) if m_cell.group("count") else None
                lat = oa.check_percentage_lattice(pct_s, denom_n, count_k=count_k)
                cands = oa.solve_clopper_pearson_candidates(pct_s, ci_lo, ci_hi, reported_n=denom_n, n_radius=25)
                exact_same_n = [c for c in cands if c.get("n") == denom_n]
                if not lat.get("consistent") or not exact_same_n:
                    findings.append(
                        {
                            "kind": "CLINICAL_PCT_CLOPPER_PEARSON_MISMATCH",
                            "table_index": t_idx,
                            "endpoint": endpoint_label,
                            "arm": headers[c_idx],
                            "reported_n": denom_n,
                            "reported_pct": pct_s,
                            "reported_95_ci": [ci_lo, ci_hi],
                            "lattice_check": lat,
                            "recovered_clopper_pearson_candidates": cands[:3],
                            "observed_facts": (
                                f"Table {t_idx} ('{endpoint_label}', '{headers[c_idx]}', N={denom_n}): "
                                f"reported {pct_s}% with 95% CI [{ci_lo}%, {ci_hi}%]."
                            ),
                            "mathematical_tests": (
                                f"Dual-rounding k/{denom_n} lattice consistent={lat.get('consistent')} "
                                f"(nearest k={lat.get('nearest_integer_k')} -> {lat.get('nearest_exact_pct')}%). "
                                f"Exact Clopper-Pearson 95% CI inversion over |n-{denom_n}|<=25 recovered: {cands[:2]}."
                            ),
                            "benign_explanations": (
                                "Visit-specific evaluable denominator n_eval differing from column-header enrolled N, "
                                "clerical row-template copy across adjacent visits, or normal-approximation / Wilson / "
                                "MI-pooled CI convention rather than exact Clopper-Pearson bounds."
                            ),
                        }
                    )
    return findings


def invoke_optional_mlx_slot_extractor(
    text: str,
    *,
    mlx_bridge_spec: pathlib.Path | None = None,
    slots_json_path: pathlib.Path | None = None,
    timeout_sec: int = 120,
) -> dict[str, Any]:
    """Load pre-extracted neural slots or invoke local-mlx's Apple Silicon MLX LoRA bridge out-of-process."""
    if slots_json_path is not None:
        raw = json.loads(slots_json_path.read_text(encoding="utf-8"))
        return {"source": f"slots_json:{slots_json_path.name}", "slots": raw.get("slots", raw if isinstance(raw, list) else [])}

    spec_path = resolve_mlx_bridge_spec_path(mlx_bridge_spec)
    if spec_path is None:
        return {"source": "mlx_bridge_unavailable_fallback_deterministic", "slots": []}

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    cmd_argv = spec.get("command_argv") or spec.get("invocation", {}).get("stdin_json_argv")
    if not isinstance(cmd_argv, list) or not all(isinstance(x, str) for x in cmd_argv):
        return {"source": "mlx_bridge_invalid_spec_fallback", "slots": []}

    req_payload: dict[str, Any] = {"text": text, "task": "auto", "adapter": "auto"}
    proc = subprocess.run(
        cmd_argv,
        input=json.dumps(req_payload, ensure_ascii=False),
        text=True,
        capture_output=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        return {"source": f"mlx_bridge_exit_{proc.returncode}", "slots": [], "stderr": proc.stderr[:300]}

    out = json.loads(proc.stdout)
    if "parsed_json" in out and isinstance(out.get("parsed_json"), dict):
        pjson = out["parsed_json"]
        slots = normalize_mlx_bridge_parsed_json(pjson, source_text=text)
        adapter_name = out.get("adapter_key") or spec.get("active_defaults", {}).get("text_slot_adapter_name", "local_mlx_lora")
        return {
            "source": f"mlx_lora:{adapter_name}",
            "adapter_sha256": out.get("adapter_sha256") or spec.get("active_defaults", {}).get("text_slot_adapter_sha256", ""),
            "elapsed_sec": out.get("elapsed_sec"),
            "slots": slots,
        }
    slots = out.get("slots", out if isinstance(out, list) else [])
    return {
        "source": f"mlx_lora:{spec.get('adapter_name', 'local_mlx_lora')}",
        "adapter_sha256": spec.get("adapter_sha256", ""),
        "slots": slots,
    }


def invoke_optional_mlx_batch_extractor(
    texts: list[str],
    *,
    mlx_bridge_spec: pathlib.Path | None = None,
    timeout_sec: int = 240,
) -> list[dict[str, Any]]:
    """Warm single-load batch extraction across multiple documents via openaudit-local-mlx-bridge/v1.2 (with v1.1 fallback)."""
    if not texts:
        return []
    spec_path = resolve_mlx_bridge_spec_path(mlx_bridge_spec)
    if spec_path is None:
        return [{"source": "mlx_bridge_unavailable_fallback_deterministic", "slots": []} for _ in texts]

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    inv = spec.get("invocation", {})
    use_raw_array = bool(inv.get("batch_stdin_array_argv"))
    batch_argv = inv.get("batch_stdin_array_argv") or spec.get("batch_command_argv") or inv.get("batch_stdin_json_argv")
    if isinstance(batch_argv, list) and all(isinstance(x, str) for x in batch_argv):
        req_items = [{"id": f"doc_{i}", "text": t, "task": "auto", "adapter": "auto"} for i, t in enumerate(texts)]
        stdin_payload = json.dumps(req_items if use_raw_array else {"batch": req_items}, ensure_ascii=False)
        proc = subprocess.run(
            batch_argv,
            input=stdin_payload,
            text=True,
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode == 0:
            out = json.loads(proc.stdout)
            results = out.get("results", out if isinstance(out, list) else [])
            if isinstance(results, list) and len(results) == len(texts):
                parsed_out: list[dict[str, Any]] = []
                default_name = spec.get("active_defaults", {}).get("text_slot_adapter_name", spec.get("adapter_name", "local_mlx_batch"))
                default_sha = spec.get("active_defaults", {}).get("text_slot_adapter_sha256", spec.get("adapter_sha256", ""))
                for idx_r, item in enumerate(results):
                    if isinstance(item, dict) and isinstance(item.get("parsed_json"), dict):
                        slots = normalize_mlx_bridge_parsed_json(item["parsed_json"], source_text=texts[idx_r])
                    elif isinstance(item, dict):
                        slots = item.get("slots", [])
                    else:
                        slots = []
                    parsed_out.append(
                        {
                            "source": f"mlx_lora_batch:{item.get('adapter_key', default_name) if isinstance(item, dict) else default_name}",
                            "adapter_sha256": (item.get("adapter_sha256") if isinstance(item, dict) else None) or default_sha,
                            "slots": slots,
                        }
                    )
                return parsed_out

    return [invoke_optional_mlx_slot_extractor(t, mlx_bridge_spec=spec_path, timeout_sec=timeout_sec) for t in texts]


def _clean_optional_num(val: Any) -> str | None:
    """Return normalized numeric string or None when LLM emits placeholders ('N/A', 'null', '-', '')."""
    if val is None or isinstance(val, bool):
        return None
    s = normalize_scientific_typography(str(val)).strip().rstrip("%").strip()
    if not s or s.lower() in ("n/a", "na", "null", "none", "nan", "nr", "nd", "-", "--"):
        return None
    try:
        Decimal(s)
        return s
    except Exception:
        return None


def _clean_optional_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    s = str(val).strip().replace(",", "")
    if not s or s.lower() in ("n/a", "na", "null", "none", "-"):
        return None
    try:
        n = int(s)
        return n if n > 0 else None
    except Exception:
        return None


_HTML_TAG_STRIP_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9:_-]*(?:\s[^<>]*)?>")


def _canonicalize_p_operator_token(tok: str) -> str:
    t = (tok or "").strip()
    if t in ("<=", "\\le", "\\leq", "\u2264"):
        return "<="
    if t in ("<", "\\lt"):
        return "<"
    if t in (">=", "\\ge", "\\geq", "\u2265"):
        return ">="
    if t in (">", "\\gt"):
        return ">"
    return "="


def _ground_p_operator_against_source(raw_op: Any, source_text: str, reported_p: Any = None) -> str:
    """Zero-trust span guard: anchor p_operator (=, <, <=, >, >=) to the verbatim operator adjacent to reported_p."""
    op = _canonicalize_p_operator_token(str(raw_op or "="))
    if not source_text:
        return op
    # Strip HTML/XML element tags first (turning table cells into `|` boundaries), then unescape `&lt;` / `&le;`
    tag_stripped = re.sub(r"</?t[dhr]\b[^<>]*>", " | ", source_text, flags=re.IGNORECASE)
    clean_src = html.unescape(_HTML_TAG_STRIP_RE.sub(" ", tag_stripped))

    p_str = _clean_optional_num(reported_p) if reported_p is not None else None
    if p_str:
        p_norm = p_str.strip().lstrip("+")
        lits = {re.escape(p_norm)}
        if p_norm.startswith("0."):
            lits.add(re.escape(p_norm[1:]))
        elif p_norm.startswith("."):
            lits.add(re.escape("0" + p_norm))
        lit_alt = "(?:" + "|".join(sorted(lits, key=len, reverse=True)) + ")"
        op_pat = r"(<=|<|\\leq\b|\\le\b|\\lt\b|\u2264|>=|>|\\geq\b|\\ge\b|\\gt\b|\u2265|=)"

        local_ops: set[str] = set()
        # 1) Explicit operator immediately preceding the numeric p literal (e.g. `p < .001`, `P \leq 0.05`, `| < 0.001 |`)
        for m in re.finditer(rf"(?:(?i:\bp)\s*|[\s|,&:;(\[]|^){op_pat}\s*{lit_alt}(?![0-9])", clean_src):
            local_ops.add(_canonicalize_p_operator_token(m.group(1)))
        # 2) If the reported_p literal itself appears in clean_src with zero adjacent inequality tokens, it is an exact `=`
        if not local_ops and re.search(rf"(?<![0-9.]){lit_alt}(?![0-9])", clean_src):
            local_ops.add("=")
        if len(local_ops) == 1:
            return next(iter(local_ops))
        if local_ops and op not in local_ops:
            return "=" if "=" in local_ops else sorted(local_ops)[0]

    # Fallback global class check on HTML-stripped source_text (strictly distinguishing <, <=, >, >=)
    if op == "<" and not re.search(r"(?:(?<!<)<(?!=)|\\lt\b)", clean_src):
        return "="
    if op == "<=" and not re.search(r"(?:<=|\\leq\b|\\le\b|\u2264)", clean_src):
        return "="
    if op == ">" and not re.search(r"(?:(?<!>)>(?!=)|\\gt\b)", clean_src):
        return "="
    if op == ">=" and not re.search(r"(?:>=|\\geq\b|\\ge\b|\u2265)", clean_src):
        return "="
    return op


def normalize_mlx_bridge_parsed_json(pjson: dict[str, Any], *, source_text: str = "") -> list[dict[str, Any]]:
    """Normalize local-mlx openaudit-local-mlx-bridge/v1.1..v1.5 parsed_json into symbolic verification slots."""
    slots: list[dict[str, Any]] = []
    task_type = str(pjson.get("task_type") or "").lower()

    if task_type == "clinical_table":
        for row in (pjson.get("rows") or []):
            if not isinstance(row, dict):
                continue
            metric = str(row.get("metric", ""))
            mkind = str(row.get("metric_kind", ""))
            if oa.is_continuous_percentage_measure(metric) or oa.is_derived_or_imputed_percentage_endpoint(metric):
                continue
            for cell in (row.get("cells") or []):
                if not isinstance(cell, dict):
                    continue
                inh_n = _clean_optional_int(cell.get("inherited_n"))
                if not inh_n:
                    continue
                if cell.get("pct") is not None and cell.get("mean") is None:
                    ci = cell.get("ci_95")
                    slots.append(
                        {
                            "slot_type": "clinical_binomial",
                            "label": f"{metric}::{cell.get('arm_name', '')}",
                            "n": int(inh_n),
                            "count_k": cell.get("count"),
                            "pct": str(cell["pct"]),
                            "ci_low": str(ci[0]) if isinstance(ci, list) and len(ci) == 2 else None,
                            "ci_high": str(ci[1]) if isinstance(ci, list) and len(ci) == 2 else None,
                        }
                    )
                if cell.get("mean") is not None and mkind != "continuous_pct" and not oa.is_composite_multi_item_scale(metric):
                    slots.append(
                        {
                            "slot_type": "grim",
                            "label": f"{metric}::{cell.get('arm_name', '')}",
                            "n": int(inh_n),
                            "mean": str(cell["mean"]),
                            "sd": str(cell["sd"]) if cell.get("sd") is not None else None,
                        }
                    )
        return slots

    if task_type == "ai_bench_table":
        for m_obj in (pjson.get("models") or []):
            if not isinstance(m_obj, dict):
                continue
            m_name = str(m_obj.get("model_name", "Model"))
            scores = m_obj.get("scores") or []
            comp_vals: list[str] = []
            for sc in scores:
                if not isinstance(sc, dict):
                    continue
                b_name = str(sc.get("benchmark", ""))
                s_val = str(sc.get("score", "")).strip()
                if s_val:
                    comp_vals.append(s_val)
                for b_key, denom in KNOWN_AI_BENCHMARK_DENOMINATORS.items():
                    if b_key in b_name.lower() and "." in s_val:
                        slots.append(
                            {
                                "slot_type": "ai_bench_lattice",
                                "model_name": m_name,
                                "benchmark": b_name,
                                "n": denom,
                                "score": s_val,
                                "sampling_tag": sc.get("sampling_tag"),
                            }
                        )
                        break
            rep_avg = m_obj.get("reported_average")
            if isinstance(rep_avg, dict) and rep_avg.get("value") and len(comp_vals) >= 2:
                slots.append(
                    {
                        "slot_type": "ai_macro_avg",
                        "model_name": m_name,
                        "components": comp_vals,
                        "reported_average": str(rep_avg["value"]),
                    }
                )
        return slots

    if task_type in ("sem_measurement_table", "sem_merged_cfa_table") or isinstance(pjson.get("constructs"), list):
        for c_obj in pjson.get("constructs") or []:
            if not isinstance(c_obj, dict):
                continue
            slots.append(
                {
                    "slot_type": "sem_measurement_table",
                    "construct": c_obj.get("construct") or c_obj.get("label") or "Construct",
                    "loadings": c_obj.get("loadings"),
                    "loading_ses": c_obj.get("loading_ses"),
                    "k": c_obj.get("k") or c_obj.get("items"),
                    "reported_cr": c_obj.get("reported_cr", c_obj.get("cr")),
                    "reported_ave": c_obj.get("reported_ave", c_obj.get("ave")),
                }
            )
        return slots

    if task_type == "multi_model_table":
        dfs_m = [d for d in (pjson.get("df") or []) if _clean_optional_num(d) is not None]
        slots.append(
            {
                "slot_type": "multi_model_table",
                "target_model": str(pjson.get("target_model") or ""),
                "predictor": str(pjson.get("predictor") or ""),
                "estimate_kind": str(pjson.get("estimate_kind") or ""),
                "estimate": _clean_optional_num(pjson.get("estimate")),
                "se": _clean_optional_num(pjson.get("se")),
                "stat_type": str(pjson.get("stat_type") or ""),
                "df1": dfs_m[0] if len(dfs_m) >= 1 else None,
                "df2": dfs_m[1] if len(dfs_m) >= 2 else None,
                "stat": _clean_optional_num(pjson.get("stat_value")),
                "p_operator": _ground_p_operator_against_source(
                    pjson.get("p_operator"), source_text, pjson.get("reported_p")
                ),
                "p": _clean_optional_num(pjson.get("reported_p")),
                "sample_n": _clean_optional_int(pjson.get("sample_n")),
            }
        )
        return slots

    if task_type == "sem_vs_sd_dispersion":
        dfs_s = [d for d in (pjson.get("df") or []) if _clean_optional_num(d) is not None]
        slots.append(
            {
                "slot_type": "sem_vs_sd_dispersion",
                "dispersion_kind": str(pjson.get("dispersion_kind") or "SD").upper(),
                "n1": _clean_optional_int(pjson.get("n1")),
                "mean1": _clean_optional_num(pjson.get("mean1")),
                "disp1": _clean_optional_num(pjson.get("disp1")),
                "n2": _clean_optional_int(pjson.get("n2")),
                "mean2": _clean_optional_num(pjson.get("mean2")),
                "disp2": _clean_optional_num(pjson.get("disp2")),
                "stat_type": str(pjson.get("stat_type") or ""),
                "df1": dfs_s[0] if len(dfs_s) >= 1 else None,
                "df2": dfs_s[1] if len(dfs_s) >= 2 else None,
                "stat": _clean_optional_num(pjson.get("stat_value")),
                "p_operator": _ground_p_operator_against_source(
                    pjson.get("p_operator"), source_text, pjson.get("reported_p")
                ),
                "p": _clean_optional_num(pjson.get("reported_p")),
            }
        )
        return slots

    if task_type == "contingency_2x2_table":
        slots.append(
            {
                "slot_type": "contingency_2x2_table",
                "a": _clean_optional_int(pjson.get("a")),
                "n1": _clean_optional_int(pjson.get("n1")),
                "c": _clean_optional_int(pjson.get("c")),
                "n2": _clean_optional_int(pjson.get("n2")),
                "b": _clean_optional_int(pjson.get("b")),
                "d": _clean_optional_int(pjson.get("d")),
                "test_kind": str(pjson.get("test_kind") or "unknown").lower(),
                "stat": _clean_optional_num(pjson.get("stat_value")),
                "p_operator": _ground_p_operator_against_source(
                    pjson.get("p_operator"), source_text, pjson.get("reported_p")
                ),
                "p": _clean_optional_num(pjson.get("reported_p")),
                "reported_or": _clean_optional_num(pjson.get("reported_or")),
            }
        )
        return slots

    if task_type in ("table_footnote_binding", "footnote_exemption_table") or isinstance(pjson.get("footnote_bindings"), list):
        bindings = pjson.get("footnote_bindings") if isinstance(pjson.get("footnote_bindings"), list) else [pjson]
        for b_obj in bindings:
            if not isinstance(b_obj, dict):
                continue
            slots.append(
                {
                    "slot_type": "table_footnote_binding",
                    "footnote_kind": str(b_obj.get("footnote_kind") or "unknown").lower(),
                    "target_label": str(b_obj.get("target_label") or b_obj.get("row_or_model") or "table_cell"),
                    "footnote_marker": str(b_obj.get("footnote_marker") or ""),
                    "footnote_text": str(b_obj.get("footnote_text") or b_obj.get("evidence_span") or ""),
                    "header_n": _clean_optional_int(b_obj.get("header_n")),
                    "footnote_n": _clean_optional_int(b_obj.get("footnote_n") or b_obj.get("effective_n")),
                    "avg_runs_r": _clean_optional_int(b_obj.get("avg_runs_r") or b_obj.get("runs_r")),
                    "single_run_n": _clean_optional_int(b_obj.get("single_run_n") or b_obj.get("benchmark_n")),
                    "benchmark": str(b_obj.get("benchmark") or ""),
                    "reported_score": _clean_optional_num(b_obj.get("reported_score") or b_obj.get("reported_pct")),
                    "ci_low": _clean_optional_num(b_obj.get("ci_low")),
                    "ci_high": _clean_optional_num(b_obj.get("ci_high")),
                    "mean": _clean_optional_num(b_obj.get("mean")),
                    "dispersion": _clean_optional_num(b_obj.get("dispersion") or b_obj.get("sd") or b_obj.get("sem")),
                    "dispersion_kind": str(b_obj.get("dispersion_kind") or "").upper(),
                    "items_per_scale": _clean_optional_int(b_obj.get("items_per_scale")) or 1,
                    "loadings": b_obj.get("loadings") if isinstance(b_obj.get("loadings"), list) else None,
                    "reported_cr": _clean_optional_num(b_obj.get("reported_cr") or b_obj.get("cr")),
                    "reported_ave": _clean_optional_num(b_obj.get("reported_ave") or b_obj.get("ave")),
                    "_had_neural_verdict": ("verdict" in b_obj or "status" in b_obj or "verdict" in pjson),
                }
            )
        return slots

    if (
        task_type == "rng_context_triage"
        or pjson.get("sub_track") == "rng_context_triage"
        or "explicit_plot_jitter_or_bee_swarm" in pjson
        or "explicit_simulation_or_monte_carlo" in pjson
        or "is_categorical_plot_jitter" in pjson
        or "disclosed_simulation" in pjson
    ):
        slots.append(
            {
                "slot_type": "rng_context_triage",
                "disclosed_simulation": bool(
                    pjson.get("explicit_simulation_or_monte_carlo", pjson.get("disclosed_simulation", False))
                ),
                "is_categorical_plot_jitter": bool(
                    pjson.get("explicit_plot_jitter_or_bee_swarm", pjson.get("is_categorical_plot_jitter", False))
                ),
                "measured_outcome_claimed": bool(pjson.get("measured_outcome_claimed", True)),
                "evidence_span": str(
                    pjson.get("generator_or_seed_mentioned") or pjson.get("evidence_span") or source_text or ""
                ),
            }
        )
        return slots

    if (
        task_type == "ancova_rm_prose"
        or pjson.get("sub_track") == "ancova_rm_prose"
        or pjson.get("design_model")
        or pjson.get("covariates_c") is not None
        or pjson.get("covariate_count") is not None
        or isinstance(pjson.get("tests"), list)
    ):
        g_ns = pjson.get("group_ns") if isinstance(pjson.get("group_ns"), list) else []
        inferred_g = pjson.get("groups_g", len(g_ns) if len(g_ns) >= 2 else pjson.get("groups"))
        if inferred_g is None and source_text:
            word_map = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
            m_arm = re.search(r"\b(two|three|four|five|six|\d+)[-\s]+(?:arm|group|cohort)s?\b", source_text, re.I)
            if m_arm:
                tok_a = m_arm.group(1).lower()
                inferred_g = word_map.get(tok_a, int(tok_a) if tok_a.isdigit() else None)
        cov_cnt = pjson.get("covariate_count", pjson.get("covariates_c", 0))
        tot_n_v = pjson.get("total_n", pjson.get("sample_n"))
        is_xover = bool(pjson.get("is_within_subject_crossover", False))
        tests_arr = pjson.get("tests") if isinstance(pjson.get("tests"), list) and pjson.get("tests") else [pjson]
        for t_obj in tests_arr:
            if not isinstance(t_obj, dict):
                continue
            dfs_a = [d for d in (t_obj.get("df") or []) if _clean_optional_num(d) is not None]
            slots.append(
                {
                    "slot_type": "ancova_rm_prose",
                    "design": "rm_crossover" if is_xover else str(pjson.get("design_model") or pjson.get("design") or "between_ancova"),
                    "total_n": tot_n_v,
                    "groups_g": inferred_g,
                    "covariates_c": cov_cnt,
                    "timepoints_t": pjson.get("timepoints_t", pjson.get("within_levels")),
                    "effect_label": str(t_obj.get("label") or ""),
                    "stat_type": str(t_obj.get("stat_type") or "f"),
                    "df1": t_obj.get("df1", dfs_a[0] if len(dfs_a) >= 1 else None),
                    "df2": t_obj.get("df2", dfs_a[1] if len(dfs_a) >= 2 else None),
                    "stat": _clean_optional_num(t_obj.get("stat_value") or t_obj.get("stat")),
                    "p_operator": _ground_p_operator_against_source(
                        t_obj.get("p_operator"), source_text, t_obj.get("reported_p") or t_obj.get("p")
                    ),
                    "p": _clean_optional_num(t_obj.get("reported_p") or t_obj.get("p")),
                    "partial_eta2": _clean_optional_num(t_obj.get("eta_p2")),
                }
            )
        return slots

    # Default: local-mlx SLOT_V3/V4/V5_SYSTEM_PROMPT single/prose excerpt schema
    st_val = _clean_optional_num(pjson.get("stat_value"))
    rp_val = _clean_optional_num(pjson.get("reported_p"))
    if pjson.get("stat_type") and st_val is not None and rp_val is not None:
        dfs = [d for d in (pjson.get("df") or []) if _clean_optional_num(d) is not None]
        slots.append(
            {
                "slot_type": "stat_triplet",
                "stat_type": str(pjson["stat_type"]).strip(),
                "df1": dfs[0] if len(dfs) >= 1 else None,
                "df2": dfs[1] if len(dfs) >= 2 else None,
                "stat": st_val,
                "op": _ground_p_operator_against_source(pjson.get("p_operator"), source_text, rp_val),
                "p": rp_val,
            }
        )
    sn_val = _clean_optional_int(pjson.get("sample_n"))
    rm_val = _clean_optional_num(pjson.get("reported_mean"))
    rsd_val = _clean_optional_num(pjson.get("reported_sd"))
    if sn_val is not None and rm_val is not None:
        slots.append(
            {
                "slot_type": "grim",
                "label": str(pjson.get("group_label") or "cohort"),
                "n": sn_val,
                "mean": rm_val,
                "sd": rsd_val,
            }
        )
    return slots


def _symbolic_verify_sem_slot(
    loadings: list[str] | None,
    *,
    reported_cr: str | None,
    reported_ave: str | None,
    k: int | None,
    label: str,
) -> dict[str, Any]:
    """Deterministic 50-digit Decimal closed-interval SEM CR/AVE verifier (compatible with frozen v0.4.1 & candidate kernel)."""
    if hasattr(oa, "verify_sem_construct"):
        return oa.verify_sem_construct(  # type: ignore[attr-defined]
            loadings,
            reported_cr=reported_cr,
            reported_ave=reported_ave,
            k=k,
            label=label,
        )
    # Self-contained 50-digit Decimal closed-interval fallback when bound to frozen repos/truthlens-openaudit v0.4.1
    with localcontext() as ctx:
        ctx.prec = 50
        try:
            cr_v = Decimal(reported_cr.lstrip(".")) if (reported_cr and not reported_cr.startswith(".")) else (Decimal("0" + reported_cr) if reported_cr else None)
            ave_v = Decimal(reported_ave.lstrip(".")) if (reported_ave and not reported_ave.startswith(".")) else (Decimal("0" + reported_ave) if reported_ave else None)
        except InvalidOperation as exc:
            return {"label": label, "status": "SEM_INPUT_ERROR", "error": str(exc)}
        cr_hw = _decimal_half_width(reported_cr if not (reported_cr or "").startswith(".") else "0" + str(reported_cr)) if reported_cr else Decimal(0)
        ave_hw = _decimal_half_width(reported_ave if not (reported_ave or "").startswith(".") else "0" + str(reported_ave)) if reported_ave else Decimal(0)

        if not loadings:
            if k is None or k < 2 or cr_v is None or ave_v is None:
                return {"label": label, "status": "SEM_INPUT_ERROR", "error": "Requires loadings or (k>=2, CR, AVE)"}
            k_d = Decimal(k)
            ave_hi = min(Decimal(1), ave_v + ave_hw)
            ave_lo = max(Decimal(0), ave_v - ave_hw)
            cr_max = (k_d * ave_hi) / (Decimal(1) + (k_d - Decimal(1)) * ave_hi)
            q_lo = k_d * ave_lo
            m_i = max(0, min(k, int(q_lo.to_integral_value(rounding="ROUND_FLOOR"))))
            s_min = Decimal(m_i) + max(Decimal(0), q_lo - Decimal(m_i)).sqrt()
            cr_min = (s_min * s_min) / (s_min * s_min + max(Decimal(0), k_d - q_lo))
            ok = not (cr_max < (cr_v - cr_hw) or cr_min > (cr_v + cr_hw))
            return {
                "label": label,
                "mode": "SUMMARY_ENVELOPE",
                "k": k,
                "status": "SEM_CONSISTENT" if ok else "SEM_DISCREPANCY",
                "cr_feasible_envelope_given_ave": [f"{cr_min:.6f}", f"{cr_max:.6f}"],
            }

        if len(loadings) < 2:
            return {"label": label, "status": "SEM_INPUT_ERROR", "error": "Requires k >= 2 loadings"}
        lams: list[Decimal] = []
        hws: list[Decimal] = []
        for raw_l in loadings:
            s_l = ("0" + raw_l) if raw_l.startswith(".") else (("-0" + raw_l[1:]) if raw_l.startswith("-.") else raw_l)
            try:
                lv = Decimal(s_l)
            except InvalidOperation as exc:
                return {"label": label, "status": "SEM_INPUT_ERROR", "error": str(exc)}
            lh = _decimal_half_width(s_l)
            if abs(lv) - lh > Decimal(1):
                return {"label": label, "status": "SEM_EXEMPT_UNSTANDARDIZED", "k": len(loadings)}
            lams.append(lv)
            hws.append(lh)

        k_d = Decimal(len(lams))
        l_lo = [max(Decimal(0), abs(v) - h) for v, h in zip(lams, hws)]
        l_hi = [min(Decimal(1), abs(v) + h) for v, h in zip(lams, hws)]
        q_lo = sum((x * x for x in l_lo), Decimal(0))
        q_hi = sum((x * x for x in l_hi), Decimal(0))
        ave_lo, ave_hi = q_lo / k_d, q_hi / k_d
        s_lo = sum(l_lo, Decimal(0))
        s_hi = sum(l_hi, Decimal(0))
        cr_lo = (s_lo * s_lo) / (s_lo * s_lo + max(Decimal(0), k_d - q_lo))
        cr_hi = (s_hi * s_hi) / (s_hi * s_hi + max(Decimal(0), k_d - q_hi))

        ave_ok = True if ave_v is None else not (ave_hi < (ave_v - ave_hw) or ave_lo > (ave_v + ave_hw))
        cr_ok = True if cr_v is None else not (cr_hi < (cr_v - cr_hw) or cr_lo > (cr_v + cr_hw))
        joint_ok = ave_ok and cr_ok
        if joint_ok and ave_v is not None and cr_v is not None:
            a_feas_hi = min(ave_hi, ave_v + ave_hw)
            cr_cs_max = (k_d * a_feas_hi) / (Decimal(1) + (k_d - Decimal(1)) * a_feas_hi)
            if cr_cs_max < (cr_v - cr_hw):
                joint_ok = False
        return {
            "label": label,
            "mode": "FULL_LOADINGS",
            "k": len(lams),
            "status": "SEM_CONSISTENT" if joint_ok else "SEM_DISCREPANCY",
            "attainable_intervals": {
                "cr": [f"{cr_lo:.6f}", f"{cr_hi:.6f}"],
                "ave": [f"{ave_lo:.6f}", f"{ave_hi:.6f}"],
            },
        }


def _symbolic_verify_ancova_rm_slot(slot: dict[str, Any], *, slot_index: int) -> dict[str, Any] | None:
    """Verify ANCOVA / one-way ANOVA / RM-ANOVA structural degrees-of-freedom conservation & exact F/t -> p interval."""
    design = str(slot.get("design") or "between_ancova").lower()
    tot_n = _clean_optional_int(slot.get("total_n"))
    grp_g = _clean_optional_int(slot.get("groups_g"))
    cov_c = _clean_optional_int(slot.get("covariates_c")) or 0
    tp_t = _clean_optional_int(slot.get("timepoints_t"))
    df1_s = _clean_optional_num(slot.get("df1"))
    df2_s = _clean_optional_num(slot.get("df2"))
    stat_s = _clean_optional_num(slot.get("stat"))
    p_s = _clean_optional_num(slot.get("p"))
    p_op = str(slot.get("p_operator") or "=")

    p_check: dict[str, Any] | None = None
    if stat_s and p_s and df1_s:
        try:
            p_check = oa.verify_stat_triplet(
                str(slot.get("stat_type") or "f"),
                stat_s,
                p_s,
                df1=df1_s,
                df2=df2_s,
                p_operator=p_op,
            )
        except (ValueError, TypeError, ArithmeticError):
            p_check = None

    df_check: dict[str, Any] = {"checked": False}
    if df1_s is not None and df2_s is not None:
        try:
            d1_f = Decimal(df1_s)
            d2_f = Decimal(df2_s)
            if "rm" in design and tot_n is not None and tp_t is not None and tp_t >= 2 and tot_n >= 2:
                exp_d1 = Decimal(tp_t - 1)
                exp_d2 = Decimal((tp_t - 1) * (tot_n - 1))
                # Allow exact unadjusted df OR Greenhouse-Geisser / Huynh-Feldt epsilon scaling df2 / df1 ≈ N - 1
                ratio_ok = d1_f > 0 and abs((d2_f / d1_f) - Decimal(tot_n - 1)) <= Decimal("0.15")
                unadj_ok = (d1_f == exp_d1 and d2_f == exp_d2)
                df_check = {
                    "checked": True,
                    "design": "rm_anova",
                    "expected_unadjusted_df": [str(exp_d1), str(exp_d2)],
                    "reported_df": [df1_s, df2_s],
                    "consistent": bool(unadj_ok or (Decimal(0) < d1_f <= exp_d1 and ratio_ok)),
                    "sphericity_epsilon_candidate": bool(not unadj_ok and ratio_ok),
                }
            elif tot_n is not None and grp_g is not None and grp_g >= 2 and tot_n > grp_g + cov_c:
                exp_d1 = Decimal(grp_g - 1)
                exp_d2 = Decimal(tot_n - grp_g - cov_c)
                df_ok = (d1_f == exp_d1 and d2_f == exp_d2)
                unadj_oneway_match = (cov_c > 0 and d1_f == exp_d1 and d2_f == Decimal(tot_n - grp_g))
                df_check = {
                    "checked": True,
                    "design": "between_ancova" if cov_c > 0 else "oneway_anova",
                    "expected_df": [str(exp_d1), str(exp_d2)],
                    "reported_df": [df1_s, df2_s],
                    "consistent": bool(df_ok),
                    "df2_delta": str(d2_f - exp_d2),
                    "omitted_covariate_df_candidate": bool(unadj_oneway_match),
                }
        except (InvalidOperation, ZeroDivisionError):
            pass

    if p_check is None and not df_check.get("checked"):
        return None
    return {
        "slot_index": slot_index,
        "neural_verdict_discarded": "verdict" in slot or "status" in slot,
        "df_conservation": df_check,
        "stat_triplet_verification": p_check,
    }


def _symbolic_verify_rng_context_slot(slot: dict[str, Any], *, slot_index: int) -> dict[str, Any]:
    """Deterministically verify neural RNG context triage annotations without trusting ungrounded LLM labels."""
    ev = str(slot.get("evidence_span") or "").strip()
    sim_kw = bool(
        re.search(
            r"\b(?:simulat(?:e|ed|ion)|synthetic|monte[\s_-]*carlo|placeholder|bootstrap|set\.seed|random[\s_-]*seed)\b",
            ev,
            re.I,
        )
    )
    jit_kw = bool(
        re.search(
            r"\b(?:jitter(?:ed|ing)?|geom_jitter|beeswarm|strip[\s_-]*plot|horizontal[\s_-]*offset)\b",
            ev,
            re.I,
        )
    )
    if jit_kw:
        det_cat = "BENIGN_PLOT_JITTER_EXEMPT"
    elif sim_kw:
        det_cat = "SIMULATION_DISCLOSED_EXEMPT"
    else:
        det_cat = "NO_VERIFIED_DISCLOSURE_IN_SPAN"
    return {
        "slot_index": slot_index,
        "evidence_span": ev[:240],
        "neural_claimed_simulation": bool(slot.get("disclosed_simulation", False)),
        "neural_claimed_jitter": bool(slot.get("is_categorical_plot_jitter", False)),
        "symbolic_span_classification": det_cat,
    }


def _symbolic_verify_table_footnote_slot(slot: dict[str, Any], *, slot_index: int) -> dict[str, Any] | None:
    """Deterministically verify table cells coupled with bottom asterisk/dagger footnotes (*avg@R, †mITT n, ‡pop SD/SEM)."""
    fkind = str(slot.get("footnote_kind") or "").lower()
    ftxt = str(slot.get("footnote_text") or "").strip()
    label = str(slot.get("target_label") or f"footnote_slot_{slot_index}")
    discarded = bool(slot.get("_had_neural_verdict") or "verdict" in slot or "status" in slot)

    # 1) *avg@R / multi-sample benchmark rollout denominator override
    if fkind in ("avg_at_r", "multi_run_avg") or (slot.get("avg_runs_r") and slot.get("reported_score")):
        r_runs = _clean_optional_int(slot.get("avg_runs_r"))
        score_s = _clean_optional_num(slot.get("reported_score"))
        bench_s = str(slot.get("benchmark") or "")
        base_n = _clean_optional_int(slot.get("single_run_n"))
        if base_n is None and bench_s:
            for b_key, b_den in KNOWN_AI_BENCHMARK_DENOMINATORS.items():
                if b_key in bench_s.lower():
                    base_n = b_den
                    break
        if base_n and r_runs and score_s:
            # Guard: confirm footnote text actually mentions R or multi-run / pass / avg / sample
            span_has_r = bool(
                re.search(rf"(?:\b{r_runs}\b|avg\s*@|pass\s*@|\bruns?\b|\bsamples?\b|\brollouts?\b)", ftxt, re.I)
            )
            single_lat = oa.check_percentage_lattice(score_s, base_n)
            eff_lat = oa.check_percentage_lattice(score_s, base_n * r_runs)
            if eff_lat.get("consistent") and span_has_r:
                status = (
                    "BENIGN_EXEMPT_FOOTNOTE_AVG_AT_R"
                    if not single_lat.get("consistent")
                    else "CONSISTENT_SINGLE_AND_AVG_AT_R"
                )
            elif eff_lat.get("consistent") and not span_has_r:
                status = "UNGROUNDED_FOOTNOTE_CLAIM_NEEDS_REVIEW"
            else:
                status = "DISCREPANCY_PERSISTS_UNDER_FOOTNOTE_AVG_AT_R"
            return {
                "slot_index": slot_index,
                "label": label,
                "footnote_kind": "avg_at_r",
                "neural_verdict_discarded": discarded,
                "single_run_n": base_n,
                "avg_runs_r": r_runs,
                "effective_rollouts": base_n * r_runs,
                "footnote_span_verified": span_has_r,
                "single_run_lattice_consistent": bool(single_lat.get("consistent")),
                "effective_lattice_consistent": bool(eff_lat.get("consistent")),
                "status": status,
            }

    # 2) †mITT / per-protocol / evaluable sample-size override in clinical or survey tables
    if fkind in ("evaluable_n_override", "mitt_n", "denominator_override") or (
        slot.get("footnote_n") and slot.get("reported_score")
    ):
        hdr_n = _clean_optional_int(slot.get("header_n"))
        fn_n = _clean_optional_int(slot.get("footnote_n"))
        pct_s = _clean_optional_num(slot.get("reported_score"))
        if fn_n and pct_s:
            span_has_n = str(fn_n) in ftxt.replace(",", "")
            hdr_lat = oa.check_percentage_lattice(pct_s, hdr_n) if hdr_n else None
            fn_lat = oa.check_percentage_lattice(pct_s, fn_n)
            ci_lo = _clean_optional_num(slot.get("ci_low"))
            ci_hi = _clean_optional_num(slot.get("ci_high"))
            cp_cands = (
                oa.solve_clopper_pearson_candidates(pct_s, ci_lo, ci_hi, reported_n=fn_n)[:3]
                if (ci_lo and ci_hi)
                else []
            )
            cp_matches_fn = (not (ci_lo and ci_hi)) or any(c.get("n") == fn_n for c in cp_cands)
            if fn_lat.get("consistent") and cp_matches_fn and span_has_n:
                status = "BENIGN_EXEMPT_FOOTNOTE_EVALUABLE_N"
            elif not span_has_n:
                status = "UNGROUNDED_FOOTNOTE_N_CLAIM"
            else:
                status = "DISCREPANCY_PERSISTS_UNDER_FOOTNOTE_N"
            return {
                "slot_index": slot_index,
                "label": label,
                "footnote_kind": "evaluable_n_override",
                "neural_verdict_discarded": discarded,
                "header_n": hdr_n,
                "footnote_n": fn_n,
                "footnote_span_verified": span_has_n,
                "header_lattice_consistent": hdr_lat.get("consistent") if hdr_lat else None,
                "footnote_lattice_consistent": bool(fn_lat.get("consistent")),
                "clopper_pearson_matches_footnote_n": cp_matches_fn,
                "status": status,
            }

    # 3) ‡population SD (ddof=0) or mean ± SEM footnote binding
    if fkind in ("population_sd_or_sem", "population_sd", "mean_sem") or (
        slot.get("mean") and slot.get("dispersion") and (slot.get("footnote_n") or slot.get("header_n"))
    ):
        mean_s = _clean_optional_num(slot.get("mean"))
        disp_s = _clean_optional_num(slot.get("dispersion"))
        n_v = _clean_optional_int(slot.get("footnote_n") or slot.get("header_n"))
        dkind = str(slot.get("dispersion_kind") or "SAMPLE_SD").upper()
        k_items = _clean_optional_int(slot.get("items_per_scale")) or 1
        if mean_s and disp_s and n_v:
            is_sem_span = bool(re.search(r"\b(?:SEM|standard\s+error)\b", ftxt, re.I))
            is_pop_span = bool(re.search(r"\b(?:population\s+SD|ddof\s*=\s*0|divid(?:ed|ing)\s+by\s+N\b)", ftxt, re.I))
            if dkind == "SEM" and is_sem_span:
                g_res = oa.check_grim_grimmer_sprite(
                    mean=mean_s,
                    n=n_v,
                    dispersion=disp_s,
                    dispersion_kind="SEM",
                    items_per_scale=k_items,
                    label=label,
                )
                ok = g_res.get("status") in (oa.GRIM_STATUS_CONSISTENT, oa.GRIM_STATUS_UNINFORMATIVE, oa.GRIM_STATUS_ROUNDING_DEPENDENT)
                status = "BENIGN_EXEMPT_FOOTNOTE_SEM_CONVERTED" if ok else "DISCREPANCY_PERSISTS_AFTER_SEM_CONVERSION"
            else:
                g_res = oa.check_grim_grimmer_sprite(mean=mean_s, n=n_v, dispersion=disp_s, items_per_scale=k_items, label=label)
                if g_res.get("status") == oa.GRIM_STATUS_POPULATION_SD_ONLY and is_pop_span:
                    status = "BENIGN_EXEMPT_FOOTNOTE_POPULATION_SD"
                elif g_res.get("status") in (oa.GRIM_STATUS_CONSISTENT, oa.GRIM_STATUS_UNINFORMATIVE):
                    status = "CONSISTENT_SAMPLE_SD"
                else:
                    status = str(g_res.get("status") or "GRANULARITY_MISMATCH")
            return {
                "slot_index": slot_index,
                "label": label,
                "footnote_kind": "population_sd_or_sem",
                "neural_verdict_discarded": discarded,
                "dispersion_kind": dkind,
                "n": n_v,
                "symbolic_grim_grimmer_status": g_res.get("status"),
                "status": status,
            }

    # 4) §SEM / CFA correlated residual error terms footnote
    if fkind in ("sem_correlated_errors", "sem_correlated_errors_or_unstandardized") or isinstance(slot.get("loadings"), list):
        lds = [str(x).strip() for x in (slot.get("loadings") or []) if str(x).strip()]
        r_cr = _clean_optional_num(slot.get("reported_cr"))
        r_ave = _clean_optional_num(slot.get("reported_ave"))
        if len(lds) >= 2 and (r_cr or r_ave):
            sem_res = _symbolic_verify_sem_slot(lds, reported_cr=r_cr, reported_ave=r_ave, k=len(lds), label=label)
            corr_span = bool(
                re.search(
                    r"\b(?:correlated\s+(?:error|residual|uniqueness)|error\s+covariance|cov\s*\(\s*e|modification\s+ind)",
                    ftxt,
                    re.I,
                )
            )
            st = sem_res.get("status")
            if st != "SEM_CONSISTENT" and corr_span:
                final_st = "BENIGN_EXEMPT_SEM_CORRELATED_ERRORS_FOOTNOTE"
            else:
                final_st = str(st)
            return {
                "slot_index": slot_index,
                "label": label,
                "footnote_kind": "sem_correlated_errors",
                "neural_verdict_discarded": discarded,
                "correlated_error_span_verified": corr_span,
                "uncorrelated_sem_result": sem_res,
                "status": final_st,
            }
    return None


def verify_neural_slots_symbolically(slots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Re-verify every neural slot exclusively through 50-digit Decimal symbolic solvers (discarding LLM verdicts)."""
    verified: list[dict[str, Any]] = []
    for idx, slot in enumerate(slots):
        if not isinstance(slot, dict):
            continue
        # Strip any neural opinion/verdict keys before symbolic verification
        kind = str(slot.get("slot_type") or slot.get("kind") or "stat_triplet").lower()
        if kind in ("stat_triplet", "stat", "anova", "t_test", "chi2"):
            stat_type = str(slot.get("stat_type", "")).strip()
            stat_val = str(slot.get("stat", "")).strip()
            p_val = str(slot.get("p", "")).strip()
            p_op = str(slot.get("p_operator") or slot.get("op") or "=").strip()
            if not (stat_type and stat_val and p_val):
                continue
            try:
                res = oa.verify_stat_triplet(
                    stat_type,
                    stat_val,
                    p_val,
                    df1=slot.get("df1"),
                    df2=slot.get("df2"),
                    p_operator=p_op,
                )
            except (ValueError, TypeError, ArithmeticError):
                continue
            eta_str = slot.get("partial_eta2") or slot.get("eta_p2")
            if eta_str is not None and stat_type.lower() == "f" and slot.get("df1") and slot.get("df2"):
                eta_calc = compute_anova_partial_eta2(stat_val, str(slot["df1"]), str(slot["df2"]))
                if eta_calc:
                    res["reported_partial_eta2"] = str(eta_str)
                    res["recomputed_partial_eta2"] = eta_calc
            res["slot_index"] = idx
            res["neural_verdict_discarded"] = "verdict" in slot or "status" in slot
            verified.append({"slot_kind": "STAT_TRIPLET", "symbolic_result": res})
        elif kind in ("grim", "grim_grimmer", "mean_sd"):
            mean_s = _clean_optional_num(slot.get("mean"))
            n_val = _clean_optional_int(slot.get("n"))
            disp_s = _clean_optional_num(slot.get("sd") if slot.get("sd") is not None else slot.get("dispersion"))
            if mean_s is None or n_val is None:
                continue
            try:
                res = oa.check_grim_grimmer_sprite(
                    mean=mean_s,
                    n=n_val,
                    dispersion=disp_s,
                    items_per_scale=int(slot.get("items_per_scale", 1)),
                    label=str(slot.get("label", f"slot_{idx}")),
                )
                verified.append({"slot_kind": "GRIM_GRIMMER", "symbolic_result": res})
            except (ValueError, TypeError, ArithmeticError):
                continue
        elif kind in ("clinical_binomial", "percentage_ci"):
            pct_s = _clean_optional_num(slot.get("pct"))
            denom_n = _clean_optional_int(slot.get("n"))
            if pct_s is None or denom_n is None:
                continue
            count_k = _clean_optional_int(slot.get("count_k"))
            lat = oa.check_percentage_lattice(pct_s, denom_n, count_k=count_k)
            entry: dict[str, Any] = {
                "label": slot.get("label", f"slot_{idx}"),
                "lattice": lat,
                "reported_n": denom_n,
                "reported_pct": pct_s,
            }
            ci_lo = _clean_optional_num(slot.get("ci_low"))
            ci_hi = _clean_optional_num(slot.get("ci_high"))
            if ci_lo is not None and ci_hi is not None:
                entry["clopper_pearson_candidates"] = oa.solve_clopper_pearson_candidates(
                    pct_s, ci_lo, ci_hi, reported_n=denom_n
                )[:3]
            verified.append({"slot_kind": "CLINICAL_BINOMIAL", "symbolic_result": entry})
        elif kind == "ai_bench_lattice":
            s_val = _clean_optional_num(slot.get("score"))
            denom = _clean_optional_int(slot.get("n"))
            if s_val is None or denom is None:
                continue
            lat = oa.check_percentage_lattice(s_val, denom)
            comp_r = [
                r_m for r_m in (2, 3, 4, 5, 8, 16, 32, 64)
                if oa.check_percentage_lattice(s_val, denom * r_m).get("consistent")
            ][:3] if not lat.get("consistent") else [1]
            verified.append(
                {
                    "slot_kind": "AI_BENCH_LATTICE",
                    "symbolic_result": {
                        "model_name": slot.get("model_name"),
                        "benchmark": slot.get("benchmark"),
                        "single_run_n": denom,
                        "lattice": lat,
                        "compatible_avg_at_r": comp_r,
                    },
                }
            )
        elif kind == "ai_macro_avg":
            comp_strs = [str(x).strip().rstrip("%") for x in slot.get("components", [])]
            avg_str = str(slot["reported_average"]).strip().rstrip("%")
            if len(comp_strs) >= 2 and all(_CLEAN_NUM_RE.match(s) for s in comp_strs) and _CLEAN_NUM_RE.match(avg_str):
                with localcontext() as ctx:
                    ctx.prec = 50
                    vals = [Decimal(s) for s in comp_strs]
                    hws = [_decimal_half_width(s) for s in comp_strs]
                    m_cnt = Decimal(len(vals))
                    lo_mean = sum(v - h for v, h in zip(vals, hws)) / m_cnt
                    hi_mean = sum(v + h for v, h in zip(vals, hws)) / m_cnt
                    rep_val = Decimal(avg_str)
                    rep_hw = _decimal_half_width(avg_str)
                    intersects = not (hi_mean < (rep_val - rep_hw) or lo_mean > (rep_val + rep_hw))
                    verified.append(
                        {
                            "slot_kind": "AI_MACRO_AVERAGE",
                            "symbolic_result": {
                                "model_name": slot.get("model_name"),
                                "reported_average": avg_str,
                                "feasible_interval": [str(round(lo_mean, 4)), str(round(hi_mean, 4))],
                                "consistent_with_unweighted_interval": intersects,
                            },
                        }
                    )
        elif kind in ("sem_measurement_table", "sem_construct", "sem_cr_ave"):
            raw_lds = slot.get("loadings")
            lds_clean = [str(x).strip() for x in raw_lds if str(x).strip()] if isinstance(raw_lds, list) else None
            r_cr = str(slot["reported_cr"]).strip() if slot.get("reported_cr") is not None else (
                str(slot["cr"]).strip() if slot.get("cr") is not None else None
            )
            r_ave = str(slot["reported_ave"]).strip() if slot.get("reported_ave") is not None else (
                str(slot["ave"]).strip() if slot.get("ave") is not None else None
            )
            k_val = _clean_optional_int(slot.get("k") if slot.get("k") is not None else slot.get("items"))
            lbl_s = str(slot.get("construct") or slot.get("label") or f"sem_slot_{idx}")
            sem_sym = _symbolic_verify_sem_slot(lds_clean, reported_cr=r_cr, reported_ave=r_ave, k=k_val, label=lbl_s)
            sem_sym["slot_index"] = idx
            sem_sym["neural_verdict_discarded"] = "verdict" in slot or "status" in slot
            verified.append({"slot_kind": "SEM_MEASUREMENT_TABLE", "symbolic_result": sem_sym})
        elif kind in ("ancova_rm_prose", "ancova_df", "rm_anova_df"):
            anc_sym = _symbolic_verify_ancova_rm_slot(slot, slot_index=idx)
            if anc_sym is not None:
                verified.append({"slot_kind": "ANCOVA_RM_PROSE", "symbolic_result": anc_sym})
        elif kind in ("rng_context_triage", "rng_context"):
            rng_sym = _symbolic_verify_rng_context_slot(slot, slot_index=idx)
            verified.append({"slot_kind": "RNG_CONTEXT_TRIAGE", "symbolic_result": rng_sym})
        elif kind == "multi_model_table":
            st_t = str(slot.get("stat_type") or "").strip()
            st_v = str(slot.get("stat") or "").strip()
            p_v = str(slot.get("p") or "").strip()
            p_op = str(slot.get("p_operator") or "=").strip()
            mm_res: dict[str, Any] = {
                "slot_index": idx,
                "target_model": slot.get("target_model"),
                "predictor": slot.get("predictor"),
            }
            if st_t and st_v and p_v:
                try:
                    mm_res["stat_triplet"] = oa.verify_stat_triplet(
                        st_t, st_v, p_v, df1=slot.get("df1"), df2=slot.get("df2"), p_operator=p_op
                    )
                except (ValueError, TypeError, ArithmeticError):
                    pass
            elif slot.get("estimate") and slot.get("se") and p_v:
                try:
                    with localcontext() as ctx:
                        ctx.prec = 50
                        est_d = Decimal(str(slot["estimate"]))
                        se_d = Decimal(str(slot["se"]))
                        if se_d > 0:
                            z_imp = f"{abs(est_d / se_d):.6f}"
                            mm_res["implied_wald_z"] = oa.verify_stat_triplet("z", z_imp, p_v, p_operator=p_op)
                except (InvalidOperation, ValueError, TypeError, ArithmeticError):
                    pass
            verified.append({"slot_kind": "MULTI_MODEL_TABLE", "symbolic_result": mm_res})
        elif kind == "sem_vs_sd_dispersion":
            dkind = str(slot.get("dispersion_kind") or "SD").upper()
            n1_v, n2_v = _clean_optional_int(slot.get("n1")), _clean_optional_int(slot.get("n2"))
            m1_s, m2_s = _clean_optional_num(slot.get("mean1")), _clean_optional_num(slot.get("mean2"))
            d1_s, d2_s = _clean_optional_num(slot.get("disp1")), _clean_optional_num(slot.get("disp2"))
            p_v = _clean_optional_num(slot.get("p"))
            p_op = str(slot.get("p_operator") or "=").strip()
            if n1_v and n2_v and m1_s and m2_s and d1_s and d2_s and p_v:
                try:
                    with localcontext() as ctx:
                        ctx.prec = 50
                        if dkind == "SEM":
                            sd1_eff = f"{(Decimal(d1_s) * Decimal(n1_v).sqrt()):.6f}"
                            sd2_eff = f"{(Decimal(d2_s) * Decimal(n2_v).sqrt()):.6f}"
                        else:
                            sd1_eff, sd2_eff = d1_s, d2_s
                    tg_res = oa.verify_two_group_summary(
                        p_str=p_v,
                        n1=n1_v,
                        n2=n2_v,
                        mean1=m1_s,
                        sd1=sd1_eff,
                        mean2=m2_s,
                        sd2=sd2_eff,
                        outcome_type="continuous",
                        p_operator=p_op,
                    )
                    tg_res["dispersion_kind_applied"] = dkind
                    verified.append({"slot_kind": "SEM_VS_SD_DISPERSION", "symbolic_result": tg_res})
                except (InvalidOperation, ValueError, TypeError, ArithmeticError):
                    pass
        elif kind == "contingency_2x2_table":
            a_v, n1_v = _clean_optional_int(slot.get("a")), _clean_optional_int(slot.get("n1"))
            c_v, n2_v = _clean_optional_int(slot.get("c")), _clean_optional_int(slot.get("n2"))
            b_v, d_v = _clean_optional_int(slot.get("b")), _clean_optional_int(slot.get("d"))
            p_v = _clean_optional_num(slot.get("p"))
            p_op = str(slot.get("p_operator") or "=").strip()
            if a_v is not None and n1_v and c_v is not None and n2_v and p_v:
                try:
                    bin_res = oa.verify_two_group_summary(
                        p_str=p_v,
                        n1=n1_v,
                        n2=n2_v,
                        k1=a_v,
                        k2=c_v,
                        outcome_type="binary",
                        p_operator=p_op,
                    )
                    bin_res["complement_closure_ok"] = (
                        (b_v is None or a_v + b_v == n1_v) and (d_v is None or c_v + d_v == n2_v)
                    )
                    if slot.get("reported_or") and b_v and d_v and b_v > 0 and c_v > 0:
                        with localcontext() as ctx:
                            ctx.prec = 50
                            or_exact = (Decimal(a_v) * Decimal(d_v)) / (Decimal(b_v) * Decimal(c_v))
                            rep_or_d = Decimal(str(slot["reported_or"]))
                            rep_or_hw = _decimal_half_width(str(slot["reported_or"]))
                            bin_res["exact_odds_ratio"] = f"{or_exact:.6f}"
                            bin_res["odds_ratio_consistent"] = bool(abs(or_exact - rep_or_d) <= rep_or_hw + Decimal("1e-9"))
                    verified.append({"slot_kind": "CONTINGENCY_2X2_TABLE", "symbolic_result": bin_res})
                except (InvalidOperation, ValueError, TypeError, ArithmeticError):
                    pass
        elif kind in ("table_footnote_binding", "footnote_exemption_table"):
            fn_res = _symbolic_verify_table_footnote_slot(slot, slot_index=idx)
            if fn_res is not None:
                verified.append({"slot_kind": "TABLE_FOOTNOTE_BINDING", "symbolic_result": fn_res})
    return verified


def render_pubpeer_cards_markdown(report: dict[str, Any], record_id: str = "MANUSCRIPT-PREFLIGHT") -> str:
    """Render 3-part neutral PubPeer methodological comment drafts for Tier-1 deterministic discrepancies."""
    cards: list[str] = []
    idx = 0

    for item in report.get("inline_stat_triplets", {}).get("results", []):
        if item.get("status") != oa.STAT_STATUS_MISMATCH:
            continue
        idx += 1
        rep = item["reported"]
        rec = item["recomputed"]
        df_desc = f"({rep['df1']}, {rep['df2']})" if rep.get("df2") else f"({rep['df1']})"
        eta_note = ""
        if item.get("recomputed_partial_eta2"):
            ec = item["recomputed_partial_eta2"]
            eta_note = (
                f"\n- **Effect-Size Algebraic Cross-Check:** Evaluating the fixed-effects/RM-ANOVA identity "
                f"`eta_p^2 = (df1 * F) / (df1 * F + df2)` on the rounding interval of `{rep['stat']}` yields "
                f"`[{ec['eta_p2_interval'][0]:.4f}, {ec['eta_p2_interval'][1]:.4f}]` (point `{ec['eta_p2_point']:.4f}`), "
                f"compared with printed partial eta-squared `{item.get('reported_partial_eta2')}`."
            )
        cards.append(
            f"### Neutral Methodological Note #{idx} (`{record_id}` · Statistical Interval Check)\n\n"
            f"1. **Observed Published Values:** The text reports `{rep['stat_type'] if 'stat_type' in rep else item['stat_type'].upper()}{df_desc} = {rep['stat']}, "
            f"p {rep['p_operator']} {rep['p']}`.\n"
            f"2. **Closed-Interval Mathematical Verification (`ROUND_HALF_UP` & `ROUND_HALF_EVEN`):** "
            f"Mapping the reported statistic across its closed decimal rounding interval via modified Lentz incomplete-Beta/Gamma "
            f"continued fractions (`truthlens-openaudit v{oa.__version__}`) yields feasible `p` in "
            f"**`[{rec['p_feasible_min']:.6f}, {rec['p_feasible_max']:.6f}]`** (point `p = {rec['p_point']:.6f}`; "
            f"`alpha = 0.05` threshold crossed = `{rec['alpha_005_boundary_crossed']}`).{eta_note}\n"
            f"3. **Benign Technical Explanations:** Routine cross-row or cross-column transcription when formatting multi-effect "
            f"software output tables, decimal-point truncation in display formatting, or covariate/sphericity-adjusted degrees of "
            f"freedom reported alongside unadjusted integers. Could the authors kindly clarify the corresponding software output row?\n"
        )

    for c_hit in report.get("clinical_ci_findings", []):
        idx += 1
        lat = c_hit["lattice_check"]
        cands = c_hit["recovered_clopper_pearson_candidates"]
        cand_str = (
            f"Exact Clopper-Pearson 95% CI inversion over `|n - {c_hit['reported_n']}| <= 25` uniquely matches "
            f"`k = {cands[0]['k']}, n = {cands[0]['n']}` (`{cands[0]['exact_pct']}%`, 95% CI `{cands[0]['clopper_pearson_95_ci']}`)."
            if cands
            else "No exact single-integer `(k, n)` Clopper-Pearson match within `|n - N| <= 25`."
        )
        cards.append(
            f"### Neutral Methodological Note #{idx} (`{record_id}` · Binomial Percentage & 95% CI Check)\n\n"
            f"1. **Observed Published Values:** In `{c_hit['endpoint']}` (`{c_hit['arm']}`, denominator `N = {c_hit['reported_n']}`), "
            f"the table lists **`{c_hit['reported_pct']}%`** with 95% CI **`[{c_hit['reported_95_ci'][0]}%, {c_hit['reported_95_ci'][1]}%]`**.\n"
            f"2. **Closed-Interval Mathematical Verification (`ROUND_HALF_UP` & `ROUND_HALF_EVEN`):** "
            f"At integer denominator `N = {c_hit['reported_n']}`, nearest integer count `k = {lat.get('nearest_integer_k')}` yields "
            f"`{lat.get('nearest_exact_pct')}%` (`consistent = {lat.get('consistent')}`). {cand_str}\n"
            f"3. **Benign Technical Explanations:** Endpoint-specific evaluable sample size (`n_eval`) differing from the column-header "
            f"enrolled `N`, clerical template carryover from an adjacent visit row, or multiple-imputation / asymptotic CI estimation.\n"
        )

    if not cards:
        return f"# Neutral Methodological Pre-Flight Summary (`{record_id}`)\n\nZero Tier-1 deterministic arithmetic discrepancies observed.\n"
    header = (
        f"# Three-Part Neutral Methodological Notes (`{record_id}`)\n\n"
        f"> Generated offline by `openaudit-local-workbench v{WORKBENCH_VERSION}` + `truthlens-openaudit v{oa.__version__}` "
        f"(Python stdlib 50-digit `Decimal` closed-interval solvers; zero subjective intent inferences).\n\n"
    )
    return header + "\n---\n\n".join(cards)


def _audit_single_container_file(att: pathlib.Path, *, label_name: str | None = None) -> list[dict[str, Any]]:
    """Run all applicable v0.5.0 symbolic container verifiers on a standalone or attached file."""
    reports: list[dict[str, Any]] = []
    suf = att.suffix.lower()
    fname = label_name or att.name
    if suf == ".xlsx":
        reports.append({"file": fname, "kind": "xlsx_lint", "result": oa.lint_source_path(att)})
        if hasattr(oa, "verify_sem_file"):
            reports.append({"file": fname, "kind": "xlsx_sem_verify", "result": oa.verify_sem_file(att)})
        if hasattr(oa, "verify_rng_file"):
            reports.append({"file": fname, "kind": "xlsx_rng_verify", "result": oa.verify_rng_file(att)})
    elif suf in (".pzfx", ".prism"):
        reports.append({"file": fname, "kind": "prism_lint", "result": oa.audit_prism_file(att)})
    elif suf == ".pdf":
        reports.append({"file": fname, "kind": "pdf_plot_selfcheck", "result": oa.check_pdf_bar_dot_file(att)})
        if hasattr(oa, "scan_curve_reuse_files"):
            reports.append({"file": fname, "kind": "pdf_curve_reuse", "result": oa.scan_curve_reuse_files([att])})
        if hasattr(oa, "verify_rng_file"):
            reports.append({"file": fname, "kind": "pdf_rng_verify", "result": oa.verify_rng_file(att)})
    elif suf == ".json":
        reports.append({"file": fname, "kind": "clinical_ctgov_json", "result": oa.verify_clinical_ctgov_json(att)})
    elif suf in (".abf", ".fcs"):
        reports.append({"file": fname, "kind": "instrument_header", "result": oa.inspect_trace_header_file(att)})
    return reports


def run_workbench_on_document(
    doc_path: pathlib.Path,
    *,
    assist_mode: str = "deterministic",
    mlx_bridge_spec: pathlib.Path | None = None,
    slots_json_path: pathlib.Path | None = None,
    attachments: list[pathlib.Path] | None = None,
) -> dict[str, Any]:
    """Run full neuro-symbolic + deterministic multi-layer audit on a manuscript/HTML/container and optional attachments."""
    raw_bytes = doc_path.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    suf = doc_path.suffix.lower()

    # If the primary target is itself a binary/JSON scientific container (.xlsx, .pdf, .pzfx, .prism, .json, .abf, .fcs):
    if suf in CONTAINER_SUFFIXES:
        primary_containers = _audit_single_container_file(doc_path)
        for att in attachments or []:
            primary_containers.extend(_audit_single_container_file(att))
        c_tier1 = 0
        for crep in primary_containers:
            r_obj = crep.get("result") or {}
            if crep["kind"] == "xlsx_lint" and r_obj.get("verdict") == oa.VERDICT_BLOCKED:
                c_tier1 += 1
            elif crep["kind"] == "pdf_curve_reuse":
                c_tier1 += int(r_obj.get("reuse_pair_count", 0))
            elif crep["kind"] == "xlsx_sem_verify":
                c_tier1 += sum(1 for c in (r_obj.get("constructs") or []) if c.get("status") == oa.SEM_STATUS_DISCREPANCY)
        return {
            "schema": "openaudit-local-workbench/v1",
            "workbench_version": WORKBENCH_VERSION,
            "kernel_version": oa.__version__,
            "document": doc_path.name,
            "document_sha256": sha256_hex,
            "tier1_discrepancy_count": c_tier1,
            "inline_stat_triplets": {"total_triplets_found": 0, "status_counts": {}, "results": []},
            "clinical_table_summary": {"tables_found": 0},
            "clinical_ci_findings": [],
            "ai_benchmark_findings": [],
            "sem_table_summary": {"constructs_evaluated": 0, "constructs": []},
            "neural_symbolic_assist": {"mode": "container_direct", "source": "stdlib_symbolic_container", "verified_slots": []},
            "attachments": primary_containers,
        }

    decoded_text = raw_bytes.decode("utf-8", errors="replace")
    if suf in (".html", ".htm"):
        decoded_text = convert_html_to_markdown_text(decoded_text)
    text = normalize_scientific_typography(decoded_text)

    # 1. Deterministic inline statistical triplet scan + partial eta^2 algebraic cross-lock + inline Z-test scan
    stat_scan = oa.scan_text_stat_triplets(text)
    existing_matches = {r.get("matched_text", "") for r in stat_scan.get("results", [])}
    for m_z in _INLINE_Z_TEST_RE.finditer(text):
        m_txt = m_z.group(0)
        if m_txt in existing_matches:
            continue
        z_ver = oa.verify_stat_triplet("z", m_z.group(1), m_z.group(3), p_operator=m_z.group(2))
        z_ver["matched_text"] = m_txt
        stat_scan.setdefault("results", []).append(z_ver)
        stat_scan["total_triplets_found"] = int(stat_scan.get("total_triplets_found", 0)) + 1
        sc = stat_scan.setdefault("status_counts", {})
        st = z_ver.get("status", "UNKNOWN")
        sc[st] = int(sc.get(st, 0)) + 1
        existing_matches.add(m_txt)
    for res in stat_scan.get("results", []):
        matched = res.get("matched_text", "")
        if matched and res.get("stat_type") == "f":
            pos = text.find(matched)
            if pos >= 0:
                window = text[pos : pos + len(matched) + 80]
                m_eta = _ETA_P2_TAIL_RE.search(window)
                rep = res.get("reported", {})
                if m_eta and rep.get("df1") and rep.get("df2"):
                    res["reported_partial_eta2"] = m_eta.group(1)
                    res["recomputed_partial_eta2"] = compute_anova_partial_eta2(
                        rep["stat"], str(rep["df1"]), str(rep["df2"])
                    )

    # 2. Deterministic clinical Markdown table & Clopper-Pearson CI checks
    clinical_table_res = oa.verify_clinical_table_text(text, source_name=doc_path.name, sha256_hex=sha256_hex)
    clinical_ci_findings = audit_clinical_ci_cells(text)

    # 3. Deterministic AI benchmark lattice & unweighted macro-average closed-interval checks
    ai_bench_findings = audit_ai_benchmark_tables(text)

    # 3b. Deterministic v0.5.0 SEM / CFA factor-loading CR/AVE verification
    sem_table_res = oa.verify_sem_text(text, source_name=doc_path.name) if hasattr(oa, "verify_sem_text") else {"constructs_evaluated": 0, "constructs": []}

    # 4. Zero-config / optional Apple Silicon MLX LoRA out-of-process neural slot extraction -> 100% symbolic verification
    effective_mode = assist_mode
    if assist_mode == "auto" and slots_json_path is None:
        health = inspect_local_mlx_bridge_health(mlx_bridge_spec)
        effective_mode = "mlx-lora" if health.get("mlx_bridge_available") else "deterministic"

    neural_assist: dict[str, Any] = {"mode": effective_mode, "source": "disabled", "verified_slots": []}
    if effective_mode == "mlx-lora" or slots_json_path is not None:
        if slots_json_path is not None:
            ext = invoke_optional_mlx_slot_extractor(text, mlx_bridge_spec=mlx_bridge_spec, slots_json_path=slots_json_path)
            raw_slots = ext.get("slots", [])
            src_label = ext["source"]
            ad_sha = ext.get("adapter_sha256", "")
        else:
            chunks = chunk_manuscript_for_slot_extraction(text)
            if len(chunks) > 1:
                batch_exts = invoke_optional_mlx_batch_extractor(chunks, mlx_bridge_spec=mlx_bridge_spec)
                raw_slots = [s for b in batch_exts for s in b.get("slots", [])]
                src_label = batch_exts[0]["source"] if batch_exts else "mlx_lora_batch:empty"
                ad_sha = batch_exts[0].get("adapter_sha256", "") if batch_exts else ""
            else:
                ext = invoke_optional_mlx_slot_extractor(
                    chunks[0] if chunks else text, mlx_bridge_spec=mlx_bridge_spec
                )
                raw_slots = ext.get("slots", [])
                src_label = ext["source"]
                ad_sha = ext.get("adapter_sha256", "")
        neural_assist = {
            "mode": "mlx-lora",
            "source": src_label,
            "adapter_sha256": ad_sha,
            "raw_slots_extracted": len(raw_slots),
            "verified_slots": verify_neural_slots_symbolically(raw_slots),
        }

    # 5. Optional supplementary container attachments (.xlsx, .pzfx, .prism, .pdf, .json, .abf, .fcs)
    attachment_reports: list[dict[str, Any]] = []
    for att in attachments or []:
        attachment_reports.extend(_audit_single_container_file(att))

    sem_disc_count = sum(
        1 for c in (sem_table_res.get("constructs") or []) if c.get("status") == getattr(oa, "SEM_STATUS_DISCREPANCY", "SEM_DISCREPANCY")
    )
    tier1_count = (
        int(stat_scan.get("status_counts", {}).get(oa.STAT_STATUS_MISMATCH, 0))
        + len(clinical_ci_findings)
        + sum(1 for f in ai_bench_findings if f["kind"] == "AI_MACRO_AVERAGE_OUT_OF_INTERVAL")
        + sem_disc_count
    )

    return {
        "schema": "openaudit-local-workbench/v1",
        "workbench_version": WORKBENCH_VERSION,
        "kernel_version": oa.__version__,
        "document": doc_path.name,
        "document_sha256": sha256_hex,
        "tier1_discrepancy_count": tier1_count,
        "inline_stat_triplets": stat_scan,
        "clinical_table_summary": clinical_table_res,
        "clinical_ci_findings": clinical_ci_findings,
        "ai_benchmark_findings": ai_bench_findings,
        "sem_table_summary": sem_table_res,
        "neural_symbolic_assist": neural_assist,
        "attachments": attachment_reports,
    }


def run_workbench_on_directory(
    dir_path: pathlib.Path,
    *,
    assist_mode: str = "deterministic",
    mlx_bridge_spec: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Batch-audit all supported manuscript (.md/.tex/.txt) and scientific container files in a folder."""
    all_files = sorted(
        p for p in dir_path.rglob("*")
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in (TEXT_DOC_SUFFIXES | CONTAINER_SUFFIXES)
    )
    text_files = [p for p in all_files if p.suffix.lower() in TEXT_DOC_SUFFIXES]
    container_files = [p for p in all_files if p.suffix.lower() in CONTAINER_SUFFIXES]

    effective_batch_mode = assist_mode
    if assist_mode == "auto":
        health = inspect_local_mlx_bridge_health(mlx_bridge_spec)
        effective_batch_mode = "mlx-lora" if health.get("mlx_bridge_available") else "deterministic"

    pre_batch_neural: list[dict[str, Any]] | None = None
    if effective_batch_mode == "mlx-lora" and text_files:
        norm_texts = [
            normalize_scientific_typography(
                convert_html_to_markdown_text(p.read_bytes().decode("utf-8", errors="replace"))
                if p.suffix.lower() in (".html", ".htm")
                else p.read_bytes().decode("utf-8", errors="replace")
            )
            for p in text_files
        ]
        pre_batch_neural = invoke_optional_mlx_batch_extractor(norm_texts, mlx_bridge_spec=mlx_bridge_spec)

    doc_reports: list[dict[str, Any]] = []
    for idx, tf in enumerate(text_files):
        rep = run_workbench_on_document(tf, assist_mode="deterministic")
        if pre_batch_neural is not None:
            ext = pre_batch_neural[idx]
            rep["neural_symbolic_assist"] = {
                "mode": "mlx-lora",
                "source": ext["source"],
                "adapter_sha256": ext.get("adapter_sha256", ""),
                "raw_slots_extracted": len(ext.get("slots", [])),
                "verified_slots": verify_neural_slots_symbolically(ext.get("slots", [])),
            }
        doc_reports.append(rep)

    standalone_containers: list[dict[str, Any]] = []
    if container_files:
        stub = dir_path / ".batch_containers_stub"
        for cf in container_files:
            suf = cf.suffix.lower()
            if suf == ".xlsx":
                standalone_containers.append({"file": str(cf.relative_to(dir_path)), "kind": "xlsx", "result": oa.lint_source_path(cf)})
            elif suf in (".pzfx", ".prism"):
                standalone_containers.append({"file": str(cf.relative_to(dir_path)), "kind": "prism", "result": oa.audit_prism_file(cf)})
            elif suf == ".pdf":
                standalone_containers.append({"file": str(cf.relative_to(dir_path)), "kind": "pdf_plot", "result": oa.check_pdf_bar_dot_file(cf)})
            elif suf == ".json":
                standalone_containers.append({"file": str(cf.relative_to(dir_path)), "kind": "clinical_ctgov_json", "result": oa.verify_clinical_ctgov_json(cf)})
            elif suf in (".abf", ".fcs"):
                standalone_containers.append({"file": str(cf.relative_to(dir_path)), "kind": "instrument_header", "result": oa.inspect_trace_header_file(cf)})
        _ = stub

    total_tier1 = sum(r["tier1_discrepancy_count"] for r in doc_reports)
    return {
        "schema": "openaudit-local-workbench-batch/v1.1",
        "workbench_version": WORKBENCH_VERSION,
        "kernel_version": oa.__version__,
        "directory": str(dir_path),
        "documents_scanned": len(doc_reports),
        "containers_scanned": len(standalone_containers),
        "total_tier1_discrepancies": total_tier1,
        "document_reports": doc_reports,
        "container_reports": standalone_containers,
    }


def render_batch_markdown_dossier(batch_or_doc: dict[str, Any], record_id: str = "PREFLIGHT-DOSSIER") -> str:
    """Render standardized 3-part neutral Markdown preflight dossier for single-document or directory batch runs."""
    if batch_or_doc.get("schema") != "openaudit-local-workbench-batch/v1.1":
        return render_pubpeer_cards_markdown(batch_or_doc, record_id=record_id)
    lines = [
        f"# OpenAudit Local Workbench Batch Preflight Dossier (`{record_id}`)",
        "",
        f"- **Workbench / Kernel**: `v{batch_or_doc['workbench_version']}` / `truthlens-openaudit v{batch_or_doc['kernel_version']}`",
        f"- **Documents Scanned**: `{batch_or_doc['documents_scanned']}` | **Containers Scanned**: `{batch_or_doc['containers_scanned']}` | **Tier-1 Observations**: `{batch_or_doc['total_tier1_discrepancies']}`",
        "",
    ]
    for drep in batch_or_doc.get("document_reports", []):
        lines.append(render_pubpeer_cards_markdown(drep, record_id=drep["document"]))
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenAudit Local Neuro-Symbolic Pre-Submission Workbench (File or Batch Directory)")
    ap.add_argument("document", type=pathlib.Path, help="Path to manuscript file OR directory for batch scanning")
    ap.add_argument("--record-id", default="MANUSCRIPT-PREFLIGHT", help="Public identifier or manuscript label")
    ap.add_argument("--assist", choices=("auto", "deterministic", "mlx-lora"), default="deterministic")
    ap.add_argument("--mlx-bridge-spec", type=pathlib.Path, default=None)
    ap.add_argument("--slots-json", type=pathlib.Path, default=None, help="Pre-extracted neural slot JSON file")
    ap.add_argument("--attach", type=pathlib.Path, nargs="*", default=[], help="Paired .xlsx/.pzfx/.pdf/.json files")
    ap.add_argument("--json-out", type=pathlib.Path, default=None)
    ap.add_argument("--pubpeer-out", type=pathlib.Path, default=None)
    ap.add_argument("--md-report-out", type=pathlib.Path, default=None, help="Write full Markdown preflight dossier")
    args = ap.parse_args()

    if args.document.is_dir():
        batch_rep = run_workbench_on_directory(
            args.document,
            assist_mode=args.assist,
            mlx_bridge_spec=args.mlx_bridge_spec,
        )
        if args.json_out:
            args.json_out.write_text(json.dumps(batch_rep, ensure_ascii=False, indent=2), encoding="utf-8")
        md_out = args.md_report_out or args.pubpeer_out
        if md_out:
            md_out.write_text(render_batch_markdown_dossier(batch_rep, record_id=args.record_id), encoding="utf-8")
        print(
            f"OPENAUDIT_WORKBENCH_BATCH_OK | docs={batch_rep['documents_scanned']} "
            f"| containers={batch_rep['containers_scanned']} "
            f"| tier1_total={batch_rep['total_tier1_discrepancies']}"
        )
        return 0

    report = run_workbench_on_document(
        args.document,
        assist_mode=args.assist,
        mlx_bridge_spec=args.mlx_bridge_spec,
        slots_json_path=args.slots_json,
        attachments=args.attach,
    )
    if args.json_out:
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_target = args.md_report_out or args.pubpeer_out
    if md_target:
        cards_md = render_pubpeer_cards_markdown(report, record_id=args.record_id)
        md_target.write_text(cards_md, encoding="utf-8")

    print(
        f"OPENAUDIT_WORKBENCH_OK | doc={report['document']} | kernel=v{report['kernel_version']} "
        f"| stat_triplets={report['inline_stat_triplets']['total_triplets_found']} "
        f"| clinical_ci_hits={len(report['clinical_ci_findings'])} "
        f"| ai_bench_hits={len(report['ai_benchmark_findings'])} "
        f"| neural_slots={len(report['neural_symbolic_assist']['verified_slots'])} "
        f"| tier1_total={report['tier1_discrepancy_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
