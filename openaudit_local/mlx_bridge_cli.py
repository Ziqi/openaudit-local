#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TruthLens OpenAudit Standalone Companion MLX Inference Bridge (`mlx_bridge_cli.py`)
=============================================================================================
Zero-coupling JSON-in / JSON-out subprocess bridge (single-item + warm single-load batch) for the
standalone `openaudit-local` CLI companion, mounting the dual 71 MB Gemma-4-26B-A4B MLX rsLoRA
specialists (`lora-openaudit-slot-v6` and `lora-openaudit-table-v1`).

Path & Cache Discovery (zero hardcoded personal paths):
  1. Explicit environment variables:
       - `OPENAUDIT_BASE_MODEL_DIR`: local path to `gemma-4-26b-a4b-it-4bit`
       - `OPENAUDIT_SLOT_V6_DIR`: local path to `lora-openaudit-slot-v6`
       - `OPENAUDIT_TABLE_V1_DIR`: local path to `lora-openaudit-table-v1`
       - `OPENAUDIT_ADAPTERS_DIR` / `OPENAUDIT_CACHE_DIR`: optional custom cache roots
  2. Standard user cache: `~/.cache/openaudit-local/{models,adapters}/<name>`
  3. Hugging Face Hub local cache: `$HF_HUB_CACHE` / `$HUGGINGFACE_HUB_CACHE` / `$HF_HOME/hub` /
     `~/.cache/huggingface/hub/models--*<name>*/snapshots/*`

Graceful Degradation:
  - `--probe`, `--write-spec`, and `--route-only` operate in pure Python stdlib on any platform.
  - When Apple Silicon MLX (`mlx`, `mlx_lm`) is not installed, inference commands emit a structured
    JSON degradation error (`error_code: "MLX_NOT_AVAILABLE"`) instead of crashing with a traceback.

Modes:
  1. Fast metadata probe (no model load):
       python3 mlx_bridge_cli.py --probe
  2. Pure-stdlib lexical route check (no MLX/GPU):
       python3 mlx_bridge_cli.py --route-only --text "..."
  3. Single-item (`--text`, `--input-file`, or single JSON object on `--stdin-json`):
       printf '%s' '{"task":"auto","adapter":"auto","text":"..."}' | python3 mlx_bridge_cli.py --stdin-json
  4. Warm single-load batch (`--batch-jsonl <file|->` or JSON array / NDJSON on `--stdin-json`):
       Loads each required adapter ONCE into Apple Silicon unified memory and processes all items.
"""

from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
import os
import pathlib
import platform
import resource
import sys
import time
from typing import Any
import urllib.request

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from openaudit_slot_contracts import (  # noqa: E402
    AI_BENCH_V4_SYSTEM_PROMPT,
    ANCOVA_RM_V5_SYSTEM_PROMPT,
    CLINICAL_TABLE_V4_SYSTEM_PROMPT,
    CONTINGENCY_2X2_V6_SYSTEM_PROMPT,
    MULTI_MODEL_V6_SYSTEM_PROMPT,
    RNG_TRIAGE_V5_SYSTEM_PROMPT,
    SEM_MEASUREMENT_V5_SYSTEM_PROMPT,
    SEM_MERGED_CFA_V6_SYSTEM_PROMPT,
    SEM_VS_SD_V6_SYSTEM_PROMPT,
    SLOT_V3_SYSTEM_PROMPT,
    SLOT_V4_SYSTEM_PROMPT,
    TABLE_FOOTNOTE_V1_SYSTEM_PROMPT,
    TASK_SYSTEM_PROMPTS,
    infer_text_task,
    strip_json_text,
)

BRIDGE_SCHEMA_VERSION = "openaudit-local-mlx-bridge/v1.5.3"
COMPATIBLE_SCHEMAS = [
    "openaudit-local-mlx-bridge/v1.5.3",
    "openaudit-local-mlx-bridge/v1.5.2",
    "openaudit-local-mlx-bridge/v1.5.1",
    "openaudit-local-mlx-bridge/v1.5",
    "openaudit-local-mlx-bridge/v1.4",
    "openaudit-local-mlx-bridge/v1.3",
    "openaudit-local-mlx-bridge/v1.2",
    "openaudit-local-mlx-bridge/v1.1",
]

BASE_MODEL_NAME = "gemma-4-26b-a4b-it-4bit"
BASE_MODEL_HF_REPO = "mlx-community/gemma-4-26b-a4b-it-4bit"

SUPPORTED_TEXT_TASKS = (
    "stat_slot",
    "clinical_table",
    "ai_bench_table",
    "sem_measurement_table",
    "ancova_rm_prose",
    "rng_context_triage",
    "multi_model_table",
    "sem_vs_sd_dispersion",
    "sem_merged_cfa_table",
    "contingency_2x2_table",
    "table_footnote_binding",
    "pure_llm_e2e",
)

CORE_10_TEXT_TASKS = [
    "stat_slot",
    "clinical_table",
    "ai_bench_table",
    "sem_measurement_table",
    "ancova_rm_prose",
    "rng_context_triage",
    "multi_model_table",
    "sem_vs_sd_dispersion",
    "sem_merged_cfa_table",
    "contingency_2x2_table",
]

ALL_EXTRACTION_TASKS = [*CORE_10_TEXT_TASKS, "table_footnote_binding"]

PURE_LLM_E2E_DEFAULT_SYSTEM_PROMPT = (
    "You are a scientific statistics auditor. Inspect the excerpt and determine whether the reported numbers "
    "contain a genuine mathematical discrepancy or are mathematically consistent / covered by a disclosed benign protocol. "
    'Output ONLY a single-line compact JSON object: {"verdict":"DISCREPANCY"|"CONSISTENT_OR_BENIGN","confidence":float,"brief_reason":str}.'
)

ADAPTER_SPECS: dict[str, dict[str, Any]] = {
    "slot_v6": {
        "name": "lora-openaudit-slot-v6",
        "env_var": "OPENAUDIT_SLOT_V6_DIR",
        "expected_size_bytes": 74393164,
        "expected_sha256": "84e976305963b7d7d44574014c504fa364b7362cf1cdf22389ffba07698eafc7",
        "modality": "text",
        "supported_tasks": list(ALL_EXTRACTION_TASKS),
        "default_system_prompts": {
            "stat_slot": "SLOT_V4_SYSTEM_PROMPT",
            "stat_slot_v3": "SLOT_V3_SYSTEM_PROMPT",
            "clinical_table": "CLINICAL_TABLE_V4_SYSTEM_PROMPT",
            "ai_bench_table": "AI_BENCH_V4_SYSTEM_PROMPT",
            "sem_measurement_table": "SEM_MEASUREMENT_V5_SYSTEM_PROMPT",
            "ancova_rm_prose": "ANCOVA_RM_V5_SYSTEM_PROMPT",
            "rng_context_triage": "RNG_TRIAGE_V5_SYSTEM_PROMPT",
            "multi_model_table": "MULTI_MODEL_V6_SYSTEM_PROMPT",
            "sem_vs_sd_dispersion": "SEM_VS_SD_V6_SYSTEM_PROMPT",
            "sem_merged_cfa_table": "SEM_MERGED_CFA_V6_SYSTEM_PROMPT",
            "contingency_2x2_table": "CONTINGENCY_2X2_V6_SYSTEM_PROMPT",
        },
        "target_cli_tools": [
            "stat-verify",
            "grim",
            "clinical-verify",
            "ai-bench",
            "table-reconcile",
            "sem-verify",
            "ancova-df-check",
            "rng-context-triage",
            "multi-model-verify",
            "sem-vs-sd-check",
            "contingency-2x2-verify",
        ],
    },
    "table_v1": {
        "name": "lora-openaudit-table-v1",
        "env_var": "OPENAUDIT_TABLE_V1_DIR",
        "expected_size_bytes": 74393144,
        "expected_sha256": "b702fee88b240c162180d04484d6a8291d4eae1b61c3bb97c28f6c82bdf1e537",
        "modality": "text",
        "supported_tasks": list(ALL_EXTRACTION_TASKS),
        "default_system_prompts": {
            "table_footnote_binding": "TABLE_FOOTNOTE_V1_SYSTEM_PROMPT",
            "stat_slot": "SLOT_V4_SYSTEM_PROMPT",
            "stat_slot_v3": "SLOT_V3_SYSTEM_PROMPT",
            "clinical_table": "CLINICAL_TABLE_V4_SYSTEM_PROMPT",
            "ai_bench_table": "AI_BENCH_V4_SYSTEM_PROMPT",
            "sem_measurement_table": "SEM_MEASUREMENT_V5_SYSTEM_PROMPT",
            "ancova_rm_prose": "ANCOVA_RM_V5_SYSTEM_PROMPT",
            "rng_context_triage": "RNG_TRIAGE_V5_SYSTEM_PROMPT",
            "multi_model_table": "MULTI_MODEL_V6_SYSTEM_PROMPT",
            "sem_vs_sd_dispersion": "SEM_VS_SD_V6_SYSTEM_PROMPT",
            "sem_merged_cfa_table": "SEM_MERGED_CFA_V6_SYSTEM_PROMPT",
            "contingency_2x2_table": "CONTINGENCY_2X2_V6_SYSTEM_PROMPT",
        },
        "target_cli_tools": [
            "table-footnote-bind",
            "stat-verify",
            "grim",
            "clinical-verify",
            "ai-bench",
            "table-reconcile",
            "sem-verify",
            "ancova-df-check",
            "rng-context-triage",
            "multi-model-verify",
            "sem-vs-sd-check",
            "contingency-2x2-verify",
        ],
    },
    "merged_v1": {
        "name": "lora-openaudit-merged-v1",
        "env_var": "OPENAUDIT_MERGED_V1_DIR",
        "expected_size_bytes": 74393144,
        "expected_sha256": "4bd3d186fe9dce03fad838945e7d7ab1aa233cb64ca653998f08159439e59d77",
        "modality": "text",
        "supported_tasks": list(ALL_EXTRACTION_TASKS),
        "default_system_prompts": {
            "table_footnote_binding": "TABLE_FOOTNOTE_V1_SYSTEM_PROMPT",
            "stat_slot": "SLOT_V4_SYSTEM_PROMPT",
            "stat_slot_v3": "SLOT_V3_SYSTEM_PROMPT",
            "clinical_table": "CLINICAL_TABLE_V4_SYSTEM_PROMPT",
            "ai_bench_table": "AI_BENCH_V4_SYSTEM_PROMPT",
            "sem_measurement_table": "SEM_MEASUREMENT_V5_SYSTEM_PROMPT",
            "ancova_rm_prose": "ANCOVA_RM_V5_SYSTEM_PROMPT",
            "rng_context_triage": "RNG_TRIAGE_V5_SYSTEM_PROMPT",
            "multi_model_table": "MULTI_MODEL_V6_SYSTEM_PROMPT",
            "sem_vs_sd_dispersion": "SEM_VS_SD_V6_SYSTEM_PROMPT",
            "sem_merged_cfa_table": "SEM_MERGED_CFA_V6_SYSTEM_PROMPT",
            "contingency_2x2_table": "CONTINGENCY_2X2_V6_SYSTEM_PROMPT",
        },
        "target_cli_tools": [
            "table-footnote-bind",
            "stat-verify",
            "grim",
            "clinical-verify",
            "ai-bench",
            "table-reconcile",
            "sem-verify",
            "ancova-df-check",
            "rng-context-triage",
            "multi-model-verify",
            "sem-vs-sd-check",
            "contingency-2x2-verify",
        ],
    },
}


class BridgeDegradationError(RuntimeError):
    """Structured error emitted as clean JSON when MLX runtime or local weights are unavailable."""

    def __init__(self, error_code: str, message: str, *, hint: str = "") -> None:
        super().__init__(message)
        self.error_code = error_code
        self.hint = hint


def _cache_root() -> pathlib.Path:
    env_cache = os.environ.get("OPENAUDIT_CACHE_DIR", "").strip()
    if env_cache:
        return pathlib.Path(env_cache).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return pathlib.Path(xdg).expanduser() / "openaudit-local"
    return pathlib.Path.home() / ".cache" / "openaudit-local"


def _hf_hub_cache_roots() -> list[pathlib.Path]:
    roots: list[pathlib.Path] = []
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        val = os.environ.get(var, "").strip()
        if val:
            roots.append(pathlib.Path(val).expanduser())
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        roots.append(pathlib.Path(hf_home).expanduser() / "hub")
    roots.append(pathlib.Path.home() / ".cache" / "huggingface" / "hub")
    dedup: list[pathlib.Path] = []
    seen: set[str] = set()
    for r in roots:
        key = str(r)
        if key not in seen:
            seen.add(key)
            dedup.append(r)
    return dedup


def _find_hf_cached_snapshot(name_token: str, required_files: tuple[str, ...]) -> pathlib.Path | None:
    token_low = name_token.lower()
    for hub_root in _hf_hub_cache_roots():
        if not hub_root.is_dir():
            continue
        for repo_dir in sorted(hub_root.glob("models--*")):
            if token_low not in repo_dir.name.lower():
                continue
            snaps_dir = repo_dir / "snapshots"
            if not snaps_dir.is_dir():
                continue
            # Prefer refs/main commit if present
            cand_dirs: list[pathlib.Path] = []
            ref_main = repo_dir / "refs" / "main"
            if ref_main.is_file():
                rev = ref_main.read_text(encoding="utf-8", errors="ignore").strip()
                if rev and (snaps_dir / rev).is_dir():
                    cand_dirs.append(snaps_dir / rev)
            for sdir in sorted(snaps_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                if sdir.is_dir() and sdir not in cand_dirs:
                    cand_dirs.append(sdir)
            for cdir in cand_dirs:
                if all((cdir / rf).is_file() for rf in required_files):
                    return cdir
    return None


def _is_valid_base_model_dir(path: pathlib.Path) -> bool:
    if not path.is_dir():
        return False
    if not (path / "config.json").is_file():
        return False
    return any(path.glob("*.safetensors"))


def _is_valid_adapter_dir(path: pathlib.Path) -> bool:
    return (path / "adapters.safetensors").is_file() and (path / "adapter_config.json").is_file()


def resolve_base_model_path() -> tuple[pathlib.Path, str]:
    """Locate the quantized Gemma-4-26B-A4B base model directory and report resolution source."""
    env_val = os.environ.get("OPENAUDIT_BASE_MODEL_DIR", "").strip()
    if env_val:
        p = pathlib.Path(env_val).expanduser()
        return p, "env:OPENAUDIT_BASE_MODEL_DIR"

    cache_cand = _cache_root() / "models" / BASE_MODEL_NAME
    if _is_valid_base_model_dir(cache_cand):
        return cache_cand, "cache:openaudit-local"

    hf_snap = _find_hf_cached_snapshot(BASE_MODEL_NAME, ("config.json",))
    if hf_snap is not None and _is_valid_base_model_dir(hf_snap):
        return hf_snap, "cache:huggingface-hub"

    for rel in (
        pathlib.Path.cwd() / "models" / BASE_MODEL_NAME,
        SCRIPT_DIR / "models" / BASE_MODEL_NAME,
    ):
        if _is_valid_base_model_dir(rel):
            return rel, "local:relative"

    return cache_cand, "default_cache_not_downloaded"


def resolve_named_adapter_dir(key: str) -> tuple[pathlib.Path, str]:
    """Locate a named OpenAudit LoRA adapter via env var, openaudit-local cache, or HF Hub cache."""
    meta = ADAPTER_SPECS[key]
    env_var = meta["env_var"]
    adapter_name = meta["name"]

    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        return pathlib.Path(env_val).expanduser(), f"env:{env_var}"

    env_adapters_dir = os.environ.get("OPENAUDIT_ADAPTERS_DIR", "").strip()
    if env_adapters_dir:
        cand = pathlib.Path(env_adapters_dir).expanduser() / adapter_name
        if _is_valid_adapter_dir(cand):
            return cand, "env:OPENAUDIT_ADAPTERS_DIR"

    cache_cand = _cache_root() / "adapters" / adapter_name
    if _is_valid_adapter_dir(cache_cand):
        return cache_cand, "cache:openaudit-local"

    hf_snap = _find_hf_cached_snapshot(adapter_name, ("adapters.safetensors", "adapter_config.json"))
    if hf_snap is not None:
        return hf_snap, "cache:huggingface-hub"

    for rel in (
        pathlib.Path.cwd() / "adapters" / adapter_name,
        SCRIPT_DIR / "adapters" / adapter_name,
    ):
        if _is_valid_adapter_dir(rel):
            return rel, "local:relative"

    return cache_cand, "default_cache_not_downloaded"


def detect_mlx_runtime() -> dict[str, Any]:
    """Detect Apple Silicon MLX availability using pure-stdlib importlib without importing Metal."""
    has_mlx = importlib.util.find_spec("mlx") is not None
    has_mlx_lm = importlib.util.find_spec("mlx_lm") is not None
    is_apple_silicon = sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")
    ready = bool(has_mlx and has_mlx_lm)
    return {
        "platform": sys.platform,
        "arch": platform.machine(),
        "apple_silicon_host": is_apple_silicon,
        "mlx_installed": has_mlx,
        "mlx_lm_installed": has_mlx_lm,
        "mlx_ready": ready,
        "degraded_mode": not ready,
        "install_hint": (
            None
            if ready
            else "Install MLX on Apple Silicon macOS (`pip install mlx mlx-lm`), or use `truthlens-openaudit` directly for pure-stdlib 50-digit symbolic verification."
        ),
    }


def _require_mlx_and_base_model() -> tuple[Any, Any, pathlib.Path]:
    rt = detect_mlx_runtime()
    if not rt["mlx_ready"]:
        raise BridgeDegradationError(
            "MLX_NOT_AVAILABLE",
            f"Apple Silicon MLX runtime (`mlx` and `mlx_lm`) is not installed in {sys.executable} (platform={rt['platform']}/{rt['arch']}).",
            hint=rt["install_hint"] or "Install `mlx` and `mlx-lm` on Apple Silicon macOS.",
        )
    base_path, _ = resolve_base_model_path()
    if not _is_valid_base_model_dir(base_path):
        raise BridgeDegradationError(
            "BASE_MODEL_NOT_FOUND",
            f"Base model `{BASE_MODEL_NAME}` not found at {base_path}.",
            hint=(
                f"Download `{BASE_MODEL_HF_REPO}` to `~/.cache/openaudit-local/models/{BASE_MODEL_NAME}` "
                f"(or into the Hugging Face Hub cache), or set `OPENAUDIT_BASE_MODEL_DIR=/path/to/{BASE_MODEL_NAME}`."
            ),
        )
    with contextlib.redirect_stdout(sys.stderr):
        import mlx.core as mx  # type: ignore[import-not-found]
        import mlx_lm  # type: ignore[import-not-found]
    return mx, mlx_lm, base_path


def sha256_file(path: pathlib.Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_adapter_registry() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, meta in ADAPTER_SPECS.items():
        adir, source = resolve_named_adapter_dir(key)
        weights = adir / "adapters.safetensors"
        available = _is_valid_adapter_dir(adir)
        actual_sha = sha256_file(weights) if available else None
        expected_sha = meta.get("expected_sha256")
        out[key] = {
            "adapter_name": meta["name"],
            "env_var": meta["env_var"],
            "adapter_dir": str(adir),
            "resolution_source": source,
            "weights_path": str(weights),
            "available": available,
            "size_bytes": weights.stat().st_size if available else 0,
            "expected_size_bytes": meta["expected_size_bytes"],
            "sha256": actual_sha,
            "expected_sha256": expected_sha,
            "sha256_matches_canonical": (actual_sha == expected_sha) if available else None,
            "modality": meta["modality"],
            "supported_tasks": meta["supported_tasks"],
            "target_cli_tools": meta["target_cli_tools"],
            "default_system_prompts": meta["default_system_prompts"],
        }
    return out


def _pick_preferred_text_adapter(reg: dict[str, Any]) -> str:
    if reg.get("slot_v6", {}).get("available"):
        return "slot_v6"
    return "base"


def _pick_preferred_table_footnote_adapter(reg: dict[str, Any]) -> str:
    if reg.get("table_v1", {}).get("available"):
        return "table_v1"
    return _pick_preferred_text_adapter(reg)


def build_bridge_spec(benchmark_path: pathlib.Path | None = None) -> dict[str, Any]:
    reg = inspect_adapter_registry()
    rt = detect_mlx_runtime()
    base_path, base_source = resolve_base_model_path()
    base_avail = _is_valid_base_model_dir(base_path)
    preferred_text = _pick_preferred_text_adapter(reg)
    preferred_table_fn = _pick_preferred_table_footnote_adapter(reg)
    cli_path = str(pathlib.Path(__file__).resolve())
    py_path = str(sys.executable)

    bench_meta: dict[str, Any] | None = None
    if benchmark_path is not None and benchmark_path.is_file():
        try:
            bench_meta = json.loads(benchmark_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            bench_meta = None

    return {
        "schema_version": BRIDGE_SCHEMA_VERSION,
        "backward_compatible_with": COMPATIBLE_SCHEMAS,
        "ablation_ready_adapters": ["base", "slot_v6", "table_v1", "merged_v1"],
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package": "openaudit-local",
        "isolation_policy": "zero_python_dep_coupling_subprocess_json_stdio",
        "adjudicative_authority": "ZERO_NEURAL_VERDICT_POWER_100PCT_SYMBOLIC_KERNEL",
        "capabilities": {
            "single_item_stdin_json": True,
            "warm_single_load_batch_jsonl": True,
            "warm_single_load_stdin_array_autodetect": True,
            "warm_single_load_stdin_ndjson_autodetect": True,
            "pure_stdlib_route_only": True,
            "graceful_non_mlx_json_degradation": True,
            "english_only_scientific_extraction": True,
            "table_footnote_binding_track11": True,
            "dual_specialist_coexistence_slot_v6_and_table_v1": True,
            "bare_symbol_table_footnote_routing": True,
            "compact_3line_clinical_and_prose_2x2_routing": True,
            "two_arm_table_2x2_and_sd_legend_routing": True,
            "regression_coeff_table_safe_routing": True,
            "lossless_json_bracket_and_key_quote_repair": True,
            "pure_llm_e2e_arm_a_baseline": True,
            "merged_v1_svd_arm_c_baseline": True,
            "peak_unified_memory_telemetry": True,
        },
        "env_vars": {
            "OPENAUDIT_BASE_MODEL_DIR": f"Override path to `{BASE_MODEL_NAME}`",
            "OPENAUDIT_SLOT_V6_DIR": "Override path to `lora-openaudit-slot-v6`",
            "OPENAUDIT_TABLE_V1_DIR": "Override path to `lora-openaudit-table-v1`",
            "OPENAUDIT_ADAPTERS_DIR": "Override parent directory containing adapter folders",
            "OPENAUDIT_CACHE_DIR": "Override cache root (default `~/.cache/openaudit-local`)",
        },
        "runtime": {
            "python_executable": py_path,
            "cli_script": cli_path,
            "base_model_id": BASE_MODEL_NAME,
            "base_model_hf_repo": BASE_MODEL_HF_REPO,
            "base_model_path": str(base_path),
            "base_model_resolution_source": base_source,
            "base_model_available": base_avail,
            "default_adapters_cache_dir": str(_cache_root() / "adapters"),
            **rt,
        },
        "active_defaults": {
            "text_slot_adapter_key": preferred_text,
            "text_slot_adapter_name": reg[preferred_text]["adapter_name"] if preferred_text in reg else "base",
            "text_slot_adapter_dir": reg[preferred_text]["adapter_dir"] if preferred_text in reg else None,
            "text_slot_adapter_sha256": reg[preferred_text]["sha256"] if preferred_text in reg else None,
            "table_footnote_adapter_key": preferred_table_fn,
            "table_footnote_adapter_name": reg[preferred_table_fn]["adapter_name"] if preferred_table_fn in reg else "base",
            "table_footnote_adapter_dir": reg[preferred_table_fn]["adapter_dir"] if preferred_table_fn in reg else None,
            "table_footnote_adapter_sha256": reg[preferred_table_fn]["sha256"] if preferred_table_fn in reg else None,
            "merged_ablation_adapter_key": "merged_v1" if reg.get("merged_v1", {}).get("available") else None,
            "merged_ablation_adapter_name": reg["merged_v1"]["adapter_name"] if reg.get("merged_v1", {}).get("available") else None,
            "merged_ablation_adapter_dir": reg["merged_v1"]["adapter_dir"] if reg.get("merged_v1", {}).get("available") else None,
            "merged_ablation_adapter_sha256": reg["merged_v1"]["sha256"] if reg.get("merged_v1", {}).get("available") else None,
        },
        "adapters": reg,
        "invocation": {
            "probe_argv": [py_path, cli_path, "--probe"],
            "route_only_argv": [py_path, cli_path, "--route-only", "--text", "<EXCERPT_OR_TABLE_TEXT>"],
            "text_arg_argv_template": [
                py_path,
                cli_path,
                "--task",
                "auto",
                "--adapter",
                "auto",
                "--text",
                "<EXCERPT_OR_TABLE_TEXT>",
            ],
            "stdin_json_argv": [py_path, cli_path, "--stdin-json"],
            "batch_jsonl_argv_template": [py_path, cli_path, "--batch-jsonl", "<INPUT_JSONL_OR_DASH>"],
            "batch_stdin_jsonl_argv": [py_path, cli_path, "--batch-jsonl", "-"],
        },
        "warm_batch_benchmark": bench_meta,
        "system_prompts": {
            "SLOT_V4_SYSTEM_PROMPT": SLOT_V4_SYSTEM_PROMPT,
            "SLOT_V3_SYSTEM_PROMPT": SLOT_V3_SYSTEM_PROMPT,
            "CLINICAL_TABLE_V4_SYSTEM_PROMPT": CLINICAL_TABLE_V4_SYSTEM_PROMPT,
            "AI_BENCH_V4_SYSTEM_PROMPT": AI_BENCH_V4_SYSTEM_PROMPT,
            "SEM_MEASUREMENT_V5_SYSTEM_PROMPT": SEM_MEASUREMENT_V5_SYSTEM_PROMPT,
            "ANCOVA_RM_V5_SYSTEM_PROMPT": ANCOVA_RM_V5_SYSTEM_PROMPT,
            "RNG_TRIAGE_V5_SYSTEM_PROMPT": RNG_TRIAGE_V5_SYSTEM_PROMPT,
            "MULTI_MODEL_V6_SYSTEM_PROMPT": MULTI_MODEL_V6_SYSTEM_PROMPT,
            "SEM_VS_SD_V6_SYSTEM_PROMPT": SEM_VS_SD_V6_SYSTEM_PROMPT,
            "SEM_MERGED_CFA_V6_SYSTEM_PROMPT": SEM_MERGED_CFA_V6_SYSTEM_PROMPT,
            "CONTINGENCY_2X2_V6_SYSTEM_PROMPT": CONTINGENCY_2X2_V6_SYSTEM_PROMPT,
            "TABLE_FOOTNOTE_V1_SYSTEM_PROMPT": TABLE_FOOTNOTE_V1_SYSTEM_PROMPT,
        },
    }


def evict_ollama_models() -> None:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    if not host.startswith(("http://", "https://")):
        host = f"http://{host}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for model_name in ("gemma4:31b", "embeddinggemma-2:270m"):
        try:
            req = urllib.request.Request(
                f"{host}/api/generate",
                data=json.dumps({"model": model_name, "prompt": "", "keep_alive": 0}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with opener.open(req, timeout=5):
                pass
        except Exception:  # noqa: BLE001
            pass


def resolve_adapter(adapter_arg: str, task: str) -> tuple[str, pathlib.Path | None]:
    reg = inspect_adapter_registry()
    if adapter_arg == "base":
        return "base", None
    if adapter_arg == "auto":
        if task == "pure_llm_e2e":
            return "base", None
        if task == "table_footnote_binding":
            key = _pick_preferred_table_footnote_adapter(reg)
            if key == "base":
                return "base", None
            return key, pathlib.Path(reg[key]["adapter_dir"])
        key = _pick_preferred_text_adapter(reg)
        if key == "base":
            return "base", None
        return key, pathlib.Path(reg[key]["adapter_dir"])
    if adapter_arg in reg:
        if not reg[adapter_arg]["available"]:
            meta = ADAPTER_SPECS[adapter_arg]
            raise BridgeDegradationError(
                "ADAPTER_NOT_FOUND",
                f"Adapter `{adapter_arg}` ({meta['name']}) not found at {reg[adapter_arg]['adapter_dir']}.",
                hint=(
                    f"Download `{meta['name']}` into `~/.cache/openaudit-local/adapters/{meta['name']}` "
                    f"(or the Hugging Face Hub cache), or set `{meta['env_var']}=/path/to/{meta['name']}`."
                ),
            )
        return adapter_arg, pathlib.Path(reg[adapter_arg]["adapter_dir"])
    p = pathlib.Path(adapter_arg).expanduser().resolve()
    if not _is_valid_adapter_dir(p):
        raise BridgeDegradationError(
            "ADAPTER_NOT_FOUND",
            f"Custom adapter path missing adapters.safetensors or adapter_config.json: {p}",
            hint="Provide a directory containing both `adapters.safetensors` and `adapter_config.json`.",
        )
    return "custom", p


def _pick_system_prompt(task: str, adapter_key: str, override: str | None) -> str:
    if override:
        return override
    if task == "pure_llm_e2e":
        return PURE_LLM_E2E_DEFAULT_SYSTEM_PROMPT
    return TASK_SYSTEM_PROMPTS[task]


def _default_max_tokens(task: str) -> int:
    if task in ("stat_slot", "rng_context_triage", "multi_model_table", "sem_vs_sd_dispersion", "contingency_2x2_table", "pure_llm_e2e"):
        return 320
    if task in ("sem_measurement_table", "ancova_rm_prose", "sem_merged_cfa_table", "table_footnote_binding"):
        return 750
    return 1400


def _decode_single_loaded(
    mlx_lm: Any,
    model: Any,
    tokenizer: Any,
    *,
    base_model_path: pathlib.Path,
    text: str,
    task: str,
    adapter_key: str,
    adapter_path: pathlib.Path | None,
    adapter_sha: str | None,
    system_prompt: str,
    max_tokens: int,
    temp: float,
    item_id: Any = None,
    index: int | None = None,
) -> dict[str, Any]:
    from mlx_lm.sample_utils import make_sampler  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ]
        prompt = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        sampler = make_sampler(temp=float(temp))
        raw_out = mlx_lm.generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=int(max_tokens),
            sampler=sampler,
            verbose=False,
        )
    elapsed = round(time.perf_counter() - t0, 3)
    cleaned = strip_json_text(raw_out)
    parsed: Any = None
    json_valid = False
    parse_err: str | None = None
    try:
        parsed = json.loads(cleaned)
        json_valid = isinstance(parsed, dict)
    except Exception as exc:  # noqa: BLE001
        parse_err = f"{type(exc).__name__}: {exc}"

    out: dict[str, Any] = {
        "ok": json_valid,
        "task": task,
        "adapter_key": adapter_key,
        "adapter_path": str(adapter_path) if adapter_path else None,
        "adapter_sha256": adapter_sha,
        "base_model_path": str(base_model_path),
        "json_valid": json_valid,
        "parsed_json": parsed,
        "raw_text": raw_out,
        "elapsed_sec": elapsed,
        "error": parse_err,
    }
    if item_id is not None:
        out["item_id"] = item_id
    if index is not None:
        out["index"] = index
    return out


def run_text_extraction(
    *,
    text: str,
    task: str,
    adapter_key: str,
    adapter_path: pathlib.Path | None,
    system_prompt: str,
    max_tokens: int,
    temp: float,
) -> dict[str, Any]:
    mx, mlx_lm, base_path = _require_mlx_and_base_model()
    t_total = time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        model, tokenizer = mlx_lm.load(
            str(base_path),
            adapter_path=str(adapter_path) if adapter_path else None,
        )
    adapter_sha = sha256_file(adapter_path / "adapters.safetensors") if adapter_path else None
    out = _decode_single_loaded(
        mlx_lm,
        model,
        tokenizer,
        base_model_path=base_path,
        text=text,
        task=task,
        adapter_key=adapter_key,
        adapter_path=adapter_path,
        adapter_sha=adapter_sha,
        system_prompt=system_prompt,
        max_tokens=max_tokens,
        temp=temp,
    )
    with contextlib.redirect_stdout(sys.stderr):
        del model, tokenizer
        gc.collect()
        mx.clear_cache()
    out["elapsed_sec"] = round(time.perf_counter() - t_total, 3)
    return out


def run_warm_batch_text(
    items: list[dict[str, Any]],
    *,
    default_task: str,
    default_adapter: str,
    default_system_prompt: str | None,
    default_max_tokens: int | None,
    default_temp: float,
    stream_ndjson: bool,
) -> dict[str, Any]:
    mx, mlx_lm, base_path = _require_mlx_and_base_model()
    t_start = time.perf_counter()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    prepared: list[dict[str, Any]] = []
    adapter_groups: dict[tuple[str, str], list[int]] = {}
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            prepared.append({"index": idx, "error": "Batch item must be a JSON object", "item_id": None})
            continue
        item_id = item.get("id", item.get("item_id"))
        text = item.get("text") if item.get("text") is not None else item.get("user_prompt")
        if not text or not str(text).strip():
            prepared.append({"index": idx, "error": "Missing or empty 'text' field", "item_id": item_id})
            continue
        task = str(item.get("task", default_task))
        if task == "auto":
            task = infer_text_task(str(text))
        if task not in SUPPORTED_TEXT_TASKS:
            prepared.append({"index": idx, "error": f"Unsupported batch text task: {task!r}", "item_id": item_id})
            continue
        adapter_arg = str(item.get("adapter", default_adapter))
        try:
            akey, apath = resolve_adapter(adapter_arg, task)
        except Exception as exc:  # noqa: BLE001
            prepared.append({"index": idx, "error": f"{type(exc).__name__}: {exc}", "item_id": item_id})
            continue
        sys_p = _pick_system_prompt(task, akey, item.get("system_prompt") or default_system_prompt)
        max_toks = int(item.get("max_tokens") or default_max_tokens or _default_max_tokens(task))
        temp = float(item.get("temp", default_temp))
        prepared.append(
            {
                "index": idx,
                "item_id": item_id,
                "text": str(text),
                "task": task,
                "adapter_key": akey,
                "adapter_path": apath,
                "system_prompt": sys_p,
                "max_tokens": max_toks,
                "temp": temp,
                "error": None,
            }
        )
        gkey = (akey, str(apath) if apath else "")
        adapter_groups.setdefault(gkey, []).append(idx)

    results_by_idx: dict[int, dict[str, Any]] = {}
    for p in prepared:
        if p.get("error"):
            results_by_idx[p["index"]] = {
                "ok": False,
                "index": p["index"],
                "item_id": p.get("item_id"),
                "error": p["error"],
                "json_valid": False,
                "parsed_json": None,
            }

    total_load_sec = 0.0
    total_infer_sec = 0.0
    peak_metal_bytes = 0
    can_stream_live = stream_ndjson and len(adapter_groups) <= 1

    for (akey, apath_str), idx_list in adapter_groups.items():
        apath = pathlib.Path(apath_str) if apath_str else None
        asha = sha256_file(apath / "adapters.safetensors") if apath else None
        with contextlib.redirect_stdout(sys.stderr):
            mx.reset_peak_memory()
        t_ld = time.perf_counter()
        with contextlib.redirect_stdout(sys.stderr):
            model, tokenizer = mlx_lm.load(str(base_path), adapter_path=apath_str or None)
        load_s = time.perf_counter() - t_ld
        total_load_sec += load_s

        t_inf0 = time.perf_counter()
        for idx in idx_list:
            p = prepared[idx]
            res = _decode_single_loaded(
                mlx_lm,
                model,
                tokenizer,
                base_model_path=base_path,
                text=p["text"],
                task=p["task"],
                adapter_key=akey,
                adapter_path=apath,
                adapter_sha=asha,
                system_prompt=p["system_prompt"],
                max_tokens=p["max_tokens"],
                temp=p["temp"],
                item_id=p["item_id"],
                index=idx,
            )
            results_by_idx[idx] = res
            if can_stream_live:
                print(json.dumps(res, ensure_ascii=False), flush=True)
        total_infer_sec += time.perf_counter() - t_inf0

        with contextlib.redirect_stdout(sys.stderr):
            peak_metal_bytes = max(peak_metal_bytes, int(mx.get_peak_memory()))
            del model, tokenizer
            gc.collect()
            mx.clear_cache()

    ordered_results = [results_by_idx[i] for i in range(len(items))]
    if stream_ndjson and not can_stream_live:
        for r in ordered_results:
            print(json.dumps(r, ensure_ascii=False), flush=True)

    total_sec = round(time.perf_counter() - t_start, 3)
    n_items = len(ordered_results)
    ok_count = sum(1 for r in ordered_results if r.get("ok"))
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_divisor = (1024**3) if sys.platform == "darwin" else (1024**2)
    peak_rss_gb = round(rss_raw / rss_divisor, 3)
    peak_metal_gb = round(peak_metal_bytes / (1024**3), 3)
    return {
        "ok": ok_count == n_items and n_items > 0,
        "mode": "batch_ndjson" if stream_ndjson else "batch_array",
        "count": n_items,
        "ok_count": ok_count,
        "model_load_sec": round(total_load_sec, 3),
        "inference_sec": round(total_infer_sec, 3),
        "total_sec": total_sec,
        "warm_items_per_sec": round(n_items / max(1e-6, total_infer_sec), 4),
        "end_to_end_items_per_sec": round(n_items / max(1e-6, total_sec), 4),
        "peak_metal_memory_gb": peak_metal_gb,
        "peak_rss_gb": peak_rss_gb,
        "results": ordered_results,
    }


def _parse_batch_payload(raw_text: str) -> tuple[list[dict[str, Any]], bool]:
    """Return `(items, is_ndjson)`. Supports JSON array `[...]` or NDJSON lines."""
    stripped = raw_text.strip()
    if not stripped:
        return [], True
    if stripped.startswith("["):
        arr = json.loads(stripped)
        if not isinstance(arr, list):
            raise ValueError("Batch JSON array expected")
        return arr, False
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    return [json.loads(ln) for ln in lines], True


def _emit_degradation_error(exc: BridgeDegradationError, *, task: str | None = None) -> int:
    payload: dict[str, Any] = {
        "ok": False,
        "degraded_mode": True,
        "error_code": exc.error_code,
        "task": task,
        "error": str(exc),
        "hint": exc.hint,
        "platform": sys.platform,
        "arch": platform.machine(),
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Standalone TruthLens OpenAudit MLX rsLoRA CLI bridge (single-item + warm single-load batch)."
    )
    ap.add_argument("--probe", action="store_true", help="Emit bridge capabilities, runtime status, and adapter SHA-256 metadata.")
    ap.add_argument("--write-spec", type=pathlib.Path, default=None, help="Write bridge specification JSON to this path.")
    ap.add_argument("--benchmark-json", type=pathlib.Path, default=None, help="Optional benchmark summary JSON for --write-spec.")
    ap.add_argument("--route-only", action="store_true", help="Pure-stdlib lexical routing inspection without loading MLX.")
    ap.add_argument("--stdin-json", action="store_true", help="Read single JSON object, JSON array, or NDJSON from stdin.")
    ap.add_argument(
        "--batch-jsonl",
        default=None,
        help="Path to JSONL (or '-' for stdin) for warm single-load batch inference (1 JSON result line per item).",
    )
    ap.add_argument(
        "--task",
        default="auto",
        choices=("auto", *SUPPORTED_TEXT_TASKS),
    )
    ap.add_argument("--adapter", default="auto", help="Adapter key (auto|slot_v6|table_v1|merged_v1|base) or directory path.")
    ap.add_argument("--text", default=None, help="Inline text/Markdown/LaTeX/HTML excerpt to extract.")
    ap.add_argument("--input-file", type=pathlib.Path, default=None, help="UTF-8 file containing excerpt/table.")
    ap.add_argument("--system-prompt", default=None, help="Optional explicit system prompt override.")
    ap.add_argument("--max-tokens", type=int, default=None, help="Maximum generated tokens.")
    ap.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (default 0.0 greedy).")
    ap.add_argument("--evict-ollama", action="store_true", help="Evict local Ollama models before loading MLX.")
    args = ap.parse_args()

    if args.write_spec is not None:
        spec = build_bridge_spec(args.benchmark_json)
        args.write_spec.parent.mkdir(parents=True, exist_ok=True)
        args.write_spec.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "ok": True,
                    "schema_version": spec["schema_version"],
                    "spec_written": str(args.write_spec),
                    "active_defaults": spec["active_defaults"],
                },
                ensure_ascii=False,
            )
        )
        return 0

    if args.probe:
        print(json.dumps(build_bridge_spec(args.benchmark_json), ensure_ascii=False, indent=2))
        return 0

    if args.route_only:
        txt = args.text
        if txt is None and args.input_file is not None:
            txt = args.input_file.read_text(encoding="utf-8", errors="replace")
        if txt is None and not sys.stdin.isatty():
            txt = sys.stdin.read()
        if not txt or not str(txt).strip():
            print(json.dumps({"ok": False, "error": "Provide --text, --input-file, or stdin for --route-only"}))
            return 2
        resolved_task = infer_text_task(str(txt)) if args.task == "auto" else args.task
        preferred_key = "table_v1" if resolved_task == "table_footnote_binding" else ("base" if resolved_task == "pure_llm_e2e" else "slot_v6")
        print(
            json.dumps(
                {
                    "ok": True,
                    "mode": "route_only",
                    "resolved_task": resolved_task,
                    "preferred_adapter_key": preferred_key if args.adapter == "auto" else args.adapter,
                },
                ensure_ascii=False,
            )
        )
        return 0

    if args.evict_ollama:
        evict_ollama_models()

    # Mode 1: Explicit `--batch-jsonl <file|->`
    if args.batch_jsonl is not None:
        raw_batch = (
            sys.stdin.read()
            if args.batch_jsonl == "-"
            else pathlib.Path(args.batch_jsonl).read_text(encoding="utf-8", errors="replace")
        )
        items, _ = _parse_batch_payload(raw_batch)
        if not items:
            print(json.dumps({"ok": False, "error": "Empty batch input"}, ensure_ascii=False))
            return 2
        try:
            summary = run_warm_batch_text(
                items,
                default_task=args.task,
                default_adapter=args.adapter,
                default_system_prompt=args.system_prompt,
                default_max_tokens=args.max_tokens,
                default_temp=args.temp,
                stream_ndjson=True,
            )
        except BridgeDegradationError as exc:
            return _emit_degradation_error(exc, task=args.task)
        print(
            "[BRIDGE-BATCH-SUMMARY] "
            + json.dumps({k: v for k, v in summary.items() if k != "results"}, ensure_ascii=False),
            file=sys.stderr,
            flush=True,
        )
        return 0 if summary["ok_count"] > 0 else 1

    # Mode 2: `--stdin-json` with auto-detection (single JSON object vs JSON array vs multi-line NDJSON)
    req: dict[str, Any] = {}
    if args.stdin_json:
        raw_in = sys.stdin.read()
        trimmed = raw_in.strip()
        if not trimmed:
            print(json.dumps({"ok": False, "error": "Empty stdin-json input"}, ensure_ascii=False))
            return 2
        if trimmed.startswith("["):
            items, _ = _parse_batch_payload(trimmed)
            try:
                summary = run_warm_batch_text(
                    items,
                    default_task=args.task,
                    default_adapter=args.adapter,
                    default_system_prompt=args.system_prompt,
                    default_max_tokens=args.max_tokens,
                    default_temp=args.temp,
                    stream_ndjson=False,
                )
            except BridgeDegradationError as exc:
                return _emit_degradation_error(exc, task=args.task)
            print(json.dumps(summary, ensure_ascii=False))
            return 0 if summary["ok"] else 1
        nonempty_lines = [ln for ln in trimmed.splitlines() if ln.strip()]
        if len(nonempty_lines) >= 2:
            try:
                single_obj = json.loads(trimmed)
                if isinstance(single_obj, dict):
                    req = single_obj
                else:
                    raise ValueError("not single dict")
            except Exception:  # noqa: BLE001
                items, _ = _parse_batch_payload(trimmed)
                try:
                    summary = run_warm_batch_text(
                        items,
                        default_task=args.task,
                        default_adapter=args.adapter,
                        default_system_prompt=args.system_prompt,
                        default_max_tokens=args.max_tokens,
                        default_temp=args.temp,
                        stream_ndjson=True,
                    )
                except BridgeDegradationError as exc:
                    return _emit_degradation_error(exc, task=args.task)
                return 0 if summary["ok_count"] > 0 else 1
        else:
            parsed_one = json.loads(trimmed)
            if not isinstance(parsed_one, dict):
                print(json.dumps({"ok": False, "error": "stdin-json payload must be a JSON object or array"}))
                return 2
            req = parsed_one

    # Mode 3: Single-item invocation
    task = str(req.get("task", args.task))
    adapter_arg = str(req.get("adapter", args.adapter))
    text = req.get("text") if req.get("text") is not None else req.get("user_prompt", args.text)
    if text is None and args.input_file is not None:
        text = args.input_file.read_text(encoding="utf-8", errors="replace")
    if text is None and not args.stdin_json and not sys.stdin.isatty():
        text = sys.stdin.read()
    evict_flag = bool(req.get("evict_ollama", False))
    temp = float(req.get("temp", args.temp))

    if evict_flag and not args.evict_ollama:
        evict_ollama_models()

    if task == "auto":
        if text:
            task = infer_text_task(str(text))
        else:
            print(json.dumps({"ok": False, "error": "Provide --text, --input-file, --batch-jsonl, or --stdin-json"}))
            return 2

    if task not in SUPPORTED_TEXT_TASKS:
        print(json.dumps({"ok": False, "task": task, "error": f"Unsupported task: {task!r}"}))
        return 2

    try:
        if not text or not str(text).strip():
            raise ValueError(f"Task {task!r} requires non-empty input text")
        adapter_key, adapter_path = resolve_adapter(adapter_arg, task)
        max_toks = int(req.get("max_tokens") or args.max_tokens or _default_max_tokens(task))
        sys_prompt = _pick_system_prompt(task, adapter_key, req.get("system_prompt") or args.system_prompt)
        out = run_text_extraction(
            text=str(text),
            task=task,
            adapter_key=adapter_key,
            adapter_path=adapter_path,
            system_prompt=sys_prompt,
            max_tokens=max_toks,
            temp=temp,
        )
        print(json.dumps(out, ensure_ascii=False))
        return 0 if out.get("ok") else 1
    except BridgeDegradationError as exc:
        return _emit_degradation_error(exc, task=task)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "task": task, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
