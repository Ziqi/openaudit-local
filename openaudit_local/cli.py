#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: 2026 Ziqi Xiao (@Ziqi)
# SPDX-License-Identifier: MIT
"""
`openaudit-local` (v0.5.1) — Standalone Air-Gapped Neuro-Symbolic CLI Companion
===============================================================================
Strictly CLI-only terminal companion (zero HTTP server, zero browser upload UI, zero cloud APIs):
  - Assigns 0% adjudicative authority to neural weights and 100% mathematical authority to
    `truthlens-openaudit` (>=0.5.0) 50-digit Decimal & rational symbolic solvers.
  - Auto-connects to local Apple Silicon dual 71 MB specialists (`lora-openaudit-slot-v6` and
    `lora-openaudit-table-v1`) when present, degrading cleanly to pure-stdlib deterministic checks.

Commands:
  openaudit-local doctor
  openaudit-local audit <file_or_dir> [--md-out report.md] [--json-out report.json]
  openaudit-local repro-bench
  openaudit-local self-test
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import unittest
from decimal import Decimal
from typing import Any

from . import workbench as wb

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_REPRO30_PATH = PACKAGE_ROOT / "benchmarks" / "public_repro_30.jsonl"


def cmd_doctor(bridge_spec: pathlib.Path | None = None) -> int:
    health = wb.inspect_local_mlx_bridge_health(bridge_spec)
    payload = {
        "ok": True,
        "companion_package": "openaudit-local",
        "companion_version": wb.WORKBENCH_VERSION,
        "symbolic_kernel_version": wb.oa.__version__,
        "interface_mode": "cli_only_air_gapped",
        "mlx_companion_health": health,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def cmd_repro_bench(bench_path: pathlib.Path = DEFAULT_REPRO30_PATH) -> int:
    """Deterministically verify all 30 items of the PUBLIC-REPRO-30 calibration suite via 50-digit symbolic solvers."""
    if not bench_path.is_file():
        print(f"ERROR: benchmark file not found: {bench_path}", file=sys.stderr)
        return 2
    rows = [json.loads(ln) for ln in bench_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    passed = 0
    for item in rows:
        slots = item["reference_slots"]
        if not slots:
            is_disc = False
        elif slots[0]["slot_type"] == "ai_macro_avg":
            vals = [Decimal(s) for s in slots[0]["scores"]]
            lo = sum(v - Decimal("0.05") for v in vals) / Decimal(len(vals))
            hi = sum(v + Decimal("0.05") for v in vals) / Decimal(len(vals))
            rv = Decimal(slots[0]["reported_avg"])
            is_disc = (hi < rv - Decimal("0.05")) or (lo > rv + Decimal("0.05"))
        else:
            ver = wb.verify_neural_slots_symbolically(slots)
            is_disc = False
            for v in ver:
                sk = v["slot_kind"]
                sr = v["symbolic_result"]
                if sk == "CLINICAL_BINOMIAL":
                    if not sr["lattice"].get("consistent"):
                        is_disc = True
                elif sk == "ANCOVA_RM_PROSE":
                    dfc = sr.get("df_conservation") or {}
                    stv = sr.get("stat_triplet_verification") or {}
                    if (dfc.get("checked") and not dfc.get("consistent")) or (stv.get("status") not in (None, "CONSISTENT")):
                        is_disc = True
                elif sk == "MULTI_MODEL_TABLE":
                    st_sub = sr.get("stat_triplet") or sr.get("implied_wald_z") or {}
                    if st_sub.get("status") != "CONSISTENT":
                        is_disc = True
                else:
                    st = str(sr.get("status"))
                    if (not st.startswith("BENIGN_EXEMPT")) and st not in ("CONSISTENT", "CONSISTENT_SINGLE_AND_AVG_AT_R", "CONSISTENT_SAMPLE_SD", "SEM_CONSISTENT"):
                        is_disc = True
        if is_disc == item["expected_discrepancy"]:
            passed += 1
    summary = {
        "ok": passed == len(rows),
        "suite": "PUBLIC-REPRO-30",
        "passed": passed,
        "total": len(rows),
        "concordance_pct": round(100.0 * passed / max(1, len(rows)), 2),
        "blind_vault_120_exposed": False,
    }
    print(json.dumps(summary, indent=2))
    return 0 if passed == len(rows) else 1


def cmd_self_test() -> int:
    loader = unittest.defaultTestLoader
    suite = loader.discover(str(PACKAGE_ROOT / "tests"), pattern="test_*.py")
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


def cmd_audit(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="openaudit-local audit")
    ap.add_argument("target", type=pathlib.Path)
    ap.add_argument("--assist", choices=("auto", "mlx-lora", "deterministic"), default="auto")
    ap.add_argument("--fast-deterministic", action="store_true")
    ap.add_argument("--mlx-bridge-spec", type=pathlib.Path, default=None)
    ap.add_argument("--slots-json", type=pathlib.Path, default=None)
    ap.add_argument("--attach", type=pathlib.Path, nargs="*", default=[])
    ap.add_argument("--record-id", default="LOCAL-PREFLIGHT")
    ap.add_argument("--md-out", type=pathlib.Path, default=None)
    ap.add_argument("--json-out", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)
    if not args.target.exists():
        print(f"ERROR: target path not found: {args.target}", file=sys.stderr)
        return 2
    mode = "deterministic" if args.fast_deterministic else args.assist
    if args.target.is_dir():
        rep: dict[str, Any] = wb.run_workbench_on_directory(args.target, assist_mode=mode, mlx_bridge_spec=args.mlx_bridge_spec)
        if args.json_out:
            args.json_out.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if args.md_out:
            args.md_out.write_text(wb.render_batch_markdown_dossier(rep, record_id=args.record_id), encoding="utf-8")
        print(json.dumps({"ok": True, "documents_scanned": rep["documents_scanned"], "tier1": rep["total_tier1_discrepancies"]}))
        return 0
    rep = wb.run_workbench_on_document(
        args.target, assist_mode=mode, mlx_bridge_spec=args.mlx_bridge_spec, slots_json_path=args.slots_json, attachments=args.attach
    )
    if args.json_out:
        args.json_out.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        args.md_out.write_text(wb.render_pubpeer_cards_markdown(rep, record_id=args.record_id), encoding="utf-8")
    print(json.dumps({"ok": True, "document": rep["document"], "tier1_discrepancy_count": rep["tier1_discrepancy_count"]}))
    return 0


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    if raw[0] == "doctor":
        return cmd_doctor()
    if raw[0] == "repro-bench":
        return cmd_repro_bench()
    if raw[0] == "self-test":
        return cmd_self_test()
    if raw[0] == "audit":
        return cmd_audit(raw[1:])
    return cmd_audit(raw)


if __name__ == "__main__":
    raise SystemExit(main())
