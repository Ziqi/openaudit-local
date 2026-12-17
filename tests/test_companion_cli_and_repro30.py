#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import io
import json
import pathlib
import re
import subprocess
import sys
import unittest
from contextlib import redirect_stdout

from openaudit_local import cli, mlx_bridge_cli
from openaudit_local import workbench as wb

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestCompanionCliAndRepro30(unittest.TestCase):
    def test_repro_bench_30_of_30(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.cmd_repro_bench()
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["passed"], 30)
        self.assertEqual(out["total"], 30)
        self.assertFalse(out["blind_vault_120_exposed"])

    def test_html_and_operator_firewall(self) -> None:
        src = "The primary outcome was significant, <i>t</i>(48) = 2.45, <i>p</i> &lt; 0.05."
        pjson = {"stat_type": "t", "df": [48], "stat_value": "2.45", "p_operator": "=", "reported_p": "0.05", "verdict": "FAKE"}
        slots = wb.normalize_mlx_bridge_parsed_json(pjson, source_text=src)
        self.assertEqual(slots[0]["op"], "<")
        self.assertNotIn("verdict", slots[0])

    def test_bundled_mlx_bridge_probe_and_route_only(self) -> None:
        proc_probe = subprocess.run(
            [sys.executable, "-m", "openaudit_local.mlx_bridge_cli", "--probe"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        probe_json = json.loads(proc_probe.stdout)
        self.assertEqual(probe_json["schema_version"], "openaudit-local-mlx-bridge/v1.5.3")

        # Footnoted markdown table -> routes to table_footnote_binding / table_v1
        md_tbl = "| Model | AIME24 |\n|---|---|\n| Alpha | 73.3* |\n*Evaluated using avg@16 rollouts."
        proc_route = subprocess.run(
            [sys.executable, "-m", "openaudit_local.mlx_bridge_cli", "--route-only", "--text", md_tbl],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        r_json = json.loads(proc_route.stdout)
        self.assertTrue(r_json["ok"])
        self.assertEqual(r_json["resolved_task"], "table_footnote_binding")
        self.assertEqual(r_json["preferred_adapter_key"], "table_v1")

    def test_strict_cleanroom_no_webui_no_internal_paths(self) -> None:
        forbidden = re.compile(
            r"(/Users/|xcore\.bot|StarShield|stardeck|pro0[0-9]|pro-0[0-9]|air-0[0-9]|air0[0-9]|HTTPServer|127\.0\.0\.1)",
            flags=re.I,
        )
        for p in REPO_ROOT.rglob("*"):
            if not p.is_file() or "__pycache__" in p.parts or p.name == "test_companion_cli_and_repro30.py":
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            m = forbidden.search(txt)
            self.assertIsNone(m, f"Cleanroom violation in {p.relative_to(REPO_ROOT)}: {m.group(0) if m else ''}")


if __name__ == "__main__":
    unittest.main()
