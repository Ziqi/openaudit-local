---
name: openaudit-preflight
description: Deterministic pre-submission manuscript, spreadsheet, clinical-table, and statistical self-check seatbelt powered by zero-dependency truthlens-openaudit (21 CLI & stdio MCP tools, 50-digit closed-interval math, 0 LLM arithmetic guesswork).
---

# OpenAudit Pre-Submission Manuscript Seatbelt (`SKILL.md` · EN / 中文)

Positioning: **Author & Reviewer Pre-Submission Quality Seatbelt** (`truthlens-openaudit >= 0.6.0`, MIT, Python `>= 3.10` pure stdlib, `dependencies = []`, `<1s` install, `0 / 1,000` empirical false alarms on clean holdouts, `95% Clopper-Pearson <= 0.37%`). The LLM orchestrates file discovery and explains deterministic receipts; **100% of arithmetic is executed by `openaudit`**.

## 0. Mandatory Dual-Track Privacy Gate (未发表手稿双轨隐私铁律 — Fail-Closed Check First)

Before running any tool in a cloud-connected coding agent (Claude Code, Cursor, Codex), enforce **Fail-Closed Precedence**: any unpublished manuscript (even if PII-de-identified) or any file with uncertain public status **must** route to **Track A**.

- **Track A — All Unpublished Manuscripts (Including De-Identified Drafts) & Restricted Clinical Data (轨道 A：一切未公开发表手稿［含已脱敏草稿］及受限临床数据)**
  - **STOP in Cloud-Connected Agents**: Cloud coding agents transmit tool `stdout` to external LLM APIs. Do **not** read or scan unpublished manuscript files inside a cloud LLM session.
  - **Instruct the user to run air-gapped locally (`0` manuscript bytes sent to any server or cloud LLM API)**:
    1. **Zero-Upload Browser Screener**: Save once or open `https://ziqi.github.io/truthlens-openaudit/observatory_v4.html` locally (`CSP connect-src 'none'` guarantees `0` manuscript bytes leave local browser RAM; `.xlsx / .csv / JATS .xml`).
    2. **Offline Terminal CLI / Local MLX**: Run `openaudit preflight ./manuscript_dir --report-md preflight.md` directly in a local terminal (or `openaudit-local` offline CLI).
- **Track B — Published OA Papers, Public Preprints (`arXiv` / `bioRxiv` / `medRxiv`), or User-Authorized Cloud Inputs Only (轨道 B：仅限已公开发表论文 / 公开预印本 / 用户显式授权上云材料)**
  - Proceed directly with the automated deterministic workflow below.

## 1. Copy-Paste 1-Sentence Prompts (一句话复制即用自检指令)

- **English**: `Run the openaudit-preflight seatbelt on ./manuscript_dir using truthlens-openaudit (zero LLM math) and summarize every table, Excel formula, figure, and p-value check in neutral 3-part format.`
- **简体中文**：`请用 truthlens-openaudit 对 ./manuscript_dir 执行投稿前确定性算术体检（严禁大模型心算），按「观测原值 -> 50位闭区间重算 -> 候选良性排版解释」输出自检清单。`

## 2. Zero-Dependency Setup & Read-Only MCP Wiring (`<1s` Pure Stdlib)

1. Verify or install inside an isolated Python `>= 3.10` environment (`0` third-party C/binary packages):
   ```bash
   openaudit --version || python3 -m pip install -U truthlens-openaudit
   ```
2. Optional read-only `stdio` MCP registration (`21` deterministic tools, `0` network calls):
   ```json
   {"mcpServers": {"openaudit": {"command": "openaudit-mcp", "args": []}}}
   ```

## 3. Deterministic Execution Workflow (零算术幻觉标准执行流)

1. **Step 1 — Core Directory / Text-Table Preflight (`openaudit preflight` / MCP `run_preflight`)**:
   ```bash
   openaudit preflight ./manuscript_dir --report-md preflight_receipt.md --json-out preflight_receipt.json
   ```
   Supported extensions: `.xlsx`, `.csv`, `.tsv`, `.md`, `.tex`, `.html`/`.htm`, JATS `.xml`/`.jats`, and `.txt` (note: `.json` and `.pdf` are **not** scanned by `preflight` and require Step 2 below). Built-in checks: stale `.xlsx` formula caches & `#REF!/#DIV/0!/#NAME?` tokens, `(t/F/chi2/Q/r/z, df, p)` closed-interval mismatches, `GRIM/GRIMMER` (`N-1/N`), clinical `k/N (%)` Clopper-Pearson `95% CI`, `SEM` `(CR, AVE)` water-filling envelopes, and `8`-stream PRNG (`p_FWER <= 1e-12`).
2. **Step 2 — Mandatory Companion Verifiers When Corresponding Files or Scales Exist**:
   - `.xlsx/.csv/.tsv/.json` HGNC gene-to-date coercions (`MARCH1/SEPT2`) & workbook metadata: `openaudit lint ./manuscript_dir` (MCP: `lint_source_data`)
   - ClinicalTrials.gov v2 `.json` or clinical endpoint tables: `openaudit clinical-verify trial.json` (MCP: `verify_clinical_trial_summary`)
   - Vector `.pdf` plots & 64-point curves: `openaudit plot-selfcheck fig.pdf` / `openaudit plot-reconcile fig.pdf supp.xlsx` / `openaudit curve-reuse figs/` / `openaudit rng-verify fig.pdf` (MCP: `check_pdf_bar_dot_geometry`, `reconcile_pdf_plot_xlsx`, `scan_curve_reuse`, `verify_rng_sequences`)
   - Binary `{0,1}` or bounded `[L, U]` rating scales (`Mean, SD, N`): `openaudit debit` / `openaudit tides` (MCP: `check_debit`, `check_tides_bounds`)
   - Cross-table averages, GraphPad Prism & `TIER2` duplicate triage: `openaudit table-reconcile main.md supp.xlsx` / `openaudit prism-lint exp.pzfx` / `openaudit duplicates supp.xlsx` (MCP: `reconcile_tables`, `audit_prism_project`, `scan_duplicate_blocks`)

## 4. Mandatory 3-Part Epistemic Reporting Contract (三段式客观中立汇报铁律)

- **Zero LLM Mental Arithmetic**: Never compute or round `p`-values, `SD` bounds, `AVE`, or row means in model weights; quote verbatim numbers from `openaudit` JSON/Markdown output.
- **Strict 3-Part Neutral Structure for Every Flagged Item**:
  1. **Observed Values**: Exact file, sheet/table cell, and printed tuple (preserving trailing zeros).
  2. **50-Digit Closed-Interval Test**: Exact feasible interval under `ROUND_HALF_UP` and `ROUND_HALF_EVEN` (`N-1` and `N`), plus exact distance from the printed value.
  3. **Candidate Benign Technical Explanation**: Practical pre-submission fix (e.g., unrefreshed manual `Avg.` row in LaTeX, 1-row longitudinal denominator shift, pairwise vs. omnibus `p`-value column carryover, or unprinted covariate `df`).
- **Non-Accusatory Guardrail**: Never speculate on authorial intent, assign personal blame, or generate accusatory commentary. Route `TIER2_MANUAL_TRIAGE` items strictly as author verification reminders.
