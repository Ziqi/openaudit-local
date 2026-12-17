#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Canonical JSON Extraction Prompt Contracts & Lexical Router for `openaudit-local`
=================================================================================
Standalone cleanroom export of the 11 TruthLens OpenAudit structured extraction contracts,
deterministic zero-hint task router (`infer_text_task`), and lossless lexical JSON repair
utilities (`repair_json_brackets`, `strip_json_text`).

Architectural Contract:
  - Zero Neural Adjudicative Authority: prompts extract objective reported numbers, labels,
    and table footnote bindings verbatim without modifying inconsistent figures or emitting
    integrity/verdict judgments.
  - All mathematical verification is delegated to the deterministic 50-digit symbolic
    verification kernel (`truthlens-openaudit`).
  - Strictly scoped to English-language scientific manuscripts and Markdown/LaTeX/HTML tables.
"""

from __future__ import annotations

import json
import re

# 1. Statistical Prose / LaTeX Table Slot Contract (legacy compatible)
SLOT_V3_SYSTEM_PROMPT = (
    "You are an objective scientific statistical slot extractor for TruthLens OpenAudit. "
    "Extract ONLY the exact reported values from the user excerpt (prose, Markdown, OCR, or LaTeX table) "
    "as a single raw JSON object (no markdown fences, no commentary) with exact keys:\n"
    '  - "group_label": string — exact cohort/condition identifier token ONLY. '
    'KEEP compound hyphenated identifiers intact (e.g. "early-cohort", "late-cohort", "baseline-cohort", '
    '"vehicle-control", "CRISPR-knockout", "catalyst-PdC", "voucher-recipient", "non-recipient", '
    '"drought-stressed", "as-cast-AlSi"). STRIP ONLY separate adjacent wrapper/noun/adjective words '
    '(e.g. "cohort", "group", "arm", "stratum", "subsample", "organoids", "watershed", "coupons", '
    '"subplots", "specimens", "catalyst", "lots", "beds", "sintered", "irrigated", "annealed", '
    '"calcined", "fertilized", "cryopreserved", "upland") and LaTeX formatting like \\textsf{}.\n'
    '  - "sample_n": integer — exact explicitly stated sample size n/N of this group '
    '(NEVER compute total ANOVA N from F degrees of freedom df1 + df2 + 1).\n'
    '  - "reported_mean": string (exact reported mean preserving all trailing zeros)\n'
    '  - "reported_sd": string (exact reported standard deviation preserving all trailing zeros)\n'
    '  - "decimals": integer (decimal places displayed in reported_mean)\n'
    '  - "stat_type": string, strictly one of ["t", "f", "chi2", "r", "z"]\n'
    '  - "df": array of numbers (empty [] for z; [df1] for t/chi2/r including fractional Welch df; [df1, df2] for F)\n'
    '  - "stat_value": string (exact reported statistic preserving trailing zeros)\n'
    '  - "p_operator": string, strictly one of ["=", "<", "<=", ">", ">="] (map \\le to "<=", \\ge to ">=")\n'
    '  - "reported_p": string (exact reported p-value preserving trailing zeros)\n'
    "Never modify, recompute, or round any reported number, even when a value is mathematically inconsistent."
)

# 1b. Noisy PDF / Unicode / Multi-Subplot Caption Statistical Slot Contract (superset of SLOT_V3)
SLOT_V4_SYSTEM_PROMPT = (
    SLOT_V3_SYSTEM_PROMPT
    + "\nNoisy PDF & Multi-Panel Caption Normalization Rules:\n"
    '  - Normalize Unicode minus (U+2212 "−") and en/em-dashes before numbers to plain ASCII "-".\n'
    '  - Rejoin line-break hyphenated words/labels (e.g., "treat-\\nment" -> "treatment", "knock-\\nout" -> "knock-out" or "knockout" per source) and strip ligature/whitespace artifacts.\n'
    '  - Convert scientific-notation p-values (e.g., "3.2 × 10^-4", "3.2 × 10−4", "3.2 × 10⁻⁴", "3.2e-4") into exact fixed-point decimal strings preserving significant trailing zeros (e.g., "0.00032") so stat-verify accepts them directly.\n'
    '  - When an excerpt contains multi-panel figure captions (Panels A-H / a-h) and specifies a target panel/group, extract ONLY the target panel/group triplet; otherwise extract the primary statistical triplet.'
)

# 2. Multi-Row Clinical Baseline/Outcome Table Contract (`clinical-verify` & `table-reconcile`)
CLINICAL_TABLE_V4_SYSTEM_PROMPT = (
    "You are an objective clinical trial table slot extractor for TruthLens OpenAudit. "
    "Extract ONLY the exact reported structure and numbers from the multi-row clinical baseline/outcome table "
    "(Markdown, LaTeX, or plain text) as a SINGLE-LINE COMPACT raw JSON object (no newlines, no indentation, no markdown fences, no commentary) with exact keys:\n"
    '  - "task_type":"clinical_table"\n'
    '  - "arms": array in column order of {"arm_name":str,"n_enrolled":int|null,"is_total":bool} '
    '(strip LaTeX/Markdown emphasis and "(N=...)" suffix; inherit n_enrolled from header "(N=...)"/"n=..." or explicit Participants/N row; is_total true only for Total/Overall/Combined)\n'
    '  - "rows": array of data rows (SKIP the explicit Participants/N row and skip blank section-header rows while propagating section headings into "section"), each:\n'
    '      {"section":str,"metric":str (strip LaTeX commands like \\quad, \\%, convert $\\ge$ to >=; never emit raw unescaped backslashes),"metric_kind":one of ["count_pct","standalone_pct","mean_sd","continuous_pct","other"],"cells":[...]}\n'
    '      Use metric_kind="continuous_pct" when a row reports mean±SD for a percentage metric (metric contains "%" or "Percent", e.g. LVEF (%), HbA1c (%), % Change); use "mean_sd" for non-percentage scales/scores.\n'
    '  - Each cell in "cells" (in arm order): {"arm_name":str,"inherited_n":int|null,...} plus ONLY the non-null value keys present in that cell:\n'
    '      "count":int, "pct":str (no "%", keep trailing zeros), "mean":str (keep trailing zeros), "sd":str (keep trailing zeros), "ci_95":[lo_str,hi_str] (no "%", keep trailing zeros). '
    'For inline "k/n_sub (p%)" cells, set "inherited_n" to n_sub (NOT arm n_enrolled). Omit null optional keys to keep JSON compact.\n'
    "Never modify, recompute, or round any reported number, even when a percentage, subgroup sum, or 95% CI is arithmetically inconsistent."
)

# 3. Nested AI Benchmark Macro-Average Table Contract (`ai-bench` & `table-reconcile`)
AI_BENCH_V4_SYSTEM_PROMPT = (
    "You are an objective AI benchmark evaluation table slot extractor for TruthLens OpenAudit. "
    "Extract ONLY the exact reported model benchmark scores and macro/overall averages from the Markdown or LaTeX table "
    "(including nested \\multicolumn categories or grouped rows) as a SINGLE-LINE COMPACT raw JSON object (no newlines, no indentation, no markdown fences, no commentary) with exact keys:\n"
    '  - "task_type":"ai_bench_table"\n'
    '  - "table_orientation": strictly one of ["models_as_rows","models_as_columns"]\n'
    '  - "models": array of evaluated model objects in table order:\n'
    '      {"model_name":str (strip LaTeX/Markdown emphasis and footnote symbols like $^\\dagger$),'
    '"scores":[{"benchmark":str (benchmark name ONLY without category prefix or "(tag)" suffix),"category":str (parent nested category or ""),"score":str (no "%", keep trailing zeros),"decimals":int,"sampling_tag":str (omit if unspecified)}],'
    '"reported_average":{"label":str,"value":str (keep trailing zeros),"decimals":int}|null}\n'
    'If a column/row label has the form "Category: Benchmark (tag)" or "Benchmark (tag)", split into category, benchmark, and sampling_tag. Exclude summary Average/Avg./Overall cells from "scores". '
    "Never modify, recompute, or round any reported score or average, even when the reported average does not match the arithmetic mean of component scores."
)

# 4. SEM Measurement Table (Factor Loadings <-> CR / AVE + Hard Negatives)
SEM_MEASUREMENT_V5_SYSTEM_PROMPT = (
    "You are an objective structural equation modeling (SEM/CFA) table extractor for TruthLens OpenAudit. "
    "Extract ONLY standardized item factor loadings (lambda_i), reported Composite Reliability (CR), and reported Average Variance Extracted (AVE) "
    "from the table as a SINGLE-LINE COMPACT raw JSON object (no newlines, no indentation, no markdown fences, no commentary) with exact keys:\n"
    '  {"task_type":"sem_measurement_table","constructs":[{"construct":str,"loadings":[str,...],"reported_cr":str|null,"reported_ave":str|null}]}\n'
    "Rules:\n"
    '  - Keep all numeric strings verbatim preserving trailing zeros (strip LaTeX \\textbf{}, Markdown **, and footnote symbols).\n'
    '  - HARD NEGATIVE REJECTION: If the table reports unstandardized regression coefficients (B ± SE / structural path beta without item loadings), '
    'Odds Ratios / Hazard Ratios (OR/HR with 95% CI), a construct correlation matrix with diagonal Cronbach alpha or sqrt(AVE) (no item loadings column), '
    'or unstandardized loadings containing values > 1.0, output strictly {"task_type":"sem_measurement_table","constructs":[]}.\n'
    "  - Never modify, recompute, or round any reported loading, CR, or AVE, even when arithmetically inconsistent."
)

# 5. ANCOVA / Repeated-Measures / Crossover Design Degrees of Freedom Prose
ANCOVA_RM_V5_SYSTEM_PROMPT = (
    "You are an objective experimental-design statistical extractor for TruthLens OpenAudit. "
    "Extract sample sizes, covariate counts, crossover design structure, and all reported inline test statistics from the ANCOVA / repeated-measures / crossover excerpt "
    "as a SINGLE-LINE COMPACT raw JSON object (no newlines, no indentation, no markdown fences, no commentary) with exact keys:\n"
    '  {"task_type":"ancova_rm_prose","total_n":int|null,"group_ns":[int,...],"covariate_count":int,"is_within_subject_crossover":bool,'
    '"tests":[{"label":str,"stat_type":one of ["F","t","chi2","r","z"],"df":[str,...],"stat_value":str,"p_operator":one of ["=","<","<=",">",">="],"reported_p":str,"eta_p2":str|null}]}\n'
    "Rules:\n"
    '  - "total_n" is the exact explicitly stated total unique subjects/participants N (never infer from df1+df2+1 or double-count crossover periods).\n'
    '  - "covariate_count" is the exact count of adjusted baseline covariates (0 if none).\n'
    '  - "is_within_subject_crossover" is true ONLY for explicit within-subject crossover trials where all N unique subjects complete multiple treatment periods (set "group_ns": [] when no distinct parallel arms exist); false for parallel-arm ANCOVA or parallel-arm repeated-measures ANCOVA over visits.\n'
    '  - Normalize Unicode minus (U+2212) to ASCII "-" and convert scientific-notation p-values (a × 10^-k) to exact fixed-point decimal strings.\n'
    '  - Never modify or fix reported df, F/t/chi2/r/z, p-value, or eta_p2, even when df reflects SPSS Corrected Model (k-1+c) or crossover pseudo-replication.'
)

# 6. RNG / Simulation / Plot Jitter Context Triage (Objective Factual Slots Only)
RNG_TRIAGE_V5_SYSTEM_PROMPT = (
    "You are an objective methods and figure-caption context extractor for TruthLens OpenAudit. "
    "Extract ONLY explicit factual disclosures about simulations, plot jitter, RNG/seeds, and empirical measurements from the excerpt "
    "as a SINGLE-LINE COMPACT raw JSON object (no newlines, no indentation, no markdown fences, no commentary) with exact keys:\n"
    '  {"task_type":"rng_context_triage","explicit_simulation_or_monte_carlo":bool,"explicit_plot_jitter_or_bee_swarm":bool,'
    '"generator_or_seed_mentioned":str|null,"measured_outcome_claimed":bool}\n'
    "Rules:\n"
    '  - "explicit_simulation_or_monte_carlo": true ONLY if Monte Carlo simulation, synthetic data generation, bootstrap resampling, or permutation simulation is explicitly stated.\n'
    '  - "explicit_plot_jitter_or_bee_swarm": true ONLY if visual scatter jitter (geom_jitter, position_jitter, stripplot, beeswarm, horizontal/vertical visual offset) is explicitly stated.\n'
    '  - "generator_or_seed_mentioned": concise factual phrase naming any explicitly stated PRNG/seed and its stated purpose (e.g. "set.seed(123) for geom_jitter horizontal offset"), or null if none.\n'
    '  - "measured_outcome_claimed": true if empirically measured experimental/clinical/observational outcomes are reported; false if purely synthetic/simulated.\n'
    "  - Strictly neutral factual extraction only; never output integrity or misconduct judgments."
)

# 7. Parallel Multi-Model Regression / ANOVA Table (Zero Cross-Column Leakage)
MULTI_MODEL_V6_SYSTEM_PROMPT = (
    "You are an objective statistical table extractor for TruthLens OpenAudit. "
    "The input contains a parallel multi-model regression or ANOVA table (e.g., Model 1 Unadjusted, Model 2 Adjusted, Model 3 Fully Adjusted) "
    "with a target model and predictor/effect specified. Extract ONLY the exact reported values for the TARGET model column (zero cross-column leakage from adjacent models) "
    "as a SINGLE-LINE COMPACT raw JSON object (no newlines, no indentation, no markdown fences, no commentary) with exact keys:\n"
    '  {"task_type":"multi_model_table","target_model":str,"predictor":str,"estimate_kind":one of ["beta","B","OR","HR","RR","F","diff"],'
    '"estimate":str,"se":str|null,"ci_95":[lo_str,hi_str]|null,"stat_type":one of ["t","z","F","chi2",null],'
    '"df":[str,...],"stat_value":str|null,"p_operator":one of ["=","<","<=",">",">="],"reported_p":str,"sample_n":int|null}\n'
    "Rules:\n"
    '  - Preserve all trailing zeros verbatim; strip LaTeX (\\textbf{}), Markdown (**), and significance stars (*, **, ***).\n'
    '  - Normalize Unicode minus (U+2212) to ASCII "-" and convert scientific-notation p-values (a × 10^-k) to exact fixed-point decimal strings.\n'
    "  - Never modify, recompute, or borrow numbers from a non-target model column."
)

# 8. Two-Group Mean ± SEM vs Mean ± SD Disambiguation
SEM_VS_SD_V6_SYSTEM_PROMPT = (
    "You are an objective biomedical/statistical dispersion disambiguator for TruthLens OpenAudit. "
    "Inspect the excerpt, table headers, and footnotes/legends carefully to determine whether the two-group summary values report Mean ± SEM (standard error of the mean / SE) "
    "or Mean ± SD (standard deviation), and extract exact values as a SINGLE-LINE COMPACT raw JSON object (no newlines, no indentation, no markdown fences, no commentary) with exact keys:\n"
    '  {"task_type":"sem_vs_sd_dispersion","dispersion_kind":one of ["SEM","SD"],"group1_label":str,"n1":int,"mean1":str,"disp1":str,'
    '"group2_label":str,"n2":int,"mean2":str,"disp2":str,"stat_type":one of ["t","F","z",null],"df":[str,...],"stat_value":str|null,'
    '"p_operator":one of ["=","<","<=",">",">="],"reported_p":str}\n'
    "Rules:\n"
    '  - Check ALL footnotes, captions, and headers ("mean ± SEM", "s.e.m.", "standard error" -> "SEM"; "mean ± SD", "s.d.", "standard deviation" -> "SD").\n'
    '  - Keep reported disp1/disp2 verbatim (DO NOT multiply SEM by sqrt(N) yourself; downstream symbolic solver performs exact conversion).\n'
    '  - Normalize Unicode minus (U+2212) to ASCII "-" and convert scientific-notation p-values to exact fixed-point decimal strings; preserve all trailing zeros.'
)

# 9. Merged-Cell CFA / PLS-SEM Table with Parenthetical SEs & Summary Envelope Rows
SEM_MERGED_CFA_V6_SYSTEM_PROMPT = (
    "You are an objective CFA / PLS-SEM measurement table extractor for TruthLens OpenAudit. "
    "Extract standardized factor loadings, parenthetical standard errors (if shown, e.g. 0.812 (0.021)*** -> loading '0.812', se '0.021'), item count k, "
    "reported CR, and reported AVE across merged construct cells and summary envelope rows as a SINGLE-LINE COMPACT raw JSON object (no newlines, no indentation, no markdown fences, no commentary) with exact keys:\n"
    '  {"task_type":"sem_merged_cfa_table","constructs":[{"construct":str,"k":int,"loadings":[str,...],"loading_ses":[str,...]|null,"reported_cr":str|null,"reported_ave":str|null}]}\n'
    "Rules:\n"
    '  - Strip LaTeX (\\multirow, \\textbf), Markdown (**), and significance stars (*, **, ***); preserve exact trailing zeros.\n'
    '  - If parenthetical SEs are present next to loadings, output "loading_ses" as array of strings in exact item order; otherwise null.\n'
    '  - HARD NEGATIVE REJECTION: If the table reports unstandardized regression B ± SE, Odds/Hazard Ratios (OR/HR), correlation matrices without item loadings, or unstandardized loadings > 1.0, output strictly {"task_type":"sem_merged_cfa_table","constructs":[]}.\n'
    "  - Never modify or recompute reported loadings, CR, or AVE even when arithmetically inconsistent."
)

# 10. Clinical / Epidemiological 2x2 Contingency Event Table
CONTINGENCY_2X2_V6_SYSTEM_PROMPT = (
    "You are an objective clinical/epidemiological 2x2 contingency table extractor for TruthLens OpenAudit. "
    "Extract the exact integer 2x2 event counts and denominators (exposure arm events a out of n1; control arm events c out of n2; non-events b=n1-a, d=n2-c) "
    "together with reported Fisher/chi2 p-value and Odds Ratio (if shown) as a SINGLE-LINE COMPACT raw JSON object (no newlines, no indentation, no markdown fences, no commentary) with exact keys:\n"
    '  {"task_type":"contingency_2x2_table","exposure_label":str,"control_label":str,"outcome_label":str,"a":int,"n1":int,"c":int,"n2":int,'
    '"b":int,"d":int,"test_kind":one of ["fisher","chi2","unknown"],"stat_value":str|null,"p_operator":one of ["=","<","<=",">",">="],"reported_p":str,'
    '"reported_or":str|null,"or_ci_95":[lo_str,hi_str]|null}\n'
    "Rules:\n"
    '  - Extract exact integer counts a, n1, c, n2, b, d (when only a/n1 and c/n2 are printed, compute exact integer complements b = n1 - a and d = n2 - c).\n'
    '  - Preserve exact reported_p, stat_value, reported_or, and or_ci_95 strings verbatim (normalize Unicode minus to ASCII "-" and scientific notation to fixed-point decimal); NEVER modify inconsistent p-values or ORs.'
)

# 11. Track 11: Table Footnote / Asterisk / Dagger Exemption Binding (`lora-openaudit-table-v1`)
TABLE_FOOTNOTE_V1_SYSTEM_PROMPT = (
    "You are an objective scientific table-footnote binder for TruthLens OpenAudit. "
    "Inspect the Markdown, LaTeX, or HTML table together with all bottom Note:/footnote lines. "
    "Bind ONLY footnote markers (*, †, ‡, §, a, b, 1, etc.) that explicitly disclose one of the 4 mathematical protocol modifiers below to their EXACT marked table cell(s) "
    "and output ONLY a SINGLE-LINE COMPACT raw JSON object (no newlines, no indentation, no markdown fences, no commentary, NO verdict field):\n"
    '  {"task_type":"table_footnote_binding","footnote_bindings":[...]}\n'
    "Supported footnote_kind schemas (each object in footnote_bindings MUST include footnote_kind, target_label, footnote_marker, footnote_text):\n"
    '  1) "avg_at_r": multi-sample benchmark averaging (e.g. avg@64, maj@32, cons@16, 4-run average):\n'
    '     {"footnote_kind":"avg_at_r","target_label":"Model::Benchmark","footnote_marker":str,"footnote_text":str,'
    '"benchmark":str,"single_run_n":int|null,"avg_runs_r":int,"reported_score":str}\n'
    '     (Standard single_run_n when not overridden in table: AIME 2024/2025=30, HumanEval=164, GPQA-Diamond=198, MATH-500=500, SWE-bench Verified=500; else stated N or null.)\n'
    '  2) "evaluable_n_override": footnote discloses modified/evaluable denominator n != header N (mITT, per-protocol, evaluable subset):\n'
    '     {"footnote_kind":"evaluable_n_override","target_label":"Row::Arm","footnote_marker":str,"footnote_text":str,'
    '"header_n":int,"footnote_n":int,"reported_score":str,"ci_low":str|null,"ci_high":str|null}\n'
    '  3) "population_sd_or_sem": footnote specifies population SD (ddof=0 / sigma), SEM (s.e.m.), sample SD, or multi-item scale granularity (items_per_scale, default 1):\n'
    '     {"footnote_kind":"population_sd_or_sem","target_label":"Row::Arm","footnote_marker":str,"footnote_text":str,'
    '"header_n":int,"footnote_n":int|null,"mean":str,"dispersion":str,"dispersion_kind":one of ["POPULATION_SD","SEM","SAMPLE_SD"],"items_per_scale":int}\n'
    '  4) "sem_correlated_errors": footnote discloses correlated residual errors / cov(e_i, e_j) / modification indices in CFA/SEM:\n'
    '     {"footnote_kind":"sem_correlated_errors","target_label":"Construct","footnote_marker":str,"footnote_text":str,'
    '"loadings":[str,...],"reported_cr":str,"reported_ave":str}\n'
    "Strict Hard-Negative, Marker Normalization & Exact-Row Rules:\n"
    '  - NEVER bind pure statistical-significance markers (*p < 0.05, **p < 0.01, ***p < 0.001, Bonferroni-adjusted) as protocol exemptions; if NO qualifying protocol modifier footnote exists, output strictly {"task_type":"table_footnote_binding","footnote_bindings":[]}.\n'
    '  - Bind each qualifying footnote STRICTLY to the exact row/cell carrying that exact marker (NEVER misbind a Row B marker to Row A, and NEVER emit unmarked rows); order multiple bindings top-to-bottom, left-to-right.\n'
    '  - Format target_label cleanly WITHOUT footnote markers or parenthetical sample sizes "(N=...)" (e.g., "ACR50 Response::Upadacitinib 15mg", "Model B::AIME 2025", "Data Privacy Trust").\n'
    '  - Normalize LaTeX/HTML superscript markers to plain symbols (e.g., $^\\dagger$/<sup>†</sup> -> "†", $^\\ddagger$ -> "‡", $^\\S$ -> "§", $^*$ -> "*", $^a$/<sup>a</sup> -> "a").\n'
    '  - Preserve all reported numeric strings verbatim without "%" (keep trailing zeros) and copy footnote_text faithfully from the table note.'
)

TASK_SYSTEM_PROMPTS: dict[str, str] = {
    "stat_slot": SLOT_V4_SYSTEM_PROMPT,
    "stat_slot_v3": SLOT_V3_SYSTEM_PROMPT,
    "clinical_table": CLINICAL_TABLE_V4_SYSTEM_PROMPT,
    "ai_bench_table": AI_BENCH_V4_SYSTEM_PROMPT,
    "sem_measurement_table": SEM_MEASUREMENT_V5_SYSTEM_PROMPT,
    "ancova_rm_prose": ANCOVA_RM_V5_SYSTEM_PROMPT,
    "rng_context_triage": RNG_TRIAGE_V5_SYSTEM_PROMPT,
    "multi_model_table": MULTI_MODEL_V6_SYSTEM_PROMPT,
    "sem_vs_sd_dispersion": SEM_VS_SD_V6_SYSTEM_PROMPT,
    "sem_merged_cfa_table": SEM_MERGED_CFA_V6_SYSTEM_PROMPT,
    "contingency_2x2_table": CONTINGENCY_2X2_V6_SYSTEM_PROMPT,
    "table_footnote_binding": TABLE_FOOTNOTE_V1_SYSTEM_PROMPT,
}

_CLINICAL_HINT_RE = re.compile(
    r"(?:95%\s*ci|placebo|n\s*=\s*\d+|adverse\s+event|baseline\s+characteristic|responder|female|male|ham-d|mmse|phq-9|lvef|hba1c|randomized|intent-to-treat)",
    re.IGNORECASE,
)
_AI_BENCH_HINT_RE = re.compile(
    r"(?:humaneval|gsm8k|math-500|mmlu|gpqa|aime[- ]?2[45]|mbpp|swe-bench|livecodebench|bbh|hellaswag|arc-c|winogrande|kmmlu|haerae|macro\s*avg|avg\.|average|pass@|avg@|maj@|cons@|instruct|chat|coder)",
    re.IGNORECASE,
)
_SEM_HINT_RE = re.compile(
    r"(?:\bave\b|average\s+variance\s+extracted|composite\s+reliability|\bcr\b|factor\s+loading|cronbach|cfa\b|pls-sem|construct|fornell|odds\s+ratio)",
    re.IGNORECASE,
)
_ANCOVA_HINT_RE = re.compile(
    r"(?:\bancova\b|covariate|corrected\s+model|crossover|within-subject|repeated[- ]measures|eta[_ ]?p\^?2|ηp2|η2|partial\s+eta)",
    re.IGNORECASE,
)
_RNG_HINT_RE = re.compile(
    r"(?:set\.seed|geom_jitter|position_jitter|beeswarm|bee[- ]swarm|stripplot|swarmplot|monte\s+carlo|mersenne|prng|random\s+seed|default_rng|rnorm|runif|jitter(?:ed|ing)?)",
    re.IGNORECASE,
)
_MULTI_MODEL_HINT_RE = re.compile(
    r"(?:model\s*1\b.*model\s*2\b|unadjusted.*adjusted|fully\s+adjusted|model\s*3\b)",
    re.IGNORECASE | re.DOTALL,
)
_SEM_VS_SD_HINT_RE = re.compile(
    r"(?:mean\s*(?:±|\+/-)\s*(?:s\.?e\.?m\.?|s\.?d\.?|standard\s+deviation|standard\s+error)|standard\s+error\s+of\s+the\s+mean|\bs\.e\.m\.\b|error\s+bars\s+(?:denote|represent|show)\s+(?:sem|sd|s\.e\.m\.|standard\s+error|standard\s+deviation))",
    re.IGNORECASE,
)
_DISP_LEGEND_RE = re.compile(
    r"(?:standard\s+deviation|\bSD\b|s\.d\.|standard\s+error|\bSEM\b|s\.e\.m\.)",
    re.IGNORECASE,
)
_GROUP_PVAL_COL_RE = re.compile(
    r"(?:two[- ]?tailed\s+p|\bp[- ]?value\b|chi[- ]?square\s*p|fisher(?:'s)?\s*p|\bt\s*\(\s*\d+\s*\)\s*=)",
    re.IGNORECASE,
)
_SEM_MERGED_CFA_HINT_RE = re.compile(
    r"(?:summary\s*\(\s*k\s*=|\(\s*0\.\d{2,4}\s*\)\*{1,3}|\\multirow\{|\bk\s*=\s*\d+,\s*cr\s*=)",
    re.IGNORECASE,
)
_CONTINGENCY_2X2_HINT_RE = re.compile(
    r"(?:fisher(?:'s)?\s+exact|2\s*[×x]\s*2|contingency\s+table|non-events|odds\s+ratio\s*=|yates|pearson\s*(?:χ2|chi2|chi-square))",
    re.IGNORECASE,
)
_PROSE_2X2_RATIO_RE = re.compile(r"\b\d{1,4}\s*/\s*\d{2,5}\b")
_PROSE_2X2_TEST_RE = re.compile(
    r"(?:chi[- ]?square|\bchi2\b|χ2|fisher(?:'s)?|odds\s+ratio|\bvs\.?\b|\bversus\b)",
    re.IGNORECASE,
)
_TABLE_2X2_TEST_COL_RE = re.compile(
    r"(?:chi[- ]?square|\bchi2\b|χ2|fisher(?:'s)?|\bp[- ]?value\b|two[- ]?tailed\s+p)",
    re.IGNORECASE,
)
_REG_COEFF_TABLE_RE = re.compile(
    r"(?:unstandardized\s+b|regression\s+term|\bpredictor\b|\bcoefficient\b).*(?:\bse\b|std\.?\s*error).*(?:\bt\b|t[- ]?stat|\bp\b)",
    re.IGNORECASE | re.DOTALL,
)
_TABLE_FOOTNOTE_HINT_RE = re.compile(
    r"(?:\\begin\{tablenotes\}|\\tablenotes|<tfoot>|<sup>(?:\*\*?|[†‡§a-z0-9])</sup>|\$\^(?:\{\*\*?\}|\\dagger|\\ddagger|\\S|\*|[a-z0-9])\$|"
    r"(?:^|\n)\s*Note[s]?[:.]\s*(?:[*†‡§]|\^?[a-z0-9](?:\s|\)|:|\.)|\\)|"
    r"(?:^|\n)\s*(?:[†‡§]\s*\S|\*\S|\*{2,3}\s*p\s*[<>=≤≥]|\^[a-z0-9]\b))",
)
_TABLE_CELL_MARKER_RE = re.compile(r"(?:[0-9%A-Za-z\)\]]\s*(?:\*+|[†‡§]|\^[a-z0-9])\s*(?:\||$|\\|</td))")
_BARE_STAR_NOTE_LINE_RE = re.compile(r"^\s*\*\s+\S")
_NOTE_PROTOCOL_RE = re.compile(
    r"(?:avg@|maj@|cons@|evaluable|mitt|per-protocol|ddof\s*=\s*0|population\s+(?:sd|standard\s+deviation)|"
    r"correlated\s+(?:residual|error)|cov\s*\(\s*e|items?\s+per\s+scale|\bp\s*[<>=≤≥]\s*0?\.\d)",
    re.IGNORECASE,
)
_TABLE_STRUCTURE_RE = re.compile(r"(?:\\begin\{tabular\}|^\s*\|.+\|.+\||<table\b)", re.MULTILINE | re.IGNORECASE)
_STAT_TRIPLET_RE = re.compile(
    r"(?:t\s*\(\s*\d|f\s*\(\s*\d|\bchi\^?2\b|χ2|r\s*\(\s*\d|\bz\s*=|p\s*[<>=≤≥]\s*(?:0?\.\d|\d+(?:\.\d+)?\s*[×x]\s*10))",
    re.IGNORECASE,
)


def _has_table_footnote_signal(text: str) -> bool:
    if _TABLE_FOOTNOTE_HINT_RE.search(text):
        return True
    # Check post-table lines for bare "* <footnote>" or "Note: <protocol>" paired with cell markers in table
    lines = text.splitlines()
    last_tbl_idx = -1
    table_lines: list[str] = []
    for idx, ln in enumerate(lines):
        if "|" in ln or r"\end{tabular}" in ln or "</table>" in ln.lower():
            last_tbl_idx = idx
            table_lines.append(ln)
    if last_tbl_idx == -1:
        return False
    post_lines = [ln.strip() for ln in lines[last_tbl_idx + 1 :] if ln.strip()]
    if not post_lines:
        return False
    table_body = "\n".join(table_lines)
    has_cell_marker = bool(_TABLE_CELL_MARKER_RE.search(table_body))
    if not has_cell_marker:
        return False
    for pl in post_lines:
        if _BARE_STAR_NOTE_LINE_RE.match(pl):
            return True
        if re.match(r"^(?:Note[s]?[:.]|[a-z0-9][\.\)]\s)", pl, re.IGNORECASE) and _NOTE_PROTOCOL_RE.search(pl):
            return True
    return False


def infer_text_task(text: str) -> str:
    """Deterministically route an input excerpt to one of the 11 OpenAudit extraction tasks."""
    has_table = bool(_TABLE_STRUCTURE_RE.search(text))
    n_lines = len([ln for ln in text.splitlines() if ln.strip()])
    clin_hits = len(_CLINICAL_HINT_RE.findall(text))
    ai_hits = len(_AI_BENCH_HINT_RE.findall(text))
    sem_hits = len(_SEM_HINT_RE.findall(text))
    ancova_hits = len(_ANCOVA_HINT_RE.findall(text))
    rng_hits = len(_RNG_HINT_RE.findall(text))
    stat_hits = len(_STAT_TRIPLET_RE.findall(text))
    has_multi_model = bool(_MULTI_MODEL_HINT_RE.search(text))
    has_two_group_disp_table = (
        has_table
        and (text.count("±") + text.count("+/-")) >= 2
        and bool(_GROUP_PVAL_COL_RE.search(text) or stat_hits >= 1)
        and bool(_DISP_LEGEND_RE.search(text))
    )
    has_sem_vs_sd = bool(_SEM_VS_SD_HINT_RE.search(text)) or has_two_group_disp_table
    has_sem_merged = bool(_SEM_MERGED_CFA_HINT_RE.search(text))
    ratio_count = len(_PROSE_2X2_RATIO_RE.findall(text))
    has_prose_2x2 = (
        not has_table
        and ratio_count >= 2
        and bool(_PROSE_2X2_TEST_RE.search(text))
    )
    has_table_2x2 = (
        has_table
        and ratio_count >= 2
        and bool(_TABLE_2X2_TEST_COL_RE.search(text))
    )
    has_2x2 = bool(_CONTINGENCY_2X2_HINT_RE.search(text)) or has_prose_2x2 or has_table_2x2
    has_reg_coeff_table = has_table and bool(_REG_COEFF_TABLE_RE.search(text))
    has_tbl_fn = has_table and _has_table_footnote_signal(text)

    if has_tbl_fn and not has_multi_model and not has_sem_merged:
        return "table_footnote_binding"

    if rng_hits >= 1 and not has_table and stat_hits == 0:
        return "rng_context_triage"
    if has_table and has_multi_model and "[target" in text.lower():
        return "multi_model_table"
    if has_table and has_2x2 and not has_multi_model:
        return "contingency_2x2_table"
    if has_sem_vs_sd and not has_multi_model and not has_2x2:
        return "sem_vs_sd_dispersion"
    if has_table and n_lines >= 3:
        if sem_hits >= 2 and has_sem_merged:
            return "sem_merged_cfa_table"
        if sem_hits >= 2 and sem_hits >= clin_hits and sem_hits >= ai_hits:
            return "sem_measurement_table"
        if ai_hits >= 2 and ai_hits >= clin_hits:
            return "ai_bench_table"
        if has_reg_coeff_table and not has_multi_model and not has_sem_merged:
            return "sem_measurement_table"
        if clin_hits >= 2 and clin_hits > ai_hits:
            return "clinical_table"
        if clin_hits >= 1 and "95% ci" in text.lower() and ai_hits == 0 and sem_hits == 0:
            return "clinical_table"
        if sem_hits >= 1 and stat_hits == 0:
            return "sem_merged_cfa_table" if has_sem_merged else "sem_measurement_table"
        if ai_hits >= 1 and stat_hits == 0:
            return "ai_bench_table"
        if clin_hits >= 1 and stat_hits == 0:
            return "clinical_table"
    if has_2x2:
        return "contingency_2x2_table"
    if ancova_hits >= 1 and stat_hits >= 1:
        return "ancova_rm_prose"
    if stat_hits >= 1:
        return "stat_slot"
    if rng_hits >= 1:
        return "rng_context_triage"
    if sem_hits >= 2:
        return "sem_merged_cfa_table" if has_sem_merged else "sem_measurement_table"
    if ai_hits >= 2:
        return "ai_bench_table"
    if clin_hits >= 2:
        return "clinical_table"
    return "stat_slot"


def repair_json_brackets(s: str) -> str:
    """Deterministically repair missing left quote on keys (`,key":` -> `,"key":`) and mismatched closing brackets (`...}}` -> `...}]}`)."""
    try:
        json.loads(s)
        return s
    except Exception:  # noqa: BLE001
        pass

    # Repair missing opening quote on JSON property names when closing `":` is intact
    s_work = re.sub(r'([,{]\s*)([A-Za-z_][A-Za-z0-9_]*)"\s*:', r'\1"\2":', s)
    try:
        json.loads(s_work)
        return s_work
    except Exception:  # noqa: BLE001
        pass

    out: list[str] = []
    stack: list[str] = []
    in_string = False
    escape = False
    for ch in s_work:
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
        elif ch in ("{", "["):
            stack.append(ch)
            out.append(ch)
        elif ch == "}":
            if stack and stack[-1] == "{":
                stack.pop()
                out.append(ch)
            elif "{" in stack:
                while stack and stack[-1] == "[":
                    stack.pop()
                    out.append("]")
                if stack and stack[-1] == "{":
                    stack.pop()
                out.append(ch)
            else:
                out.append(ch)
        elif ch == "]":
            if stack and stack[-1] == "[":
                stack.pop()
                out.append(ch)
            elif "[" in stack:
                while stack and stack[-1] == "{":
                    stack.pop()
                    out.append("}")
                if stack and stack[-1] == "[":
                    stack.pop()
                out.append(ch)
            else:
                out.append(ch)
        else:
            out.append(ch)

    while stack:
        opener = stack.pop()
        out.append("}" if opener == "{" else "]")

    repaired = "".join(out)
    try:
        json.loads(repaired)
        return repaired
    except Exception:  # noqa: BLE001
        return s


def strip_json_text(raw: str) -> str:
    """Strip markdown code fences, isolate the outermost JSON object, and apply lossless bracket-stack repair."""
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        cand = s[start : end + 1].strip()
        return repair_json_brackets(cand)
    return repair_json_brackets(s.strip())
