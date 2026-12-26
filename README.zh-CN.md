<!--
SPDX-FileCopyrightText: 2026 Ziqi Xiao (@Ziqi)
SPDX-License-Identifier: MIT
-->
# `openaudit-local` (`v0.5.1`) — `truthlens-openaudit` 离线命令行协同终端

> **[English](README.md)** | **简体中文**

[`truthlens-openaudit`](https://github.com/Ziqi/truthlens-openaudit)（`v0.5.0`，`Python >= 3.10` 纯标准库实现，`dependencies = []`）的独立离线命令行协同工具包。

## 架构契约

1. **结构化槽位提取（`0%` 模型裁决权）**：可选的 Apple Silicon **`2 × 71 MB` MLX LoRA** 适配器（基于 `mlx-community/gemma-4-26b-a4b-it-4bit` 的核心 10 轨统计与表格提取权重 [`sinoziqi/lora-openaudit-slot-v6`](https://huggingface.co/sinoziqi/lora-openaudit-slot-v6)，以及第 11 轨跨行脚注绑定权重 [`sinoziqi/lora-openaudit-table-v1`](https://huggingface.co/sinoziqi/lora-openaudit-table-v1)）仅执行结构化 JSON 槽位提取。模型输出的任何 `verdict` 字段均会被剥离，且提取的不等号方向与脚注修饰符必须在原文跨度中精确锚定后方可进入算术核验。
2. **50 位精度闭区间符号核验（`100%` 确定性算术）**：所有粒度边界、双舍入规则（`ROUND_HALF_UP` 与 `ROUND_HALF_EVEN`）、双分母约定（`N-1` 与 `N`）、多轮采样 `avg@R` 及 `SEM` 闭区间可行域均由 `truthlens-openaudit` 在 50 位十进制精度下执行确定性计算，仅输出算术与结构不一致性结论。
3. **纯离线终端 CLI**：不包含任何 Web 服务端、浏览器上传入口或外部 API 调用。在未安装 Apple Silicon MLX 权重的环境中，`openaudit-local` 直接调用纯标准库确定性核验引擎运行。

## 快速开始

```bash
# 1. 运行内置单元测试与净室自检
python3 -m openaudit_local.cli self-test

# 2. 通过确定性闭区间求解器复现验证 PUBLIC-REPRO-30 全部 30 组基准项
python3 -m openaudit_local.cli repro-bench

# 3. 检查本地运行环境与可选 2 x 71 MB MLX LoRA 适配器就绪状态（0 GPU 占用）
python3 -m openaudit_local.cli doctor
python3 -m openaudit_local.mlx_bridge_cli --probe

# 4. 离线核验本地 Markdown、LaTeX、HTML、.xlsx、.pzfx 或 .pdf 稿件
python3 -m openaudit_local.cli audit path/to/manuscript.tex --md-out report.md --json-out report.json
```

## 目录结构

- `openaudit_local/cli.py`：`openaudit-local` 命令行入口（`doctor`、`audit`、`repro-bench`、`self-test`）。
- `openaudit_local/mlx_bridge_cli.py` 与 `openaudit_slot_contracts.py`：无硬编码路径的 Apple Silicon MLX 推理桥接层（支持 `--probe`、`--route-only`、单条核验及单次驻留 JSONL 批处理），按优先级从 `OPENAUDIT_*` 环境变量、`~/.cache/openaudit-local/` 或本地 Hugging Face Hub 缓存解析权重。
- `model_cards/` 与 `hf_configs/`：**`2 × 71 MB` MLX LoRA** 适配器（`lora-openaudit-slot-v6`，`SHA-256: 84e97630...`；`lora-openaudit-table-v1`，`SHA-256: b702fee8...`）的模型卡与无路径 `adapter_config.json` 清单。
- `benchmarks/public_repro_30.jsonl`：覆盖全部 11 轨的 **30 题公开可复现与校准基准集（`PUBLIC-REPRO-30`）**（与独立盲测集保持 `max_10gram = 0.0` 零重叠）。

## 归档 DOI 与许可证

- **预印本与配套记录（CERN Zenodo DOI）**：[`10.5281/zenodo.25324274`](https://doi.org/10.5281/zenodo.25324274)
- **作者**：Ziqi Xiao（ORCID: [`0009-0009-8338-0363`](https://orcid.org/0009-0009-8338-0363)，`xiaoziqi@gmail.com`）
- **许可证**：MIT License（`SPDX-License-Identifier: MIT`）—— 详见 [`LICENSE`](LICENSE)。
