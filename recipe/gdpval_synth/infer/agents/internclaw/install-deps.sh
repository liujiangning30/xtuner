#!/bin/bash
# gdpval_synth agent install-deps — install data analysis packages + deploy skills
set -euo pipefail

# ── tmux check (TerminalExecute requires tmux on PATH) ──
# if ! command -v tmux >/dev/null 2>&1; then
#     apt-get update -qq && apt-get install -y --no-install-recommends tmux >/dev/null 2>&1 || true
#     echo "[internclaw] tmux installed"
# fi

# ── 依赖安装 ──
# pip install -q openpyxl pandas python-docx pdfplumber python-pptx 2>/dev/null || true
# echo "[internclaw] install-deps: ok (openpyxl, pandas, python-docx, pdfplumber, python-pptx)"

# Skills already live at ${TASK_WORKSPACE}/agent/internclaw/skills/ thanks to
# UploadChosenAgent in the infer pre-hooks — system prompt references that
# path directly, no extra deployment step required.
