#!/bin/bash
set -uo pipefail
: "${TASK_WORKSPACE:?TASK_WORKSPACE not set}"
: "${TASK_JUDGER_DIR:?TASK_JUDGER_DIR not set}"

WRAPPER_DIR="$(dirname "$0")"

# In-sandbox judger log dir — pulled back to host by the post-stage
# DownloadHook([ws]) so logs are kept even when the post-hook on the
# host side fails to read ctx["result"] (e.g. sandbox died mid-stage).
JUDGER_LOG_DIR="${TASK_WORKSPACE}/_judger_logs"
mkdir -p "$JUDGER_LOG_DIR"
JUDGER_NAME="${JUDGER_NAME:-combined_judger}"
STDOUT_LOG="${JUDGER_LOG_DIR}/${JUDGER_NAME}.stdout.log"
STDERR_LOG="${JUDGER_LOG_DIR}/${JUDGER_NAME}.stderr.log"
RC_LOG="${JUDGER_LOG_DIR}/${JUDGER_NAME}.rc.log"

# Ensure dependencies (python_test scripts may use any of these).
# Send pip output to stderr so it does not contaminate the JudgerResult
# JSON that lives on stdout (parsed by ParseJudgerStdout).
pip install -q --break-system-packages openpyxl python-docx pdfplumber python-pptx PyMuPDF >&2

# Run the judger.  Tee stdout and stderr separately so we keep them on
# the live channels (consumed by ParseJudgerStdout / shown in error logs)
# *and* persist them in-sandbox.  ${PIPESTATUS[0]} preserves the python
# return code despite the tee pipeline.
python3 "$WRAPPER_DIR/combined_judge.py" \
    > >(tee "$STDOUT_LOG") \
    2> >(tee "$STDERR_LOG" >&2)
rc=${PIPESTATUS[0]}
echo "return_code=${rc}" > "$RC_LOG"
exit "$rc"