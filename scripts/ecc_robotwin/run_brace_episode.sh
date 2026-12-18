#!/usr/bin/env bash
# One RoboTwin episode with BRACE-style event-triggered GPT replanning.
set -euo pipefail

source "$(dirname "$(readlink -f "$0")")/episode.sh"
: "${QWEN_MEMORY_DIR:?}" "${GPT_MEMORY_FILE:?}"
memory_args=(--memory-profile local --memory-dir "$QWEN_MEMORY_DIR")
escalation
export RPENT_CLOUD_CORRECTIONS="$GPT_MEMORY_FILE"
python_launcher rpent_brace.py
export RPENT_BRACE=1
export RPENT_BRACE_CHECKIN="${RPENT_BRACE_CHECKIN:-8}"
export RPENT_BRACE_ERRORS="${RPENT_BRACE_ERRORS:-4}"
export RPENT_BRACE_STALL_WINDOW="${RPENT_BRACE_STALL_WINDOW:-4}"
export RPENT_BRACE_STALL_SPAN_M="${RPENT_BRACE_STALL_SPAN_M:-0.01}"
export RPENT_BRACE_MAX_VETOES="${RPENT_BRACE_MAX_VETOES:-1}"
run_episode
