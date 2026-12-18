#!/usr/bin/env bash
# One RoboTwin GPT-plan / Qwen-execute episode with a timed midpoint replan.
set -euo pipefail

source "$(dirname "$(readlink -f "$0")")/episode.sh"
: "${QWEN_MEMORY_DIR:?}" "${GPT_MEMORY_FILE:?}"
memory_args=(--memory-profile local --memory-dir "$QWEN_MEMORY_DIR")
escalation
export RPENT_CLOUD_CORRECTIONS="$GPT_MEMORY_FILE"
python_launcher rpent_plan_timed.py
export RPENT_ESCALATION_PLAN=1
export RPENT_ESCALATION_CHECKIN=1000000000
export RPENT_ESCALATION_ERRORS=1000000000
export RPENT_PLAN_TIMED=1
export RPENT_PLAN_TIME_REPLAN_S="${RPENT_PLAN_TIME_REPLAN_S:-600}"
run_episode
