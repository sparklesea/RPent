#!/usr/bin/env bash
# One episode with the task's ECC call rule (RULES_DIR/<suite>_t<task>.json from run_ecc_stage2.py):
# api Qwen worker + GPT escalation configured by the rule's GPT plan / K / N.
set -euo pipefail
: "${RULES_DIR:?}" "${SUITE:?}" "${TASK:?}"
params="$(python3 "$(dirname "$0")/rule.py")"
read -r RPENT_ESCALATION_PLAN RPENT_ESCALATION_CHECKIN RPENT_ESCALATION_ERRORS model <<< "$params"
export RPENT_ESCALATION_PLAN RPENT_ESCALATION_CHECKIN RPENT_ESCALATION_ERRORS
export RACE_WORKER_MODEL="${RACE_WORKER_MODEL:-$model}"
# CORR_DIR: per-task cloud correction memory (ECC stage 3), appended to GPT senior notes.
[ -n "${CORR_DIR:-}" ] && export RPENT_CLOUD_CORRECTIONS="$CORR_DIR/${SUITE#libero_}_t${TASK}.md"
unset PLANNER_MODE
exec "$(dirname "$0")/run_escalation_smoke.sh"
