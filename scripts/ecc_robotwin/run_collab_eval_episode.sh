#!/usr/bin/env bash
# One RoboTwin Qwen+GPT collaborative evaluation with a stage-2 call rule.
set -euo pipefail

source "$(dirname "$(readlink -f "$0")")/episode.sh"
: "${QWEN_MEMORY_DIR:?}" "${GPT_MEMORY_FILE:?}"
memory_args=(--memory-profile local --memory-dir "$QWEN_MEMORY_DIR")
escalation
export RPENT_CLOUD_CORRECTIONS="$GPT_MEMORY_FILE"
: "${RPENT_ESCALATION_PLAN:?}" "${RPENT_ESCALATION_CHECKIN:?}" "${RPENT_ESCALATION_ERRORS:?}"
robot="${RACE_ROBOT:-robotwin}"
run_episode
