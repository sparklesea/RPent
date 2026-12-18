#!/usr/bin/env bash
# One RoboTwin ECC stage-2 episode: Qwen worker + GPT-6 senior escalation.
set -euo pipefail

source "$(dirname "$(readlink -f "$0")")/episode.sh"
escalation
memory_args=(--memory-profile local --memory-dir "${MEMORY_DIR:?}")
export RPENT_ESCALATION_CHECKIN="${RPENT_ESCALATION_CHECKIN:-12}"
export RPENT_ESCALATION_ERRORS="${RPENT_ESCALATION_ERRORS:-4}"
export RPENT_ESCALATION_PLAN="${RPENT_ESCALATION_PLAN:-1}"
run_episode
