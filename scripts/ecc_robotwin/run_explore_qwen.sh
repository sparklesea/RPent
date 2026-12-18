#!/usr/bin/env bash
# One RoboTwin exploration cell with Qwen3.6-27B (thinking disabled).
set -euo pipefail

source "$(dirname "$(readlink -f "$0")")/episode.sh"
unset RPENT_ESCALATION
qwen_worker
: "${LINGBOT_MODEL_PATH:?}"
memory_args=(--memory-profile local --memory-dir "${MEMORY_DIR:?}")
run_episode --explore --no-auto-merge-memory \
  --explore-sessions "${EXPLORE_SESSIONS:-5}" \
  --explore-attempts-per-session "${EXPLORE_ATTEMPTS:-3}"
