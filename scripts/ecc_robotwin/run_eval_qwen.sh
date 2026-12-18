#!/usr/bin/env bash
# One RoboTwin evaluation cell with Qwen (thinking disabled).
set -euo pipefail

source "$(dirname "$(readlink -f "$0")")/episode.sh"
unset RPENT_ESCALATION
qwen_worker
case "${RACE_MEMORY_PROFILE:-local}" in
  local) memory_args=(--memory-profile local --memory-dir "${MEMORY_DIR:?}") ;;
  hf) memory_args=(--memory-profile hf) ;;
  *) echo "Expected local or hf memory" >&2; exit 2 ;;
esac
run_episode
