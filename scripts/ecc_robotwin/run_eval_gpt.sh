#!/usr/bin/env bash
# One RoboTwin evaluation cell with GPT-6 Astra using its own memory snapshot.
set -euo pipefail

source "$(dirname "$(readlink -f "$0")")/episode.sh"
unset RPENT_ESCALATION
: "${RPENT_API_KEY:?}" "${RPENT_BASE_URL:?}"
export OPENAI_API_KEY="$RPENT_API_KEY"
model=openai:gpt-6-astra
url="$(v1 "$RPENT_BASE_URL")"
effort=high
memory_args=(--memory-profile hf)
run_episode
