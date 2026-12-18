#!/usr/bin/env bash
# One RoboTwin episode where Qwen routes each turn to Qwen or GPT.
set -euo pipefail

source "$(dirname "$(readlink -f "$0")")/episode.sh"
: "${QWEN_MEMORY_DIR:?}" "${GPT_MEMORY_FILE:?}"
memory_args=(--memory-profile local --memory-dir "$QWEN_MEMORY_DIR")
collaboration
export RPENT_CANDIDATE_SELECTION=0
export RPENT_ESCALATION=0
export RPENT_QWEN_ROUTER=1
export RPENT_QWEN_ROUTER_TEMPERATURE="${RPENT_QWEN_ROUTER_TEMPERATURE:-0}"
export RPENT_QWEN_ROUTER_GPT_MODEL="${RPENT_QWEN_ROUTER_GPT_MODEL:-openai:gpt-6-astra}"
export RPENT_QWEN_ROUTER_GPT_BASE_URL="${RPENT_QWEN_ROUTER_GPT_BASE_URL:-$(v1 "$RPENT_BASE_URL")}"
export RPENT_QWEN_ROUTER_GPT_KEY_ENV=RPENT_API_KEY
export RPENT_QWEN_ROUTER_GPT_REASONING_EFFORT="${RPENT_QWEN_ROUTER_GPT_REASONING_EFFORT:-high}"
export RPENT_QWEN_ROUTER_GPT_MEMORY="$GPT_MEMORY_FILE"
run_episode
