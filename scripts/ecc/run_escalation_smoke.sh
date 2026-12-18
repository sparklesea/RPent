#!/usr/bin/env bash
# Smoke: Qwen-led api planner + GPT escalation + shared perception + arg coercion.
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)"
cd "$ROOT"
mode=${PLANNER_MODE:-escalation}
case "$mode" in gpt|qwen|codex|escalation) ;; *) echo "Unknown PLANNER_MODE $mode" >&2; exit 2 ;; esac
if [ "$mode" != qwen ]; then : "${RPENT_BASE_URL:?}" "${RPENT_API_KEY:?}"; fi
if [ "$mode" = qwen ] || [ "$mode" = escalation ]; then
  : "${INFINI_BASE_URL:?}" "${INFINI_API_KEY:?}"
  export OPENAI_API_KEY="$INFINI_API_KEY"
fi
v1() { local u="${1%/}"; case "$u" in */v1) echo "$u";; *) echo "$u/v1";; esac; }
unset ALL_PROXY all_proxy HTTPS_PROXY https_proxy HTTP_PROXY http_proxy
export PYTHONPATH="$ROOT"
unset RPENT_ESCALATION
if [ "$mode" = escalation ]; then
export RPENT_ESCALATION=1 RPENT_ESCALATION_MODEL=openai:gpt-6-astra \
  RPENT_ESCALATION_BASE_URL="$(v1 "$RPENT_BASE_URL")" RPENT_ESCALATION_KEY_ENV=RPENT_API_KEY \
  RPENT_ESCALATION_REASONING_EFFORT=low RPENT_ESCALATION_CHECKIN=${RPENT_ESCALATION_CHECKIN:-12} RPENT_ESCALATION_MAX_SHARE="${RPENT_ESCALATION_MAX_SHARE:-0.2}"
fi
export RPENT_SHARED_PERCEPTION=auto RPENT_COERCE_TOOL_ARGS=1 PYTHONUNBUFFERED=1
# Host-wide simulator slot on by default (parallel batches time out without it); RPENT_SHARED_SIM=0 turns it off.
export RPENT_SHARED_SIM="${RPENT_SHARED_SIM:-1}"
EXTRA=()
[ -n "${VLA_ENDPOINT:-}" ] && EXTRA+=(--vla-endpoint "$VLA_ENDPOINT")
[ -n "${SAM3_ENDPOINT:-}" ] && EXTRA+=(--sam3-endpoint "$SAM3_ENDPOINT")
[ -n "${OUTPUT_DIR:-}" ] && EXTRA+=(--output-dir "$OUTPUT_DIR")
# PLANNER_MODE=gpt: GPT alone as the api planner (no Qwen, no escalation).
# PLANNER_MODE=qwen: Qwen alone as the api planner (no escalation).
# MEMORY_DIR overrides the local memory corpus (default: official GPT_6_astra_low).
if [ "$mode" = codex ]; then
  # Official LIBERO-PRO backend: Codex SDK + GPT-6 Astra (low), isolated Codex home.
  export CODEX_HOME="${RPENT_CODEX_HOME:-${CODEX_HOME:-$HOME/.codex-rpent}}"
  export CODEX_BASE_URL="${CODEX_BASE_URL_OVERRIDE:-$RPENT_BASE_URL}" CODEX_API_KEY="$RPENT_API_KEY"
  MODEL_ARGS=(--planner codex --model gpt-6-astra --reasoning-effort low)
elif [ "$mode" = gpt ]; then
  export OPENAI_API_KEY="$RPENT_API_KEY"
  MODEL_ARGS=(--planner api --model openai:gpt-6-astra --base-url "$(v1 "${API_BASE_URL_OVERRIDE:-$RPENT_BASE_URL}")" --reasoning-effort low)
else
  MODEL_ARGS=(--planner api --model "${RACE_WORKER_MODEL:-openai-chat:qwen3.6-27b}" --base-url "$(v1 "$INFINI_BASE_URL")" --reasoning-effort none)
fi
exec python3 -m rpent.cli.main "${EXTRA[@]}" --robot libero --suite "${SUITE:-libero_10}" --task "${TASK:-0}" --seed "${SEED:-1}" \
  --cuda-device 0 "${MODEL_ARGS[@]}" --planner-timeout-s 1200 \
  --memory-profile local --memory-dir "${MEMORY_DIR:-$ROOT/memory/libero/GPT_6_astra_low}"
