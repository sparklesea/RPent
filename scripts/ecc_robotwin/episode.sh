# Shared setup for RoboTwin episode launchers. Source from a run_*.sh script.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
: "${TASK_NAME:?}" "${SEED:?}" "${OUTPUT_DIR:?}" "${GPU:?}" "${ROBOTWIN_ASSETS_PATH:?}"

unset ALL_PROXY all_proxy HTTPS_PROXY https_proxy HTTP_PROXY http_proxy
export PYTHONPATH="$ROOT" PYDANTIC_AI_NO_BANNER=1
export CELL_TIMEOUT_S="${SESSION_TIMEOUT_S:-1200}"
export RPENT_TOOL_TIMEOUT_S="${TOOL_TIMEOUT_S:-1200}"
robot=robotwin
command_args=()

v1() {
  local url="${1%/}"
  case "$url" in
    */v1) printf '%s' "$url" ;;
    *) printf '%s/v1' "$url" ;;
  esac
}

qwen_worker() {
  : "${INFINI_API_KEY:?}" "${INFINI_BASE_URL:?}"
  export OPENAI_API_KEY="$INFINI_API_KEY"
  model="${RACE_WORKER_MODEL:-openai-chat:qwen3.6-27b}"
  url="$(v1 "$INFINI_BASE_URL")"
  effort=none
}

collaboration() {
  qwen_worker
  : "${RPENT_API_KEY:?}" "${RPENT_BASE_URL:?}"
  export PYTHONUNBUFFERED=1 RPENT_COERCE_TOOL_ARGS=1
}

escalation() {
  collaboration
  export RPENT_ESCALATION=1
  export RPENT_ESCALATION_MODEL=openai:gpt-6-astra
  export RPENT_ESCALATION_BASE_URL="$(v1 "$RPENT_BASE_URL")"
  export RPENT_ESCALATION_KEY_ENV=RPENT_API_KEY
  export RPENT_ESCALATION_REASONING_EFFORT=high
  export RPENT_ESCALATION_MAX_SHARE="${RPENT_ESCALATION_MAX_SHARE:-0.2}"
}

python_launcher() {
  PYTHON_BIN="${RPENT_PYTHON:-$ROOT/.runtime/venv/bin/python}"
  if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="$(command -v python3 || true)"
  fi
  if [ -z "$PYTHON_BIN" ] || [ ! -x "$PYTHON_BIN" ]; then
    echo "python interpreter not found; set RPENT_PYTHON" >&2
    exit 1
  fi
  command_args=("$PYTHON_BIN" "$HERE/$1")
  model=openai-chat:qwen3.8-27b
  export RPENT_ESCALATION_MAX_SHARE=1
}

run_episode() {
  if [ -z "${command_args[0]:-}" ]; then
    RPENT_BIN="${RPENT_BIN:-$(command -v rpent || true)}"
    if [ -z "$RPENT_BIN" ] && [ -x "$ROOT/.runtime/venv/bin/rpent" ]; then
      RPENT_BIN="$ROOT/.runtime/venv/bin/rpent"
    fi
    : "${RPENT_BIN:?rpent entrypoint not found; set RPENT_BIN or activate an environment}"
    command_args=("$RPENT_BIN")
  fi
  if [ -n "${VLA_ENDPOINT:-}" ]; then
    VLA_ARGS=(
  \
    --vla-endpoint "$VLA_ENDPOINT"
  \
    --env-cuda-device "$GPU"
    )
  else
    : "${LINGBOT_MODEL_PATH:?}"
    VLA_ARGS=(
  \
    --vla-model-path "$LINGBOT_MODEL_PATH"
  \
    --cuda-device "$GPU"
    )
  fi

  mkdir -p "$OUTPUT_DIR"
  exec "${command_args[@]}" \
    --robot "$robot" --task-name "$TASK_NAME" --task-config demo_randomized --seed "$SEED" \
    --planner api --model "$model" --base-url "$url" --reasoning-effort "$effort" \
    "${memory_args[@]}" --planner-timeout-s "$CELL_TIMEOUT_S" \
    --max-turns "${MAX_TURNS:-100}" --max-episode-steps "${MAX_EPISODE_STEPS:-10000}" \
    --robotwin-assets-path "$ROBOTWIN_ASSETS_PATH" "${VLA_ARGS[@]}" "$@" \
    --output-dir "$OUTPUT_DIR" --verbose
}
