#!/usr/bin/env bash
set -euo pipefail
export RACE_WORKER_MODEL=openai-chat:qwen3.8-27b RACE_MEMORY_PROFILE=hf
exec "$(dirname "$0")/run_eval_qwen.sh" "$@"
