#!/usr/bin/env bash
set -euo pipefail
export RACE_WORKER_MODEL=openai-chat:qwen3.8-27b
exec "$(dirname "$0")/run_ecc_stage2_episode.sh" "$@"
