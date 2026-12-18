#!/usr/bin/env bash
set -euo pipefail
export RACE_ROBOT=robotwin_compact
exec "$(dirname "$0")/run_collab_eval_episode.sh" "$@"
