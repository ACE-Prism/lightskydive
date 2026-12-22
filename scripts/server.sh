#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cfg=${1:-config/desktop.toml}
if (( $# )); then
  shift
fi
exec uv run --frozen --extra voice --extra rtc lightskydive serve "$cfg" --rtc "$@"
