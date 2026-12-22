#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for arg in "$@"; do
    case "$arg" in
        --transport|--transport=*) exec uv run --frozen --extra mac --extra rtc --extra voice lightskydive mac "$@" ;;
    esac
done
exec uv run --frozen --extra mac --extra rtc --extra voice lightskydive mac --transport rtc "$@"
