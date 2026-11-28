#!/usr/bin/env bash
# One-command stage demo for the finalist pitch. Options go to scripts/stage.py:
#   ./scripts/stage.sh                  each step waits for Enter / Space / Right / Page Down
#   ./scripts/stage.sh --auto --delay 6 timed mode
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run python scripts/stage.py "$@"
