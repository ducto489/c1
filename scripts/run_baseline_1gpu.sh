#!/usr/bin/env bash
set -euo pipefail
"$(dirname "$0")/run_with_uv.sh" scripts/run_baseline_1gpu.py "$@"
