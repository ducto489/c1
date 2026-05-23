#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

"${SCRIPT_DIR}/run_with_uv.sh" scripts/compare_policies.py "$@"
"${SCRIPT_DIR}/run_with_uv.sh" scripts/plot_policy_comparison.py --input results/policy_comparison.csv --output figures/memory_vs_step_time.png
"${SCRIPT_DIR}/run_with_uv.sh" scripts/write_policy_summary.py --input results/policy_comparison.csv --output results/policy_summary.md
