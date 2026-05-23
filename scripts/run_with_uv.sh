#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="$1"
shift

VENV_PYTHON="${VENV_PYTHON:-.venv/bin/python}"
if [[ -x "${VENV_PYTHON}" ]]; then
  PYTHONPATH_VALUE="src"
  if [[ -n "${PYTHONPATH:-}" ]]; then
    PYTHONPATH_VALUE="${PYTHONPATH_VALUE}:${PYTHONPATH}"
  fi

  PYTHONPATH="${PYTHONPATH_VALUE}" \
  MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}" \
  "${VENV_PYTHON}" "${SCRIPT_PATH}" "$@"
  exit 0
fi

SITE_PACKAGES="$(/usr/bin/python3 -c 'import site; print(site.getusersitepackages())')"
PYTHONPATH_VALUE="src:${SITE_PACKAGES}"
if [[ -n "${PYTHONPATH:-}" ]]; then
  PYTHONPATH_VALUE="${PYTHONPATH_VALUE}:${PYTHONPATH}"
fi

UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}" \
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}" \
uv run --no-project env \
  PYTHONPATH="${PYTHONPATH_VALUE}" \
  MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}" \
  /usr/bin/python3 "${SCRIPT_PATH}" "$@"
