#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export MM_ROOT="$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-$ROOT/.venv/bin/python}"

if [[ ! -x "$PY" ]]; then
  echo "python interpreter not found: $PY" >&2
  exit 1
fi

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  echo "usage: $0 list"
  echo "       $0 new <model> [--dataset NAME]"
  echo "       $0 <model> [build options]"
  echo "       $0 {validate,prepare,bench,train,sample,build} <model> [options]"
  exit 2
fi

case "$1" in
  list|new|validate|prepare|bench|train|sample|build)
    exec "$PY" -m microscopicmodels "$@"
    ;;
  *)
    exec "$PY" -m microscopicmodels build "$@"
    ;;
esac
