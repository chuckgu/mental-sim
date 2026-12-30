#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x .venv/bin/python ]]; then source .venv/bin/activate; fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mode=${1:-serve}
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
  serve) exec python -m drillbench.studio.serve "$@" ;;
  contact) exec python -m drillbench.studio.contact_bench "$@" ;;
  bench) exec python -m drillbench.studio.bench "$@" ;;
  test) python -m unittest discover -s tests -p "test_studio*.py" -v
        exec python -m scripts.check_studio "$@" ;;
  *) echo 'Usage: scripts/studio.sh [serve [--port 8780] | test | contact | bench]' >&2; exit 2 ;;
esac
