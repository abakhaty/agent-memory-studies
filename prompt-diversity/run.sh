#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE
export WORKERS="${WORKERS:-3}"
sha256sum -c protocol.sha256
case "${1:-verify}" in
verify)
    python3 verify_tables.py
    exit 0
    ;;
native)
    bash setup.sh
    THREADS="${THREADS:-8}" python3 -u extract.py
    python3 -u fit.py
    THREADS=3 python3 -u native.py
    ;;
replay)
    python3 -u fit.py
    ;;
score)
    ;;
*)
    echo "Use verify, native, replay or score" >&2
    exit 1
    ;;
esac
python3 -u score.py
python3 analyze.py
python3 verify_tables.py
python3 audit.py
python3 -u repeat.py --fit
python3 repeat.py
