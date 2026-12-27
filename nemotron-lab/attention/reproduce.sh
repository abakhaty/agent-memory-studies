#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -e activations || -e adapter.gguf ]]; then
 echo 'Start in a clean checkout to avoid stale activations or overwriting an adapter.' >&2
 exit 1
fi
bash setup.sh
source .venv/bin/activate
python -m pip install gguf==0.19.0
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python data.py
sha256sum -c splits.sha256
python calculator.py
python weights.py
THREADS=6 python features.py
python fit.py
THREADS=8 python verify.py
THREADS=8 python benchmark.py base
THREADS=8 python benchmark.py tuned
python score.py
THREADS=8 python longer.py base
THREADS=8 python longer.py tuned
python long_report.py
