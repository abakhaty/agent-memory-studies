#!/bin/bash
set -euo pipefail
export THREADS=8
python audit.py
python collect.py
python validate_runtime.py >isolation.txt
python train.py
python generate_eval.py
python report.py
python full_eval.py
python extended_report.py
