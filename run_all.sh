#!/usr/bin/env bash
# Reproduce every number and figure in README.md (GPU recommended; ~1.5 h on an RTX 2080).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
python p1_windkessel.py                                   | tee logs/p1.log
python p2_arterial_1d.py --noise 0.02 0.05 0.10 0.20 --adam 15000 | tee logs/p2.log
python p3_cardiac_eikonal.py                              | tee logs/p3.log
PYTHONIOENCODING=utf-8 python make_tables.py > results/tables.md
