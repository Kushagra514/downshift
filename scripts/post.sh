#!/bin/sh
# Runs after scripts/overnight.sh: M1 report, drift experiment, deployment calibration, service benchmark.
cd "$(dirname "$0")/.."
while systemctl --user is-active -q downshift-chain; do sleep 60; done
.venv/bin/python scripts/report_m1.py > logs/post.log 2>&1
.venv/bin/python scripts/run_drift.py >> logs/post.log 2>&1
.venv/bin/python scripts/calibrate.py >> logs/post.log 2>&1
.venv/bin/python scripts/bench_service.py >> logs/post.log 2>&1
echo "post done $(date)" >> logs/post.log
