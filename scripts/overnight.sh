#!/bin/sh
# Chain after the teacher service: distillation (2 settings x 5 seeds), then the cascade experiment.
set -e
cd "$(dirname "$0")/.."
while systemctl --user is-active -q downshift-m1 || systemctl --user is-active -q downshift-teacher; do sleep 60; done
test -f results/preds/teacher_seed0_train.npz || { echo "teacher predictions missing; stopping"; exit 1; }
.venv/bin/python scripts/run_distill.py > logs/distill_run.log 2>&1
.venv/bin/python scripts/run_cascade.py > logs/cascade_run.log 2>&1
echo "pipeline done $(date)"
