#!/bin/sh
# The whole experiment, resumable: every step skips work whose outputs already exist, so after a
# reboot or crash just start this again. Each finished stage's reports are committed and pushed.
#
#   systemd-run --user --unit=downshift-pipeline -E MALLOC_ARENA_MAX=2 -p MemoryHigh=5G -p MemoryMax=6G -p MemorySwapMax=0 \
#     --working-directory="$PWD" scripts/pipeline.sh
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mkdir -p logs

publish() {  # commit generated outputs of a stage, if any changed
    git add reports docs results 2>/dev/null
    git diff --cached --quiet || { git commit -qm "$1" && git push -q; }
}

step() {  # step <name> <command...>; stop the pipeline if a step fails
    name=$1; shift
    echo "$(date '+%F %T') start $name" >> logs/pipeline.log
    if "$@" >> "logs/$name.log" 2>&1; then
        echo "$(date '+%F %T') done  $name" >> logs/pipeline.log
    else
        echo "$(date '+%F %T') FAILED $name (see logs/$name.log)" >> logs/pipeline.log
        exit 1
    fi
}

step m1 $PY scripts/run_baselines.py
step m1_report $PY scripts/report_m1.py
publish "Add M1 baseline results"

# 0.5B teacher (trained first; turned out no better than the student) and the 1.5B teacher used from here on
step teacher05 $PY scripts/run_teacher.py --tag teacher_seed0 --model-id Qwen/Qwen2.5-0.5B --dtype float32
step teacher15 $PY scripts/run_teacher.py --tag teacher15_seed0 --model-id Qwen/Qwen2.5-1.5B --dtype bfloat16
step distill $PY scripts/run_distill.py --teacher teacher15_seed0
step m2_report $PY scripts/report_m2.py
publish "Add M2 teacher and distillation results"

step cascade $PY scripts/run_cascade.py --teacher teacher15_seed0
publish "Add M3 conformal cascade results"

step drift $PY scripts/run_drift.py --teacher teacher15_seed0 --student S_kd_mix_seed0
step calibrate $PY scripts/calibrate.py --teacher teacher15_seed0 --student S_kd_mix_seed0
step bench $PY scripts/bench_service.py
publish "Add M4 drift and service benchmark results"
echo "$(date '+%F %T') pipeline finished" >> logs/pipeline.log
