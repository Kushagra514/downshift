#!/bin/sh
# M2b, after the main pipeline: cross-fitted teacher -> distillation from out-of-fold soft labels ->
# refreshed M2 report and M3 cascade (which then includes the new students). Resumable like pipeline.sh.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
while systemctl --user is-active -q downshift-pipeline; do sleep 60; done
publish() { git add reports docs results 2>/dev/null; git diff --cached --quiet || { git commit -qm "$1" && git push -q; }; }
step() {
    name=$1; shift
    echo "$(date '+%F %T') start $name" >> logs/pipeline.log
    if "$@" >> "logs/$name.log" 2>&1; then echo "$(date '+%F %T') done  $name" >> logs/pipeline.log
    else echo "$(date '+%F %T') FAILED $name (see logs/$name.log)" >> logs/pipeline.log; exit 1; fi
}
step crossfit $PY scripts/run_crossfit.py
step distill_xfit $PY scripts/run_distill.py --teacher teacher15xfit_seed0 --teacher-test teacher15_seed0 --settings kd_mix kd_only --suffix _xfit
step m2_report_b $PY scripts/report_m2.py
step cascade_b $PY scripts/run_cascade.py --teacher teacher15_seed0
publish "Add M2b cross-fitted distillation results and refreshed M3 cascade"
echo "$(date '+%F %T') m2b finished" >> logs/pipeline.log
