#!/bin/sh
# After M2b: rerun drift, deployment calibration and the service benchmark with the gold-trained
# student, which cascades better than the distilled ones (lower escalation at the same target).
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
while systemctl --user is-active -q downshift-pipeline || systemctl --user is-active -q downshift-m2b; do sleep 60; done
for s in "drift_gold $PY scripts/run_drift.py --teacher teacher15_seed0 --student S_gold_seed0" \
         "calibrate_gold $PY scripts/calibrate.py --teacher teacher15_seed0 --student S_gold_seed0" \
         "bench_gold $PY scripts/bench_service.py"; do
    name=${s%% *}; cmd=${s#* }
    echo "$(date '+%F %T') start $name" >> logs/pipeline.log
    if sh -c "$cmd" >> "logs/$name.log" 2>&1; then echo "$(date '+%F %T') done  $name" >> logs/pipeline.log
    else echo "$(date '+%F %T') FAILED $name" >> logs/pipeline.log; exit 1; fi
done
git add reports docs results 2>/dev/null
git diff --cached --quiet || { git commit -qm "Add M4 drift and service benchmark with the gold-trained student" && git push -q; }
echo "$(date '+%F %T') m4_gold finished" >> logs/pipeline.log
