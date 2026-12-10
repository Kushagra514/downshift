#!/bin/sh
# Two more Qwen2.5-1.5B teacher seeds (after M2c), so the teacher's accuracy has a seed spread too.
set -u
cd "$(dirname "$0")/.."
gpu_free() { [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)" -lt 500 ] 2>/dev/null; }
until ! systemctl --user is-active -q downshift-m2c && ! systemctl --user list-units 'encore*' --state=active --no-legend | grep -q . && gpu_free; do sleep 120; done
for s in 1 2; do
    echo "$(date '+%F %T') start teacher15_seed$s" >> logs/pipeline.log
    if .venv/bin/python scripts/run_teacher.py --tag teacher15_seed$s --seed $s --model-id Qwen/Qwen2.5-1.5B --dtype bfloat16 >> logs/teacher15_seed$s.log 2>&1; then
        echo "$(date '+%F %T') done  teacher15_seed$s" >> logs/pipeline.log
    else echo "$(date '+%F %T') FAILED teacher15_seed$s" >> logs/pipeline.log; exit 1; fi
done
.venv/bin/python scripts/report_m2.py >> logs/m2_report.log 2>&1
git add reports/m2_teacher.json reports/m2_distillation.md results/preds/teacher15_seed1_* results/preds/teacher15_seed2_*
git diff --cached --quiet || { git commit -qm "Add Qwen2.5-1.5B teacher seeds 1 and 2" && git push -q; }
echo "$(date '+%F %T') teacher seeds finished" >> logs/pipeline.log
