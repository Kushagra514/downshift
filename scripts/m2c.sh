#!/bin/sh
# M2c: distillation on an unlabelled transfer set. Waits until no other heavy job holds the GPU.
set -u
cd "$(dirname "$0")/.."
gpu_free() { [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)" -lt 500 ] 2>/dev/null; }
until ! systemctl --user list-units 'encore*' --state=active --no-legend | grep -q . && gpu_free; do sleep 120; done
echo "$(date '+%F %T') start m2c" >> logs/pipeline.log
if .venv/bin/python scripts/run_transfer.py >> logs/m2c.log 2>&1; then
    echo "$(date '+%F %T') done  m2c" >> logs/pipeline.log
    git add reports/m2c_transfer.json reports/m2c_transfer.md results/preds/S_transfer_* results/preds/teacher15_transfer.npz
    git diff --cached --quiet || { git commit -qm "Add M2c: distillation on an unlabelled CLINC150 transfer set" && git push -q; }
else
    echo "$(date '+%F %T') FAILED m2c (see logs/m2c.log)" >> logs/pipeline.log
fi
