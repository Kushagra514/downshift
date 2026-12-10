#!/bin/sh
# M2d: paraphrase Banking77 training queries, then distil on them (one heavy GPU job at a time).
set -u
cd "$(dirname "$0")/.."
export HF_HOME=/mnt/models/huggingface
echo "$(date '+%F %T') start m2d" >> logs/pipeline.log
if .venv/bin/python scripts/paraphrase.py >> logs/m2d.log 2>&1 && .venv/bin/python scripts/run_transfer.py --source para >> logs/m2d.log 2>&1; then
    echo "$(date '+%F %T') done  m2d" >> logs/pipeline.log
    git add scripts/paraphrase.py reports/m2d_paraphrase.json reports/m2d_paraphrase.md results/preds/S_para_* results/preds/teacher15_para.npz data/processed/paraphrases.parquet
    git diff --cached --quiet || { git commit -qm "Add M2d: distillation on paraphrases of Banking77 training queries" && git push -q; }
else
    echo "$(date '+%F %T') FAILED m2d (see logs/m2d.log)" >> logs/pipeline.log
fi
