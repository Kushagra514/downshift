"""Milestone 2b: out-of-fold teacher soft labels for distillation.

M2 distilled from the teacher's predictions on its own training queries, which are nearly one-hot
(train NLL 0.007). Here the training set is split into two stratified folds; a teacher is trained on
each fold and predicts the *other* fold. Every training query thus gets a soft label from a teacher that
never saw it, which is what the student would see on genuinely new traffic.

Caveat: each fold teacher trains on half the data, so it is somewhat weaker than the full teacher.
Its validation accuracy is recorded next to the full teacher's.

Writes results/preds/{tag}_train.npz (out-of-fold), per-fold adapters to artifacts/ and
reports/m2b_crossfit.json. Resumable per fold.
"""

from __future__ import annotations

import argparse
import gc
import json

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from downshift import metrics as M
from downshift.data import ROOT, load_splits
from downshift.teacher import TeacherConfig, predict_proba, train_teacher

PREDS = ROOT / "results" / "preds"
REPORT = ROOT / "reports" / "m2b_crossfit.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="teacher15xfit_seed0")
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    s = load_splits()
    Xtr, ytr = s.arrays("train")
    Xva, yva = s.arrays("val")
    folds = list(StratifiedKFold(n_splits=2, shuffle=True, random_state=args.seed).split(Xtr, ytr))
    report = json.loads(REPORT.read_text()) if REPORT.exists() else {"tag": args.tag, "folds": {}}

    for k, (fit_idx, pred_idx) in enumerate(folds):
        out = PREDS / f"{args.tag}_fold{k}.npz"
        if out.exists():
            continue
        cfg = TeacherConfig(model_id=args.model_id, epochs=args.epochs, seed=args.seed, dtype=args.dtype)
        tok, model, info = train_teacher([Xtr[i] for i in fit_idx], ytr[fit_idx], Xva, yva, cfg, device=device,
                                         ckpt_dir=ROOT / "artifacts" / f"{args.tag}_fold{k}_ckpt")
        model.save_pretrained(ROOT / "artifacts" / f"{args.tag}_fold{k}")
        p = predict_proba(model, tok, [Xtr[i] for i in pred_idx], device=device)
        np.savez_compressed(out, proba=p.astype(np.float16), idx=pred_idx)
        y = ytr[pred_idx]
        report["folds"][str(k)] = {"n_fit": len(fit_idx), "n_pred": len(pred_idx), **info, "epochs_log": cfg.log,
                                   "oof_accuracy": M.accuracy(y, p.argmax(1)), "oof_nll": M.nll(y, p)}
        REPORT.write_text(json.dumps(report, indent=2))
        print(f"fold {k}: oof acc {report['folds'][str(k)]['oof_accuracy']:.4f}", flush=True)
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    soft = np.zeros((len(Xtr), 77), dtype=np.float32)
    for k in range(2):
        f = np.load(PREDS / f"{args.tag}_fold{k}.npz")
        soft[f["idx"]] = f["proba"].astype(np.float32)
    np.savez_compressed(PREDS / f"{args.tag}_train.npz", proba=soft.astype(np.float16))
    report["oof_accuracy"] = M.accuracy(ytr, soft.argmax(1))
    report["oof_nll"] = M.nll(ytr, soft)
    REPORT.write_text(json.dumps(report, indent=2))
    print(f"out-of-fold soft labels: acc {report['oof_accuracy']:.4f}, NLL {report['oof_nll']:.3f}", flush=True)


if __name__ == "__main__":
    main()
