"""Milestone 2b: distil the teacher into MiniLM-L6.

Two distillation settings and a gold-only control, each with 5 seeds, all trained the same way (on
the GPU when there is one), so the comparison is like for like:

* gold     kd_weight=0: cross-entropy on gold labels only (same recipe as M1's B3).
* KD-mix   kd_weight=0.5, T=2: half gold cross-entropy, half KL to the teacher's softened distribution.
* KD-only  kd_weight=1.0, T=2: teacher soft labels only, no gold labels. This is the realistic setting
           when the student's training queries are unlabelled and the teacher labels them.

The teacher soft labels on the training queries are in-sample for the teacher (it was trained on them),
so they are sharper than its held-out predictions. reports/m2_teacher.json records how much.

Writes results/preds/S_{setting}_seed{S}.npz and reports/m2_distill.json.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from downshift import metrics as M
from downshift.data import ROOT, load_splits
from downshift.student import StudentConfig, predict_proba, train_student

PREDS = ROOT / "results" / "preds"
REPORT = ROOT / "reports" / "m2_distill.json"
SETTINGS = {"gold": dict(kd_weight=0.0, temperature=2.0), "kd_mix": dict(kd_weight=0.5, temperature=2.0), "kd_only": dict(kd_weight=1.0, temperature=2.0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="teacher15_seed0")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--suffix", default="", help="appended to setting names, e.g. _xfit for cross-fitted soft labels")
    ap.add_argument("--teacher-test", default=None, help="teacher whose test predictions measure agreement (default: --teacher)")
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    s = load_splits()
    Xtr, ytr = s.arrays("train")
    Xva, yva = s.arrays("val")
    Xte, yte = s.arrays("test")
    soft = np.load(PREDS / f"{args.teacher}_train.npz")["proba"].astype(np.float32)
    soft /= soft.sum(1, keepdims=True)  # float16 rounding
    teacher_test = np.load(PREDS / f"{args.teacher_test or args.teacher}_test.npz")["proba"].astype(np.float32).argmax(1)

    report = json.loads(REPORT.read_text()) if REPORT.exists() else {"teacher": args.teacher, "settings": {}}
    for base_name in args.settings:
        name = base_name + args.suffix
        entry = report["settings"].setdefault(name, {"config": SETTINGS[base_name], "runs": []})
        entry["teacher"] = args.teacher
        runs = entry["runs"]
        done = {r["seed"] for r in runs}
        for seed in args.seeds:
            if seed in done:
                continue
            cfg = StudentConfig(epochs=args.epochs, seed=seed, **SETTINGS[base_name])
            # in kd_only the gold labels are not used for training; pass teacher argmax so the
            # (zero-weighted) CE term is well defined and validation still uses gold for model selection
            y_train = soft.argmax(1) if cfg.kd_weight >= 1.0 else ytr
            t0 = time.time()
            tok, model, info = train_student(Xtr, y_train, Xva, yva, cfg, soft_targets=soft, device=device)
            p = predict_proba(model, tok, Xte, device=device)
            if seed == args.seeds[0]:  # keep one checkpoint per setting for the M4 service
                out = ROOT / "artifacts" / f"student_{name}_seed{seed}"
                model.save_pretrained(out)
                tok.save_pretrained(out)
            np.savez_compressed(PREDS / f"S_{name}_seed{seed}.npz", proba=p.astype(np.float16))
            pred = p.argmax(1)
            correct = (pred == yte).astype(float)
            runs.append({
                "seed": seed, "device": device, **info, "train_sec": time.time() - t0, "epochs_log": cfg.log,
                "test": {"accuracy": M.accuracy(yte, pred), "macro_f1": M.macro_f1(yte, pred), "nll": M.nll(yte, p),
                         "ece": M.ece(yte, p), "aurc": M.aurc(yte, p),
                         "agreement_with_teacher": float(np.mean(pred == teacher_test)),
                         "accuracy_ci95": M.bootstrap_ci(lambda i: correct[i].mean(), len(yte)),
                         **{f"cov_at_risk_{t}": M.coverage_at_risk(yte, p, t) for t in (0.01, 0.02, 0.05)}},
            })
            REPORT.write_text(json.dumps(report, indent=2))
            print(f"{name} seed {seed}: acc {runs[-1]['test']['accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()
