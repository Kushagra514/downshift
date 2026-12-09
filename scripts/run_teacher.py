"""Milestone 2a: fine-tune the Qwen2.5 teacher with LoRA and cache its predictions.

Writes, per seed: results/preds/teacher_seed{S}_{train,val,test}.npz (float16 probabilities),
the LoRA adapter to artifacts/teacher_seed{S}/ (not committed), and reports/m2_teacher.json.

Train-set predictions are the soft labels for distillation. They are *in-sample* for the teacher, so
they are more confident than its test predictions; the report records how much (train vs test NLL).

Usage: python scripts/run_teacher.py --seeds 0 [--epochs 3] [--threads 12]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from downshift import metrics as M
from downshift.cost import latency_ms, transformer_flops
from downshift.data import ROOT, load_splits
from downshift.teacher import TeacherConfig, predict_proba, train_teacher

REPORT = ROOT / "reports" / "m2_teacher.json"
PREDS = ROOT / "results" / "preds"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--model-id", default=TeacherConfig.model_id)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    s = load_splits()
    X = {k: s.arrays(k) for k in ("train", "val", "test")}
    report = json.loads(REPORT.read_text()) if REPORT.exists() else {"runs": {}}
    PREDS.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        cfg = TeacherConfig(model_id=args.model_id, epochs=args.epochs, seed=seed)
        t0 = time.time()
        if (PREDS / f"teacher_seed{seed}_test.npz").exists() and f"seed{seed}" in report["runs"]:
            print(f"seed {seed} already done", flush=True)
            continue
        tok, model, info = train_teacher(*X["train"], *X["val"], cfg, device=device,
                                         ckpt_dir=ROOT / "artifacts" / f"teacher_seed{seed}_ckpt")
        train_s = time.time() - t0
        model.save_pretrained(ROOT / "artifacts" / f"teacher_seed{seed}")

        run = {"model_id": cfg.model_id, "device": device, "threads": args.threads, **info,
               "train_sec": train_s, "epochs_log": cfg.log,
               "config": {k: v for k, v in vars(cfg).items() if k not in ("log",)}}
        for split, (texts, y) in X.items():
            p = predict_proba(model, tok, texts, device=device)
            np.savez_compressed(PREDS / f"teacher_seed{seed}_{split}.npz", proba=p.astype(np.float16))
            pred = p.argmax(1)
            run[split] = {"accuracy": M.accuracy(y, pred), "macro_f1": M.macro_f1(y, pred),
                          "nll": M.nll(y, p), "ece": M.ece(y, p), "aurc": M.aurc(y, p)}
            if split == "test":
                correct = (pred == y).astype(float)
                run[split]["accuracy_ci95"] = M.bootstrap_ci(lambda i: correct[i].mean(), len(y))
                for t in (0.01, 0.02, 0.05):
                    run[split][f"cov_at_risk_{t}"] = M.coverage_at_risk(y, p, t)
        model.to("cpu")
        run["latency"] = latency_ms(lambda t: predict_proba(model, tok, t), X["test"][0], n=200)
        run["params"] = int(sum(q.numel() for q in model.parameters()))
        run["flops_per_query"] = transformer_flops(model, tok, X["test"][0])
        report["runs"][f"seed{seed}"] = run
        REPORT.write_text(json.dumps(report, indent=2))
        print(f"seed {seed}: test acc {run['test']['accuracy']:.4f}  train {train_s / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
