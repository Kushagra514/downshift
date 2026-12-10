"""Milestone 2a: fine-tune a Qwen2.5 teacher with LoRA and cache its predictions.

Writes, per run tag: results/preds/{tag}_{train,val,test}.npz (float16 probabilities), the LoRA
adapter to artifacts/{tag}/ (not committed) and an entry in reports/m2_teacher.json.

Resumable: training restarts from the last finished epoch (artifacts/{tag}_ckpt), and a run whose
adapter and predictions already exist is only re-measured.

Train-set predictions are the soft labels for distillation. They are *in-sample* for the teacher, so
they are more confident than its test predictions; the report records how much (train vs test NLL).

Cost is measured twice: batch-1 latency on the GPU (if present) and on one CPU thread. The CPU copy
is loaded fresh, because the GPU model may run with CUDA-only fused kernels.

Usage: python scripts/run_teacher.py --tag teacher15_seed0 --model-id Qwen/Qwen2.5-1.5B --dtype bfloat16
"""

from __future__ import annotations

import argparse
import gc
import json
import time

import numpy as np
import torch

from downshift import metrics as M
from downshift.cost import latency_ms, transformer_flops
from downshift.data import ROOT, load_splits
from downshift.teacher import TeacherConfig, load_trained_teacher, predict_proba, train_teacher

REPORT = ROOT / "reports" / "m2_teacher.json"
PREDS = ROOT / "results" / "preds"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="teacher_seed0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--model-id", default=TeacherConfig.model_id)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--cpu-dtype", default=None, help="dtype for the CPU latency copy (default: --dtype)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    s = load_splits()
    X = {k: s.arrays(k) for k in ("train", "val", "test")}
    report = json.loads(REPORT.read_text()) if REPORT.exists() else {"runs": {}}
    if args.tag in report["runs"] and "latency_cpu" in report["runs"][args.tag]:
        print(f"{args.tag} already done", flush=True)
        return
    PREDS.mkdir(parents=True, exist_ok=True)
    adapter = ROOT / "artifacts" / args.tag
    ckpt = ROOT / "artifacts" / f"{args.tag}_ckpt"
    cfg = TeacherConfig(model_id=args.model_id, epochs=args.epochs, seed=args.seed, dtype=args.dtype)

    t0 = time.time()
    if (adapter / "adapter_config.json").exists():
        # trained earlier: reload instead of retraining; training info comes from the epoch checkpoint
        tok, model = load_trained_teacher(adapter, args.model_id, device=device, dtype=args.dtype)
        st = torch.load(ckpt / "train_state.pt", weights_only=False)
        cfg.log[:] = st["log"]
        info = {"best_epoch": st["best_epoch"], "best_val_acc": st["best_acc"], "steps": st["step"]}
        train_s = float(sum(e["sec"] for e in cfg.log))
    else:
        tok, model, info = train_teacher(*X["train"], *X["val"], cfg, device=device, ckpt_dir=ckpt)
        train_s = time.time() - t0
        model.save_pretrained(adapter)

    run = {"model_id": cfg.model_id, "device": device, "dtype": args.dtype, **info,
           "train_sec": train_s, "epochs_log": cfg.log,
           "config": {k: v for k, v in vars(cfg).items() if k not in ("log",)}}
    for split, (texts, y) in X.items():
        p = predict_proba(model, tok, texts, device=device)
        np.savez_compressed(PREDS / f"{args.tag}_{split}.npz", proba=p.astype(np.float16))
        pred = p.argmax(1)
        run[split] = {"accuracy": M.accuracy(y, pred), "macro_f1": M.macro_f1(y, pred),
                      "nll": M.nll(y, p), "ece": M.ece(y, p), "aurc": M.aurc(y, p)}
        if split == "test":
            correct = (pred == y).astype(float)
            run[split]["accuracy_ci95"] = M.bootstrap_ci(lambda i: correct[i].mean(), len(y))
            for t in (0.01, 0.02, 0.05):
                run[split][f"cov_at_risk_{t}"] = M.coverage_at_risk(y, p, t)
    run["params"] = int(sum(q.numel() for q in model.parameters()))
    run["flops_per_query"] = transformer_flops(model, tok, X["test"][0])
    if device == "cuda":
        run["latency_gpu"] = latency_ms(lambda t: predict_proba(model, tok, t, device="cuda"), X["test"][0], n=300)
        run["gpu"] = torch.cuda.get_device_name(0)
    report["runs"][args.tag] = run
    REPORT.write_text(json.dumps(report, indent=2))

    del model
    gc.collect()
    torch.cuda.empty_cache() if device == "cuda" else None
    tok_c, model_c = load_trained_teacher(adapter, args.model_id, device="cpu", dtype=args.cpu_dtype or args.dtype)
    run["latency_cpu"] = latency_ms(lambda t: predict_proba(model_c, tok_c, t), X["test"][0], n=200)
    run["latency_cpu"]["dtype"] = args.cpu_dtype or args.dtype
    run["latency"] = run["latency_cpu"]  # the headline cost unit: one CPU thread, batch 1
    REPORT.write_text(json.dumps(report, indent=2))
    print(f"{args.tag}: test acc {run['test']['accuracy']:.4f}  train {train_s / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
