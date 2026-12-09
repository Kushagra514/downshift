"""Milestone 1: baselines on Banking77.

Writes reports/m1_baselines.json, reports/m1_baselines.md, docs/m1_risk_coverage.svg and the test
probabilities of every model to results/preds/ (float16 npz), so milestone 3 can reuse them.

Usage: python scripts/run_baselines.py [--seeds 0 1 2 3 4] [--epochs 8] [--skip-student]
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from downshift import metrics as M
from downshift.baselines import C_GRID, EmbedLR, Majority, load_encoder, tfidf_lr
from downshift.cost import latency_ms, transformer_flops
from downshift.data import ROOT, load_splits
from downshift.student import StudentConfig, load_student, predict_proba, train_student

REPORTS = ROOT / "reports"
PREDS = ROOT / "results" / "preds"
DOCS = ROOT / "docs"
RUNS = ROOT / "results" / "b3_runs"
# training minutes of seeds whose logs were lost when the machine rebooted on 2026-12-10 (from logs/m1_run.log)
RECOVERED_MIN = {0: 64.4, 1: 28.0, 2: 31.4}
RISK_TARGETS = (0.01, 0.02, 0.05)


def score(y: np.ndarray, proba: np.ndarray, with_ci: bool = True) -> dict:
    pred = proba.argmax(1)
    out = {
        "accuracy": M.accuracy(y, pred),
        "macro_f1": M.macro_f1(y, pred),
        "nll": M.nll(y, proba),
        "ece": M.ece(y, proba),
        "aurc": M.aurc(y, proba),
        **{f"cov_at_risk_{t}": M.coverage_at_risk(y, proba, t) for t in RISK_TARGETS},
    }
    if with_ci:
        correct = (pred == y).astype(float)
        out["accuracy_ci95"] = M.bootstrap_ci(lambda i: correct[i].mean(), len(y))
    return out


def save_preds(name: str, proba: np.ndarray) -> None:
    PREDS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PREDS / f"{name}.npz", proba=proba.astype(np.float16))


def pick_c(make, Xtr, ytr, Xva, yva) -> tuple[float, dict]:
    accs = {}
    for c in C_GRID:
        accs[c] = M.accuracy(yva, make(c).fit(Xtr, ytr).predict_proba(Xva).argmax(1))
    return max(accs, key=accs.get), accs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-student", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    s = load_splits()
    Xtr, ytr = s.arrays("train")
    Xva, yva = s.arrays("val")
    Xte, yte = s.arrays("test")
    # resumable: reuse finished models from an earlier (interrupted) run
    old = json.loads((REPORTS / "m1_baselines.json").read_text()) if (REPORTS / "m1_baselines.json").exists() else {}
    report: dict = {
        "data": {"train": len(Xtr), "val": len(Xva), "test": len(Xte), "dropped_overlap": s.n_dropped_overlap},
        "env": old.get("env") or {"python": platform.python_version(), "torch": torch.__version__,
                                  "cpu": platform.processor() or platform.machine(),
                                  "gpu": torch.cuda.is_available(), "train_threads": args.threads},
        "models": old.get("models", {}),
    }
    models = report["models"]

    # B0 majority
    maj = Majority().fit(Xtr, ytr)
    models["B0_majority"] = {"test": score(yte, maj.predict_proba(Xte))}
    print("B0", models["B0_majority"]["test"]["accuracy"])

    # B1 TF-IDF + LR, C picked on validation
    if "B1_tfidf_lr" not in models or not (PREDS / "B1_tfidf_lr.npz").exists():
        c, accs = pick_c(tfidf_lr, Xtr, ytr, Xva, yva)
        t0 = time.time()
        m = tfidf_lr(c).fit(Xtr, ytr)
        fit_s = time.time() - t0
        p = m.predict_proba(Xte)
        save_preds("B1_tfidf_lr", p)
        models["B1_tfidf_lr"] = {
            "C": c, "val_acc_by_C": accs, "fit_sec": fit_s, "test": score(yte, p),
            "latency": latency_ms(m.predict_proba, Xte),
            "params": int(m.named_steps["lr"].coef_.size + m.named_steps["lr"].intercept_.size),
        }
        _write(report)
    print("B1", models["B1_tfidf_lr"]["C"], models["B1_tfidf_lr"]["test"]["accuracy"])

    # B2 frozen MiniLM embeddings + LR
    if "B2_minilm_frozen_lr" not in models or not (PREDS / "B2_minilm_frozen_lr.npz").exists():
        enc = load_encoder()
        E = {k: EmbedLR(enc, 1.0).embed(X) for k, X in (("tr", Xtr), ("va", Xva), ("te", Xte))}
        accs = {c: M.accuracy(yva, EmbedLR(enc, c).fit(Xtr, ytr, E["tr"]).predict_proba(Xva, E["va"]).argmax(1)) for c in C_GRID}
        c = max(accs, key=accs.get)
        m = EmbedLR(enc, c).fit(Xtr, ytr, E["tr"])
        p = m.predict_proba(Xte, E["te"])
        save_preds("B2_minilm_frozen_lr", p)
        models["B2_minilm_frozen_lr"] = {
            "C": c, "val_acc_by_C": accs, "test": score(yte, p),
            "latency": latency_ms(m.predict_proba, Xte),
            "params": int(sum(q.numel() for q in enc.parameters()) + m.lr.coef_.size + m.lr.intercept_.size),
        }
        _write(report)
    print("B2", models["B2_minilm_frozen_lr"]["C"], models["B2_minilm_frozen_lr"]["test"]["accuracy"])

    # B3 MiniLM fine-tuned on gold labels, one run per seed (= M2's no-distillation ablation).
    # Each seed's record goes to results/b3_runs/seed{S}.json as soon as it finishes.
    if not args.skip_student:
        RUNS.mkdir(parents=True, exist_ok=True)
        for seed in args.seeds:
            f = RUNS / f"seed{seed}.json"
            if f.exists():
                continue
            if (PREDS / f"B3_minilm_ft_seed{seed}.npz").exists():
                # predictions survived an interrupted run but the training log did not
                p = np.load(PREDS / f"B3_minilm_ft_seed{seed}.npz")["proba"].astype(np.float32)
                run = {"seed": seed, "recovered_from_predictions": True, "train_sec": RECOVERED_MIN.get(seed, float("nan")) * 60,
                       "test": score(yte, p)}
            else:
                cfg = StudentConfig(epochs=args.epochs, seed=seed)
                t0 = time.time()
                tok, model, info = train_student(Xtr, ytr, Xva, yva, cfg)
                train_s = time.time() - t0
                p = predict_proba(model, tok, Xte)
                save_preds(f"B3_minilm_ft_seed{seed}", p)
                run = {"seed": seed, **info, "train_sec": train_s, "epochs_log": cfg.log, "test": score(yte, p)}
            f.write_text(json.dumps(run, indent=2))
            print("B3 seed", seed, run["test"]["accuracy"], f"{run['train_sec'] / 60:.1f} min", flush=True)
        runs = [json.loads((RUNS / f"seed{s_}.json").read_text()) for s_ in args.seeds]
        # cost does not depend on the trained weights: measure it on the architecture
        tok, model = load_student()
        model.eval()
        cost = {"latency": latency_ms(lambda t: predict_proba(model, tok, t), Xte),
                "params": int(sum(q.numel() for q in model.parameters())),
                "flops_per_query": transformer_flops(model, tok, Xte)}
        runs[0].update(cost)
        keys = [k for k, v in runs[0]["test"].items() if isinstance(v, float)]
        models["B3_minilm_ft"] = {
            "seeds": args.seeds,
            "config": {k: v for k, v in vars(StudentConfig(epochs=args.epochs)).items() if k not in ("log", "seed")},
            "runs": runs,
            "test_mean": {k: float(np.mean([r["test"][k] for r in runs])) for k in keys},
            "test_sd": {k: float(np.std([r["test"][k] for r in runs], ddof=1)) if len(runs) > 1 else 0.0 for k in keys},
        }

    _write(report)
    _plot(yte)
    print(f"wrote {REPORTS / 'm1_baselines.json'}")


def _write(report: dict) -> None:
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "m1_baselines.json").write_text(json.dumps(report, indent=2))


def _plot(yte: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    DOCS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, label in (("B1_tfidf_lr", "TF-IDF + LR"), ("B2_minilm_frozen_lr", "MiniLM frozen + LR"), ("B3_minilm_ft_seed0", "MiniLM fine-tuned (seed 0)")):
        f = PREDS / f"{name}.npz"
        if f.exists():
            cov, risk = M.risk_coverage(yte, np.load(f)["proba"].astype(np.float32))
            ax.plot(cov, risk, label=label)
    for t in RISK_TARGETS:
        ax.axhline(t, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("coverage (fraction of test queries the model keeps, most confident first)")
    ax.set_ylabel("error among kept queries")
    ax.set_ylim(0, 0.2)
    ax.set_title("Banking77 test: risk-coverage (in-sample, no guarantee)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(DOCS / "m1_risk_coverage.svg")


if __name__ == "__main__":
    main()
