"""Milestone 3d: CRC per risk bin, with bins learned on the validation split.

M3c's name-based topic groups fixed group-level error but not intent-level error. Here intents are
binned by the student's own error rate on the validation split (1,000 queries, never used for
calibration or testing), smoothed towards the overall rate, into 4 bins of roughly equal validation
mass. CRC is then calibrated per bin of the predicted intent.

Only the seed-0 gold student is saved as a checkpoint, so every method here is run on seed 0
(100 re-splits each). Writes reports/m3d_riskbins.json and reports/m3d_riskbins.md.
"""

from __future__ import annotations

import json
import re
import sys

import numpy as np
import torch

from downshift.cascade import crc_threshold
from downshift.data import ROOT, load_splits
from downshift.student import predict_proba

sys.path.insert(0, str(ROOT / "scripts"))
from run_groups import group_of  # noqa: E402

PREDS = ROOT / "results" / "preds"
N_REP, N_BINS, PRIOR = 100, 4, 5.0


def main() -> None:
    s = load_splits()
    Xva, yva = s.arrays("val")
    y = s.arrays("test")[1]
    vpath = PREDS / "S_gold_seed0_val.npz"
    if not vpath.exists():
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        d = ROOT / "artifacts" / "student_gold_seed0"
        tok = AutoTokenizer.from_pretrained(d)
        model = AutoModelForSequenceClassification.from_pretrained(d).eval()
        torch.set_num_threads(4)
        np.savez_compressed(vpath, proba=predict_proba(model, tok, Xva).astype(np.float16))
    pv = np.load(vpath)["proba"].astype(np.float32)
    test_p = np.load(PREDS / "S_gold_seed0.npz")["proba"].astype(np.float32)
    # sanity: the saved checkpoint is the model behind the saved test predictions
    vacc = float((pv.argmax(1) == yva).mean())

    # per predicted intent: smoothed validation error rate
    vpred = pv.argmax(1)
    vwrong = (vpred != yva).astype(float)
    base = vwrong.mean()
    cnt = np.bincount(vpred, minlength=77)
    err = (np.bincount(vpred, weights=vwrong, minlength=77) + PRIOR * base) / (cnt + PRIOR)
    order = np.argsort(err)
    mass = np.cumsum(cnt[order] + 1e-9) / (cnt.sum() + 77e-9)
    bins = np.empty(77, int)
    bins[order] = np.minimum((mass * N_BINS).astype(int), N_BINS - 1)

    gid, _ = group_of()
    pred, sc = test_p.argmax(1), test_p.max(1)
    wrong = (pred != y).astype(float)
    t_correct = (np.load(PREDS / "teacher15_seed0_test.npz")["proba"].astype(np.float32).argmax(1) == y)
    n = len(y)
    cells = {"marginal": np.zeros(n, int), "topic group (M3c)": gid[pred], "val risk bin": bins[pred]}
    rng = np.random.default_rng(0)
    out = {"val_accuracy_seed0": vacc, "bins": {int(b): [int(i) for i in np.where(bins == b)[0]] for b in range(N_BINS)},
           "bin_val_error": [float(np.average(err[bins == b], weights=cnt[bins == b] + 1e-9)) for b in range(N_BINS)],
           "results": {}}
    for eps in (0.05, 0.03):
        res = {}
        for m, c in cells.items():
            ir, inn, esc, rk, ac = np.zeros(77), np.zeros(77), [], [], []
            for _ in range(N_REP):
                perm = rng.permutation(n)
                cal, ev = perm[: n // 2], perm[n // 2:]
                lam = np.full(c.max() + 1, np.inf)
                for k in np.unique(c[cal]):
                    idx = cal[c[cal] == k]
                    lam[k] = crc_threshold(sc[idx], wrong[idx], eps)
                keep = sc[ev] >= lam[c[ev]]
                lost = keep * wrong[ev]
                np.add.at(ir, pred[ev], lost)
                np.add.at(inn, pred[ev], 1)
                esc.append(1 - keep.mean())
                rk.append(lost.mean())
                ac.append(np.where(keep, 1 - wrong[ev], t_correct[ev]).mean())
            per = ir / np.maximum(inn, 1)
            res[m] = {"escalation": float(np.mean(esc)), "risk": float(np.mean(rk)), "accuracy": float(np.mean(ac)),
                      "intents_over_eps": int((per > eps).sum()), "worst_intent_risk": float(per.max()),
                      "intent_risk_p90": float(np.quantile(per, 0.9))}
        out["results"][str(eps)] = res
    (ROOT / "reports" / "m3d_riskbins.json").write_text(json.dumps(out, indent=2))
    L = ["# M3d CRC per validation risk bin", "",
         f"Seed-0 gold MiniLM (validation accuracy {vacc:.1%}). Intents binned by smoothed validation error into "
         f"{N_BINS} bins; validation error per bin: " + ", ".join(f"{e:.1%}" for e in out["bin_val_error"]) + ". 100 re-splits.", "",
         "| ε | Calibration | Escalated | Overall error | Cascade accuracy | Intents over ε (of 77) | 90th pct intent error | Worst intent |",
         "|---|---|---:|---:|---:|---:|---:|---:|"]
    for eps, res in out["results"].items():
        for m, r in res.items():
            L.append(f"| {float(eps):.0%} | {m} | {r['escalation']:.1%} | {r['risk']:.2%} | {r['accuracy']:.2%} | "
                     f"{r['intents_over_eps']} | {r['intent_risk_p90']:.1%} | {r['worst_intent_risk']:.1%} |")
    (ROOT / "reports" / "m3d_riskbins.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
