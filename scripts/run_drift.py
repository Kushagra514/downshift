"""Milestone 4b: what happens to the cascade's guarantee when the query mix shifts.

Conformal guarantees assume calibration and live queries are exchangeable. Here the live mix is
shifted towards the intents the student finds hard (label shift): live queries are drawn from the
evaluation half with intent weights proportional to exp(beta * z_c), where z_c is the standardised
per-intent student error rate. beta = 0 is no shift.

For each beta and re-split:
  stale     CRC threshold calibrated once on the unshifted calibration half
  recal     CRC threshold recalibrated on a window of 300 *live* (shifted) queries using the
            teacher-disagreement loss, which needs no human labels: the escalated queries' teacher
            answers are already paid for, and labelling the window costs 300 extra teacher calls.

Both are scored on fresh shifted live queries with the teacher-disagreement loss.
Writes reports/m4_drift.json, reports/m4_drift.md and docs/m4_drift.svg.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from downshift.cascade import crc_threshold
from downshift.data import ROOT, load_splits

PREDS = ROOT / "results" / "preds"
BETAS = (0.0, 0.5, 1.0, 1.5, 2.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="S_kd_mix_seed0")
    ap.add_argument("--teacher", default="teacher_seed0")
    ap.add_argument("--eps", type=float, default=0.03)
    ap.add_argument("--window", type=int, default=300)
    ap.add_argument("--n-rep", type=int, default=200)
    args = ap.parse_args()

    y = load_splits().arrays("test")[1]
    sp = np.load(PREDS / f"{args.student}.npz")["proba"].astype(np.float32)
    tp = np.load(PREDS / f"{args.teacher}_test.npz")["proba"].astype(np.float32)
    score, bad = sp.max(1), (sp.argmax(1) != tp.argmax(1)).astype(float)
    n = len(y)
    rng = np.random.default_rng(0)

    out = {"student": args.student, "teacher": args.teacher, "eps": args.eps, "window": args.window, "betas": {}}
    for beta in BETAS:
        stale, recal, esc_s, esc_r = [], [], [], []
        for _ in range(args.n_rep):
            perm = rng.permutation(n)
            cal, ev = perm[: n // 2], perm[n // 2 :]
            # per-intent difficulty from the calibration half only
            err = np.array([bad[cal][y[cal] == c].mean() if (y[cal] == c).any() else 0.0 for c in range(77)])
            z = (err - err.mean()) / (err.std() + 1e-12)
            w = np.exp(beta * z[y[ev]])
            w /= w.sum()
            window = rng.choice(ev, size=args.window, p=w)
            live = rng.choice(ev, size=len(ev), p=w)
            lam_s = crc_threshold(score[cal], bad[cal], args.eps)
            lam_r = crc_threshold(score[window], bad[window], args.eps)
            stale.append(np.mean((score[live] >= lam_s) * bad[live]))
            recal.append(np.mean((score[live] >= lam_r) * bad[live]))
            esc_s.append(np.mean(score[live] < lam_s))
            esc_r.append(np.mean(score[live] < lam_r))
        out["betas"][str(beta)] = {
            "stale_mean_risk": float(np.mean(stale)), "recal_mean_risk": float(np.mean(recal)),
            "stale_escalation": float(np.mean(esc_s)), "recal_escalation": float(np.mean(esc_r)),
            "stale_p95": float(np.quantile(stale, 0.95)), "recal_p95": float(np.quantile(recal, 0.95)),
        }
        print(beta, out["betas"][str(beta)], flush=True)

    (ROOT / "reports" / "m4_drift.json").write_text(json.dumps(out, indent=2))
    lines = ["# M4 drift: the guarantee under label shift", "",
             f"Student `{args.student}`, teacher `{args.teacher}`, target ε = {args.eps} (teacher-disagreement loss), "
             f"{args.n_rep} re-splits per shift level. The live mix is tilted towards intents the student finds hard; "
             "beta = 0 is no shift.", "",
             "| beta | Stale CRC: mean error | Stale: escalated | Recalibrated on 300 live queries: mean error | Recalibrated: escalated |",
             "|---:|---:|---:|---:|---:|"]
    for b, v in out["betas"].items():
        lines.append(f"| {b} | {v['stale_mean_risk']:.4f} | {v['stale_escalation']:.3f} | {v['recal_mean_risk']:.4f} | {v['recal_escalation']:.3f} |")
    lines += ["", "Recalibration uses teacher answers as labels, so it can run continuously in production; its "
              f"window of {args.window} queries limits how small a target it can certify (ε ≥ 1/(n+1) ≈ {1 / (args.window + 1):.4f})."]
    (ROOT / "reports" / "m4_drift.md").write_text("\n".join(lines) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4))
    b = [float(k) for k in out["betas"]]
    ax.plot(b, [v["stale_mean_risk"] for v in out["betas"].values()], marker="o", label="calibrated once (stale)")
    ax.plot(b, [v["recal_mean_risk"] for v in out["betas"].values()], marker="o", label=f"recalibrated on {args.window} live queries")
    ax.axhline(args.eps, color="grey", ls=":", label="target ε")
    ax.set_xlabel("shift strength beta (towards hard intents)")
    ax.set_ylabel("mean realised error (vs teacher)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "m4_drift.svg")


if __name__ == "__main__":
    main()
