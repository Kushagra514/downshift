"""Milestone 4a: run test queries through the deployed cascade, in process, and time them.

Uses the real student and teacher checkpoints and the threshold in artifacts/cascade.json, one CPU
thread, batch size 1. Because the threshold was calibrated on these same test queries, the accuracy
here is a sanity check of the service, not a held-out estimate; the held-out numbers are milestone 3's.

Writes reports/m4_service.json and reports/m4_service.md.
"""

import argparse
import json
import time

import numpy as np

from downshift.data import ROOT, load_splits
from downshift.service import load_cascade

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=600)
args = ap.parse_args()

texts, y = load_splits().arrays("test")
rng = np.random.default_rng(0)
idx = rng.choice(len(texts), size=args.n, replace=False)

t0 = time.time()
c = load_cascade()
c.classify(texts[0])  # warm student
c.teacher()  # load teacher up front so its load time is not counted as query latency
load_s = time.time() - t0
c.n, c.n_escalated = 0, 0
c.latencies.clear()

rows = [c.classify(texts[i]) for i in idx]
lat = np.array([r["latency_ms"] for r in rows])
esc = np.array([r["answered_by"] == "teacher" for r in rows])
correct = np.array([r["label"] == y[i] for r, i in zip(rows, idx)])
out = {
    "n": args.n, "threshold": c.threshold, "load_sec": load_s,
    "escalation_rate": float(esc.mean()), "accuracy": float(correct.mean()),
    "latency_all": {"p50_ms": float(np.median(lat)), "p95_ms": float(np.quantile(lat, 0.95)), "mean_ms": float(lat.mean())},
    "latency_student_only": {"p50_ms": float(np.median(lat[~esc])), "mean_ms": float(lat[~esc].mean())} if (~esc).any() else None,
    "latency_escalated": {"p50_ms": float(np.median(lat[esc])), "mean_ms": float(lat[esc].mean())} if esc.any() else None,
}
(ROOT / "reports" / "m4_service.json").write_text(json.dumps(out, indent=2))
md = [
    "# M4 service benchmark", "",
    f"{args.n} test queries through the in-process cascade (one CPU thread, batch 1), threshold {c.threshold:.4f}.", "",
    "| Escalated | Accuracy (sanity check, not held out) | p50 | p95 | Mean | Mean, student only | Mean, escalated |",
    "|---:|---:|---:|---:|---:|---:|---:|",
    f"| {out['escalation_rate']:.3f} | {out['accuracy']:.4f} | {out['latency_all']['p50_ms']:.1f} ms | "
    f"{out['latency_all']['p95_ms']:.1f} ms | {out['latency_all']['mean_ms']:.1f} ms | "
    f"{(out['latency_student_only'] or {}).get('mean_ms', float('nan')):.1f} ms | {(out['latency_escalated'] or {}).get('mean_ms', float('nan')):.1f} ms |",
]
(ROOT / "reports" / "m4_service.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
