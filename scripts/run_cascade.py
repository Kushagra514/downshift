"""Milestone 3: the conformal cascade on Banking77.

For every student (TF-IDF+LR, gold-only MiniLM, distilled MiniLM; all MiniLM seeds) paired with the
teacher, the 3,080 test queries are re-split 100 times into calibration (50%) and evaluation (50%).
On each split a threshold is chosen on calibration and scored on evaluation, for:

  crc       Conformal Risk Control, E[risk] <= eps
  ltt       Learn-then-Test, P(risk <= eps) >= 1 - delta (delta = 0.1)
  plugin    the most permissive threshold whose *calibration* risk <= eps (no finite-sample correction)
  naive0.9  fixed cut-off: keep if max softmax >= 0.9 (ignores eps)

and two error definitions: "gold" (student wrong) and "teacher" (student disagrees with teacher).
Cost is measured batch-1 CPU latency: student always runs; escalated queries also pay the teacher.

Writes reports/m3_cascade.json, reports/m3_cascade.md and docs/m3_*.svg.
"""

from __future__ import annotations

import argparse
import json
from functools import partial

import numpy as np

from downshift.cascade import crc_threshold, ltt_threshold, resplit_eval, _grid, _risk_curve
from downshift.data import ROOT, load_splits

PREDS = ROOT / "results" / "preds"
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"
EPS = (0.01, 0.02, 0.03, 0.05)
DELTA = 0.1


def plugin_threshold(scores, bad, eps):
    grid = _grid(scores)
    ok = _risk_curve(scores, bad, grid) <= eps
    return float(grid[np.argmin(ok) - 1] if not ok.all() else grid[-1])


METHODS = {
    "crc": lambda eps: partial(_crc, eps=eps),
    "ltt": lambda eps: partial(_ltt, eps=eps),
    "plugin": lambda eps: partial(_plugin, eps=eps),
    "naive0.9": lambda eps: (lambda s, b: 0.9),
}


def _crc(s, b, eps):
    return crc_threshold(s, b, eps)


def _ltt(s, b, eps):
    return ltt_threshold(s, b, eps, DELTA)


def _plugin(s, b, eps):
    return plugin_threshold(s, b, eps)


def load(name: str) -> np.ndarray:
    return np.load(PREDS / f"{name}.npz")["proba"].astype(np.float32)


def students(prefixes: dict[str, str]) -> dict[str, list[str]]:
    out = {}
    for label, prefix in prefixes.items():
        files = sorted(p.stem for p in PREDS.glob(f"{prefix}*.npz") if p.stem.removeprefix(prefix).isdigit())
        if files:
            out[label] = files
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="teacher15_seed0")
    ap.add_argument("--n-rep", type=int, default=100)
    args = ap.parse_args()

    yte = load_splits().arrays("test")[1]
    t_proba = load(f"{args.teacher}_test")
    t_pred = t_proba.argmax(1)
    t_correct = (t_pred == yte).astype(float)

    m1 = json.loads((REPORTS / "m1_baselines.json").read_text())
    m2t = json.loads((REPORTS / "m2_teacher.json").read_text())
    teacher_ms = m2t["runs"][args.teacher]["latency"]["p50_ms"]
    minilm_ms = m1["models"]["B3_minilm_ft"]["runs"][0]["latency"]["p50_ms"]
    cost_ms = {"tfidf_lr": m1["models"]["B1_tfidf_lr"]["latency"]["p50_ms"], "minilm_gold": minilm_ms,
               "minilm_gold_ctrl": minilm_ms, "minilm_kd_mix": minilm_ms, "minilm_kd_only": minilm_ms,
               "minilm_kd_mix_xfit": minilm_ms, "minilm_kd_only_xfit": minilm_ms}

    groups = {"tfidf_lr": ["B1_tfidf_lr"]}
    groups.update(students({"minilm_gold": "B3_minilm_ft_seed", "minilm_gold_ctrl": "S_gold_seed", "minilm_kd_mix": "S_kd_mix_seed", "minilm_kd_only": "S_kd_only_seed",
                            "minilm_kd_mix_xfit": "S_kd_mix_xfit_seed", "minilm_kd_only_xfit": "S_kd_only_xfit_seed"}))

    # hardware-neutral cost: forward FLOPs per query (TF-IDF+LR is a sparse dot product, ~0 next to a transformer)
    teacher_gflops = m2t["runs"][args.teacher]["flops_per_query"] / 1e9
    minilm_gflops = m1["models"]["B3_minilm_ft"]["runs"][0]["flops_per_query"] / 1e9
    gflops = {k: (0.0 if k == "tfidf_lr" else minilm_gflops) for k in cost_ms}
    report = {"teacher": args.teacher, "teacher_accuracy": float(t_correct.mean()), "teacher_ms": teacher_ms,
              "teacher_cpu_dtype": m2t["runs"][args.teacher]["latency"].get("dtype"),
              "teacher_gflops": teacher_gflops, "gflops": gflops, "cost_ms": cost_ms, "n_rep": args.n_rep, "delta": DELTA, "students": {}}
    for label, files in groups.items():
        entry = {"files": files, "student_accuracy": [], "agreement": [], "results": {}}
        per_file = []
        for f in files:
            p = load(f)
            pred, score = p.argmax(1), p.max(1)
            s_correct = (pred == yte).astype(float)
            entry["student_accuracy"].append(float(s_correct.mean()))
            entry["agreement"].append(float(np.mean(pred == t_pred)))
            bad = {"gold": 1 - s_correct, "teacher": (pred != t_pred).astype(float)}
            per_file.append((score, bad, s_correct))
        for loss in ("gold", "teacher"):
            for method, make in METHODS.items():
                for eps in EPS:
                    rows = []
                    for score, bad, s_correct in per_file:
                        rows += resplit_eval(score, bad[loss], s_correct, t_correct, make(eps), n_rep=args.n_rep,
                                             student_cost=cost_ms[label], teacher_cost=teacher_ms, seed=0)
                    risk = np.array([r.risk for r in rows])
                    entry["results"][f"{loss}|{method}|{eps}"] = {
                        "mean_risk": float(risk.mean()),
                        "risk_p05": float(np.quantile(risk, 0.05)), "risk_p95": float(np.quantile(risk, 0.95)),
                        "violation_rate": float(np.mean(risk > eps)),
                        "escalation": float(np.mean([r.escalation for r in rows])),
                        "accuracy": float(np.mean([r.accuracy for r in rows])),
                        "cost_ms": float(np.mean([r.cost for r in rows])),
                        "flops_share": float((gflops[label] + np.mean([r.escalation for r in rows]) * teacher_gflops) / teacher_gflops),
                        "n": len(rows),
                    }
        # oracle router: escalate exactly the queries the student gets wrong
        entry["oracle"] = {
            "escalation": float(np.mean([1 - sc.mean() for _, _, sc in per_file])),
            "accuracy": float(np.mean([np.maximum(sc, t_correct).mean() for _, _, sc in per_file])),
        }
        # full-test threshold sweep for the cost-accuracy frontier (first file only)
        score, bad, s_correct = per_file[0]
        qs = np.quantile(score, np.linspace(0, 1, 41))
        entry["frontier"] = [
            {"lambda": float(q), "escalation": float(np.mean(score < q)),
             "accuracy": float(np.where(score >= q, s_correct, t_correct).mean()),
             "cost_ms": float(cost_ms[label] + np.mean(score < q) * teacher_ms)} for q in qs
        ]
        report["students"][label] = entry
        print(label, "done", flush=True)

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "m3_cascade.json").write_text(json.dumps(report, indent=2))
    render(report)


def render(r: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lines = ["# M3 conformal cascade on Banking77", "",
             f"Teacher `{r['teacher']}`: test accuracy {r['teacher_accuracy']:.4f}, {r['teacher_ms']:.1f} ms per query "
             f"on one CPU thread ({r['teacher_cpu_dtype']}; bf16 is slow on this CPU, so latency overstates the teacher's cost — "
             f"the FLOPs column, {r['teacher_gflops']:.1f} GFLOPs per teacher query, is the hardware-neutral view) "
             f"at batch 1. {r['n_rep']} calibration/evaluation re-splits (50/50) of the 3,080 test "
             f"queries per student model; MiniLM rows pool all seeds. LTT uses delta = {r['delta']}.", ""]
    for loss, title in (("gold", "Error = student wrong (gold labels)"), ("teacher", "Error = student disagrees with the teacher (no labels needed)")):
        lines += [f"## {title}", "",
                  "| Student | Method | Target ε | Mean realised error | 5–95% across splits | P(error > ε) | Escalated | Cascade accuracy | Cost (ms/query) | FLOPs vs always-teacher |",
                  "|---|---|---:|---:|---|---:|---:|---:|---:|---:|"]
        for label, e in r["students"].items():
            for key, v in e["results"].items():
                l, method, eps = key.split("|")
                if l != loss or (method == "naive0.9" and eps != str(EPS[0])):
                    continue
                tgt = "–" if method == "naive0.9" else eps
                viol = "–" if method == "naive0.9" else f"{v['violation_rate']:.2f}"
                lines.append(f"| {label} | {method} | {tgt} | {v['mean_risk']:.4f} | {v['risk_p05']:.4f}–{v['risk_p95']:.4f} | "
                             f"{viol} | {v['escalation']:.3f} | {v['accuracy']:.4f} | {v['cost_ms']:.1f} | {v['flops_share']:.1%} |")
        lines.append("")
    lines += ["## Reference points", "", "| Student | Student accuracy (mean over seeds) | Agreement with teacher | Oracle router: escalated / accuracy |", "|---|---:|---:|---|"]
    for label, e in r["students"].items():
        lines.append(f"| {label} | {np.mean(e['student_accuracy']):.4f} | {np.mean(e['agreement']):.4f} | "
                     f"{e['oracle']['escalation']:.3f} / {e['oracle']['accuracy']:.4f} |")
    lines += ["", "P(error > ε) is measured on a 1,540-query evaluation half, which is itself noisy: even a method "
              "whose true error is exactly ε would exceed ε on about half of the splits. CRC promises the *mean* is "
              "at most ε; LTT promises the true error exceeds ε with probability at most δ; neither promises anything "
              "about one finite evaluation half. The naive cut-off ignores ε entirely."]
    (REPORTS / "m3_cascade.md").write_text("\n".join(lines) + "\n")

    DOCS.mkdir(exist_ok=True)
    # realised vs target, gold loss
    fig, axes = plt.subplots(1, len(r["students"]), figsize=(4 * len(r["students"]), 3.6), sharey=True, squeeze=False)
    for ax, (label, e) in zip(axes[0], r["students"].items()):
        for method in ("crc", "ltt", "plugin"):
            m = [e["results"][f"gold|{method}|{eps}"]["mean_risk"] for eps in EPS]
            ax.plot(EPS, m, marker="o", label=method)
        ax.plot([0, max(EPS)], [0, max(EPS)], color="grey", ls=":", label="target")
        ax.set_title(label)
        ax.set_xlabel("target ε")
    axes[0][0].set_ylabel("mean realised error (gold)")
    axes[0][0].legend()
    fig.tight_layout()
    fig.savefig(DOCS / "m3_risk_vs_target.svg")
    # cost-accuracy frontier
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for label, e in r["students"].items():
        ax.plot([p["cost_ms"] for p in e["frontier"]], [p["accuracy"] for p in e["frontier"]], label=label)
    ax.axhline(r["teacher_accuracy"], color="grey", ls=":", label="teacher alone")
    ax.set_xlabel("mean cost per query (ms, batch 1, one CPU thread)")
    ax.set_ylabel("cascade accuracy")
    ax.set_title("Cost vs accuracy as the escalation threshold sweeps (first seed)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(DOCS / "m3_cost_accuracy.svg")


if __name__ == "__main__":
    main()
