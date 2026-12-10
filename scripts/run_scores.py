"""Milestone 3b: which confidence score should drive the cascade, and how uneven is the guarantee?

Part A, scores. CRC needs a score whose ranking separates the student's right and wrong answers. Compared,
on the gold-only MiniLM students (5 seeds) and TF-IDF+LR, gold-label loss:
  maxprob   top softmax probability (M3's score)
  margin    top-1 minus top-2 probability
  negent    negative entropy of the softmax
  router    logistic regression predicting "student is wrong" from [maxprob, margin, entropy, one-hot
            predicted intent]. To keep CRC's guarantee, the router is fitted on one half of the
            calibration split and CRC is calibrated on the other half (so it sees fewer points).

Part B, per-intent risk. CRC's guarantee is marginal: averaged over intents. For each predicted intent
we measure the realised error at eps = 5% and compare marginal CRC with a per-intent ("Mondrian")
CRC calibrated separately inside each predicted intent, which guarantees eps for every intent but
has only ~20 calibration points per intent.

Writes reports/m3b_scores.json and reports/m3b_scores.md.
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from downshift.cascade import _grid, _risk_curve, crc_threshold
from downshift.data import ROOT, load_splits

PREDS = ROOT / "results" / "preds"
EPS = (0.01, 0.02, 0.03)
N_REP = 100


def load(name):
    return np.load(PREDS / f"{name}.npz")["proba"].astype(np.float32)


def score_fns(p):
    s = np.sort(p, 1)
    ent = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
    return {"maxprob": s[:, -1], "margin": s[:, -1] - s[:, -2], "negent": -ent}


def router_features(p):
    s = np.sort(p, 1)
    ent = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
    onehot = np.eye(77, dtype=np.float32)[p.argmax(1)]
    return np.column_stack([s[:, -1], s[:, -1] - s[:, -2], ent, onehot])


def aurc(score, wrong):
    o = np.argsort(-score, kind="stable")
    return float((np.cumsum(wrong[o]) / np.arange(1, len(o) + 1)).mean())


def main() -> None:
    y = load_splits().arrays("test")[1]
    t_correct = (load("teacher15_seed0_test").argmax(1) == y).astype(float)
    groups = {"minilm_gold": [f"S_gold_seed{i}" for i in range(5)], "tfidf_lr": ["B1_tfidf_lr"]}
    out = {"eps": EPS, "n_rep": N_REP, "scores": {}, "per_intent": {}}
    rng = np.random.default_rng(0)
    n = len(y)

    for gname, files in groups.items():
        res = {}
        for f in files:
            p = load(f)
            wrong = (p.argmax(1) != y).astype(float)
            s_correct = 1 - wrong
            scores = score_fns(p)
            X = router_features(p)
            for _ in range(N_REP):
                perm = rng.permutation(n)
                cal, ev = perm[: n // 2], perm[n // 2:]
                fit, cal2 = cal[: len(cal) // 2], cal[len(cal) // 2:]
                r = LogisticRegression(C=1.0, max_iter=2000).fit(X[fit], wrong[fit]) if wrong[fit].sum() > 0 else None
                all_scores = dict(scores)
                all_scores["router"] = -r.predict_proba(X)[:, 1] if r is not None else scores["maxprob"]
                for sname, sc in all_scores.items():
                    c = cal2 if sname == "router" else cal
                    for eps in EPS:
                        lam = crc_threshold(sc[c], wrong[c], eps)
                        keep = sc[ev] >= lam
                        d = res.setdefault(f"{sname}|{eps}", {"risk": [], "esc": [], "acc": []})
                        d["risk"].append(float(np.mean(keep * wrong[ev])))
                        d["esc"].append(float(1 - keep.mean()))
                        d["acc"].append(float(np.where(keep, s_correct[ev], t_correct[ev]).mean()))
                    res.setdefault(f"{sname}|aurc", []).append(aurc(sc[ev], wrong[ev]))
        out["scores"][gname] = {
            k: ({m: float(np.mean(v[m])) for m in v} if isinstance(v, dict) else float(np.mean(v)))
            for k, v in res.items()
        }
        print(gname, "done", flush=True)

    # Part B: per-intent risk at eps = 5%, gold-only MiniLM students, max-prob score
    eps = 0.05
    agg = {"marginal": {"risk": np.zeros(77), "count": np.zeros(77), "esc": []},
           "mondrian": {"risk": np.zeros(77), "count": np.zeros(77), "esc": []}}
    for f in groups["minilm_gold"]:
        p = load(f)
        pred, sc = p.argmax(1), p.max(1)
        wrong = (pred != y).astype(float)
        for _ in range(N_REP):
            perm = rng.permutation(n)
            cal, ev = perm[: n // 2], perm[n // 2:]
            lam_m = crc_threshold(sc[cal], wrong[cal], eps)
            keep_m = sc[ev] >= lam_m
            lam_c = np.full(77, np.inf)
            for c in range(77):
                idx = cal[pred[cal] == c]
                if len(idx):
                    lam_c[c] = crc_threshold(sc[idx], wrong[idx], eps)
            keep_c = sc[ev] >= lam_c[pred[ev]]
            for name, keep in (("marginal", keep_m), ("mondrian", keep_c)):
                a = agg[name]
                np.add.at(a["risk"], pred[ev], keep * wrong[ev])
                np.add.at(a["count"], pred[ev], 1)
                a["esc"].append(float(1 - keep.mean()))
    for name, a in agg.items():
        per = a["risk"] / np.maximum(a["count"], 1)
        out["per_intent"][name] = {
            "escalation": float(np.mean(a["esc"])),
            "intents_over_eps": int((per > eps).sum()),
            "worst_intent_risk": float(per.max()),
            "worst_5": [(int(i), float(per[i])) for i in np.argsort(-per)[:5]],
            "per_intent_risk": per.tolist(),
        }

    (ROOT / "reports" / "m3b_scores.json").write_text(json.dumps(out, indent=2))
    render(out)


def render(o):
    from downshift.labels import LABELS

    L = ["# M3b confidence scores and per-intent risk", "",
         f"Gold-label loss, CRC, {o['n_rep']} calibration/evaluation re-splits per model (MiniLM rows pool 5 seeds). "
         "The router is fitted on half of each calibration split and CRC is calibrated on the other half.", ""]
    for g, r in o["scores"].items():
        L += [f"## {g}", "", "| Score | AURC | " + " | ".join(f"ε={e}: escalated / accuracy / error" for e in o["eps"]) + " |",
              "|---|---:|" + "---|" * len(o["eps"])]
        for sname in ("maxprob", "margin", "negent", "router"):
            cells = [f"{r[f'{sname}|{e}']['esc']:.3f} / {r[f'{sname}|{e}']['acc']:.4f} / {r[f'{sname}|{e}']['risk']:.4f}" for e in o["eps"]]
            L.append(f"| {sname} | {r[f'{sname}|aurc']:.4f} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Per-intent risk at ε = 5% (gold-only MiniLM, max-prob score)", "",
          "Risk per *predicted* intent = share of that intent's evaluation queries the student kept and got wrong.", "",
          "| Calibration | Escalated | Intents with risk > 5% | Worst intent risk | Worst intents |", "|---|---:|---:|---:|---|"]
    for name, a in o["per_intent"].items():
        worst = ", ".join(f"{LABELS[i]} ({r:.1%})" for i, r in a["worst_5"][:3])
        L.append(f"| {name} | {a['escalation']:.3f} | {a['intents_over_eps']} / 77 | {a['worst_intent_risk']:.1%} | {worst} |")
    (ROOT / "reports" / "m3b_scores.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
