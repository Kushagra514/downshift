"""Milestone 3c: a middle ground between one CRC threshold for all queries and one per intent.

Intents are put into 7 topic groups by keywords in their names (fixed before looking at any results,
so no test data shapes the groups). CRC is calibrated separately inside each group of the *predicted*
intent: this guarantees the error target for every group, not just on average.

Compared at eps = 5% and 3% on the gold-only MiniLM students (5 seeds x 100 re-splits), max-prob score:
marginal CRC, group CRC, per-intent CRC. Writes reports/m3c_groups.json and reports/m3c_groups.md.
"""

from __future__ import annotations

import json
import re

import numpy as np

from downshift.cascade import crc_threshold
from downshift.data import ROOT, load_splits
from downshift.labels import LABELS

PREDS = ROOT / "results" / "preds"
N_REP = 100
GROUPS = [  # first match wins
    ("top_up", r"top_up|topping_up"),
    ("transfer", r"transfer|beneficiary|receiving_money"),
    ("cash", r"cash|atm$|cheque"),
    ("exchange", r"exchange|currency|fiat"),
    ("card", r"card|pin|contactless|visa|mastercard|atm_support|apple_pay"),
    ("identity", r"verif|identity|passcode|personal_details|terminate|age_limit|country|phone"),
    ("payment", r"payment|charge|fee|refund|direct_debit"),
]


def group_of() -> tuple[np.ndarray, list[str]]:
    names = [g for g, _ in GROUPS]
    gid = np.array([next(i for i, (_, p) in enumerate(GROUPS) if re.search(p, l, re.I)) for l in LABELS])
    return gid, names


def main() -> None:
    y = load_splits().arrays("test")[1]
    t_correct = (np.load(PREDS / "teacher15_seed0_test.npz")["proba"].astype(np.float32).argmax(1) == y)
    gid, gnames = group_of()
    rng = np.random.default_rng(0)
    n = len(y)
    out = {"groups": {g: [LABELS[i] for i in np.where(gid == k)[0]] for k, g in enumerate(gnames)}, "results": {}}
    for eps in (0.05, 0.03):
        acc = {m: {"intent_risk": np.zeros(77), "intent_n": np.zeros(77), "group_risk": np.zeros(len(gnames)),
                   "group_n": np.zeros(len(gnames)), "esc": [], "risk": [], "acc": []}
               for m in ("marginal", "group", "intent")}
        for seed in range(5):
            p = np.load(PREDS / f"S_gold_seed{seed}.npz")["proba"].astype(np.float32)
            pred, sc = p.argmax(1), p.max(1)
            wrong = (pred != y).astype(float)
            cell = {"marginal": np.zeros(n, int), "group": gid[pred], "intent": pred}
            for _ in range(N_REP):
                perm = rng.permutation(n)
                cal, ev = perm[: n // 2], perm[n // 2:]
                for m, c in cell.items():
                    lam = np.full(c.max() + 1, np.inf)
                    for k in np.unique(c[cal]):
                        idx = cal[c[cal] == k]
                        lam[k] = crc_threshold(sc[idx], wrong[idx], eps)
                    keep = sc[ev] >= lam[c[ev]]
                    a = acc[m]
                    lost = keep * wrong[ev]
                    np.add.at(a["intent_risk"], pred[ev], lost)
                    np.add.at(a["intent_n"], pred[ev], 1)
                    np.add.at(a["group_risk"], gid[pred[ev]], lost)
                    np.add.at(a["group_n"], gid[pred[ev]], 1)
                    a["esc"].append(1 - keep.mean())
                    a["risk"].append(lost.mean())
                    a["acc"].append(np.where(keep, 1 - wrong[ev], t_correct[ev]).mean())
        res = {}
        for m, a in acc.items():
            ir = a["intent_risk"] / np.maximum(a["intent_n"], 1)
            gr = a["group_risk"] / np.maximum(a["group_n"], 1)
            res[m] = {"escalation": float(np.mean(a["esc"])), "risk": float(np.mean(a["risk"])),
                      "accuracy": float(np.mean(a["acc"])), "intents_over_eps": int((ir > eps).sum()),
                      "worst_intent_risk": float(ir.max()), "groups_over_eps": int((gr > eps).sum()),
                      "worst_group": [gnames[int(gr.argmax())], float(gr.max())],
                      "group_risk": dict(zip(gnames, map(float, gr)))}
        out["results"][str(eps)] = res
    (ROOT / "reports" / "m3c_groups.json").write_text(json.dumps(out, indent=2))
    L = ["# M3c group-wise CRC", "", "Topic groups (by intent name, fixed in advance): "
         + "; ".join(f"{g} ({len(v)})" for g, v in out["groups"].items()) + ".", "",
         "Gold-only MiniLM, max-prob score, 5 seeds x 100 calibration/evaluation re-splits. Risk is measured per *predicted* intent or group.", "",
         "| ε | Calibration | Escalated | Overall error | Cascade accuracy | Groups over ε (of 7) | Worst group | Intents over ε (of 77) | Worst intent |",
         "|---|---|---:|---:|---:|---:|---|---:|---:|"]
    for eps, res in out["results"].items():
        for m, r in res.items():
            L.append(f"| {float(eps):.0%} | {m} | {r['escalation']:.1%} | {r['risk']:.2%} | {r['accuracy']:.2%} | {r['groups_over_eps']} | "
                     f"{r['worst_group'][0]} {r['worst_group'][1]:.1%} | {r['intents_over_eps']} | {r['worst_intent_risk']:.1%} |")
    (ROOT / "reports" / "m3c_groups.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
