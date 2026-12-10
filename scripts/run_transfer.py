"""Milestone 2c: distillation on an unlabelled transfer set.

M2 and M2b distilled on Banking77's own training queries, where gold labels already exist, and found
no gain. Distillation is supposed to help when the teacher can label *extra* in-domain queries that
have no gold labels. Here that transfer set is the banking and credit-card part of CLINC150
(clinc/clinc_oos "plus", CC-BY-3.0): 31 intents such as `transfer`, `card_declined` and
`report_lost_card`. These are real user queries about the same domain, written for a different
dataset and intent scheme. Their CLINC labels are never used; the Qwen2.5-1.5B teacher labels them
with Banking77 intents, and none of them was in the teacher's training data.

Students (MiniLM-L6, 5 seeds each, same recipe as M2's gold-only control):
  transfer_kd    gold CE on Banking77 train + KL to the teacher's soft labels on the transfer queries
  transfer_hard  gold CE on Banking77 train + CE on the teacher's argmax label on the transfer queries
Compared with the gold-only control S_gold (paired bootstrap) and through the CRC cascade at ε = 2%.

Writes results/preds/teacher15_transfer.npz, results/preds/S_transfer_*_seed*.npz,
reports/m2c_transfer.json and reports/m2c_transfer.md. Resumable per seed.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch

from downshift import metrics as M
from downshift.cascade import crc_threshold, resplit_eval
from downshift.data import RAW_DIR, ROOT, load_splits
from downshift.student import StudentConfig, predict_proba, train_student

PREDS = ROOT / "results" / "preds"
REPORT = ROOT / "reports" / "m2c_transfer.json"
CLINC_DIR = RAW_DIR / "clinc"
CLINC_SHA = {
    "train": "30188119cf9f86fc9db27e1c22442d091cb5cb0913c9496f945fe11e7a02a28f",
    "validation": "fbd545b46c611c4a7ba4b48cae6c7f09bb5b59f33ff56206ad1cd366c85cdfaa",
    "test": "3e60e45b25bf86543aa5df8ba4fcc674114164e6184f0197690648c2908d0102",
}
# CLINC150 intent ids in the banking and credit_cards domains (names from the dataset card)
BANKING_IDS = {2: "account_blocked", 6: "redeem_rewards", 7: "interest_rate", 12: "report_lost_card",
               20: "freeze_account", 27: "bill_balance", 35: "balance", 38: "exchange_rate", 41: "credit_limit",
               44: "expiration_date", 45: "routing", 49: "card_declined", 50: "rewards_balance", 56: "bill_due",
               68: "transactions", 69: "credit_score", 70: "report_fraud", 71: "spending_history",
               87: "damaged_card", 89: "pin_change", 90: "replacement_card_duration", 91: "new_card",
               103: "application_status", 108: "direct_deposit", 109: "credit_limit_change", 111: "pay_bill",
               127: "order_checks", 132: "apr", 133: "transfer", 137: "international_fees", 143: "min_payment"}
SETTINGS = ("transfer_kd", "transfer_hard")
PARA = ROOT / "data" / "processed" / "paraphrases.parquet"
# --source para (M2d): paraphrases of Banking77 training queries from scripts/paraphrase.py
SOURCES = {
    "clinc": {"settings": SETTINGS, "report": "m2c_transfer", "preds": "teacher15_transfer",
              "title": "M2c distillation on an unlabelled transfer set (CLINC150 banking queries)"},
    "para": {"settings": ("para_kd", "para_hard", "para_src"), "report": "m2d_paraphrase", "preds": "teacher15_para",
             "title": "M2d distillation on paraphrases of Banking77 training queries"},
}


def transfer_texts(exclude: set[str]) -> list[str]:
    texts = []
    for split, sha in CLINC_SHA.items():
        path = CLINC_DIR / f"plus_{split}.parquet"
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"{path} checksum mismatch")
        d = pd.read_parquet(path)
        texts += d.loc[d["intent"].isin(list(BANKING_IDS)), "text"].tolist()
    seen, out = set(exclude), []
    for t in texts:
        k = t.lower().strip()
        if k not in seen:
            seen.add(k)
            out.append(t)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--source", choices=SOURCES, default="clinc")
    args = ap.parse_args()
    global SETTINGS, REPORT
    src = SOURCES[args.source]
    SETTINGS, REPORT = src["settings"], ROOT / "reports" / f"{src['report']}.json"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    s = load_splits()
    Xtr, ytr = s.arrays("train")
    Xva, yva = s.arrays("val")
    Xte, yte = s.arrays("test")
    exclude = {t.lower().strip() for t in Xtr + Xva + Xte}
    src_idx = None
    if args.source == "clinc":
        T = transfer_texts(exclude)
    else:
        para = pd.read_parquet(PARA)
        T, src_idx = para["text"].tolist(), para["source_index"].to_numpy()
    digest = hashlib.sha256("\n".join(T).encode()).hexdigest()[:16]
    report = json.loads(REPORT.read_text()) if REPORT.exists() else {"settings": {}}
    report.update({"n_transfer": len(T), "transfer_digest": digest, "source": args.source, "title": src["title"]})
    if args.source == "clinc":
        report["clinc_intents"] = len(BANKING_IDS)

    tp_path = PREDS / f"{src['preds']}.npz"
    if not tp_path.exists() or str(np.load(tp_path)["digest"]) != digest:
        from downshift.teacher import load_trained_teacher, predict_proba as t_predict

        tok, model = load_trained_teacher(ROOT / "artifacts" / "teacher15_seed0", "Qwen/Qwen2.5-1.5B",
                                          device=device, dtype="bfloat16")
        t0 = time.time()
        tp = t_predict(model, tok, T, batch_size=32, device=device)
        report["teacher_label_sec"] = time.time() - t0
        np.savez_compressed(tp_path, proba=tp.astype(np.float16), digest=digest)
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    tp = np.load(tp_path)["proba"].astype(np.float32)
    tp /= tp.sum(1, keepdims=True)
    if src_idx is not None:
        report["teacher_agrees_with_source_label"] = float((tp.argmax(1) == ytr[src_idx]).mean())
    report["teacher_on_transfer"] = {
        "mean_max_prob": float(tp.max(1).mean()),
        "share_max_prob_over_0.9": float((tp.max(1) > 0.9).mean()),
        "distinct_predicted_intents": int(len(np.unique(tp.argmax(1)))),
    }
    REPORT.write_text(json.dumps(report, indent=2))

    texts = Xtr + T
    gold_onehot = np.eye(77, dtype=np.float32)[ytr]
    soft = np.concatenate([gold_onehot, tp])
    kd_rows = np.concatenate([np.zeros(len(Xtr), bool), np.ones(len(T), bool)])
    y_all = np.concatenate([ytr, tp.argmax(1)])
    t_test = np.load(PREDS / "teacher15_seed0_test.npz")["proba"].astype(np.float32).argmax(1)

    for name in SETTINGS:
        runs = report["settings"].setdefault(name, {"runs": []})["runs"]
        done = {r["seed"] for r in runs}
        for seed in args.seeds:
            if seed in done:
                continue
            cfg = StudentConfig(epochs=args.epochs, seed=seed)
            t0 = time.time()
            if name.endswith("_kd"):
                tok, model, info = train_student(texts, y_all, Xva, yva, cfg, soft_targets=soft, device=device, kd_rows=kd_rows)
            elif name.endswith("_src"):  # control: paraphrases with their source query's gold label, no teacher
                y_src = np.concatenate([ytr, ytr[src_idx]])
                tok, model, info = train_student(texts, y_src, Xva, yva, cfg, device=device)
            else:
                tok, model, info = train_student(texts, y_all, Xva, yva, cfg, device=device)
            p = predict_proba(model, tok, Xte, device=device)
            np.savez_compressed(PREDS / f"S_{name}_seed{seed}.npz", proba=p.astype(np.float16))
            pred = p.argmax(1)
            runs.append({"seed": seed, **info, "train_sec": time.time() - t0, "epochs_log": cfg.log,
                         "test": {"accuracy": M.accuracy(yte, pred), "macro_f1": M.macro_f1(yte, pred),
                                  "nll": M.nll(yte, p), "ece": M.ece(yte, p), "aurc": M.aurc(yte, p),
                                  "agreement_with_teacher": float(np.mean(pred == t_test))}})
            REPORT.write_text(json.dumps(report, indent=2))
            print(f"{name} seed {seed}: acc {runs[-1]['test']['accuracy']:.4f}", flush=True)
            del model
            gc.collect()

    summarise(report, yte)
    REPORT.write_text(json.dumps(report, indent=2))


def correct_matrix(prefix: str, y: np.ndarray) -> list[np.ndarray]:
    files = sorted(f for f in PREDS.glob(f"{prefix}*.npz") if f.stem.removeprefix(prefix).isdigit())
    return [np.load(f)["proba"].astype(np.float32) for f in files]


def summarise(report: dict, y: np.ndarray) -> None:
    t_correct = (np.load(PREDS / "teacher15_seed0_test.npz")["proba"].astype(np.float32).argmax(1) == y).astype(float)
    base_p = correct_matrix("S_gold_seed", y)
    base = np.mean([p.argmax(1) == y for p in base_p], 0)
    rows = {"gold (control)": base_p, **{n: correct_matrix(f"S_{n}_seed", y) for n in SETTINGS}}
    summary = {}
    for name, ps in rows.items():
        acc = [float((p.argmax(1) == y).mean()) for p in ps]
        cur = np.mean([p.argmax(1) == y for p in ps], 0)
        delta = cur - base
        ci = M.bootstrap_ci(lambda i: delta[i].mean(), len(y), n_boot=2000) if name != "gold (control)" else None
        esc, cacc = [], []
        for p in ps:
            sc = p.max(1)
            wrong = (p.argmax(1) != y).astype(float)
            res = resplit_eval(sc, wrong, 1 - wrong, t_correct, lambda a, b: crc_threshold(a, b, 0.02), n_rep=100)
            esc += [r.escalation for r in res]
            cacc += [r.accuracy for r in res]
        summary[name] = {"acc_mean": float(np.mean(acc)), "acc_sd": float(np.std(acc, ddof=1)) if len(acc) > 1 else 0.0,
                         "delta": float(delta.mean()), "delta_ci95": ci,
                         "ece": float(np.mean([M.ece(y, p) for p in ps])), "aurc": float(np.mean([M.aurc(y, p) for p in ps])),
                         "crc_0.02_escalation": float(np.mean(esc)), "crc_0.02_accuracy": float(np.mean(cacc)), "n_seeds": len(ps)}
    report["summary"] = summary
    tt = report["teacher_on_transfer"]
    what = (f"{report['n_transfer']:,} CLINC150 queries from {report['clinc_intents']} banking / credit-card intents "
            "(CLINC labels unused; none overlap Banking77)") if report.get("source", "clinc") == "clinc" else (
            f"{report['n_transfer']:,} paraphrases of Banking77 training queries (source labels unused; exact matches "
            "with any Banking77 query removed)")
    L = [f"# {report.get('title', SOURCES['clinc']['title'])}", "",
         f"Transfer set: {what}. The Qwen2.5-1.5B teacher labels them with Banking77 intents: "
         f"mean top probability {tt['mean_max_prob']:.2f}, {tt['share_max_prob_over_0.9']:.0%} above 0.9, "
         f"{tt['distinct_predicted_intents']} distinct intents predicted.", "",
         "| Student (MiniLM-L6) | Seeds | Test accuracy | vs gold-only control (95% paired CI) | ECE | AURC | CRC ε=2%: escalated / cascade accuracy |",
         "|---|---:|---|---|---:|---:|---|"]
    for name, v in summary.items():
        d = "–" if v["delta_ci95"] is None else f"{v['delta'] * 100:+.2f} pts ({v['delta_ci95'][0] * 100:+.2f} to {v['delta_ci95'][1] * 100:+.2f})"
        L.append(f"| {name} | {v['n_seeds']} | {v['acc_mean']:.4f} ± {v['acc_sd']:.4f} | {d} | {v['ece']:.3f} | {v['aurc']:.4f} | "
                 f"{v['crc_0.02_escalation']:.3f} / {v['crc_0.02_accuracy']:.4f} |")
    REPORT.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
