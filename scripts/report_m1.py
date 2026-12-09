"""Render reports/m1_baselines.json as reports/m1_baselines.md."""

import json

from downshift.data import ROOT

NAMES = {
    "B0_majority": "B0 majority class",
    "B1_tfidf_lr": "B1 TF-IDF + logistic regression",
    "B2_minilm_frozen_lr": "B2 frozen MiniLM embeddings + LR",
    "B3_minilm_ft": "B3 MiniLM fine-tuned on gold labels",
}


def main() -> None:
    r = json.loads((ROOT / "reports" / "m1_baselines.json").read_text())
    d = r["data"]
    lines = [
        "# M1 baselines on Banking77",
        "",
        f"Train {d['train']:,} / validation {d['val']:,} / test {d['test']:,} queries "
        f"({d['dropped_overlap']} train rows that duplicate test queries were dropped). "
        "Hyperparameters were picked on validation; every number below is on the untouched test set.",
        "",
        "| Model | Accuracy (95% CI) | Macro-F1 | NLL | ECE | AURC | Coverage at 1% / 2% / 5% error | p50 latency (1 thread) | Parameters |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for key, name in NAMES.items():
        m = r["models"].get(key)
        if m is None:
            continue
        if key == "B3_minilm_ft":
            t, sd = m["test_mean"], m["test_sd"]
            first = m["runs"][0]
            acc = f"{t['accuracy']:.4f} ± {sd['accuracy']:.4f} (sd, {len(m['runs'])} seeds)"
            lat, params = first.get("latency"), first.get("params")
            name += f" ({len(m['runs'])} seeds, mean)"
        else:
            t = m["test"]
            lo, hi = t["accuracy_ci95"]
            acc = f"{t['accuracy']:.4f} ({lo:.4f}–{hi:.4f})"
            lat, params = m.get("latency"), m.get("params")
        cov = " / ".join(f"{t[f'cov_at_risk_{x}']:.2f}" for x in (0.01, 0.02, 0.05))
        lines.append(
            f"| {name} | {acc} | {t['macro_f1']:.4f} | {t['nll']:.3f} | {t['ece']:.3f} | {t['aurc']:.4f} | {cov} | "
            f"{lat['p50_ms']:.1f} ms | {params:,} |" if lat else
            f"| {name} | {acc} | {t['macro_f1']:.4f} | {t['nll']:.3f} | {t['ece']:.3f} | {t['aurc']:.4f} | {cov} | – | – |"
        )
    if "B3_minilm_ft" in r["models"]:
        lines += ["", "B3 per seed (test accuracy, best epoch by validation):", ""]
        for run in r["models"]["B3_minilm_ft"]["runs"]:
            if run.get("recovered_from_predictions"):
                lines.append(f"- seed {run['seed']}: {run['test']['accuracy']:.4f}, {run['train_sec'] / 60:.0f} min on CPU "
                             "(training log lost to a reboot; metrics recomputed from the saved test predictions)")
            else:
                lines.append(f"- seed {run['seed']}: {run['test']['accuracy']:.4f}, best epoch {run['best_epoch']}, "
                             f"val {run['best_val_acc']:.4f}, {run['train_sec'] / 60:.0f} min on CPU")
    lines += [
        "",
        "**How to read this.** *Coverage at x% error* is the largest share of test queries a model could keep, "
        "most confident first, while its error on the kept ones stays at or below x%. It is measured on the "
        "test set itself, so it is an optimistic ranking score, not a guarantee; choosing the cut-off on held-out "
        "data with a guarantee is milestone 3. Training times vary with what else the laptop was running. ECE uses 15 equal-width bins. Latency is batch size 1 on one CPU "
        f"thread ({r['env']['cpu']}, torch {r['env']['torch']}, GPU used: {r['env']['gpu']}).",
    ]
    (ROOT / "reports" / "m1_baselines.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
