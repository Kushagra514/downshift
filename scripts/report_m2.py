"""Render reports/m2_teacher.json and reports/m2_distill.json as reports/m2_distillation.md.

The distillation gain is tested against a gold-only control trained the same way, with a paired bootstrap over
test queries: for each query, correctness is averaged over the 5 seeds of each model, and the
difference of those per-query means is resampled 2,000 times.
"""

import json

import numpy as np

from downshift import metrics as M
from downshift.data import ROOT, load_splits

R = ROOT / "reports"
P = ROOT / "results" / "preds"


def seed_mean_correct(prefix: str, y: np.ndarray) -> np.ndarray:
    files = sorted(f for f in P.glob(f"{prefix}*.npz") if f.stem.removeprefix(prefix).isdigit())
    return np.mean([np.load(f)["proba"].astype(np.float32).argmax(1) == y for f in files], axis=0)


def main() -> None:
    y = load_splits().arrays("test")[1]
    t = json.loads((R / "m2_teacher.json").read_text())
    d = json.loads((R / "m2_distill.json").read_text())
    m1 = json.loads((R / "m1_baselines.json").read_text())["models"]["B3_minilm_ft"]

    lines = ["# M2 teacher and distillation", "", "## Teacher", "",
             "| Run | Model | Test accuracy (95% CI) | Macro-F1 | NLL test / train | ECE | p50 latency (1 thread) | Train time |",
             "|---|---|---|---:|---|---:|---:|---:|"]
    for name, r in t["runs"].items():
        lo, hi = r["test"]["accuracy_ci95"]
        lines.append(f"| {name} | {r['model_id']} | {r['test']['accuracy']:.4f} ({lo:.4f}–{hi:.4f}) | {r['test']['macro_f1']:.4f} | "
                     f"{r['test']['nll']:.3f} / {r['train']['nll']:.3f} | {r['test']['ece']:.3f} | {r['latency']['p50_ms']:.1f} ms | "
                     f"{r['train_sec'] / 3600:.1f} h ({r['device']}) |")
    lines += ["", "Train NLL far below test NLL means the soft labels the student learns from are sharper than the "
              "teacher's held-out beliefs (they are in-sample).", "",
              "## Students (MiniLM-L6, 5 seeds each)", "",
              "| Student | Test accuracy, mean ± sd | Macro-F1 | NLL | ECE | AURC | Agreement with teacher |", "|---|---|---:|---:|---:|---:|---:|"]
    gm, gs = m1["test_mean"], m1["test_sd"]
    lines.append(f"| gold labels only, trained on CPU (M1 B3) | {gm['accuracy']:.4f} ± {gs['accuracy']:.4f} | {gm['macro_f1']:.4f} | {gm['nll']:.3f} | {gm['ece']:.3f} | {gm['aurc']:.4f} | – |")
    # the control is the gold-only student trained in the same run (same device and code path)
    base = seed_mean_correct("S_gold_seed", y)
    diffs = []
    for name, s in d["settings"].items():
        runs = s["runs"]
        mean = lambda k: np.mean([r["test"][k] for r in runs])
        sd = np.std([r["test"]["accuracy"] for r in runs], ddof=1) if len(runs) > 1 else 0.0
        lines.append(f"| {name} (kd_weight {s['config']['kd_weight']}, T {s['config']['temperature']}) | {mean('accuracy'):.4f} ± {sd:.4f} | "
                     f"{mean('macro_f1'):.4f} | {mean('nll'):.3f} | {mean('ece'):.3f} | {mean('aurc'):.4f} | {mean('agreement_with_teacher'):.4f} |")
        if name == "gold":
            continue
        cur = seed_mean_correct(f"S_{name}_seed", y)
        delta = cur - base
        lo, hi = M.bootstrap_ci(lambda i: delta[i].mean(), len(y), n_boot=2000)
        diffs.append(f"- **{name} vs gold-only control:** {delta.mean():+.4f} accuracy (95% paired bootstrap CI {lo:+.4f} to {hi:+.4f}), {len(runs)} seeds each")
    lines += ["", "Distillation gain over the gold-only student:", "", *diffs, ""]
    (R / "m2_distillation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
