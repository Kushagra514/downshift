"""Export the Downshift cascade for the static Cloudflare demo.

    uv run --with onnx --with onnxruntime --with onnxscript python deploy/cloudflare/export_demo.py

1. The served student (artifacts/cascade.json -> student_dir) goes to ONNX, then int8 dynamic quantisation, in
   the layout transformers.js loads (public/model/student/onnx/model_quantized.onnx), so it runs in the browser.
   Both exports are checked against the saved test-set probabilities of the same model.
2. The Banking77 test set (3,080 queries) with the saved student and teacher probabilities and the cascade's
   calibrated threshold: who answered each query, and whether the final answer was right.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from downshift.labels import LABELS
from downshift.student import MAX_LEN

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "deploy" / "cloudflare" / "public"


def main() -> None:
    cfg = json.loads((ROOT / "artifacts" / "cascade.json").read_text())
    student_dir = ROOT / "artifacts" / Path(cfg["student_dir"]).name
    mdir = OUT / "model" / "student"
    (mdir / "onnx").mkdir(parents=True, exist_ok=True)
    for f in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copy(student_dir / f, mdir / f)

    tok = AutoTokenizer.from_pretrained(student_dir)
    model = AutoModelForSequenceClassification.from_pretrained(student_dir).eval()
    sample = tok(["How do I locate my card?"], return_tensors="pt")
    names = ["input_ids", "attention_mask", "token_type_ids"]
    fp32 = mdir / "onnx" / "model.onnx"
    torch.onnx.export(
        model, tuple(sample[n] for n in names), str(fp32), input_names=names, output_names=["logits"],
        dynamic_axes={n: {0: "batch", 1: "seq"} for n in names} | {"logits": {0: "batch"}}, opset_version=17,
        dynamo=False,
    )
    q8 = mdir / "onnx" / "model_quantized.onnx"
    quantize_dynamic(str(fp32), str(q8), weight_type=QuantType.QInt8)

    test = pd.read_parquet(ROOT / "data" / "raw" / "banking77_test.parquet")
    s_saved = np.load(ROOT / "results" / "preds" / f"S_{Path(cfg['student_dir']).name.removeprefix('student_')}.npz")["proba"]
    t_saved = np.load(ROOT / "results" / "preds" / f"{Path(cfg['teacher_adapter']).name}_test.npz")["proba"]

    def onnx_proba(path: Path, texts: list[str]) -> np.ndarray:
        sess = ort.InferenceSession(str(path))
        out = []
        for i in range(0, len(texts), 64):
            enc = tok(texts[i : i + 64], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="np")
            logits = sess.run(None, {n: enc[n].astype(np.int64) for n in names})[0]
            e = np.exp(logits - logits.max(1, keepdims=True))
            out.append(e / e.sum(1, keepdims=True))
        return np.concatenate(out)

    texts = test["text"].tolist()
    p32, p8 = onnx_proba(fp32, texts), onnx_proba(q8, texts)
    thr = cfg["threshold"]
    report = {
        "fp32_max_abs_diff_vs_saved": float(np.abs(p32 - s_saved).max()),
        "int8_argmax_agreement_vs_saved": float((p8.argmax(1) == s_saved.argmax(1)).mean()),
        "int8_escalation_agreement_vs_saved": float(((p8.max(1) < thr) == (s_saved.max(1) < thr)).mean()),
    }
    print(report)
    assert report["fp32_max_abs_diff_vs_saved"] < 1e-3, "ONNX export does not match the saved student"
    fp32.unlink()  # only the int8 model is served

    y = test["label"].to_numpy()
    s_lab, s_conf, t_lab = s_saved.argmax(1), s_saved.max(1), t_saved.argmax(1)
    esc = s_conf < thr
    final = np.where(esc, t_lab, s_lab)
    rows = [[texts[i], int(y[i]), int(s_lab[i]), round(float(s_conf[i]), 4), int(t_lab[i]), bool(esc[i])] for i in range(len(texts))]
    summary = {
        "n": len(texts),
        "threshold": thr,
        "method": cfg["method"], "eps": cfg["eps"], "score": cfg["score"], "loss": cfg["loss"], "n_cal": cfg["n_cal"],
        "teacher": f"{cfg['teacher_base']} + LoRA ({Path(cfg['teacher_adapter']).name})",
        "student": Path(cfg["student_dir"]).name,
        "escalation_rate": float(esc.mean()),
        "acc_student": float((s_lab == y).mean()), "acc_teacher": float((t_lab == y).mean()),
        "acc_cascade": float((final == y).mean()),
        "export_check": report,
        "note": "Calibrated on the same 3,080 test queries shown here (the served threshold); the README's numbers "
                "use 100 separate calibration/evaluation splits.",
    }
    (OUT / "data").mkdir(exist_ok=True)
    (OUT / "data" / "test.json").write_text(json.dumps({"labels": list(LABELS), "summary": summary, "rows": rows}))
    print({k: v for k, v in summary.items() if k != "export_check"})


if __name__ == "__main__":
    main()
