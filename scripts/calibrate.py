"""Write artifacts/cascade.json: the deployed escalation threshold.

The threshold is chosen by Conformal Risk Control on all 3,080 test queries with the
teacher-disagreement loss (no gold labels needed). The *evaluation* of this procedure is milestone 3's
100 re-splits; this script only fixes the number the service uses.

Usage: python scripts/calibrate.py [--student S_kd_mix_seed0] [--eps 0.03] [--score maxprob|margin]
"""

import argparse
import json

import numpy as np

from downshift.cascade import crc_threshold
from downshift.data import ROOT
from downshift.service import SCORES, confidence
from downshift.teacher import TEACHER_ID

ap = argparse.ArgumentParser()
ap.add_argument("--student", default="S_kd_mix_seed0")
ap.add_argument("--student-dir", default=None)
ap.add_argument("--teacher", default="teacher_seed0")
ap.add_argument("--eps", type=float, default=0.03)
ap.add_argument("--score", choices=SCORES, default="maxprob")
ap.add_argument("--teacher-model", default=None, help="base model id; default: read from reports/m2_teacher.json")
args = ap.parse_args()

preds = ROOT / "results" / "preds"
sp = np.load(preds / f"{args.student}.npz")["proba"].astype(np.float32)
tp = np.load(preds / f"{args.teacher}_test.npz")["proba"].astype(np.float32)
score = np.array([confidence(p, args.score) for p in sp])
lam = crc_threshold(score, (sp.argmax(1) != tp.argmax(1)).astype(float), args.eps)
runs = json.loads((ROOT / "reports" / "m2_teacher.json").read_text())["runs"]
base = args.teacher_model or runs.get(args.teacher, {}).get("model_id", TEACHER_ID)
dtype = runs.get(args.teacher, {}).get("dtype", "float32")
setting = args.student.removeprefix("S_").rsplit("_seed", 1)
cfg = {
    "threshold": lam, "score": args.score, "eps": args.eps, "method": "crc", "loss": "teacher_disagreement", "n_cal": len(sp),
    "student_dir": args.student_dir or str(ROOT / "artifacts" / f"student_{setting[0]}_seed{setting[1]}"),
    "teacher_adapter": str(ROOT / "artifacts" / args.teacher), "teacher_base": base, "teacher_dtype": dtype,
}
(ROOT / "artifacts").mkdir(exist_ok=True)
(ROOT / "artifacts" / "cascade.json").write_text(json.dumps(cfg, indent=2))
print(json.dumps(cfg, indent=2))
