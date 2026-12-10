"""Milestone 4a: the cascade as a FastAPI service.

POST /classify {"text": "..."} -> the intent, who answered (student or teacher), the student's
confidence and the time taken. GET /stats reports traffic, escalation rate and latency percentiles.

The threshold comes from artifacts/cascade.json, written by scripts/calibrate.py. The teacher is
loaded lazily on the first escalation, so a service whose student never escalates stays small.

Run:  uvicorn downshift.service:app --port 8000
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from downshift.labels import LABELS

ROOT = Path(__file__).resolve().parents[2]
ProbaFn = Callable[[list[str]], np.ndarray]
SCORES = ("maxprob", "margin")


def confidence(p: np.ndarray, score: str = "maxprob") -> float:
    """Student confidence: top probability, or top-1 minus top-2 probability (M3b: slightly cheaper)."""
    if score == "maxprob":
        return float(p.max())
    if score == "margin":
        top2 = np.partition(p, -2)[-2:]
        return float(top2[1] - top2[0])
    raise ValueError(f"unknown score {score!r}; expected one of {SCORES}")


@dataclass
class Cascade:
    student: ProbaFn
    teacher_factory: Callable[[], ProbaFn]
    threshold: float
    score: str = "maxprob"
    _teacher: ProbaFn | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    n: int = 0
    n_escalated: int = 0
    latencies: deque = field(default_factory=lambda: deque(maxlen=10000))

    def teacher(self) -> ProbaFn:
        with self._lock:
            if self._teacher is None:
                self._teacher = self.teacher_factory()
        return self._teacher

    def classify(self, text: str) -> dict:
        t0 = time.perf_counter()
        p = self.student([text])[0]
        conf = confidence(p, self.score)
        escalate = conf < self.threshold
        if escalate:
            p = self.teacher()([text])[0]
        ms = (time.perf_counter() - t0) * 1e3
        with self._lock:
            self.n += 1
            self.n_escalated += int(escalate)
            self.latencies.append(ms)
        label = int(p.argmax())
        return {"label": label, "intent": LABELS[label], "answered_by": "teacher" if escalate else "student",
                "student_confidence": conf, "latency_ms": ms}

    def stats(self) -> dict:
        with self._lock:
            lat = np.array(self.latencies) if self.latencies else np.zeros(1)
            return {"requests": self.n, "escalated": self.n_escalated,
                    "escalation_rate": self.n_escalated / self.n if self.n else 0.0,
                    "threshold": self.threshold, "score": self.score, "teacher_loaded": self._teacher is not None,
                    "p50_ms": float(np.median(lat)), "p95_ms": float(np.quantile(lat, 0.95))}


def load_cascade(config_path: Path | None = None) -> Cascade:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from downshift import student as S
    from downshift import teacher as T

    cfg = json.loads((config_path or ROOT / "artifacts" / "cascade.json").read_text())
    torch.set_num_threads(int(os.environ.get("DOWNSHIFT_THREADS", "1")))
    tok = AutoTokenizer.from_pretrained(cfg["student_dir"])
    model = AutoModelForSequenceClassification.from_pretrained(cfg["student_dir"]).eval()

    def teacher_factory() -> ProbaFn:
        ttok, tm = T.load_trained_teacher(cfg["teacher_adapter"], cfg["teacher_base"], dtype=cfg.get("teacher_dtype", "float32"))
        return lambda texts: T.predict_proba(tm, ttok, texts)

    return Cascade(student=lambda texts: S.predict_proba(model, tok, texts), teacher_factory=teacher_factory,
                   threshold=float(cfg["threshold"]), score=cfg.get("score", "maxprob"))


class Query(BaseModel):
    text: str


def create_app(cascade: Cascade | None = None):
    from fastapi import FastAPI

    app = FastAPI(title="Downshift cascade")
    state: dict = {"cascade": cascade}

    def get() -> Cascade:
        if state["cascade"] is None:
            state["cascade"] = load_cascade()
        return state["cascade"]

    @app.get("/health")
    def health() -> dict:
        return {"ok": True}

    @app.post("/classify")
    def classify(q: Query) -> dict:
        return get().classify(q.text)

    @app.get("/stats")
    def stats() -> dict:
        return get().stats()

    return app


app = create_app()
