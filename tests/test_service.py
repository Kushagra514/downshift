import numpy as np
from fastapi.testclient import TestClient

from downshift.service import Cascade, create_app


def onehot(label: int, conf: float) -> np.ndarray:
    p = np.full(77, (1 - conf) / 76)
    p[label] = conf
    return p


def fake_student(texts):
    # confident on "card", unsure otherwise
    return np.stack([onehot(11, 0.99) if "card" in t else onehot(3, 0.40) for t in texts])


def test_escalates_only_below_threshold_and_loads_teacher_lazily():
    loads = []

    def factory():
        loads.append(1)
        return lambda texts: np.stack([onehot(5, 0.9) for _ in texts])

    c = Cascade(student=fake_student, teacher_factory=factory, threshold=0.8)
    client = TestClient(create_app(c))
    r = client.post("/classify", json={"text": "where is my card"}).json()
    assert r["answered_by"] == "student" and r["label"] == 11 and not loads
    r = client.post("/classify", json={"text": "atm ate my money"}).json()
    assert r["answered_by"] == "teacher" and r["label"] == 5 and loads == [1]
    client.post("/classify", json={"text": "atm again"})
    s = client.get("/stats").json()
    assert s["requests"] == 3 and s["escalated"] == 2 and loads == [1] and s["teacher_loaded"]
    assert client.get("/health").json() == {"ok": True}


def test_confidence_scores():
    from downshift.service import confidence

    p = np.array([0.6, 0.3, 0.1])
    assert confidence(p) == 0.6
    assert abs(confidence(p, "margin") - 0.3) < 1e-9


def test_margin_cascade_escalates_on_close_call():
    from downshift.service import Cascade

    close = np.zeros((1, 77)); close[0, :2] = [0.5, 0.45]
    c = Cascade(student=lambda t: close, teacher_factory=lambda: (lambda t: np.eye(77)[[5]]), threshold=0.2, score="margin")
    assert c.classify("x")["answered_by"] == "teacher"
    assert c.stats()["score"] == "margin"
