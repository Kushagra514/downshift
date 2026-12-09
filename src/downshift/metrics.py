"""Classification, calibration and selective-prediction metrics, plus bootstrap intervals."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import f1_score


def accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(y == pred))


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    return float(f1_score(y, pred, average="macro"))


def nll(y: np.ndarray, proba: np.ndarray, eps: float = 1e-12) -> float:
    """Mean negative log-likelihood of the true class."""
    return float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], eps, 1.0))))


def ece(y: np.ndarray, proba: np.ndarray, n_bins: int = 15) -> float:
    """Top-label expected calibration error with equal-width confidence bins."""
    conf = proba.max(axis=1)
    correct = proba.argmax(axis=1) == y
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # bin i holds conf in (edges[i], edges[i+1]]; conf == 0 goes to bin 0
    idx = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def risk_coverage(y: np.ndarray, proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Selective risk when keeping the k most confident queries, for k = 1..n.

    Returns (coverage, risk): coverage k/n and the error rate among the kept queries. Ties in
    confidence are broken by a stable sort, which is a (small) arbitrary choice.
    """
    conf = proba.max(axis=1)
    wrong = (proba.argmax(axis=1) != y).astype(float)
    order = np.argsort(-conf, kind="stable")
    k = np.arange(1, len(y) + 1)
    return k / len(y), np.cumsum(wrong[order]) / k


def aurc(y: np.ndarray, proba: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better): how well confidence ranks errors."""
    _, risk = risk_coverage(y, proba)
    return float(risk.mean())


def coverage_at_risk(y: np.ndarray, proba: np.ndarray, target: float) -> float:
    """Largest coverage whose selective error is <= target, measured in-sample.

    This is an *oracle* number on the evaluation set itself, useful only to compare how well models
    rank their errors. It carries no guarantee; choosing the cutoff properly is milestone 3.
    """
    cov, risk = risk_coverage(y, proba)
    ok = risk <= target
    return float(cov[ok].max()) if ok.any() else 0.0


def bootstrap_ci(
    stat: Callable[[np.ndarray], float],
    n: int,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap interval of stat(idx) over resampled query indices."""
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n, n)) for _ in range(n_boot)])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
