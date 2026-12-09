"""Choosing the escalation threshold of a student -> teacher cascade with a guarantee.

The student answers a query when its confidence score s(x) >= lambda and escalates it otherwise.
For a threshold lambda the per-query loss is

    L_i(lambda) = 1[s_i >= lambda] * e_i

where e_i = 1 if the student's answer is "bad" on query i. Two choices of "bad" are used:
  * gold:     the student's prediction is wrong (needs labels on the calibration set);
  * teacher:  the student disagrees with the teacher (needs no labels, only teacher calls).
With "teacher", L is exactly the rate at which the cascade's answer differs from always calling the
teacher. With "gold", total cascade error = mean L + (teacher error on escalated queries).

L is non-increasing in lambda (a higher bar keeps fewer queries), which is what both methods need.

* Conformal Risk Control (Angelopoulos et al., 2022): pick the smallest lambda with
  (n * Rhat_n(lambda) + B) / (n + 1) <= eps, B = 1 the loss bound. Then E[L_test(lambda_hat)] <= eps,
  where the expectation is over calibration *and* test draws (exchangeable data).
* Learn-then-Test (Angelopoulos et al., 2021): test H0: R(lambda) > eps on a grid with exact binomial
  p-values, walking from the strictest lambda down (fixed-sequence testing), and stop at the first
  non-rejection. Then P(R(lambda_hat) <= eps) >= 1 - delta over the calibration draw.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import binom

ESCALATE_ALL = np.inf


def _grid(scores: np.ndarray) -> np.ndarray:
    """Candidate thresholds, strictest first: +inf (escalate all), then the unique scores descending."""
    return np.concatenate([[ESCALATE_ALL], np.unique(scores)[::-1]])


def _risk_curve(scores: np.ndarray, bad: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Empirical risk mean(1[s >= lam] * bad) for every lam in grid (vectorised via sorting)."""
    order = np.argsort(-scores, kind="stable")
    s_sorted, bad_sorted = scores[order], bad[order].astype(float)
    cum_bad = np.concatenate([[0.0], np.cumsum(bad_sorted)])
    # number of scores >= lam: position of lam in the descending array
    kept = np.searchsorted(-s_sorted, -grid, side="right")
    return cum_bad[kept] / len(scores)


def crc_threshold(scores: np.ndarray, bad: np.ndarray, eps: float, B: float = 1.0) -> float:
    """Conformal Risk Control threshold (the most permissive lambda that passes)."""
    n = len(scores)
    grid = _grid(scores)
    ok = (n * _risk_curve(scores, bad, grid) + B) / (n + 1) <= eps
    # risk is monotone in lambda, so ok is a prefix of True values; take the last one
    if not ok[0]:
        return ESCALATE_ALL  # eps < B/(n+1): too few calibration points for this target
    return float(grid[np.argmin(ok) - 1] if not ok.all() else grid[-1])


def ltt_threshold(scores: np.ndarray, bad: np.ndarray, eps: float, delta: float) -> float:
    """Learn-then-Test threshold with exact binomial p-values and fixed-sequence testing."""
    n = len(scores)
    grid = _grid(scores)
    losses = np.rint(_risk_curve(scores, bad, grid) * n)
    # p-value for H0: R > eps is P(Binom(n, eps) <= observed loss count)
    pvals = binom.cdf(losses, n, eps)
    lam = ESCALATE_ALL
    for g, p in zip(grid[1:], pvals[1:]):
        if p > delta:
            break
        lam = g
    return float(lam)


@dataclass
class CascadeResult:
    risk: float  # mean L on the evaluation queries
    escalation: float  # fraction sent to the teacher
    accuracy: float  # cascade accuracy against gold labels
    cost: float  # mean cost per query, student always runs first


def evaluate(
    lam: float,
    scores: np.ndarray,
    bad: np.ndarray,
    student_correct: np.ndarray,
    teacher_correct: np.ndarray,
    student_cost: float,
    teacher_cost: float,
) -> CascadeResult:
    keep = scores >= lam
    correct = np.where(keep, student_correct, teacher_correct)
    return CascadeResult(
        risk=float(np.mean(keep * bad)),
        escalation=float(1 - keep.mean()),
        accuracy=float(correct.mean()),
        cost=float(student_cost + (1 - keep.mean()) * teacher_cost),
    )


def resplit_eval(
    scores: np.ndarray,
    bad: np.ndarray,
    student_correct: np.ndarray,
    teacher_correct: np.ndarray,
    choose,  # callable (cal_scores, cal_bad) -> lambda
    n_rep: int = 100,
    cal_frac: float = 0.5,
    student_cost: float = 0.0,
    teacher_cost: float = 1.0,
    seed: int = 0,
) -> list[CascadeResult]:
    """Re-split the queries n_rep times into calibration / evaluation and score the chosen lambda."""
    rng = np.random.default_rng(seed)
    n = len(scores)
    n_cal = int(round(cal_frac * n))
    out = []
    for _ in range(n_rep):
        perm = rng.permutation(n)
        cal, ev = perm[:n_cal], perm[n_cal:]
        lam = choose(scores[cal], bad[cal])
        out.append(evaluate(lam, scores[ev], bad[ev], student_correct[ev], teacher_correct[ev], student_cost, teacher_cost))
    return out
