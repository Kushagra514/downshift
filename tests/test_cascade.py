import numpy as np

from downshift.cascade import (
    ESCALATE_ALL,
    _grid,
    _risk_curve,
    crc_threshold,
    evaluate,
    ltt_threshold,
    resplit_eval,
)


def synthetic(n: int, seed: int):
    """Confidence in (0,1); the student is wrong with probability 1 - score**3 (higher score, fewer errors)."""
    rng = np.random.default_rng(seed)
    s = rng.beta(5, 1.2, n)
    bad = (rng.random(n) > s**3).astype(int)
    return s, bad


def test_risk_curve_matches_brute_force():
    s, bad = synthetic(300, 1)
    grid = _grid(s)
    brute = np.array([np.mean((s >= g) * bad) for g in grid])
    np.testing.assert_allclose(_risk_curve(s, bad, grid), brute)
    assert brute[0] == 0.0  # escalate-all has zero risk


def test_crc_controls_expected_risk():
    s, bad = synthetic(20000, 2)
    eps = 0.05
    res = resplit_eval(s[:4000], bad[:4000], 1 - bad[:4000], np.ones(4000), lambda a, b: crc_threshold(a, b, eps), n_rep=300)
    mean_risk = np.mean([r.risk for r in res])
    assert mean_risk <= eps + 0.002  # guarantee is on the mean; allow Monte Carlo noise
    assert mean_risk > eps - 0.01  # and it is not wildly conservative


def test_ltt_controls_violation_probability():
    s, bad = synthetic(4000, 3)
    eps, delta = 0.05, 0.1
    res = resplit_eval(s, bad, 1 - bad, np.ones(len(s)), lambda a, b: ltt_threshold(a, b, eps, delta), n_rep=300)
    viol = np.mean([r.risk > eps for r in res])
    # LTT bounds violation of the *population* risk; the half-sample evaluation risk is noisier,
    # so allow slack above delta, but it must be far below the ~50% a plug-in threshold gives
    assert viol <= delta + 0.1


def test_ltt_is_stricter_than_crc():
    s, bad = synthetic(2000, 4)
    assert ltt_threshold(s, bad, 0.05, 0.1) >= crc_threshold(s, bad, 0.05)


def test_degenerate_targets_escalate_everything():
    s, bad = synthetic(50, 5)
    assert crc_threshold(s, bad, 0.01) == ESCALATE_ALL  # B/(n+1) = 0.0196 > 0.01
    r = evaluate(ESCALATE_ALL, s, bad, 1 - bad, np.ones(50), 0.05, 1.0)
    assert r.escalation == 1.0 and r.risk == 0.0 and r.accuracy == 1.0 and abs(r.cost - 1.05) < 1e-12
