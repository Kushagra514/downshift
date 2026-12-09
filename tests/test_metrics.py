import numpy as np

from downshift import metrics as M


def test_ece_zero_when_confidence_matches_accuracy():
    # 4 queries at confidence 0.75, 3 of them correct -> perfectly calibrated
    proba = np.array([[0.75, 0.25]] * 4)
    y = np.array([0, 0, 0, 1])
    assert abs(M.ece(y, proba)) < 1e-12


def test_ece_detects_overconfidence():
    proba = np.array([[0.99, 0.01]] * 10)
    y = np.array([0] * 5 + [1] * 5)
    assert abs(M.ece(y, proba) - 0.49) < 1e-9


def test_risk_coverage_orders_by_confidence():
    proba = np.array([[0.9, 0.1], [0.6, 0.4], [0.8, 0.2]])
    y = np.array([0, 0, 1])  # the 0.8-confidence query is wrong
    cov, risk = M.risk_coverage(y, proba)
    np.testing.assert_allclose(cov, [1 / 3, 2 / 3, 1.0])
    np.testing.assert_allclose(risk, [0.0, 0.5, 1 / 3])
    assert M.coverage_at_risk(y, proba, 0.0) == 1 / 3


def test_nll_and_bootstrap():
    proba = np.array([[0.5, 0.5], [1.0, 0.0]])
    assert abs(M.nll(np.array([0, 0]), proba) - np.log(2) / 2) < 1e-9
    x = np.ones(50)
    assert M.bootstrap_ci(lambda i: x[i].mean(), 50, n_boot=50) == (1.0, 1.0)
