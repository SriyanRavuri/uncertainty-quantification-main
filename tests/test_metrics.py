import numpy as np

from uq_calibration import (
    softmax, compute_metrics, expected_calibration_error,
    brier_score, negative_log_likelihood, predictive_entropy, reliability_bins,
)


def test_softmax_rows_sum_to_one():
    logits = np.array([[2.0, 1.0, 0.0], [-1.0, 0.5, 3.0]])
    p = softmax(logits)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert (p > 0).all()


def test_perfectly_confident_and_correct_has_zero_error():
    probs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    labels = np.array([0, 1, 0])
    m = compute_metrics(probs, labels, n_bins=10)
    assert m.accuracy == 1.0
    assert m.ece == 0.0
    assert m.brier == 0.0
    assert m.nll < 1e-6


def test_known_ece_value():
    # Two samples, both predicted with confidence 0.8; one right, one wrong.
    # Single occupied bin: acc = 0.5, conf = 0.8 -> ECE = 0.3.
    probs = np.array([[0.8, 0.2], [0.8, 0.2]])
    labels = np.array([0, 1])
    assert abs(expected_calibration_error(probs, labels, n_bins=10) - 0.3) < 1e-9


def test_entropy_bounds():
    uniform = np.array([[0.25, 0.25, 0.25, 0.25]])
    onehot = np.array([[1.0, 0.0, 0.0, 0.0]])
    assert abs(predictive_entropy(uniform) - np.log(4)) < 1e-9
    assert predictive_entropy(onehot) < 1e-9


def test_reliability_bins_counts_sum_to_n():
    rng = np.random.default_rng(0)
    probs = softmax(rng.normal(size=(200, 5)))
    labels = rng.integers(0, 5, size=200)
    bins = reliability_bins(probs, labels, n_bins=15)
    assert sum(b.count for b in bins) == 200


def test_brier_and_nll_are_positive_for_imperfect():
    probs = np.array([[0.6, 0.4], [0.3, 0.7]])
    labels = np.array([0, 0])
    assert brier_score(probs, labels) > 0
    assert negative_log_likelihood(probs, labels) > 0
