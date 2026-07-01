import numpy as np
import pytest

from uq_calibration import (
    UncalibratedBaseline, TemperatureScaling, VectorScaling, IsotonicCalibration,
    softmax, negative_log_likelihood, expected_calibration_error,
)


def _overconfident_logits(n=1500, k=4, scale=4.0, noise=0.13, seed=0):
    """Confident logits whose argmax is right ~ (1-noise) of the time."""
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, k, size=n)
    logits = rng.normal(scale=0.3, size=(n, k))
    logits[np.arange(n), y_true] += scale          # very peaked -> overconfident
    y = y_true.copy()
    flip = rng.random(n) < noise
    y[flip] = (y_true[flip] + rng.integers(1, k, size=int(flip.sum()))) % k
    return logits, y


def test_uncalibrated_is_softmax():
    logits = np.array([[1.0, 2.0, 3.0]])
    assert np.allclose(UncalibratedBaseline().transform(logits), softmax(logits))


def test_temperature_scaling_softens_and_lowers_nll():
    logits, y = _overconfident_logits()
    before = negative_log_likelihood(softmax(logits), y)
    cal = TemperatureScaling().fit(logits, y)
    after = negative_log_likelihood(cal.transform(logits), y)
    assert cal.temperature > 1.0          # overconfident model -> T > 1
    assert after < before                 # NLL improves


def test_vector_scaling_lowers_nll():
    logits, y = _overconfident_logits()
    before = negative_log_likelihood(softmax(logits), y)
    cal = VectorScaling().fit(logits, y)
    probs = cal.transform(logits)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert negative_log_likelihood(probs, y) < before


def test_isotonic_lowers_ece_and_normalises():
    logits, y = _overconfident_logits()
    before = expected_calibration_error(softmax(logits), y)
    cal = IsotonicCalibration().fit(logits, y)
    probs = cal.transform(logits)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert expected_calibration_error(probs, y) < before


def test_temperature_scaling_torch_path():
    """Exercise the real PyTorch optimiser when torch is installed."""
    torch = pytest.importorskip("torch")
    logits, y = _overconfident_logits()
    cal = TemperatureScaling().fit(logits, y)
    assert np.isfinite(cal.temperature)
    assert cal.temperature > 1.0
