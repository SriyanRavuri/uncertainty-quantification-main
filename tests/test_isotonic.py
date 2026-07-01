import numpy as np

from uq_calibration import IsotonicRegressor


def test_output_is_non_decreasing():
    rng = np.random.default_rng(1)
    x = np.sort(rng.random(100))
    y = (x + rng.normal(scale=0.2, size=100) > 0.5).astype(float)
    reg = IsotonicRegressor().fit(x, y)
    preds = reg.predict(np.linspace(0, 1, 50))
    assert np.all(np.diff(preds) >= -1e-9)


def test_pav_pools_violators():
    # x strictly increasing, y has a downward violation at the start.
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([1.0, 0.0, 1.0])
    reg = IsotonicRegressor().fit(x, y)
    p = reg.predict(x)
    # first two pooled to their mean (0.5), last stays 1.0, still monotone.
    assert abs(p[0] - 0.5) < 1e-9
    assert abs(p[1] - 0.5) < 1e-9
    assert p[2] >= p[1] - 1e-9


def test_predict_clamps_outside_training_range():
    x = np.array([0.2, 0.5, 0.8])
    y = np.array([0.0, 0.5, 1.0])
    reg = IsotonicRegressor().fit(x, y)
    assert reg.predict([-5.0])[0] == reg.predict([0.2])[0]
    assert reg.predict([5.0])[0] == reg.predict([0.8])[0]


def test_recovers_monotone_signal():
    x = np.linspace(0, 1, 200)
    y = x  # already monotone; fit should track it closely
    reg = IsotonicRegressor().fit(x, y)
    assert np.max(np.abs(reg.predict(x) - y)) < 1e-6
