"""Pool-Adjacent-Violators (PAV) isotonic regression, numpy-only.

Kept separate from the calibrators so the monotone-fit logic can be unit
tested without any modelling dependency.
"""
from __future__ import annotations

import numpy as np


class IsotonicRegressor:
    """Non-decreasing 1-D regressor fitted by the PAV algorithm.

    Mirrors the behaviour of ``sklearn.isotonic.IsotonicRegression`` closely
    enough for calibration: fit on (x, y), then piecewise-linearly interpolate
    at prediction time, clipping to the training range.
    """

    def __init__(self, y_min: float = 0.0, y_max: float = 1.0):
        self.y_min = y_min
        self.y_max = y_max
        self._x_thresholds: np.ndarray | None = None
        self._y_thresholds: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "IsotonicRegressor":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        w = np.ones_like(x) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

        order = np.argsort(x, kind="mergesort")
        x, y, w = x[order], y[order], w[order]

        # Merge ties in x by weighted average so the fit is well defined.
        ux, inv = np.unique(x, return_inverse=True)
        if len(ux) != len(x):
            wy = np.zeros_like(ux)
            ww = np.zeros_like(ux)
            np.add.at(wy, inv, y * w)
            np.add.at(ww, inv, w)
            x, y, w = ux, wy / ww, ww

        # PAV: maintain blocks of (weighted mean, weight); merge on violation.
        means = list(y)
        weights = list(w)
        # keep the x-position of each block's right edge for interpolation
        blocks_x = list(x)
        i = 0
        while i < len(means) - 1:
            if means[i] > means[i + 1] + 1e-15:
                new_w = weights[i] + weights[i + 1]
                new_m = (means[i] * weights[i] + means[i + 1] * weights[i + 1]) / new_w
                means[i] = new_m
                weights[i] = new_w
                blocks_x[i] = blocks_x[i + 1]
                del means[i + 1], weights[i + 1], blocks_x[i + 1]
                if i > 0:
                    i -= 1
            else:
                i += 1

        # Expand pooled block values back onto the unique x grid.
        fitted = np.empty(len(x))
        pos = 0
        for m, bx in zip(means, blocks_x):
            while pos < len(x) and x[pos] <= bx + 1e-15:
                fitted[pos] = m
                pos += 1
        fitted = np.clip(fitted, self.y_min, self.y_max)

        self._x_thresholds = x
        self._y_thresholds = fitted
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self._x_thresholds is None:
            raise RuntimeError("IsotonicRegressor must be fitted before predict().")
        x = np.asarray(x, dtype=np.float64)
        xt, yt = self._x_thresholds, self._y_thresholds
        # np.interp clamps to the endpoints outside the training range.
        return np.interp(x, xt, yt, left=yt[0], right=yt[-1])
