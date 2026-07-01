"""Synthetic 'safety-critical' classification data + distribution shift.

A safety-critical classifier (think fault detection or clinical risk triage)
is simulated with well-separated Gaussian class clusters. The point of the
project is not the classifier itself but *validating the reliability of its
probability outputs*, so the data is fully synthetic and deterministic -- no
downloads, no external dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config import CalibrationConfig


@dataclass
class Split:
    X: np.ndarray  # (N, F)
    y: np.ndarray  # (N,)


@dataclass
class Dataset:
    train: Split
    val: Split
    test: Split
    centers: np.ndarray  # (K, F) class cluster centres


def make_dataset(config: CalibrationConfig) -> Dataset:
    rng = np.random.default_rng(config.seed)
    k, f = config.n_classes, config.n_features
    centers = rng.normal(scale=config.class_sep, size=(k, f))

    def sample(n: int) -> Split:
        # y_true drives the features; a fraction of *observed* labels are then
        # corrupted to random other classes. The classifier fits the features
        # (so it confidently predicts y_true) while evaluation uses the noisy
        # observed labels -- producing genuine over-confidence (conf > acc),
        # the calibration failure that matters in safety-critical settings.
        y_true = rng.integers(0, k, size=n)
        X = centers[y_true] + rng.normal(scale=1.0, size=(n, f))
        y = y_true.copy()
        flip = rng.random(n) < config.label_noise
        if flip.any():
            y[flip] = (y_true[flip] + rng.integers(1, k, size=int(flip.sum()))) % k
        return Split(X=X, y=y)

    return Dataset(
        train=sample(config.n_train),
        val=sample(config.n_val),
        test=sample(config.n_test),
        centers=centers,
    )


def apply_distribution_shift(X: np.ndarray, config: CalibrationConfig, seed_offset: int = 999) -> np.ndarray:
    """Covariate shift: rescale features and add Gaussian noise.

    This preserves the labels but moves the inputs away from the training
    distribution, which is exactly where a classifier's confidence tends to
    become unreliable -- the scenario calibration has to be stress-tested on.
    """
    rng = np.random.default_rng(config.seed + seed_offset)
    noise = rng.normal(scale=config.shift_noise, size=X.shape)
    return X * config.shift_scale + noise


def simulate_logits(X: np.ndarray, centers: np.ndarray, sharpness: float = 5.0) -> np.ndarray:
    """Deterministic stand-in for a trained-but-overconfident classifier.

    Produces logits proportional to the negative squared distance to each
    class centre, scaled by ``sharpness > 1`` so the resulting softmax is
    systematically over-confident (high confidence, lower accuracy) -- the
    canonical miscalibration that post-hoc methods are designed to fix.

    Used to build the shipped golden fixture and as a torch-free fallback so
    the demo runs even where PyTorch is unavailable.
    """
    X = np.asarray(X, dtype=np.float64)
    # (N, K) squared distances to each centre
    d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    scale = X.shape[1]  # normalise by feature count for stable magnitudes
    return -sharpness * d2 / scale
