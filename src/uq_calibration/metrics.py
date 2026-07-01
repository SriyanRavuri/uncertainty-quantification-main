"""Pure-numpy calibration & uncertainty metrics.

All functions take ``probs`` of shape ``(N, K)`` (rows sum to 1) and integer
``labels`` of shape ``(N,)``. Nothing here depends on the modelling backend, so
the metrics can be unit-tested in isolation.
"""
from __future__ import annotations

from typing import List
import numpy as np

from .models import CalibrationMetrics, ReliabilityBin

_EPS = 1e-12


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def accuracy(probs: np.ndarray, labels: np.ndarray) -> float:
    preds = np.asarray(probs).argmax(axis=-1)
    return float((preds == np.asarray(labels)).mean())


def average_confidence(probs: np.ndarray) -> float:
    return float(np.asarray(probs).max(axis=-1).mean())


def negative_log_likelihood(probs: np.ndarray, labels: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels)
    p_true = probs[np.arange(len(labels)), labels]
    return float(-np.log(np.clip(p_true, _EPS, 1.0)).mean())


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multiclass Brier score: mean over samples of sum_k (p_k - y_k)^2."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels)
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), labels] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def predictive_entropy(probs: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    return float((-(probs * np.log(np.clip(probs, _EPS, 1.0))).sum(axis=1)).mean())


def reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> List[ReliabilityBin]:
    """Equal-width binning of the top-1 confidence for a reliability diagram."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels)
    conf = probs.max(axis=-1)
    preds = probs.argmax(axis=-1)
    correct = (preds == labels).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out: List[ReliabilityBin] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        # last bin is closed on the right so confidence == 1.0 is included
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        count = int(mask.sum())
        if count == 0:
            out.append(ReliabilityBin(lower=lo, upper=hi, count=0,
                                      confidence=0.0, accuracy=0.0, gap=0.0))
            continue
        c = float(conf[mask].mean())
        a = float(correct[mask].mean())
        out.append(ReliabilityBin(lower=lo, upper=hi, count=count,
                                  confidence=c, accuracy=a, gap=c - a))
    return out


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Top-label ECE: sum_b (n_b / N) * |acc_b - conf_b|."""
    bins = reliability_bins(probs, labels, n_bins)
    n = len(labels)
    return float(sum(b.count / n * abs(b.gap) for b in bins))


def maximum_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    bins = reliability_bins(probs, labels, n_bins)
    return float(max((abs(b.gap) for b in bins if b.count > 0), default=0.0))


def compute_metrics(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> CalibrationMetrics:
    return CalibrationMetrics(
        accuracy=accuracy(probs, labels),
        avg_confidence=average_confidence(probs),
        ece=expected_calibration_error(probs, labels, n_bins),
        mce=maximum_calibration_error(probs, labels, n_bins),
        brier=brier_score(probs, labels),
        nll=negative_log_likelihood(probs, labels),
        entropy=predictive_entropy(probs),
    )
