"""Post-hoc calibrators.

Three calibration methods plus an uncalibrated baseline, all sharing a common
interface:

    calibrator.fit(logits, labels) -> self
    calibrator.transform(logits)   -> probabilities (rows sum to 1)

* ``TemperatureScaling`` and ``VectorScaling`` are learned in **PyTorch**
  (LBFGS on validation NLL) -- the classic Guo et al. (2017) recipe.
* ``IsotonicCalibration`` is a numpy one-vs-rest PAV fit.

PyTorch is imported lazily so the numpy-only pieces of the package (metrics,
isotonic, evaluator plumbing) import and test without torch installed.
"""
from __future__ import annotations

from typing import List, Protocol, runtime_checkable
import numpy as np

from .metrics import softmax
from .isotonic import IsotonicRegressor

_EPS = 1e-12


# --- numpy fallbacks (used only when PyTorch is not importable) -------------
# PyTorch + LBFGS is the primary optimiser for the parametric calibrators
# below. These convex objectives also have simple numpy solvers, kept as a
# fallback so the package stays runnable in torch-free environments; both
# paths minimise the same validation NLL and reach the same optimum.

def _nll_from_logits(logits: np.ndarray, labels: np.ndarray) -> float:
    p = softmax(logits)
    return float(-np.log(np.clip(p[np.arange(len(labels)), labels], _EPS, 1.0)).mean())


def _np_fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    # 1-D convex minimisation of NLL(T): coarse grid then local refinement.
    grid = np.linspace(0.25, 6.0, 231)
    best_t = min(grid, key=lambda t: _nll_from_logits(logits / t, labels))
    lo, hi = max(0.05, best_t - 0.05), best_t + 0.05
    fine = np.linspace(lo, hi, 201)
    return float(min(fine, key=lambda t: _nll_from_logits(logits / t, labels)))


def _np_fit_vector_scaling(logits, labels, iters=500, lr=0.5):
    # Full-batch gradient descent on cross-entropy; convex in (w, b).
    n, k = logits.shape
    onehot = np.zeros((n, k)); onehot[np.arange(n), labels] = 1.0
    w = np.ones(k); b = np.zeros(k)
    for _ in range(iters):
        p = softmax(logits * w + b)
        diff = (p - onehot) / n
        grad_w = (diff * logits).sum(axis=0)
        grad_b = diff.sum(axis=0)
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


@runtime_checkable
class Calibrator(Protocol):
    name: str
    def fit(self, logits: np.ndarray, labels: np.ndarray) -> "Calibrator": ...
    def transform(self, logits: np.ndarray) -> np.ndarray: ...


class UncalibratedBaseline:
    """Raw softmax of the classifier logits -- the thing we compare against."""

    name = "Uncalibrated"

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> "UncalibratedBaseline":
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return softmax(logits)


class TemperatureScaling:
    """Single-parameter temperature scaling (Guo et al., 2017).

    Learns a scalar T > 0 minimising validation NLL; predictions become
    ``softmax(logits / T)``. T > 1 softens an overconfident model.
    """

    name = "Temperature scaling"

    def __init__(self, max_iter: int = 100, lr: float = 0.05):
        self.max_iter = max_iter
        self.lr = lr
        self.temperature: float = 1.0

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> "TemperatureScaling":
        logits = np.asarray(logits); labels = np.asarray(labels)
        try:
            import torch
        except ImportError:
            self.temperature = _np_fit_temperature(logits, labels)
            return self

        z = torch.tensor(logits, dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.long)
        log_t = torch.zeros(1, requires_grad=True)  # optimise log T -> keeps T > 0
        nll = torch.nn.CrossEntropyLoss()
        opt = torch.optim.LBFGS([log_t], lr=self.lr, max_iter=self.max_iter)

        def closure():
            opt.zero_grad()
            loss = nll(z / torch.exp(log_t), y)
            loss.backward()
            return loss

        opt.step(closure)
        self.temperature = float(torch.exp(log_t).item())
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return softmax(np.asarray(logits, dtype=np.float64) / self.temperature)


class VectorScaling:
    """Diagonal (vector) scaling: per-class weight and bias on the logits.

    ``z' = w * z + b`` with w, b in R^K, learned by LBFGS on validation NLL.
    More expressive than a single temperature, still cheap and low-variance.
    """

    name = "Vector scaling"

    def __init__(self, max_iter: int = 100, lr: float = 0.05):
        self.max_iter = max_iter
        self.lr = lr
        self.weight: np.ndarray | None = None
        self.bias: np.ndarray | None = None

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> "VectorScaling":
        logits = np.asarray(logits, dtype=np.float64); labels = np.asarray(labels)
        try:
            import torch
        except ImportError:
            self.weight, self.bias = _np_fit_vector_scaling(logits, labels)
            return self

        z = torch.tensor(logits, dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.long)
        k = z.shape[1]
        w = torch.ones(k, requires_grad=True)
        b = torch.zeros(k, requires_grad=True)
        nll = torch.nn.CrossEntropyLoss()
        opt = torch.optim.LBFGS([w, b], lr=self.lr, max_iter=self.max_iter)

        def closure():
            opt.zero_grad()
            loss = nll(z * w + b, y)
            loss.backward()
            return loss

        opt.step(closure)
        self.weight = w.detach().numpy().astype(np.float64)
        self.bias = b.detach().numpy().astype(np.float64)
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        if self.weight is None:
            raise RuntimeError("VectorScaling must be fitted before transform().")
        return softmax(np.asarray(logits, dtype=np.float64) * self.weight + self.bias)


class IsotonicCalibration:
    """One-vs-rest isotonic (PAV) calibration.

    For each class k, fit a monotone map from softmax confidence p_k to the
    empirical probability of class k, then renormalise across classes so each
    row sums to 1. Non-parametric: corrects arbitrary monotone miscalibration
    but needs more validation data than temperature scaling.
    """

    name = "Isotonic regression"

    def __init__(self):
        self._regressors: List[IsotonicRegressor] = []
        self._n_classes: int = 0

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> "IsotonicCalibration":
        probs = softmax(logits)
        labels = np.asarray(labels)
        self._n_classes = probs.shape[1]
        self._regressors = []
        for k in range(self._n_classes):
            target = (labels == k).astype(np.float64)
            reg = IsotonicRegressor(y_min=0.0, y_max=1.0).fit(probs[:, k], target)
            self._regressors.append(reg)
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        if not self._regressors:
            raise RuntimeError("IsotonicCalibration must be fitted before transform().")
        probs = softmax(logits)
        cal = np.zeros_like(probs)
        for k, reg in enumerate(self._regressors):
            cal[:, k] = reg.predict(probs[:, k])
        row = cal.sum(axis=1, keepdims=True)
        row = np.where(row < _EPS, 1.0, row)
        return cal / row


def default_calibrators(config) -> List["Calibrator"]:
    """The baseline + three calibration methods evaluated by the demo."""
    return [
        UncalibratedBaseline(),
        TemperatureScaling(max_iter=config.temperature_max_iter),
        VectorScaling(max_iter=config.temperature_max_iter),
        IsotonicCalibration(),
    ]
