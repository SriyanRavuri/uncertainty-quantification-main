"""PyTorch MLP for the safety-critical classifier + training / inference.

Kept in its own module so that importing the metrics/calibration core never
forces a torch import. Training deliberately uses light regularisation, which
leaves the network accurate but over-confident -- giving the calibration layer
something real to correct.
"""
from __future__ import annotations

import numpy as np

from .config import CalibrationConfig
from .data import Dataset, apply_distribution_shift


def _set_seed(seed: int) -> None:
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)


def build_model(config: CalibrationConfig):
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(config.n_features, config.hidden_dim),
        nn.ReLU(),
        nn.Linear(config.hidden_dim, config.hidden_dim),
        nn.ReLU(),
        nn.Linear(config.hidden_dim, config.n_classes),
    )


def train_classifier(config: CalibrationConfig, data: Dataset):
    """Train the MLP on the training split; return the fitted torch module."""
    import torch

    _set_seed(config.seed)
    model = build_model(config)
    X = torch.tensor(data.train.X, dtype=torch.float32)
    y = torch.tensor(data.train.y, dtype=torch.long)
    opt = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss()

    model.train()
    for _ in range(config.epochs):
        opt.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        opt.step()
    model.eval()
    return model


def predict_logits(model, X: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        return model(torch.tensor(np.asarray(X), dtype=torch.float32)).numpy().astype(np.float64)


def build_evaluation_inputs(config: CalibrationConfig, data: Dataset):
    """Return logits+labels for (val, in-distribution test, shifted test).

    Prefers a genuinely trained PyTorch classifier. If torch is unavailable in
    the environment, falls back to :func:`simulate_logits` so the pipeline is
    still runnable -- the calibration/validation logic is identical either way.

    Returns a dict with keys ``val``, ``test``, ``shift`` -> (logits, labels)
    and a ``backend`` string.
    """
    from .data import simulate_logits

    X_shift = apply_distribution_shift(data.test.X, config)
    try:
        import torch  # noqa: F401
        model = train_classifier(config, data)
        val = (predict_logits(model, data.val.X), data.val.y)
        test = (predict_logits(model, data.test.X), data.test.y)
        shift = (predict_logits(model, X_shift), data.test.y)
        backend = "pytorch"
    except Exception:
        c = data.centers
        val = (simulate_logits(data.val.X, c), data.val.y)
        test = (simulate_logits(data.test.X, c), data.test.y)
        shift = (simulate_logits(X_shift, c), data.test.y)
        backend = "numpy-fallback"

    return {"val": val, "test": test, "shift": shift, "backend": backend}
