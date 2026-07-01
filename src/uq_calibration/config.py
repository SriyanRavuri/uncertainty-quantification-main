from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, ""))
    except ValueError:
        return default


@dataclass
class CalibrationConfig:
    """Configuration for the synthetic classifier, the calibrators, and evaluation.

    Everything is deterministic given ``seed`` so demo runs and tests are
    reproducible without any external data download.
    """

    # --- reproducibility ---
    seed: int = 7

    # --- synthetic safety-critical dataset ---
    n_classes: int = 4
    n_features: int = 20
    n_train: int = 4000
    n_val: int = 1500
    n_test: int = 3000
    class_sep: float = 0.9          # separation between class clusters
    label_noise: float = 0.13       # fraction of labels corrupted -> confident errors

    # --- classifier (PyTorch MLP) ---
    hidden_dim: int = 64
    epochs: int = 40
    lr: float = 0.05
    weight_decay: float = 1e-4      # deliberately light -> leaves the model overconfident

    # --- distribution shift applied to the test set ---
    shift_noise: float = 1.25       # std of additive Gaussian covariate noise
    shift_scale: float = 1.15       # multiplicative feature scaling (covariate shift)

    # --- calibration + metrics ---
    n_bins: int = 15                # bins for ECE / reliability diagram
    temperature_max_iter: int = 100 # LBFGS iterations for temperature/vector scaling

    device: str = field(default_factory=lambda: os.getenv("UQ_DEVICE", "cpu"))
