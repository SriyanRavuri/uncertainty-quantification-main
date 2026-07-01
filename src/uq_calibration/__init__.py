"""Uncertainty Quantification for Safety-Critical Classifiers.

Post-hoc calibration (temperature scaling, vector scaling, isotonic regression)
plus a validation harness that measures calibration quality -- ECE, MCE, Brier,
NLL, predictive entropy -- in-distribution and under covariate shift.
"""
from .config import CalibrationConfig
from .models import (
    CalibrationMetrics,
    ReliabilityBin,
    MethodEvaluation,
    EvaluationReport,
)
from .metrics import (
    softmax,
    compute_metrics,
    expected_calibration_error,
    maximum_calibration_error,
    brier_score,
    negative_log_likelihood,
    predictive_entropy,
    reliability_bins,
)
from .isotonic import IsotonicRegressor
from .calibrators import (
    Calibrator,
    UncalibratedBaseline,
    TemperatureScaling,
    VectorScaling,
    IsotonicCalibration,
    default_calibrators,
)
from .data import make_dataset, apply_distribution_shift, simulate_logits
from .evaluate import CalibrationEvaluator

__all__ = [
    "CalibrationConfig",
    "CalibrationMetrics",
    "ReliabilityBin",
    "MethodEvaluation",
    "EvaluationReport",
    "softmax",
    "compute_metrics",
    "expected_calibration_error",
    "maximum_calibration_error",
    "brier_score",
    "negative_log_likelihood",
    "predictive_entropy",
    "reliability_bins",
    "IsotonicRegressor",
    "Calibrator",
    "UncalibratedBaseline",
    "TemperatureScaling",
    "VectorScaling",
    "IsotonicCalibration",
    "default_calibrators",
    "make_dataset",
    "apply_distribution_shift",
    "simulate_logits",
    "CalibrationEvaluator",
]
