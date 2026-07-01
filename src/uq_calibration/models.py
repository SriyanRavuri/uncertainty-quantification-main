from __future__ import annotations

from typing import List
from pydantic import BaseModel, Field


class CalibrationMetrics(BaseModel):
    """Scalar quality metrics for one set of predicted probabilities."""

    accuracy: float
    avg_confidence: float          # mean top-1 probability
    ece: float                     # Expected Calibration Error (top-label)
    mce: float                     # Maximum Calibration Error
    brier: float                   # multiclass Brier score
    nll: float                     # mean negative log-likelihood
    entropy: float                 # mean predictive entropy (uncertainty)

    def overconfidence(self) -> float:
        """Positive when average confidence exceeds accuracy."""
        return self.avg_confidence - self.accuracy


class ReliabilityBin(BaseModel):
    lower: float
    upper: float
    count: int
    confidence: float              # mean confidence of samples in the bin
    accuracy: float                # empirical accuracy of samples in the bin
    gap: float                     # confidence - accuracy


class MethodEvaluation(BaseModel):
    name: str
    in_distribution: CalibrationMetrics
    shifted: CalibrationMetrics
    reliability_in_distribution: List[ReliabilityBin] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    n_bins: int
    methods: List[MethodEvaluation]
    best_method_in_distribution: str          # lowest ID ECE
    best_method_under_shift: str              # lowest shifted ECE

    def by_name(self, name: str) -> MethodEvaluation:
        for m in self.methods:
            if m.name == name:
                return m
        raise KeyError(name)
