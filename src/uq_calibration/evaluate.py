"""Structured calibration evaluation across methods and distribution regimes."""
from __future__ import annotations

from typing import List, Sequence, Tuple
import numpy as np

from .config import CalibrationConfig
from .metrics import compute_metrics, reliability_bins
from .models import CalibrationMetrics, EvaluationReport, MethodEvaluation

LogitsLabels = Tuple[np.ndarray, np.ndarray]


class CalibrationEvaluator:
    """Fit each calibrator on validation data, then score it on in-distribution
    and shifted test sets. Produces a single :class:`EvaluationReport`.

    The design mirrors LLM-output evaluation: fix an evaluation protocol, run
    every candidate through the identical harness, and report the same battery
    of metrics so methods are compared like-for-like.
    """

    def __init__(self, config: CalibrationConfig):
        self.config = config

    def evaluate(
        self,
        val: LogitsLabels,
        test: LogitsLabels,
        shifted: LogitsLabels,
        calibrators: Sequence,
    ) -> EvaluationReport:
        val_logits, val_labels = val
        test_logits, test_labels = test
        shift_logits, shift_labels = shifted
        n_bins = self.config.n_bins

        methods: List[MethodEvaluation] = []
        for cal in calibrators:
            cal.fit(val_logits, val_labels)
            id_probs = cal.transform(test_logits)
            sh_probs = cal.transform(shift_logits)
            methods.append(MethodEvaluation(
                name=cal.name,
                in_distribution=compute_metrics(id_probs, test_labels, n_bins),
                shifted=compute_metrics(sh_probs, shift_labels, n_bins),
                reliability_in_distribution=reliability_bins(id_probs, test_labels, n_bins),
            ))

        best_id = min(methods, key=lambda m: m.in_distribution.ece).name
        best_shift = min(methods, key=lambda m: m.shifted.ece).name
        return EvaluationReport(
            n_bins=n_bins,
            methods=methods,
            best_method_in_distribution=best_id,
            best_method_under_shift=best_shift,
        )
