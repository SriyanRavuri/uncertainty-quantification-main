import numpy as np

from uq_calibration import CalibrationConfig, CalibrationEvaluator, default_calibrators


def test_report_structure_and_calibration_gains(holdout):
    cfg = CalibrationConfig()
    report = CalibrationEvaluator(cfg).evaluate(
        val=holdout["val"], test=holdout["test"], shifted=holdout["shift"],
        calibrators=default_calibrators(cfg),
    )
    names = [m.name for m in report.methods]
    assert names[0] == "Uncalibrated"
    assert len(report.methods) == 4

    base = report.by_name("Uncalibrated")
    # The uncalibrated classifier is over-confident in-distribution.
    assert base.in_distribution.overconfidence() > 0

    # The best in-distribution method genuinely lowers ECE.
    best_id = report.by_name(report.best_method_in_distribution)
    assert best_id.in_distribution.ece < base.in_distribution.ece

    # Distribution shift degrades the uncalibrated model's calibration...
    assert base.shifted.ece > base.in_distribution.ece
    # ...and at least one calibrator improves NLL under shift.
    assert any(m.shifted.nll < base.shifted.nll for m in report.methods)


def test_reliability_bins_present(holdout):
    cfg = CalibrationConfig()
    report = CalibrationEvaluator(cfg).evaluate(
        val=holdout["val"], test=holdout["test"], shifted=holdout["shift"],
        calibrators=default_calibrators(cfg),
    )
    for m in report.methods:
        assert len(m.reliability_in_distribution) == cfg.n_bins
