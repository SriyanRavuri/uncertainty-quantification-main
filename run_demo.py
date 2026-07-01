"""Demo: validate the calibration of a safety-critical classifier.

Trains a small PyTorch classifier on synthetic data (or falls back to a
deterministic numpy stand-in if torch is unavailable), then fits three post-hoc
calibrators and reports calibration quality in-distribution and under
covariate shift. Writes a machine-readable calibration_report.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from uq_calibration import (
    CalibrationConfig,
    CalibrationEvaluator,
    default_calibrators,
    make_dataset,
)
from uq_calibration.classifier import build_evaluation_inputs


def _fmt(m) -> str:
    return (f"acc={m.accuracy:.3f}  conf={m.avg_confidence:.3f}  "
            f"ECE={m.ece:.3f}  MCE={m.mce:.3f}  Brier={m.brier:.3f}  "
            f"NLL={m.nll:.3f}  H={m.entropy:.3f}")


def _print_report(report, backend: str) -> None:
    print(f"[demo] classifier backend = {backend}\n")

    print("IN-DISTRIBUTION test set")
    print("-" * 92)
    for m in report.methods:
        print(f"  {m.name:22s} {_fmt(m.in_distribution)}")
    print(f"\n  -> lowest in-distribution ECE: {report.best_method_in_distribution}\n")

    print("UNDER COVARIATE SHIFT")
    print("-" * 92)
    for m in report.methods:
        print(f"  {m.name:22s} {_fmt(m.shifted)}")
    print(f"\n  -> lowest ECE under shift: {report.best_method_under_shift}\n")

    # Reliability table: uncalibrated vs best-in-distribution method.
    base = report.by_name("Uncalibrated")
    best = report.by_name(report.best_method_in_distribution)
    print(f"RELIABILITY (in-distribution)  gap = confidence - accuracy")
    print(f"{'bin':>12} | {'Uncalibrated gap':>18} | {best.name + ' gap':>26}")
    print("-" * 64)
    for b0, b1 in zip(base.reliability_in_distribution, best.reliability_in_distribution):
        if b0.count == 0 and b1.count == 0:
            continue
        rng = f"{b0.lower:.2f}-{b0.upper:.2f}"
        print(f"{rng:>12} | {b0.gap:>+18.3f} | {b1.gap:>+26.3f}")
    print("=" * 92)


def main() -> None:
    cfg = CalibrationConfig()
    print(f"[demo] classes={cfg.n_classes} features={cfg.n_features} "
          f"train/val/test={cfg.n_train}/{cfg.n_val}/{cfg.n_test} "
          f"label_noise={cfg.label_noise}\n")

    data = make_dataset(cfg)
    inputs = build_evaluation_inputs(cfg, data)

    evaluator = CalibrationEvaluator(cfg)
    report = evaluator.evaluate(
        val=inputs["val"],
        test=inputs["test"],
        shifted=inputs["shift"],
        calibrators=default_calibrators(cfg),
    )
    _print_report(report, inputs["backend"])

    out = Path(__file__).parent / "calibration_report.json"
    out.write_text(json.dumps(json.loads(report.model_dump_json()), indent=2))
    print(f"[demo] wrote {out.name}")


if __name__ == "__main__":
    main()
