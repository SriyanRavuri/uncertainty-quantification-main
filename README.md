# Uncertainty Quantification for Safety-Critical Classifiers

A model-validation framework that measures whether a classifier's **probabilities can be trusted**, not just whether its predictions are accurate. It fits three post-hoc calibration methods to a deployed safety-critical classifier and validates them with a full battery of uncertainty metrics — **in-distribution and under covariate shift**.

The motivating problem: a safety-critical model (fault detection, clinical risk triage) can be 87% accurate while reporting 95% average confidence. That 8-point over-confidence gap is exactly what causes automated decisions to fail silently. This project quantifies the gap, corrects it, and stress-tests the correction when the input distribution moves.

> The methodology deliberately mirrors LLM-output evaluation: fix an evaluation protocol, push every candidate method through the identical harness, and report the same metrics so results are comparable like-for-like.

## Architecture

```mermaid
flowchart TD
    D[Synthetic safety-critical data<br/>Gaussian clusters + label noise] --> C[Classifier<br/>PyTorch MLP · overconfident]
    C --> V[Validation logits]
    C --> T[In-distribution test logits]
    D --> S[Covariate shift<br/>rescale + noise]
    S --> C
    C --> TS[Shifted test logits]

    V --> F[Fit calibrators on validation set]
    F --> M1[Temperature scaling<br/>PyTorch · LBFGS]
    F --> M2[Vector scaling<br/>PyTorch · LBFGS]
    F --> M3[Isotonic regression<br/>numpy · PAV]

    T --> E[Evaluation harness]
    TS --> E
    M1 --> E
    M2 --> E
    M3 --> E
    E --> R[Report<br/>ECE · MCE · Brier · NLL · entropy<br/>in-distribution + under shift]

    style F fill:#fde68a,stroke:#92400e
    style R fill:#bbf7d0,stroke:#166534
```

## What "calibration" means here

A classifier is **calibrated** if, among all predictions made with confidence *p*, a fraction *p* are actually correct. A model that says "90% sure" should be right 90% of the time. The headline number is the **Expected Calibration Error (ECE)** — the average gap between confidence and accuracy across confidence bins. Everything in `metrics.py` is a pure-numpy, independently testable function.

| Metric | What it captures |
|---|---|
| **ECE** | Mean \|confidence − accuracy\| over bins — the calibration gap |
| **MCE** | Worst-case bin gap — the tail risk |
| **Brier** | Proper scoring rule on the full probability vector |
| **NLL** | Negative log-likelihood — the objective calibration optimises |
| **Entropy** | Mean predictive entropy — how much uncertainty the model expresses |

## The three calibration methods

| Method | Backend | Parameters | Strength |
|---|---|---|---|
| **Temperature scaling** | PyTorch (LBFGS on NLL) | 1 scalar *T* | Lowest variance; softens an overconfident model with `softmax(z / T)`. `T > 1` ⇒ overconfident. |
| **Vector scaling** | PyTorch (LBFGS on NLL) | per-class `w`, `b` | More expressive than a single temperature, still cheap and low-variance. |
| **Isotonic regression** | numpy (Pool-Adjacent-Violators) | non-parametric | Corrects arbitrary *monotone* miscalibration; usually best in-distribution ECE, needs more validation data. |

Temperature and vector scaling are the classic Guo et al. (2017) recipe (optimise NLL on a validation split with LBFGS). PyTorch is the primary optimiser; a numpy fallback for the same convex objective keeps the package runnable where torch isn't installed.

## Validation under distribution shift

Calibrating on clean validation data is easy; the real test is whether the calibration *survives* a change in inputs. `apply_distribution_shift` applies a covariate shift (feature rescaling + Gaussian noise) to the test set and the whole battery is recomputed. This is where over-confidence is most dangerous — the model stays confident while accuracy drops — and where the methods separate.

## Quick start

```bash
git clone <this-repo>
cd uncertainty-quantification
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run_demo.py
```

`run_demo.py` trains the PyTorch classifier, fits all three calibrators, prints the in-distribution and shifted comparison tables plus a reliability table, and writes `calibration_report.json`.

### Tests

```bash
pytest -q
```

Metric, isotonic, calibrator and end-to-end evaluator tests run on numpy alone; one additional test exercises the real PyTorch temperature-scaling optimiser when torch is installed (skipped otherwise).

## Sample output

```
IN-DISTRIBUTION test set
  Uncalibrated           acc=0.869  conf=0.951  ECE=0.099  MCE=0.300  Brier=0.249  NLL=0.875
  Temperature scaling    acc=0.869  conf=0.790  ECE=0.105  MCE=0.440  Brier=0.267  NLL=0.603
  Vector scaling         acc=0.869  conf=0.797  ECE=0.099  MCE=0.346  Brier=0.266  NLL=0.600
  Isotonic regression    acc=0.867  conf=0.859  ECE=0.012  MCE=0.435  Brier=0.236  NLL=0.564
  -> lowest in-distribution ECE: Isotonic regression

UNDER COVARIATE SHIFT
  Uncalibrated           acc=0.800  conf=0.930  ECE=0.130  ...  NLL=1.193
  Temperature scaling    acc=0.800  conf=0.798  ECE=0.057  ...  NLL=0.725
  Vector scaling         acc=0.772  conf=0.789  ECE=0.058  ...  NLL=0.781
  Isotonic regression    acc=0.801  conf=0.865  ECE=0.066  ...  NLL=0.948
  -> lowest ECE under shift: Temperature scaling
```

The read: isotonic wins in-distribution ECE, but temperature scaling — the lowest-variance method — generalises best under shift and more than halves NLL. Choosing a calibrator is a bias/variance decision, not a leaderboard.

## Project layout

```
uncertainty-quantification/
├── src/uq_calibration/
│   ├── config.py       # CalibrationConfig (data, classifier, shift, metrics)
│   ├── models.py       # pydantic: CalibrationMetrics, ReliabilityBin, EvaluationReport
│   ├── metrics.py      # ECE, MCE, Brier, NLL, entropy, reliability bins (numpy)
│   ├── isotonic.py     # Pool-Adjacent-Violators isotonic regressor (numpy)
│   ├── calibrators.py  # Temperature / Vector scaling (PyTorch) + Isotonic
│   ├── data.py         # synthetic dataset + covariate shift + logit simulator
│   ├── classifier.py   # PyTorch MLP + training / inference
│   └── evaluate.py     # CalibrationEvaluator -> EvaluationReport
├── tests/              # 17 pytest tests (metrics, isotonic, calibrators, evaluator)
├── data/holdout_logits.jsonl   # deterministic golden logits/labels fixture
├── run_demo.py
├── requirements.txt
└── LICENSE
```

## Configuration

`CalibrationConfig` (`src/uq_calibration/config.py`):

| Field | Default | Meaning |
|---|---|---|
| `seed` | 7 | Global seed — everything is reproducible |
| `n_classes` / `n_features` | 4 / 20 | Synthetic problem size |
| `class_sep` | 0.9 | Cluster separation (lower ⇒ harder) |
| `label_noise` | 0.13 | Fraction of corrupted labels ⇒ confident errors |
| `shift_noise` / `shift_scale` | 1.25 / 1.15 | Covariate-shift severity |
| `n_bins` | 15 | Bins for ECE / reliability diagram |
| `temperature_max_iter` | 100 | LBFGS iterations for temperature/vector scaling |

## License

MIT — see `LICENSE`.
