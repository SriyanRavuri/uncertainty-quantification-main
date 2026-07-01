import json
from pathlib import Path

import numpy as np
import pytest

_DATA = Path(__file__).resolve().parent.parent / "data" / "holdout_logits.jsonl"


def _load_split(split: str):
    logits, labels = [], []
    with open(_DATA) as f:
        for line in f:
            rec = json.loads(line)
            if rec["split"] == split:
                logits.append(rec["logits"])
                labels.append(rec["label"])
    return np.array(logits, dtype=np.float64), np.array(labels, dtype=np.int64)


@pytest.fixture(scope="session")
def holdout():
    """Deterministic golden logits/labels for val, test and shifted-test."""
    return {s: _load_split(s) for s in ("val", "test", "shift")}
