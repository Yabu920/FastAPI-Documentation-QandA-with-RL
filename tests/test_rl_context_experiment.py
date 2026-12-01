from copy import deepcopy

import numpy as np

from docqa.rl import ACTIONS
from docqa.rl_context_experiment import compare, raw_features, rescale
from docqa.rl_evaluate import replay


def fixture_rows():
    rows = []
    for split in ("dev", "val", "test"):
        for i in range(2):
            for a in ACTIONS:
                rows.append(
                    {
                        "id": f"{split}-{i}",
                        "split": split,
                        "action": a,
                        "question": "How does FastAPI work?",
                        "features": [1, 0.2, 1, 1, 1],
                        "answerable": i == 0,
                        "reward": (1 if i == 0 else -2) if a else 0,
                        "proxy_correct": bool(a and i == 0),
                        "abstained": a == 0,
                        "tokens": a * 10,
                        "prediction": {
                            "passages": [{"score": 30 if i == 0 else 10}, {"score": 8}]
                            if a == 5
                            else []
                        },
                    }
                )
    return rows


def test_feature_scaling_and_no_validation_fit():
    rows = fixture_rows()
    original = deepcopy(rows)
    scaled, scaler = rescale(rows)
    assert rows == original
    assert not np.array_equal(
        raw_features("hello", [10, 8]), raw_features("hello", [30, 8])
    )
    assert all(r["split"] != "test" for r in scaled)
    altered = deepcopy(rows)
    for r in altered:
        if r["split"] != "dev" and r["action"] == 5:
            r["prediction"]["passages"][0]["score"] = 99999
    assert rescale(altered)[1] == scaler
    assert all(len(r["features"]) == 5 for r in scaled)


def test_balanced_warmup_and_no_test_feedback():
    rows = fixture_rows()
    scaled, _ = rescale(rows)
    result = replay(scaled, epochs=4, evaluation_splits=("val",), balanced_warmup=True)
    assert all(c["counts"] == [2, 2, 2, 2] for c in result["checkpoints"])
    first = compare(rows)
    assert first == compare([r for r in rows if r["split"] != "test"])
    assert first[0]["reward_changed"] is False
    assert first[0]["test_used"] is False
