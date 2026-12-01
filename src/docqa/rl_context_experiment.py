"""Exploratory validation-only context scaling and balanced exploration.

Reuses recorded BM25/extractive outputs, preserving original rewards.
No test data or new answers. Exports an explicitly experimental checkpoint;
the original deployed checkpoint is unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .rl_evaluate import replay, write_csv


def raw_features(question, scores):
    """Observable context, computed before an action; no labels or answers."""
    n = max(1, len(question.split()))
    top = max(0.0, float(scores[0])) if scores else 0.0
    second = max(0.0, float(scores[1])) if len(scores) > 1 else 0.0
    return np.array(
        [
            math.log1p(n),
            math.log1p(top),
            (top - second) / max(top, 1e-9),
            math.log1p(top / n),
        ]
    )


def scaled_features(question, scores, mean, scale):
    return np.r_[1.0, np.clip((raw_features(question, scores) - mean) / scale, -5, 5)]


def rescale(rows):
    rows = [r for r in rows if r["split"] in ("dev", "val")]
    rankings = {}
    for row in rows:
        if row["action"] == 5:
            key = row["id"]
            if key in rankings:
                raise ValueError("duplicate top-five ranking")
            passages = row["prediction"]["passages"]
            scores = [p["score"] for p in passages]
            rankings[key] = (row["question"], scores)
    dev_ids = sorted({r["id"] for r in rows if r["split"] == "dev"})
    if not dev_ids:
        raise ValueError("development set required")
    matrix = np.stack([raw_features(*rankings[q]) for q in dev_ids])
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    scale = np.where(std > 1e-6, std, 1.0)
    return [
        dict(r, features=scaled_features(*rankings[r["id"]], mean, scale).tolist())
        for r in rows
    ], {"mean": mean.tolist(), "scale": scale.tolist()}


def compare(rows):
    original = [r for r in rows if r["split"] in ("dev", "val")]
    scaled, scaler = rescale(original)
    variants = {
        "original": replay(original, evaluation_splits=("val",)),
        "scaled_context": replay(scaled, evaluation_splits=("val",)),
        "scaled_balanced": replay(
            scaled, evaluation_splits=("val",), balanced_warmup=True
        ),
    }
    results, runs, decisions, curves = [], [], [], []
    for name, result in variants.items():
        for source, target in (
            (result["results"], results),
            (result["runs"], runs),
            (result["decisions"], decisions),
            (result["curves"], curves),
        ):
            target.extend(dict(experiment=name, **r) for r in source)
    summary = {
        "evaluation_split": "val",
        "test_used": False,
        "seeds": list(range(5)),
        "epochs": 20,
        "warmup_epochs": 4,
        "reward_changed": False,
        "scaler": scaler,
        "evidence": "Recorded BM25/extractive predictions; exploratory validation replay",
        "feature_names": [
            "intercept",
            "log_question_length",
            "log_top_score",
            "relative_score_gap",
            "log_score_per_word",
        ],
        "results": results,
        "experimental_checkpoints": variants["scaled_context"]["checkpoints"],
        "training_action_counts": {
            name: [
                {"seed": c["seed"], "counts": c["counts"]}
                for c in result["checkpoints"]
            ]
            for name, result in variants.items()
        },
    }
    return summary, runs, decisions, curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", default="reports/rl/reward-table.json")
    parser.add_argument("--out", default="reports/rl-context")
    args = parser.parse_args()
    table, out = Path(args.table), Path(args.out)
    if out.resolve() in {
        table.parent.resolve(),
        Path("reports/rl-mitigation").resolve(),
    }:
        raise ValueError("use a separate output directory")
    summary, runs, decisions, curves = compare(
        json.loads(table.read_text(encoding="utf-8"))
    )
    source_summary = json.loads(
        (table.parent / "summary.json").read_text(encoding="utf-8")
    )
    summary["settings"] = source_summary["settings"]
    checkpoints = summary.pop("experimental_checkpoints")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "checkpoints.json").write_text(
        json.dumps(checkpoints, indent=2), encoding="utf-8"
    )
    write_csv(out / "seed-results.csv", runs)
    write_csv(out / "decisions.csv", decisions)
    write_csv(out / "learning-curves.csv", curves)
    for r in summary["results"]:
        if r["policy"] == "linucb":
            print(
                r["experiment"],
                "reward",
                round(r["mean_reward"], 4),
                "coverage",
                round(r["coverage"], 4),
                "proxy accuracy",
                r["proxy_accuracy"],
                "false abstention",
                r["false_abstention"],
                "correct abstention",
                r["correct_abstention"],
                "actions",
                r["action_counts"],
            )


if __name__ == "__main__":
    main()
