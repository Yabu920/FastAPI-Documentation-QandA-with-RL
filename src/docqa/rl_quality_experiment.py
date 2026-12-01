"""Recollect actual development/validation answers with improved lexical RAG."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Config
from .pipeline import DocQAPipeline
from .questions import load_questions
from .rl import ACTIONS
from .rl_context_experiment import rescale
from .rl_evaluate import collect, replay, summarise, write_csv
from .rl_quality import build_quality_pipeline


def compare(pipeline, questions, penalty=0.0001):
    subset = [q for q in questions if q.split in ("dev", "val")]
    improved = build_quality_pipeline(pipeline.cfg.copy(), pipeline.chunks)
    variants = {"original_rag": pipeline, "evidence_rag": improved}
    summary = {
        "evaluation_split": "val",
        "test_used": False,
        "seeds": list(range(5)),
        "epochs": 20,
        "reward_changed": False,
        "penalty": penalty,
        "evidence": "Actual new extractive outputs; strict labelled proxy; validation only",
        "results": [],
        "fixed_arms": [],
        "oracle_diagnostic": [],
    }
    predictions, runs, curves, decisions = [], [], [], []
    for name, system in variants.items():
        rows = collect(system, subset, penalty)
        scaled, _scaler = rescale(rows)
        result = replay(scaled, evaluation_splits=("val",))
        for source, target in (
            (result["results"], summary["results"]),
            (result["runs"], runs),
            (result["curves"], curves),
            (result["decisions"], decisions),
        ):
            target.extend(dict(experiment=name, **r) for r in source)
        predictions.extend(dict(experiment=name, **r) for r in rows)
        for split in ("dev", "val"):
            for action in ACTIONS:
                arm = [r for r in rows if r["split"] == split and r["action"] == action]
                summary["fixed_arms"].append(
                    dict(
                        experiment=name,
                        split=split,
                        action=action,
                        correct_count=sum(r["proxy_correct"] for r in arm),
                        questions=len(arm),
                        **summarise(arm),
                    )
                )
            group = [r for r in rows if r["split"] == split]
            ids = sorted({r["id"] for r in group})
            best = [
                max((r for r in group if r["id"] == q), key=lambda r: r["reward"])
                for q in ids
            ]
            summary["oracle_diagnostic"].append(
                dict(
                    experiment=name, split=split, hindsight_only=True, **summarise(best)
                )
            )
    return summary, predictions, runs, curves, decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="reports/rl-quality")
    args = parser.parse_args()
    out = Path(args.out)
    protected = [
        Path(p).resolve()
        for p in ("reports/rl", "reports/rl-context", "reports/rl-mitigation")
    ]
    if any(
        out.resolve() == p or p in out.resolve().parents or out.resolve() in p.parents
        for p in protected
    ):
        raise ValueError("use a separate output directory")
    cfg = Config.load("configs/rl-offline.json")
    pipeline = DocQAPipeline.from_config(cfg)
    _, questions = load_questions(cfg.resolve(cfg.evaluation.questions_path))
    summary, predictions, runs, curves, decisions = compare(pipeline, questions)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "reward-table.json").write_text(
        json.dumps(predictions, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_csv(out / "seed-results.csv", runs)
    write_csv(out / "decisions.csv", decisions)
    write_csv(out / "learning-curves.csv", curves)
    for row in summary["results"]:
        if row["policy"] == "linucb":
            print(
                row["experiment"],
                "reward",
                round(row["mean_reward"], 4),
                "coverage",
                round(row["coverage"], 4),
                "accuracy",
                row["proxy_accuracy"],
                "false abstention",
                row["false_abstention"],
                "correct abstention",
                row["correct_abstention"],
            )
    for row in summary["fixed_arms"]:
        print(
            row["experiment"],
            row["split"],
            "k",
            row["action"],
            "correct",
            row["correct_count"],
            "/",
            row["questions"],
            "reward",
            round(row["mean_reward"], 4),
        )


if __name__ == "__main__":
    main()
