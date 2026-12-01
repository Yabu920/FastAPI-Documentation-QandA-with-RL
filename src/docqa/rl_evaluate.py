"""Collect real offline RAG outputs, then replay policies on labelled feedback."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .config import Config
from .pipeline import DocQAPipeline
from .questions import load_questions, validate_against_corpus
from .rl import ACTIONS, LinUCB, context_features, perform_action, reward, token_cost


def collect(pipeline, questions, penalty):
    rows = []
    for q in questions:
        start = perf_counter()
        ranked = pipeline.retrieve(q.question, 5)
        rank_seconds = perf_counter() - start
        x = context_features(q.question, ranked).tolist()
        for action in ACTIONS:
            start = perf_counter()
            record = perform_action(pipeline, q.question, ranked, action)
            seconds = perf_counter() - start
            tokens, kind = token_cost(pipeline, q.question, ranked, action, record)
            value, correct, metrics = reward(
                record, q, tokens, penalty, pipeline.cfg.evaluation.relevance_level
            )
            rows.append(
                {
                    "id": q.id,
                    "split": q.split,
                    "question": q.question,
                    "answerable": q.answerable,
                    "action": action,
                    "features": x,
                    "reward": value,
                    "proxy_correct": correct,
                    "abstained": record.abstained,
                    "tokens": tokens,
                    "token_kind": kind,
                    "rank_seconds": rank_seconds,
                    "action_seconds": seconds,
                    "metrics": metrics,
                    "prediction": record.to_dict(),
                }
            )
    return rows


def summarise(rows):
    def mean(field, subset=rows):
        return float(np.mean([r[field] for r in subset])) if subset else None

    answered = [r for r in rows if not r["abstained"]]
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    return {
        "mean_reward": mean("reward"),
        "coverage": len(answered) / len(rows),
        "proxy_accuracy": mean("proxy_correct", answered),
        "mean_tokens": mean("tokens"),
        "false_abstention": mean("abstained", answerable),
        "correct_abstention": mean("abstained", unanswerable),
        "action_counts": {str(a): sum(r["action"] == a for r in rows) for a in ACTIONS},
    }


def replay(
    rows,
    seeds=range(5),
    epochs=20,
    alpha=0.5,
    evaluation_splits=("val", "test"),
    balanced_warmup=False,
):
    evaluation_splits = tuple(evaluation_splits)
    if (
        not evaluation_splits
        or len(set(evaluation_splits)) != len(evaluation_splits)
        or not set(evaluation_splits) <= {"val", "test"}
    ):
        raise ValueError("evaluation splits must be val and/or test")
    seeds = list(seeds)
    if len(seeds) < 3 or len(set(seeds)) != len(seeds) or epochs < 1:
        raise ValueError("at least three distinct seeds and positive epochs required")
    if balanced_warmup and epochs < len(ACTIONS):
        raise ValueError("balanced warmup requires four or more epochs")
    table = {(r["id"], r["action"]): r for r in rows}
    if len(table) != len(rows):
        raise ValueError("duplicate reward table entries")
    ids = {
        s: sorted({r["id"] for r in rows if r["split"] == s})
        for s in ("dev", *evaluation_splits)
    }
    if not all(ids.values()) or len(set().union(*map(set, ids.values()))) != sum(
        map(len, ids.values())
    ):
        raise ValueError("nonempty disjoint development and evaluation splits required")
    if any(
        (q, a) not in table for subset in ids.values() for q in subset for a in ACTIONS
    ):
        raise ValueError("incomplete reward table")
    fixed = max(
        ACTIONS, key=lambda a: np.mean([table[q, a]["reward"] for q in ids["dev"]])
    )
    policies = {
        "linucb": None,
        "random": None,
        "cheapest_retrieval": 1,
        "best_fixed_dev": fixed,
        "always_abstain": 0,
    }
    curves, runs, checkpoints, decisions = [], [], [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        schedule = [str(q) for _ in range(epochs) for q in rng.permutation(ids["dev"])]
        learner = LinUCB(alpha=alpha, seed=seed)
        warmup = np.random.default_rng(seed + 2000).permutation(ACTIONS)
        for policy, arm in policies.items():
            total = 0.0
            random = np.random.default_rng(seed + 1000)
            for step, q in enumerate(schedule, 1):
                x = table[q, 1]["features"]
                if (
                    balanced_warmup
                    and policy == "linucb"
                    and step <= len(ACTIONS) * len(ids["dev"])
                ):
                    action = int(warmup[(step - 1) // len(ids["dev"])])
                else:
                    action = (
                        learner.select(x)
                        if policy == "linucb"
                        else int(random.choice(ACTIONS))
                        if policy == "random"
                        else arm
                    )
                row = table[q, action]
                if policy == "linucb":
                    learner.update(action, x, row["reward"])
                total += row["reward"]
                curves.append(
                    {
                        "seed": seed,
                        "policy": policy,
                        "step": step,
                        "action": action,
                        "reward": row["reward"],
                        "running_mean": total / step,
                    }
                )
            for split in evaluation_splits:
                selected = []
                for q in ids[split]:
                    x = table[q, 1]["features"]
                    action = (
                        learner.select(x, explore=False)
                        if policy == "linucb"
                        else int(random.choice(ACTIONS))
                        if policy == "random"
                        else arm
                    )
                    row = table[q, action]
                    selected.append(row)
                    decisions.append(
                        {
                            "seed": seed,
                            "policy": policy,
                            "split": split,
                            "id": q,
                            "action": action,
                            "reward": row["reward"],
                            "abstained": row["abstained"],
                        }
                    )
                runs.append(
                    dict(seed=seed, policy=policy, split=split, **summarise(selected))
                )
        checkpoints.append(dict(seed=seed, **learner.checkpoint()))
    aggregate = []
    for split in evaluation_splits:
        for policy in policies:
            subset = [r for r in runs if r["split"] == split and r["policy"] == policy]
            rec = {"split": split, "policy": policy, "seeds": len(subset)}
            for field in (
                "mean_reward",
                "coverage",
                "proxy_accuracy",
                "mean_tokens",
                "false_abstention",
                "correct_abstention",
            ):
                values = [r[field] for r in subset if r[field] is not None]
                rec[field] = float(np.mean(values)) if values else None
                rec[field + "_sd"] = (
                    float(np.std(values, ddof=1)) if len(values) > 1 else None
                )
            rec["action_counts"] = {
                str(a): sum(r["action_counts"][str(a)] for r in subset) for a in ACTIONS
            }
            aggregate.append(rec)
    return {
        "best_fixed_dev": fixed,
        "results": aggregate,
        "runs": runs,
        "curves": curves,
        "checkpoints": checkpoints,
        "decisions": decisions,
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_artifacts(out, rows, result, meta):
    out.mkdir(parents=True, exist_ok=True)
    for name, value in (
        ("reward-table", rows),
        ("summary", meta),
        ("checkpoints", result["checkpoints"]),
    ):
        (out / (name + ".json")).write_text(
            json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    write_csv(out / "learning-curves.csv", result["curves"])
    write_csv(out / "decisions.csv", result["decisions"])
    write_csv(out / "seed-results.csv", result["runs"])
    # One fixed, predeclared review sample; human ratings remain blank.
    sample = [r for r in rows if r["split"] == "test" and r["action"] != 0][:20]
    write_csv(
        out / "manual-review.csv",
        [
            {
                "id": r["id"],
                "action": r["action"],
                "question": r["question"],
                "answer": r["prediction"]["answer"],
                "proxy_correct": r["proxy_correct"],
                "reward": r["reward"],
                "citations": json.dumps(r["prediction"]["citations"]),
                "human_correct": "",
                "notes": "",
            }
            for r in sample
        ],
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for policy in sorted({r["policy"] for r in result["curves"]}):
        selected = [r for r in result["curves"] if r["policy"] == policy]
        steps = sorted({r["step"] for r in selected})
        plt.plot(
            steps,
            [
                np.mean([r["running_mean"] for r in selected if r["step"] == s])
                for s in steps
            ],
            label=policy,
        )
    plt.xlabel("Development rounds")
    plt.ylabel("Running mean reward (5 seeds)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "learning-curve.png", dpi=150)
    plt.close()
    held = [r for r in result["results"] if r["split"] == "test"]
    plt.bar(
        [r["policy"] for r in held],
        [r["mean_reward"] for r in held],
        yerr=[r["mean_reward_sd"] or 0 for r in held],
    )
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Held-out mean reward ± SD")
    plt.tight_layout()
    plt.savefig(out / "held-out-comparison.png", dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/rl-offline.json")
    parser.add_argument("--out", default="reports/rl")
    parser.add_argument("--penalty", type=float, default=0.0001)
    args = parser.parse_args()
    cfg = Config.load(args.config)
    pipeline = DocQAPipeline.from_config(cfg)
    _, questions = load_questions(cfg.resolve(cfg.evaluation.questions_path))
    issues = validate_against_corpus(questions, pipeline.chunks)
    if issues:
        raise ValueError("Dataset issues: " + "; ".join(issues))
    rows = collect(pipeline, questions, args.penalty)
    result = replay(rows)
    held = [r for r in result["results"] if r["split"] == "test"]
    adaptive = next(r for r in held if r["policy"] == "linucb")
    meta = {
        "retriever": pipeline.retriever.name,
        "generator": pipeline.generator.name,
        "model": pipeline.generator.model_name,
        "penalty": args.penalty,
        "seeds": list(range(5)),
        "settings": cfg.to_dict(),
        "epochs": 20,
        "evidence": "Actual offline RAG outputs; replayed labelled correctness proxy; estimated tokens for extractive mode.",
        "best_fixed_dev": result["best_fixed_dev"],
        "results": result["results"],
        "warnings": ["High false abstention: reward may encourage silence"]
        if adaptive["false_abstention"] is not None
        and adaptive["false_abstention"] > 0.5
        else [],
    }
    write_artifacts(Path(args.out), rows, result, meta)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
