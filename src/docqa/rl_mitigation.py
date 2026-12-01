"""Validation-only follow-up to the original all-abstain failure.

The original reward table and test report remain unchanged. This experiment
uses only development and validation rows and does not publish a new deployed
checkpoint. No claim of improvement is made until results are inspected.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .rl import ACTIONS
from .rl_evaluate import replay, summarise, write_csv


def alternative_rows(rows):
    # A false abstention is as undesirable as an incorrect answer before
    # cost. Correct abstention still has zero base reward. Apply only to
    # the separate mitigation reward, not the assignment's original reward.
    return [
        dict(
            row,
            reward=row["reward"] - 2.0 * int(row["answerable"] and row["abstained"]),
        )
        for row in rows
        if row["split"] in ("dev", "val")
    ]


def compare(rows):
    original = [r for r in rows if r["split"] in ("dev", "val")]
    guarded = alternative_rows(original)
    original_lookup = {(r["id"], r["action"]): r for r in original}
    guarded_lookup = {(r["id"], r["action"]): r for r in guarded}
    experiments = {
        "original": replay(original, evaluation_splits=("val",)),
        "false_abstention_penalty": replay(guarded, evaluation_splits=("val",)),
    }
    paired = []
    for name, result in experiments.items():
        for run in result["runs"]:
            selected = [
                d
                for d in result["decisions"]
                if d["seed"] == run["seed"] and d["policy"] == run["policy"]
            ]
            old = summarise([original_lookup[d["id"], d["action"]] for d in selected])
            new = summarise([guarded_lookup[d["id"], d["action"]] for d in selected])
            paired.append(
                {
                    "experiment": name,
                    "seed": run["seed"],
                    "policy": run["policy"],
                    "original_reward": old["mean_reward"],
                    "alternative_reward": new["mean_reward"],
                    "coverage": old["coverage"],
                    "proxy_accuracy": old["proxy_accuracy"],
                    "false_abstention": old["false_abstention"],
                    "correct_abstention": old["correct_abstention"],
                    "mean_tokens": old["mean_tokens"],
                }
            )
    results = []
    for name in experiments:
        for policy in sorted({r["policy"] for r in paired}):
            group = [
                r for r in paired if r["experiment"] == name and r["policy"] == policy
            ]
            result = {"experiment": name, "policy": policy, "seeds": len(group)}
            for field in (
                "original_reward",
                "alternative_reward",
                "coverage",
                "proxy_accuracy",
                "false_abstention",
                "correct_abstention",
                "mean_tokens",
            ):
                values = [r[field] for r in group if r[field] is not None]
                result[field] = float(np.mean(values)) if values else None
                result[field + "_sd"] = (
                    float(np.std(values, ddof=1)) if len(values) > 1 else None
                )
            results.append(result)
    dev = [r for r in original if r["split"] == "dev"]
    diagnostics = []
    for action in ACTIONS:
        arm = [r for r in dev if r["action"] == action]
        diagnostics.append(dict(action=action, questions=len(arm), **summarise(arm)))
    return {
        "evaluation_split": "val",
        "test_used": False,
        "description": "Exploratory validation-only mitigation; original held-out test report retained.",
        "alternative_false_abstention_penalty": 2.0,
        "dev_diagnostics": diagnostics,
        "results": results,
    }, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", default="reports/rl/reward-table.json")
    parser.add_argument("--out", default="reports/rl-mitigation")
    args = parser.parse_args()
    table = Path(args.table)
    out = Path(args.out)
    if out.resolve() == table.parent.resolve():
        raise ValueError("Use a separate directory for mitigation evidence")
    rows = json.loads(table.read_text(encoding="utf-8"))
    summary, paired = compare(rows)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(out / "seed-results.csv", paired)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
