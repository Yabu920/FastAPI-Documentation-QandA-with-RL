from copy import deepcopy

from docqa.rl import ACTIONS
from docqa.rl_evaluate import replay


def test_replay_has_no_held_out_updates():
    rows = []
    for split in ("dev", "val", "test"):
        for i in range(2):
            for arm in ACTIONS:
                rows.append(
                    {
                        "id": f"{split}-{i}",
                        "split": split,
                        "action": arm,
                        "features": [1, 0.2, 0.3, 0.4, 1],
                        "reward": 1.0 if arm == 3 else -1.0,
                        "abstained": arm == 0,
                        "answerable": True,
                        "proxy_correct": arm == 3,
                        "tokens": arm * 10,
                    }
                )
    result = replay(rows, seeds=range(3), epochs=4)
    changed = deepcopy(rows)
    for row in changed:
        if row["split"] != "dev":
            row["reward"] *= -100
    other = replay(changed, seeds=range(3), epochs=4)
    assert result["checkpoints"] == other["checkpoints"]
    assert result["best_fixed_dev"] == other["best_fixed_dev"] == 3
    assert all(sum(c["counts"]) == 8 for c in result["checkpoints"])
    assert len(result["results"]) == 10
    assert result == replay(rows, seeds=range(3), epochs=4)


def test_collect_actual_rag_outputs_and_token_cost(tiny_chunks):
    from docqa.config import Config
    from docqa.pipeline import DocQAPipeline
    from docqa.questions import Question
    from docqa.rl_evaluate import collect

    cfg = Config.load("configs/rl-offline.json")
    pipeline = DocQAPipeline.from_config(cfg, chunks=tiny_chunks)
    question = Question(
        "test-real-collection",
        "How do I make a query parameter optional?",
        "direct",
        "dev",
        "answerable",
        answer_keywords=[["None"]],
        relevant_sources=["tutorial/query-params.md"],
    )
    rows = collect(pipeline, [question], 0.0001)
    assert [r["action"] for r in rows] == list(ACTIONS)
    assert all(r["tokens"] > 0 for r in rows if r["action"])
    assert all(
        r["token_kind"] == "estimated_prompt_output_tokens" for r in rows if r["action"]
    )
    assert rows[-1]["abstained"] and rows[-1]["tokens"] == 0
    assert rows[-1]["reward"] == 0
    assert rows[-1]["token_kind"] == "no_generation"
