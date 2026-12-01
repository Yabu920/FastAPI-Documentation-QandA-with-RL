from copy import deepcopy

from docqa.rl import ACTIONS
from docqa.rl_mitigation import alternative_rows, compare


def test_mitigation_preserves_original_and_excludes_test():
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
                        "reward": 0.0 if arm == 0 else 1.0,
                        "abstained": arm == 0,
                        "answerable": i == 0,
                        "proxy_correct": arm != 0 and i == 0,
                        "tokens": arm * 10,
                    }
                )
    saved = deepcopy(rows)
    alternate = alternative_rows(rows)
    assert all(r["split"] != "test" for r in alternate)
    assert (
        next(r for r in alternate if r["id"] == "dev-0" and r["action"] == 0)["reward"]
        == -2
    )
    assert (
        next(r for r in alternate if r["id"] == "dev-1" and r["action"] == 0)["reward"]
        == 0
    )
    result = compare(rows)
    assert rows == saved
    assert result == compare([r for r in rows if r["split"] != "test"])
    assert result[0]["test_used"] is False
    assert len(result[1]) == 50
