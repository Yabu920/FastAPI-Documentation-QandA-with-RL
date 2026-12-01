import numpy as np
import pytest

from docqa.pipeline import AnswerRecord
from docqa.questions import Question
from docqa.rl import FEATURE_DIM, LinUCB, context_features, reward


def test_selected_arm_update_and_checkpoint():
    learner = LinUCB(seed=42)
    x = np.ones(FEATURE_DIM)
    learner.update(3, x, 1.0)
    assert learner.counts.tolist() == [0, 1, 0, 0]
    assert learner.select(x, explore=False) == 3
    assert np.allclose(learner.A[1], np.eye(FEATURE_DIM) + np.outer(x, x))
    assert np.allclose(learner.A[0], np.eye(FEATURE_DIM))
    restored = LinUCB.from_checkpoint(learner.checkpoint())
    assert restored.select(x, explore=False) == 3
    with pytest.raises(ValueError):
        learner.update(3, x, float("nan"))


def test_context_and_reward():
    assert context_features("What is X?", []).shape == (FEATURE_DIM,)
    q = Question(
        "q",
        "What is X?",
        "direct",
        "dev",
        "answerable",
        answer_keywords=[["X"]],
        relevant_sources=["a.md"],
    )
    record = AnswerRecord(
        q.question,
        "X",
        False,
        None,
        "X",
        citations=[{"source": "a.md"}],
        sentences=[{"supported": True}],
    )
    assert reward(record, q, 100)[0] == pytest.approx(0.99)
    record.answer = "Y"
    assert reward(record, q, 100)[0] == pytest.approx(-2.01)
    record.abstained = True
    assert reward(record, q, 0)[0] == 0
