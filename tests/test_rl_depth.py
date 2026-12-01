from concurrent.futures import ThreadPoolExecutor

import pytest

from docqa.config import Config
from docqa.pipeline import DocQAPipeline


def test_depth_overrides_are_isolated():
    cfg = Config.load("configs/rl-offline.json")
    pipeline = DocQAPipeline.from_config(cfg)
    question = "How do I make a query parameter optional?"
    original = pipeline.answer(question)
    assert original.settings["top_k"] == 5
    assert original.settings["passages_for_generation"] == 3
    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(lambda k: pipeline.answer(question, k=k), (1, 3, 5)))
    for k, record in zip((1, 3, 5), records):
        assert record.settings["top_k"] == k
        assert record.settings["passages_for_generation"] == k
        assert len(record.passages) == k
        assert record.passages == records[-1].passages[:k]
    assert cfg.generation.passages_for_generation == 3
    assert cfg.retrieval.top_k == 5
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            pipeline.retrieve(question, invalid)
        with pytest.raises(ValueError):
            pipeline.answer(question, k=invalid)
