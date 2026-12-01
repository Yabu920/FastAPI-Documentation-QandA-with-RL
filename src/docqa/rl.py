"""Disjoint LinUCB and labelled offline feedback for adaptive RAG."""

from __future__ import annotations

import math
import re

import numpy as np

from .evaluate_answers import score_record
from .generation.prompt import build_prompt
from .pipeline import ABSTAIN_MESSAGE, AnswerRecord

ACTIONS = (1, 3, 5, 0)
FEATURE_DIM = 5


def context_features(question, ranked):
    """Only observable information, never evaluation labels."""
    scores = [float(p.score) for p in ranked]
    top = scores[0] if scores else 0.0
    gap = top - scores[1] if len(scores) > 1 else top
    return np.array(
        [
            1.0,
            min(len(question.split()) / 40, 1.0),
            math.tanh(top),
            math.tanh(gap),
            min(len(ranked) / 5, 1.0),
        ]
    )


class LinUCB:
    def __init__(self, alpha=0.5, seed=0):
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("invalid alpha")
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        self.A = np.repeat(np.eye(FEATURE_DIM)[None, :, :], len(ACTIONS), axis=0)
        self.b = np.zeros((len(ACTIONS), FEATURE_DIM))
        self.counts = np.zeros(len(ACTIONS), dtype=int)

    @staticmethod
    def features(x):
        x = np.asarray(x, dtype=float)
        if x.shape != (FEATURE_DIM,) or not np.isfinite(x).all():
            raise ValueError("invalid context")
        return x

    def select(self, x, explore=True):
        x = self.features(x)
        scores = []
        for A, b in zip(self.A, self.b):
            ax = np.linalg.solve(A, x)
            bonus = self.alpha * math.sqrt(max(0.0, x @ ax)) if explore else 0
            scores.append(float(b @ ax + bonus))
        best = np.flatnonzero(np.isclose(scores, max(scores), atol=1e-12, rtol=0))
        index = int(self.rng.choice(best)) if explore else int(best[0])
        return ACTIONS[index]

    def update(self, action, x, reward):
        x = self.features(x)
        if (
            isinstance(action, bool)
            or action not in ACTIONS
            or not math.isfinite(reward)
        ):
            raise ValueError("invalid action or reward")
        i = ACTIONS.index(action)
        self.A[i] += np.outer(x, x)
        self.b[i] += reward * x
        self.counts[i] += 1

    def checkpoint(self):
        return {
            "alpha": self.alpha,
            "A": self.A.tolist(),
            "b": self.b.tolist(),
            "counts": self.counts.tolist(),
        }

    @classmethod
    def from_checkpoint(cls, data):
        learner = cls(alpha=data["alpha"])
        learner.A = np.asarray(data["A"], dtype=float)
        learner.b = np.asarray(data["b"], dtype=float)
        learner.counts = np.asarray(data["counts"], dtype=int)
        if (
            learner.A.shape != (4, FEATURE_DIM, FEATURE_DIM)
            or learner.b.shape != (4, FEATURE_DIM)
            or learner.counts.shape != (4,)
        ):
            raise ValueError("invalid checkpoint")
        return learner


def perform_action(pipeline, question, ranked, action):
    if action == 0:
        return AnswerRecord(
            question=question,
            answer=ABSTAIN_MESSAGE,
            abstained=True,
            abstain_reason="learner chose abstain",
            raw_answer="",
            retriever=pipeline.retriever.name,
            generator=pipeline.generator.name,
            model=pipeline.generator.model_name,
            timings={"retrieval": 0.0, "generation": 0.0},
            settings={"top_k": 0, "passages_for_generation": 0},
        )
    if action not in ACTIONS:
        raise ValueError("unknown action")
    return pipeline.answer(question, k=action, ranked=ranked)


def token_cost(pipeline, question, ranked, action, record):
    if not action or (
        not record.raw_answer and not record.timings.get("generation", 0)
    ):
        return 0, "no_generation"
    passages = ranked[:action]
    gen = pipeline.generator
    if hasattr(gen, "_prompt_ids") and hasattr(gen, "tokenizer"):
        ids = gen._prompt_ids(question, passages)["input_ids"]
        output = gen.tokenizer.encode(record.raw_answer, add_special_tokens=False)
        return int(ids.numel()) + len(output), "hf_input_plus_retokenized_output"
    text = build_prompt(
        question, passages, include_code=pipeline.cfg.generation.include_code_in_prompt
    )
    return len(
        re.findall(r"\w+|[^\w\s]", text + " " + record.raw_answer)
    ), "estimated_prompt_output_tokens"


def reward(record, question, tokens, penalty=0.0001, level="source"):
    """The correctness signal is a conservative labelled proxy, not a human rating."""
    if (
        not math.isfinite(penalty)
        or penalty < 0
        or not math.isfinite(tokens)
        or tokens < 0
    ):
        raise ValueError("invalid token penalty or count")
    metrics = score_record(record, question, level)
    correct = (
        not record.abstained
        and question.answerable
        and metrics["keyword_coverage"] == 1
        and metrics["citation_precision"] == 1
        and metrics["support_rate"] == 1
    )
    base = 0 if record.abstained else (1 if correct else -2)
    return base - penalty * tokens, bool(correct), metrics
