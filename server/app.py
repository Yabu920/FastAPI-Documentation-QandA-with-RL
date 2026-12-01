"""Optional thin HTTP API around the docqa pipeline, plus the static demo page.

Run from the repository root:

    uvicorn server.app:app --reload --port 8000

Then open http://127.0.0.1:8000/ for the demo page, or POST to /ask:

    curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
        -d '{"question": "How do I make a query parameter optional?"}'

The pipeline is loaded once at startup from DOCQA_CONFIG (default configs/default.json).
This server is not needed for evaluation; `python -m docqa ask` covers the CLI path.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from docqa.config import Config
from docqa.errors import DocQAError, EmptyQuestionError
from docqa.pipeline import DocQAPipeline
from docqa.rl import LinUCB, context_features, perform_action, token_cost
from docqa.rl_context_experiment import scaled_features

CLIENT_DIR = Path(__file__).resolve().parents[1] / "client"


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="A natural-language question about FastAPI",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        question = value.strip()

        if not question:
            raise ValueError("Question cannot be empty")

        return question


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = Config.load(os.environ.get("DOCQA_CONFIG", "configs/default.json"))
    app.state.pipeline = DocQAPipeline.from_config(cfg)
    app.state.settings = cfg.to_dict()
    yield
    app.state.pipeline = None


app = FastAPI(title="FastAPI Documentation Q&A", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    p = app.state.pipeline
    return {
        "status": "ok",
        "chunks": len(p.chunks),
        "retriever": p.retriever.name,
        "generator": p.generator.name,
        "model": p.generator.model_name,
    }


@app.post("/ask")
def ask(body: AskRequest) -> dict:
    try:
        record = app.state.pipeline.answer(body.question)
    except EmptyQuestionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except DocQAError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return record.to_dict()


def _rl_artifact(name: str):
    root = Path(__file__).resolve().parents[1]
    path = root / "reports" / "rl" / name
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Run python -m docqa.rl_evaluate before using adaptive mode.",
        ) from exc


@app.get("/rl/summary")
def rl_summary() -> dict:
    return _rl_artifact("summary.json")


@app.post("/rl/ask")
def adaptive_ask(body: AskRequest) -> dict:
    summary = _rl_artifact("summary.json")
    checkpoints = _rl_artifact("checkpoints.json")
    # The checkpoint is tied to the evaluation configuration. No online labels
    # or held-out rewards are used to update the deployed policy.
    if summary["settings"] != app.state.settings:
        raise HTTPException(
            status_code=409,
            detail="Start the server with the same config used for RL evaluation (configs/rl-offline.json by default).",
        )
    if not checkpoints:
        raise HTTPException(status_code=503, detail="No trained checkpoint available.")
    learner = LinUCB.from_checkpoint(checkpoints[0])
    pipeline = app.state.pipeline
    try:
        start = time.perf_counter()
        ranked = pipeline.retrieve(body.question, 5)
        rank_seconds = time.perf_counter() - start
        x = context_features(body.question, ranked)
        action = learner.select(x, explore=False)
        record = perform_action(pipeline, body.question, ranked, action)
        tokens, kind = token_cost(pipeline, body.question, ranked, action, record)
    except EmptyQuestionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except DocQAError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    payload = record.to_dict()
    payload["timings"]["retrieval"] = rank_seconds
    payload["rl"] = {
        "action": action,
        "context": x.tolist(),
        "seed": checkpoints[0]["seed"],
        "tokens": tokens,
        "token_kind": kind,
        "policy": "frozen_linucb",
    }
    return payload


def _context_artifact(name: str):
    root = Path(__file__).resolve().parents[1]
    try:
        return json.loads(
            (root / "reports" / "rl-context" / name).read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=503, detail="Run python -m docqa.rl_context_experiment first."
        ) from exc


@app.get("/rl/context/summary")
def context_summary() -> dict:
    return _context_artifact("summary.json")


@app.post("/rl/context/ask")
def experimental_ask(body: AskRequest) -> dict:
    """Research demo only; uses the predeclared seed 0 scaled-context policy."""
    summary = _context_artifact("summary.json")
    checkpoints = _context_artifact("checkpoints.json")
    if summary.get("settings") != app.state.settings:
        raise HTTPException(
            status_code=409,
            detail="Experimental checkpoint requires its original evaluation configuration.",
        )
    if (
        summary.get("test_used") is not False
        or summary.get("reward_changed") is not False
    ):
        raise HTTPException(status_code=409, detail="Unexpected experimental metadata.")
    checkpoint = next((c for c in checkpoints if c["seed"] == 0), None)
    if checkpoint is None:
        raise HTTPException(
            status_code=503, detail="Experimental seed 0 checkpoint unavailable."
        )
    learner = LinUCB.from_checkpoint(checkpoint)
    pipeline = app.state.pipeline
    try:
        start = time.perf_counter()
        ranked = pipeline.retrieve(body.question, 5)
        rank_seconds = time.perf_counter() - start
        scaler = summary["scaler"]
        x = scaled_features(
            body.question, [p.score for p in ranked], scaler["mean"], scaler["scale"]
        )
        action = learner.select(x, explore=False)
        record = perform_action(pipeline, body.question, ranked, action)
        tokens, kind = token_cost(pipeline, body.question, ranked, action, record)
    except EmptyQuestionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except DocQAError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    payload = record.to_dict()
    payload["timings"]["retrieval"] = rank_seconds
    payload["rl"] = {
        "action": action,
        "context": x.tolist(),
        "seed": 0,
        "tokens": tokens,
        "token_kind": kind,
        "policy": "experimental_scaled_context",
        "warning": "Validation-only research policy. Low proxy accuracy; not a reliable answer source.",
    }
    return payload


QUALITY_SUMMARY_PATH = (
    Path(__file__).resolve().parents[1] / "reports" / "rl-quality" / "summary.json"
)


@app.get("/rl/quality/summary")
def quality_summary() -> dict:
    try:
        data = json.loads(QUALITY_SUMMARY_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=503, detail="Run python -m docqa.rl_quality_experiment first."
        ) from exc
    if (
        not isinstance(data, dict)
        or data.get("evaluation_split") != "val"
        or data.get("test_used") is not False
        or data.get("reward_changed") is not False
        or not isinstance(data.get("results"), list)
    ):
        raise HTTPException(
            status_code=503, detail="Invalid quality experiment summary."
        )
    return data


if CLIENT_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(CLIENT_DIR), html=True), name="client")
