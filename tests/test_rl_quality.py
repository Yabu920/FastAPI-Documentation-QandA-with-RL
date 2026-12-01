from docqa.config import Config
from docqa.pipeline import DocQAPipeline
from docqa.questions import Question
from docqa.rl_quality import (
    EvidenceExtractor,
    EvidenceRetriever,
    build_quality_pipeline,
)
from docqa.rl_quality_experiment import compare


def test_evidence_rank_and_verbatim_extraction(tiny_chunks):
    retriever = EvidenceRetriever(tiny_chunks)
    question = "How do I make a query parameter optional?"
    results = retriever.search(question, 5)
    assert results[0].chunk.section == "Optional parameters"
    assert retriever.search(question, 1) == results[:1]
    assert retriever.search("zzzzunknownword", 5) == []
    answer = EvidenceExtractor(retriever, max_sentences=1).generate(
        question, results[:1]
    )
    assert "None" in answer
    assert answer in results[0].chunk.text
    cfg = Config.load("configs/rl-offline.json")
    pipeline = build_quality_pipeline(cfg, tiny_chunks)
    record = pipeline.answer(question, k=1)
    assert not record.abstained
    assert record.citations
    assert all(c["chunk_id"] == results[0].chunk.id for c in record.citations)


def test_quality_experiment_excludes_heldout_and_preserves_pipeline(tiny_chunks):
    cfg = Config.load("configs/rl-offline.json")
    pipeline = DocQAPipeline.from_config(cfg, chunks=tiny_chunks)
    questions = [
        Question(
            "d",
            "How do I make a query parameter optional?",
            "direct",
            "dev",
            "answerable",
            answer_keywords=[["None"]],
            relevant_sources=["tutorial/query-params.md"],
        ),
        Question(
            "v",
            "How do I require a query parameter?",
            "direct",
            "val",
            "answerable",
            answer_keywords=[["required"]],
            relevant_sources=["tutorial/query-params.md"],
        ),
        Question("t", "zzzz unknown", "direct", "test", "insufficient_evidence"),
    ]
    original = pipeline.generator.name
    summary, rows, _, _, _ = compare(pipeline, questions)
    assert len(rows) == 16
    assert all(r["split"] != "test" for r in rows)
    assert summary["test_used"] is False
    assert summary["reward_changed"] is False
    assert pipeline.generator.name == original
    assert len(summary["results"]) == 10
