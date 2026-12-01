"""Experimental evidence-aware lexical retrieval and extractive answering.

No labelled question data is used in retrieval or generation.
The ordinary Class 2 pipeline and recorded Class 3 policies are unchanged.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .generation.grounding import content_tokens, split_sentences
from .retrieval.base import RetrievedChunk
from .retrieval.bm25 import BM25Retriever


def terms(text):
    result = set()
    for term in content_tokens(text):
        if term == "fastapi":
            continue
        if "_" not in term and len(term) > 4:
            if term.endswith("ies"):
                term = term[:-3] + "y"
            elif term.endswith("s") and not term.endswith(("ss", "us", "is")):
                term = term[:-1]
        result.add(term)
    return result


class EvidenceRetriever:
    name = "bm25_evidence_rerank"

    def __init__(self, chunks, k1=1.5, b=0.75):
        self.base = BM25Retriever(chunks, k1=k1, b=b)
        self.chunks = chunks
        self.headings = [terms(c.heading_path + " " + c.source) for c in chunks]
        self.contents = [terms(c.text) for c in chunks]
        df = Counter(t for h, c in zip(self.headings, self.contents) for t in h | c)
        self.weights = {
            t: math.log(1 + (len(chunks) - n + 0.5) / (n + 0.5)) for t, n in df.items()
        }

    def weight(self, term):
        return self.weights.get(term, math.log(1 + 2 * len(self.chunks)))

    def coverage(self, query, candidate):
        denom = sum(self.weight(t) for t in query)
        return sum(self.weight(t) for t in query & candidate) / denom if denom else 0.0

    def search(self, query, k):
        q = terms(query)
        if not q or k <= 0:
            return []
        raw = self.base.scores(" ".join(sorted(content_tokens(query) - {"fastapi"})))
        top = float(np.max(raw))
        norm = raw / top if top > 0 else raw
        scores = np.array(
            [
                0.50 * norm[i]
                + 0.30 * self.coverage(q, c | h)
                + 0.20 * self.coverage(q, h)
                for i, (c, h) in enumerate(zip(self.contents, self.headings))
            ]
        )
        order = np.lexsort((np.arange(len(scores)), -scores))
        return [
            RetrievedChunk(self.chunks[i], float(scores[i]), rank)
            for rank, i in enumerate(order[: min(k, len(order))], 1)
            if scores[i] > 0
        ]


class EvidenceExtractor:
    name = "extractive_evidence"
    model_name = "none (evidence extractive)"

    def __init__(self, retriever, max_sentences=2):
        self.retriever = retriever
        self.max_sentences = max_sentences

    def generate(self, question, passages):
        q = terms(question)
        if not q:
            return "I don't know."
        candidates = []
        seen = set()
        for passage in passages:
            heading = terms(passage.chunk.heading_path)
            for sentence in split_sentences(passage.chunk.text):
                sentence = sentence.strip()
                if len(sentence.split()) < 4 or sentence.startswith(
                    ("#", "|", chr(96) * 3)
                ):
                    continue
                key = " ".join(sentence.lower().split())
                if key in seen:
                    continue
                seen.add(key)
                st = terms(sentence)
                direct = self.retriever.coverage(q, st)
                if direct <= 0:
                    continue
                specificity = len(q & st) / max(1, len(st))
                score = (
                    0.65 * direct
                    + 0.10 * specificity
                    + 0.15 * self.retriever.coverage(q, heading)
                    + 0.10 / passage.rank
                )
                candidates.append((score, sentence, st))
        if not candidates:
            return "I don't know."
        candidates.sort(key=lambda x: -x[0])
        selected = [candidates.pop(0)]
        covered = selected[0][2] & q
        while candidates and len(selected) < self.max_sentences:

            def utility(candidate, covered=covered):
                score, _, st = candidate
                novelty = self.retriever.coverage(q, st - covered)
                overlap = max(
                    len(st & old[2]) / max(1, len(st | old[2])) for old in selected
                )
                return score + 0.25 * novelty - 0.30 * overlap

            best = max(candidates, key=utility)
            if utility(best) < 0.15:
                break
            candidates.remove(best)
            selected.append(best)
            covered |= best[2] & q
        return " ".join(s for _, s, _ in selected)


def build_quality_pipeline(cfg, chunks):
    from .pipeline import DocQAPipeline

    retriever = EvidenceRetriever(chunks, cfg.retrieval.bm25_k1, cfg.retrieval.bm25_b)
    return DocQAPipeline(cfg, chunks, retriever, EvidenceExtractor(retriever))
