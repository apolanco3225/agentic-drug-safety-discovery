"""Reranking the retrieved docs for usefulness to drug repurposing.

LLM-first but never LLM-dependent: a deterministic heuristic seeds the prompt, backfills
whatever the model drops, and takes over entirely if the call fails. The output is always
a reordered subset of the input, which is what keeps the PMID whitelist sound.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence

from .documents import Doc, haystack, mesh_terms, query_tokens, recency, similarity, text_of
from .llm import chat_json

#: Therapeutic / trial language: what a repurposing search is actually looking for.
THERAPEUTIC_RE = re.compile(
    r"\b(repurpos\w*|repositioning|inhibitor|agonist|antagonist|treatment with|"
    r"administration of|randomi[sz]ed|clinical trial|phase\s*(?:i|ii|iii|1|2|3)\b)",
    re.I,
)

#: Heuristic blend. Similarity dominates; the rest break ties the way this task wants.
HEURISTIC_WEIGHTS = {"similarity": 0.60, "coverage": 0.20, "recency": 0.12, "therapeutic": 0.08}

_RERANK_SYSTEM = (
    "You are a biomedical literature reranker. Respond with strict JSON "
    '{"ordered_ids": [...]} and nothing else. Never invent ids.'
)
_RERANK_INSTRUCTION = (
    "Rank these biomedical abstracts by how useful they are for finding DRUG REPURPOSING "
    "candidates for the query disease. Prefer documents that name specific drugs/substances, "
    "report an outcome in a defined model (human/animal/in vitro), and are recent. "
    "Return ONLY ids from the input."
)


def _heuristic_score(doc: Doc, tokens: Sequence[str]) -> float:
    hay = haystack(doc)
    coverage = (sum(1 for t in tokens if t in hay) / len(tokens)) if tokens else 0.0
    therapeutic = 1.0 if THERAPEUTIC_RE.search(text_of(doc)) else 0.0
    w = HEURISTIC_WEIGHTS
    return (
        w["similarity"] * similarity(doc)
        + w["coverage"] * coverage
        + w["recency"] * recency(doc)
        + w["therapeutic"] * therapeutic
    )


def heuristic_rank(query: str, docs: Sequence[Doc]) -> List[Doc]:
    """Deterministic ranking over the retrieval signals; ties break on doc id."""
    tokens = query_tokens(query)
    return sorted(docs, key=lambda d: (-_heuristic_score(d, tokens), str(d.get("id"))))


def _llm_ordering(query: str, docs: Sequence[Doc]) -> List[str]:
    """Ask the model for an id ordering. Any failure yields an empty ordering."""
    payload: Dict[str, Any] = {
        "query": query,
        "instruction": _RERANK_INSTRUCTION,
        "docs": [
            {
                "id": str(d.get("id")),
                "year": (d.get("metadata") or {}).get("year"),
                "mesh": mesh_terms(d)[:10],
                "snippet": text_of(d).replace("\n", " ")[:500],
            }
            for d in docs
        ],
        "response_schema": {"ordered_ids": ["<doc id>", "..."]},
    }
    try:
        resp = chat_json(system=_RERANK_SYSTEM, user=str(payload), temperature=0.0)
    except Exception as exc:
        print(f"[rerank] LLM rerank failed, using the heuristic order: {exc}")
        return []
    return [str(i) for i in (resp.get("ordered_ids") or [])]


def rerank_docs(query: str, docs: Sequence[Doc], top_k: int | None = None) -> List[Doc]:
    """Reorder `docs` by usefulness for `query`, returning at most `top_k` of them.

    Invariant: every returned doc came from `docs`, so the citation whitelist derived
    from the result can never widen.
    """
    if not docs:
        return []
    limit = int(top_k) if top_k and int(top_k) > 0 else len(docs)

    by_id = {str(d.get("id")): d for d in docs}
    fallback = heuristic_rank(query, docs)

    ordered: List[Doc] = []
    seen: set[str] = set()
    for doc_id in _llm_ordering(query, fallback):
        if doc_id in by_id and doc_id not in seen:
            ordered.append(by_id[doc_id])
            seen.add(doc_id)

    for doc in fallback:                      # backfill whatever the model dropped
        doc_id = str(doc.get("id"))
        if doc_id not in seen:
            ordered.append(doc)
            seen.add(doc_id)

    return ordered[:limit]
