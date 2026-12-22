"""Evidencer — a confidence-gated RAG agent for drug-repurposing briefs.

The pipeline, in the order it runs::

    retrieval.retrieve_internal     top-k chunks from the local Chroma store
    retrieval.evaluate_retrieval    confidence in [0, 1]
    retrieval.fetch_live            live PubMed fetch + upsert, when confidence < tau
    rerank.rerank_docs              LLM reranking, heuristic fallback, subset invariant
    extraction.extract_candidates   structured candidates + guardrails
    scoring.rank_candidates         deterministic scoring and ranking
    agent.EvidenceAgent            the state machine that ties them together

Research tooling only — not medical advice. Every claim in a brief cites a PMID that
came from a retrieved document.
"""
from .agent import HallucinatedCitationError, RunArtifacts, EvidenceAgent
from .config import PROJECT_DIR, RetrievalCfg, ScoringCfg, Settings, load_settings
from .documents import allowed_pmids, merge_chunks, similarity, title_index
from .extraction import ExtractionResult, extract_candidates
from .rerank import heuristic_rank, rerank_docs
from .reporting import brief_to_markdown
from .retrieval import estimate_tau, evaluate_retrieval, fetch_live, retrieve_internal
from .schema import (
    CandidateDrug,
    CandidateEvidence,
    EvidenceContext,
    EvidenceItem,
    RepurposingBrief,
)
from .scoring import rank_candidates, score_breakdown, score_from_features

__all__ = [
    "PROJECT_DIR",
    "RetrievalCfg",
    "ScoringCfg",
    "Settings",
    "load_settings",
    "retrieve_internal",
    "evaluate_retrieval",
    "fetch_live",
    "estimate_tau",
    "rerank_docs",
    "heuristic_rank",
    "extract_candidates",
    "ExtractionResult",
    "score_from_features",
    "score_breakdown",
    "rank_candidates",
    "brief_to_markdown",
    "EvidenceAgent",
    "RunArtifacts",
    "HallucinatedCitationError",
    "allowed_pmids",
    "merge_chunks",
    "similarity",
    "title_index",
    "CandidateEvidence",
    "EvidenceContext",
    "CandidateDrug",
    "EvidenceItem",
    "RepurposingBrief",
]
