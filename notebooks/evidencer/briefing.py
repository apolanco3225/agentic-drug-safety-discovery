"""Turning scored candidates into a cited brief.

Citations are built from the retrieved documents, never from the model: the LLM only
writes prose, and only about snippets it was handed.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Sequence

from .config import Settings
from .documents import (
    Doc,
    doc_title,
    mentions_drug,
    pmid_of,
    snippet_around_drug,
    text_of,
    year_of,
)
from .llm import chat_json
from .schema import EvidenceItem

MAX_CITATIONS = 3
SNIPPET_CHARS = 400
MAX_NARRATIVE_SNIPPETS = 6
NARRATIVE_SNIPPET_CHARS = 900


# --------------------------------------------------------------------------
# Citations
# --------------------------------------------------------------------------

def _evidence_item(doc: Doc, pmid: str, snippet: str, titles: Mapping[str, str] | None) -> EvidenceItem:
    return EvidenceItem(
        pmid=pmid,
        title=doc_title(doc, titles),
        year=year_of(doc),
        snippet=snippet,
        url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
    )


def pick_citations(
    drug: str,
    docs: Sequence[Doc],
    max_cites: int = MAX_CITATIONS,
    titles: Mapping[str, str] | None = None,
    fallback_pmids: Iterable[str] = (),
) -> List[EvidenceItem]:
    """Up to `max_cites` citations for `drug`, drawn only from `docs`.

    A doc supports the drug when its name (or a component of a fixed-dose combo) appears
    in the text or MeSH terms. Docs keep their reranked order, so the strongest evidence
    is cited first, and each PMID is cited once.

    If no doc names the drug, `fallback_pmids` (the candidate's own whitelisted PMIDs)
    are cited instead, so a scored candidate is never left uncited.
    """
    citations: List[EvidenceItem] = []
    seen: set[str] = set()

    for doc in docs:
        if len(citations) >= max_cites:
            return citations
        pmid = pmid_of(doc)
        if not pmid or pmid in seen or not mentions_drug(drug, doc):
            continue
        seen.add(pmid)
        citations.append(
            _evidence_item(doc, pmid, snippet_around_drug(drug, doc, SNIPPET_CHARS), titles)
        )

    if citations:
        return citations

    wanted = {str(p) for p in fallback_pmids}
    for doc in docs:
        if len(citations) >= max_cites:
            break
        pmid = pmid_of(doc)
        if pmid in wanted and pmid not in seen:
            seen.add(pmid)
            snippet = text_of(doc).replace("\n", " ")[:SNIPPET_CHARS]
            citations.append(_evidence_item(doc, pmid, snippet, titles))
    return citations


def supporting_snippets(drug: str, docs: Sequence[Doc]) -> List[str]:
    """Text of every retrieved doc that names the drug.

    Broader than the cited three on purpose: mechanism terms often sit in a doc that
    did not make the citation list.
    """
    return [text_of(d).replace("\n", " ").strip() for d in docs if mentions_drug(drug, d)]


# --------------------------------------------------------------------------
# Narrative
# --------------------------------------------------------------------------

_SYSTEM = (
    "You write terse, grounded scientific summaries for a drug-repurposing brief. "
    "Use ONLY the supplied snippets. Do not add drugs, numbers, trial phases or claims "
    "that are not in them. If the snippets do not state a mechanism, say so plainly. "
    'Respond with strict JSON: {"mechanism_hypothesis": "...", "rationale": "..."}'
)

_FIELD_INSTRUCTIONS = {
    "mechanism_hypothesis": "<=2 lines: the target/pathway linking the drug to the disease.",
    "rationale": "<=2 lines: signal type, model/population, and direction of effect.",
}


def _fallback(disease: str, drug: str) -> Dict[str, str]:
    """Non-fabricating stub, so a transient API error never invents a claim."""
    return {
        "mechanism_hypothesis": f"Mechanism not stated in the retrieved snippets for {drug}.",
        "rationale": f"Retrieved literature links {drug} to {disease}; see the cited PMIDs for details.",
    }


def write_narrative(disease: str, drug: str, snippets: Sequence[str]) -> Dict[str, str]:
    """A grounded mechanism hypothesis and rationale for one candidate."""
    cleaned = [s.replace("\n", " ").strip()[:NARRATIVE_SNIPPET_CHARS] for s in snippets if s and s.strip()]
    fallback = _fallback(disease, drug)
    if not cleaned:
        return fallback

    user = str({
        "disease": disease,
        "drug": drug,
        "snippets": cleaned[:MAX_NARRATIVE_SNIPPETS],
        "instructions": _FIELD_INSTRUCTIONS,
    })
    try:
        resp = chat_json(_SYSTEM, user, temperature=0.1)
    except Exception as exc:
        print(f"[narrative] LLM call failed for {drug}: {exc}")
        return fallback

    return {
        field: str(resp.get(field) or "").strip() or fallback[field]
        for field in _FIELD_INSTRUCTIONS
    }


# --------------------------------------------------------------------------
# Boilerplate sections
# --------------------------------------------------------------------------

def method_summary(settings: Settings, confidence: float, fallback_used: bool) -> str:
    """How this brief was produced, with the parameters that produced it."""
    gate = (
        "; live PubMed fallback fired, store grown with query_pubmed"
        if fallback_used else
        "; internal evidence sufficient"
    )
    return (
        f"RAG over a local Chroma store of PubMed abstracts (top-k={settings.k}), "
        f"confidence-gated at tau={settings.tau:.3f} "
        f"(final retrieval confidence {confidence:.3f}{gate}). "
        "Reranked top-k, LLM candidate extraction restricted to the retrieval cache "
        "with PMID whitelisting and single-substance entity gating, then deterministic "
        "weighted scoring (evidence tier, model x outcome, mechanism coverage, evidence "
        "volume, extractor confidence) with a human-benefit phase-2+ bonus."
    )


LIMITATIONS = (
    "Research tooling only — NOT medical advice and not a substitute for clinical "
    "judgement. Evidence is limited to PubMed abstracts in the local store plus any "
    "live-fetched records; full-text and PDF extraction are best-effort and often "
    "unavailable, so evidence tiers are inferred from abstract language and may be "
    "optimistic. Extraction is a single LLM pass per disease, so recall is not "
    "exhaustive and a drug absent from the brief is not evidence against it. Scoring "
    "weights are hand-tuned heuristics, not calibrated against trial outcomes, and "
    "carry no safety, dosing, interaction or pharmacokinetic signal. Citations are "
    "restricted to retrieved PMIDs, which prevents fabricated references but not "
    "misreading of the ones retrieved."
)
