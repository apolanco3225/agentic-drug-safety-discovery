"""Unit tests for the anti-hallucination guardrails and the deterministic scorer.

Run from the notebook/ folder:   python -m pytest -q

No network and no LLM: the one LLM call under test is monkeypatched, which is what lets
us prove the filters work on adversarial model output (real runs rarely produce an
out-of-cache PMID, so passing runs prove nothing on their own).
"""
from __future__ import annotations

import pytest

from evidencer import briefing, extraction, rerank
from evidencer.documents import allowed_pmids, title_index
from evidencer.schema import CandidateEvidence, EvidenceContext
from evidencer.scoring import rank_candidates, score_breakdown, score_from_features


def _doc(pmid: str, text: str, distance: float = 0.3, year: int = 2024, chunk: int = 0):
    return {
        "id": f"PMID:{pmid}#c{chunk}",
        "distance": distance,
        "metadata": {"pmid": pmid, "year": year, "mesh": "Drug Repositioning", "source": "seed"},
        "text": text,
    }


DOCS = [
    _doc("111", "Metformin in disease X.\n\nMetformin improved motor outcomes in a randomized phase-2 trial."),
    _doc("222", "Epalrestat neuroprotection.\n\nEpalrestat activated the KEAP1/Nrf2 pathway in MPTP mice.", 0.4),
]
ALLOWED = {"111", "222"}


# --------------------------------------------------------------------------
# PMID whitelisting
# --------------------------------------------------------------------------

def test_out_of_cache_pmids_are_dropped(monkeypatch):
    """A fabricated PMID must be stripped; a candidate with ONLY fake PMIDs must vanish."""
    monkeypatch.setattr(extraction, "chat_json", lambda *a, **k: {"candidates": [
        {   # one real PMID and one fabricated -> keep the drug, drop the fake cite
            "drug_name": "Metformin", "normalized_name": "Metformin",
            "pmids": ["111", "99999999"],
            "contexts": [
                {"pmid": "111", "model": "human", "outcome": "benefit"},
                {"pmid": "99999999", "model": "human", "outcome": "benefit"},
            ],
            "mechanism_terms": ["AMPK"], "evidence_tier": "phase-2",
            "entity_type": "single_agent", "confidence": 0.9,
        },
        {   # entirely fabricated support -> the candidate must be dropped
            "drug_name": "Fictiumab", "normalized_name": "Fictiumab",
            "pmids": ["12121212"],
            "contexts": [{"pmid": "12121212", "model": "human", "outcome": "benefit"}],
            "mechanism_terms": ["nothing"], "evidence_tier": "phase-3",
            "entity_type": "single_agent", "confidence": 0.99,
        },
    ]})

    result = extraction.extract_candidates("disease X", DOCS, ALLOWED)

    assert [c.normalized_name for c in result.candidates] == ["Metformin"]
    assert result.candidates[0].pmids == ["111"]
    assert [ctx.pmid for ctx in result.candidates[0].contexts] == ["111"]
    assert set(result.stats["out_of_cache_pmids"]) == {"99999999", "12121212"}
    # counted per occurrence: the fake PMID appears in `pmids` and again in `contexts`
    assert result.stats["dropped_out_of_cache_pmids"] == 3


def test_every_surviving_pmid_is_in_the_cache(monkeypatch):
    monkeypatch.setattr(extraction, "chat_json", lambda *a, **k: {"candidates": [{
        "drug_name": "Epalrestat", "normalized_name": "Epalrestat",
        "pmids": ["222", "PMID:333", "444"],
        "contexts": [{"pmid": "222", "model": "animal", "outcome": "benefit"}],
        "mechanism_terms": ["KEAP1", "Nrf2"], "evidence_tier": "preclinical",
        "entity_type": "single_agent", "confidence": 0.7,
    }]})
    result = extraction.extract_candidates("disease X", DOCS, ALLOWED)
    assert all(p in ALLOWED for c in result.candidates for p in c.pmids)


def test_extraction_survives_llm_failure(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("API down")

    monkeypatch.setattr(extraction, "chat_json", boom)
    result = extraction.extract_candidates("disease X", DOCS, ALLOWED)
    assert result.candidates == []
    assert result.stats["kept"] == 0


# --------------------------------------------------------------------------
# Entity gating
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", [
    "Hypoglycemic Agents",             # generic class
    "Glutamate signaling inhibitors",  # plural class + pathway label
    "SGLT2 inhibitors",
    "Delandistrogene Moxeparvovec",    # AAV gene-therapy platform
    "Liposomal nanoparticles",         # delivery system
    "Deep brain stimulation device",
])
def test_classes_and_platforms_are_rejected(name):
    assert not extraction.passes_entity_gate("single_agent", name), name


@pytest.mark.parametrize("name", [
    "Metformin", "Bezafibrate", "Niclosamide ethanolamine",
    "Lopinavir/Ritonavir",             # fixed-dose combo must survive
    "Dimethyl Fumarate", "Celecoxib",
])
def test_single_substances_survive(name):
    assert extraction.passes_entity_gate("single_agent", name), name


def test_declared_drug_class_entity_type_is_rejected(monkeypatch):
    monkeypatch.setattr(extraction, "chat_json", lambda *a, **k: {"candidates": [{
        "drug_name": "Metformin", "normalized_name": "Metformin", "pmids": ["111"],
        "contexts": [{"pmid": "111", "model": "human", "outcome": "benefit"}],
        "mechanism_terms": ["AMPK"], "evidence_tier": "phase-2",
        "entity_type": "drug_class", "confidence": 0.9,
    }]})
    result = extraction.extract_candidates("disease X", DOCS, ALLOWED)
    assert result.candidates == []
    assert result.stats["dropped_entity"] == 1


# --------------------------------------------------------------------------
# Rerank invariant
# --------------------------------------------------------------------------

def test_rerank_returns_a_subset_and_never_invents_docs(monkeypatch):
    # the model returns one hallucinated id plus one real one, and drops the rest
    monkeypatch.setattr(rerank, "chat_json",
                        lambda *a, **k: {"ordered_ids": ["PMID:999#c0", "PMID:222#c0"]})
    out = rerank.rerank_docs("disease X", DOCS, top_k=5)
    assert [d["id"] for d in out][0] == "PMID:222#c0"     # honoured the valid ordering
    assert {d["id"] for d in out} == {d["id"] for d in DOCS}   # backfilled, invented nothing
    assert len(out) == len(DOCS)


def test_rerank_survives_llm_failure(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("API down")

    monkeypatch.setattr(rerank, "chat_json", boom)
    out = rerank.rerank_docs("disease X", DOCS, top_k=2)
    assert [d["id"] for d in out] == ["PMID:111#c0", "PMID:222#c0"]   # heuristic order


# --------------------------------------------------------------------------
# Deterministic scoring
# --------------------------------------------------------------------------

def _candidate(**kw) -> CandidateEvidence:
    base = dict(
        drug_name="X", normalized_name="X", pmids=["111"],
        contexts=[EvidenceContext(pmid="111", model="human", outcome="benefit")],
        mechanism_terms=["AMPK"], evidence_tier="phase-2",
        entity_type="single_agent", confidence=0.8,
    )
    return CandidateEvidence(**{**base, **kw})


def test_scoring_is_deterministic():
    candidate = _candidate()
    assert len({score_from_features("d", candidate) for _ in range(10)}) == 1


def test_scoring_is_bounded():
    best = _candidate(evidence_tier="phase-3", confidence=1.0,
                      pmids=[str(i) for i in range(20)],
                      mechanism_terms=[f"m{i}" for i in range(20)])
    worst = _candidate(evidence_tier="preclinical", confidence=0.0, pmids=["1"],
                       mechanism_terms=[],
                       contexts=[EvidenceContext(pmid="1", model="human", outcome="harm")])
    for candidate in (best, worst):
        assert 0.0 <= score_from_features("d", candidate) <= 1.0


def test_human_benefit_bonus_applies_only_at_phase2plus():
    assert score_from_features("d", _candidate(evidence_tier="phase-2")) > \
           score_from_features("d", _candidate(evidence_tier="phase-1"))
    # and it really is the bonus, not just the tier weight
    bonus = lambda tier: score_breakdown(_candidate(evidence_tier=tier))["bonus"]  # noqa: E731
    assert bonus("phase-2") > 0
    assert bonus("phase-1") == 0


def test_harm_outcome_scores_below_benefit():
    harm = score_from_features("d", _candidate(
        contexts=[EvidenceContext(pmid="111", model="human", outcome="harm")]))
    assert harm < score_from_features("d", _candidate())


def test_more_corroborating_pmids_scores_higher():
    assert score_from_features("d", _candidate(pmids=["111", "222", "333"])) > \
           score_from_features("d", _candidate(pmids=["111"]))


def test_ranking_is_total_and_respects_the_limit():
    candidates = [
        _candidate(normalized_name="B", evidence_tier="preclinical", confidence=0.5),
        _candidate(normalized_name="A", evidence_tier="phase-3", confidence=0.9),
        _candidate(normalized_name="C", evidence_tier="phase-2", confidence=0.5),
    ]
    ranked = rank_candidates("d", candidates, limit=2)
    assert [r["drug_name"] for r in ranked] == ["A", "C"]
    assert ranked[0]["score"] >= ranked[1]["score"]


# --------------------------------------------------------------------------
# Citations come only from the cache
# --------------------------------------------------------------------------

def test_citations_are_drawn_only_from_the_retrieval_cache():
    cites = briefing.pick_citations("Metformin", DOCS)
    assert [c.pmid for c in cites] == ["111"]
    assert all(c.pmid in allowed_pmids(DOCS) for c in cites)


def test_unsupported_drug_gets_no_citations():
    assert briefing.pick_citations("Fictiumab", DOCS) == []


def test_unmentioned_drug_falls_back_to_its_whitelisted_pmids():
    cites = briefing.pick_citations("Fictiumab", DOCS, fallback_pmids=["222"])
    assert [c.pmid for c in cites] == ["222"]


def test_title_comes_from_the_first_chunk_not_a_continuation():
    docs = [
        _doc("777", "fragment continuing mid sentence about the drug", chunk=1),
        _doc("777", "Real Article Title Here.\n\nBody of the abstract.", chunk=0),
    ]
    assert title_index(docs)["777"] == "Real Article Title Here."
