"""Deterministic scoring and ranking.

Pure functions: no LLM, no randomness, no clock. The same candidate always scores the
same, which is what makes a run reproducible. Every number comes from `config.yaml`.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List

from .config import ScoringCfg, load_settings
from .schema import CandidateEvidence, tier_rank

#: Counts at which a saturating signal reaches 0.5.
MECHANISM_HALF = 3.0        # distinct mechanism terms
VOLUME_HALF = 2.0           # distinct supporting PMIDs

#: A human benefit at this tier or better is the most actionable pattern there is.
BONUS_MIN_TIER = "phase-2"

SCORE_PRECISION = 4


def _saturate(count: int, half: float) -> float:
    """Diminishing returns in [0, 1): `half` items score 0.5. Pure and monotonic."""
    return count / (count + half) if count > 0 else 0.0


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


# --------------------------------------------------------------------------
# The five signals
# --------------------------------------------------------------------------

def tier_signal(candidate: CandidateEvidence, cfg: ScoringCfg) -> float:
    """How far along the clinical path the evidence is."""
    return cfg.evidence_weights.get(candidate.evidence_tier, 0.0)


def quality_signal(candidate: CandidateEvidence, cfg: ScoringCfg) -> float:
    """Mean of model x outcome over the reported contexts.

    Human benefit scores 1.0; animal harm goes negative, so a harmful signal can pull
    the blend down rather than merely failing to lift it.
    """
    if not candidate.contexts:
        return 0.0
    return sum(
        cfg.model_weights.get(ctx.model, 0.0) * cfg.outcome_weights.get(ctx.outcome, 0.0)
        for ctx in candidate.contexts
    ) / len(candidate.contexts)


def mechanism_signal(candidate: CandidateEvidence) -> float:
    """Distinct named targets/pathways: what makes a hypothesis checkable."""
    terms = {t.strip().lower() for t in (candidate.mechanism_terms or []) if t and t.strip()}
    return _saturate(len(terms), MECHANISM_HALF)


def volume_signal(candidate: CandidateEvidence) -> float:
    """Distinct supporting PMIDs: rewards corroboration without letting volume dominate."""
    return _saturate(len({str(p) for p in (candidate.pmids or [])}), VOLUME_HALF)


def earns_human_benefit_bonus(candidate: CandidateEvidence) -> bool:
    return tier_rank(candidate.evidence_tier) >= tier_rank(BONUS_MIN_TIER) and any(
        ctx.model == "human" and ctx.outcome == "benefit" for ctx in candidate.contexts
    )


def score_breakdown(candidate: CandidateEvidence) -> Dict[str, float]:
    """Every signal and the weighted total, for inspection and debugging."""
    cfg = load_settings().scoring
    signals = {
        "tier": tier_signal(candidate, cfg),
        "quality": quality_signal(candidate, cfg),
        "mechanism": mechanism_signal(candidate),
        "volume": volume_signal(candidate),
        "confidence": _clamp01(float(candidate.confidence)),
    }
    total = sum(cfg.weights.get(name, 0.0) * value for name, value in signals.items())
    bonus = cfg.human_benefit_bonus if earns_human_benefit_bonus(candidate) else 0.0
    return {
        **signals,
        "bonus": bonus,
        "score": round(_clamp01(total + bonus), SCORE_PRECISION),
    }


def score_from_features(disease: str, candidate: CandidateEvidence) -> float:
    """The candidate's score in [0, 1], rounded so equal inputs rank stably.

    `disease` is accepted for a uniform call signature; the score depends only on the
    candidate's own features.
    """
    return score_breakdown(candidate)["score"]


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------

def rank_candidates(
    disease: str,
    candidates: Iterable[CandidateEvidence],
    limit: int | None = None,
) -> List[Dict[str, Any]]:
    """Score and order candidates: score desc, then PMID count desc, then name asc.

    The tie-breaks keep the ordering total, so two runs over the same candidates
    produce the same table.
    """
    rows = [
        {
            "drug_name": c.normalized_name or c.drug_name,
            "evidence_tier": c.evidence_tier,
            "score": score_from_features(disease, c),
            "evidence": c,
        }
        for c in candidates
    ]
    rows.sort(key=lambda r: (-r["score"], -len(r["evidence"].pmids), r["drug_name"].lower()))
    if limit is None:
        limit = load_settings().top_candidates
    return rows[:limit] if limit and limit > 0 else rows
