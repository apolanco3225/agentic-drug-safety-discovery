"""Pydantic models: the contract between the pipeline's stages."""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, HttpUrl

Tier = Literal["preclinical", "phase-1", "phase-2", "phase-3"]
StudyModel = Literal["human", "animal", "in_vitro"]
Outcome = Literal["benefit", "no_effect", "harm", "mixed"]
EntityType = Literal[
    "single_agent",                 # e.g. Metformin
    "fixed_dose_combo",             # e.g. Lopinavir/Ritonavir
    "drug_class",                   # e.g. Hypoglycemic Agents
    "delivery_system",              # e.g. Nanocarriers, Liposomes
    "device_or_procedure",
    "nutraceutical_or_supplement",
    "other",
]

#: Entity types that may reach the brief; everything else is a class or a platform.
ALLOWED_ENTITY_TYPES: frozenset[str] = frozenset({"single_agent", "fixed_dose_combo"})

#: Clinical tiers in order, for "is this phase-2 or better?" comparisons.
TIER_ORDER: tuple[str, ...] = ("preclinical", "phase-1", "phase-2", "phase-3")


def tier_rank(tier: str) -> int:
    """Position of `tier` on the clinical path; unknown tiers count as preclinical."""
    try:
        return TIER_ORDER.index(tier)
    except ValueError:
        return 0


# --------------------------------------------------------------------------
# What the extractor produces
# --------------------------------------------------------------------------

class EvidenceContext(BaseModel):
    """One document's verdict on one drug."""

    pmid: str
    model: StudyModel
    outcome: Outcome


class CandidateEvidence(BaseModel):
    """A drug candidate plus the features the scorer needs."""

    drug_name: str
    normalized_name: str
    pmids: List[str]
    contexts: List[EvidenceContext]
    mechanism_terms: List[str]
    evidence_tier: Tier
    entity_type: EntityType = "other"
    confidence: float = Field(ge=0, le=1)


# --------------------------------------------------------------------------
# What the brief contains
# --------------------------------------------------------------------------

class EvidenceItem(BaseModel):
    """A citation. Only ever built from a retrieved document."""

    pmid: str
    title: str
    year: int
    snippet: str
    url: Optional[HttpUrl] = None


class CandidateDrug(BaseModel):
    drug_name: str
    mechanism_hypothesis: str
    rationale: str
    evidence_level: Tier
    score: float = Field(ge=0)
    citations: List[EvidenceItem]


class RepurposingBrief(BaseModel):
    disease: str
    date_run: str
    method_summary: str
    candidates: List[CandidateDrug]
    limitations: str


# --------------------------------------------------------------------------
# LLM response shapes
# --------------------------------------------------------------------------

class RerankResponse(BaseModel):
    ordered_ids: List[str] = Field(
        default_factory=list, description="Document ids ranked most to least relevant"
    )


class Narrative(BaseModel):
    mechanism_hypothesis: str = Field(..., description="<=2 lines: pathway/target linking drug to disease")
    rationale: str = Field(..., description="<=2 lines: signal type, model/population, direction of effect")
