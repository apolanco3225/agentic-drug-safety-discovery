"""Candidate extraction, and the guardrails that decide what survives it.

Nothing the model says is trusted. Every candidate must name a single substance, and
every PMID it cites — on the candidate and on each context — must already be in the
retrieval cache. That whitelist is the core anti-hallucination defence.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set

from .documents import Doc, merge_chunks, text_of
from .llm import chat_json
from .schema import ALLOWED_ENTITY_TYPES, CandidateEvidence, EvidenceContext

# --------------------------------------------------------------------------
# Entity gate: single substances and fixed-dose combos only
# --------------------------------------------------------------------------

#: Generic class words, delivery tech and devices.
_CLASS_OR_PLATFORM_RE = re.compile(
    r"\b("
    r"agents?|class|classes|therapy|therapies|treatment|treatments|regimen|strategy|strategies|"
    r"approach|approaches|nanocarriers?|nanoparticles?|liposomes?|micelles?|hydrogels?|"
    r"scaffolds?|vectors?|delivery|platform|formulations?|devices?"
    r")\b",
    re.I,
)

#: Plural class names the blocklist above misses, e.g. "Glutamate signaling inhibitors".
_PLURAL_CLASS_RE = re.compile(
    r"\b("
    r"inhibitors|agonists|antagonists|blockers|modulators|analogues|analogs|derivatives|"
    r"drugs|compounds|medications|medicines|inducers|activators|mimetics|antibodies|"
    r"statins|fibrates|glitazones|gliptins|flozins|antibiotics|antioxidants|antivirals|"
    r"sensitizers|stabilizers|chelators|supplements|extracts|peptides|probiotics"
    r")\b",
    re.I,
)

#: Pathway labels rather than substances.
_PATHWAY_RE = re.compile(r"\b(signal(l)?ing|pathway|axis|receptor|targeting|based)\b", re.I)

#: Gene- and cell-therapy platforms, e.g. "Delandistrogene Moxeparvovec".
_BIOPLATFORM_RE = re.compile(
    r"(\w+(parvovec|vec|cel|gene)\b|\b(aav|crispr|antisense|oligonucleotide|exon[\s-]?skipping|"
    r"vaccine|stem[\s-]?cell|gene[\s-]?therapy|cell[\s-]?therapy|sirna|mrna)\b)",
    re.I,
)

MIN_NAME_LEN = 3
MAX_COMBO_PARTS = 3


def looks_like_single_substance(name: str) -> bool:
    """True if `name` reads as one active substance or a fixed-dose combo."""
    n = name.strip()
    if len(n) < MIN_NAME_LEN:
        return False
    if _CLASS_OR_PLATFORM_RE.search(n):
        return False
    if "/" in n and len(n.split("/")) <= MAX_COMBO_PARTS:
        return True                       # "Lopinavir/Ritonavir"
    return not n.lower().endswith(" agents")


def is_class_or_platform(name: str) -> bool:
    """True if `name` is a drug class, a pathway label, or a therapy platform."""
    n = name.strip()
    return bool(_PLURAL_CLASS_RE.search(n) or _PATHWAY_RE.search(n) or _BIOPLATFORM_RE.search(n))


def passes_entity_gate(declared_type: str, *names: str) -> bool:
    """Both the declared entity type and every surface form must be a substance."""
    if declared_type not in ALLOWED_ENTITY_TYPES:
        return False
    return all(looks_like_single_substance(n) and not is_class_or_platform(n) for n in names)


# --------------------------------------------------------------------------
# Vocabulary normalization (the model's synonyms -> the schema's literals)
# --------------------------------------------------------------------------

_MODEL_SYNONYMS = {
    "in-vitro": "in_vitro", "invitro": "in_vitro", "cell": "in_vitro",
    "mouse": "animal", "rodent": "animal", "patients": "human", "clinical": "human",
}
_OUTCOME_SYNONYMS = {
    "positive": "benefit", "beneficial": "benefit", "negative": "harm",
    "none": "no_effect", "neutral": "no_effect",
}
_TIER_SYNONYMS = {
    "phase 1": "phase-1", "phase 2": "phase-2", "phase 3": "phase-3",
    "phase-i": "phase-1", "phase-ii": "phase-2", "phase-iii": "phase-3",
    "pre-clinical": "preclinical",
}

_VALID_MODELS = {"human", "animal", "in_vitro"}
_VALID_OUTCOMES = {"benefit", "no_effect", "harm", "mixed"}
_VALID_TIERS = {"preclinical", "phase-1", "phase-2", "phase-3"}


def _norm(value: Any, synonyms: Mapping[str, str]) -> str:
    key = str(value or "").strip().lower().replace(" ", "_")
    return synonyms.get(str(value or "").strip().lower(), synonyms.get(key, key))


def _clean_pmid(value: Any) -> str:
    return str(value or "").replace("PMID:", "").strip()


# --------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------

_SYSTEM = (
    "You are a careful biomedical information-extraction engine for drug repurposing. "
    "Use ONLY the supplied document snippets. Never invent drugs, PMIDs, mechanisms or "
    "trial phases. Every PMID you cite must appear verbatim in the supplied docs. "
    "Report what the snippets actually say: do NOT flatten every field to a safe middle "
    "value. If the snippets genuinely do not support a field, prefer the conservative "
    "option (evidence_tier 'preclinical') and lower the confidence score instead. "
    'Respond with strict JSON of the form {"candidates": [ ... ]} matching response_schema.'
)

_RULES = (
    "Extract EVERY specific repurposing candidate drug discussed for the disease below. "
    "Read all docs; most document sets mention several distinct substances (typically "
    "3-10). Do not stop after the first one, and do not merge different drugs into one "
    "record. A drug counts if the text presents it as a therapeutic candidate for the "
    "disease, at any evidence level including in vitro or animal work.\n"
    "Rules:\n"
    "  - drug_name/normalized_name: a SINGLE active substance (INN/USAN) or a fixed-dose "
    "combo like 'Lopinavir/Ritonavir'. Do NOT return drug classes ('SGLT2 inhibitors'), "
    "delivery systems ('nanoparticles'), devices or procedures.\n"
    "  - pmids: only PMIDs of the docs that actually discuss this drug.\n"
    "  - pmids: list EVERY supplied doc that discusses this drug, not just the first.\n"
    "  - contexts: one entry per supporting PMID; model = human|animal|in_vitro, "
    "outcome = benefit|mixed|no_effect|harm. Use 'benefit' when that document reports a "
    "positive therapeutic effect, 'harm' when it reports worsening or a safety signal, "
    "'no_effect' for a null result, and 'mixed' ONLY when that document's own results "
    "genuinely conflict or are partly negative. 'mixed' is not a way to express "
    "uncertainty -- uncertainty belongs in the confidence score.\n"
    "  - evidence_tier: the HIGHEST tier the snippets actually support "
    "(preclinical|phase-1|phase-2|phase-3).\n"
    "  - mechanism_terms: targets/pathways named in the snippets.\n"
    "  - entity_type: single_agent|fixed_dose_combo|drug_class|delivery_system|"
    "device_or_procedure|nutraceutical_or_supplement|other.\n"
    "  - confidence: a real judgement in 0..1 of how well the snippets support the whole "
    "record (high when a named drug has a clear reported outcome, low when the mention "
    "is passing or speculative). Do not default every candidate to the same number.\n\n"
)

_RESPONSE_EXAMPLE = {
    "drug_name": "Metformin",
    "normalized_name": "Metformin",          # INN/USAN where possible
    "pmids": ["12345678", "34567890"],
    "contexts": [{"pmid": "12345678", "model": "human", "outcome": "benefit"}],
    "mechanism_terms": ["AMPK", "mitochondria"],
    "evidence_tier": "phase-2",
    "entity_type": "single_agent",
    "confidence": 0.8,
}

DOC_LIMIT = 12
SNIPPET_CHARS = 800
MAX_MECHANISM_TERMS = 12


def build_payload(disease: str, docs: Sequence[Doc], limit_docs: int = DOC_LIMIT) -> str:
    """The compact doc payload, with a schema example, handed to the model."""
    return str({
        "task": "Extract drug candidates and evidence features for repurposing.",
        "disease": disease,
        "docs": [
            {
                "id": d.get("id"),
                "pmid": (d.get("metadata") or {}).get("pmid"),
                "year": int((d.get("metadata") or {}).get("year") or 0),
                "mesh": (d.get("metadata") or {}).get("mesh") or [],
                "snippet": text_of(d).replace("\n", " ")[:SNIPPET_CHARS],
            }
            for d in docs[:limit_docs]
        ],
        "response_schema": [_RESPONSE_EXAMPLE],
    })


# --------------------------------------------------------------------------
# Result
# --------------------------------------------------------------------------

@dataclass
class ExtractionResult:
    """Surviving candidates plus what the guardrails rejected, for the audit trace."""

    candidates: List[CandidateEvidence] = field(default_factory=list)
    raw: int = 0
    dropped_entity: int = 0
    dropped_out_of_cache_pmids: int = 0
    schema_rejects: int = 0
    out_of_cache_pmids: Set[str] = field(default_factory=set)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "raw": self.raw,
            "kept": len(self.candidates),
            "dropped_entity": self.dropped_entity,
            "dropped_out_of_cache_pmids": self.dropped_out_of_cache_pmids,
            "schema_rejects": self.schema_rejects,
            "out_of_cache_pmids": sorted(self.out_of_cache_pmids),
        }

    def log(self, disease: str) -> "ExtractionResult":
        print(
            f"[extract] disease={disease!r} raw={self.raw} kept={len(self.candidates)} "
            f"dropped_entity={self.dropped_entity} "
            f"out_of_cache_pmids={self.dropped_out_of_cache_pmids} "
            f"schema_rejects={self.schema_rejects}"
        )
        if self.out_of_cache_pmids:
            print(f"[extract] rejected out-of-cache PMIDs: {sorted(self.out_of_cache_pmids)}")
        return self

    def __iter__(self):                      # so callers can iterate candidates directly
        return iter(self.candidates)

    def __len__(self) -> int:
        return len(self.candidates)


def _candidate_items(raw: Any) -> List[Any]:
    """Pull the candidate list out of whatever top-level shape the model returned."""
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ("candidates", "results", "drugs"):
            if isinstance(raw.get(key), list):
                return raw[key]
    return []


class _Parser:
    """Turns one raw item into a validated candidate, recording why it was rejected."""

    def __init__(self, allowed: Set[str], result: ExtractionResult):
        self.allowed = allowed
        self.result = result

    def _keep_pmids(self, values: Any) -> List[str]:
        if isinstance(values, (str, int)):
            values = [values]
        kept: List[str] = []
        for value in values or []:
            pmid = _clean_pmid(value)
            if not pmid:
                continue
            if pmid in self.allowed:
                if pmid not in kept:
                    kept.append(pmid)
            else:
                self.result.dropped_out_of_cache_pmids += 1
                self.result.out_of_cache_pmids.add(pmid)
        return kept

    def _contexts(self, raw: Any, pmids: Sequence[str]) -> List[EvidenceContext]:
        contexts: List[EvidenceContext] = []
        for ctx in raw or []:
            if not isinstance(ctx, dict):
                continue
            pmid = _clean_pmid(ctx.get("pmid"))
            if pmid not in pmids:
                if pmid and pmid not in self.allowed:
                    self.result.dropped_out_of_cache_pmids += 1
                    self.result.out_of_cache_pmids.add(pmid)
                continue
            study_model = _norm(ctx.get("model"), _MODEL_SYNONYMS)
            outcome = _norm(ctx.get("outcome"), _OUTCOME_SYNONYMS)
            if study_model not in _VALID_MODELS or outcome not in _VALID_OUTCOMES:
                continue
            contexts.append(EvidenceContext(pmid=pmid, model=study_model, outcome=outcome))

        if contexts or not pmids:
            return contexts
        # Conservative default so scoring still has a (deliberately weak) signal.
        return [EvidenceContext(pmid=pmids[0], model="in_vitro", outcome="mixed")]

    @staticmethod
    def _mechanism_terms(raw: Any) -> List[str]:
        terms = raw or []
        if isinstance(terms, str):
            terms = terms.split(",")
        return [str(t).strip() for t in terms if str(t).strip()][:MAX_MECHANISM_TERMS]

    @staticmethod
    def _tier(raw: Any) -> str:
        tier = _norm(raw, _TIER_SYNONYMS)
        return tier if tier in _VALID_TIERS else "preclinical"

    @staticmethod
    def _confidence(raw: Any) -> float:
        try:
            return max(0.0, min(1.0, float(raw)))
        except (TypeError, ValueError):
            return 0.5

    def parse(self, item: Any) -> CandidateEvidence | None:
        if not isinstance(item, dict):
            self.result.schema_rejects += 1
            return None

        name = str(item.get("drug_name") or item.get("normalized_name") or "").strip()
        normalized = str(item.get("normalized_name") or name).strip() or name
        if not name:
            self.result.schema_rejects += 1
            return None

        if not passes_entity_gate(str(item.get("entity_type") or "other").strip(), name, normalized):
            self.result.dropped_entity += 1
            return None

        pmids = self._keep_pmids(item.get("pmids"))
        if not pmids:
            return None                      # no grounded support -> drop it entirely

        try:
            return CandidateEvidence(
                drug_name=name,
                normalized_name=normalized,
                pmids=pmids,
                contexts=self._contexts(item.get("contexts"), pmids),
                mechanism_terms=self._mechanism_terms(item.get("mechanism_terms")),
                evidence_tier=self._tier(item.get("evidence_tier")),
                entity_type=str(item.get("entity_type")).strip(),
                confidence=self._confidence(item.get("confidence", 0.5)),
            )
        except Exception:
            self.result.schema_rejects += 1
            return None


def extract_candidates(
    disease: str,
    docs: Sequence[Doc],
    allowed_pmids: Iterable[str],
) -> ExtractionResult:
    """Extract candidates from `docs`, then validate the model's output.

    Step 1: one LLM pass over the merged, reranked abstracts.
    Step 2: entity gating, PMID whitelisting and Pydantic validation.
    """
    result = ExtractionResult()
    if not docs:
        return result

    allowed = {p for p in (_clean_pmid(p) for p in allowed_pmids or ()) if p}
    merged = merge_chunks(docs)

    try:
        raw = chat_json(_SYSTEM, _RULES + build_payload(disease, merged), temperature=0.1)
    except Exception as exc:
        print(f"[extract] LLM extraction failed: {exc}")
        return result

    items = _candidate_items(raw)
    result.raw = len(items)

    parser = _Parser(allowed, result)
    seen: Set[str] = set()
    for item in items:
        candidate = parser.parse(item)
        if candidate is None:
            continue
        key = candidate.normalized_name.lower()
        if key in seen:
            continue
        seen.add(key)
        result.candidates.append(candidate)

    return result.log(disease)
