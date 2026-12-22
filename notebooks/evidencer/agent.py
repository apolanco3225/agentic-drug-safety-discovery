"""The Evidencer agent: a small state machine over the retrieval pipeline.

    retrieve -> evaluate confidence -> [live fetch + upsert + re-query, if conf < tau]
             -> rerank -> extract candidates -> score & rank -> brief -> validate -> save

Every step appends one record to `self.trace`, which is written out as JSONL so a run
can be reviewed after the fact.
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Set

from . import briefing
from .config import Settings, load_settings
from .documents import Doc, allowed_pmids, title_index
from .extraction import extract_candidates
from .reporting import brief_to_markdown
from .rerank import rerank_docs
from .retrieval import evaluate_retrieval, fetch_live, retrieve_internal
from .schema import ALLOWED_ENTITY_TYPES, CandidateDrug, CandidateEvidence, RepurposingBrief
from .scoring import rank_candidates


def safe_filename(name: str) -> str:
    """A disease name, reduced to something safe to put in a filename."""
    return "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in name).strip("_")


class HallucinatedCitationError(ValueError):
    """Raised when a citation's PMID is not in the retrieval cache. Nothing is saved."""


@dataclass
class RunArtifacts:
    """Where a finished run was written."""

    json_path: Path
    markdown_path: Path
    trace_path: Path


class EvidenceAgent:
    """Runs the drug-repurposing pipeline for one disease."""

    def __init__(self, disease: str, settings: Settings | None = None):
        self.disease = disease
        self.settings = settings or load_settings()

        self.trace: List[Dict[str, Any]] = []
        self.docs: List[Doc] = []                   # current retrieval cache
        self.reranked_docs: List[Doc] = []
        self.allowed_pmids: Set[str] = set()        # PMIDs that may be cited
        self.brief: RepurposingBrief | None = None
        self.confidence: float = 0.0
        self.fallback_used: bool = False
        self.artifacts: RunArtifacts | None = None

    # ---------------------------------------------------------------- run

    def run(self) -> Dict[str, Any]:
        """Run the whole pipeline, save the artifacts, and return brief plus trace."""
        self._retrieve_and_augment()                        # steps 1-3
        self._rerank()                                      # step 4
        candidates = self._extract()                        # step 5
        ranked = self._score(candidates)                    # step 6
        self._build_brief(ranked)                           # step 7
        self._validate()
        self._save()
        return {"brief": self.brief, "trace": self.trace}

    # ------------------------------------------------------------- tracing

    def _trace(self, step: str, **fields: Any) -> None:
        self.trace.append({
            "ts": round(time.time(), 3), "disease": self.disease, "step": step, **fields
        })

    @contextmanager
    def _timed(self, step: str) -> Iterator[Dict[str, Any]]:
        """Collect a step's fields, then trace them with the elapsed milliseconds."""
        fields: Dict[str, Any] = {}
        start = time.perf_counter()
        try:
            yield fields
        finally:
            self._trace(step, **fields, ms=round((time.perf_counter() - start) * 1000, 1))

    # ------------------------------------------- steps 1-3: retrieve & gate

    def _gate(self, confidence: float) -> str:
        return "pass" if confidence >= self.settings.tau else "below_tau"

    def _retrieve(self, step: str = "retrieve", **extra: Any) -> None:
        """Retrieve for the disease and trace how much came back."""
        with self._timed(step) as t:
            self.docs = retrieve_internal(self.disease, k=self.settings.k)
            t.update(
                query=self.disease, k=self.settings.k, n_docs=len(self.docs),
                n_pmids=len(allowed_pmids(self.docs)), **extra,
            )

    def _evaluate(self) -> float:
        """Score the current cache against the confidence gate, and trace the verdict."""
        with self._timed("evaluate") as t:
            confidence = evaluate_retrieval(self.disease, self.docs)
            t.update(
                confidence=round(confidence, 4), tau=self.settings.tau,
                gate=self._gate(confidence),
            )
        return confidence

    def _requery(self, attempt: int, before: float) -> float:
        """Retrieve again after a live fetch; one trace record covers both halves."""
        with self._timed("requery") as t:
            self.docs = retrieve_internal(self.disease, k=self.settings.k)
            confidence = evaluate_retrieval(self.disease, self.docs)
            t.update(
                attempt=attempt, k=self.settings.k, n_docs=len(self.docs),
                n_pmids=len(allowed_pmids(self.docs)),
                confidence_before=round(before, 4), confidence=round(confidence, 4),
                delta=round(confidence - before, 4),
                tau=self.settings.tau, gate=self._gate(confidence),
            )
        return confidence

    def _retrieve_and_augment(self) -> None:
        """Retrieve, check the confidence gate, and fall back to live PubMed if needed."""
        tau = self.settings.tau
        self._retrieve()
        confidence = self._evaluate()
        print(
            f"[gate] {self.disease}: confidence={confidence:.4f} tau={tau:.4f} -> "
            f"{'internal evidence sufficient' if confidence >= tau else 'LIVE FETCH'}"
        )

        attempts = 0
        while confidence < tau and attempts < self.settings.max_attempts:
            attempts += 1
            with self._timed("live_fetch") as t:
                added = fetch_live(self.disease, n=self.settings.live_fetch_n)
                t.update(
                    attempt=attempts, query=self.disease,
                    n_requested=self.settings.live_fetch_n, records_added=added,
                    reason=f"confidence {confidence:.4f} < tau {tau:.4f}",
                )
            print(f"[live_fetch] attempt {attempts}: added {added} records to the store")
            if not added:
                break                               # nothing new to re-query against

            before = confidence
            confidence = self._requery(attempts, before)
            print(f"[requery] confidence {before:.4f} -> {confidence:.4f} (tau={tau:.4f})")

        self.confidence = confidence
        self.fallback_used = attempts > 0

    # ------------------------------------------------------ step 4: rerank

    def _rerank(self) -> None:
        with self._timed("rerank") as t:
            self.reranked_docs = rerank_docs(self.disease, self.docs, top_k=self.settings.k)
            self.allowed_pmids = allowed_pmids(self.reranked_docs)

            incoming = {str(d.get("id")) for d in self.docs}
            out_ids = [str(d.get("id")) for d in self.reranked_docs]
            t.update(
                n_in=len(self.docs), n_out=len(out_ids),
                subset_invariant_ok=all(i in incoming for i in out_ids),
                top_ids=out_ids[:5], allowed_pmids=len(self.allowed_pmids),
            )

    # ----------------------------------------------------- step 5: extract

    def _is_grounded(self, candidate: CandidateEvidence) -> bool:
        """Defence in depth: re-apply the entity and whitelist checks after extraction."""
        return candidate.entity_type in ALLOWED_ENTITY_TYPES and all(
            str(p) in self.allowed_pmids for p in candidate.pmids
        )

    def _extract(self) -> List[CandidateEvidence]:
        with self._timed("extract") as t:
            result = extract_candidates(self.disease, self.reranked_docs, self.allowed_pmids)
            clean = [c for c in result.candidates if self._is_grounded(c)]
            t.update(
                n_docs_seen=len(self.reranked_docs),
                allowed_pmids=len(self.allowed_pmids),
                n_candidates=len(clean),
                refiltered_in_agent=len(result.candidates) - len(clean),
                extractor_stats=result.stats,
                drugs=[c.normalized_name for c in clean],
            )
        return clean

    # ------------------------------------------------- step 6: score & rank

    def _score(self, candidates: Sequence[CandidateEvidence]) -> List[Dict[str, Any]]:
        with self._timed("score") as t:
            every = rank_candidates(self.disease, candidates, limit=None)
            top = every[: self.settings.top_candidates]
            t.update(
                n_scored=len(every), n_selected=len(top),
                ranking=[
                    {"drug": r["drug_name"], "score": r["score"], "tier": r["evidence_tier"]}
                    for r in every
                ],
            )
        return top

    # ------------------------------------------------ step 7: build the brief

    def _candidate_drug(self, row: Dict[str, Any], titles: Dict[str, str]) -> CandidateDrug | None:
        """One brief entry, or None when nothing in the cache can cite it."""
        drug = row["drug_name"]
        citations = briefing.pick_citations(
            drug, self.reranked_docs, titles=titles, fallback_pmids=row["evidence"].pmids
        )
        if not citations:
            return None                      # never emit an uncited candidate

        snippets = briefing.supporting_snippets(drug, self.reranked_docs) or [
            c.snippet for c in citations
        ]
        narrative = briefing.write_narrative(self.disease, drug, snippets)
        return CandidateDrug(
            drug_name=drug,
            mechanism_hypothesis=narrative["mechanism_hypothesis"],
            rationale=narrative["rationale"],
            evidence_level=row["evidence_tier"],
            score=row["score"],
            citations=citations,
        )

    def _build_brief(self, ranked: Sequence[Dict[str, Any]]) -> None:
        with self._timed("synthesize") as t:
            titles = title_index(self.reranked_docs)
            drugs = [d for d in (self._candidate_drug(r, titles) for r in ranked) if d]

            self.brief = RepurposingBrief(
                disease=self.disease,
                date_run=time.strftime("%Y-%m-%d"),
                method_summary=briefing.method_summary(
                    self.settings, self.confidence, self.fallback_used
                ),
                candidates=drugs,
                limitations=briefing.LIMITATIONS,
            )
            t.update(
                n_candidates=len(drugs),
                n_citations=sum(len(d.citations) for d in drugs),
            )

    # ------------------------------------------------ validate, then persist

    def _validate(self) -> None:
        """The hard gate: every citation must come from the retrieval cache."""
        assert self.brief is not None, "_build_brief must run before _validate"

        verified = 0
        rejected: List[Dict[str, str]] = []
        for candidate in self.brief.candidates:
            for citation in candidate.citations:
                if citation.pmid in self.allowed_pmids:
                    verified += 1
                else:
                    rejected.append({"drug": candidate.drug_name, "pmid": citation.pmid})

        self._trace(
            "validate",
            citations_verified=verified,
            citations_rejected=len(rejected),
            rejected=rejected,
            allowed_pmids=len(self.allowed_pmids),
            guardrail="PMID whitelist (citations must come from the retrieval cache)",
            result="pass" if not rejected else "FAIL",
        )
        print(f"[validate] {verified} citation(s) verified against the retrieval cache, "
              f"{len(rejected)} rejected")
        if rejected:
            raise HallucinatedCitationError(
                f"Hallucinated citation(s) detected for {self.disease}: {rejected}"
            )

    def _save(self) -> None:
        """Write the JSON brief, the Markdown brief and the JSONL trace."""
        assert self.brief is not None, "_build_brief must run before _save"
        stem = safe_filename(self.disease)
        outputs, runs = self.settings.outputs_dir, self.settings.runs_dir
        outputs.mkdir(parents=True, exist_ok=True)
        runs.mkdir(parents=True, exist_ok=True)

        json_path = outputs / f"brief_{stem}.json"
        md_path = outputs / f"brief_{stem}.md"
        json_path.write_text(self.brief.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(brief_to_markdown(self.brief), encoding="utf-8")

        self._trace(
            "save",
            json=str(json_path), markdown=str(md_path),
            params={"k": self.settings.k, "tau": self.settings.tau,
                    "n": self.settings.live_fetch_n},
        )

        trace_path = runs / f"trace_{time.strftime('%Y%m%d-%H%M%S')}_{stem}.jsonl"
        with trace_path.open("w", encoding="utf-8") as fh:
            for record in self.trace:
                fh.write(json.dumps(record, default=str) + "\n")

        self.artifacts = RunArtifacts(json_path, md_path, trace_path)
        print(f"[save] {json_path.name} | {md_path.name} | {trace_path.name}")
