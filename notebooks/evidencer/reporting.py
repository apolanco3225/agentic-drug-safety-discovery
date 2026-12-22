"""Markdown rendering: the readable, cited companion to the JSON brief."""
from __future__ import annotations

from typing import List, Sequence

from .schema import CandidateDrug, EvidenceItem, RepurposingBrief

DISCLAIMER = (
    "> \u26a0\ufe0f Research tooling only — **not medical advice**. Every claim below "
    "cites a PMID that came from the agent's retrieval cache."
)

PUBMED_URL = "https://pubmed.ncbi.nlm.nih.gov/{pmid}/"


def pubmed_url(item: EvidenceItem) -> str:
    return str(item.url) if item.url else PUBMED_URL.format(pmid=item.pmid)


def _ranked(candidates: Sequence[CandidateDrug]) -> List[CandidateDrug]:
    return sorted(candidates, key=lambda c: (-c.score, c.drug_name.lower()))


def _summary_table(candidates: Sequence[CandidateDrug]) -> List[str]:
    lines = ["| # | Drug | Score | Evidence level | Citations |",
             "| --- | --- | --- | --- | --- |"]
    for i, c in enumerate(candidates, 1):
        pmids = ", ".join(e.pmid for e in c.citations) or "—"
        lines.append(f"| {i} | **{c.drug_name}** | {c.score:.4f} | {c.evidence_level} | {pmids} |")
    return lines


def _candidate_section(index: int, candidate: CandidateDrug) -> List[str]:
    lines = [
        f"### {index}. {candidate.drug_name}",
        "",
        f"- **Score:** {candidate.score:.4f}",
        f"- **Evidence level:** {candidate.evidence_level}",
        f"- **Mechanism hypothesis:** {candidate.mechanism_hypothesis}",
        f"- **Rationale:** {candidate.rationale}",
        "",
        "**Citations**",
        "",
    ]
    if not candidate.citations:
        return lines + ["- _none_", ""]

    for item in candidate.citations:
        lines.append(f"- [PMID {item.pmid}]({pubmed_url(item)}) ({item.year}) — *{item.title}*")
        if snippet := (item.snippet or "").replace("\n", " ").strip():
            lines.append(f"  > {snippet}")
    return lines + [""]


def brief_to_markdown(brief: RepurposingBrief) -> str:
    """Render a `RepurposingBrief` as Markdown."""
    ranked = _ranked(brief.candidates)
    lines = [
        f"# Drug-Repurposing Brief — {brief.disease}",
        "",
        f"**Run date:** {brief.date_run}  ",
        f"**Candidates reported:** {len(brief.candidates)}",
        "",
        DISCLAIMER,
        "",
        "## Method",
        "",
        brief.method_summary,
        "",
        "## Ranked candidates",
        "",
    ]

    if not ranked:
        lines += ["_No candidate passed the grounding and entity filters for this disease._", ""]
    else:
        lines += _summary_table(ranked) + [""]
        for i, candidate in enumerate(ranked, 1):
            lines += _candidate_section(i, candidate)

    lines += ["## Limitations", "", brief.limitations, ""]
    return "\n".join(lines)
