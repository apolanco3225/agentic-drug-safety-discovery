"""PubMed access: the one action-space tool this agent needs.

`query_pubmed` returns the fields the pipeline actually consumes — pmid, title,
abstract, year, doi, mesh_terms — and nothing else.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Mapping

from .config import load_settings

try:                                           # biopython is an optional import at module load
    from Bio import Entrez
except ImportError:                            # pragma: no cover - surfaced on first call
    Entrez = None  # type: ignore[assignment]

_YEAR_RE = re.compile(r"(\d{4})")


def _entrez(method: str, **kwargs: Any):
    """Call an Entrez endpoint with the identifiers NCBI asks for."""
    if Entrez is None:
        raise ImportError("biopython is required for PubMed access: pip install biopython")
    settings = load_settings()
    Entrez.email = os.environ.get("ENTREZ_EMAIL") or settings.email
    api_key = os.environ.get("NCBI_API_KEY")
    if api_key:
        Entrez.api_key = api_key
    return getattr(Entrez, method)(**kwargs)


def _text(value: Any) -> str:
    """Entrez returns str subclasses and nested lists; flatten to plain text."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(_text(v) for v in value).strip()
    return str(value).strip()


def _year(record: Mapping[str, Any]) -> int:
    """Publication year, across the layouts PubMed XML uses."""
    citation = record.get("MedlineCitation", {}) or {}
    article = citation.get("Article", {}) or {}

    article_dates = article.get("ArticleDate")
    if isinstance(article_dates, list) and article_dates:
        if year := _text(article_dates[0].get("Year")):
            return int(year)

    pub_date = ((article.get("Journal") or {}).get("JournalIssue") or {}).get("PubDate") or {}
    if year := _text(pub_date.get("Year")):
        return int(year)
    if match := _YEAR_RE.search(_text(pub_date.get("MedlineDate"))):
        return int(match.group(1))

    for key in ("DateCompleted", "DateRevised", "DateCreated"):
        if year := _text((citation.get(key) or {}).get("Year")):
            return int(year)
    return 0


def _doi(record: Mapping[str, Any]) -> str:
    article = (record.get("MedlineCitation", {}) or {}).get("Article", {}) or {}
    for eid in article.get("ELocationID", []) or []:
        if str(getattr(eid, "attributes", {}).get("EIdType", "")).lower() == "doi":
            return _text(eid)
    for aid in (record.get("PubmedData") or {}).get("ArticleIdList", []) or []:
        if str(getattr(aid, "attributes", {}).get("IdType", "")).lower() == "doi":
            return _text(aid)
    return ""


def _mesh_terms(record: Mapping[str, Any]) -> List[str]:
    citation = record.get("MedlineCitation", {}) or {}
    return [
        _text(heading.get("DescriptorName"))
        for heading in (citation.get("MeshHeadingList") or [])
        if _text(heading.get("DescriptorName"))
    ]


def _article(record: Mapping[str, Any]) -> Dict[str, Any]:
    citation = record.get("MedlineCitation", {}) or {}
    article = citation.get("Article", {}) or {}
    abstract = (article.get("Abstract") or {}).get("AbstractText")
    return {
        "pmid": _text(citation.get("PMID")),
        "title": _text(article.get("ArticleTitle")),
        "abstract": _text(abstract),
        "year": _year(record),
        "doi": _doi(record),
        "mesh_terms": _mesh_terms(record),
    }


def query_pubmed(query: str, max_results: int = 20) -> List[Dict[str, Any]]:
    """Search PubMed for `query` and return up to `max_results` article records."""
    handle = _entrez("esearch", db="pubmed", term=query, retmax=max_results)
    try:
        pmids = Entrez.read(handle).get("IdList", [])
    finally:
        handle.close()
    if not pmids:
        return []

    handle = _entrez("efetch", db="pubmed", id=",".join(pmids), retmode="xml")
    try:
        records = Entrez.read(handle)
    finally:
        handle.close()

    articles = [_article(r) for r in records.get("PubmedArticle", [])]
    return [a for a in articles if a["pmid"]]
