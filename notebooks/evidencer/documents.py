"""Helpers for the "doc" dict that flows through the whole pipeline.

A doc is what the vector store returns::

    {"id": "PMID:123#c0", "distance": 0.31,
     "metadata": {"pmid": "123", "year": 2023, "mesh": "...", "source": "seed"},
     "text": "..."}

Records are chunked abstracts, so several docs can share one PMID. These helpers are
the single place that knows that shape; everything else reads docs through them.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set

Doc = Dict[str, Any]

MAX_COSINE_DISTANCE = 2.0          # Chroma cosine distance lives in [0, 2]


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


# --------------------------------------------------------------------------
# Field access
# --------------------------------------------------------------------------

def meta_of(doc: Mapping[str, Any]) -> Dict[str, Any]:
    return dict(doc.get("metadata") or {})


def text_of(doc: Mapping[str, Any]) -> str:
    return doc.get("text") or ""


def pmid_of(doc: Mapping[str, Any]) -> str:
    """The citable PMID, from metadata or else from the `PMID:<pmid>#c<n>` id."""
    pmid = str(meta_of(doc).get("pmid") or "").replace("PMID:", "").strip()
    if pmid:
        return pmid
    doc_id = str(doc.get("id") or "")
    if doc_id.startswith("PMID:"):
        return doc_id.removeprefix("PMID:").split("#")[0].strip()
    return ""


def year_of(doc: Mapping[str, Any]) -> int:
    try:
        return int(meta_of(doc).get("year") or 0)
    except (TypeError, ValueError):
        return 0


def mesh_terms(doc: Mapping[str, Any]) -> List[str]:
    """MeSH terms, stored comma-joined in this collection."""
    mesh = meta_of(doc).get("mesh") or []
    if isinstance(mesh, str):
        return [m.strip() for m in mesh.split(",") if m.strip()]
    return [str(m) for m in mesh]


def similarity(doc: Mapping[str, Any], default: float = 0.0) -> float:
    """Cosine distance [0, 2] mapped to a similarity in [0, 1]."""
    distance = doc.get("distance")
    if distance is None:
        return default
    return clamp(1.0 - (float(distance) / MAX_COSINE_DISTANCE))


def recency(doc: Mapping[str, Any], span_years: float = 15.0) -> float:
    """1.0 for this year, falling linearly to 0.0 at `span_years` old."""
    year = year_of(doc)
    if not year:
        return 0.0
    return clamp(1.0 - ((date.today().year - year) / span_years))


def haystack(doc: Mapping[str, Any]) -> str:
    """Lowercased text + MeSH terms, for substring matching."""
    return (text_of(doc) + " " + " ".join(mesh_terms(doc))).lower()


def allowed_pmids(docs: Iterable[Mapping[str, Any]]) -> Set[str]:
    """The citation whitelist: every PMID present in the retrieval cache."""
    return {pmid for pmid in (pmid_of(d) for d in docs) if pmid}


# --------------------------------------------------------------------------
# Chunks
# --------------------------------------------------------------------------

def chunk_text(text: str, size: int = 1800, overlap: int = 200) -> List[str]:
    """Split text the way the seed store does, keeping a small overlap."""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    step = max(1, size - overlap)
    return [text[start:start + size] for start in range(0, len(text), step)]


def merge_chunks(docs: Sequence[Doc]) -> List[Doc]:
    """Collapse a PMID's chunks into one doc, preserving retrieval order.

    A continuation chunk on its own rarely names the drug, so the extractor reads
    whole abstracts instead of fragments.
    """
    merged: Dict[str, Doc] = {}
    for doc in docs:
        pmid = pmid_of(doc) or str(doc.get("id") or "")
        if pmid in merged:
            merged[pmid]["text"] = (merged[pmid]["text"] + " " + text_of(doc)).strip()
        else:
            merged[pmid] = {**doc, "text": text_of(doc)}
    return list(merged.values())


def title_index(docs: Iterable[Doc]) -> Dict[str, str]:
    """PMID -> article title, taken from each article's first (`#c0`) chunk."""
    out: Dict[str, str] = {}
    for doc in docs:
        pmid = pmid_of(doc)
        doc_id = str(doc.get("id") or "")
        if not pmid or pmid in out:
            continue
        if doc_id.endswith("#c0") or "#c" not in doc_id:
            first = text_of(doc).strip().split("\n", 1)[0].strip()
            if 10 <= len(first) <= 300:
                out[pmid] = first
    return out


def doc_title(doc: Doc, titles: Mapping[str, str] | None = None) -> str:
    """Best available title for a doc; `titles` comes from `title_index`."""
    pmid = pmid_of(doc)
    if titles and pmid in titles:
        return titles[pmid]
    first = text_of(doc).strip().split("\n", 1)[0].strip()
    if 10 <= len(first) <= 300:
        return first
    return (first[:200] or f"PubMed record {pmid}").strip()


# --------------------------------------------------------------------------
# Matching a drug to a document
# --------------------------------------------------------------------------

def drug_aliases(drug: str) -> List[str]:
    """Surface forms to look for: the full name, combo components, and a stem."""
    base = drug.strip()
    out = [base]
    out += [p.strip() for p in base.replace("+", "/").split("/") if len(p.strip()) >= 4]
    for part in list(out):                    # "Metformin hydrochloride" -> "metformin"
        token = part.split()[0] if part.split() else ""
        if len(token) >= 5:
            out.append(token)

    seen: Set[str] = set()
    aliases: List[str] = []
    for alias in (a.lower() for a in out):
        if alias and alias not in seen:
            seen.add(alias)
            aliases.append(alias)
    return aliases


def mentions_drug(drug: str, doc: Mapping[str, Any]) -> bool:
    hay = haystack(doc)
    return any(alias in hay for alias in drug_aliases(drug))


def snippet_around_drug(drug: str, doc: Mapping[str, Any], width: int = 400) -> str:
    """A `width`-character window of the text, centred on the first alias hit."""
    text = text_of(doc).replace("\n", " ").strip()
    low = text.lower()
    for alias in drug_aliases(drug):
        pos = low.find(alias)
        if pos != -1:
            return text[max(0, pos - 150):max(0, pos - 150) + width].strip()
    return text[:width]


def normalize_words(s: str) -> str:
    """Lowercase and drop punctuation, for loose phrase matching."""
    return re.sub(r"[^a-z0-9\s]", " ", s.lower())


def query_tokens(query: str, min_len: int = 4) -> List[str]:
    return [t for t in re.split(r"[^a-z0-9]+", query.lower()) if len(t) >= min_len]
