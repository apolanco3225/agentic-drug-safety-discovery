"""Internal retrieval, the confidence estimate, and the live PubMed fallback."""
from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Sequence

from . import store
from .config import load_settings
from .documents import Doc, chunk_text, clamp, similarity, year_of
from .pubmed import query_pubmed


# --------------------------------------------------------------------------
# Retrieve
# --------------------------------------------------------------------------

def retrieve_internal(query: str, k: int | None = None) -> List[Doc]:
    """Top-k documents for `query` from the local vector store."""
    settings = load_settings()
    k = int(k) if k and int(k) >= 1 else settings.k
    return store.query(query, k=k)


# --------------------------------------------------------------------------
# Confidence
# --------------------------------------------------------------------------

def evaluate_retrieval(query: str, docs: Sequence[Doc]) -> float:
    """Confidence in [0, 1] that the local store can answer `query`.

    A weighted blend of four signals, with the weights from `config.yaml`:

    * max      — the single best similarity: is anything here really on topic?
    * mean     — mean similarity over the top-N: is the whole neighbourhood on topic?
    * margin   — max minus mean: does one hit stand out from the pack?
    * recency  — 1.0 if any top-N doc falls inside the recency window, else 0.0.

    `query` is unused: the signals come from the retrieved distances and years.
    """
    if not docs:
        return 0.0

    cfg = load_settings().retrieval
    sims = sorted((similarity(d) for d in docs), reverse=True)
    top_n = max(1, min(cfg.top_n_for_mean, len(sims)))

    max_sim = sims[0]
    mean_sim = sum(sims[:top_n]) / top_n
    margin = max(0.0, max_sim - mean_sim)

    this_year = date.today().year
    years = (year_of(d) for d in docs[:top_n])
    recent = any(y and (this_year - y) <= cfg.recency_window_years for y in years)

    confidence = (
        cfg.weights.get("max", 0.0) * max_sim
        + cfg.weights.get("mean", 0.0) * mean_sim
        + cfg.weights.get("margin", 0.0) * margin
        + cfg.weights.get("recency", 0.0) * (1.0 if recent else 0.0)
    )
    return clamp(confidence)


# --------------------------------------------------------------------------
# Live fallback
# --------------------------------------------------------------------------

def _records_from_article(article: Dict[str, Any]) -> tuple[List[str], List[str], List[Dict[str, Any]]]:
    """Chunk one PubMed article into the `PMID:<pmid>#c<n>` shape the seed store uses."""
    pmid = str(article.get("pmid") or "").strip()
    body = f"{article.get('title') or ''}\n\n{article.get('abstract') or ''}".strip()
    if not pmid or not body:
        return [], [], []

    mesh = article.get("mesh_terms") or []
    meta = {
        "pmid": pmid,                       # keeps the PMID citable after a re-query
        "year": int(article.get("year") or 0),
        "mesh": ",".join(str(m) for m in mesh) if isinstance(mesh, (list, tuple)) else str(mesh),
        "source": store.SOURCE_LIVE,
        "doi": str(article.get("doi") or ""),
    }

    chunks = chunk_text(body)
    ids = [f"PMID:{pmid}#c{i}" for i in range(len(chunks))]
    return ids, chunks, [dict(meta) for _ in chunks]


def fetch_live(query: str, n: int | None = None) -> int:
    """Fetch live PubMed records for `query` and upsert them. Returns chunks added.

    A network or Entrez failure is logged and returns 0: the fallback is best-effort
    and must never kill a run.
    """
    settings = load_settings()
    n = int(n) if n else settings.live_fetch_n

    try:
        articles = query_pubmed(query, max_results=n)
    except Exception as exc:
        print(f"[live_fetch] query_pubmed failed: {exc}")
        return 0

    ids: List[str] = []
    texts: List[str] = []
    metas: List[Dict[str, Any]] = []
    for article in articles:
        a_ids, a_texts, a_metas = _records_from_article(article)
        ids += a_ids
        texts += a_texts
        metas += a_metas

    return store.upsert(ids, texts, metas)


# --------------------------------------------------------------------------
# Choosing tau (Part 2)
# --------------------------------------------------------------------------

IN_DOMAIN_QUERIES = (
    "Parkinson's disease", "Alzheimer's disease", "Amyotrophic lateral sclerosis",
    "Multiple sclerosis", "Idiopathic pulmonary fibrosis", "Nonalcoholic steatohepatitis",
    "Glioblastoma", "Ovarian cancer", "Pancreatic cancer", "Ulcerative colitis",
    "Systemic lupus erythematosus", "Type 2 diabetes mellitus",
)

OUT_OF_DOMAIN_QUERIES = (
    "Lymphoma", "Ehlers-Danlos syndrome", "POEMS syndrome", "Erdheim-Chester disease",
    "Sickle Cell Disease", "Cystic Fibrosis", "Duchenne Muscular Dystrophy",
    "Gaucher Disease", "Haemophilia, Phenylketonuria",
)


def estimate_tau(k: int = 5, verbose: bool = True) -> float:
    """Fit confidence -> in-domain and return the P = 0.5 decision boundary.

    Scores labelled in- and out-of-domain disease queries, fits a logistic regression
    on one feature, and solves for the confidence where the model is undecided. That
    boundary is the threshold the fallback gate uses.
    """
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    def confidence(query: str) -> float:
        return evaluate_retrieval(query, retrieve_internal(query, k=k))

    in_scores = [confidence(q) for q in IN_DOMAIN_QUERIES]
    out_scores = [confidence(q) for q in OUT_OF_DOMAIN_QUERIES]

    X = np.array(in_scores + out_scores).reshape(-1, 1)
    y = [1] * len(in_scores) + [0] * len(out_scores)

    clf = LogisticRegression(penalty=None).fit(X, y)
    tau = float(-clf.intercept_[0] / clf.coef_[0, 0])

    if verbose:
        print(f"tau = {tau:.4f}")
        print(f"in-domain      mean {np.mean(in_scores):.4f}  min {np.min(in_scores):.4f}")
        print(f"out-of-domain  mean {np.mean(out_scores):.4f}  max {np.max(out_scores):.4f}")
    return tau


if __name__ == "__main__":
    estimate_tau()
