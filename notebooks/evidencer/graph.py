"""The Evidencer pipeline as a LangGraph state machine, on a swappable model backend.

    parse_question -> retrieve -> evaluate --(conf >= tau)--------------> rerank
                                     ^  \\--(conf < tau)--> live_fetch      |
                                     |                        |  (added)    v
                                     +-------- requery <------+          extract
                                                                           |
                                     save <--(pass)-- validate <-- synthesize <-- score

Same stages and guardrails as `EvidenceAgent`, plus a first LLM step that turns a
natural-language question into the disease to search for. Every node appends one
"activation" record: how long it took, which branch it took inside (LLM, heuristic
fallback, deterministic...), and the LLM calls and tokens it spent. That is what lets
two backends be compared node by node on the same questions.
"""
from __future__ import annotations

import json
import operator
import time
from typing import Any, Annotated, Callable, Dict, List, Sequence, Tuple, TypedDict

from langgraph.graph import END, START, StateGraph

from . import briefing, store
from .agent import safe_filename
from .backends import Backend, use_backend
from .config import PROJECT_DIR
from .documents import Doc, allowed_pmids, similarity, title_index
from .extraction import extract_candidates
from .llm import chat_json
from .reporting import brief_to_markdown
from .rerank import rerank_docs
from .retrieval import evaluate_retrieval, fetch_live, retrieve_internal
from .schema import ALLOWED_ENTITY_TYPES, CandidateDrug, CandidateEvidence, RepurposingBrief
from .scoring import rank_candidates

#: Every node, in pipeline order (for activation tables).
NODES = (
    "parse_question", "retrieve", "evaluate", "live_fetch", "requery",
    "rerank", "extract", "score", "synthesize", "validate", "save",
)

#: Nodes that call the chat model; the rest are retrieval, maths or I/O.
LLM_NODES = ("parse_question", "rerank", "extract", "synthesize")


class AgentState(TypedDict, total=False):
    question: str
    disease: str
    docs: List[Doc]
    confidence: float
    attempts: int
    fallback_used: bool
    live_added: int
    reranked: List[Doc]
    allowed: List[str]
    candidates: List[CandidateEvidence]
    ranked: List[Dict[str, Any]]
    brief: RepurposingBrief
    validation: Dict[str, Any]
    saved: Dict[str, str]
    activations: Annotated[List[Dict[str, Any]], operator.add]


# A node body returns (state update, path taken, one-line note, detail dict).
NodeResult = Tuple[Dict[str, Any], str, str, Dict[str, Any]]

_PARSE_SYSTEM = (
    "You turn a user's question into the single disease it asks about, for a "
    "drug-repurposing literature search over PubMed. Use the disease name as it appears "
    "in the medical literature, without extra words like 'treatment' or 'drugs'. "
    'Respond with strict JSON: {"disease": "<disease name>"}'
)


def build_graph(backend: Backend) -> Any:
    """Compile the agent graph for `backend` (models, store and tau come from it)."""
    settings = backend.settings

    def instrument(name: str, body: Callable[[AgentState], NodeResult]) -> Callable:
        def node(state: AgentState) -> Dict[str, Any]:
            backend.current_node = name
            first = node_start["first"] = len(backend.calls)
            start = time.perf_counter()
            update, path, note, detail = body(state)
            calls = backend.calls[first:]
            chats = [c for c in calls if c["kind"] == "chat"]
            update["activations"] = [{
                "node": name,
                "path": path,
                "note": note,
                "ms": round((time.perf_counter() - start) * 1000, 1),
                "llm_calls": len(chats),
                "llm_failures": sum(1 for c in chats if not c["ok"]),
                "tokens_in": sum(c.get("tokens_in", 0) for c in chats),
                "tokens_out": sum(c.get("tokens_out", 0) for c in chats),
                "embed_calls": sum(1 for c in calls if c["kind"] == "embed"),
                "errors": [c["error"] for c in chats if not c["ok"]],
                "detail": detail,
            }]
            backend.current_node = "-"
            return update
        return node

    node_start = {"first": 0}          # index into backend.calls where this node began

    def ok_chats() -> int:
        """Successful chat calls made by the node that is running now."""
        return sum(1 for c in backend.calls[node_start["first"]:] if c["kind"] == "chat" and c["ok"])

    # ------------------------------------------------------------- nodes

    def parse_question(state: AgentState) -> NodeResult:
        question = state["question"]
        disease = ""
        try:
            disease = str(chat_json(_PARSE_SYSTEM, question, temperature=0.0).get("disease") or "").strip()
        except Exception:
            pass
        if disease:
            return {"disease": disease}, "llm", f"disease = {disease!r}", {"disease": disease}
        return ({"disease": question}, "fallback: question used verbatim",
                "LLM gave no disease; searching the raw question", {"disease": question})

    def retrieve(state: AgentState) -> NodeResult:
        docs = retrieve_internal(state["disease"], k=settings.k)
        pmids = allowed_pmids(docs)
        top = similarity(docs[0]) if docs else 0.0
        return ({"docs": docs}, "vector search",
                f"{len(docs)} chunks / {len(pmids)} PMIDs, top sim {top:.3f}",
                {"n_docs": len(docs), "n_pmids": len(pmids), "top_sim": round(top, 4)})

    def evaluate(state: AgentState) -> NodeResult:
        conf = evaluate_retrieval(state["disease"], state["docs"])
        gate = "pass" if conf >= settings.tau else "below_tau"
        return ({"confidence": conf}, f"gate: {gate}",
                f"confidence {conf:.4f} vs tau {settings.tau:.3f} -> {gate}",
                {"confidence": round(conf, 4), "tau": settings.tau, "gate": gate})

    def live_fetch(state: AgentState) -> NodeResult:
        attempts = state.get("attempts", 0) + 1
        added = fetch_live(state["disease"], n=settings.live_fetch_n)
        return ({"attempts": attempts, "fallback_used": True, "live_added": added},
                "PubMed fetch + upsert",
                f"attempt {attempts}: +{added} chunks (store now {store.count()})",
                {"attempt": attempts, "records_added": added})

    def requery(state: AgentState) -> NodeResult:
        before = {d["metadata"]["pmid"] for d in state["docs"]}
        docs = retrieve_internal(state["disease"], k=settings.k)
        new = sorted({d["metadata"]["pmid"] for d in docs} - before)
        return ({"docs": docs}, "vector search",
                f"{len(new)} newly fetched PMIDs entered the top-{settings.k}",
                {"new_pmids": new})

    def rerank(state: AgentState) -> NodeResult:
        docs = state["docs"]
        reranked = rerank_docs(state["disease"], docs, top_k=settings.k)
        allowed = sorted(allowed_pmids(reranked))
        incoming = {d["id"] for d in docs}
        subset_ok = all(d["id"] in incoming for d in reranked)
        path = "llm" if ok_chats() else "heuristic fallback (LLM failed)"
        moved = sum(1 for a, b in zip(docs, reranked) if a["id"] != b["id"])
        return ({"reranked": reranked, "allowed": allowed}, path,
                f"{moved}/{len(docs)} positions changed, subset invariant {'ok' if subset_ok else 'BROKEN'}",
                {"subset_invariant_ok": subset_ok, "positions_changed": moved,
                 "top5": [d["id"] for d in reranked[:5]]})

    def extract(state: AgentState) -> NodeResult:
        allowed = set(state["allowed"])
        result = extract_candidates(state["disease"], state["reranked"], allowed)
        clean = [c for c in result.candidates
                 if c.entity_type in ALLOWED_ENTITY_TYPES and all(p in allowed for p in c.pmids)]
        s = result.stats
        path = "llm + guardrails" if ok_chats() else "LLM failed: no candidates"
        return ({"candidates": clean}, path,
                f"raw {s['raw']} -> kept {len(clean)} (entity gate -{s['dropped_entity']}, "
                f"out-of-cache PMIDs -{s['dropped_out_of_cache_pmids']}, schema -{s['schema_rejects']})",
                {**s, "drugs": [c.normalized_name for c in clean]})

    def score(state: AgentState) -> NodeResult:
        ranked = rank_candidates(state["disease"], state["candidates"], limit=None)
        top = ranked[: settings.top_candidates]
        return ({"ranked": top}, "deterministic",
                f"{len(ranked)} scored, top {len(top)} kept",
                {"ranking": [{"drug": r["drug_name"], "score": r["score"],
                              "tier": r["evidence_tier"]} for r in ranked]})

    def synthesize(state: AgentState) -> NodeResult:
        disease, docs = state["disease"], state["reranked"]
        titles = title_index(docs)
        drugs: List[CandidateDrug] = []
        stubs = 0
        for row in state["ranked"]:
            drug = row["drug_name"]
            cites = briefing.pick_citations(drug, docs, titles=titles,
                                            fallback_pmids=row["evidence"].pmids)
            if not cites:
                continue                       # never emit an uncited candidate
            snippets = briefing.supporting_snippets(drug, docs) or [c.snippet for c in cites]
            text = briefing.write_narrative(disease, drug, snippets)
            if text == briefing._fallback(disease, drug):
                stubs += 1                     # LLM failed: non-fabricating stub used
            drugs.append(CandidateDrug(
                drug_name=drug, mechanism_hypothesis=text["mechanism_hypothesis"],
                rationale=text["rationale"], evidence_level=row["evidence_tier"],
                score=row["score"], citations=cites,
            ))
        brief = RepurposingBrief(
            disease=disease, date_run=time.strftime("%Y-%m-%d"),
            method_summary=briefing.method_summary(
                settings, state.get("confidence", 0.0), state.get("fallback_used", False)
            ) + f" Chat model: {backend.chat_model}.",
            candidates=drugs, limitations=briefing.LIMITATIONS,
        )
        path = "llm narratives" if not stubs else f"llm narratives, {stubs} stub(s) after LLM failure"
        n_cites = sum(len(d.citations) for d in drugs)
        return ({"brief": brief}, path, f"{len(drugs)} candidates, {n_cites} citations",
                {"n_candidates": len(drugs), "n_citations": n_cites, "stubs": stubs})

    def validate(state: AgentState) -> NodeResult:
        allowed = set(state["allowed"])
        verified, rejected = 0, []
        for cand in state["brief"].candidates:
            for cite in cand.citations:
                if cite.pmid in allowed:
                    verified += 1
                else:
                    rejected.append({"drug": cand.drug_name, "pmid": cite.pmid})
        result = "pass" if not rejected else "FAIL"
        info = {"citations_verified": verified, "citations_rejected": len(rejected),
                "rejected": rejected, "result": result}
        return ({"validation": info}, f"PMID whitelist: {result}",
                f"{verified} citation(s) verified, {len(rejected)} rejected", info)

    def save(state: AgentState) -> NodeResult:
        brief = state["brief"]
        out = PROJECT_DIR / "outputs" / f"langgraph_{backend.name}"
        out.mkdir(parents=True, exist_ok=True)
        stem = safe_filename(brief.disease)
        json_path, md_path = out / f"brief_{stem}.json", out / f"brief_{stem}.md"
        json_path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(brief_to_markdown(brief), encoding="utf-8")
        rel = lambda p: str(p.relative_to(PROJECT_DIR))  # noqa: E731
        return ({"saved": {"json": rel(json_path), "markdown": rel(md_path)}}, "write files",
                f"{rel(json_path)} + .md", {"json": rel(json_path), "markdown": rel(md_path)})

    # ------------------------------------------------------------ routing

    def after_evaluate(state: AgentState) -> str:
        if state["confidence"] < settings.tau and state.get("attempts", 0) < settings.max_attempts:
            return "live_fetch"
        return "rerank"

    def after_live_fetch(state: AgentState) -> str:
        return "requery" if state.get("live_added", 0) else "rerank"

    def after_validate(state: AgentState) -> str:
        return "save" if state["validation"]["result"] == "pass" else END

    bodies = {
        "parse_question": parse_question, "retrieve": retrieve, "evaluate": evaluate,
        "live_fetch": live_fetch, "requery": requery, "rerank": rerank, "extract": extract,
        "score": score, "synthesize": synthesize, "validate": validate, "save": save,
    }
    g = StateGraph(AgentState)
    for name in NODES:
        g.add_node(name, instrument(name, bodies[name]))

    g.add_edge(START, "parse_question")
    g.add_edge("parse_question", "retrieve")
    g.add_edge("retrieve", "evaluate")
    g.add_conditional_edges("evaluate", after_evaluate, ["live_fetch", "rerank"])
    g.add_conditional_edges("live_fetch", after_live_fetch, ["requery", "rerank"])
    g.add_edge("requery", "evaluate")
    g.add_edge("rerank", "extract")
    g.add_edge("extract", "score")
    g.add_edge("score", "synthesize")
    g.add_edge("synthesize", "validate")
    g.add_conditional_edges("validate", after_validate, ["save", END])
    g.add_edge("save", END)
    return g.compile()


# ------------------------------------------------------------------ running

def run_question(graph: Any, backend: Backend, question: str, verbose: bool = True) -> Dict[str, Any]:
    """Stream one question through the graph, printing each node as it activates."""
    final: Dict[str, Any] = {}
    if verbose:
        print(f"\n### {question}")
    with use_backend(backend):
        for mode, payload in graph.stream(
            {"question": question, "activations": []}, stream_mode=["updates", "values"]
        ):
            if mode == "values":
                final = payload
                continue
            if not verbose:
                continue
            for update in payload.values():
                for a in update.get("activations", []):
                    llm = (f"  [{a['llm_calls']} LLM call(s), {a['tokens_in']}->{a['tokens_out']} tok"
                           + (f", {a['llm_failures']} failed" if a["llm_failures"] else "") + "]"
                           if a["llm_calls"] else "")
                    print(f"  > {a['node']:<15}{a['ms'] / 1000:>7.2f}s  {a['path']:<28} {a['note']}{llm}")
    return final


def summarize(state: Dict[str, Any], backend: Backend) -> Dict[str, Any]:
    """A JSON-safe digest of one run, for saving and side-by-side comparison."""
    acts = state.get("activations", [])
    brief = state.get("brief")
    evals = [a["detail"]["confidence"] for a in acts if a["node"] == "evaluate"]
    return {
        "backend": backend.name,
        "chat_model": backend.chat_model,
        "question": state.get("question"),
        "disease": state.get("disease"),
        "route": [a["node"] for a in acts],
        "confidence_path": evals,
        "fallback_used": bool(state.get("fallback_used")),
        "paths": {a["node"]: a["path"] for a in acts},
        "seconds": round(sum(a["ms"] for a in acts) / 1000, 2),
        "llm_seconds": round(sum(a["ms"] for a in acts if a["node"] in LLM_NODES) / 1000, 2),
        "llm_calls": sum(a["llm_calls"] for a in acts),
        "llm_failures": sum(a["llm_failures"] for a in acts),
        "tokens_in": sum(a["tokens_in"] for a in acts),
        "tokens_out": sum(a["tokens_out"] for a in acts),
        "extraction": next((a["detail"] for a in acts if a["node"] == "extract"), {}),
        "candidates": [
            {"drug": c.drug_name, "score": c.score, "tier": c.evidence_level,
             "pmids": [x.pmid for x in c.citations],
             "mechanism": c.mechanism_hypothesis, "rationale": c.rationale}
            for c in (brief.candidates if brief else [])
        ],
        "validation": state.get("validation", {}),
        "activations": acts,
    }


def summaries_path(backend_name: str):
    return PROJECT_DIR / "runs" / f"langgraph_{backend_name}_summary.json"


def save_summaries(backend: Backend, summaries: Sequence[Dict[str, Any]]) -> str:
    path = summaries_path(backend.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(summaries), indent=2, default=str), encoding="utf-8")
    return str(path.relative_to(PROJECT_DIR))


def load_summaries(backend_name: str) -> List[Dict[str, Any]] | None:
    path = summaries_path(backend_name)
    return json.loads(path.read_text()) if path.exists() else None


# ------------------------------------------------------------------ tables

def activation_table(summaries: Sequence[Dict[str, Any]]):
    """Node x question grid: which nodes fired, the branch taken and the time spent."""
    import pandas as pd

    rows = {}
    for node in NODES:
        row = {}
        for i, s in enumerate(summaries, 1):
            hits = [a for a in s["activations"] if a["node"] == node]
            if not hits:
                row[f"Q{i}"] = "-"
                continue
            secs = sum(a["ms"] for a in hits) / 1000
            times = f" x{len(hits)}" if len(hits) > 1 else ""
            row[f"Q{i}"] = f"{hits[-1]['path']}{times} ({secs:.1f}s)"
        rows[node] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def run_table(summaries: Sequence[Dict[str, Any]]):
    """One row per question: route, gate, cost and outcome."""
    import pandas as pd

    return pd.DataFrame([{
        "question": f"Q{i}",
        "disease": s["disease"],
        "nodes": len(s["route"]),
        "confidence": " -> ".join(f"{c:.3f}" for c in s["confidence_path"]),
        "fallback": s["fallback_used"],
        "llm calls": s["llm_calls"],
        "failed": s["llm_failures"],
        "tokens in/out": f"{s['tokens_in']}/{s['tokens_out']}",
        "LLM s": s["llm_seconds"],
        "total s": s["seconds"],
        "raw->kept": f"{s['extraction'].get('raw', 0)}->{s['extraction'].get('kept', 0)}",
        "candidates": ", ".join(c["drug"] for c in s["candidates"]),
        "validate": s["validation"].get("result", "-"),
    } for i, s in enumerate(summaries, 1)]).set_index("question")


def compare(a: Sequence[Dict[str, Any]], b: Sequence[Dict[str, Any]], start: int = 1):
    """Side by side, per question, for two backends' summaries of the same questions.

    `start` is the number of the first question, so a single-question slice can still be
    labelled Q2 or Q3.
    """
    import pandas as pd

    rows = []
    for i, (x, y) in enumerate(zip(a, b), start):
        dx = {c["drug"].lower() for c in x["candidates"]}
        dy = {c["drug"].lower() for c in y["candidates"]}
        for s in (x, y):
            rows.append({
                "Q": f"Q{i}", "backend": s["backend"], "disease": s["disease"],
                "route": " > ".join(s["route"]),
                "fallback": s["fallback_used"],
                "llm calls": s["llm_calls"], "failed": s["llm_failures"],
                "tokens in/out": f"{s['tokens_in']}/{s['tokens_out']}",
                "LLM s": s["llm_seconds"], "total s": s["seconds"],
                "raw->kept": f"{s['extraction'].get('raw', 0)}->{s['extraction'].get('kept', 0)}",
                "top candidate": s["candidates"][0]["drug"] if s["candidates"] else "-",
                "candidates": ", ".join(c["drug"] for c in s["candidates"]),
                "shared drugs": len(dx & dy),
                "validate": s["validation"].get("result", "-"),
            })
    return pd.DataFrame(rows).set_index(["Q", "backend"])


def node_cost_table(a: Sequence[Dict[str, Any]], b: Sequence[Dict[str, Any]]):
    """Seconds, calls and tokens per LLM node, summed over all questions, for two backends."""
    import pandas as pd

    rows = []
    for node in LLM_NODES:
        row = {"node": node}
        for runs in (a, b):
            name = runs[0]["backend"]
            acts = [x for s in runs for x in s["activations"] if x["node"] == node]
            row[f"{name} s"] = round(sum(x["ms"] for x in acts) / 1000, 1)
            row[f"{name} calls"] = sum(x["llm_calls"] for x in acts)
            row[f"{name} tok out"] = sum(x["tokens_out"] for x in acts)
            row[f"{name} fails"] = sum(x["llm_failures"] for x in acts)
        rows.append(row)
    return pd.DataFrame(rows).set_index("node")


# ------------------------------------------------------------- scorecards

def _extraction_totals(runs: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    get = lambda key: sum(int(s["extraction"].get(key, 0) or 0) for s in runs)  # noqa: E731
    return {
        "raw": get("raw"), "kept": get("kept"),
        "entity": get("dropped_entity"),
        "out_of_cache": get("dropped_out_of_cache_pmids"),
        "schema": get("schema_rejects"),
    }


def scorecard(*runs_per_backend: Sequence[Dict[str, Any]]):
    """One column per backend: the metrics that say how well each model drove the agent.

    Quality first (did it follow the contract, did it stay grounded, did it find
    anything), then cost. Lower is better for every "dropped"/"rejected"/"failed" row;
    higher is better for kept candidates and verified citations.
    """
    import pandas as pd

    columns: Dict[str, Dict[str, Any]] = {}
    for runs in runs_per_backend:
        ex = _extraction_totals(runs)
        acts = [a for s in runs for a in s["activations"]]
        rerank_llm = sum(1 for a in acts if a["node"] == "rerank" and a["path"] == "llm")
        narrative_stubs = sum(int(a["detail"].get("stubs", 0)) for a in acts if a["node"] == "synthesize")
        n = len(runs) or 1
        columns[runs[0]["backend"]] = {
            "questions": len(runs),
            "chat model": runs[0]["chat_model"],
            "— format —": "",
            "LLM calls": sum(s["llm_calls"] for s in runs),
            "invalid JSON (retried)": sum(s["llm_failures"] for s in runs),
            "schema rejects": ex["schema"],
            "rerank kept LLM order": f"{rerank_llm}/{len(runs)}",
            "narrative stubs": narrative_stubs,
            "— grounding —": "",
            "PMIDs invented (dropped)": ex["out_of_cache"],
            "drug classes (gate drops)": ex["entity"],
            "citations verified": sum(s["validation"].get("citations_verified", 0) for s in runs),
            "citations rejected": sum(s["validation"].get("citations_rejected", 0) for s in runs),
            "briefs validated": f"{sum(1 for s in runs if s['validation'].get('result') == 'pass')}/{len(runs)}",
            "— yield —": "",
            "candidates raw -> kept": f"{ex['raw']} -> {ex['kept']}",
            "candidates in briefs": sum(len(s["candidates"]) for s in runs),
            "— cost —": "",
            "tokens in": sum(s["tokens_in"] for s in runs),
            "tokens out": sum(s["tokens_out"] for s in runs),
            "LLM seconds": round(sum(s["llm_seconds"] for s in runs), 1),
            "total seconds": round(sum(s["seconds"] for s in runs), 1),
            "avg seconds / question": round(sum(s["seconds"] for s in runs) / n, 1),
        }
    return pd.DataFrame(columns)


def agreement_table(a: Sequence[Dict[str, Any]], b: Sequence[Dict[str, Any]]):
    """Do the two models agree? Drug-set overlap and top pick, per question.

    Neither model is ground truth, so this measures agreement, not accuracy: a drug only
    one of them found is a recall difference in one direction or the other.
    """
    import pandas as pd

    name_a, name_b = a[0]["backend"], b[0]["backend"]
    rows = []
    for i, (x, y) in enumerate(zip(a, b), 1):
        dx = {c["drug"].lower(): c["drug"] for c in x["candidates"]}
        dy = {c["drug"].lower(): c["drug"] for c in y["candidates"]}
        shared, union = set(dx) & set(dy), set(dx) | set(dy)
        top_x = x["candidates"][0]["drug"] if x["candidates"] else "-"
        top_y = y["candidates"][0]["drug"] if y["candidates"] else "-"
        rows.append({
            "Q": f"Q{i}",
            "disease": x["disease"],
            "same disease parsed": x["disease"].lower() == y["disease"].lower(),
            "same route": x["route"] == y["route"],
            "jaccard": round(len(shared) / len(union), 2) if union else 0.0,
            "shared": ", ".join(sorted(dx[k] for k in shared)) or "-",
            f"only {name_a}": ", ".join(sorted(dx[k] for k in set(dx) - shared)) or "-",
            f"only {name_b}": ", ".join(sorted(dy[k] for k in set(dy) - shared)) or "-",
            "same top pick": top_x.lower() == top_y.lower(),
            "top picks": f"{top_x} / {top_y}",
        })
    return pd.DataFrame(rows).set_index("Q")


def activation_diff(x: Dict[str, Any], y: Dict[str, Any]):
    """One question, two backends, node by node: fired or not, which branch, what it cost."""
    import pandas as pd

    rows = []
    for node in NODES:
        row: Dict[str, Any] = {"node": node}
        for s in (x, y):
            name = s["backend"]
            hits = [a for a in s["activations"] if a["node"] == node]
            if not hits:
                row[f"{name}"] = "– not activated –"
                row[f"{name} s"] = ""
                row[f"{name} tok out"] = ""
                continue
            times = f" x{len(hits)}" if len(hits) > 1 else ""
            row[f"{name}"] = f"{hits[-1]['path']}{times}"
            row[f"{name} s"] = round(sum(a["ms"] for a in hits) / 1000, 2)
            row[f"{name} tok out"] = sum(a["tokens_out"] for a in hits) or ""
        rows.append(row)
    return pd.DataFrame(rows).set_index("node")
